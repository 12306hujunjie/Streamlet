"""Layer 2a (internal): Shared Pydantic v2 input/output validation engine."""

from __future__ import annotations

import inspect
import logging
import sys
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Final, TypeAlias, get_type_hints

from pydantic import ConfigDict, PydanticUserError, TypeAdapter, ValidationError

from streamlet import _helpers
from streamlet.exceptions import InputValidationError, OutputValidationError

_CACHE_SIZE: Final[int] = 1024
_VALIDATION_LOGGER: Final[logging.Logger] = logging.getLogger("streamlet.validation")
_DEFAULT_ADAPTER_CONFIG: Final[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)
_PlanEntry: TypeAlias = tuple[weakref.ref[Any], "_ValidationPlan"]
_PLAN_CACHE: OrderedDict[int, _PlanEntry] = OrderedDict()
_PLAN_LOCK: Final = threading.RLock()


@dataclass(frozen=True, slots=True)
class _ValidationPlan:
    signature: inspect.Signature
    param_validators: Mapping[str, TypeAdapter[Any]]
    return_validator: TypeAdapter[Any] | None


def _clear_validation_cache() -> None:
    _cached_validator.cache_clear()
    with _PLAN_LOCK:
        _PLAN_CACHE.clear()


def _run_validator(
    adapter: TypeAdapter[Any],
    value: Any,
    *,
    error_cls: type[InputValidationError | OutputValidationError],
    context: str,
    node_name: str,
    node_path: str | None = None,
) -> Any:
    try:
        return adapter.validate_python(value)
    except ValidationError as exc:
        raise error_cls(
            f"{context}: {exc}", node_name=node_name, node_path=node_path
        ) from exc


def _validate_inputs(
    plan: _ValidationPlan,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    node_name: str,
    node_path: str | None = None,
) -> tuple[tuple[Any, ...], Mapping[str, Any], bool]:
    signature = plan.signature
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError as exc:
        raise InputValidationError(
            f"Invalid arguments for node {node_name!r}: {exc}",
            node_name=node_name,
            node_path=node_path,
        ) from exc
    if not plan.param_validators:
        return args, kwargs, False
    changed = False
    for name, raw_value in list(bound.arguments.items()):
        validator = plan.param_validators.get(name)
        if validator is None:
            continue
        validated, item_changed = _validate_bound_param(
            validator,
            signature.parameters[name],
            raw_value,
            node_name=node_name,
            node_path=node_path,
        )
        if item_changed:
            bound.arguments[name] = validated
            changed = True
    if not changed:
        return args, kwargs, False
    return bound.args, dict(bound.kwargs), True


def _validate_output(
    plan: _ValidationPlan,
    result: Any,
    *,
    node_name: str,
    node_path: str | None = None,
) -> Any:
    if plan.return_validator is None:
        return result
    return _run_validator(
        plan.return_validator,
        result,
        error_cls=OutputValidationError,
        context=f"{node_name} -> return",
        node_name=node_name,
        node_path=node_path,
    )


def _validate_bound_param(
    validator: TypeAdapter[Any],
    param: inspect.Parameter,
    raw_value: Any,
    *,
    node_name: str,
    node_path: str | None = None,
) -> tuple[Any, bool]:
    if param.kind is inspect.Parameter.VAR_POSITIONAL:
        validated_items = tuple(
            _run_validator(
                validator,
                item,
                error_cls=InputValidationError,
                context=f"{node_name}(*{param.name}[{index}])",
                node_name=node_name,
                node_path=node_path,
            )
            for index, item in enumerate(raw_value)
        )
        changed = any(
            val is not orig
            for val, orig in zip(validated_items, raw_value, strict=True)
        )
        return validated_items, changed
    if param.kind is inspect.Parameter.VAR_KEYWORD:
        validated_dict = {
            key: _run_validator(
                validator,
                val,
                error_cls=InputValidationError,
                context=f"{node_name}(**{param.name}[{key!r}])",
                node_name=node_name,
                node_path=node_path,
            )
            for key, val in raw_value.items()
        }
        changed = any(validated_dict[k] is not raw_value[k] for k in validated_dict)
        return validated_dict, changed
    coerced = _run_validator(
        validator,
        raw_value,
        error_cls=InputValidationError,
        context=f"{node_name}({param.name})",
        node_name=node_name,
        node_path=node_path,
    )
    return coerced, coerced is not raw_value


def _get_plan(fn: Callable[..., Any], *, node_name: str) -> _ValidationPlan:
    fn_id = id(fn)
    with _PLAN_LOCK:
        cached = _PLAN_CACHE.get(fn_id)
        if cached is not None and cached[0]() is fn:
            _PLAN_CACHE.move_to_end(fn_id)
            return cached[1]
    signature = _helpers.inspect_signature(fn, node_name=node_name)
    hints = _resolve_hints(fn)
    param_validators: dict[str, TypeAdapter[Any]] = {}
    for name in signature.parameters:
        if name in hints:
            adapter = _get_validator(hints[name])
            if adapter is not None:
                param_validators[name] = adapter
    return_validator = (
        None
        if isinstance(inspect.unwrap(fn), type) or "return" not in hints
        else _get_validator(hints["return"])
    )
    plan = _ValidationPlan(
        signature=signature,
        param_validators=_helpers.freeze_mapping(param_validators, recursive=False),
        return_validator=return_validator,
    )
    _cache_plan(fn, fn_id, plan)
    return plan


def _cache_plan(fn: Any, fn_id: int, plan: _ValidationPlan) -> None:
    def _evict(dead_ref: weakref.ref[Any], key: int = fn_id) -> None:
        with _PLAN_LOCK:
            current = _PLAN_CACHE.get(key)
            if current is not None and current[0] is dead_ref:
                _PLAN_CACHE.pop(key, None)

    try:
        ref = weakref.ref(fn, _evict)
    except TypeError:
        return
    with _PLAN_LOCK:
        _PLAN_CACHE.pop(fn_id, None)
        _PLAN_CACHE[fn_id] = (ref, plan)
        while len(_PLAN_CACHE) > _CACHE_SIZE:
            _PLAN_CACHE.popitem(last=False)


def _annotation_target(fn: Any) -> Any:
    unwrapped = inspect.unwrap(_helpers.unwrap_callable(fn))
    if isinstance(unwrapped, type):
        init = getattr(unwrapped, "__init__", object.__init__)
        new_fn = getattr(unwrapped, "__new__", object.__new__)
        if init is object.__init__ and new_fn is not object.__new__:
            return inspect.unwrap(new_fn)
        return inspect.unwrap(init) if init is not object.__init__ else unwrapped
    if inspect.isroutine(unwrapped):
        return unwrapped
    return inspect.unwrap(unwrapped.__call__)


def _resolve_hints(fn: Callable[..., Any]) -> Mapping[str, Any]:
    target = _annotation_target(fn)
    raw_fn = getattr(target, "__func__", target)
    globalns = _collect_globalns(fn, target, raw_fn)
    type_params = getattr(raw_fn, "__type_params__", ())
    localns = {param.__name__: param for param in type_params} or None
    try:
        return get_type_hints(
            target, globalns=globalns, localns=localns, include_extras=True
        )
    except Exception:
        return _resolve_hints_per_entry(target, globalns=globalns, localns=localns)


def _collect_globalns(fn: Any, target: Any, raw_fn: Any) -> dict[str, Any] | None:
    globalns: dict[str, Any] | None = getattr(raw_fn, "__globals__", None)
    for owner in (target, inspect.unwrap(fn)):
        mod_name = getattr(owner, "__module__", None)
        mod = sys.modules.get(mod_name) if isinstance(mod_name, str) else None
        if mod is not None:
            mod_ns = vars(mod)
            if globalns is None:
                globalns = mod_ns
            elif mod_ns is not globalns:
                globalns = (
                    {**globalns, **mod_ns}
                    if isinstance(owner, type)
                    and getattr(target, "__name__", None) == "__new__"
                    else {**mod_ns, **globalns}
                )
    return globalns


def _resolve_single_hint(
    key: str,
    raw_ann: Any,
    *,
    target_label: str,
    globalns: dict[str, Any] | None,
    localns: dict[str, Any] | None,
) -> tuple[bool, Any]:
    def _stub() -> None:
        pass

    _stub.__annotations__ = {key: raw_ann}
    try:
        single = get_type_hints(
            _stub, globalns=globalns, localns=localns, include_extras=True
        )
    except Exception as exc:
        _VALIDATION_LOGGER.debug(
            "Skipping unresolvable annotation %r for %s.%s: %s",
            raw_ann,
            target_label,
            key,
            exc,
        )
        return False, None
    if key in single:
        return True, single[key]
    return False, None


def _resolve_hints_per_entry(
    target: Any,
    *,
    globalns: dict[str, Any] | None,
    localns: dict[str, Any] | None,
) -> Mapping[str, Any]:
    raw_annotations = getattr(target, "__annotations__", None)
    if not isinstance(raw_annotations, Mapping) or not raw_annotations:
        return {}
    target_label = getattr(target, "__qualname__", repr(target))
    resolved: dict[str, Any] = {}
    for key, raw_ann in raw_annotations.items():
        ok, hint = _resolve_single_hint(
            key,
            raw_ann,
            target_label=target_label,
            globalns=globalns,
            localns=localns,
        )
        if ok:
            resolved[key] = hint
    return resolved


def _get_validator(annotation: Any) -> TypeAdapter[Any] | None:
    try:
        return _cached_validator(annotation)
    except TypeError:
        return _build_validator(annotation)


@lru_cache(maxsize=_CACHE_SIZE)
def _cached_validator(annotation: Any) -> TypeAdapter[Any] | None:
    return _build_validator(annotation)


def _build_validator(annotation: Any) -> TypeAdapter[Any] | None:
    if annotation in (inspect.Parameter.empty, Any, object):
        return None
    try:
        adapter: TypeAdapter[Any] = TypeAdapter(
            annotation, config=_DEFAULT_ADAPTER_CONFIG
        )
    except PydanticUserError:
        try:
            adapter = TypeAdapter(annotation)
        except Exception:
            return None
    except Exception:
        return None
    return adapter if adapter.pydantic_complete else None
