"""Layer 6a: Built-in Pydantic v2 runtime input/output validation middleware."""

from __future__ import annotations

import inspect
import sys
import threading
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Final, ForwardRef, TypeAlias, cast, get_type_hints

from pydantic import ConfigDict, PydanticUserError, TypeAdapter, ValidationError

from streamlet import _helpers
from streamlet._context import NextCall, NodeCall
from streamlet.exceptions import InputValidationError, OutputValidationError
from streamlet.nodes import Flow

# --- Public Validation API ---


class PydanticValidationMiddleware:
    """Built-in :class:`~streamlet.plugins.Middleware` validating inputs and outputs."""

    def __init__(self, *, validate_outputs: bool = True) -> None:
        self._validate_outputs = _helpers.validate_bool(
            "validate_outputs", validate_outputs
        )

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Validate inputs before ``call_next`` and outputs afterward."""
        if call.spec.metadata.get("validate") is False:
            return await call_next(call)
        node_name = call.spec.name
        node_path = call.node_path
        plan = _get_validation_plan(call.spec.fn, node_name=node_name)
        if (
            not call.kwargs
            and plan.pos_validators is not None
            and plan.min_pos <= len(call.args) <= plan.max_pos
        ):
            validated_args = _validate_positional_fast(
                plan.pos_validators,
                call.args,
                node_name=node_name,
                node_path=node_path,
            )
            next_call = (
                call
                if validated_args is call.args
                else replace(call, args=validated_args)
            )
        else:
            validated_args, validated_kwargs, changed = _validate_inputs(
                plan,
                call.args,
                call.kwargs,
                node_name=node_name,
                node_path=node_path,
            )
            next_call = (
                replace(call, args=validated_args, kwargs=validated_kwargs)
                if changed
                else call
            )
        result = await call_next(next_call)
        if (
            not self._validate_outputs
            or plan.return_validator is None
            or isinstance(result, Flow)
        ):
            return result
        return _run_validator(
            plan.return_validator,
            result,
            error_cls=OutputValidationError,
            context=f"{node_name} -> return",
            node_name=node_name,
            node_path=node_path,
        )


def _validate_value(
    value: Any,
    annotation: Any,
    *,
    is_output: bool = False,
    context: str = "",
    node_name: str | None = None,
    node_path: str | None = None,
) -> Any:
    validator = _get_validator(annotation)
    if validator is None:
        return value
    error_cls: type[InputValidationError | OutputValidationError] = (
        OutputValidationError if is_output else InputValidationError
    )
    return _run_validator(
        validator,
        value,
        error_cls=error_cls,
        context=context,
        node_name=node_name,
        node_path=node_path,
    )


def _clear_validation_cache() -> None:
    _cached_validator.cache_clear()
    with _WARNED_LOCK:
        _WARNED_UNRESOLVED.clear()
    with _REFLECTION_LOCK:
        _REFLECTION_CACHE.clear()


# --- Input/Output Validation Pipeline ---


@dataclass(frozen=True, slots=True)
class _ValidationPlan:
    signature: inspect.Signature
    param_validators: Mapping[str, TypeAdapter[Any]]
    return_validator: TypeAdapter[Any] | None
    pos_validators: tuple[tuple[str, TypeAdapter[Any] | None], ...] | None
    min_pos: int
    max_pos: int


def _run_validator(
    adapter: TypeAdapter[Any],
    value: Any,
    *,
    error_cls: type[InputValidationError | OutputValidationError],
    context: str,
    node_name: str | None,
    node_path: str | None = None,
) -> Any:
    try:
        validated = adapter.validate_python(value)
    except ValidationError as exc:
        message = f"{context}: {exc}" if context else str(exc)
        raise error_cls(message, node_name=node_name, node_path=node_path) from exc
    if isinstance(validated, Iterator):
        lazy_iter_type = _get_lazy_validator_iterator_type()
        if lazy_iter_type is not None and type(validated) is lazy_iter_type:
            return _ValidatingIterator(
                validated,
                error_cls=error_cls,
                context=context,
                node_name=node_name,
                node_path=node_path,
            )
    return validated


def _validate_positional_fast(
    pos_validators: tuple[tuple[str, TypeAdapter[Any] | None], ...],
    args: tuple[Any, ...],
    *,
    node_name: str,
    node_path: str | None = None,
) -> tuple[Any, ...]:
    new_args: list[Any] | None = None
    for index, raw in enumerate(args):
        param_name, validator = pos_validators[index]
        if validator is None:
            if new_args is not None:
                new_args.append(raw)
            continue
        validated = _run_validator(
            validator,
            raw,
            error_cls=InputValidationError,
            context=f"{node_name}({param_name})",
            node_name=node_name,
            node_path=node_path,
        )
        if validated is not raw:
            if new_args is None:
                new_args = list(args[:index])
            new_args.append(validated)
        elif new_args is not None:
            new_args.append(validated)
    return tuple(new_args) if new_args is not None else args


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
        bound = _helpers.bind_signature(signature, args, kwargs)
    except TypeError as exc:
        raise InputValidationError(
            f"Invalid arguments for node {node_name!r}: {exc}",
            node_name=node_name,
            node_path=node_path,
        ) from exc
    changed = False
    for name, raw_value in list(bound.arguments.items()):
        validator = plan.param_validators.get(name)
        if validator is None:
            continue
        param = signature.parameters[name]
        validated, item_changed = _validate_bound_param(
            validator, param, raw_value, node_name=node_name, node_path=node_path
        )
        if item_changed:
            bound.arguments[name] = validated
            changed = True
    if not changed:
        return args, kwargs, False
    return bound.args, dict(bound.kwargs), True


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
        validated_dict: dict[str, Any] = {}
        changed = False
        for key, val in raw_value.items():
            coerced = _run_validator(
                validator,
                val,
                error_cls=InputValidationError,
                context=f"{node_name}(**{param.name}[{key!r}])",
                node_name=node_name,
                node_path=node_path,
            )
            if coerced is not val:
                changed = True
            validated_dict[key] = coerced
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


# --- Signature & Type-Hint Reflection ---


_ADAPTER_CACHE_SIZE: Final[int] = 1024
_REFLECTION_CACHE_SIZE: Final[int] = _ADAPTER_CACHE_SIZE
_DEFAULT_ADAPTER_CONFIG: Final[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)
_WARNED_UNRESOLVED: OrderedDict[tuple[str, str], None] = OrderedDict()
_WARNED_LOCK: Final = threading.RLock()
_ReflectionEntry: TypeAlias = tuple[weakref.ref[Any], _ValidationPlan]
_REFLECTION_CACHE: OrderedDict[int, _ReflectionEntry] = OrderedDict()
_REFLECTION_LOCK: Final = threading.RLock()
_SIMPLE_POSITIONAL_KINDS: Final[tuple[object, ...]] = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


class _UnresolvedAnnotationMarker:
    __slots__ = ()


_UNRESOLVED_ANNOTATION: Final[_UnresolvedAnnotationMarker] = (
    _UnresolvedAnnotationMarker()
)


def _build_validation_plan(
    signature: inspect.Signature, hints: Mapping[str, Any]
) -> _ValidationPlan:
    param_validators: dict[str, TypeAdapter[Any]] = {}
    for name in signature.parameters:
        if name in hints:
            validator = _get_validator(hints[name])
            if validator is not None:
                param_validators[name] = validator
    return_validator = (
        None
        if signature.return_annotation is inspect.Parameter.empty
        else _get_validator(hints.get("return", inspect.Parameter.empty))
    )
    params = tuple(signature.parameters.values())
    if all(param.kind in _SIMPLE_POSITIONAL_KINDS for param in params):
        pos_validators: tuple[tuple[str, TypeAdapter[Any] | None], ...] | None = tuple(
            (param.name, param_validators.get(param.name)) for param in params
        )
        min_pos = sum(1 for param in params if param.default is inspect.Parameter.empty)
        max_pos = len(params)
    else:
        pos_validators = None
        min_pos = 0
        max_pos = 0
    return _ValidationPlan(
        signature=signature,
        param_validators=_helpers.freeze_mapping(param_validators, recursive=False),
        return_validator=return_validator,
        pos_validators=pos_validators,
        min_pos=min_pos,
        max_pos=max_pos,
    )


def _get_validation_plan(fn: Callable[..., Any], *, node_name: str) -> _ValidationPlan:
    fn_id = id(fn)
    with _REFLECTION_LOCK:
        cached = _REFLECTION_CACHE.get(fn_id)
        if cached is not None and cached[0]() is fn:
            _REFLECTION_CACHE.move_to_end(fn_id)
            return cached[1]
    signature = _helpers.inspect_signature(fn, node_name=node_name)
    hints = _resolve_hints(fn, signature, node_name=node_name)
    plan = _build_validation_plan(signature, hints)
    if _UNRESOLVED_ANNOTATION not in hints.values():

        def _evict(dead_ref: weakref.ref[Any], key: int = fn_id) -> None:
            with _REFLECTION_LOCK:
                current = _REFLECTION_CACHE.get(key)
                if current is not None and current[0] is dead_ref:
                    _REFLECTION_CACHE.pop(key, None)

        try:
            ref = weakref.ref(fn, _evict)
        except TypeError:
            pass
        else:
            with _REFLECTION_LOCK:
                _REFLECTION_CACHE.pop(fn_id, None)
                _REFLECTION_CACHE[fn_id] = (ref, plan)
                while len(_REFLECTION_CACHE) > _REFLECTION_CACHE_SIZE:
                    _REFLECTION_CACHE.popitem(last=False)
    return plan


def _resolve_hints(
    fn: Callable[..., Any],
    signature: inspect.Signature,
    *,
    node_name: str,
) -> dict[str, Any]:
    unwrapped = inspect.unwrap(fn)
    target = _find_annotation_source(unwrapped)
    localns = _extract_type_params(target)
    globalns = _extract_globals(target, unwrapped)
    try:
        raw_hints: Mapping[str, Any] = get_type_hints(
            target, globalns=globalns, localns=localns, include_extras=True
        )
    except Exception:
        raw_hints = {}
    resolved: dict[str, Any] = {}
    for name, param in signature.parameters.items():
        if name in raw_hints:
            resolved[name] = raw_hints[name]
        elif param.annotation is not inspect.Parameter.empty:
            resolved[name] = _resolve_single_annotation(
                param.annotation, globalns, localns, node_name
            )
    if not isinstance(unwrapped, type):
        if "return" in raw_hints:
            resolved["return"] = raw_hints["return"]
        elif signature.return_annotation is not inspect.Parameter.empty:
            resolved["return"] = _resolve_single_annotation(
                signature.return_annotation, globalns, localns, node_name
            )
    return resolved


def _find_annotation_source(unwrapped: Any) -> Any:
    if isinstance(unwrapped, type):
        init = getattr(unwrapped, "__init__", object.__init__)
        new_fn = getattr(unwrapped, "__new__", object.__new__)
        if init is object.__init__ and new_fn is not object.__new__:
            return inspect.unwrap(new_fn)
        return inspect.unwrap(init)
    if inspect.isroutine(unwrapped):
        return unwrapped
    return inspect.unwrap(unwrapped.__call__)


def _module_globals(obj: Any) -> dict[str, Any] | None:
    mod_name = getattr(obj, "__module__", None)
    mod = sys.modules.get(mod_name) if isinstance(mod_name, str) else None
    return vars(mod) if mod is not None else None


def _extract_globals(target: Any, owner: Any = None) -> dict[str, Any] | None:
    target_globals: dict[str, Any] | None = None
    for candidate in (target, getattr(target, "__func__", None)):
        candidate_globals = getattr(candidate, "__globals__", None)
        if isinstance(candidate_globals, dict):
            target_globals = candidate_globals
            break
    mod_globals = _module_globals(target)
    if target_globals is None:
        target_globals = mod_globals
    elif mod_globals is not None and mod_globals is not target_globals:
        target_globals = {**mod_globals, **target_globals}
    if isinstance(owner, type):
        owner_globals = _module_globals(owner)
        if owner_globals is not None and owner_globals is not target_globals:
            if target_globals is None:
                return owner_globals
            return (
                {**target_globals, **owner_globals}
                if getattr(target, "__name__", None) == "__new__"
                else {**owner_globals, **target_globals}
            )
    return target_globals


def _extract_type_params(target: Any) -> dict[str, Any] | None:
    raw_fn = getattr(target, "__func__", target)
    type_params = getattr(raw_fn, "__type_params__", ())
    return {param.__name__: param for param in type_params} or None


def _resolve_single_annotation(
    raw: Any,
    globalns: dict[str, Any] | None,
    localns: dict[str, Any] | None,
    fn_name: str,
) -> Any:
    if isinstance(raw, ForwardRef):
        raw_str: Any = raw.__forward_arg__
    elif isinstance(raw, str):
        raw_str = raw
    else:
        return raw

    class _Holder:
        pass

    _Holder.__annotations__ = {"value": raw_str}
    try:
        return get_type_hints(
            _Holder, globalns=globalns, localns=localns, include_extras=True
        )["value"]
    except Exception as exc:
        cache_key = (str(fn_name), str(raw_str))
        should_warn = False
        with _WARNED_LOCK:
            if cache_key not in _WARNED_UNRESOLVED:
                if len(_WARNED_UNRESOLVED) >= _ADAPTER_CACHE_SIZE:
                    _WARNED_UNRESOLVED.popitem(last=False)
                _WARNED_UNRESOLVED[cache_key] = None
                should_warn = True
        if should_warn:
            warnings.warn(
                f"Pydantic skipped unresolvable forward ref {str(raw_str)!r} "
                f"on {fn_name}: {exc}",
                RuntimeWarning,
                stacklevel=4,
            )
        return _UNRESOLVED_ANNOTATION


# --- Adapter Construction & Lazy Iterators ---


def _detect_lazy_validator_iterator_type() -> type[Any] | None:
    empty_iter = iter(())
    validated = TypeAdapter(Iterable[Any]).validate_python(empty_iter)
    return (
        type(validated)
        if isinstance(validated, Iterator) and type(validated) is not type(empty_iter)
        else None
    )


_LAZY_VALIDATOR_ITERATOR_UNSET: Final[object] = object()
_LAZY_VALIDATOR_ITERATOR_TYPE: Any = _LAZY_VALIDATOR_ITERATOR_UNSET
_LAZY_ITERATOR_LOCK: Final = threading.Lock()


def _get_lazy_validator_iterator_type() -> type[Any] | None:
    global _LAZY_VALIDATOR_ITERATOR_TYPE
    cached = _LAZY_VALIDATOR_ITERATOR_TYPE
    if cached is not _LAZY_VALIDATOR_ITERATOR_UNSET:
        return cast(type[Any] | None, cached)
    with _LAZY_ITERATOR_LOCK:
        if _LAZY_VALIDATOR_ITERATOR_TYPE is _LAZY_VALIDATOR_ITERATOR_UNSET:
            _LAZY_VALIDATOR_ITERATOR_TYPE = _detect_lazy_validator_iterator_type()
        return cast(type[Any] | None, _LAZY_VALIDATOR_ITERATOR_TYPE)


def _get_validator(annotation: Any) -> TypeAdapter[Any] | None:
    try:
        return _cached_validator(annotation)
    except TypeError:
        return _build_validator(annotation)


@lru_cache(maxsize=_ADAPTER_CACHE_SIZE)
def _cached_validator(annotation: Any) -> TypeAdapter[Any] | None:
    return _build_validator(annotation)


def _build_validator(annotation: Any) -> TypeAdapter[Any] | None:
    if annotation in (inspect.Parameter.empty, Any, object, _UNRESOLVED_ANNOTATION):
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
    if not adapter.pydantic_complete:
        return None
    return adapter


class _ValidatingIterator(Iterator[Any]):
    """Lazy proxy translating Pydantic validation errors during iteration."""

    __slots__ = ("_inner", "_error_cls", "_context", "_node_name", "_node_path")

    def __init__(
        self,
        inner: Iterator[Any],
        *,
        error_cls: type[InputValidationError | OutputValidationError],
        context: str,
        node_name: str | None,
        node_path: str | None = None,
    ) -> None:
        self._inner = inner
        self._error_cls = error_cls
        self._context = context
        self._node_name = node_name
        self._node_path = node_path

    def __iter__(self) -> _ValidatingIterator:
        return self

    def __next__(self) -> Any:
        try:
            item = next(self._inner)
        except ValidationError as exc:
            message = f"{self._context}: {exc}" if self._context else str(exc)
            raise self._error_cls(
                message, node_name=self._node_name, node_path=self._node_path
            ) from exc
        if isinstance(item, Iterator):
            lazy_iter_type = _get_lazy_validator_iterator_type()
            if lazy_iter_type is not None and type(item) is lazy_iter_type:
                return _ValidatingIterator(
                    item,
                    error_cls=self._error_cls,
                    context=self._context,
                    node_name=self._node_name,
                    node_path=self._node_path,
                )
        return item

    def __repr__(self) -> str:
        return repr(self._inner)


__all__ = ["PydanticValidationMiddleware"]
