"""Layer 5: Built-in Pydantic v2 runtime input/output validation middleware."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import operator
import sys
import threading
import types
import typing
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import (
    Annotated,
    Any,
    Final,
    ForwardRef,
    Protocol,
    TypeAlias,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    PydanticSchemaGenerationError,
    TypeAdapter,
    ValidationError,
)
from pydantic_core import InitErrorDetails, PydanticCustomError

from streamlet import _helpers
from streamlet.exceptions import InputValidationError, OutputValidationError
from streamlet.plugins import NextCall, NodeCall
from streamlet.steps import extract_subflow_step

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
        step_path = call.step_path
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
                step_path=step_path,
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
                step_path=step_path,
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
            or extract_subflow_step(result) is not None
        ):
            return result
        return _run_validator(
            plan.return_validator,
            result,
            error_cls=OutputValidationError,
            context=f"{node_name} -> return",
            node_name=node_name,
            step_path=step_path,
        )


def validate_value(
    value: Any,
    annotation: Any,
    *,
    is_output: bool = False,
    context: str = "",
    node_name: str | None = None,
    step_path: str | None = None,
) -> Any:
    """Validate and coerce ``value`` against ``annotation`` using Pydantic v2."""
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
        step_path=step_path,
    )


def get_type_adapter(annotation: Any) -> TypeAdapter[Any] | None:
    """Return a cached Pydantic :class:`TypeAdapter` for ``annotation``, or ``None``.

    Plain ``TypedDict`` and ``dataclass`` types containing custom arbitrary-type
    fields are validated via an internal tuple-proxy validator, so this helper
    returns ``None`` for them; use :func:`validate_value` as the authoritative
    validation entry point.
    """
    validator = _get_validator(annotation)
    return validator if isinstance(validator, TypeAdapter) else None


def clear_validation_cache() -> None:
    """Clear the Pydantic adapter, reflection, and warning deduplication caches."""
    _cached_adapter.cache_clear()
    with _WARNED_LOCK:
        _WARNED_UNRESOLVED.clear()
    with _REFLECTION_LOCK:
        _REFLECTION_CACHE.clear()


# --- Input/Output Validation Pipeline ---


@dataclass(frozen=True, slots=True)
class _ValidationPlan:
    signature: inspect.Signature
    param_validators: Mapping[str, _ValidatorLike]
    return_validator: _ValidatorLike | None
    pos_validators: tuple[tuple[str, _ValidatorLike | None], ...] | None
    min_pos: int
    max_pos: int


def _run_validator(
    validator: _ValidatorLike,
    value: Any,
    *,
    error_cls: type[InputValidationError | OutputValidationError],
    context: str,
    node_name: str | None,
    step_path: str | None = None,
) -> Any:
    try:
        validated = validator.validate_python(value)
    except ValidationError as exc:
        message = f"{context}: {exc}" if context else str(exc)
        raise error_cls(message, node_name=node_name, step_path=step_path) from exc
    validated_type = type(validated)
    if validated_type.__name__ == "ValidatorIterator" and (
        validated_type.__module__.startswith("pydantic_core")
    ):
        return _ValidatingIterator(
            validated,
            error_cls=error_cls,
            context=context,
            node_name=node_name,
            step_path=step_path,
        )
    return validated


def _validate_positional_fast(
    pos_validators: tuple[tuple[str, _ValidatorLike | None], ...],
    args: tuple[Any, ...],
    *,
    node_name: str,
    step_path: str | None = None,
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
            step_path=step_path,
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
    step_path: str | None = None,
) -> tuple[tuple[Any, ...], Mapping[str, Any], bool]:
    signature = plan.signature
    try:
        bound = _helpers.bind_signature(signature, args, kwargs)
    except TypeError as exc:
        raise InputValidationError(
            f"Invalid arguments for node {node_name!r}: {exc}",
            node_name=node_name,
            step_path=step_path,
        ) from exc
    changed = False
    for name, raw_value in list(bound.arguments.items()):
        validator = plan.param_validators.get(name)
        if validator is None:
            continue
        param = signature.parameters[name]
        validated, item_changed = _validate_bound_param(
            validator, param, raw_value, node_name=node_name, step_path=step_path
        )
        if item_changed:
            bound.arguments[name] = validated
            changed = True
    if not changed:
        return args, kwargs, False
    return bound.args, dict(bound.kwargs), True


def _validate_bound_param(
    validator: _ValidatorLike,
    param: inspect.Parameter,
    raw_value: Any,
    *,
    node_name: str,
    step_path: str | None = None,
) -> tuple[Any, bool]:
    if param.kind is inspect.Parameter.VAR_POSITIONAL:
        validated_items = tuple(
            _run_validator(
                validator,
                item,
                error_cls=InputValidationError,
                context=f"{node_name}(*{param.name}[{index}])",
                node_name=node_name,
                step_path=step_path,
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
                step_path=step_path,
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
        step_path=step_path,
    )
    return coerced, coerced is not raw_value


# --- Signature & Type-Hint Reflection ---


_ADAPTER_CACHE_SIZE: Final[int] = 1024
_REFLECTION_CACHE_SIZE: Final[int] = _ADAPTER_CACHE_SIZE
_DEFAULT_ADAPTER_CONFIG: Final[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)
_TYPING_SELF: Final[Any] = getattr(typing, "Self", None)
_WARNED_UNRESOLVED: OrderedDict[tuple[str, str], None] = OrderedDict()
_WARNED_LOCK: Final = threading.RLock()
_ReflectionEntry: TypeAlias = tuple[weakref.ref[Any], _ValidationPlan]
_REFLECTION_CACHE: OrderedDict[int, _ReflectionEntry] = OrderedDict()
_REFLECTION_LOCK: Final = threading.RLock()
_SIMPLE_POSITIONAL_KINDS: Final[tuple[inspect._ParameterKind, ...]] = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


class _UnresolvedAnnotationMarker:
    __slots__ = ()


_UNRESOLVED_ANNOTATION: Final[_UnresolvedAnnotationMarker] = (
    _UnresolvedAnnotationMarker()
)


class _AnnotationHolder:
    pass


def _build_validation_plan(
    signature: inspect.Signature, hints: Mapping[str, Any]
) -> _ValidationPlan:
    param_validators: dict[str, _ValidatorLike] = {}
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
        pos_validators: tuple[tuple[str, _ValidatorLike | None], ...] | None = tuple(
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


def _is_default_pydantic_model(obj: Any) -> bool:
    return (
        isinstance(obj, type)
        and issubclass(obj, BaseModel)
        and getattr(obj, "__init__", None) is BaseModel.__init__
    )


def _resolve_hints(
    fn: Callable[..., Any],
    signature: inspect.Signature,
    *,
    node_name: str,
) -> dict[str, Any]:
    unwrapped = _unwrap_callable(fn)
    target = _find_annotation_source(unwrapped)
    if target is None:
        return {}
    owner_cls = _find_owner_class(target, unwrapped, fn)
    localns = _extract_type_params(target, owner_cls)
    raw_hints: Mapping[str, Any] = {}
    if not (_has_explicit_signature(target) and not _is_default_pydantic_model(target)):
        try:
            raw_hints = get_type_hints(target, localns=localns, include_extras=True)
        except Exception:
            raw_hints = {}
    globalns = _extract_globals(target)
    resolved: dict[str, Any] = {}
    for name, param in signature.parameters.items():
        if name in raw_hints:
            resolved[name] = raw_hints[name]
        elif param.annotation is not inspect.Parameter.empty:
            resolved[name] = _resolve_single_annotation(
                param.annotation, globalns, localns, node_name
            )
    if "return" in raw_hints:
        resolved["return"] = raw_hints["return"]
    elif signature.return_annotation is not inspect.Parameter.empty:
        resolved["return"] = _resolve_single_annotation(
            signature.return_annotation, globalns, localns, node_name
        )
    if (
        isinstance(unwrapped, type)
        and (issubclass(unwrapped, BaseModel) or not _has_explicit_signature(unwrapped))
        and getattr(unwrapped, "__init__", None) is not object.__init__
    ):
        resolved.pop("return", None)
    if owner_cls is not None:
        resolved = {
            name: _replace_self_annotation(annotation, owner_cls)
            for name, annotation in resolved.items()
        }
    return resolved


def _has_explicit_signature(obj: Any) -> bool:
    if "__signature__" in getattr(obj, "__dict__", ()):
        return True
    func = getattr(obj, "__func__", None)
    return func is not None and "__signature__" in getattr(func, "__dict__", ())


def _unwrap_callable(fn: Any) -> Any:
    target = fn
    while True:
        if _has_explicit_signature(target):
            return target
        if isinstance(target, functools.partial):
            target = target.func
        elif isinstance(target, staticmethod):
            target = target.__func__
        elif hasattr(target, "__wrapped__"):
            unwrapped = inspect.unwrap(target, stop=_has_explicit_signature)
            if unwrapped is target:
                return target
            target = unwrapped
        else:
            return target


def _find_annotation_source(unwrapped: Any) -> Any:
    if isinstance(unwrapped, type):
        if _is_default_pydantic_model(unwrapped) or (
            not issubclass(unwrapped, BaseModel) and _has_explicit_signature(unwrapped)
        ):
            return unwrapped
        init_fn: Any = getattr(unwrapped, "__init__", None)
        if init_fn is object.__init__:
            new_fn: Any = getattr(unwrapped, "__new__", None)
            return _unwrap_callable(new_fn) if new_fn is not object.__new__ else None
        return _unwrap_callable(init_fn)
    if _has_explicit_signature(unwrapped) or inspect.isroutine(unwrapped):
        return unwrapped
    return _unwrap_callable(unwrapped.__call__) if callable(unwrapped) else None


def _extract_globals(target: Any) -> dict[str, Any] | None:
    for candidate in (target, getattr(target, "__func__", None)):
        candidate_globals = getattr(candidate, "__globals__", None)
        if isinstance(candidate_globals, dict):
            return candidate_globals
    mod_name = getattr(target, "__module__", None)
    if isinstance(mod_name, str):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            return vars(mod)
    return None


def _find_owner_class(target: Any, unwrapped: Any, fn: Any) -> type[Any] | None:
    for candidate in (target, unwrapped, fn):
        bound_self = getattr(candidate, "__self__", None)
        if bound_self is not None:
            return bound_self if isinstance(bound_self, type) else type(bound_self)
        if isinstance(candidate, type):
            return candidate
        if not inspect.isroutine(candidate) and not isinstance(
            candidate, (functools.partial, staticmethod, classmethod)
        ):
            return type(candidate)
    return None


def _find_outer_classes(raw_fn: Any, owner: type[Any] | None) -> tuple[type[Any], ...]:
    qualname = getattr(raw_fn, "__qualname__", None)
    if isinstance(qualname, str):
        parts = qualname.split(".")[:-1]
        if not parts:
            return ()
        if "<locals>" not in parts:
            namespace = _extract_globals(raw_fn)
            if namespace is not None:
                current: Any = namespace
                classes: list[type[Any]] = []
                for name in parts:
                    current = (
                        current.get(name)
                        if current is namespace
                        else getattr(current, name, None)
                    )
                    if not isinstance(current, type):
                        classes.clear()
                        break
                    classes.append(current)
                if classes:
                    return tuple(classes)
    if owner is None:
        return ()
    matched = [cls for cls in owner.__mro__ if _is_defined_inside_class(raw_fn, cls)]
    matched.sort(key=lambda cls: len(cls.__qualname__))
    return tuple(matched)


def _is_defined_inside_class(raw_fn: Any, cls: type[Any]) -> bool:
    raw_mod = getattr(raw_fn, "__module__", None)
    if cls.__module__ != raw_mod and not (
        raw_mod is None and cls.__module__ == "builtins"
    ):
        return False
    if cls is raw_fn:
        return True
    raw_qualname = getattr(raw_fn, "__qualname__", None)
    cls_qualname = getattr(cls, "__qualname__", None)
    return (
        isinstance(raw_qualname, str)
        and isinstance(cls_qualname, str)
        and raw_qualname.startswith(f"{cls_qualname}.")
    )


def _extract_type_params(target: Any, owner: type[Any] | None) -> dict[str, Any] | None:
    raw_fn = getattr(target, "__func__", target)
    params: dict[str, Any] = {}
    for cls in _find_outer_classes(raw_fn, owner):
        for type_param in getattr(cls, "__type_params__", ()):
            params[type_param.__name__] = type_param
    for type_param in getattr(raw_fn, "__type_params__", ()):
        params[type_param.__name__] = type_param
    return params or None


def _resolve_single_annotation(
    raw: Any,
    globalns: dict[str, Any] | None,
    localns: dict[str, Any] | None,
    fn_name: str,
) -> Any:
    if isinstance(raw, ForwardRef) or (
        type(raw).__name__ == "ForwardRef" and hasattr(raw, "__forward_arg__")
    ):
        raw_str: Any = raw.__forward_arg__
    elif isinstance(raw, str):
        raw_str = raw
    else:
        return raw
    holder = _AnnotationHolder()
    holder.__annotations__ = {"v": raw_str}
    try:
        return get_type_hints(
            holder, globalns=globalns, localns=localns, include_extras=True
        )["v"]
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


def _replace_self_annotation(annotation: Any, owner_cls: type[Any]) -> Any:
    typing_ext = sys.modules.get("typing_extensions")
    is_self = (_TYPING_SELF is not None and annotation is _TYPING_SELF) or (
        typing_ext is not None
        and annotation is getattr(typing_ext, "Self", _UNRESOLVED_ANNOTATION)
    )
    if is_self:
        return owner_cls
    origin = get_origin(annotation)
    args = get_args(annotation) if origin is not None else ()
    if origin is None or not args:
        return annotation
    if origin is Annotated:
        inner = _replace_self_annotation(args[0], owner_cls)
        return (
            annotation
            if inner is args[0]
            else operator.getitem(Annotated, (inner, *args[1:]))
        )
    if origin is Callable:
        return _replace_callable_self_annotation(annotation, origin, args, owner_cls)
    new_args = tuple(_replace_self_annotation(arg, owner_cls) for arg in args)
    if all(new is old for new, old in zip(new_args, args, strict=True)):
        return annotation
    if origin is types.UnionType or origin is typing.Union:
        return (
            new_args[0]
            if len(new_args) == 1
            else operator.getitem(typing.Union, new_args)
        )
    return operator.getitem(origin, new_args[0] if len(new_args) == 1 else new_args)


def _replace_callable_self_annotation(
    annotation: Any, origin: Any, args: tuple[Any, ...], owner_cls: type[Any]
) -> Any:
    if len(args) != 2:
        return annotation
    params, return_type = args
    if isinstance(params, list):
        new_params: Any = [_replace_self_annotation(item, owner_cls) for item in params]
        params_same = all(
            new is old for new, old in zip(new_params, params, strict=True)
        )
    else:
        new_params = _replace_self_annotation(params, owner_cls)
        params_same = new_params is params
    new_return = _replace_self_annotation(return_type, owner_cls)
    if params_same and new_return is return_type:
        return annotation
    return operator.getitem(origin, (new_params, new_return))


# --- Adapter Construction & Lazy Iterators ---


class _ValidatorLike(Protocol):
    def validate_python(self, value: Any, /) -> Any: ...


def _get_validator(annotation: Any) -> _ValidatorLike | None:
    try:
        return _cached_adapter(annotation)
    except TypeError:
        return _build_adapter(annotation)


@lru_cache(maxsize=_ADAPTER_CACHE_SIZE)
def _cached_adapter(annotation: Any) -> _ValidatorLike | None:
    return _build_adapter(annotation)


def _build_adapter(annotation: Any) -> _ValidatorLike | None:
    if annotation in (inspect.Parameter.empty, Any, object, _UNRESOLVED_ANNOTATION):
        return None
    base = annotation
    while get_origin(base) is Annotated:
        base = get_args(base)[0]
    is_model = isinstance(base, type) and issubclass(base, BaseModel)
    typing_ext = sys.modules.get("typing_extensions")
    ext_is_typeddict = getattr(typing_ext, "is_typeddict", None)
    is_typed_dict = is_typeddict(base) or (
        callable(ext_is_typeddict) and bool(ext_is_typeddict(base))
    )
    is_struct = not is_model and (is_typed_dict or dataclasses.is_dataclass(base))
    try:
        if is_model or is_struct:
            adapter: TypeAdapter[Any] = TypeAdapter(annotation)
        else:
            adapter = TypeAdapter(annotation, config=_DEFAULT_ADAPTER_CONFIG)
    except PydanticSchemaGenerationError:
        if is_struct and getattr(base, "__pydantic_config__", None) is None:
            return _build_struct_validator_proxy(annotation, base)
        return None
    except Exception:
        return None
    return adapter if getattr(adapter, "pydantic_complete", True) else None


def _build_struct_validator_proxy(
    annotation: Any, base: Any
) -> _ArbitraryTypeStructValidator | None:
    try:
        wrapped: Any = types.GenericAlias(tuple, (annotation,))
        adapter: TypeAdapter[Any] = TypeAdapter(wrapped, config=_DEFAULT_ADAPTER_CONFIG)
    except Exception:
        return None
    if not getattr(adapter, "pydantic_complete", True):
        return None
    title = getattr(base, "__name__", str(annotation))
    return _ArbitraryTypeStructValidator(adapter, title)


class _ArbitraryTypeStructValidator:
    """Single-element tuple proxy enabling arbitrary_types_allowed on std structs.

    Pydantic v2 rejects ``config=ConfigDict(arbitrary_types_allowed=True)`` on a
    top-level stdlib ``dataclass``/``TypedDict`` ``TypeAdapter`` unless the class
    itself defines ``__pydantic_config__``. Wrapping the type as ``tuple[T]``
    applies the config without mutating the user's class, and stripping the
    leading ``0`` from validation error locations keeps error paths identical.
    """

    __slots__ = ("_adapter", "_title")

    def __init__(self, adapter: TypeAdapter[Any], title: str) -> None:
        self._adapter = adapter
        self._title = title

    def validate_python(self, value: Any, /) -> Any:
        try:
            return self._adapter.validate_python((value,))[0]
        except ValidationError as exc:
            raise _unwrap_tuple_validation_error(exc, self._title) from None


def _unwrap_tuple_validation_error(exc: ValidationError, title: str) -> ValidationError:
    raw_errors = exc.errors(include_url=False)
    standard: list[InitErrorDetails] = []
    for err in raw_errors:
        loc = err["loc"]
        detail: InitErrorDetails = {
            "type": err["type"],
            "loc": loc[1:] if loc and loc[0] == 0 else loc,
            "input": err["input"],
        }
        if "ctx" in err:
            detail["ctx"] = err["ctx"]
        standard.append(detail)
    try:
        return ValidationError.from_exception_data(title, standard)
    except KeyError:
        custom: list[InitErrorDetails] = [
            {
                "type": PydanticCustomError(err["type"], "{msg}", {"msg": err["msg"]}),
                "loc": (
                    err["loc"][1:] if err["loc"] and err["loc"][0] == 0 else err["loc"]
                ),
                "input": err["input"],
            }
            for err in raw_errors
        ]
        return ValidationError.from_exception_data(title, custom)


class _ValidatingIterator(Iterator[Any]):
    """Lazy proxy translating Pydantic ValidatorIterator errors during consumption."""

    __slots__ = ("_inner", "_error_cls", "_context", "_node_name", "_step_path")

    def __init__(
        self,
        inner: Iterator[Any],
        *,
        error_cls: type[InputValidationError | OutputValidationError],
        context: str,
        node_name: str | None,
        step_path: str | None = None,
    ) -> None:
        self._inner = inner
        self._error_cls = error_cls
        self._context = context
        self._node_name = node_name
        self._step_path = step_path

    def __iter__(self) -> _ValidatingIterator:
        return self

    def __next__(self) -> Any:
        try:
            return next(self._inner)
        except ValidationError as exc:
            message = f"{self._context}: {exc}" if self._context else str(exc)
            raise self._error_cls(
                message, node_name=self._node_name, step_path=self._step_path
            ) from exc

    def __repr__(self) -> str:
        return repr(self._inner)


__all__ = [
    "PydanticValidationMiddleware",
    "clear_validation_cache",
    "get_type_adapter",
    "validate_value",
]
