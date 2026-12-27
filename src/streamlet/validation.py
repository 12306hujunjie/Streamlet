"""Built-in Pydantic v2 runtime input/output validation middleware."""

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
from dataclasses import replace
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

from streamlet._primitives import (
    bind_signature,
    freeze_mapping,
    inspect_signature,
    validate_bool,
)
from streamlet.exceptions import InputValidationError, OutputValidationError
from streamlet.ir import extract_subflow_expr
from streamlet.spi import NextCall, NodeCall

__all__ = [
    "PydanticValidationMiddleware",
    "clear_adapter_cache",
    "get_type_adapter",
    "validate_value",
]

_ADAPTER_CACHE_SIZE: Final[int] = 1024
_REFLECTION_CACHE_SIZE: Final[int] = _ADAPTER_CACHE_SIZE
_DEFAULT_ADAPTER_CONFIG: Final[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)
_TYPING_SELF: Final[Any] = getattr(typing, "Self", None)
_WARNED_UNRESOLVABLE: OrderedDict[tuple[str, str], None] = OrderedDict()
_WARNED_LOCK: Final = threading.RLock()
_ReflectionEntry: TypeAlias = tuple[
    weakref.ref[Any], inspect.Signature, Mapping[str, Any]
]
_REFLECTION_CACHE: OrderedDict[int, _ReflectionEntry] = OrderedDict()
_REFLECTION_LOCK: Final = threading.RLock()


class _UnresolvableMarker:
    __slots__ = ()


_UNRESOLVABLE: Final[_UnresolvableMarker] = _UnresolvableMarker()


class _AnnotationHolder:
    pass


class _ValidatorLike(Protocol):
    def validate_python(self, value: Any, /) -> Any: ...


def _unwrap_annotated(annotation: Any) -> Any:
    base = annotation
    while get_origin(base) is Annotated:
        base = get_args(base)[0]
    return base


def _is_typeddict(tp: Any) -> bool:
    if is_typeddict(tp):
        return True
    te = sys.modules.get("typing_extensions")
    te_check = getattr(te, "is_typeddict", None)
    return bool(te_check(tp)) if callable(te_check) else False


def _strip_zero_loc(loc: tuple[int | str, ...]) -> tuple[int | str, ...]:
    return loc[1:] if loc and loc[0] == 0 else loc


def _strip_leading_zero_error(exc: ValidationError, title: str) -> ValidationError:
    raw_errors = exc.errors(include_url=False)
    standard: list[InitErrorDetails] = []
    for err in raw_errors:
        detail: InitErrorDetails = {
            "type": err["type"],
            "loc": _strip_zero_loc(err["loc"]),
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
                "loc": _strip_zero_loc(err["loc"]),
                "input": err["input"],
            }
            for err in raw_errors
        ]
        return ValidationError.from_exception_data(title, custom)


class _TupleProxyAdapter:
    """Single-element tuple proxy enabling arbitrary_types_allowed on std structs."""

    __slots__ = ("_adapter", "_title")

    def __init__(self, adapter: TypeAdapter[Any], title: str) -> None:
        self._adapter = adapter
        self._title = title

    def validate_python(self, value: Any, /) -> Any:
        try:
            return self._adapter.validate_python((value,))[0]
        except ValidationError as exc:
            raise _strip_leading_zero_error(exc, self._title) from None


def _build_tuple_proxy(annotation: Any, base: Any) -> _TupleProxyAdapter | None:
    try:
        wrapped: Any = types.GenericAlias(tuple, (annotation,))
        adapter: TypeAdapter[Any] = TypeAdapter(wrapped, config=_DEFAULT_ADAPTER_CONFIG)
    except Exception:
        return None
    if not getattr(adapter, "pydantic_complete", True):
        return None
    title = getattr(base, "__name__", str(annotation))
    return _TupleProxyAdapter(adapter, title)


def _build_adapter(annotation: Any) -> _ValidatorLike | None:
    if annotation in (inspect.Parameter.empty, Any, object, _UNRESOLVABLE):
        return None
    base = _unwrap_annotated(annotation)
    is_model = isinstance(base, type) and issubclass(base, BaseModel)
    is_struct = not is_model and (_is_typeddict(base) or dataclasses.is_dataclass(base))
    try:
        if is_model or is_struct:
            adapter: TypeAdapter[Any] = TypeAdapter(annotation)
        else:
            adapter = TypeAdapter(annotation, config=_DEFAULT_ADAPTER_CONFIG)
    except PydanticSchemaGenerationError:
        if is_struct and getattr(base, "__pydantic_config__", None) is None:
            return _build_tuple_proxy(annotation, base)
        return None
    except Exception:
        return None
    return adapter if getattr(adapter, "pydantic_complete", True) else None


@lru_cache(maxsize=_ADAPTER_CACHE_SIZE)
def _cached_adapter(annotation: Any) -> _ValidatorLike | None:
    return _build_adapter(annotation)


def _get_validator(annotation: Any) -> _ValidatorLike | None:
    try:
        return _cached_adapter(annotation)
    except TypeError:
        return _build_adapter(annotation)


def get_type_adapter(annotation: Any) -> TypeAdapter[Any] | None:
    """Return a cached Pydantic :class:`TypeAdapter` for ``annotation``, or ``None``.

    Plain ``TypedDict`` and ``dataclass`` types containing custom arbitrary-type
    fields are validated via an internal tuple-proxy adapter, so this helper
    returns ``None`` for them; use :func:`validate_value` as the authoritative
    validation entry point.
    """
    validator = _get_validator(annotation)
    return validator if isinstance(validator, TypeAdapter) else None


def clear_adapter_cache() -> None:
    """Clear the Pydantic adapter, reflection, and warning deduplication caches."""
    _cached_adapter.cache_clear()
    with _WARNED_LOCK:
        stale_warned = list(_WARNED_UNRESOLVABLE.items())
        _WARNED_UNRESOLVABLE.clear()
    stale_warned.clear()
    with _REFLECTION_LOCK:
        stale = list(_REFLECTION_CACHE.values())
        _REFLECTION_CACHE.clear()
    stale.clear()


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


def _uses_default_basemodel_init(target: type[Any]) -> bool:
    return (
        issubclass(target, BaseModel)
        and getattr(target, "__init__", None) is BaseModel.__init__
    )


def _hint_target(unwrapped: Any) -> Any:
    if isinstance(unwrapped, type):
        if _uses_default_basemodel_init(unwrapped):
            return unwrapped
        if not issubclass(unwrapped, BaseModel) and _has_explicit_signature(unwrapped):
            return unwrapped
        init_fn: Any = getattr(unwrapped, "__init__", None)
        if init_fn is object.__init__:
            new_fn: Any = getattr(unwrapped, "__new__", None)
            return _unwrap_callable(new_fn) if new_fn is not object.__new__ else None
        return _unwrap_callable(init_fn)
    if _has_explicit_signature(unwrapped) or inspect.isroutine(unwrapped):
        return unwrapped
    if not callable(unwrapped):
        return None
    return _unwrap_callable(unwrapped.__call__)


def _extract_globals(target: Any) -> dict[str, Any] | None:
    target_globals = getattr(target, "__globals__", None)
    if isinstance(target_globals, dict):
        return target_globals
    func = getattr(target, "__func__", None)
    if func is not None:
        func_globals = getattr(func, "__globals__", None)
        if isinstance(func_globals, dict):
            return func_globals
    mod_name = getattr(target, "__module__", None)
    if isinstance(mod_name, str):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            return vars(mod)
    return None


def _candidate_owner_class(candidate: Any) -> type[Any] | None:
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


def _member_matches_fn(attr: Any, raw_fn: Any, *, unwrap: bool) -> bool:
    if attr is raw_fn:
        return True
    if isinstance(attr, (classmethod, staticmethod)):
        inner = attr.__func__
        return inner is raw_fn or (unwrap and _unwrap_callable(inner) is raw_fn)
    return unwrap and inspect.isfunction(attr) and _unwrap_callable(attr) is raw_fn


def _is_lexically_enclosed_by(raw_fn: Any, cls: type[Any]) -> bool:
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


def _defining_class(owner: type[Any], raw_fn: Any) -> type[Any] | None:
    if isinstance(raw_fn, type) and raw_fn in owner.__mro__:
        return raw_fn
    for unwrap in (False, True):
        for cls in reversed(owner.__mro__):
            if _is_lexically_enclosed_by(raw_fn, cls) and any(
                _member_matches_fn(val, raw_fn, unwrap=unwrap)
                for val in cls.__dict__.values()
            ):
                return cls
    return None


def _mro_enclosing_classes(owner: type[Any], raw_fn: Any) -> tuple[type[Any], ...]:
    definer = _defining_class(owner, raw_fn)
    if definer is None:
        return ()
    outers: list[type[Any]] = []
    seen_qualnames: set[str] = {definer.__qualname__}
    for cls in reversed(owner.__mro__):
        if (
            cls is not definer
            and cls.__qualname__ not in seen_qualnames
            and _is_lexically_enclosed_by(definer, cls)
        ):
            seen_qualnames.add(cls.__qualname__)
            outers.append(cls)
    outers.sort(key=lambda cls: len(cls.__qualname__))
    return (*outers, definer)


def _resolve_module_classes(
    parts: list[str], namespace: dict[str, Any]
) -> tuple[type[Any], ...]:
    current: Any = namespace
    classes: list[type[Any]] = []
    for name in parts:
        current = (
            current.get(name) if current is namespace else getattr(current, name, None)
        )
        if not isinstance(current, type):
            return ()
        classes.append(current)
    return tuple(classes)


def _resolve_module_enclosing(
    raw_fn: Any, parts: list[str], owner: type[Any] | None
) -> tuple[type[Any], ...]:
    namespace = _extract_globals(raw_fn)
    if namespace is None:
        return ()
    resolved = _resolve_module_classes(parts, namespace)
    if not resolved or owner is None:
        return resolved
    definer = _defining_class(owner, raw_fn)
    if definer is not None and definer is not resolved[-1]:
        return (*resolved[:-1], definer)
    return resolved


def _enclosing_classes(raw_fn: Any, owner: type[Any] | None) -> tuple[type[Any], ...]:
    qualname = getattr(raw_fn, "__qualname__", None)
    if isinstance(qualname, str):
        parts = qualname.split(".")[:-1]
        if not parts:
            return ()
        if "<locals>" not in parts:
            resolved = _resolve_module_enclosing(raw_fn, parts, owner)
            if resolved:
                return resolved
    return () if owner is None else _mro_enclosing_classes(owner, raw_fn)


def _extract_type_params(target: Any, owner: type[Any] | None) -> dict[str, Any] | None:
    raw_fn = getattr(target, "__func__", target)
    params: dict[str, Any] = {}
    for cls in _enclosing_classes(raw_fn, owner):
        for tp in getattr(cls, "__type_params__", ()):
            params[tp.__name__] = tp
    for tp in getattr(raw_fn, "__type_params__", ()):
        params[tp.__name__] = tp
    return params or None


def _is_self_type(annotation: Any) -> bool:
    if _TYPING_SELF is not None and annotation is _TYPING_SELF:
        return True
    te = sys.modules.get("typing_extensions")
    return te is not None and annotation is getattr(te, "Self", _UNRESOLVABLE)


def _substitute_callable_self(
    annotation: Any, origin: Any, args: tuple[Any, ...], owner_cls: type[Any]
) -> Any:
    if len(args) != 2:
        return annotation
    params, ret = args
    if isinstance(params, list):
        new_params: Any = [_substitute_self(p, owner_cls) for p in params]
        params_same = all(
            new is old for new, old in zip(new_params, params, strict=True)
        )
    else:
        new_params = _substitute_self(params, owner_cls)
        params_same = new_params is params
    new_ret = _substitute_self(ret, owner_cls)
    if params_same and new_ret is ret:
        return annotation
    return operator.getitem(origin, (new_params, new_ret))


def _substitute_self(annotation: Any, owner_cls: type[Any]) -> Any:
    if _is_self_type(annotation):
        return owner_cls
    origin = get_origin(annotation)
    args = get_args(annotation) if origin is not None else ()
    if origin is None or not args:
        return annotation
    if origin is Annotated:
        inner = _substitute_self(args[0], owner_cls)
        if inner is args[0]:
            return annotation
        return operator.getitem(Annotated, (inner, *args[1:]))
    if origin is Callable:
        return _substitute_callable_self(annotation, origin, args, owner_cls)
    new_args = tuple(_substitute_self(arg, owner_cls) for arg in args)
    if all(new is old for new, old in zip(new_args, args, strict=True)):
        return annotation
    if origin is types.UnionType or origin is typing.Union:
        return (
            new_args[0]
            if len(new_args) == 1
            else operator.getitem(typing.Union, new_args)
        )
    return operator.getitem(origin, new_args[0] if len(new_args) == 1 else new_args)


def _warn_unresolvable(fn_name: str, raw_annotation: str, exc: Exception) -> None:
    cache_key = (fn_name, raw_annotation)
    should_warn = False
    evicted: tuple[tuple[str, str], None] | None = None
    with _WARNED_LOCK:
        if cache_key not in _WARNED_UNRESOLVABLE:
            if len(_WARNED_UNRESOLVABLE) >= _ADAPTER_CACHE_SIZE:
                evicted = _WARNED_UNRESOLVABLE.popitem(last=False)
            _WARNED_UNRESOLVABLE[cache_key] = None
            should_warn = True
    del evicted
    if should_warn:
        warnings.warn(
            f"Pydantic skipped unresolvable forward ref {raw_annotation!r} "
            f"on {fn_name}: {exc}",
            RuntimeWarning,
            stacklevel=4,
        )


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
        _warn_unresolvable(fn_name, str(raw_str), exc)
        return _UNRESOLVABLE


def _merge_resolved_hints(
    target: Any,
    signature: inspect.Signature,
    raw_hints: Mapping[str, Any],
    *,
    localns: dict[str, Any] | None = None,
    node_name: str,
) -> dict[str, Any]:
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
    return resolved


def _resolve_hints(
    fn: Callable[..., Any],
    signature: inspect.Signature,
    *,
    node_name: str,
) -> dict[str, Any]:
    unwrapped = _unwrap_callable(fn)
    target = _hint_target(unwrapped)
    if target is None:
        return {}
    owner_cls = next(
        (
            owner
            for candidate in (target, unwrapped, fn)
            if (owner := _candidate_owner_class(candidate)) is not None
        ),
        None,
    )
    localns = _extract_type_params(target, owner_cls)
    raw_hints: Mapping[str, Any] = {}
    if not (
        _has_explicit_signature(target)
        and not (isinstance(target, type) and _uses_default_basemodel_init(target))
    ):
        try:
            raw_hints = get_type_hints(target, localns=localns, include_extras=True)
        except Exception:
            raw_hints = {}
    resolved = _merge_resolved_hints(
        target, signature, raw_hints, localns=localns, node_name=node_name
    )
    if (
        isinstance(unwrapped, type)
        and (issubclass(unwrapped, BaseModel) or not _has_explicit_signature(unwrapped))
        and getattr(unwrapped, "__init__", None) is not object.__init__
    ):
        resolved.pop("return", None)
    if owner_cls is not None:
        resolved = {
            name: _substitute_self(ann, owner_cls) for name, ann in resolved.items()
        }
    return resolved


def _get_callable_schema(
    fn: Callable[..., Any], *, node_name: str
) -> tuple[inspect.Signature, Mapping[str, Any]]:
    fn_id = id(fn)
    with _REFLECTION_LOCK:
        cached = _REFLECTION_CACHE.get(fn_id)
        if cached is not None and cached[0]() is fn:
            _REFLECTION_CACHE.move_to_end(fn_id)
            return cached[1], cached[2]
    signature = inspect_signature(fn, node_name=node_name)
    hints = freeze_mapping(
        _resolve_hints(fn, signature, node_name=node_name), recursive=False
    )
    if _UNRESOLVABLE not in hints.values():

        def _evict(dead_ref: weakref.ref[Any], key: int = fn_id) -> None:
            dropped: _ReflectionEntry | None = None
            with _REFLECTION_LOCK:
                current = _REFLECTION_CACHE.get(key)
                if current is not None and current[0] is dead_ref:
                    dropped = _REFLECTION_CACHE.pop(key, None)
            del dropped

        try:
            ref = weakref.ref(fn, _evict)
        except TypeError:
            pass
        else:
            evicted: list[_ReflectionEntry | None] = []
            with _REFLECTION_LOCK:
                evicted.append(_REFLECTION_CACHE.pop(fn_id, None))
                _REFLECTION_CACHE[fn_id] = (ref, signature, hints)
                while len(_REFLECTION_CACHE) > _REFLECTION_CACHE_SIZE:
                    _, oldest = _REFLECTION_CACHE.popitem(last=False)
                    evicted.append(oldest)
            evicted.clear()
    return signature, hints


def _is_validator_iterator(value: Any) -> bool:
    cls = type(value)
    return cls.__name__ == "ValidatorIterator" and cls.__module__.startswith(
        "pydantic_core"
    )


class _ValidatingIterator(Iterator[Any]):
    """Lazy proxy translating Pydantic ValidatorIterator errors during consumption."""

    __slots__ = ("_inner", "_error_cls", "_context", "_node_name")

    def __init__(
        self,
        inner: Iterator[Any],
        *,
        error_cls: type[InputValidationError | OutputValidationError],
        context: str,
        node_name: str | None,
    ) -> None:
        self._inner = inner
        self._error_cls = error_cls
        self._context = context
        self._node_name = node_name

    def __iter__(self) -> _ValidatingIterator:
        return self

    def __next__(self) -> Any:
        try:
            return next(self._inner)
        except ValidationError as exc:
            message = f"{self._context}: {exc}" if self._context else str(exc)
            raise self._error_cls(message, node_name=self._node_name) from exc

    def __repr__(self) -> str:
        return repr(self._inner)


def validate_value(
    value: Any,
    annotation: Any,
    *,
    is_output: bool = False,
    context: str = "",
    node_name: str | None = None,
) -> Any:
    """Validate and coerce ``value`` against ``annotation`` using Pydantic v2."""
    validator = _get_validator(annotation)
    if validator is None:
        return value
    error_cls: type[InputValidationError | OutputValidationError] = (
        OutputValidationError if is_output else InputValidationError
    )
    try:
        validated = validator.validate_python(value)
    except ValidationError as exc:
        message = f"{context}: {exc}" if context else str(exc)
        raise error_cls(message, node_name=node_name) from exc
    if _is_validator_iterator(validated):
        return _ValidatingIterator(
            validated,
            error_cls=error_cls,
            context=context,
            node_name=node_name,
        )
    return validated


def _validate_param(
    param: inspect.Parameter,
    raw_value: Any,
    annotation: Any,
    node_name: str,
) -> Any:
    if param.kind is inspect.Parameter.VAR_POSITIONAL:
        return tuple(
            validate_value(
                item,
                annotation,
                context=f"{node_name}(*{param.name}[{index}])",
                node_name=node_name,
            )
            for index, item in enumerate(raw_value)
        )
    if param.kind is inspect.Parameter.VAR_KEYWORD:
        return {
            key: validate_value(
                val,
                annotation,
                context=f"{node_name}(**{param.name}[{key!r}])",
                node_name=node_name,
            )
            for key, val in raw_value.items()
        }
    return validate_value(
        raw_value,
        annotation,
        context=f"{node_name}({param.name})",
        node_name=node_name,
    )


def _validate_inputs(
    signature: inspect.Signature,
    hints: Mapping[str, Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    node_name: str,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    try:
        bound = bind_signature(signature, args, kwargs)
    except TypeError as exc:
        raise InputValidationError(
            f"Binding failed for {node_name}: {exc}", node_name=node_name
        ) from exc
    for name, raw_value in list(bound.arguments.items()):
        if name in hints:
            param = signature.parameters[name]
            bound.arguments[name] = _validate_param(
                param, raw_value, hints[name], node_name
            )
    return bound.args, dict(bound.kwargs)


def _validate_output(
    signature: inspect.Signature,
    hints: Mapping[str, Any],
    value: Any,
    *,
    node_name: str,
) -> Any:
    if signature.return_annotation is inspect.Parameter.empty:
        return value
    return_annotation = hints.get("return", inspect.Parameter.empty)
    return validate_value(
        value,
        return_annotation,
        is_output=True,
        context=f"{node_name} -> return",
        node_name=node_name,
    )


class PydanticValidationMiddleware:
    """Built-in :class:`~streamlet.spi.Middleware` validating node inputs/outputs."""

    def __init__(self, *, validate_outputs: bool = True) -> None:
        self._validate_outputs = validate_bool("validate_outputs", validate_outputs)

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Validate inputs before ``call_next`` and outputs afterward."""
        if call.spec.meta.get("validate") is False:
            return await call_next(call)
        node_name = call.spec.name
        signature, hints = _get_callable_schema(call.spec.fn, node_name=node_name)
        validated_args, validated_kwargs = _validate_inputs(
            signature,
            hints,
            call.args,
            call.kwargs,
            node_name=node_name,
        )
        result = await call_next(
            replace(call, args=validated_args, kwargs=validated_kwargs)
        )
        if not self._validate_outputs or extract_subflow_expr(result) is not None:
            return result
        return _validate_output(signature, hints, result, node_name=node_name)
