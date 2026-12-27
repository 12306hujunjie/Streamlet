"""Built-in Pydantic v2 runtime input/output validation middleware."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import sys
import threading
import types
import typing
import warnings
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

from streamlet.exceptions import InputValidationError, OutputValidationError
from streamlet.ir import (
    bind_signature,
    extract_subflow_expr,
    inspect_signature,
    validate_bool,
)
from streamlet.spi import NextCall, NodeCall

__all__ = [
    "PydanticValidationMiddleware",
    "clear_adapter_cache",
    "get_type_adapter",
    "validate_value",
]

_ADAPTER_CACHE_SIZE: Final[int] = 1024
_DEFAULT_ADAPTER_CONFIG: Final[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)
_TYPING_SELF: Final[Any] = getattr(typing, "Self", None)
_WARNED_UNRESOLVABLE: OrderedDict[tuple[str, str], None] = OrderedDict()
_WARNED_LOCK: Final[threading.Lock] = threading.Lock()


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


def _supports_adapter_config(annotation: Any) -> bool:
    base = _unwrap_annotated(annotation)
    if isinstance(base, type) and issubclass(base, BaseModel):
        return False
    return not (is_typeddict(base) or dataclasses.is_dataclass(base))


def _is_unconfigured_std_struct(annotation: Any) -> bool:
    base = _unwrap_annotated(annotation)
    if isinstance(base, type) and issubclass(base, BaseModel):
        return False
    if not (is_typeddict(base) or dataclasses.is_dataclass(base)):
        return False
    return getattr(base, "__pydantic_config__", None) is None


def _strip_leading_zero_error(exc: ValidationError, title: str) -> ValidationError:
    raw_errors = exc.errors(include_url=False)
    standard: list[InitErrorDetails] = []
    for err in raw_errors:
        loc = err["loc"]
        stripped_loc = loc[1:] if loc and loc[0] == 0 else loc
        detail: InitErrorDetails = {
            "type": err["type"],
            "loc": stripped_loc,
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
                "loc": err["loc"][1:]
                if err["loc"] and err["loc"][0] == 0
                else err["loc"],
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


def _build_tuple_proxy(annotation: Any) -> _TupleProxyAdapter | None:
    try:
        wrapped: Any = types.GenericAlias(tuple, (annotation,))
        adapter: TypeAdapter[Any] = TypeAdapter(wrapped, config=_DEFAULT_ADAPTER_CONFIG)
    except Exception:
        return None
    if not getattr(adapter, "pydantic_complete", True):
        return None
    base = _unwrap_annotated(annotation)
    title = getattr(base, "__name__", str(annotation))
    return _TupleProxyAdapter(adapter, title)


def _build_adapter(annotation: Any) -> _ValidatorLike | None:
    if annotation in (inspect.Parameter.empty, Any, object, _UNRESOLVABLE):
        return None
    try:
        if _supports_adapter_config(annotation):
            adapter: TypeAdapter[Any] = TypeAdapter(
                annotation, config=_DEFAULT_ADAPTER_CONFIG
            )
        else:
            adapter = TypeAdapter(annotation)
    except PydanticSchemaGenerationError:
        if _is_unconfigured_std_struct(annotation):
            return _build_tuple_proxy(annotation)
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
    """Return a cached Pydantic :class:`TypeAdapter` for ``annotation``, or ``None``."""
    validator = _get_validator(annotation)
    return validator if isinstance(validator, TypeAdapter) else None


def clear_adapter_cache() -> None:
    """Clear the Pydantic ``TypeAdapter`` cache and warning deduplication set."""
    _cached_adapter.cache_clear()
    with _WARNED_LOCK:
        _WARNED_UNRESOLVABLE.clear()


def _callable_label(fn: Any, node_name: str | None = None) -> str:
    if node_name:
        return node_name
    qualname = getattr(fn, "__qualname__", None)
    if isinstance(qualname, str) and qualname:
        return qualname
    return type(fn).__qualname__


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


def _hint_target(fn: Callable[..., Any]) -> Any:
    target = _unwrap_callable(fn)
    if isinstance(target, type):
        if _uses_default_basemodel_init(target):
            return target
        if not issubclass(target, BaseModel) and _has_explicit_signature(target):
            return target
        init_fn: Any = getattr(target, "__init__", None)
        if init_fn is object.__init__:
            new_fn: Any = getattr(target, "__new__", None)
            return _unwrap_callable(new_fn) if new_fn is not object.__new__ else None
        return _unwrap_callable(init_fn)
    if _has_explicit_signature(target):
        return target
    if inspect.isroutine(target):
        return target
    if not callable(target):
        return None
    return _unwrap_callable(target.__call__)


def _uses_init_hints(fn: Callable[..., Any]) -> bool:
    target = _unwrap_callable(fn)
    if not isinstance(target, type):
        return False
    if not issubclass(target, BaseModel) and _has_explicit_signature(target):
        return False
    return getattr(target, "__init__", None) is not object.__init__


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


def _resolve_owner_class(fn: Any, target: Any) -> type[Any] | None:
    for candidate in (target, _unwrap_callable(fn), fn):
        bound_self = getattr(candidate, "__self__", None)
        if bound_self is not None:
            return bound_self if isinstance(bound_self, type) else type(bound_self)
        if isinstance(candidate, type):
            return candidate
    return None


def _collect_owner_classes(fn: Any, target: Any) -> list[type[Any]]:
    owners: list[type[Any]] = []
    for candidate in (fn, _unwrap_callable(fn), target):
        bound_self = getattr(candidate, "__self__", None)
        if bound_self is not None:
            cls: type[Any] = (
                bound_self if isinstance(bound_self, type) else type(bound_self)
            )
        elif isinstance(candidate, type):
            cls = candidate
        elif not inspect.isroutine(candidate):
            cls = type(candidate)
        else:
            continue
        if cls not in owners:
            owners.append(cls)
    return owners


def _extract_type_params(fn: Any, target: Any) -> dict[str, Any] | None:
    params: dict[str, Any] = {}
    for owner in _collect_owner_classes(fn, target):
        for cls in reversed(owner.__mro__):
            for tp in getattr(cls, "__type_params__", ()):
                params[tp.__name__] = tp
    for obj in (fn, _unwrap_callable(fn), target, getattr(target, "__func__", None)):
        for tp in getattr(obj, "__type_params__", ()):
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
    return origin[(new_params, new_ret)]


def _substitute_self(annotation: Any, owner_cls: type[Any]) -> Any:
    if _is_self_type(annotation):
        return owner_cls
    origin = get_origin(annotation)
    args = get_args(annotation) if origin is not None else ()
    if origin is None or not args:
        return annotation
    if origin is Annotated:
        inner = _substitute_self(args[0], owner_cls)
        return annotation if inner is args[0] else annotation.copy_with((inner,))
    if origin is Callable:
        return _substitute_callable_self(annotation, origin, args, owner_cls)
    new_args = tuple(_substitute_self(arg, owner_cls) for arg in args)
    if all(new is old for new, old in zip(new_args, args, strict=True)):
        return annotation
    if origin is types.UnionType or origin is typing.Union:
        return typing.Union.__getitem__(new_args)
    if hasattr(annotation, "copy_with"):
        return annotation.copy_with(new_args)
    return origin[new_args[0]] if len(new_args) == 1 else origin[new_args]


def _warn_unresolvable(fn_name: str, raw_annotation: str, exc: Exception) -> None:
    cache_key = (fn_name, raw_annotation)
    should_warn = False
    with _WARNED_LOCK:
        if cache_key not in _WARNED_UNRESOLVABLE:
            if len(_WARNED_UNRESOLVABLE) >= _ADAPTER_CACHE_SIZE:
                _WARNED_UNRESOLVABLE.popitem(last=False)
            _WARNED_UNRESOLVABLE[cache_key] = None
            should_warn = True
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


def _resolve_signature_hints(
    target: Any,
    signature: inspect.Signature,
    *,
    localns: dict[str, Any] | None = None,
    node_name: str | None = None,
) -> dict[str, Any]:
    globalns = _extract_globals(target)
    fn_name = _callable_label(target, node_name)
    resolved = {
        name: _resolve_single_annotation(param.annotation, globalns, localns, fn_name)
        for name, param in signature.parameters.items()
        if param.annotation is not inspect.Parameter.empty
    }
    if signature.return_annotation is not inspect.Parameter.empty:
        resolved["return"] = _resolve_single_annotation(
            signature.return_annotation, globalns, localns, fn_name
        )
    return resolved


def _resolve_from_type_hints(
    target: Any,
    signature: inspect.Signature,
    raw_hints: Mapping[str, Any],
    *,
    localns: dict[str, Any] | None = None,
    node_name: str | None = None,
) -> dict[str, Any]:
    globalns = _extract_globals(target)
    fn_name = _callable_label(target, node_name)
    resolved = {
        name: raw_hints[name] for name in signature.parameters if name in raw_hints
    }
    for name, param in signature.parameters.items():
        if name not in resolved and param.annotation is not inspect.Parameter.empty:
            resolved[name] = _resolve_single_annotation(
                param.annotation, globalns, localns, fn_name
            )
    if "return" in raw_hints:
        resolved["return"] = raw_hints["return"]
    elif signature.return_annotation is not inspect.Parameter.empty:
        resolved["return"] = _resolve_single_annotation(
            signature.return_annotation, globalns, localns, fn_name
        )
    return resolved


def _resolve_hints(
    fn: Callable[..., Any],
    signature: inspect.Signature,
    *,
    node_name: str | None = None,
) -> dict[str, Any]:
    target = _hint_target(fn)
    if target is None:
        return {}
    localns = _extract_type_params(fn, target)
    if _has_explicit_signature(target) and not (
        isinstance(target, type) and _uses_default_basemodel_init(target)
    ):
        resolved = _resolve_signature_hints(
            target, signature, localns=localns, node_name=node_name
        )
    else:
        try:
            raw_hints = get_type_hints(target, localns=localns, include_extras=True)
        except Exception:
            resolved = _resolve_signature_hints(
                target, signature, localns=localns, node_name=node_name
            )
        else:
            resolved = _resolve_from_type_hints(
                target, signature, raw_hints, localns=localns, node_name=node_name
            )
    if _uses_init_hints(fn):
        resolved.pop("return", None)
    owner_cls = _resolve_owner_class(fn, target)
    if owner_cls is not None:
        resolved = {
            name: _substitute_self(ann, owner_cls) for name, ann in resolved.items()
        }
    return resolved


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
    fn_name: str,
    node_name: str | None = None,
) -> Any:
    if param.kind is inspect.Parameter.VAR_POSITIONAL:
        return tuple(
            validate_value(
                item,
                annotation,
                context=f"{fn_name}(*{param.name}[{index}])",
                node_name=node_name,
            )
            for index, item in enumerate(raw_value)
        )
    if param.kind is inspect.Parameter.VAR_KEYWORD:
        return {
            key: validate_value(
                val,
                annotation,
                context=f"{fn_name}(**{param.name}[{key!r}])",
                node_name=node_name,
            )
            for key, val in raw_value.items()
        }
    return validate_value(
        raw_value,
        annotation,
        context=f"{fn_name}({param.name})",
        node_name=node_name,
    )


def _validate_inputs(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    node_name: str | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    signature = inspect_signature(fn, node_name=node_name)
    fn_name = _callable_label(fn, node_name)
    try:
        bound = bind_signature(signature, args, kwargs)
    except TypeError as exc:
        raise InputValidationError(
            f"Binding failed for {fn_name}: {exc}", node_name=node_name
        ) from exc
    hints = _resolve_hints(fn, signature, node_name=node_name)
    for name, raw_value in list(bound.arguments.items()):
        if name in hints:
            param = signature.parameters[name]
            bound.arguments[name] = _validate_param(
                param, raw_value, hints[name], fn_name, node_name
            )
    return bound.args, dict(bound.kwargs)


def _validate_output(
    fn: Callable[..., Any],
    value: Any,
    *,
    node_name: str | None = None,
) -> Any:
    signature = inspect_signature(fn, node_name=node_name)
    if signature.return_annotation is inspect.Parameter.empty:
        return value
    return_annotation = _resolve_hints(fn, signature, node_name=node_name).get(
        "return", inspect.Parameter.empty
    )
    fn_name = _callable_label(fn, node_name)
    return validate_value(
        value,
        return_annotation,
        is_output=True,
        context=f"{fn_name} -> return",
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
        validated_args, validated_kwargs = _validate_inputs(
            call.spec.fn,
            call.args,
            call.kwargs,
            node_name=node_name,
        )
        result = await call_next(
            replace(call, args=validated_args, kwargs=validated_kwargs)
        )
        if not self._validate_outputs or extract_subflow_expr(result) is not None:
            return result
        return _validate_output(call.spec.fn, result, node_name=node_name)
