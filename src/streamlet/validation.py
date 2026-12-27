"""Built-in Pydantic v2 runtime input/output validation middleware."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import warnings
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import lru_cache
from typing import (
    Annotated,
    Any,
    Final,
    ForwardRef,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from streamlet.exceptions import InputValidationError, OutputValidationError
from streamlet.ir import extract_subflow_expr, inspect_signature
from streamlet.spi import NextCall, NodeCall

__all__ = [
    "PydanticValidationMiddleware",
    "clear_adapter_cache",
    "get_type_adapter",
    "validate_value",
]

_ADAPTER_CACHE_SIZE: Final[int] = 1024
_DEFAULT_ADAPTER_CONFIG: Final[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)
_WARNED_UNRESOLVABLE: set[tuple[str, str]] = set()


class _UnresolvableMarker:
    __slots__ = ()


_UNRESOLVABLE: Final[_UnresolvableMarker] = _UnresolvableMarker()


class _AnnotationHolder:
    pass


def _supports_adapter_config(annotation: Any) -> bool:
    base = annotation
    while get_origin(base) is Annotated:
        base = get_args(base)[0]
    if isinstance(base, type) and issubclass(base, BaseModel):
        return False
    return not (is_typeddict(base) or dataclasses.is_dataclass(base))


def _build_adapter(annotation: Any) -> TypeAdapter[Any] | None:
    if annotation in (inspect.Parameter.empty, Any, object, _UNRESOLVABLE):
        return None
    try:
        if _supports_adapter_config(annotation):
            adapter: TypeAdapter[Any] = TypeAdapter(
                annotation, config=_DEFAULT_ADAPTER_CONFIG
            )
        else:
            adapter = TypeAdapter(annotation)
    except Exception:
        return None
    return adapter if getattr(adapter, "pydantic_complete", True) else None


@lru_cache(maxsize=_ADAPTER_CACHE_SIZE)
def _cached_adapter(annotation: Any) -> TypeAdapter[Any] | None:
    return _build_adapter(annotation)


def get_type_adapter(annotation: Any) -> TypeAdapter[Any] | None:
    """Return a cached Pydantic :class:`TypeAdapter` for ``annotation``, or ``None``."""
    try:
        return _cached_adapter(annotation)
    except TypeError:
        return _build_adapter(annotation)


def clear_adapter_cache() -> None:
    """Clear the Pydantic ``TypeAdapter`` cache and warning deduplication set."""
    _cached_adapter.cache_clear()
    _WARNED_UNRESOLVABLE.clear()


def _callable_label(fn: Any, node_name: str | None = None) -> str:
    if node_name:
        return node_name
    qualname = getattr(fn, "__qualname__", None)
    if isinstance(qualname, str) and qualname:
        return qualname
    return type(fn).__qualname__


def _unwrap_callable(fn: Any) -> Any:
    target = fn
    while True:
        if isinstance(target, functools.partial):
            target = target.func
        elif isinstance(target, staticmethod):
            target = target.__func__
        elif hasattr(target, "__wrapped__"):
            unwrapped = inspect.unwrap(target)
            if unwrapped is target:
                return target
            target = unwrapped
        else:
            return target


def _hint_target(fn: Callable[..., Any]) -> Any:
    target = _unwrap_callable(fn)
    if isinstance(target, type):
        if issubclass(target, BaseModel):
            return target
        init_fn = target.__init__
        if init_fn is object.__init__:
            return (
                _unwrap_callable(target.__new__)
                if target.__new__ is not object.__new__
                else None
            )
        return _unwrap_callable(init_fn)
    if inspect.isroutine(target):
        return target
    if not callable(target):
        return None
    return _unwrap_callable(target.__call__)


def _uses_init_hints(fn: Callable[..., Any]) -> bool:
    target = _unwrap_callable(fn)
    return (
        isinstance(target, type)
        and not issubclass(target, BaseModel)
        and target.__init__ is not object.__init__
    )


def _extract_globals(target: Any) -> dict[str, Any] | None:
    target_globals = getattr(target, "__globals__", None)
    return target_globals if isinstance(target_globals, dict) else None


def _warn_unresolvable(fn_name: str, raw_annotation: str, exc: Exception) -> None:
    cache_key = (fn_name, raw_annotation)
    if cache_key not in _WARNED_UNRESOLVABLE:
        _WARNED_UNRESOLVABLE.add(cache_key)
        warnings.warn(
            f"Pydantic skipped unresolvable forward ref {raw_annotation!r} "
            f"on {fn_name}: {exc}",
            RuntimeWarning,
            stacklevel=4,
        )


def _resolve_single_annotation(
    raw: Any, globalns: dict[str, Any] | None, fn_name: str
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
        return get_type_hints(holder, globalns=globalns, include_extras=True)["v"]
    except Exception as exc:
        _warn_unresolvable(fn_name, str(raw_str), exc)
        return _UNRESOLVABLE


def _resolve_hints(
    fn: Callable[..., Any],
    signature: inspect.Signature,
    *,
    node_name: str | None = None,
) -> dict[str, Any]:
    target = _hint_target(fn)
    if target is None:
        return {}
    try:
        resolved = dict(get_type_hints(target, include_extras=True))
    except Exception:
        globalns = _extract_globals(target)
        fn_name = _callable_label(target, node_name)
        resolved = {
            name: _resolve_single_annotation(param.annotation, globalns, fn_name)
            for name, param in signature.parameters.items()
            if param.annotation is not inspect.Parameter.empty
        }
        if signature.return_annotation is not inspect.Parameter.empty:
            resolved["return"] = _resolve_single_annotation(
                signature.return_annotation, globalns, fn_name
            )
    if _uses_init_hints(fn):
        resolved.pop("return", None)
    return resolved


def validate_value(
    value: Any,
    annotation: Any,
    *,
    is_output: bool = False,
    context: str = "",
    node_name: str | None = None,
) -> Any:
    """Validate and coerce ``value`` against ``annotation`` using Pydantic v2."""
    adapter = get_type_adapter(annotation)
    if adapter is None:
        return value
    try:
        return adapter.validate_python(value)
    except ValidationError as exc:
        error_cls = OutputValidationError if is_output else InputValidationError
        message = f"{context}: {exc}" if context else str(exc)
        raise error_cls(message, node_name=node_name) from exc


def _should_skip(value: Any, skip_value: Callable[[Any], bool] | None) -> bool:
    return skip_value is not None and skip_value(value)


def _validate_param(
    param: inspect.Parameter,
    raw_value: Any,
    annotation: Any,
    fn_name: str,
    skip_value: Callable[[Any], bool] | None,
    node_name: str | None = None,
) -> Any:
    def _validate_one(value: Any, context: str) -> Any:
        if _should_skip(value, skip_value):
            return value
        return validate_value(value, annotation, context=context, node_name=node_name)

    if param.kind is inspect.Parameter.VAR_POSITIONAL:
        return tuple(
            _validate_one(item, f"{fn_name}(*{param.name}[{index}])")
            for index, item in enumerate(raw_value)
        )
    if param.kind is inspect.Parameter.VAR_KEYWORD:
        return {
            key: _validate_one(val, f"{fn_name}(**{param.name}[{key!r}])")
            for key, val in raw_value.items()
        }
    return _validate_one(raw_value, f"{fn_name}({param.name})")


def _bind_inputs(
    signature: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> inspect.BoundArguments:
    params = tuple(signature.parameters.values())
    var_kw_name = next(
        (p.name for p in params if p.kind is inspect.Parameter.VAR_KEYWORD),
        None,
    )
    if var_kw_name is None or not kwargs:
        return signature.bind(*args, **kwargs)
    pos_only = {p.name for p in params if p.kind is inspect.Parameter.POSITIONAL_ONLY}
    pos_only_kwargs = {k: v for k, v in kwargs.items() if k in pos_only}
    if not pos_only_kwargs:
        return signature.bind(*args, **kwargs)
    rest_kwargs = {k: v for k, v in kwargs.items() if k not in pos_only}
    bound = signature.bind(*args, **rest_kwargs)
    existing = dict(bound.arguments.get(var_kw_name, ()))
    bound.arguments[var_kw_name] = {
        key: (pos_only_kwargs[key] if key in pos_only_kwargs else existing[key])
        for key in kwargs
        if key in pos_only_kwargs or key in existing
    }
    return bound


def _validate_inputs(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    skip_value: Callable[[Any], bool] | None,
    *,
    node_name: str | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    signature = inspect_signature(fn, node_name=node_name)
    fn_name = _callable_label(fn, node_name)
    try:
        bound = _bind_inputs(signature, args, kwargs)
    except TypeError as exc:
        raise InputValidationError(
            f"Binding failed for {fn_name}: {exc}", node_name=node_name
        ) from exc
    hints = _resolve_hints(fn, signature, node_name=node_name)
    for name, raw_value in list(bound.arguments.items()):
        if name in hints:
            param = signature.parameters[name]
            bound.arguments[name] = _validate_param(
                param, raw_value, hints[name], fn_name, skip_value, node_name
            )
    return bound.args, dict(bound.kwargs)


def _validate_output(
    fn: Callable[..., Any],
    value: Any,
    skip_value: Callable[[Any], bool] | None,
    *,
    node_name: str | None = None,
) -> Any:
    if _should_skip(value, skip_value):
        return value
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

    def __init__(
        self,
        *,
        validate_outputs: bool = True,
        skip_value: Callable[[Any], bool] | None = None,
    ) -> None:
        self._validate_outputs = validate_outputs
        self._skip_value = skip_value

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Validate inputs before ``call_next`` and outputs afterward."""
        if call.spec.meta.get("validate") is False:
            return await call_next(call)
        node_name = call.spec.name
        validated_args, validated_kwargs = _validate_inputs(
            call.spec.fn,
            call.args,
            call.kwargs,
            self._skip_value,
            node_name=node_name,
        )
        result = await call_next(
            replace(call, args=validated_args, kwargs=validated_kwargs)
        )
        if not self._validate_outputs or extract_subflow_expr(result) is not None:
            return result
        return _validate_output(
            call.spec.fn, result, self._skip_value, node_name=node_name
        )
