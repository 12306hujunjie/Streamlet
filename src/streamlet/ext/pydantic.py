"""Optional Pydantic v2 validation plugin for Streamlet v3."""

from __future__ import annotations

import dataclasses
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

from streamlet.exceptions import InputValidationError, OutputValidationError
from streamlet.ir import extract_subflow_expr, inspect_signature
from streamlet.spi import NextCall, NodeCall, RuntimeBuilder, is_value_handle

try:
    from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
except ImportError as exc:  # pragma: no cover - exercised only without pydantic
    raise ImportError(
        "streamlet.ext.pydantic requires optional dependency 'pydantic>=2.11.7'; "
        "install with 'pip install streamlet-py[pydantic]'"
    ) from exc

__all__ = [
    "PydanticPlugin",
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


def _extract_globals(fn: Callable[..., Any]) -> dict[str, Any] | None:
    fn_globals = getattr(fn, "__globals__", None)
    if isinstance(fn_globals, dict):
        return fn_globals
    call_globals = getattr(type(fn).__call__, "__globals__", None)
    return call_globals if isinstance(call_globals, dict) else None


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
    fn: Callable[..., Any], signature: inspect.Signature
) -> dict[str, Any]:
    try:
        return get_type_hints(fn, include_extras=True)
    except Exception:
        globalns = _extract_globals(fn)
        fn_name = getattr(fn, "__qualname__", repr(fn))
        resolved = {
            name: _resolve_single_annotation(param.annotation, globalns, fn_name)
            for name, param in signature.parameters.items()
            if param.annotation is not inspect.Parameter.empty
        }
        if signature.return_annotation is not inspect.Parameter.empty:
            resolved["return"] = _resolve_single_annotation(
                signature.return_annotation, globalns, fn_name
            )
        return resolved


def validate_value(
    value: Any, annotation: Any, *, is_output: bool = False, context: str = ""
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
        raise error_cls(message) from exc


def _is_skipped_handle(
    value: Any, handle_predicate: Callable[[Any], bool] | None
) -> bool:
    return is_value_handle(value) or (
        handle_predicate is not None and handle_predicate(value)
    )


def _validate_param(
    param: inspect.Parameter,
    raw_value: Any,
    annotation: Any,
    fn_name: str,
    handle_predicate: Callable[[Any], bool] | None,
) -> Any:
    def _validate_one(value: Any, context: str) -> Any:
        if _is_skipped_handle(value, handle_predicate):
            return value
        return validate_value(value, annotation, context=context)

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


def _validate_inputs(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    handle_predicate: Callable[[Any], bool] | None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    signature = inspect_signature(fn)
    fn_name = getattr(fn, "__qualname__", repr(fn))
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError as exc:
        raise InputValidationError(f"Binding failed for {fn_name}: {exc}") from exc
    hints = _resolve_hints(fn, signature)
    for name, raw_value in list(bound.arguments.items()):
        if name in hints:
            param = signature.parameters[name]
            bound.arguments[name] = _validate_param(
                param, raw_value, hints[name], fn_name, handle_predicate
            )
    return bound.args, dict(bound.kwargs)


def _validate_output(
    fn: Callable[..., Any],
    value: Any,
    handle_predicate: Callable[[Any], bool] | None,
) -> Any:
    if _is_skipped_handle(value, handle_predicate):
        return value
    signature = inspect_signature(fn)
    if signature.return_annotation is inspect.Parameter.empty:
        return value
    return_annotation = _resolve_hints(fn, signature).get(
        "return", inspect.Parameter.empty
    )
    fn_name = getattr(fn, "__qualname__", repr(fn))
    return validate_value(
        value,
        return_annotation,
        is_output=True,
        context=f"{fn_name} -> return",
    )


class PydanticValidationMiddleware:
    """Optional :class:`~streamlet.spi.Middleware` validating node inputs/outputs."""

    def __init__(
        self,
        *,
        validate_outputs: bool = True,
        is_handle: Callable[[Any], bool] | None = None,
    ) -> None:
        self._validate_outputs = validate_outputs
        self._is_handle = is_handle

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Validate inputs before ``call_next`` and outputs afterward."""
        if call.spec.meta.get("validate") is False:
            return await call_next(call)
        validated_args, validated_kwargs = _validate_inputs(
            call.spec.fn, call.args, call.kwargs, self._is_handle
        )
        result = await call_next(
            replace(call, args=validated_args, kwargs=validated_kwargs)
        )
        if not self._validate_outputs or extract_subflow_expr(result) is not None:
            return result
        return _validate_output(call.spec.fn, result, self._is_handle)


class PydanticPlugin:
    """Convenience :class:`~streamlet.spi.Plugin` mounting per-attempt validation."""

    def __init__(
        self,
        *,
        validate_outputs: bool = True,
        is_handle: Callable[[Any], bool] | None = None,
    ) -> None:
        self._middleware = PydanticValidationMiddleware(
            validate_outputs=validate_outputs, is_handle=is_handle
        )

    def configure(self, builder: RuntimeBuilder) -> None:
        """Attach :class:`PydanticValidationMiddleware` inside the retry loop."""
        builder.add_middleware(self._middleware, stage="attempt")
