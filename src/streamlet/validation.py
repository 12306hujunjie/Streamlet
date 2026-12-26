"""Pydantic v2 TypeAdapter validation helpers with LRU and negative caching.

This L2 module depends only on :mod:`streamlet.exceptions`,
:mod:`streamlet.ast`, the Python standard library, and ``pydantic`` (strictly
zero ``anyio``). It avoids passing ``config=`` to :class:`pydantic.TypeAdapter`
for ``BaseModel``, ``TypedDict``, and ``dataclass`` annotations so
``pytest -W error`` never encounters ``type-adapter-config-unused`` warnings.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Mapping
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

from streamlet.ast import inspect_signature
from streamlet.exceptions import InputValidationError, OutputValidationError

__all__ = [
    "clear_adapter_cache",
    "get_type_adapter",
    "validate_call_args",
    "validate_return_value",
    "validate_value",
]

_ADAPTER_CACHE_SIZE: Final[int] = 1024
_DEFAULT_ADAPTER_CONFIG: Final[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)


class _UnresolvableMarker:
    """Sentinel representing an unresolvable forward-reference annotation."""

    __slots__ = ()


_UNRESOLVABLE: Final[_UnresolvableMarker] = _UnresolvableMarker()


class _AnnotationHolder:
    """Minimal dummy object used to resolve one string annotation at a time."""


def _is_typed_dict_type(candidate: Any) -> bool:
    """Return ``True`` for both stdlib and ``typing_extensions`` ``TypedDict``s."""
    if is_typeddict(candidate):
        return True
    return (
        isinstance(candidate, type)
        and issubclass(candidate, dict)
        and hasattr(candidate, "__required_keys__")
        and hasattr(candidate, "__optional_keys__")
    )


def _unwrap_annotated(annotation: Any) -> Any:
    """Strip outer ``typing.Annotated`` wrappers to inspect the target type."""
    current = annotation
    while get_origin(current) is Annotated:
        current = get_args(current)[0]
    return current


def _supports_adapter_config(annotation: Any) -> bool:
    """Return ``False`` for types that reject ``TypeAdapter(..., config=...)``."""
    base = _unwrap_annotated(annotation)
    if isinstance(base, type) and issubclass(base, BaseModel):
        return False
    if _is_typed_dict_type(base):
        return False
    return not dataclasses.is_dataclass(base)


def _build_adapter(annotation: Any) -> TypeAdapter[Any] | None:
    """Construct a complete ``TypeAdapter`` or return ``None`` if non-adaptable."""
    if (
        annotation is inspect.Parameter.empty
        or annotation is Any
        or annotation is object
        or annotation is _UNRESOLVABLE
    ):
        return None
    try:
        adapter: TypeAdapter[Any] = (
            TypeAdapter(annotation, config=_DEFAULT_ADAPTER_CONFIG)
            if _supports_adapter_config(annotation)
            else TypeAdapter(annotation)
        )
    except Exception:
        return None
    if not getattr(adapter, "pydantic_complete", True):
        return None
    return adapter


@lru_cache(maxsize=_ADAPTER_CACHE_SIZE)
def _cached_adapter(annotation: Any) -> TypeAdapter[Any] | None:
    return _build_adapter(annotation)


def get_type_adapter(annotation: Any) -> TypeAdapter[Any] | None:
    """Return a cached :class:`pydantic.TypeAdapter` for ``annotation``, or ``None``.

    Caches both valid adapters and negative results (``None`` for ``Any``,
    ``Parameter.empty``, unresolvable forward references, or non-adaptable
    annotations) in an LRU cache of size 1024. Unhashable annotations bypass
    the LRU cache safely.

    Args:
        annotation: Runtime type annotation to adapt.

    Returns:
        A complete :class:`pydantic.TypeAdapter`, or ``None`` when no runtime
        validation applies.
    """
    try:
        return _cached_adapter(annotation)
    except TypeError:
        return _build_adapter(annotation)


def clear_adapter_cache() -> None:
    """Clear the internal :class:`pydantic.TypeAdapter` LRU cache."""
    _cached_adapter.cache_clear()


def _extract_globals(fn: Callable[..., Any]) -> dict[str, Any] | None:
    globs = getattr(fn, "__globals__", None)
    if isinstance(globs, dict):
        return globs
    call_globs = getattr(type(fn).__call__, "__globals__", None)
    return call_globs if isinstance(call_globs, dict) else None


def _resolve_single_annotation(
    raw: Any,
    globalns: dict[str, Any] | None,
) -> Any:
    """Resolve one string or ``ForwardRef`` annotation using ``globalns``."""
    if isinstance(raw, ForwardRef):
        raw_str: Any = raw.__forward_arg__
    elif isinstance(raw, str):
        raw_str = raw
    elif type(raw).__name__ == "ForwardRef" and hasattr(raw, "__forward_arg__"):
        raw_str = raw.__forward_arg__
    else:
        return raw

    holder = _AnnotationHolder()
    holder.__annotations__ = {"v": raw_str}
    try:
        return get_type_hints(holder, globalns=globalns, include_extras=True)["v"]
    except Exception:
        return _UNRESOLVABLE


def _resolve_callable_hints(
    fn: Callable[..., Any],
    sig: inspect.Signature,
) -> dict[str, Any]:
    """Resolve parameter and return annotations for ``fn`` without failing on refs."""
    try:
        return get_type_hints(fn, include_extras=True)
    except Exception:
        globalns = _extract_globals(fn)
        resolved: dict[str, Any] = {}
        for name, param in sig.parameters.items():
            if param.annotation is not inspect.Parameter.empty:
                resolved[name] = _resolve_single_annotation(param.annotation, globalns)
        if sig.return_annotation is not inspect.Parameter.empty:
            resolved["return"] = _resolve_single_annotation(
                sig.return_annotation, globalns
            )
        return resolved


def validate_value(
    value: Any,
    annotation: Any,
    *,
    is_output: bool = False,
    context: str = "",
) -> Any:
    """Validate ``value`` against ``annotation`` using a cached ``TypeAdapter``.

    Args:
        value: Runtime value to validate and coerce.
        annotation: Target type annotation (may be ``Any`` or ``Parameter.empty``).
        is_output: When ``True``, raises :class:`OutputValidationError` on
            mismatch; otherwise raises :class:`InputValidationError`.
        context: Optional diagnostic prefix included in the error message.

    Returns:
        The validated (and possibly coerced) value, or ``value`` unchanged if
        ``annotation`` has no applicable adapter.

    Raises:
        InputValidationError: When ``is_output`` is ``False`` and validation fails.
        OutputValidationError: When ``is_output`` is ``True`` and validation fails.
    """
    adapter = get_type_adapter(annotation)
    if adapter is None:
        return value
    try:
        return adapter.validate_python(value)
    except ValidationError as exc:
        error_cls = OutputValidationError if is_output else InputValidationError
        prefix = f"{context}: " if context else ""
        raise error_cls(f"{prefix}{exc}") from exc


def validate_call_args(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Bind and validate call arguments against ``fn``'s parameter annotations.

    Args:
        fn: Target callable whose signature and annotations are inspected.
        args: Positional call arguments.
        kwargs: Keyword call arguments.

    Returns:
        A ``(validated_args, validated_kwargs)`` tuple ready to pass to ``fn``.

    Raises:
        InputValidationError: If argument binding fails or any parameter fails
            Pydantic validation.
    """
    sig = inspect_signature(fn)
    try:
        bound = sig.bind(*args, **kwargs)
    except TypeError as exc:
        raise InputValidationError(
            f"Argument binding failed for {getattr(fn, '__qualname__', repr(fn))}: "
            f"{exc}"
        ) from exc

    hints = _resolve_callable_hints(fn, sig)
    if not hints:
        return bound.args, dict(bound.kwargs)

    fn_name = getattr(fn, "__qualname__", repr(fn))
    for name, raw_val in list(bound.arguments.items()):
        if name not in hints:
            continue
        ann = hints[name]
        param = sig.parameters[name]
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            bound.arguments[name] = tuple(
                validate_value(
                    item,
                    ann,
                    is_output=False,
                    context=f"{fn_name}(*{name}[{idx}])",
                )
                for idx, item in enumerate(raw_val)
            )
        elif param.kind is inspect.Parameter.VAR_KEYWORD:
            bound.arguments[name] = {
                k: validate_value(
                    v,
                    ann,
                    is_output=False,
                    context=f"{fn_name}(**{name}[{k!r}])",
                )
                for k, v in raw_val.items()
            }
        else:
            bound.arguments[name] = validate_value(
                raw_val,
                ann,
                is_output=False,
                context=f"{fn_name}({name})",
            )

    return bound.args, dict(bound.kwargs)


def validate_return_value(fn: Callable[..., Any], value: Any) -> Any:
    """Validate ``value`` against ``fn``'s return annotation when declared.

    Pass-through when ``fn`` has no return annotation. Validates ``-> None``
    strictly when declared.

    Args:
        fn: Target callable whose return annotation is inspected.
        value: Return value produced by ``fn``.

    Returns:
        Validated return value.

    Raises:
        OutputValidationError: If ``value`` fails return annotation validation.
    """
    sig = inspect_signature(fn)
    if sig.return_annotation is inspect.Parameter.empty:
        return value
    hints = _resolve_callable_hints(fn, sig)
    fn_name = getattr(fn, "__qualname__", repr(fn))
    return validate_value(
        value,
        hints.get("return", inspect.Parameter.empty),
        is_output=True,
        context=f"{fn_name} -> return",
    )
