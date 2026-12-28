"""Shared zero-business-logic primitives: freezing, validation, signatures, errors."""

from __future__ import annotations

import inspect
import math
import sys
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Final, cast

from immutables import Map as FrozenMap

from streamlet.exceptions import (
    FlowTimeoutError,
    InputValidationError,
    RetryExhaustedError,
    StreamletError,
    SyncAwaitableError,
    WiringError,
)

EMPTY_MAP: Final[FrozenMap[Any, Any]] = FrozenMap()

PASSTHROUGH_ERRORS: Final[tuple[type[Exception], ...]] = (
    WiringError,
    FlowTimeoutError,
)

_HARD_NON_RETRYABLE: Final[tuple[type[BaseException], ...]] = (
    WiringError,
    InputValidationError,
    FlowTimeoutError,
    RetryExhaustedError,
    SyncAwaitableError,
)


def ensure_exhaustive(
    table: Mapping[type[Any], Any], expected: tuple[type[Any], ...], label: str
) -> None:
    """Verify at import time that an AST dispatch table covers every expected type."""
    if set(table) != set(expected):
        raise AssertionError(
            f"{label} dispatch table mismatch: expected {len(expected)} types"
        )


def safe_str(obj: Any) -> str:
    """Convert ``obj`` to ``str``, isolating broken ``__str__`` implementations."""
    try:
        return str(obj)
    except Exception as exc:
        return f"<{type(obj).__name__}: __str__ raised {type(exc).__name__}>"


def exception_group_children(
    exc: BaseException,
) -> tuple[BaseException, ...] | None:
    """Return non-empty child exceptions of an exception group, or ``None``."""
    sub = getattr(exc, "exceptions", None)
    if isinstance(sub, tuple) and sub:
        return cast(tuple[BaseException, ...], sub)
    return None


def flatten_exception_group(exc: BaseException) -> list[BaseException]:
    """Flatten nested ``BaseExceptionGroup`` / ``ExceptionGroup`` into leaves."""
    flattened: list[BaseException] = []
    seen: set[int] = set()

    def _walk(current: BaseException) -> None:
        current_id = id(current)
        if current_id in seen:
            return
        seen.add(current_id)
        sub_exceptions = exception_group_children(current)
        if sub_exceptions is not None:
            for sub in sub_exceptions:
                _walk(sub)
            return
        flattened.append(current)

    _walk(exc)
    return flattened


def _freeze_nested_mappings(value: Any) -> Any:
    if isinstance(value, FrozenMap):
        changed = False
        frozen_items: dict[Any, Any] = {}
        for key, val in value.items():
            frozen_val = _freeze_nested_mappings(val)
            if frozen_val is not val:
                changed = True
            frozen_items[key] = frozen_val
        return FrozenMap(frozen_items) if changed else value
    if isinstance(value, Mapping):
        return FrozenMap(
            {key: _freeze_nested_mappings(val) for key, val in value.items()}
        )
    return value


def _freeze_ir_value(value: Any) -> Any:
    """Recursively freeze standard mutable containers inside IR config/meta."""
    if isinstance(value, Mapping):
        return FrozenMap({key: _freeze_ir_value(val) for key, val in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_ir_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_ir_value(item) for item in value)
    if isinstance(value, bytearray):
        return bytes(value)
    return value


def _require_mapping(mapping: Any) -> Mapping[Any, Any] | None:
    if mapping is None:
        return None
    if not isinstance(mapping, Mapping):
        raise TypeError(f"Expected a Mapping, got {type(mapping).__name__}")
    return mapping


def _freeze_ir_mapping(mapping: Mapping[Any, Any] | None) -> FrozenMap[Any, Any]:
    """Deeply freeze mappings and nested lists/sets/bytearrays for IR config/meta."""
    checked = _require_mapping(mapping)
    if not checked:
        return EMPTY_MAP
    return FrozenMap({key: _freeze_ir_value(val) for key, val in checked.items()})


def freeze_mapping(
    mapping: Mapping[Any, Any] | None, *, recursive: bool = True
) -> FrozenMap[Any, Any]:
    """Return an immutable ``immutables.Map`` snapshot of ``mapping``."""
    checked = _require_mapping(mapping)
    if not checked:
        return EMPTY_MAP
    if not recursive:
        return checked if isinstance(checked, FrozenMap) else FrozenMap(checked)
    return cast(FrozenMap[Any, Any], _freeze_nested_mappings(checked))


def _require_non_empty(label: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise WiringError(f"{label} must be a non-empty string")


def validate_bool(name: str, value: Any) -> bool:
    """Validate that ``value`` is strictly a ``bool``."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def validate_positive_int(name: str, value: Any) -> int:
    """Validate that ``value`` is a strict ``int >= 1`` (rejecting ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _validate_finite_float(name: str, value: Any, *, positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        numeric = float(value)
    except OverflowError:
        numeric = math.inf
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and numeric <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if not positive and numeric < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return 0.0 if numeric == 0.0 else numeric


def validate_non_negative_finite(name: str, value: Any) -> float:
    """Validate that ``value`` is a finite real number ``>= 0``."""
    return _validate_finite_float(name, value, positive=False)


def validate_positive_finite(name: str, value: Any) -> float:
    """Validate that ``value`` is a finite real number ``> 0``."""
    return _validate_finite_float(name, value, positive=True)


def _parse_tag(item: Any) -> str:
    if not isinstance(item, str):
        raise TypeError(f"each tag must be a str, got {type(item).__name__}")
    if not item.strip():
        raise ValueError("tag cannot be empty or whitespace-only")
    return item


def normalize_tags(tags: Iterable[str] | str | None) -> frozenset[str]:
    """Normalize a tag string or iterable of strings into a ``frozenset[str]``."""
    raw: Any = tags
    if raw is None:
        return frozenset()
    if isinstance(raw, str):
        return frozenset({_parse_tag(raw)})
    if isinstance(raw, (bytes, bytearray)) or not isinstance(raw, Iterable):
        raise TypeError(
            f"tags must be str/Iterable[str]/None, got {type(raw).__name__}"
        )
    return frozenset(_parse_tag(tag) for tag in raw)


def inspect_signature(
    fn: Callable[..., Any], *, node_name: str | None = None
) -> inspect.Signature:
    """Inspect ``fn``'s signature safely across Python 3.10–3.14."""
    try:
        if sys.version_info >= (3, 14):
            import annotationlib

            return inspect.signature(
                fn, annotation_format=annotationlib.Format.FORWARDREF
            )
        return inspect.signature(fn)
    except (ValueError, TypeError) as exc:
        label = node_name or getattr(fn, "__qualname__", type(fn).__qualname__)
        raise WiringError(
            f"Cannot inspect signature for {label!r}: {exc}",
            node_name=node_name,
        ) from exc


def bind_signature(
    signature: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    partial: bool = False,
) -> inspect.BoundArguments:
    """Bind ``args``/``kwargs`` to ``signature`` with ``POSITIONAL_ONLY + **kw``.

    Python routes keyword arguments whose name matches an omitted optional
    ``POSITIONAL_ONLY`` parameter into ``**kwargs``, whereas stdlib
    ``Signature.bind`` raises ``TypeError``. Separating those keys before
    binding keeps compile-time and validation binding faithful to runtime calls.
    """
    bind_fn = signature.bind_partial if partial else signature.bind
    params = tuple(signature.parameters.values())
    var_kw_name = next(
        (p.name for p in params if p.kind is inspect.Parameter.VAR_KEYWORD),
        None,
    )
    if var_kw_name is None or not kwargs:
        return bind_fn(*args, **kwargs)
    pos_only = {p.name for p in params if p.kind is inspect.Parameter.POSITIONAL_ONLY}
    pos_only_kwargs = {k: v for k, v in kwargs.items() if k in pos_only}
    if not pos_only_kwargs:
        return bind_fn(*args, **kwargs)
    rest_kwargs = {k: v for k, v in kwargs.items() if k not in pos_only}
    bound = bind_fn(*args, **rest_kwargs)
    existing = dict(bound.arguments.get(var_kw_name, ()))
    bound.arguments[var_kw_name] = {
        key: (pos_only_kwargs[key] if key in pos_only_kwargs else existing[key])
        for key in kwargs
        if key in pos_only_kwargs or key in existing
    }
    return bound


def _validate_exc_types(
    exc_types: Any, *, field_name: str, error_cls: type[Exception]
) -> None:
    if not isinstance(exc_types, tuple) or not exc_types:
        raise error_cls(f"{field_name} must be a non-empty tuple of Exception classes")
    for exc_type in exc_types:
        if not (isinstance(exc_type, type) and issubclass(exc_type, Exception)):
            raise error_cls(
                f"{field_name} must contain Exception classes: {exc_type!r}"
            )


def _is_explicitly_opted_in(
    exc: StreamletError, retry_on: tuple[type[Exception], ...]
) -> bool:
    return any(
        exc_type is not StreamletError
        and issubclass(exc_type, StreamletError)
        and isinstance(exc, exc_type)
        for exc_type in retry_on
    )


def _is_node_blocked(exc: BaseException, retry_on: tuple[type[Exception], ...]) -> bool:
    if not isinstance(exc, Exception) or isinstance(exc, _HARD_NON_RETRYABLE):
        return True
    if isinstance(exc, StreamletError) and not exc.retryable:
        return not _is_explicitly_opted_in(exc, retry_on)
    return getattr(exc, "retryable", None) is False


def _has_blocked_node(
    exc: BaseException,
    retry_on: tuple[type[Exception], ...],
    seen: set[int] | None = None,
) -> bool:
    visited = set() if seen is None else seen
    exc_id = id(exc)
    if exc_id in visited:
        return False
    visited.add(exc_id)
    if _is_node_blocked(exc, retry_on):
        return True
    sub_exceptions = exception_group_children(exc)
    if sub_exceptions is None:
        return False
    return any(_has_blocked_node(sub, retry_on, visited) for sub in sub_exceptions)


def is_exception_retryable(exc: BaseException) -> bool:
    """Return ``True`` when ``exc`` is retryable under default policy rules."""
    return not _has_blocked_node(exc, (Exception,))
