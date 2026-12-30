"""Layer 1a (internal): Shared freezing, validation, signature, and error helpers."""

from __future__ import annotations

import functools
import inspect
import math
import sys
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Final, cast

from immutables import Map as FrozenMap

from streamlet.exceptions import (
    FlowDefinitionError,
    _exception_group_children,
    _flatten_exception_group,
    _is_exception_retryable,
    _safe_str,
)

EMPTY_MAPPING: Final[FrozenMap[Any, Any]] = FrozenMap()

UNCATCHABLE_ERRORS: Final[tuple[type[Exception], ...]] = (FlowDefinitionError,)

_POSITIONAL_KINDS: Final[tuple[object, ...]] = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


# --- Formatting & Exception Helpers (shared with exceptions.py) ---


safe_str = _safe_str
exception_group_children = _exception_group_children
flatten_exception_group = _flatten_exception_group
is_exception_retryable = _is_exception_retryable


def qualified_name(obj: Any) -> str:
    """Return a deterministic ``module.qualname`` string for ``obj`` or its type."""
    module = getattr(obj, "__module__", None) or type(obj).__module__
    qualname = getattr(obj, "__qualname__", None) or type(obj).__qualname__
    return f"{module}.{qualname}"


def contains_uncatchable_error(exc: BaseException) -> bool:
    """Return ``True`` if ``exc`` or any leaf in its group is uncatchable."""
    return any(
        isinstance(leaf, UNCATCHABLE_ERRORS) for leaf in flatten_exception_group(exc)
    )


# --- Immutability & Snapshot Freezing ---


def require_mapping(mapping: Any) -> Mapping[Any, Any] | None:
    """Validate that ``mapping`` is either ``None`` or a ``Mapping``."""
    if mapping is None or type(mapping) is dict or type(mapping) is FrozenMap:
        return cast(Mapping[Any, Any] | None, mapping)
    if not isinstance(mapping, Mapping):
        raise TypeError(f"Expected a Mapping, got {type(mapping).__name__}")
    return mapping


def freeze_mapping(
    mapping: Mapping[Any, Any] | None, *, recursive: bool = True
) -> FrozenMap[Any, Any]:
    """Return an immutable ``immutables.Map`` snapshot of ``mapping``."""
    if mapping is None or mapping is EMPTY_MAPPING:
        return EMPTY_MAPPING
    if not recursive and type(mapping) is FrozenMap:
        return mapping
    checked = require_mapping(mapping)
    if not checked:
        return EMPTY_MAPPING
    if not recursive:
        return checked if isinstance(checked, FrozenMap) else FrozenMap(checked)
    return cast(FrozenMap[Any, Any], _freeze_nested_mappings(checked))


# --- Scalar & Tag Validation ---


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


def validate_non_negative_finite(name: str, value: Any) -> float:
    """Validate that ``value`` is a finite real number ``>= 0``."""
    return _validate_finite_float(name, value, positive=False)


def validate_positive_finite(name: str, value: Any) -> float:
    """Validate that ``value`` is a finite real number ``> 0``."""
    return _validate_finite_float(name, value, positive=True)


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


# --- Signature Inspection, Callable Validation & Binding ---


def unwrap_callable(fn: Any) -> Any:
    """Unwrap nested ``staticmethod`` wrappers while preserving ``partial``."""
    while isinstance(fn, staticmethod):
        fn = fn.__func__
    return fn


def _unwrap_callable_target(fn: Any) -> Any:
    while isinstance(fn, (staticmethod, functools.partial)):
        fn = fn.__func__ if isinstance(fn, staticmethod) else fn.func
    return fn


def is_generator_callable(fn: Any) -> bool:
    """Return ``True`` if ``fn`` (or its ``__call__``) is a generator function."""
    target = _unwrap_callable_target(fn)
    if inspect.isgeneratorfunction(target) or inspect.isasyncgenfunction(target):
        return True
    if not inspect.isroutine(target) and not isinstance(target, type):
        call_method = type(target).__call__
        return inspect.isgeneratorfunction(call_method) or inspect.isasyncgenfunction(
            call_method
        )
    return False


def is_async_callable(fn: Any) -> bool:
    """Return ``True`` if ``fn`` (or its ``__call__``) is a coroutine callable."""
    target = _unwrap_callable_target(fn)
    return inspect.iscoroutinefunction(target) or (
        not inspect.isroutine(target)
        and not isinstance(target, type)
        and inspect.iscoroutinefunction(type(target).__call__)
    )


def inspect_signature(
    fn: Callable[..., Any], *, node_name: str | None = None
) -> inspect.Signature:
    """Inspect ``fn``'s signature safely across Python 3.10-3.14."""
    try:
        if sys.version_info >= (3, 14):
            import annotationlib

            return inspect.signature(
                fn, annotation_format=annotationlib.Format.FORWARDREF
            )
        return inspect.signature(fn)
    except (ValueError, TypeError) as exc:
        label = node_name or getattr(fn, "__qualname__", type(fn).__qualname__)
        raise FlowDefinitionError(
            f"Cannot inspect signature for {label!r}: {exc}",
            node_name=node_name,
        ) from exc


def validate_fallback_arity(fallback: Any, *, node_name: str | None = None) -> int:
    """Validate a node ``fallback`` callable and return its call arity (0 or 1)."""
    target = unwrap_callable(fallback)
    if not callable(target):
        raise FlowDefinitionError(
            f"Node fallback must be callable, got {type(target).__name__!r}",
            node_name=node_name,
        )
    if is_generator_callable(target):
        raise FlowDefinitionError(
            f"Node fallback does not support generator function {target!r}",
            node_name=node_name,
        )
    sig = inspect_signature(target, node_name=node_name)
    params = tuple(sig.parameters.values())
    required_kwonly = [
        param.name
        for param in params
        if param.kind is inspect.Parameter.KEYWORD_ONLY
        and param.default is inspect.Parameter.empty
    ]
    if required_kwonly:
        raise FlowDefinitionError(
            f"Node fallback has unsupported required keyword-only parameter "
            f"{required_kwonly[0]!r}; fallback must accept 0 arguments or "
            "1 positional ErrorRecord argument",
            node_name=node_name,
        )
    positional = [param for param in params if param.kind in _POSITIONAL_KINDS]
    required_pos = sum(
        1 for param in positional if param.default is inspect.Parameter.empty
    )
    if required_pos >= 2:
        raise FlowDefinitionError(
            f"Node fallback requires {required_pos} positional arguments; "
            "fallback must accept 0 arguments or 1 positional ErrorRecord argument",
            node_name=node_name,
        )
    has_var_pos = any(
        param.kind is inspect.Parameter.VAR_POSITIONAL for param in params
    )
    if required_pos == 1 or positional or has_var_pos:
        return 1
    return 0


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
        (param.name for param in params if param.kind is inspect.Parameter.VAR_KEYWORD),
        None,
    )
    if var_kw_name is None or not kwargs:
        return bind_fn(*args, **kwargs)
    pos_only = {
        param.name
        for param in params
        if param.kind is inspect.Parameter.POSITIONAL_ONLY
    }
    pos_only_kwargs = {key: value for key, value in kwargs.items() if key in pos_only}
    if not pos_only_kwargs:
        return bind_fn(*args, **kwargs)
    rest_kwargs = {key: value for key, value in kwargs.items() if key not in pos_only}
    bound = bind_fn(*args, **rest_kwargs)
    existing = dict(bound.arguments.get(var_kw_name, ()))
    bound.arguments[var_kw_name] = {
        key: (pos_only_kwargs[key] if key in pos_only_kwargs else existing[key])
        for key in kwargs
        if key in pos_only_kwargs or key in existing
    }
    return bound


def attach_streamlet_note(
    exc: BaseException,
    *,
    node_name: str | None,
    node_path: str,
    attempt: int | None = None,
    run_id: str,
) -> None:
    """Attach a one-time Streamlet attribution note on Python 3.11+."""
    add_note = getattr(exc, "add_note", None)
    if not callable(add_note):
        return
    notes = getattr(exc, "__notes__", ())
    if any(isinstance(note, str) and note.startswith("[streamlet]") for note in notes):
        return
    if node_name is None:
        note = f"[streamlet] path={node_path!r} (run_id={run_id})"
    else:
        note = (
            f"[streamlet] node={node_name!r} path={node_path!r} "
            f"(attempt={attempt}, run_id={run_id})"
        )
    try:
        add_note(note)
    except Exception:
        return


# --- Private Helpers ---


def _freeze_nested_mappings(value: Any) -> Any:
    if isinstance(value, FrozenMap):
        changed = False
        frozen_items: dict[Any, Any] = {}
        for key, item_value in value.items():
            frozen_value = _freeze_nested_mappings(item_value)
            if frozen_value is not item_value:
                changed = True
            frozen_items[key] = frozen_value
        return FrozenMap(frozen_items) if changed else value
    if isinstance(value, Mapping):
        return FrozenMap(
            {
                key: _freeze_nested_mappings(item_value)
                for key, item_value in value.items()
            }
        )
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


def _parse_tag(item: Any) -> str:
    if not isinstance(item, str):
        raise TypeError(f"each tag must be a str, got {type(item).__name__}")
    if not item.strip():
        raise ValueError("tag cannot be empty or whitespace-only")
    return item
