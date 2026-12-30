"""Layer 1a (internal): Shared freezing, validation, signature, and NodePath helpers."""

from __future__ import annotations

import functools
import inspect
import math
import sys
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Final, TypeAlias, cast
from urllib.parse import quote

from immutables import Map as FrozenMap

from streamlet.exceptions import FlowDefinitionError

NodePath: TypeAlias = tuple[str, ...]

EMPTY_MAPPING: Final[FrozenMap[Any, Any]] = FrozenMap()
UNCATCHABLE_ERRORS: Final[tuple[type[Exception], ...]] = (FlowDefinitionError,)

PATH_ROUTE_DECISION: Final[str] = "$route"
PATH_ROUTE_DEFAULT: Final[str] = "r*"
PATH_EACH_WILDCARD: Final[str] = "e*"
PATH_LOOP_WILDCARD: Final[str] = "i*"

_POSITIONAL_KINDS: Final[tuple[object, ...]] = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


# --- Formatting & Node-Path Helpers ---


def qualified_name(obj: Any) -> str:
    """Return a deterministic ``module.qualname`` string for ``obj`` or its type."""
    module = getattr(obj, "__module__", None) or type(obj).__module__
    qualname = getattr(obj, "__qualname__", None) or type(obj).__qualname__
    return f"{module}.{qualname}"


def format_node_path(segments: NodePath) -> str:
    """Render a canonical ``NodePath`` tuple as a ``/``-prefixed string."""
    if not isinstance(segments, tuple):
        raise FlowDefinitionError(
            f"node_path segments must be a tuple, got {type(segments).__name__}"
        )
    if not segments:
        return "/"
    for segment in segments:
        if not isinstance(segment, str) or not segment or "/" in segment:
            raise FlowDefinitionError(f"Invalid node_path segment: {segment!r}")
    return "/" + "/".join(segments)


def sequence_segment(index: int) -> str:
    """Return canonical ``Sequence`` segment ``s{index}``."""
    return f"s{index}"


def parallel_segment(index: int) -> str:
    """Return canonical ``Parallel`` segment ``p{index}``."""
    return f"p{index}"


def each_segment(index: int) -> str:
    """Return canonical ``Each`` item segment ``e{index}``."""
    return f"e{index}"


def loop_segment(index: int) -> str:
    """Return canonical ``Loop`` iteration segment ``i{index}``."""
    return f"i{index}"


def route_branch_segment(index: int) -> str:
    """Return canonical ``Route`` branch segment ``r{index}``."""
    return f"r{index}"


def node_segment(name: str) -> str:
    """Return bijectively escaped leaf node segment ``@{name}``."""
    return f"@{quote(name, safe='-._~')}"


# --- Immutability & Snapshot Freezing ---


def freeze_mapping(
    mapping: Mapping[Any, Any] | None, *, recursive: bool = True
) -> FrozenMap[Any, Any]:
    """Return an immutable ``immutables.Map`` snapshot of ``mapping``."""
    if mapping is None or mapping is EMPTY_MAPPING:
        return EMPTY_MAPPING
    if type(mapping) is FrozenMap and not recursive:
        return mapping
    checked = _require_mapping(mapping)
    if not checked:
        return EMPTY_MAPPING
    if not recursive:
        return checked if isinstance(checked, FrozenMap) else FrozenMap(checked)
    return cast(FrozenMap[Any, Any], _freeze_nested_mappings(checked))


def freeze_node_mapping(mapping: Mapping[Any, Any] | None) -> FrozenMap[Any, Any]:
    """Deeply freeze mappings and nested lists/sets/bytearrays for node metadata."""
    checked = _require_mapping(mapping)
    if not checked:
        return EMPTY_MAPPING
    return FrozenMap({key: _freeze_node_value(value) for key, value in checked.items()})


# --- Scalar, String, Exception & Tag Validation ---


def require_non_empty_str(label: str, value: Any) -> None:
    """Ensure ``value`` is a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise FlowDefinitionError(f"{label} must be a non-empty string")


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


def validate_exception_types(
    exc_types: Any, *, field_name: str, error_cls: type[Exception]
) -> None:
    """Validate that ``exc_types`` is a non-empty tuple of ``Exception`` subclasses."""
    if isinstance(exc_types, type) and issubclass(exc_types, Exception):
        raise error_cls(
            f"{field_name} must be a non-empty tuple of Exception classes "
            f"(hint: wrap a single class as ({exc_types.__name__},))"
        )
    if not isinstance(exc_types, tuple) or not exc_types:
        raise error_cls(f"{field_name} must be a non-empty tuple of Exception classes")
    for exc_type in exc_types:
        if not (isinstance(exc_type, type) and issubclass(exc_type, Exception)):
            raise error_cls(
                f"{field_name} must contain Exception classes: {exc_type!r}"
            )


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


# --- Signature Inspection, Callable Validation & Attribution ---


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
    return 1 if (required_pos == 1 or positional or has_var_pos) else 0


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


def _require_mapping(mapping: Any) -> Mapping[Any, Any] | None:
    if mapping is None or type(mapping) is dict or type(mapping) is FrozenMap:
        return cast(Mapping[Any, Any] | None, mapping)
    if not isinstance(mapping, Mapping):
        raise TypeError(f"Expected a Mapping, got {type(mapping).__name__}")
    return mapping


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


def _freeze_node_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return FrozenMap(
            {key: _freeze_node_value(item_value) for key, item_value in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_node_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_node_value(item) for item in value)
    if isinstance(value, bytearray):
        return bytes(value)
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
