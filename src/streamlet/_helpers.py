"""Internal helpers: frozen mappings, node paths, argument and callable checks."""

from __future__ import annotations

import functools
import inspect
import math
import sys
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Final, TypeAlias
from urllib.parse import quote

from immutables import Map as FrozenMap

from streamlet.exceptions import FlowDefinitionError

NodePath: TypeAlias = tuple[str, ...]

EMPTY_MAPPING: Final[FrozenMap[Any, Any]] = FrozenMap()
PATH_ROUTE_DECISION: Final[str] = "$route"
PATH_LOOP_CONTROL: Final[str] = "$loop"
PATH_ROUTE_DEFAULT: Final[str] = "r*"

_POSITIONAL: Final[tuple[object, ...]] = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


def format_node_path(segments: NodePath) -> str:
    """Render ``("s0", "@a")`` as ``"/s0/@a"`` (root is ``"/"``)."""
    return "/" + "/".join(segments)


def node_segment(name: str) -> str:
    """Return the escaped leaf segment ``@{name}``."""
    return f"@{quote(name, safe='-._~')}"


def freeze_mapping(
    mapping: Mapping[Any, Any] | None, *, recursive: bool = True
) -> FrozenMap[Any, Any]:
    """Return an ``immutables.Map`` snapshot (O(1) for already-frozen input)."""
    if mapping is None or mapping is EMPTY_MAPPING:
        return EMPTY_MAPPING
    if isinstance(mapping, FrozenMap):
        return mapping
    if not isinstance(mapping, Mapping):
        raise TypeError(f"Expected a Mapping, got {type(mapping).__name__}")
    if not mapping:
        return EMPTY_MAPPING
    if not recursive:
        return FrozenMap(mapping)
    return FrozenMap(
        {
            k: freeze_mapping(v) if isinstance(v, Mapping) else v
            for k, v in mapping.items()
        }
    )


def require_name(label: str, value: object) -> str:
    """Ensure ``value`` is a non-empty string, raising ``FlowDefinitionError``."""
    if not isinstance(value, str) or not value.strip():
        raise FlowDefinitionError(f"{label} must be a non-empty string")
    return value


def validate_positive_int(name: str, value: object) -> int:
    """Validate a strict ``int >= 1`` (``bool`` rejected)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def validate_finite(name: str, value: object, *, positive: bool) -> float:
    """Validate a finite real number (``> 0`` when ``positive`` else ``>= 0``)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number) or number < 0 or (positive and number == 0):
        bound = "> 0" if positive else ">= 0"
        raise ValueError(f"{name} must be finite and {bound}, got {value!r}")
    return 0.0 if number == 0.0 else number


def normalize_tags(tags: Iterable[str] | str | None) -> frozenset[str]:
    """Normalize a tag or iterable of tags into ``frozenset[str]``."""
    raw: Any = tags
    if raw is None:
        return frozenset()
    if isinstance(raw, str):
        items: tuple[Any, ...] = (raw,)
    elif isinstance(raw, (bytes, bytearray)) or not isinstance(raw, Iterable):
        raise TypeError(
            f"tags must be str/Iterable[str]/None, got {type(raw).__name__}"
        )
    else:
        items = tuple(raw)
    for tag in items:
        if not isinstance(tag, str):
            raise TypeError(f"each tag must be a str, got {type(tag).__name__}")
        if not tag.strip():
            raise ValueError(f"tags must be non-empty strings, got {tag!r}")
    return frozenset(items)


def unwrap_callable(fn: Any) -> Any:
    """Strip ``staticmethod`` wrappers."""
    while isinstance(fn, staticmethod):
        fn = fn.__func__
    return fn


def is_async_callable(fn: Any) -> bool:
    """Return ``True`` for coroutine functions, async ``__call__`` and partials."""
    target = unwrap_callable(fn)
    while isinstance(target, functools.partial):
        target = target.func
    if inspect.iscoroutinefunction(target):
        return True
    if inspect.isroutine(target) or isinstance(target, type):
        return False
    return inspect.iscoroutinefunction(type(target).__call__)


def is_generator_callable(fn: Any) -> bool:
    """Return ``True`` for (async) generator functions."""
    target = unwrap_callable(fn)
    while isinstance(target, functools.partial):
        target = target.func
    if inspect.isgeneratorfunction(target) or inspect.isasyncgenfunction(target):
        return True
    if not inspect.isroutine(target) and not isinstance(target, type):
        call = type(target).__call__
        return inspect.isgeneratorfunction(call) or inspect.isasyncgenfunction(call)
    return False


def inspect_signature(fn: Callable[..., Any], *, node_name: str) -> inspect.Signature:
    """``inspect.signature`` that tolerates deferred annotations on 3.14+."""
    try:
        if sys.version_info >= (3, 14):
            import annotationlib

            return inspect.signature(
                fn, annotation_format=annotationlib.Format.FORWARDREF
            )
        return inspect.signature(fn)
    except (TypeError, ValueError) as exc:
        raise FlowDefinitionError(
            f"Cannot inspect signature for {node_name!r}: {exc}", node_name=node_name
        ) from exc


def fallback_arity(fallback: Any, *, node_name: str) -> int:
    """Return 1 when ``fallback`` accepts the ErrorRecord positionally, else 0."""
    target = unwrap_callable(fallback)
    if not callable(target) or is_generator_callable(target):
        raise FlowDefinitionError(
            "Node fallback must be a plain (async) callable", node_name=node_name
        )
    params = inspect_signature(target, node_name=node_name).parameters.values()
    required = [p for p in params if p.default is inspect.Parameter.empty]
    if any(p.kind is inspect.Parameter.KEYWORD_ONLY for p in required) or (
        sum(p.kind in _POSITIONAL for p in required) > 1
    ):
        raise FlowDefinitionError(
            "Node fallback must accept 0 arguments or 1 positional ErrorRecord",
            node_name=node_name,
        )
    accepts_one = any(
        p.kind in _POSITIONAL or p.kind is inspect.Parameter.VAR_POSITIONAL
        for p in params
    )
    return 1 if accepts_one else 0


def attach_note(
    exc: BaseException, *, node_name: str, node_path: str, attempt: int, run_id: str
) -> None:
    """Attach a single ``[streamlet]`` attribution note (Python 3.11+)."""
    add_note = getattr(exc, "add_note", None)
    notes = getattr(exc, "__notes__", ())
    if add_note is None or any(str(n).startswith("[streamlet]") for n in notes):
        return
    try:
        add_note(
            f"[streamlet] node={node_name!r} path={node_path!r} "
            f"(attempt={attempt}, run_id={run_id})"
        )
    except Exception:
        return


def safe_str(obj: object) -> str:
    """Convert ``obj`` to ``str``, guarding against broken ``__str__``."""
    try:
        return str(obj)
    except Exception as exc:
        return f"<{type(obj).__name__}: __str__ raised {type(exc).__name__}>"
