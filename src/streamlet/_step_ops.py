"""Layer 2a (internal): Step-path formatting, segment builders, and field helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, TypeAlias
from urllib.parse import quote

from immutables import Map as FrozenMap

from streamlet._helpers import EMPTY_MAPPING, require_mapping
from streamlet.exceptions import FlowDefinitionError

StepPath: TypeAlias = tuple[str, ...]

PATH_ROUTE_DECISION: Final[str] = "$route"
PATH_ROUTE_DEFAULT: Final[str] = "r*"
PATH_CATCH_TRY: Final[str] = "try"
PATH_CATCH_DEFAULT: Final[str] = "fb*"
PATH_SAFE: Final[str] = "safe"
PATH_SUBFLOW: Final[str] = "$sub"
PATH_EACH_WILDCARD: Final[str] = "m*"
PATH_LOOP_WILDCARD: Final[str] = "i*"


# --- Step-Path Formatting & Parsing (re-exported by steps) ---


def format_step_path(segments: StepPath) -> str:
    """Render a canonical ``StepPath`` tuple as a ``/``-prefixed string."""
    if not isinstance(segments, tuple):
        raise FlowDefinitionError(
            f"step_path segments must be a tuple, got {type(segments).__name__}"
        )
    if not segments:
        return "/"
    for segment in segments:
        if not isinstance(segment, str) or not segment or "/" in segment:
            raise FlowDefinitionError(f"Invalid step_path segment: {segment!r}")
    return "/" + "/".join(segments)


def parse_step_path(rendered: str) -> StepPath:
    """Parse a canonical rendered ``step_path`` string back into segments."""
    if not isinstance(rendered, str) or not rendered.startswith("/"):
        raise FlowDefinitionError(
            f"Invalid step_path (must start with '/'): {rendered!r}"
        )
    if rendered == "/":
        return ()
    parts = rendered[1:].split("/")
    if any(not part for part in parts):
        raise FlowDefinitionError(f"Invalid step_path with empty segment: {rendered!r}")
    return tuple(parts)


# --- Canonical Path Segment Builders ---


def sequence_segment(index: int) -> str:
    """Return canonical ``SequenceStep`` segment ``s{index}``."""
    return f"s{index}"


def parallel_segment(index: int) -> str:
    """Return canonical ``ParallelStep`` segment ``p{index}``."""
    return f"p{index}"


def each_segment(index: int) -> str:
    """Return canonical ``EachStep`` item segment ``m{index}``."""
    return f"m{index}"


def loop_segment(index: int) -> str:
    """Return canonical ``LoopStep`` iteration segment ``i{index}``."""
    return f"i{index}"


def route_branch_segment(index: int) -> str:
    """Return canonical ``RouteStep`` branch segment ``r{index}``."""
    return f"r{index}"


def catch_handler_segment(index: int) -> str:
    """Return canonical ``CatchStep`` handler segment ``fb{index}``."""
    return f"fb{index}"


def alias_segment(alias: str) -> str:
    """Return bijectively escaped ``AliasStep`` segment ``n[{alias}]``."""
    return f"n[{_escape_segment(alias)}]"


def node_segment(name: str) -> str:
    """Return bijectively escaped leaf node segment ``@{name}``."""
    return f"@{_escape_segment(name)}"


def custom_segment(kind: str, name: str) -> str:
    """Return bijectively escaped ``CustomStep`` segment ``x[{kind}:{name}]``."""
    return f"x[{_escape_segment(kind)}:{_escape_segment(name)}]"


def custom_child_segment(index: int, invocation: int = 1) -> str:
    """Return canonical ``CustomStep`` child segment ``c{i}`` or ``c{i}#{n}``."""
    return f"c{index}" if invocation == 1 else f"c{index}#{invocation}"


def bound_arg_path(base: StepPath, bind_depth: int, index: int) -> StepPath:
    """Return canonical ``resolved_refs`` key for positional ``BoundStep`` arg."""
    return (*base, *("$bind",) * bind_depth, f"$arg[{index}]")


def bound_kwarg_path(base: StepPath, bind_depth: int, key: str) -> StepPath:
    """Return canonical ``resolved_refs`` key for keyword ``BoundStep`` arg."""
    return (*base, *("$bind",) * bind_depth, f"$kw[{key}]")


# --- Step Field Freezing & Validation Helpers ---


def freeze_step_mapping(mapping: Mapping[Any, Any] | None) -> FrozenMap[Any, Any]:
    """Deeply freeze mappings and nested lists/sets/bytearrays for step metadata."""
    checked = require_mapping(mapping)
    if not checked:
        return EMPTY_MAPPING
    return FrozenMap({key: _freeze_step_value(value) for key, value in checked.items()})


def require_non_empty_str(label: str, value: Any) -> None:
    """Ensure ``value`` is a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise FlowDefinitionError(f"{label} must be a non-empty string")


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


# --- Private Helpers ---


def _escape_segment(ident: str) -> str:
    return quote(ident, safe="-._~")


def _freeze_step_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return FrozenMap(
            {key: _freeze_step_value(item_value) for key, item_value in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_step_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_step_value(item) for item in value)
    if isinstance(value, bytearray):
        return bytes(value)
    return value
