"""Compiled workflow models, static path normalization, and internal cursor types."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Final

from streamlet.ast import Expr, NodeSpec, StepPath

__all__ = [
    "PATH_LOOP_WILDCARD",
    "PATH_MAP_WILDCARD",
    "CompiledFlow",
    "PipeMode",
    "ResolvedRef",
    "to_static_path",
]

PATH_MAP_WILDCARD: Final[str] = "m*"
PATH_LOOP_WILDCARD: Final[str] = "i*"

_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})


class PipeMode(str, Enum):
    """How upstream pipeline output is wired into a downstream leaf node."""

    NONE = "none"
    SINGLE = "single"
    UNPACK_PAR = "unpack_par"
    DISCARD = "discard"


@dataclass(frozen=True, slots=True)
class ResolvedRef:
    """Static lexical resolution for an :class:`OutputRef` target.

    Attributes:
        target_expr_id: ``id(target)`` of the referenced ``NodeExpr``,
            ``Bind``, or ``Named`` expression.
        scope_depth: Dynamic scope nesting depth (``0`` at root, incremented
            by each enclosing ``Map`` or ``Loop``).
        rel_path: Step-path segments relative to the enclosing dynamic scope
            prefix at ``scope_depth``.
    """

    target_expr_id: int
    scope_depth: int
    rel_path: StepPath


@dataclass(frozen=True, slots=True)
class CompiledFlow:
    """Immutable statically validated compilation artifact for an AST expression.

    Attributes:
        expr: Root AST expression.
        topology_digest: Deterministic SHA-256 topology digest.
        node_specs: Read-only map of ``NodeSpec.id`` to ``NodeSpec`` directly
            present in ``expr``.
        all_node_specs: Read-only map of ``NodeSpec.id`` to ``NodeSpec``
            including recursively declared ``NodeSpec.spawns`` targets.
        wait_schemas: Deduplicated tuple of non-``None`` ``Wait.schema`` types
            collected from ``expr`` and its ``spawns``.
        pipe_modes: Read-only map from normalized static leaf path to
            :class:`PipeMode` for initial/normal entry.
        loop_repeat_modes: Read-only map from normalized static leaf path to
            :class:`PipeMode` used on ``Loop`` iterations ``>= 1``.
        resolved_refs: Read-only map from ``id(ref.target)`` to
            :class:`ResolvedRef`.
        retained_expr_ids: Frozenset of ``id(expr)`` whose outputs are
            statically referenced by ``.out`` and must be retained.
        static_node_ids: Read-only map from normalized static leaf step path
            to ``NodeSpec.id``.
        static_control_paths: Frozenset of normalized static checkpoint paths
            for ``Route`` decisions, ``Wait`` nodes, ``Catch`` primaries, and
            ``Safe`` wrappers.
        static_route_branches: Read-only map from normalized static ``$route``
            path to the frozenset of valid branch segment names (``r{i}``, ``r*``).
        has_retry: ``True`` if any reachable node declares a ``RetryPolicy``.
        has_timeout: ``True`` if any reachable node declares ``timeout_s``.
    """

    expr: Expr
    topology_digest: str
    node_specs: Mapping[str, NodeSpec]
    all_node_specs: Mapping[str, NodeSpec]
    wait_schemas: tuple[Any, ...]
    pipe_modes: Mapping[StepPath, PipeMode]
    loop_repeat_modes: Mapping[StepPath, PipeMode]
    resolved_refs: Mapping[int, ResolvedRef]
    retained_expr_ids: frozenset[int]
    static_node_ids: Mapping[StepPath, str]
    static_control_paths: frozenset[StepPath]
    static_route_branches: Mapping[StepPath, frozenset[str]]
    has_retry: bool
    has_timeout: bool


def _normalize_segment(segment: str) -> str:
    if len(segment) > 1 and segment[0] == "m" and segment[1:].isdigit():
        return PATH_MAP_WILDCARD
    if len(segment) > 1 and segment[0] == "i" and segment[1:].isdigit():
        return PATH_LOOP_WILDCARD
    return segment


def to_static_path(step_path: StepPath) -> StepPath:
    """Normalize dynamic ``Map`` (``m{i}``) and ``Loop`` (``i{i}``) segments."""
    return tuple(_normalize_segment(segment) for segment in step_path)


@dataclass(frozen=True, slots=True)
class PipeShape:
    """Internal static shape of data flowing across a pipeline edge."""

    kind: str  # "empty", "single", or "par"
    arity: int = 0


PIPE_EMPTY: Final[PipeShape] = PipeShape("empty", 0)
PIPE_SINGLE: Final[PipeShape] = PipeShape("single", 1)


def pipe_par(arity: int) -> PipeShape:
    """Construct a parallel pipe shape with ``arity`` branch outputs."""
    return PipeShape("par", arity)


def merge_branch_outputs(shapes: Sequence[PipeShape]) -> PipeShape:
    """Compute the combined output pipe shape across mutually exclusive branches."""
    if all(shape.kind == "empty" for shape in shapes):
        return PIPE_EMPTY
    first = shapes[0]
    if first.kind == "par" and all(shape == first for shape in shapes[1:]):
        return first
    return PIPE_SINGLE


@dataclass(frozen=True, slots=True)
class VisibleBinding:
    """Lexically visible upstream output target."""

    scope_depth: int
    rel_path: StepPath


@dataclass(frozen=True, slots=True)
class PendingBind:
    """Accumulated entry-layer ``Bind`` arguments propagated downward."""

    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = _EMPTY_MAPPING

    @property
    def is_empty(self) -> bool:
        """Return ``True`` when no positional or keyword bindings are pending."""
        return not self.args and not self.kwargs


NO_BIND: Final[PendingBind] = PendingBind()


@dataclass(frozen=True, slots=True)
class CompileCtx:
    """Immutable cursor threaded through static compilation."""

    static_path: StepPath
    rel_path: StepPath
    scope_depth: int
    is_entry: bool
    pipe: PipeShape
    pending_bind: PendingBind
    visible: Mapping[int, VisibleBinding]
    in_catch_fallback: bool
    recording_loop_repeat: bool = False


@dataclass(slots=True)
class CompileState:
    """Mutable tables populated during a single :func:`compile_flow` pass."""

    expr_counts: dict[int, int]
    node_specs: dict[str, NodeSpec] = field(default_factory=dict)
    pipe_modes: dict[StepPath, PipeMode] = field(default_factory=dict)
    loop_repeat_modes: dict[StepPath, PipeMode] = field(default_factory=dict)
    resolved_refs: dict[int, ResolvedRef] = field(default_factory=dict)
    static_node_ids: dict[StepPath, str] = field(default_factory=dict)
    static_control_paths: set[StepPath] = field(default_factory=set)
    static_route_branches: dict[StepPath, frozenset[str]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CompileResult:
    """Output pipe shape and lexically exported bindings from compiling a node."""

    output: PipeShape
    exported: Mapping[int, VisibleBinding]
