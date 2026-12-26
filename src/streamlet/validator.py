"""Static workflow compiler, wiring validator, and portability checker.

This L1 microkernel module depends exclusively on the Python standard library
and L0/L1 modules (:mod:`streamlet.exceptions`, :mod:`streamlet.ast`,
:mod:`streamlet.spi`). It performs zero-reflection static wiring analysis
solely from AST structure and :func:`streamlet.ast.inspect_signature` arity
without ever calling ``typing.get_type_hints()`` or capturing stack frames.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Final, TypeAlias

from streamlet.ast import (
    PATH_CATCH_DEFAULT,
    PATH_CATCH_TRY,
    PATH_FLOW_RESULT,
    PATH_ROUTE_DECISION,
    PATH_ROUTE_DEFAULT,
    PATH_SAFE,
    PATH_SUBFLOW,
    Bind,
    Catch,
    Error,
    Expr,
    Loop,
    Map,
    Named,
    NodeExpr,
    NodeSpec,
    OutputRef,
    Par,
    Route,
    Safe,
    Seq,
    StepPath,
    Wait,
    catch_handler_segment,
    inspect_signature,
    named_segment,
    node_segment,
    par_segment,
    parse_step_path,
    route_branch_segment,
    seq_segment,
    topology_digest,
    wait_segment,
    walk_expr,
)
from streamlet.exceptions import ReplayDeterminismError, WiringError
from streamlet.spi import BackendCapabilities, Middleware, StepRecord

__all__ = [
    "PATH_LOOP_WILDCARD",
    "PATH_MAP_WILDCARD",
    "CompiledFlow",
    "PipeMode",
    "ResolvedRef",
    "check_backend_capabilities",
    "compile_flow",
    "to_static_path",
    "validate_executed_prefix",
    "validate_portable",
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
class _PipeShape:
    """Static shape of data flowing across a pipeline edge."""

    kind: str  # "empty", "single", or "par"
    arity: int = 0


_PIPE_EMPTY: Final[_PipeShape] = _PipeShape("empty", 0)
_PIPE_SINGLE: Final[_PipeShape] = _PipeShape("single", 1)


def _pipe_par(arity: int) -> _PipeShape:
    return _PipeShape("par", arity)


def _merge_branch_outputs(shapes: Sequence[_PipeShape]) -> _PipeShape:
    """Compute the combined output pipe shape across mutually exclusive branches."""
    if all(shape.kind == "empty" for shape in shapes):
        return _PIPE_EMPTY
    first = shapes[0]
    if first.kind == "par" and all(shape == first for shape in shapes[1:]):
        return first
    return _PIPE_SINGLE


@dataclass(frozen=True, slots=True)
class _VisibleBinding:
    scope_depth: int
    rel_path: StepPath


@dataclass(frozen=True, slots=True)
class _PendingBind:
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = _EMPTY_MAPPING

    @property
    def is_empty(self) -> bool:
        return not self.args and not self.kwargs


_NO_BIND: Final[_PendingBind] = _PendingBind()


@dataclass(frozen=True, slots=True)
class _CompileCtx:
    """Immutable cursor threaded through static compilation."""

    static_path: StepPath
    rel_path: StepPath
    scope_depth: int
    is_entry: bool
    pipe: _PipeShape
    pending_bind: _PendingBind
    visible: Mapping[int, _VisibleBinding]
    in_catch_fallback: bool
    recording_loop_repeat: bool = False


@dataclass(slots=True)
class _CompileState:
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
class _CompileResult:
    output: _PipeShape
    exported: Mapping[int, _VisibleBinding]


def _count_expr_occurrences(root: Expr) -> dict[int, int]:
    counts: dict[int, int] = {}
    for node in walk_expr(root):
        key = id(node)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _validate_partial_bind(
    sig: inspect.Signature,
    spec: NodeSpec,
    bind: _PendingBind,
) -> None:
    try:
        sig.bind_partial(*bind.args, **bind.kwargs)
    except TypeError as exc:
        raise WiringError(
            f"Invalid argument binding for node {spec.id!r}: {exc}"
        ) from exc


def _compute_remaining_arity(
    sig: inspect.Signature,
    spec: NodeSpec,
    bind: _PendingBind,
) -> tuple[int, int | None]:
    """Return ``(min_pos, max_pos)`` remaining positional arguments for ``spec``."""
    _validate_partial_bind(sig, spec, bind)
    params = list(sig.parameters.values())
    pos_params = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_var_pos = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)

    for p in params:
        if (
            p.kind is inspect.Parameter.KEYWORD_ONLY
            and p.default is inspect.Parameter.empty
            and p.name not in bind.kwargs
        ):
            raise WiringError(
                f"Node {spec.id!r} requires unbound keyword-only parameter {p.name!r}"
            )

    rem_pos = pos_params[len(bind.args) :]
    free_pos: list[inspect.Parameter] = []
    blocked = False
    for p in rem_pos:
        if p.name in bind.kwargs:
            blocked = True
        elif blocked:
            if p.default is inspect.Parameter.empty:
                raise WiringError(
                    f"Node {spec.id!r} parameter {p.name!r} cannot be filled "
                    "positionally after a preceding keyword-bound parameter"
                )
        else:
            free_pos.append(p)

    min_pos = sum(1 for p in free_pos if p.default is inspect.Parameter.empty)
    max_pos = None if (has_var_pos and not blocked) else len(free_pos)
    return min_pos, max_pos


def _accepts_arity(arity: int, min_pos: int, max_pos: int | None) -> bool:
    return arity >= min_pos and (max_pos is None or arity <= max_pos)


def _select_pipe_mode(
    spec: NodeSpec,
    pipe: _PipeShape,
    min_pos: int,
    max_pos: int | None,
) -> PipeMode:
    """Resolve the static :class:`PipeMode` for a non-entry node invocation."""
    if pipe.kind == "empty":
        if min_pos > 0:
            raise WiringError(
                f"Node {spec.id!r} requires at least {min_pos} positional "
                "argument(s), but upstream cleared the pipeline"
            )
        return PipeMode.NONE

    if max_pos == 0:
        return PipeMode.DISCARD

    if pipe.kind == "par":
        if _accepts_arity(pipe.arity, min_pos, max_pos):
            return PipeMode.UNPACK_PAR
        if _accepts_arity(1, min_pos, max_pos):
            return PipeMode.SINGLE
        raise WiringError(
            f"Node {spec.id!r} cannot accept Par output of arity {pipe.arity} "
            f"(accepts {min_pos}..{max_pos} positional argument(s))"
        )

    if _accepts_arity(1, min_pos, max_pos):
        return PipeMode.SINGLE
    raise WiringError(
        f"Node {spec.id!r} cannot accept single piped value "
        f"(requires at least {min_pos} positional argument(s))"
    )


def _check_bound_value(
    value: Any,
    ctx: _CompileCtx,
    state: _CompileState,
) -> None:
    if value is Error:
        if not ctx.in_catch_fallback:
            raise WiringError(
                "Error sentinel can only be used inside a Catch handler or fallback"
            )
        return
    if not isinstance(value, OutputRef):
        return
    target = value.target
    target_id = id(target)
    occurrences = state.expr_counts.get(target_id, 0)
    if occurrences == 0:
        raise WiringError(
            "Cannot reference .out of an expression that is not part of this workflow"
        )
    if occurrences > 1:
        raise WiringError(
            "Ambiguous .out reference: target AST node appears "
            f"{occurrences} times in this workflow; wrap occurrences with "
            "named() to disambiguate"
        )
    binding = ctx.visible.get(target_id)
    if binding is None:
        raise WiringError(
            "Cannot reference .out of a target outside the current lexical scope "
            "(target may be downstream, in a sibling branch, or inside "
            "Map/Loop/Route/Catch/Safe)"
        )
    state.resolved_refs[target_id] = ResolvedRef(
        target_expr_id=target_id,
        scope_depth=binding.scope_depth,
        rel_path=binding.rel_path,
    )


def _merge_pending_bind(
    outer: _PendingBind,
    inner: Bind,
) -> _PendingBind:
    overlap = sorted(set(outer.kwargs) & set(inner.kwargs))
    if overlap:
        raise WiringError(
            f"Duplicate keyword argument binding in nested Bind: {', '.join(overlap)}"
        )
    return _PendingBind(
        args=(*inner.args, *outer.args),
        kwargs=MappingProxyType({**inner.kwargs, **outer.kwargs}),
    )


def _require_no_bind(expr: Expr, ctx: _CompileCtx) -> None:
    if not ctx.pending_bind.is_empty:
        raise WiringError(
            f"Bind cannot bind arguments onto {type(expr).__name__} entry layer"
        )


def _compile_node(
    expr: NodeExpr,
    ctx: _CompileCtx,
    state: _CompileState,
) -> _CompileResult:
    spec = expr.spec
    leaf_seg = node_segment(spec.name)
    leaf_static = (*ctx.static_path, leaf_seg)
    leaf_rel = (*ctx.rel_path, leaf_seg)
    sig = inspect_signature(spec.fn)

    if ctx.is_entry:
        _validate_partial_bind(sig, spec, ctx.pending_bind)
        mode = PipeMode.NONE
    else:
        min_pos, max_pos = _compute_remaining_arity(sig, spec, ctx.pending_bind)
        mode = _select_pipe_mode(spec, ctx.pipe, min_pos, max_pos)

    if ctx.recording_loop_repeat:
        state.loop_repeat_modes[leaf_static] = mode
    else:
        state.node_specs[spec.id] = spec
        state.static_node_ids[leaf_static] = spec.id
        state.pipe_modes[leaf_static] = mode

    output = _PIPE_EMPTY if spec.void else _PIPE_SINGLE
    binding = _VisibleBinding(scope_depth=ctx.scope_depth, rel_path=leaf_rel)
    return _CompileResult(output=output, exported={id(expr): binding})


def _compile_bind(
    expr: Bind,
    ctx: _CompileCtx,
    state: _CompileState,
) -> _CompileResult:
    for arg in expr.args:
        _check_bound_value(arg, ctx, state)
    for val in expr.kwargs.values():
        _check_bound_value(val, ctx, state)

    merged = _merge_pending_bind(ctx.pending_bind, expr)
    inner_ctx = _CompileCtx(
        static_path=ctx.static_path,
        rel_path=ctx.rel_path,
        scope_depth=ctx.scope_depth,
        is_entry=ctx.is_entry,
        pipe=ctx.pipe,
        pending_bind=merged,
        visible=ctx.visible,
        in_catch_fallback=ctx.in_catch_fallback,
        recording_loop_repeat=ctx.recording_loop_repeat,
    )
    inner_res = _compile_expr(expr.expr, inner_ctx, state)
    exported = dict(inner_res.exported)
    exported[id(expr)] = _VisibleBinding(
        scope_depth=ctx.scope_depth,
        rel_path=ctx.rel_path,
    )
    return _CompileResult(output=inner_res.output, exported=exported)


def _compile_seq(
    expr: Seq,
    ctx: _CompileCtx,
    state: _CompileState,
) -> _CompileResult:
    visible = dict(ctx.visible)
    exported: dict[int, _VisibleBinding] = {}
    current_pipe = ctx.pipe

    for idx, step in enumerate(expr.steps):
        seg = seq_segment(idx)
        step_ctx = _CompileCtx(
            static_path=(*ctx.static_path, seg),
            rel_path=(*ctx.rel_path, seg),
            scope_depth=ctx.scope_depth,
            is_entry=ctx.is_entry if idx == 0 else False,
            pipe=current_pipe,
            pending_bind=ctx.pending_bind if idx == 0 else _NO_BIND,
            visible=visible,
            in_catch_fallback=ctx.in_catch_fallback,
            recording_loop_repeat=ctx.recording_loop_repeat,
        )
        res = _compile_expr(step, step_ctx, state)
        visible.update(res.exported)
        exported.update(res.exported)
        current_pipe = res.output
        if ctx.recording_loop_repeat:
            break

    return _CompileResult(output=current_pipe, exported=exported)


def _compile_par(
    expr: Par,
    ctx: _CompileCtx,
    state: _CompileState,
) -> _CompileResult:
    exported: dict[int, _VisibleBinding] = {}
    for idx, branch in enumerate(expr.branches):
        seg = par_segment(idx)
        branch_ctx = _CompileCtx(
            static_path=(*ctx.static_path, seg),
            rel_path=(*ctx.rel_path, seg),
            scope_depth=ctx.scope_depth,
            is_entry=ctx.is_entry,
            pipe=ctx.pipe,
            pending_bind=ctx.pending_bind,
            visible=ctx.visible,
            in_catch_fallback=ctx.in_catch_fallback,
            recording_loop_repeat=ctx.recording_loop_repeat,
        )
        res = _compile_expr(branch, branch_ctx, state)
        exported.update(res.exported)
    return _CompileResult(output=_pipe_par(len(expr.branches)), exported=exported)


def _compile_map(
    expr: Map,
    ctx: _CompileCtx,
    state: _CompileState,
) -> _CompileResult:
    _require_no_bind(expr, ctx)
    if not ctx.is_entry and ctx.pipe.kind == "empty":
        raise WiringError("Map requires an iterable input, but upstream cleared pipe")
    if ctx.recording_loop_repeat:
        return _CompileResult(output=_PIPE_SINGLE, exported={})
    body_ctx = _CompileCtx(
        static_path=(*ctx.static_path, PATH_MAP_WILDCARD),
        rel_path=(),
        scope_depth=ctx.scope_depth + 1,
        is_entry=False,
        pipe=_PIPE_SINGLE,
        pending_bind=_NO_BIND,
        visible=ctx.visible,
        in_catch_fallback=ctx.in_catch_fallback,
        recording_loop_repeat=False,
    )
    _compile_expr(expr.body, body_ctx, state)
    return _CompileResult(output=_PIPE_SINGLE, exported={})


def _compile_route(
    expr: Route,
    ctx: _CompileCtx,
    state: _CompileState,
) -> _CompileResult:
    _require_no_bind(expr, ctx)
    if not ctx.is_entry and ctx.pipe.kind == "empty":
        raise WiringError("Route requires a route key, but upstream cleared pipe")
    if ctx.recording_loop_repeat:
        return _CompileResult(output=_PIPE_SINGLE, exported={})

    decision_path = (*ctx.static_path, PATH_ROUTE_DECISION)
    branch_segments: set[str] = set()
    outputs: list[_PipeShape] = []

    for idx, (_, branch) in enumerate(expr.branches):
        seg = route_branch_segment(idx)
        branch_segments.add(seg)
        branch_ctx = _CompileCtx(
            static_path=(*ctx.static_path, seg),
            rel_path=(*ctx.rel_path, seg),
            scope_depth=ctx.scope_depth,
            is_entry=False,
            pipe=_PIPE_EMPTY,
            pending_bind=_NO_BIND,
            visible=ctx.visible,
            in_catch_fallback=ctx.in_catch_fallback,
            recording_loop_repeat=False,
        )
        outputs.append(_compile_expr(branch, branch_ctx, state).output)

    if expr.default is not None:
        branch_segments.add(PATH_ROUTE_DEFAULT)
        default_ctx = _CompileCtx(
            static_path=(*ctx.static_path, PATH_ROUTE_DEFAULT),
            rel_path=(*ctx.rel_path, PATH_ROUTE_DEFAULT),
            scope_depth=ctx.scope_depth,
            is_entry=False,
            pipe=_PIPE_EMPTY,
            pending_bind=_NO_BIND,
            visible=ctx.visible,
            in_catch_fallback=ctx.in_catch_fallback,
            recording_loop_repeat=False,
        )
        outputs.append(_compile_expr(expr.default, default_ctx, state).output)

    state.static_control_paths.add(decision_path)
    state.static_route_branches[decision_path] = frozenset(branch_segments)

    return _CompileResult(output=_merge_branch_outputs(outputs), exported={})


def _compile_catch(
    expr: Catch,
    ctx: _CompileCtx,
    state: _CompileState,
) -> _CompileResult:
    try_static = (*ctx.static_path, PATH_CATCH_TRY)
    if not ctx.recording_loop_repeat:
        state.static_control_paths.add(try_static)

    primary_ctx = _CompileCtx(
        static_path=try_static,
        rel_path=(*ctx.rel_path, PATH_CATCH_TRY),
        scope_depth=ctx.scope_depth,
        is_entry=ctx.is_entry,
        pipe=ctx.pipe,
        pending_bind=ctx.pending_bind,
        visible=ctx.visible,
        in_catch_fallback=ctx.in_catch_fallback,
        recording_loop_repeat=ctx.recording_loop_repeat,
    )
    outputs: list[_PipeShape] = [_compile_expr(expr.primary, primary_ctx, state).output]

    for idx, (_, handler) in enumerate(expr.handlers):
        seg = catch_handler_segment(idx)
        fb_ctx = _CompileCtx(
            static_path=(*ctx.static_path, seg),
            rel_path=(*ctx.rel_path, seg),
            scope_depth=ctx.scope_depth,
            is_entry=ctx.is_entry,
            pipe=ctx.pipe,
            pending_bind=_NO_BIND,
            visible=ctx.visible,
            in_catch_fallback=True,
            recording_loop_repeat=ctx.recording_loop_repeat,
        )
        outputs.append(_compile_expr(handler, fb_ctx, state).output)

    if expr.default is not None:
        default_ctx = _CompileCtx(
            static_path=(*ctx.static_path, PATH_CATCH_DEFAULT),
            rel_path=(*ctx.rel_path, PATH_CATCH_DEFAULT),
            scope_depth=ctx.scope_depth,
            is_entry=ctx.is_entry,
            pipe=ctx.pipe,
            pending_bind=_NO_BIND,
            visible=ctx.visible,
            in_catch_fallback=True,
            recording_loop_repeat=ctx.recording_loop_repeat,
        )
        outputs.append(_compile_expr(expr.default, default_ctx, state).output)

    return _CompileResult(output=_merge_branch_outputs(outputs), exported={})


def _compile_safe(
    expr: Safe,
    ctx: _CompileCtx,
    state: _CompileState,
) -> _CompileResult:
    safe_static = (*ctx.static_path, PATH_SAFE)
    if not ctx.recording_loop_repeat:
        state.static_control_paths.add(safe_static)
    inner_ctx = _CompileCtx(
        static_path=safe_static,
        rel_path=(*ctx.rel_path, PATH_SAFE),
        scope_depth=ctx.scope_depth,
        is_entry=ctx.is_entry,
        pipe=ctx.pipe,
        pending_bind=ctx.pending_bind,
        visible=ctx.visible,
        in_catch_fallback=ctx.in_catch_fallback,
        recording_loop_repeat=ctx.recording_loop_repeat,
    )
    _compile_expr(expr.expr, inner_ctx, state)
    return _CompileResult(output=_PIPE_SINGLE, exported={})


def _compile_loop(
    expr: Loop,
    ctx: _CompileCtx,
    state: _CompileState,
) -> _CompileResult:
    iter0_ctx = _CompileCtx(
        static_path=(*ctx.static_path, PATH_LOOP_WILDCARD),
        rel_path=(),
        scope_depth=ctx.scope_depth + 1,
        is_entry=ctx.is_entry,
        pipe=ctx.pipe,
        pending_bind=ctx.pending_bind,
        visible=ctx.visible,
        in_catch_fallback=ctx.in_catch_fallback,
        recording_loop_repeat=ctx.recording_loop_repeat,
    )
    res0 = _compile_expr(expr.body, iter0_ctx, state)
    if expr.max_steps > 1 and not ctx.recording_loop_repeat:
        repeat_ctx = _CompileCtx(
            static_path=(*ctx.static_path, PATH_LOOP_WILDCARD),
            rel_path=(),
            scope_depth=ctx.scope_depth + 1,
            is_entry=False,
            pipe=res0.output,
            pending_bind=_NO_BIND,
            visible=ctx.visible,
            in_catch_fallback=ctx.in_catch_fallback,
            recording_loop_repeat=True,
        )
        _compile_expr(expr.body, repeat_ctx, state)
    return _CompileResult(output=res0.output, exported={})


def _compile_wait(
    expr: Wait,
    ctx: _CompileCtx,
    state: _CompileState,
) -> _CompileResult:
    _require_no_bind(expr, ctx)
    wait_static = (*ctx.static_path, wait_segment(expr.key))
    mode = (
        PipeMode.NONE
        if (ctx.is_entry or ctx.pipe.kind == "empty")
        else PipeMode.DISCARD
    )
    if ctx.recording_loop_repeat:
        state.loop_repeat_modes[wait_static] = mode
    else:
        state.static_control_paths.add(wait_static)
        state.pipe_modes[wait_static] = mode
    return _CompileResult(output=_PIPE_SINGLE, exported={})


def _compile_named(
    expr: Named,
    ctx: _CompileCtx,
    state: _CompileState,
) -> _CompileResult:
    seg = named_segment(expr.alias)
    inner_ctx = _CompileCtx(
        static_path=(*ctx.static_path, seg),
        rel_path=(*ctx.rel_path, seg),
        scope_depth=ctx.scope_depth,
        is_entry=ctx.is_entry,
        pipe=ctx.pipe,
        pending_bind=ctx.pending_bind,
        visible=ctx.visible,
        in_catch_fallback=ctx.in_catch_fallback,
        recording_loop_repeat=ctx.recording_loop_repeat,
    )
    inner_res = _compile_expr(expr.expr, inner_ctx, state)
    exported = dict(inner_res.exported)
    exported[id(expr)] = _VisibleBinding(
        scope_depth=ctx.scope_depth,
        rel_path=(*ctx.rel_path, seg),
    )
    return _CompileResult(output=inner_res.output, exported=exported)


_CompilerFn: TypeAlias = Callable[[Any, _CompileCtx, _CompileState], _CompileResult]

_COMPILERS: Final[dict[type[Any], _CompilerFn]] = {
    NodeExpr: _compile_node,
    Bind: _compile_bind,
    Seq: _compile_seq,
    Par: _compile_par,
    Map: _compile_map,
    Route: _compile_route,
    Catch: _compile_catch,
    Safe: _compile_safe,
    Loop: _compile_loop,
    Wait: _compile_wait,
    Named: _compile_named,
}


def _compile_expr(
    expr: Expr,
    ctx: _CompileCtx,
    state: _CompileState,
) -> _CompileResult:
    return _COMPILERS[type(expr)](expr, ctx, state)


def _collect_scope_assets(
    root: Expr,
) -> tuple[dict[str, NodeSpec], tuple[Any, ...]]:
    """Collect all reachable ``NodeSpec``s and ``Wait.schema``s including ``spawns``."""
    all_specs: dict[str, NodeSpec] = {}
    schemas: list[Any] = []
    seen_schema_ids: set[int] = set()
    visited_expr_ids: set[int] = set()
    queue: list[Expr] = [root]

    while queue:
        current = queue.pop()
        if id(current) in visited_expr_ids:
            continue
        visited_expr_ids.add(id(current))
        for node in walk_expr(current):
            if isinstance(node, NodeExpr):
                all_specs[node.spec.id] = node.spec
                for spawned in node.spec.spawns:
                    if id(spawned) not in visited_expr_ids:
                        queue.append(spawned)
            elif isinstance(node, Wait) and node.schema is not None:
                schema_key = id(node.schema)
                if schema_key not in seen_schema_ids:
                    seen_schema_ids.add(schema_key)
                    schemas.append(node.schema)

    return all_specs, tuple(schemas)


def compile_flow(expr: Expr) -> CompiledFlow:
    """Statically validate and compile an AST expression into a :class:`CompiledFlow`.

    Validates pipeline arity wiring, ``Bind`` entry-layer rules, lexical
    ``.out`` scoping with multi-level ``Map``/``Loop`` ``scope_depth``, and
    ``Catch`` ``Error`` sentinel placement.

    Args:
        expr: Root AST expression to compile.

    Returns:
        Frozen :class:`CompiledFlow` containing static wiring and scope tables.

    Raises:
        WiringError: If any static wiring, binding, or scoping invariant fails.
    """
    state = _CompileState(expr_counts=_count_expr_occurrences(expr))
    root_ctx = _CompileCtx(
        static_path=(),
        rel_path=(),
        scope_depth=0,
        is_entry=True,
        pipe=_PIPE_EMPTY,
        pending_bind=_NO_BIND,
        visible={},
        in_catch_fallback=False,
    )
    _compile_expr(expr, root_ctx, state)
    all_specs, wait_schemas = _collect_scope_assets(expr)

    return CompiledFlow(
        expr=expr,
        topology_digest=topology_digest(expr),
        node_specs=MappingProxyType(state.node_specs),
        all_node_specs=MappingProxyType(all_specs),
        wait_schemas=wait_schemas,
        pipe_modes=MappingProxyType(state.pipe_modes),
        loop_repeat_modes=MappingProxyType(state.loop_repeat_modes),
        resolved_refs=MappingProxyType(state.resolved_refs),
        retained_expr_ids=frozenset(state.resolved_refs),
        static_node_ids=MappingProxyType(state.static_node_ids),
        static_control_paths=frozenset(state.static_control_paths),
        static_route_branches=MappingProxyType(state.static_route_branches),
        has_retry=any(spec.retry is not None for spec in all_specs.values()),
        has_timeout=any(spec.timeout_s is not None for spec in all_specs.values()),
    )


def _callable_origin(fn: Callable[..., Any]) -> tuple[str, str]:
    mod = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if isinstance(mod, str) and isinstance(qualname, str):
        return mod, qualname
    fn_type = type(fn)
    return fn_type.__module__, fn_type.__qualname__


def _validate_portable_node(
    spec: NodeSpec,
    seen_node_ids: dict[str, Callable[..., Any]],
) -> None:
    existing = seen_node_ids.get(spec.id)
    if existing is not None and existing is not spec.fn:
        raise WiringError(
            f"Duplicate node id {spec.id!r} bound to distinct callables; "
            "assign unique ids for portable execution"
        )
    seen_node_ids[spec.id] = spec.fn

    mod, qualname = _callable_origin(spec.fn)
    if "<locals>" in qualname:
        raise WiringError(
            f"Node {spec.id!r} uses local callable {qualname!r}, which is not "
            "portable across processes or checkpoints"
        )
    if "<lambda>" in qualname:
        raise WiringError(
            f"Node {spec.id!r} uses anonymous lambda {qualname!r}, which is not "
            "portable across processes or checkpoints"
        )
    if mod == "__main__" and spec.id.startswith("__main__."):
        raise WiringError(
            f"Node {spec.id!r} is defined in '__main__' without an explicit "
            "portable id; pass an explicit id= or import the node from a package"
        )


def _validate_portable_loop(loop: Loop) -> None:
    if loop.until is None:
        return
    mod, qualname = _callable_origin(loop.until)
    if "<lambda>" in qualname:
        raise WiringError(
            f"Loop until predicate uses anonymous lambda {qualname!r}, which is "
            "not portable across processes or checkpoints"
        )
    if "<locals>" in qualname:
        raise WiringError(
            f"Loop until predicate uses local callable {qualname!r}, which is "
            "not portable across processes or checkpoints"
        )
    if mod == "__main__":
        raise WiringError(
            "Loop until predicate is defined in '__main__'; import it from a "
            "module for portable execution"
        )


def validate_portable(target: Expr | CompiledFlow) -> None:
    """Verify that a workflow can run across processes or with a checkpointer.

    Rejects ``<locals>`` and ``<lambda>`` nodes, auto-derived ``__main__.*``
    node IDs (while accepting explicit non-``__main__`` IDs), anonymous or
    local ``Loop.until`` predicates, and duplicate ``node.id`` values bound to
    distinct callables. Recursively validates all declared ``NodeSpec.spawns``.

    Args:
        target: Raw :data:`Expr` or compiled :class:`CompiledFlow`.

    Raises:
        WiringError: If any portability rule is violated.
    """
    root = target.expr if isinstance(target, CompiledFlow) else target
    seen_node_ids: dict[str, Callable[..., Any]] = {}
    visited_expr_ids: set[int] = set()
    queue: list[Expr] = [root]

    while queue:
        current = queue.pop()
        if id(current) in visited_expr_ids:
            continue
        visited_expr_ids.add(id(current))
        for node in walk_expr(current):
            if isinstance(node, NodeExpr):
                _validate_portable_node(node.spec, seen_node_ids)
                for spawned in node.spec.spawns:
                    if id(spawned) not in visited_expr_ids:
                        queue.append(spawned)
            elif isinstance(node, Loop):
                _validate_portable_loop(node)


def check_backend_capabilities(
    compiled: CompiledFlow,
    capabilities: BackendCapabilities,
    *,
    has_checkpointer: bool = False,
    middlewares: Sequence[Middleware] = (),
) -> None:
    """Validate backend capability contracts and middleware safety before step 0.

    Args:
        compiled: Compiled workflow artifact.
        capabilities: Capability flags advertised by the target backend.
        has_checkpointer: Whether a :class:`Checkpointer` is attached.
        middlewares: Ordered orchestration middlewares attached to the run.

    Raises:
        WiringError: If backend capabilities, middleware replay safety, or
            portability requirements are not satisfied.
    """
    if compiled.has_retry and not capabilities.supports_retry:
        raise WiringError(
            "Workflow declares node retry policies, but backend does not "
            "support retries (supports_retry=False)"
        )
    if compiled.has_timeout and not capabilities.supports_timeout:
        raise WiringError(
            "Workflow declares node timeouts, but backend does not support "
            "timeouts (supports_timeout=False)"
        )
    if capabilities.event_sourced and has_checkpointer:
        raise WiringError(
            "event_sourced backends are mutually exclusive with Checkpointer"
        )
    if capabilities.event_sourced:
        for mw in middlewares:
            if not mw.replay_safe:
                raise WiringError(
                    f"Middleware {type(mw).__qualname__!r} has replay_safe=False "
                    "and cannot run on an event_sourced backend"
                )
    if capabilities.cross_process or has_checkpointer:
        validate_portable(compiled)


def validate_executed_prefix(
    compiled: CompiledFlow,
    steps: Mapping[str, StepRecord],
) -> None:
    """Verify every persisted step record matches the prefix of ``compiled``.

    Used during ``aresume(..., allow_downstream_changes=True)`` to permit
    downstream topology edits while rejecting any mutation to already executed
    or paused prefix steps.

    Args:
        compiled: Newly compiled workflow artifact.
        steps: Persisted ``step_path -> StepRecord`` map loaded from storage.

    Raises:
        ReplayDeterminismError: If any persisted prefix step diverges from
            ``compiled``.
    """
    for rendered_path, record in steps.items():
        segments = parse_step_path(rendered_path)
        if segments == (PATH_FLOW_RESULT,) or PATH_SUBFLOW in segments:
            continue
        static_segments = to_static_path(segments)
        if record.node_id is not None:
            expected_id = compiled.static_node_ids.get(static_segments)
            if expected_id != record.node_id:
                raise ReplayDeterminismError(
                    f"Executed prefix diverged at {rendered_path!r}: "
                    f"recorded node_id={record.node_id!r}, "
                    f"compiled node_id={expected_id!r}"
                )
            continue

        if static_segments not in compiled.static_control_paths:
            raise ReplayDeterminismError(
                f"Executed control-flow step {rendered_path!r} does not exist "
                "in compiled workflow prefix"
            )
        if static_segments[-1] == PATH_ROUTE_DECISION and isinstance(
            record.payload, str
        ):
            valid_branches = compiled.static_route_branches[static_segments]
            if record.payload not in valid_branches:
                raise ReplayDeterminismError(
                    f"Recorded route branch {record.payload!r} at "
                    f"{rendered_path!r} no longer exists in compiled workflow"
                )
