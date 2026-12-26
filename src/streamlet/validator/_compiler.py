"""Table-driven 11-node static AST compiler producing :class:`CompiledFlow`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Final, TypeAlias

from streamlet.ast import (
    PATH_CATCH_DEFAULT,
    PATH_CATCH_TRY,
    PATH_ROUTE_DECISION,
    PATH_ROUTE_DEFAULT,
    PATH_SAFE,
    Bind,
    Catch,
    Expr,
    Loop,
    Map,
    Named,
    NodeExpr,
    NodeSpec,
    Par,
    Route,
    Safe,
    Seq,
    Wait,
    catch_handler_segment,
    inspect_signature,
    named_segment,
    node_segment,
    par_segment,
    route_branch_segment,
    seq_segment,
    topology_digest,
    wait_segment,
    walk_expr,
)
from streamlet.exceptions import WiringError
from streamlet.validator._arity import (
    check_bound_value,
    compute_remaining_arity,
    merge_pending_bind,
    require_no_bind,
    select_pipe_mode,
    validate_partial_bind,
)
from streamlet.validator._models import (
    NO_BIND,
    PATH_LOOP_WILDCARD,
    PATH_MAP_WILDCARD,
    PIPE_EMPTY,
    PIPE_SINGLE,
    CompileCtx,
    CompiledFlow,
    CompileResult,
    CompileState,
    PipeMode,
    PipeShape,
    VisibleBinding,
    merge_branch_outputs,
    pipe_par,
)

__all__ = ["compile_flow"]


def _count_expr_occurrences(root: Expr) -> dict[int, int]:
    counts: dict[int, int] = {}
    for node in walk_expr(root):
        key = id(node)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _compile_node(
    expr: NodeExpr,
    ctx: CompileCtx,
    state: CompileState,
) -> CompileResult:
    spec = expr.spec
    leaf_seg = node_segment(spec.name)
    leaf_static = (*ctx.static_path, leaf_seg)
    leaf_rel = (*ctx.rel_path, leaf_seg)
    sig = inspect_signature(spec.fn)

    if ctx.is_entry:
        validate_partial_bind(sig, spec, ctx.pending_bind)
        mode = PipeMode.NONE
    else:
        min_pos, max_pos = compute_remaining_arity(sig, spec, ctx.pending_bind)
        mode = select_pipe_mode(spec, ctx.pipe, min_pos, max_pos)

    if ctx.recording_loop_repeat:
        state.loop_repeat_modes[leaf_static] = mode
    else:
        state.node_specs[spec.id] = spec
        state.static_node_ids[leaf_static] = spec.id
        state.pipe_modes[leaf_static] = mode

    output = PIPE_EMPTY if spec.void else PIPE_SINGLE
    binding = VisibleBinding(scope_depth=ctx.scope_depth, rel_path=leaf_rel)
    return CompileResult(output=output, exported={id(expr): binding})


def _compile_bind(
    expr: Bind,
    ctx: CompileCtx,
    state: CompileState,
) -> CompileResult:
    for arg in expr.args:
        check_bound_value(arg, ctx, state)
    for val in expr.kwargs.values():
        check_bound_value(val, ctx, state)

    inner_ctx = replace(ctx, pending_bind=merge_pending_bind(ctx.pending_bind, expr))
    inner_res = _compile_expr(expr.expr, inner_ctx, state)
    exported = dict(inner_res.exported)
    exported[id(expr)] = VisibleBinding(
        scope_depth=ctx.scope_depth,
        rel_path=ctx.rel_path,
    )
    return CompileResult(output=inner_res.output, exported=exported)


def _compile_seq(
    expr: Seq,
    ctx: CompileCtx,
    state: CompileState,
) -> CompileResult:
    visible = dict(ctx.visible)
    exported: dict[int, VisibleBinding] = {}
    current_pipe = ctx.pipe

    for idx, step in enumerate(expr.steps):
        seg = seq_segment(idx)
        step_ctx = replace(
            ctx,
            static_path=(*ctx.static_path, seg),
            rel_path=(*ctx.rel_path, seg),
            is_entry=ctx.is_entry if idx == 0 else False,
            pipe=current_pipe,
            pending_bind=ctx.pending_bind if idx == 0 else NO_BIND,
            visible=visible,
        )
        res = _compile_expr(step, step_ctx, state)
        visible.update(res.exported)
        exported.update(res.exported)
        current_pipe = res.output
        if ctx.recording_loop_repeat:
            break

    return CompileResult(output=current_pipe, exported=exported)


def _compile_par(
    expr: Par,
    ctx: CompileCtx,
    state: CompileState,
) -> CompileResult:
    exported: dict[int, VisibleBinding] = {}
    for idx, branch in enumerate(expr.branches):
        seg = par_segment(idx)
        branch_ctx = replace(
            ctx,
            static_path=(*ctx.static_path, seg),
            rel_path=(*ctx.rel_path, seg),
        )
        res = _compile_expr(branch, branch_ctx, state)
        exported.update(res.exported)
    return CompileResult(output=pipe_par(len(expr.branches)), exported=exported)


def _compile_map(
    expr: Map,
    ctx: CompileCtx,
    state: CompileState,
) -> CompileResult:
    require_no_bind(expr, ctx)
    if not ctx.is_entry and ctx.pipe.kind == "empty":
        raise WiringError("Map requires an iterable input, but upstream cleared pipe")
    if ctx.recording_loop_repeat:
        return CompileResult(output=PIPE_SINGLE, exported={})
    body_ctx = replace(
        ctx,
        static_path=(*ctx.static_path, PATH_MAP_WILDCARD),
        rel_path=(),
        scope_depth=ctx.scope_depth + 1,
        is_entry=False,
        pipe=PIPE_SINGLE,
        pending_bind=NO_BIND,
        recording_loop_repeat=False,
    )
    _compile_expr(expr.body, body_ctx, state)
    return CompileResult(output=PIPE_SINGLE, exported={})


def _compile_route(
    expr: Route,
    ctx: CompileCtx,
    state: CompileState,
) -> CompileResult:
    require_no_bind(expr, ctx)
    if not ctx.is_entry and ctx.pipe.kind == "empty":
        raise WiringError("Route requires a route key, but upstream cleared pipe")
    if ctx.recording_loop_repeat:
        return CompileResult(output=PIPE_SINGLE, exported={})

    decision_path = (*ctx.static_path, PATH_ROUTE_DECISION)
    branch_segments: set[str] = set()
    outputs: list[PipeShape] = []
    base_branch_ctx = replace(
        ctx,
        is_entry=False,
        pipe=PIPE_EMPTY,
        pending_bind=NO_BIND,
        recording_loop_repeat=False,
    )

    for idx, (_, branch) in enumerate(expr.branches):
        seg = route_branch_segment(idx)
        branch_segments.add(seg)
        branch_ctx = replace(
            base_branch_ctx,
            static_path=(*ctx.static_path, seg),
            rel_path=(*ctx.rel_path, seg),
        )
        outputs.append(_compile_expr(branch, branch_ctx, state).output)

    if expr.default is not None:
        branch_segments.add(PATH_ROUTE_DEFAULT)
        default_ctx = replace(
            base_branch_ctx,
            static_path=(*ctx.static_path, PATH_ROUTE_DEFAULT),
            rel_path=(*ctx.rel_path, PATH_ROUTE_DEFAULT),
        )
        outputs.append(_compile_expr(expr.default, default_ctx, state).output)

    state.static_control_paths.add(decision_path)
    state.static_route_branches[decision_path] = frozenset(branch_segments)

    return CompileResult(output=merge_branch_outputs(outputs), exported={})


def _compile_catch(
    expr: Catch,
    ctx: CompileCtx,
    state: CompileState,
) -> CompileResult:
    try_static = (*ctx.static_path, PATH_CATCH_TRY)
    if not ctx.recording_loop_repeat:
        state.static_control_paths.add(try_static)

    primary_ctx = replace(
        ctx,
        static_path=try_static,
        rel_path=(*ctx.rel_path, PATH_CATCH_TRY),
    )
    outputs: list[PipeShape] = [_compile_expr(expr.primary, primary_ctx, state).output]
    base_fb_ctx = replace(ctx, pending_bind=NO_BIND, in_catch_fallback=True)

    for idx, (_, handler) in enumerate(expr.handlers):
        seg = catch_handler_segment(idx)
        fb_ctx = replace(
            base_fb_ctx,
            static_path=(*ctx.static_path, seg),
            rel_path=(*ctx.rel_path, seg),
        )
        outputs.append(_compile_expr(handler, fb_ctx, state).output)

    if expr.default is not None:
        default_ctx = replace(
            base_fb_ctx,
            static_path=(*ctx.static_path, PATH_CATCH_DEFAULT),
            rel_path=(*ctx.rel_path, PATH_CATCH_DEFAULT),
        )
        outputs.append(_compile_expr(expr.default, default_ctx, state).output)

    return CompileResult(output=merge_branch_outputs(outputs), exported={})


def _compile_safe(
    expr: Safe,
    ctx: CompileCtx,
    state: CompileState,
) -> CompileResult:
    safe_static = (*ctx.static_path, PATH_SAFE)
    if not ctx.recording_loop_repeat:
        state.static_control_paths.add(safe_static)
    inner_ctx = replace(
        ctx,
        static_path=safe_static,
        rel_path=(*ctx.rel_path, PATH_SAFE),
    )
    _compile_expr(expr.expr, inner_ctx, state)
    return CompileResult(output=PIPE_SINGLE, exported={})


def _compile_loop(
    expr: Loop,
    ctx: CompileCtx,
    state: CompileState,
) -> CompileResult:
    iter0_ctx = replace(
        ctx,
        static_path=(*ctx.static_path, PATH_LOOP_WILDCARD),
        rel_path=(),
        scope_depth=ctx.scope_depth + 1,
    )
    res0 = _compile_expr(expr.body, iter0_ctx, state)
    if expr.max_steps > 1 and not ctx.recording_loop_repeat:
        repeat_ctx = replace(
            iter0_ctx,
            is_entry=False,
            pipe=res0.output,
            pending_bind=NO_BIND,
            recording_loop_repeat=True,
        )
        _compile_expr(expr.body, repeat_ctx, state)
    return CompileResult(output=res0.output, exported={})


def _compile_wait(
    expr: Wait,
    ctx: CompileCtx,
    state: CompileState,
) -> CompileResult:
    require_no_bind(expr, ctx)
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
    return CompileResult(output=PIPE_SINGLE, exported={})


def _compile_named(
    expr: Named,
    ctx: CompileCtx,
    state: CompileState,
) -> CompileResult:
    seg = named_segment(expr.alias)
    inner_ctx = replace(
        ctx,
        static_path=(*ctx.static_path, seg),
        rel_path=(*ctx.rel_path, seg),
    )
    inner_res = _compile_expr(expr.expr, inner_ctx, state)
    exported = dict(inner_res.exported)
    exported[id(expr)] = VisibleBinding(
        scope_depth=ctx.scope_depth,
        rel_path=(*ctx.rel_path, seg),
    )
    return CompileResult(output=inner_res.output, exported=exported)


_CompilerFn: TypeAlias = Callable[[Any, CompileCtx, CompileState], CompileResult]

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
    ctx: CompileCtx,
    state: CompileState,
) -> CompileResult:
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
    state = CompileState(expr_counts=_count_expr_occurrences(expr))
    root_ctx = CompileCtx(
        static_path=(),
        rel_path=(),
        scope_depth=0,
        is_entry=True,
        pipe=PIPE_EMPTY,
        pending_bind=NO_BIND,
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
