"""Leaf ``NodeExpr`` execution, middleware onion, and dynamic subflow handling.

This L1 submodule handles node replay verification, per-call ``ExecutionHost``
construction, middleware chain invocation, lifecycle events, atomic dynamic
subflow checkpointing, and ``spawns`` whitelist enforcement.
"""

from __future__ import annotations

from typing import Any

from streamlet.ast import (
    PATH_SUBFLOW,
    Expr,
    ExprDescriptor,
    NodeExpr,
    NodeSpec,
    StepPath,
    format_step_path,
    node_segment,
    walk_expr,
)
from streamlet.evaluator._state import (
    EMPTY_STR_MAPPING,
    EXPR_TYPES,
    MAX_SUBFLOW_DEPTH,
    EvalCursor,
    EvalExprFn,
    EvalInput,
    Paused,
    RunState,
    build_node_call_args,
    emit_event,
)
from streamlet.exceptions import (
    NodeTimeoutError,
    ReplayDeterminismError,
    WiringError,
)
from streamlet.spi import (
    ErrorRecord,
    ExecutionHost,
    Middleware,
    NextFn,
    NodeCall,
    NodeFinished,
    NodeOutcome,
    NodeQueued,
    NodeRetrying,
    NodeStarted,
    NodeStatus,
    StepRecord,
)
from streamlet.validator import (
    CompiledFlow,
    check_backend_capabilities,
    compile_flow,
    to_static_path,
)

__all__ = ["eval_node"]


def _collect_allowed_spawn_ids(spawns: tuple[Expr, ...]) -> set[str]:
    allowed: set[str] = set()
    visited: set[int] = set()
    queue: list[Expr] = list(spawns)
    while queue:
        current = queue.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        for node in walk_expr(current):
            if isinstance(node, NodeExpr):
                allowed.add(node.spec.id)
                for nested in node.spec.spawns:
                    if id(nested) not in visited:
                        queue.append(nested)
    return allowed


def _validate_spawn_whitelist(spec: NodeSpec, sub_expr: Expr) -> None:
    if not spec.spawns:
        raise WiringError(
            f"Node {spec.id!r} dynamically spawned a subflow without declaring "
            "spawns=... (required when Checkpointer or cross_process is active)"
        )
    allowed_ids = _collect_allowed_spawn_ids(spec.spawns)
    for node in walk_expr(sub_expr):
        if isinstance(node, NodeExpr) and node.spec.id not in allowed_ids:
            raise WiringError(
                f"Dynamic subflow from node {spec.id!r} contains undeclared "
                f"node {node.spec.id!r}; declare it in spawns=..."
            )


def _extract_subflow_expr(
    spec: NodeSpec,
    raw_sub: Any,
    state: RunState,
) -> tuple[Expr, ExprDescriptor | None]:
    if isinstance(raw_sub, ExprDescriptor):
        return state.decode_expr(raw_sub), raw_sub
    candidate = raw_sub
    if not isinstance(candidate, EXPR_TYPES) and hasattr(candidate, "expr"):
        candidate = candidate.expr
    if not isinstance(candidate, EXPR_TYPES):
        raise WiringError(
            f"Dynamic subflow node {spec.id!r} returned non-Expr object "
            f"of type {type(raw_sub).__name__!r}"
        )
    return candidate, None


def _build_execution_host(
    spec: NodeSpec,
    step_path_str: str,
    state: RunState,
) -> ExecutionHost:
    """Create a per-``NodeCall`` isolated host with zero-allocation fast path."""
    if not state.events_active:
        return ExecutionHost(worker_env=state.worker_env)

    async def _on_started(attempt: int) -> None:
        await emit_event(
            state.sinks,
            NodeStarted(
                run_id=state.run_id,
                timestamp_ns=state.backend.now_ns(),
                step_path=step_path_str,
                node_id=spec.id,
                node_name=spec.name,
                attempt=attempt,
            ),
        )

    async def _on_retrying(
        attempt: int,
        error: ErrorRecord,
        delay_s: float,
    ) -> None:
        await emit_event(
            state.sinks,
            NodeRetrying(
                run_id=state.run_id,
                timestamp_ns=state.backend.now_ns(),
                step_path=step_path_str,
                node_id=spec.id,
                node_name=spec.name,
                attempt=attempt,
                error=error,
                delay_s=delay_s,
            ),
        )

    return ExecutionHost(
        worker_env=state.worker_env,
        on_started=_on_started,
        on_retrying=_on_retrying,
    )


async def _invoke_with_middlewares(
    call: NodeCall,
    host: ExecutionHost,
    state: RunState,
) -> NodeOutcome:
    """Run ``call`` through the middleware onion into ``backend.run_node``."""
    if not state.middlewares:
        return await state.backend.run_node(call, host)

    async def _terminal(current_call: NodeCall) -> NodeOutcome:
        return await state.backend.run_node(current_call, host)

    next_fn: NextFn = _terminal
    for mw in reversed(state.middlewares):
        prev_next = next_fn
        current_mw = mw

        async def _layer(
            current_call: NodeCall,
            _mw: Middleware = current_mw,
            _next: NextFn = prev_next,
        ) -> NodeOutcome:
            return await _mw(current_call, _next)

        next_fn = _layer

    return await next_fn(call)


def _elapsed_ns(start_ns: int | None, end_ns: int) -> int:
    if start_ns is None:
        return 0
    return max(0, end_ns - start_ns)


async def _execute_node_call(
    spec: NodeSpec,
    step_path_str: str,
    leaf_static: StepPath,
    eval_input: EvalInput,
    state: RunState,
) -> NodeOutcome:
    """Build ``NodeCall``/``ExecutionHost``, emit lifecycle events, and execute."""
    call_args, call_kwargs = build_node_call_args(leaf_static, eval_input, state)
    effective_validate = state.validate if spec.validate is None else spec.validate
    call = NodeCall(
        run_id=state.run_id,
        flow_name=state.flow_name,
        step_path=step_path_str,
        spec=spec,
        args=call_args,
        kwargs=call_kwargs,
        validate=effective_validate,
        timeout_s=spec.timeout_s,
        retry=spec.retry,
        tags=spec.tags,
        meta=spec.meta,
        metadata=state.metadata,
        headers=EMPTY_STR_MAPPING,
        is_replaying=state.backend.is_replaying(),
    )
    host = _build_execution_host(spec, step_path_str, state)
    start_ns: int | None = None
    if state.events_active:
        start_ns = state.backend.now_ns()
        await emit_event(
            state.sinks,
            NodeQueued(
                run_id=state.run_id,
                timestamp_ns=start_ns,
                step_path=step_path_str,
                node_id=spec.id,
                node_name=spec.name,
            ),
        )

    try:
        outcome = await _invoke_with_middlewares(call, host, state)
    except Exception as exc:
        if state.events_active:
            end_ns = state.backend.now_ns()
            status = (
                NodeStatus.CANCELLED
                if isinstance(exc, NodeTimeoutError)
                else NodeStatus.FAILED
            )
            await emit_event(
                state.sinks,
                NodeFinished(
                    run_id=state.run_id,
                    timestamp_ns=end_ns,
                    step_path=step_path_str,
                    status=status,
                    node_id=spec.id,
                    node_name=spec.name,
                    error=ErrorRecord.from_exception(exc),
                    duration_ns=_elapsed_ns(start_ns, end_ns),
                ),
            )
        raise
    except BaseException:
        if state.events_active:
            end_ns = state.backend.now_ns()
            await emit_event(
                state.sinks,
                NodeFinished(
                    run_id=state.run_id,
                    timestamp_ns=end_ns,
                    step_path=step_path_str,
                    status=NodeStatus.CANCELLED,
                    node_id=spec.id,
                    node_name=spec.name,
                    duration_ns=_elapsed_ns(start_ns, end_ns),
                ),
            )
        raise

    if state.events_active:
        end_ns = state.backend.now_ns()
        await emit_event(
            state.sinks,
            NodeFinished(
                run_id=state.run_id,
                timestamp_ns=end_ns,
                step_path=step_path_str,
                status=NodeStatus.COMPLETED,
                node_id=spec.id,
                node_name=spec.name,
                attempt=outcome.attempt,
                cached=outcome.cached,
                duration_ns=_elapsed_ns(start_ns, end_ns),
            ),
        )
    return outcome


def _compile_subflow(sub_expr: Expr, state: RunState) -> CompiledFlow:
    """Compile and capability-check a dynamically spawned subflow."""
    sub_compiled = compile_flow(sub_expr)
    check_backend_capabilities(
        sub_compiled,
        state.backend.capabilities,
        has_checkpointer=state.checkpointer is not None,
        middlewares=state.middlewares,
    )
    return sub_compiled


async def _run_subflow(
    expr: NodeExpr,
    node_path: StepPath,
    sub_compiled: CompiledFlow,
    outputs: dict[StepPath, Any],
    state: RunState,
    eval_expr: EvalExprFn,
) -> Any:
    """Execute a validated dynamically spawned subflow under ``$sub``."""
    sub_path = (*node_path, PATH_SUBFLOW)
    sub_cursor = EvalCursor(step_path=sub_path, scope_prefixes=(sub_path,))
    sub_state = state.for_subflow(sub_compiled)
    result = await eval_expr(
        sub_compiled.expr,
        sub_cursor,
        EvalInput(is_entry=True),
        {},
        sub_state,
    )
    if isinstance(result, Paused):
        return result
    final_val = None if expr.spec.void else result
    if id(expr) in state.compiled.retained_expr_ids:
        outputs[node_path] = final_val
    return final_val


async def _handle_subflow_outcome(
    expr: NodeExpr,
    node_path: StepPath,
    step_path_str: str,
    outcome: NodeOutcome,
    outputs: dict[StepPath, Any],
    state: RunState,
    eval_expr: EvalExprFn,
) -> Any:
    """Enforce depth/whitelist, compile, persist atomically, and run subflow."""
    if state.subflow_depth >= MAX_SUBFLOW_DEPTH:
        raise RecursionError(
            f"Dynamic subflow exceeded maximum recursion depth ({MAX_SUBFLOW_DEPTH})"
        )
    raw_sub = await state.backend.resolve(outcome.value)
    sub_expr, descriptor = _extract_subflow_expr(expr.spec, raw_sub, state)
    if state.checkpointer is not None or state.backend.capabilities.cross_process:
        _validate_spawn_whitelist(expr.spec, sub_expr)
    sub_compiled = _compile_subflow(sub_expr, state)
    if state.checkpointer is not None:
        saved_descriptor = (
            descriptor if descriptor is not None else state.encode_expr(sub_expr)
        )
        await state.checkpointer.save_step(
            StepRecord(
                run_id=state.run_id,
                step_path=step_path_str,
                node_id=expr.spec.id,
                status=NodeStatus.COMPLETED,
                subflow=saved_descriptor,
                attempt=outcome.attempt,
            )
        )
    return await _run_subflow(expr, node_path, sub_compiled, outputs, state, eval_expr)


async def eval_node(
    expr: NodeExpr,
    cursor: EvalCursor,
    eval_input: EvalInput,
    outputs: dict[StepPath, Any],
    state: RunState,
    eval_expr: EvalExprFn,
) -> Any:
    """Evaluate a leaf ``NodeExpr`` with replay, checkpointing, and subflows."""
    node_path = (*cursor.step_path, node_segment(expr.spec.name))
    step_path_str = format_step_path(node_path)
    recorded = state.history.get(step_path_str)

    if recorded is not None:
        if recorded.node_id != expr.spec.id:
            raise ReplayDeterminismError(
                f"Step {step_path_str!r} recorded node_id={recorded.node_id!r}, "
                f"expected {expr.spec.id!r}"
            )
        if recorded.status is NodeStatus.COMPLETED:
            if recorded.subflow is not None:
                sub_expr = state.decode_expr(recorded.subflow)
                sub_compiled = _compile_subflow(sub_expr, state)
                return await _run_subflow(
                    expr,
                    node_path,
                    sub_compiled,
                    outputs,
                    state,
                    eval_expr,
                )
            replayed = None if expr.spec.void else state.decode(recorded.payload)
            if id(expr) in state.compiled.retained_expr_ids:
                outputs[node_path] = replayed
            return replayed

    root_prefix_len = len(cursor.scope_prefixes[0])
    leaf_static = to_static_path(node_path[root_prefix_len:])
    outcome = await _execute_node_call(
        expr.spec,
        step_path_str,
        leaf_static,
        eval_input,
        state,
    )
    if outcome.is_subflow:
        return await _handle_subflow_outcome(
            expr,
            node_path,
            step_path_str,
            outcome,
            outputs,
            state,
            eval_expr,
        )

    final_val = None if expr.spec.void else outcome.value
    if state.checkpointer is not None:
        final_val = await state.backend.resolve(final_val)
        await state.checkpointer.save_step(
            StepRecord(
                run_id=state.run_id,
                step_path=step_path_str,
                node_id=expr.spec.id,
                status=NodeStatus.COMPLETED,
                payload=state.encode(final_val),
                attempt=outcome.attempt,
            )
        )
    if id(expr) in state.compiled.retained_expr_ids:
        outputs[node_path] = final_val
    return final_val
