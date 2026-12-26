"""Parallel, routing, and error-handling combinator evaluators.

Implements evaluation for ``Par``, ``Map``, ``Route``, ``Catch``, and ``Safe``
with isolated branch output maps, deterministic failure/decision checkpointing,
and non-destructive pause aggregation.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from streamlet.ast import (
    PATH_CATCH_DEFAULT,
    PATH_CATCH_TRY,
    PATH_ROUTE_DECISION,
    PATH_ROUTE_DEFAULT,
    PATH_SAFE,
    Catch,
    Expr,
    Map,
    Par,
    Route,
    Safe,
    StepPath,
    catch_handler_segment,
    format_step_path,
    map_segment,
    par_segment,
    route_branch_segment,
)
from streamlet.evaluator._state import (
    EvalCursor,
    EvalExprFn,
    EvalInput,
    Paused,
    RunState,
    extract_single_input,
)
from streamlet.exceptions import ReplayDeterminismError, WiringError
from streamlet.spi import ErrorRecord, NodeStatus, Result, StepRecord

__all__ = [
    "eval_catch",
    "eval_map",
    "eval_par",
    "eval_route",
    "eval_safe",
]


def _route_key_equals(branch_key: Any, route_key: Any) -> bool:
    if isinstance(branch_key, bool) != isinstance(route_key, bool):
        return False
    return bool(branch_key == route_key)


def _match_route_branch(
    expr: Route,
    route_key: Any,
    decision_path: str,
) -> tuple[str, Expr]:
    for idx, (branch_key, branch_expr) in enumerate(expr.branches):
        if _route_key_equals(branch_key, route_key):
            return route_branch_segment(idx), branch_expr
    if expr.default is not None:
        return PATH_ROUTE_DEFAULT, expr.default
    raise WiringError(
        f"Route at {decision_path!r} has no branch matching {route_key!r} "
        "and no default branch"
    )


def _lookup_route_branch(
    expr: Route,
    branch_tag: str,
    decision_path: str,
) -> Expr:
    if branch_tag == PATH_ROUTE_DEFAULT and expr.default is not None:
        return expr.default
    for idx, (_, branch_expr) in enumerate(expr.branches):
        if route_branch_segment(idx) == branch_tag:
            return branch_expr
    raise ReplayDeterminismError(
        f"Persisted route branch {branch_tag!r} at {decision_path!r} "
        "does not exist in workflow"
    )


def _match_catch_handler(
    expr: Catch,
    err_record: ErrorRecord,
) -> tuple[str, Expr] | None:
    for idx, (exc_type, handler) in enumerate(expr.handlers):
        if err_record.matches(exc_type):
            return catch_handler_segment(idx), handler
    if expr.default is not None:
        return PATH_CATCH_DEFAULT, expr.default
    return None


async def eval_par(
    expr: Par,
    cursor: EvalCursor,
    eval_input: EvalInput,
    outputs: dict[StepPath, Any],
    state: RunState,
    eval_expr: EvalExprFn,
) -> Any:
    """Evaluate a parallel ``Par`` fan-out with isolated branch output maps."""
    branch_outputs: list[dict[StepPath, Any]] = [
        dict(outputs) for _ in range(len(expr.branches))
    ]
    branches: list[Callable[[], Awaitable[Any]]] = []

    for idx, branch in enumerate(expr.branches):
        branch_cursor = EvalCursor(
            step_path=(*cursor.step_path, par_segment(idx)),
            scope_prefixes=cursor.scope_prefixes,
            active_error=cursor.active_error,
        )
        local_outputs = branch_outputs[idx]

        async def _run_branch(
            _expr: Expr = branch,
            _cursor: EvalCursor = branch_cursor,
            _outputs: dict[StepPath, Any] = local_outputs,
        ) -> Any:
            return await eval_expr(_expr, _cursor, eval_input, _outputs, state)

        branches.append(_run_branch)

    results = await state.backend.run_parallel(branches, concurrency=state.concurrency)
    paused_tokens = tuple(
        token for item in results if isinstance(item, Paused) for token in item.tokens
    )
    if paused_tokens:
        return Paused(tokens=paused_tokens)

    for local_outputs in branch_outputs:
        outputs.update(local_outputs)
    return tuple(results)


async def eval_map(
    expr: Map,
    cursor: EvalCursor,
    eval_input: EvalInput,
    outputs: dict[StepPath, Any],
    state: RunState,
    eval_expr: EvalExprFn,
) -> Any:
    """Evaluate a dynamic ``Map`` fan-out over a resolved sequence."""
    raw_seq = extract_single_input(eval_input, "Map")
    resolved_seq = await state.backend.resolve(raw_seq)
    items = list(resolved_seq)
    if not items:
        return []

    effective_concurrency = (
        expr.concurrency if expr.concurrency is not None else state.concurrency
    )
    branches: list[Callable[[], Awaitable[Any]]] = []

    for idx, item in enumerate(items):
        item_path = (*cursor.step_path, map_segment(idx))
        item_cursor = EvalCursor(
            step_path=item_path,
            scope_prefixes=(*cursor.scope_prefixes, item_path),
            active_error=cursor.active_error,
        )
        item_input = EvalInput(
            pipe=item,
            is_entry=False,
            in_loop_repeat=False,
        )
        item_outputs = dict(outputs)

        async def _run_item(
            _cursor: EvalCursor = item_cursor,
            _input: EvalInput = item_input,
            _outputs: dict[StepPath, Any] = item_outputs,
        ) -> Any:
            return await eval_expr(expr.body, _cursor, _input, _outputs, state)

        branches.append(_run_item)

    results = await state.backend.run_parallel(
        branches,
        concurrency=effective_concurrency,
    )
    paused_tokens = tuple(
        token for item in results if isinstance(item, Paused) for token in item.tokens
    )
    if paused_tokens:
        return Paused(tokens=paused_tokens)
    return results


async def eval_route(
    expr: Route,
    cursor: EvalCursor,
    eval_input: EvalInput,
    outputs: dict[StepPath, Any],
    state: RunState,
    eval_expr: EvalExprFn,
) -> Any:
    """Evaluate a conditional ``Route`` branch, clearing pipe into the branch."""
    decision_path = format_step_path((*cursor.step_path, PATH_ROUTE_DECISION))
    recorded = state.history.get(decision_path)

    if recorded is not None and recorded.status is NodeStatus.COMPLETED:
        branch_tag = state.decode(recorded.payload)
        if not isinstance(branch_tag, str):
            raise ReplayDeterminismError(
                f"Persisted route decision at {decision_path!r} is not a string"
            )
        selected = _lookup_route_branch(expr, branch_tag, decision_path)
    else:
        raw_key = extract_single_input(eval_input, "Route")
        route_key = await state.backend.resolve(raw_key)
        branch_tag, selected = _match_route_branch(expr, route_key, decision_path)
        if state.checkpointer is not None:
            await state.checkpointer.save_step(
                StepRecord(
                    run_id=state.run_id,
                    step_path=decision_path,
                    status=NodeStatus.COMPLETED,
                    payload=state.encode(branch_tag),
                )
            )

    branch_cursor = EvalCursor(
        step_path=(*cursor.step_path, branch_tag),
        scope_prefixes=cursor.scope_prefixes,
        active_error=cursor.active_error,
    )
    branch_input = EvalInput(
        is_entry=False,
        in_loop_repeat=False,
    )
    return await eval_expr(selected, branch_cursor, branch_input, dict(outputs), state)


async def _run_catch_fallback(
    matched: tuple[str, Expr],
    cursor: EvalCursor,
    eval_input: EvalInput,
    err_record: ErrorRecord,
    outputs: dict[StepPath, Any],
    state: RunState,
    eval_expr: EvalExprFn,
) -> Any:
    fb_seg, fb_expr = matched
    fb_cursor = EvalCursor(
        step_path=(*cursor.step_path, fb_seg),
        scope_prefixes=cursor.scope_prefixes,
        active_error=err_record,
    )
    fb_input = EvalInput(
        pipe=eval_input.pipe,
        entry_args=eval_input.entry_args,
        entry_kwargs=eval_input.entry_kwargs,
        is_entry=eval_input.is_entry,
        in_loop_repeat=eval_input.in_loop_repeat,
    )
    return await eval_expr(fb_expr, fb_cursor, fb_input, dict(outputs), state)


async def eval_catch(
    expr: Catch,
    cursor: EvalCursor,
    eval_input: EvalInput,
    outputs: dict[StepPath, Any],
    state: RunState,
    eval_expr: EvalExprFn,
) -> Any:
    """Evaluate a ``Catch`` node with deterministic fallback replay."""
    try_path = (*cursor.step_path, PATH_CATCH_TRY)
    try_path_str = format_step_path(try_path)
    recorded_try = state.history.get(try_path_str)

    err_record: ErrorRecord | None = None
    if (
        recorded_try is not None
        and recorded_try.status is NodeStatus.FAILED
        and recorded_try.error is not None
    ):
        err_record = recorded_try.error
    else:
        primary_cursor = EvalCursor(
            step_path=try_path,
            scope_prefixes=cursor.scope_prefixes,
            active_error=cursor.active_error,
        )
        primary_outputs = dict(outputs)
        try:
            primary_result = await eval_expr(
                expr.primary,
                primary_cursor,
                eval_input,
                primary_outputs,
                state,
            )
        except Exception as exc:
            err_record = ErrorRecord.from_exception(exc)
            matched = _match_catch_handler(expr, err_record)
            if matched is None:
                raise
            if state.checkpointer is not None:
                await state.checkpointer.save_step(
                    StepRecord(
                        run_id=state.run_id,
                        step_path=try_path_str,
                        status=NodeStatus.FAILED,
                        error=err_record,
                    )
                )
            return await _run_catch_fallback(
                matched,
                cursor,
                eval_input,
                err_record,
                outputs,
                state,
                eval_expr,
            )

        if isinstance(primary_result, Paused):
            return primary_result
        outputs.update(primary_outputs)
        return primary_result

    matched = _match_catch_handler(expr, err_record)
    if matched is None:
        raise ReplayDeterminismError(
            f"Persisted Catch failure at {try_path_str!r} no longer matches any handler"
        )
    return await _run_catch_fallback(
        matched,
        cursor,
        eval_input,
        err_record,
        outputs,
        state,
        eval_expr,
    )


async def eval_safe(
    expr: Safe,
    cursor: EvalCursor,
    eval_input: EvalInput,
    outputs: dict[StepPath, Any],
    state: RunState,
    eval_expr: EvalExprFn,
) -> Any:
    """Evaluate a ``Safe`` node, persisting failures for deterministic resume."""
    safe_path = (*cursor.step_path, PATH_SAFE)
    safe_path_str = format_step_path(safe_path)
    recorded = state.history.get(safe_path_str)
    if (
        recorded is not None
        and recorded.status is NodeStatus.FAILED
        and recorded.error is not None
    ):
        return Result.failure(recorded.error)

    safe_cursor = EvalCursor(
        step_path=safe_path,
        scope_prefixes=cursor.scope_prefixes,
        active_error=cursor.active_error,
    )
    try:
        value = await eval_expr(
            expr.expr,
            safe_cursor,
            eval_input,
            dict(outputs),
            state,
        )
    except Exception as exc:
        err_record = ErrorRecord.from_exception(exc)
        if state.checkpointer is not None:
            await state.checkpointer.save_step(
                StepRecord(
                    run_id=state.run_id,
                    step_path=safe_path_str,
                    status=NodeStatus.FAILED,
                    error=err_record,
                )
            )
        return Result.failure(err_record)
    if isinstance(value, Paused):
        return value
    return Result.success(value)
