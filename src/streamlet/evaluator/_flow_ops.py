"""Sequential, binding, looping, and lexical-alias AST evaluators.

Implements evaluation for ``Bind``, ``Seq``, ``Loop``, and ``Named``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from streamlet.ast import (
    Bind,
    Loop,
    Named,
    Seq,
    StepPath,
    loop_segment,
    named_segment,
    seq_segment,
)
from streamlet.evaluator._state import (
    EvalCursor,
    EvalExprFn,
    EvalInput,
    Paused,
    RunState,
    resolve_bound_value,
)

__all__ = [
    "eval_bind",
    "eval_loop",
    "eval_named",
    "eval_seq",
]


async def eval_bind(
    expr: Bind,
    cursor: EvalCursor,
    eval_input: EvalInput,
    outputs: dict[StepPath, Any],
    state: RunState,
    eval_expr: EvalExprFn,
) -> Any:
    """Evaluate a ``Bind`` node, resolving ``OutputRef`` and ``Error`` args."""
    resolved_args = tuple(
        resolve_bound_value(arg, cursor, outputs, state) for arg in expr.args
    )
    resolved_kwargs = {
        key: resolve_bound_value(val, cursor, outputs, state)
        for key, val in expr.kwargs.items()
    }
    child_input = replace(
        eval_input,
        bound_args=(*resolved_args, *eval_input.bound_args),
        bound_kwargs={**resolved_kwargs, **eval_input.bound_kwargs},
    )
    result = await eval_expr(expr.expr, cursor, child_input, outputs, state)
    if isinstance(result, Paused):
        return result
    if id(expr) in state.compiled.retained_expr_ids:
        outputs[cursor.step_path] = result
    return result


async def eval_seq(
    expr: Seq,
    cursor: EvalCursor,
    eval_input: EvalInput,
    outputs: dict[StepPath, Any],
    state: RunState,
    eval_expr: EvalExprFn,
) -> Any:
    """Evaluate a sequential ``Seq`` pipeline."""
    current_input = eval_input
    result: Any = None
    for idx, step in enumerate(expr.steps):
        step_cursor = EvalCursor(
            step_path=(*cursor.step_path, seq_segment(idx)),
            scope_prefixes=cursor.scope_prefixes,
            active_error=cursor.active_error,
        )
        result = await eval_expr(step, step_cursor, current_input, outputs, state)
        if isinstance(result, Paused):
            return result
        current_input = EvalInput(
            pipe=result,
            is_entry=False,
            in_loop_repeat=False,
        )
    return result


async def eval_loop(
    expr: Loop,
    cursor: EvalCursor,
    eval_input: EvalInput,
    outputs: dict[StepPath, Any],
    state: RunState,
    eval_expr: EvalExprFn,
) -> Any:
    """Evaluate a bounded ``Loop`` node with optional ``until`` predicate."""
    current_input = eval_input
    last_val: Any = None
    for idx in range(expr.max_steps):
        iter_path = (*cursor.step_path, loop_segment(idx))
        iter_cursor = EvalCursor(
            step_path=iter_path,
            scope_prefixes=(*cursor.scope_prefixes, iter_path),
            active_error=cursor.active_error,
        )
        val = await eval_expr(
            expr.body,
            iter_cursor,
            current_input,
            dict(outputs),
            state,
        )
        if isinstance(val, Paused):
            return val
        if expr.until is not None:
            resolved = await state.backend.resolve(val)
            if expr.until(resolved):
                return resolved
            last_val = resolved
        else:
            last_val = val
        current_input = EvalInput(
            pipe=last_val,
            is_entry=False,
            in_loop_repeat=True,
        )
    return last_val


async def eval_named(
    expr: Named,
    cursor: EvalCursor,
    eval_input: EvalInput,
    outputs: dict[StepPath, Any],
    state: RunState,
    eval_expr: EvalExprFn,
) -> Any:
    """Evaluate a ``Named`` lexical alias wrapper."""
    named_path = (*cursor.step_path, named_segment(expr.alias))
    child_cursor = EvalCursor(
        step_path=named_path,
        scope_prefixes=cursor.scope_prefixes,
        active_error=cursor.active_error,
    )
    result = await eval_expr(expr.expr, child_cursor, eval_input, outputs, state)
    if isinstance(result, Paused):
        return result
    if id(expr) in state.compiled.retained_expr_ids:
        outputs[named_path] = result
    return result
