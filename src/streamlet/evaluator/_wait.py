"""Wait-node evaluation, deadline enforcement, and signal persistence.

This L1 submodule handles ``Wait`` replay, deadline expiration prior to late
signals, partial-resume token preservation, and ``SignalValue``/``SignalPaused``
recording.
"""

from __future__ import annotations

from typing import Any

from streamlet.ast import StepPath, Wait, format_step_path, wait_segment
from streamlet.evaluator._state import (
    EvalCursor,
    EvalExprFn,
    EvalInput,
    Paused,
    RunState,
    emit_event,
)
from streamlet.exceptions import PauseToken, WaitTimeoutError
from streamlet.spi import (
    UNSET,
    ErrorRecord,
    ExecutionBackend,
    NodeFinished,
    NodeStatus,
    SignalPaused,
    SignalRequest,
    SignalValue,
    StepRecord,
)

__all__ = ["eval_wait"]


async def _expire_wait(
    expr: Wait,
    step_path_str: str,
    paused_token: PauseToken | None,
    state: RunState,
) -> None:
    timeout_err = WaitTimeoutError(
        f"Wait {expr.key!r} at {step_path_str!r} exceeded deadline"
    )
    err_record = ErrorRecord.from_exception(timeout_err)
    if state.checkpointer is not None:
        await state.checkpointer.save_step(
            StepRecord(
                run_id=state.run_id,
                step_path=step_path_str,
                status=NodeStatus.CANCELLED,
                error=err_record,
                token=paused_token,
            )
        )
    if state.events_active:
        await emit_event(
            state.sinks,
            NodeFinished(
                run_id=state.run_id,
                timestamp_ns=state.backend.now_ns(),
                step_path=step_path_str,
                status=NodeStatus.CANCELLED,
                error=err_record,
            ),
        )
    raise timeout_err


def _resolve_wait_deadline(
    expr: Wait,
    paused_token: PauseToken | None,
    backend: ExecutionBackend,
) -> int | None:
    if paused_token is not None:
        return paused_token.deadline_ns
    if expr.timeout_s is not None:
        return backend.now_ns() + int(expr.timeout_s * 1_000_000_000)
    return None


async def _record_wait_outcome(
    step_path_str: str,
    sig_res: SignalValue | SignalPaused,
    state: RunState,
) -> Any:
    if isinstance(sig_res, SignalValue):
        if state.checkpointer is not None:
            await state.checkpointer.save_step(
                StepRecord(
                    run_id=state.run_id,
                    step_path=step_path_str,
                    status=NodeStatus.COMPLETED,
                    payload=state.encode(sig_res.value),
                )
            )
        if state.events_active:
            await emit_event(
                state.sinks,
                NodeFinished(
                    run_id=state.run_id,
                    timestamp_ns=state.backend.now_ns(),
                    step_path=step_path_str,
                    status=NodeStatus.COMPLETED,
                ),
            )
        return sig_res.value

    if state.checkpointer is not None:
        await state.checkpointer.save_step(
            StepRecord(
                run_id=state.run_id,
                step_path=step_path_str,
                status=NodeStatus.PAUSED,
                token=sig_res.token,
            )
        )
    if state.events_active:
        await emit_event(
            state.sinks,
            NodeFinished(
                run_id=state.run_id,
                timestamp_ns=state.backend.now_ns(),
                step_path=step_path_str,
                status=NodeStatus.PAUSED,
            ),
        )
    return Paused(tokens=(sig_res.token,))


async def eval_wait(
    expr: Wait,
    cursor: EvalCursor,
    _eval_input: EvalInput,
    _outputs: dict[StepPath, Any],
    state: RunState,
    _eval_expr: EvalExprFn,
) -> Any:
    """Evaluate a ``Wait`` node with replay, deadline priority, and pause."""
    step_path_str = format_step_path((*cursor.step_path, wait_segment(expr.key)))
    recorded = state.history.get(step_path_str)

    if recorded is not None:
        if recorded.status is NodeStatus.COMPLETED:
            return state.decode(recorded.payload)
        if recorded.status is NodeStatus.CANCELLED:
            msg = (
                recorded.error.message
                if recorded.error is not None
                else f"Wait {expr.key!r} timed out"
            )
            raise WaitTimeoutError(msg)

    paused_token = (
        recorded.token
        if recorded is not None and recorded.status is NodeStatus.PAUSED
        else state.pending_tokens.get(step_path_str)
    )
    deadline_ns = _resolve_wait_deadline(expr, paused_token, state.backend)
    if (
        paused_token is not None
        and deadline_ns is not None
        and state.backend.now_ns() > deadline_ns
    ):
        await _expire_wait(expr, step_path_str, paused_token, state)

    sig = state.matched_signals.get(step_path_str, UNSET)
    if (
        paused_token is not None
        and sig is UNSET
        and not state.backend.capabilities.blocking_wait
    ):
        return Paused(tokens=(paused_token,))

    req = SignalRequest(
        run_id=state.run_id,
        step_path=step_path_str,
        key=expr.key,
        schema=expr.schema,
        timeout_s=expr.timeout_s,
        deadline_ns=deadline_ns,
        signal=sig,
    )
    sig_res = await state.backend.wait_signal(req)
    return await _record_wait_outcome(step_path_str, sig_res, state)
