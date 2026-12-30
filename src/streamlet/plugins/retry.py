"""Layer 6a: Built-in retry middleware with backoff and attempt history notes."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Final

import anyio

from streamlet import _concurrency, _helpers
from streamlet._concurrency import (
    _ACTIVE_CANCEL_SCOPES,
    _build_flow_timeout_error,
    _check_not_cancelled,
    _ScopedCancelEvent,
)
from streamlet._context import NextCall, NodeCall
from streamlet._results import ErrorRecord, _error_record_from_exception
from streamlet.exceptions import RetryExhaustedError
from streamlet.spec import RetryPolicy


class RetryMiddleware:
    """Built-in :class:`~streamlet.plugins.Middleware` enforcing ``RetryPolicy``."""

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Retry failing attempts with capped exponential backoff and budget checks."""
        await _check_not_cancelled(call)
        policy = call.retry
        if policy is None:
            return await _invoke_attempt(call, call_next)
        started_at = time.monotonic()
        attempt = 1
        last_error: ErrorRecord | None = None
        summaries: list[str] = []
        while True:
            await _check_not_cancelled(call)
            try:
                effective_timeout = _concurrency.cap_timeout_to_flow_deadline(
                    call.timeout_seconds,
                    flow_deadline_mono=call._flow_deadline_mono,
                    flow_timeout_seconds=call._flow_timeout_seconds,
                    run_id=call.run_id,
                    node_name=call.spec.name,
                    detail="before retry",
                    node_path=call.node_path,
                )
                attempt_call = replace(
                    call,
                    attempt=attempt,
                    timeout_seconds=effective_timeout,
                    last_error=last_error,
                )
                return await _invoke_attempt(attempt_call, call_next)
            except Exception as exc:
                try:
                    if not policy.should_retry(exc):
                        raise
                    summaries.append(
                        f"#{attempt} {type(exc).__name__}: {_helpers.safe_str(exc)}"
                    )
                    delay_seconds = _check_retry_budgets(
                        call, policy, attempt, started_at, exc, summaries
                    )
                except Exception as escaping:
                    _helpers.attach_streamlet_note(
                        escaping,
                        node_name=call.spec.name,
                        node_path=call.node_path,
                        attempt=attempt,
                        run_id=call.run_id,
                    )
                    raise
                last_error = _error_record_from_exception(
                    ErrorRecord,
                    exc,
                    retryable=None,
                    seen=frozenset(),
                    default_origin=(call.spec.name, call.node_path),
                )
                if delay_seconds > 0.0:
                    await anyio.sleep(delay_seconds)
                attempt += 1


# --- Internal Retry Budget and Attempt Helpers ---


_MAX_NOTE_HEAD: Final[int] = 5
_MAX_NOTE_TAIL: Final[int] = 5


def _attach_attempt_history_note(
    err: RetryExhaustedError, summaries: Sequence[str]
) -> None:
    if len(summaries) <= 1:
        return
    add_note = getattr(err, "add_note", None)
    if not callable(add_note):
        return
    limit = _MAX_NOTE_HEAD + _MAX_NOTE_TAIL
    if len(summaries) <= limit:
        lines = list(summaries)
    else:
        omitted = len(summaries) - limit
        lines = [
            *summaries[:_MAX_NOTE_HEAD],
            f"... ({omitted} more attempt(s) omitted)",
            *summaries[-_MAX_NOTE_TAIL:],
        ]
    try:
        add_note("Attempt history:\n" + "\n".join(f"  {line}" for line in lines))
    except Exception:
        return


def _check_retry_budgets(
    call: NodeCall,
    policy: RetryPolicy,
    attempt: int,
    started_at: float,
    exc: Exception,
    summaries: Sequence[str],
) -> float:
    node_name = call.spec.name
    if attempt >= policy.max_attempts:
        if policy.max_attempts == 1:
            raise exc
        err = RetryExhaustedError(
            f"Node {node_name!r} exhausted {policy.max_attempts} attempts: "
            f"{_helpers.safe_str(exc)}",
            attempts=policy.max_attempts,
            last_exception=exc,
            attempt_errors=tuple(summaries),
            node_name=node_name,
            node_path=call.node_path,
        )
        _attach_attempt_history_note(err, summaries)
        raise err from exc
    delay_seconds = policy.compute_delay(attempt)
    if (
        policy.max_total_seconds is not None
        and (time.monotonic() - started_at) + delay_seconds >= policy.max_total_seconds
    ):
        err = RetryExhaustedError(
            f"Node {node_name!r} exceeded max_total_seconds "
            f"({policy.max_total_seconds}s) after {attempt} attempt(s): "
            f"{type(exc).__name__}: {_helpers.safe_str(exc)}",
            attempts=attempt,
            last_exception=exc,
            attempt_errors=tuple(summaries),
            node_name=node_name,
            node_path=call.node_path,
        )
        _attach_attempt_history_note(err, summaries)
        raise err from exc
    if (
        call._flow_deadline_mono is not None
        and time.monotonic() + delay_seconds >= call._flow_deadline_mono
    ):
        raise _build_flow_timeout_error(
            call.run_id,
            call._flow_timeout_seconds,
            detail="during retry backoff",
            node_name=node_name,
            node_path=call.node_path,
        ) from exc
    return delay_seconds


async def _invoke_attempt(call: NodeCall, call_next: NextCall) -> Any:
    attempt_event = _ScopedCancelEvent(
        parent=call.cancel_event,
        scopes=_ACTIVE_CANCEL_SCOPES.get(),
        deadline_mono=call._flow_deadline_mono,
        is_attempt_scoped=True,
    )
    attempt_call = replace(call, cancel_event=attempt_event)
    try:
        return await call_next(attempt_call)
    finally:
        attempt_event.mark_finished()


__all__ = ["RetryMiddleware"]
