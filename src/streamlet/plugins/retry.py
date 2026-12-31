"""Layer 6a: Built-in retry middleware with backoff, total deadline, and events."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Final

import anyio

from streamlet import _helpers
from streamlet._context import (
    NextCall,
    NodeCall,
    _check_not_cancelled,
    _emit_event,
)
from streamlet.events.protocol import FlowEvent
from streamlet.exceptions import (
    ErrorRecord,
    RemoteNodeError,
    RetryExhaustedError,
    _error_record_from_exception,
    _safe_str,
)
from streamlet.spec import RetryPolicy


class RetryMiddleware:
    """Built-in :class:`~streamlet.plugins.Middleware` enforcing ``RetryPolicy``."""

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Retry failing attempts with capped exponential backoff and budget checks."""
        await _check_not_cancelled(call)
        policy = call.retry
        if policy is None:
            return await call_next(call)
        started_at = time.monotonic()
        effective_deadline = _resolve_retry_deadline(call, policy, started_at)
        attempt = 1
        last_error: ErrorRecord | None = None
        summaries: list[str] = []
        while True:
            await _check_not_cancelled(call)
            if call._tracker is not None:
                call._tracker.attempt = attempt
            try:
                attempt_call = replace(
                    call,
                    attempt=attempt,
                    last_error=last_error,
                    _deadline_mono=effective_deadline,
                )
                return await _invoke_attempt(attempt_call, call_next)
            except Exception as exc:
                delay = _handle_retry_exception(
                    call, policy, attempt, started_at, exc, summaries
                )
                last_error = _error_record_from_exception(
                    ErrorRecord,
                    exc,
                    seen=frozenset(),
                    default_origin=(call.spec.name, call.node_path),
                    attempts=attempt,
                    include_exception=True,
                )
                if call._event_sink is not None:
                    event_error = _error_record_from_exception(
                        ErrorRecord,
                        exc,
                        seen=frozenset(),
                        default_origin=(call.spec.name, call.node_path),
                        attempts=attempt,
                        include_exception=False,
                    )
                    await _emit_event(
                        call._event_sink,
                        FlowEvent(
                            kind="node.retrying",
                            run_id=call.run_id,
                            flow_name=call.flow_name,
                            timestamp=time.time(),
                            node_path=call.node_path,
                            node_name=call.spec.name,
                            attempt=attempt,
                            detail={
                                "started_at": (
                                    call._tracker.started_at
                                    if call._tracker is not None
                                    else None
                                ),
                                "next_attempt": attempt + 1,
                                "delay": delay,
                            },
                            error=event_error,
                        ),
                    )
                if delay > 0.0:
                    await anyio.sleep(delay)
                attempt += 1


_MAX_NOTE_HEAD: Final[int] = 5
_MAX_NOTE_TAIL: Final[int] = 5


def _resolve_retry_deadline(
    call: NodeCall, policy: RetryPolicy, started_at: float
) -> float | None:
    if policy.max_total is None:
        return call._deadline_mono
    total_deadline = started_at + policy.max_total
    if call._deadline_mono is None:
        return total_deadline
    return min(call._deadline_mono, total_deadline)


def _handle_retry_exception(
    call: NodeCall,
    policy: RetryPolicy,
    attempt: int,
    started_at: float,
    exc: Exception,
    summaries: list[str],
) -> float:
    try:
        if not policy.should_retry(exc):
            raise exc
        exc_label = (
            exc.record.type_name.rsplit(".", 1)[-1]
            if isinstance(exc, RemoteNodeError)
            else type(exc).__name__
        )
        exc_msg = (
            exc.record.message if isinstance(exc, RemoteNodeError) else _safe_str(exc)
        )
        summaries.append(f"#{attempt} {exc_label}: {exc_msg}")
        return _check_retry_budgets(call, policy, attempt, started_at, exc, summaries)
    except Exception as escaping:
        _helpers.attach_streamlet_note(
            escaping,
            node_name=call.spec.name,
            node_path=call.node_path,
            attempt=attempt,
            run_id=call.run_id,
        )
        raise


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
            f"{_safe_str(exc)}",
            attempts=policy.max_attempts,
            last_exception=exc,
            attempt_errors=tuple(summaries),
            node_name=node_name,
            node_path=call.node_path,
        )
        _attach_attempt_history_note(err, summaries)
        raise err from exc
    delay = policy.compute_delay(attempt)
    if (
        policy.max_total is not None
        and (time.monotonic() - started_at) + delay >= policy.max_total
    ):
        err = RetryExhaustedError(
            f"Node {node_name!r} exceeded max_total "
            f"({policy.max_total}s) after {attempt} attempt(s): "
            f"{type(exc).__name__}: {_safe_str(exc)}",
            attempts=attempt,
            last_exception=exc,
            attempt_errors=tuple(summaries),
            node_name=node_name,
            node_path=call.node_path,
        )
        _attach_attempt_history_note(err, summaries)
        raise err from exc
    return delay


async def _invoke_attempt(call: NodeCall, call_next: NextCall) -> Any:
    attempt_event = threading.Event()
    try:
        return await call_next(replace(call, cancel_event=attempt_event))
    except anyio.get_cancelled_exc_class():
        attempt_event.set()
        raise


__all__ = ["RetryMiddleware"]
