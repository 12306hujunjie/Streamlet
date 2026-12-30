"""Layer 6a: Built-in per-attempt timeout middleware."""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from typing import Any, NoReturn

import anyio
import anyio.lowlevel

from streamlet import _helpers
from streamlet._concurrency import (
    _ACTIVE_CANCEL_SCOPES,
    _ScopedCancelEvent,
    _with_cancel_scope,
)
from streamlet._context import NextCall, NodeCall
from streamlet.exceptions import NodeTimeoutError


class TimeoutMiddleware:
    """Built-in :class:`~streamlet.plugins.Middleware` enforcing per-attempt timeout."""

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Enforce ``call.timeout_seconds`` via ``anyio.CancelScope``."""
        if call.timeout_seconds is None and call._deadline_mono is None:
            return await call_next(call)
        budget = _resolve_timeout_budget(call, time.monotonic())
        if budget is None:
            return await call_next(call)
        effective_timeout, effective_deadline = budget
        if effective_timeout <= 0.0:
            reported = call.timeout_seconds if call.timeout_seconds is not None else 0.0
            await _raise_timeout_error(call, reported)
        return await self._run_with_scope(
            call, call_next, effective_timeout, effective_deadline
        )

    async def _run_with_scope(
        self,
        call: NodeCall,
        call_next: NextCall,
        effective_timeout: float,
        effective_deadline: float,
    ) -> Any:
        result: Any = None
        with (
            anyio.CancelScope(
                deadline=anyio.current_time() + effective_timeout
            ) as scope,
            _with_cancel_scope(scope),
        ):
            attempt_event = _ScopedCancelEvent(
                parent=call.cancel_event,
                scopes=_ACTIVE_CANCEL_SCOPES.get(),
                is_attempt_scoped=True,
            )
            attempt_call = replace(
                call,
                timeout_seconds=effective_timeout,
                cancel_event=attempt_event,
                _deadline_mono=effective_deadline,
            )
            try:
                result = await call_next(attempt_call)
            except anyio.get_cancelled_exc_class():
                attempt_event.set()
                _mark_cancelled(call.cancel_event)
                raise
            finally:
                if scope.cancel_called:
                    attempt_event.set()
                attempt_event.mark_finished()
        if scope.cancelled_caught or scope.cancel_called:
            await _raise_timeout_error(attempt_call, effective_timeout)
        return result


# --- Internal Budget and Cancellation Helpers ---


def _resolve_timeout_budget(call: NodeCall, now: float) -> tuple[float, float] | None:
    requested_timeout = (
        _helpers.validate_positive_finite("timeout_seconds", call.timeout_seconds)
        if call.timeout_seconds is not None
        else None
    )
    best_timeout: float | None = requested_timeout
    best_deadline: float | None = (
        now + requested_timeout if requested_timeout is not None else None
    )
    if call._deadline_mono is not None:
        remaining_seconds = call._deadline_mono - now
        if best_timeout is None or remaining_seconds < best_timeout:
            best_timeout = remaining_seconds
            best_deadline = call._deadline_mono
    if best_timeout is None or best_deadline is None:
        return None
    return best_timeout, best_deadline


def _mark_cancelled(cancel_event: threading.Event | None) -> None:
    if isinstance(cancel_event, _ScopedCancelEvent) and cancel_event.is_attempt_scoped:
        cancel_event.set()


async def _raise_timeout_error(call: NodeCall, timeout_seconds: float) -> NoReturn:
    node_name = call.spec.name
    err = NodeTimeoutError(
        f"Node {node_name!r} timed out ({timeout_seconds}s, attempt {call.attempt})",
        timeout_seconds=timeout_seconds,
        node_name=node_name,
        node_path=call.node_path,
    )
    await anyio.lowlevel.checkpoint()
    raise err


__all__ = ["TimeoutMiddleware"]
