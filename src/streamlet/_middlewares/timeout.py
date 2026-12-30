"""Layer 6a (internal): Built-in per-attempt timeout middleware."""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from typing import Any, NoReturn

import anyio
import anyio.lowlevel

from streamlet import _helpers, plugins
from streamlet._concurrency import (
    _ACTIVE_CANCEL_SCOPES,
    _FLOW_TIMEOUT_TRACKER,
    _build_flow_timeout_error,
    _ScopedCancelEvent,
    _with_cancel_scope,
)
from streamlet.exceptions import FlowTimeoutError, NodeTimeoutError


class TimeoutMiddleware:
    """Built-in :class:`~streamlet.plugins.Middleware` enforcing per-attempt timeout."""

    async def __call__(
        self, call: plugins.NodeCall, call_next: plugins.NextCall
    ) -> Any:
        """Enforce ``call.timeout_seconds`` via ``anyio.CancelScope``."""
        if (
            call.timeout_seconds is None
            and call._deadline_mono is None
            and call._flow_deadline_mono is None
        ):
            return await call_next(call)
        budget = _resolve_timeout_budget(call, time.monotonic())
        if budget is None:
            return await call_next(call)
        effective_timeout, effective_deadline = budget
        if effective_timeout <= 0.0:
            expired_call = replace(call, _deadline_mono=effective_deadline)
            reported = call.timeout_seconds if call.timeout_seconds is not None else 0.0
            await _raise_timeout_error(call, expired_call, reported)
        flow_tracker = _FLOW_TIMEOUT_TRACKER.get()
        if (
            flow_tracker is not None
            and call._flow_deadline_mono is not None
            and effective_deadline >= call._flow_deadline_mono
        ):
            # _RunSession.eval_root exclusively owns flow_timeout via its outer
            # CancelScope; skip creating a competing inner scope here.
            return await call_next(call)
        return await self._run_with_scope(
            call, call_next, effective_timeout, effective_deadline
        )

    async def _run_with_scope(
        self,
        call: plugins.NodeCall,
        call_next: plugins.NextCall,
        effective_timeout: float,
        effective_deadline: float,
    ) -> Any:
        attempt_call = call
        result: Any = None
        try:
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
        except FlowTimeoutError:
            _mark_cancelled(call.cancel_event, force=True)
            raise
        if scope.cancelled_caught or scope.cancel_called:
            await _raise_timeout_error(call, attempt_call, effective_timeout)
        return result


# --- Internal Budget and Cancellation Helpers ---


def _resolve_timeout_budget(
    call: plugins.NodeCall, now: float
) -> tuple[float, float] | None:
    requested_timeout = (
        _helpers.validate_positive_finite("timeout_seconds", call.timeout_seconds)
        if call.timeout_seconds is not None
        else None
    )
    best_timeout: float | None = requested_timeout
    best_deadline: float | None = (
        now + requested_timeout if requested_timeout is not None else None
    )
    for deadline in (call._deadline_mono, call._flow_deadline_mono):
        if deadline is None:
            continue
        remaining_seconds = deadline - now
        if best_timeout is None or remaining_seconds < best_timeout:
            best_timeout = remaining_seconds
            best_deadline = deadline
    if best_timeout is None or best_deadline is None:
        return None
    return best_timeout, best_deadline


def _build_timeout_error(call: plugins.NodeCall, timeout_seconds: float) -> Exception:
    flow_deadline = call._flow_deadline_mono
    node_name = call.spec.name
    if flow_deadline is not None and (
        (call._deadline_mono is not None and call._deadline_mono >= flow_deadline)
        or time.monotonic() >= flow_deadline
    ):
        flow_timeout = (
            call._flow_timeout_seconds
            if call._flow_timeout_seconds is not None
            else timeout_seconds
        )
        return _build_flow_timeout_error(
            call.run_id,
            flow_timeout,
            detail=f"at {call.step_path!r}",
            node_name=node_name,
            step_path=call.step_path,
        )
    return NodeTimeoutError(
        f"Node {node_name!r} timed out ({timeout_seconds}s, attempt {call.attempt})",
        timeout_seconds=timeout_seconds,
        node_name=node_name,
        step_path=call.step_path,
    )


def _mark_cancelled(
    cancel_event: threading.Event | None, *, force: bool = False
) -> None:
    if isinstance(cancel_event, _ScopedCancelEvent) and (
        force or cancel_event.is_attempt_scoped
    ):
        cancel_event.set()


async def _raise_timeout_error(
    call: plugins.NodeCall,
    attempt_call: plugins.NodeCall,
    timeout_seconds: float,
) -> NoReturn:
    err = _build_timeout_error(attempt_call, timeout_seconds)
    await anyio.lowlevel.checkpoint()
    _mark_cancelled(call.cancel_event, force=isinstance(err, FlowTimeoutError))
    raise err
