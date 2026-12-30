"""Layer 6 (internal): Built-in timeout, retry, and logging middlewares."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Final, NoReturn

import anyio
import anyio.lowlevel

from streamlet import _concurrency, _helpers, plugins
from streamlet._concurrency import (
    _ACTIVE_CANCEL_SCOPES,
    _FLOW_TIMEOUT_TRACKER,
    _build_flow_timeout_error,
    _check_not_cancelled,
    _ScopedCancelEvent,
    _with_cancel_scope,
)
from streamlet.exceptions import (
    FlowControlSignal,
    FlowTimeoutError,
    NodeTimeoutError,
    RetryExhaustedError,
)
from streamlet.steps import RetryPolicy
from streamlet.validation import PydanticValidationMiddleware

# --- Public Built-in Middlewares & Stack Factory (re-exported by runner) ---


def default_middlewares(
    before_retry: Sequence[plugins.Middleware] = (),
    per_attempt: Sequence[plugins.Middleware] = (),
    *,
    validate: bool = True,
) -> tuple[plugins.Middleware, ...]:
    """Build the default explicit layered middleware stack in outer-to-inner order.

    Default order:
    ``(*before_retry, RetryMiddleware(), *per_attempt,
    [PydanticValidationMiddleware()], TimeoutMiddleware())``.
    """
    stack: list[plugins.Middleware] = [*before_retry, RetryMiddleware(), *per_attempt]
    if _helpers.validate_bool("validate", validate):
        stack.append(PydanticValidationMiddleware())
    stack.append(TimeoutMiddleware())
    return tuple(stack)


class TimeoutMiddleware:
    """Built-in :class:`~streamlet.plugins.Middleware` enforcing per-attempt timeout."""

    async def __call__(
        self, call: plugins.NodeCall, call_next: plugins.NextCall
    ) -> Any:
        """Enforce ``call.timeout_seconds`` via ``anyio.fail_after``."""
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
            # fail_after scope; skip creating a competing inner scope here.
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
        try:
            with (
                anyio.fail_after(effective_timeout) as scope,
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
        except TimeoutError as exc:
            if isinstance(exc, FlowTimeoutError):
                _mark_cancelled(call.cancel_event, force=True)
                raise
            if not scope.cancelled_caught and not scope.cancel_called:
                raise
            await _raise_timeout_error(call, attempt_call, effective_timeout, exc)
        if scope.cancel_called:
            await _raise_timeout_error(call, attempt_call, effective_timeout)
        return result


class RetryMiddleware:
    """Built-in :class:`~streamlet.plugins.Middleware` enforcing ``RetryPolicy``."""

    async def __call__(
        self, call: plugins.NodeCall, call_next: plugins.NextCall
    ) -> Any:
        """Retry failing attempts with capped exponential backoff and budget checks."""
        await _check_not_cancelled(call)
        policy = call.retry
        if policy is None:
            return await _invoke_attempt(call, call_next)
        started_at = time.monotonic()
        attempt = 1
        last_error: plugins.ErrorRecord | None = None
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
                    step_path=call.step_path,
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
                        step_path=call.step_path,
                        attempt=attempt,
                        run_id=call.run_id,
                    )
                    raise
                last_error = plugins._error_record_from_exception(
                    plugins.ErrorRecord,
                    exc,
                    retryable=None,
                    seen=frozenset(),
                    default_origin=(call.spec.name, call.step_path),
                )
                if delay_seconds > 0.0:
                    await anyio.sleep(delay_seconds)
                attempt += 1


class LoggingMiddleware:
    """Built-in :class:`~streamlet.plugins.Middleware` logging node lifecycle events."""

    def __init__(
        self, logger_name: str = "streamlet", level: int = logging.INFO
    ) -> None:
        self._logger = logging.getLogger(logger_name)
        self._level = level

    async def __call__(
        self, call: plugins.NodeCall, call_next: plugins.NextCall
    ) -> Any:
        """Log node start, completion duration, suspension, cancellation, or failure."""
        if not self._logger.isEnabledFor(self._level):
            return await call_next(call)
        start_ns = time.perf_counter_ns()
        self._logger.log(
            self._level,
            "Node started: run_id=%s path=%s node=%s attempt=%d",
            call.run_id,
            call.step_path,
            call.spec.name,
            call.attempt,
        )
        try:
            result = await call_next(call)
        except FlowControlSignal:
            self._log_outcome("suspended", call, start_ns)
            raise
        except anyio.get_cancelled_exc_class():
            self._log_outcome("cancelled", call, start_ns)
            raise
        except Exception as exc:
            self._log_outcome("failed", call, start_ns, error=exc)
            raise
        self._log_outcome("finished", call, start_ns)
        return result

    def _log_outcome(
        self,
        label: str,
        call: plugins.NodeCall,
        start_ns: int,
        error: BaseException | None = None,
    ) -> None:
        duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        if error is None:
            self._logger.log(
                self._level,
                "Node %s: run_id=%s path=%s node=%s attempt=%d ms=%.2f",
                label,
                call.run_id,
                call.step_path,
                call.spec.name,
                call.attempt,
                duration_ms,
            )
            return
        self._logger.log(
            self._level,
            "Node %s: run_id=%s path=%s node=%s attempt=%d ms=%.2f error=%s",
            label,
            call.run_id,
            call.step_path,
            call.spec.name,
            call.attempt,
            duration_ms,
            f"{type(error).__name__}: {_helpers.safe_str(error)}",
        )


# --- Internal Budget, Cancellation, and Stack Toggle Helpers ---


def _toggle_validation_middleware(
    current: tuple[plugins.Middleware, ...], validate: bool
) -> tuple[plugins.Middleware, ...]:
    """Return ``current`` with :class:`PydanticValidationMiddleware` toggled."""
    if not _helpers.validate_bool("validate", validate):
        return tuple(
            mw for mw in current if not isinstance(mw, PydanticValidationMiddleware)
        )
    if any(isinstance(mw, PydanticValidationMiddleware) for mw in current):
        return current
    items = list(current)
    timeout_indices = [
        idx for idx, mw in enumerate(items) if isinstance(mw, TimeoutMiddleware)
    ]
    if timeout_indices:
        items.insert(timeout_indices[0], PydanticValidationMiddleware())
        return tuple(items)
    items.append(PydanticValidationMiddleware())
    return tuple(items)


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
    cause: BaseException | None = None,
) -> NoReturn:
    err = _build_timeout_error(attempt_call, timeout_seconds)
    await anyio.lowlevel.checkpoint()
    _mark_cancelled(call.cancel_event, force=isinstance(err, FlowTimeoutError))
    if cause is None:
        raise err
    raise err from cause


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
    call: plugins.NodeCall,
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
            step_path=call.step_path,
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
            step_path=call.step_path,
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
            step_path=call.step_path,
        ) from exc
    return delay_seconds


async def _invoke_attempt(call: plugins.NodeCall, call_next: plugins.NextCall) -> Any:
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
