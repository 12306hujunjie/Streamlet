"""Built-in general-purpose middlewares and default middleware stack assembly."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, NoReturn

import anyio
import anyio.lowlevel

from streamlet import spi
from streamlet._concurrency import (
    _ACTIVE_CANCEL_SCOPES,
    _FLOW_TIMEOUT_CTX,
    _AttemptCancelEvent,
    _build_flow_timeout_error,
    _check_not_cancelled,
    _with_cancel_scope,
)
from streamlet._primitives import safe_str, validate_bool, validate_positive_finite
from streamlet.exceptions import (
    FlowControlSignal,
    FlowTimeoutError,
    NodeTimeoutError,
    RetryExhaustedError,
)
from streamlet.ir import RetryPolicy
from streamlet.validation import PydanticValidationMiddleware


def _build_timeout_error(call: spi.NodeCall, timeout_s: float) -> Exception:
    flow_deadline = call._flow_deadline_mono
    node_name = call.spec.name
    if flow_deadline is not None and (
        (call._deadline_mono is not None and call._deadline_mono >= flow_deadline)
        or time.monotonic() >= flow_deadline
    ):
        flow_timeout = (
            call._flow_timeout_s if call._flow_timeout_s is not None else timeout_s
        )
        return _build_flow_timeout_error(
            call.run_id,
            flow_timeout,
            detail=f"at {call.step_path!r}",
            node_name=node_name,
        )
    return NodeTimeoutError(
        f"Node {node_name!r} timed out ({timeout_s}s, attempt {call.attempt})",
        timeout_seconds=timeout_s,
        node_name=node_name,
    )


def _latch_cancel_event(
    cancel_event: threading.Event | None, *, force: bool = False
) -> None:
    if isinstance(cancel_event, _AttemptCancelEvent) and (
        force or cancel_event.is_per_attempt
    ):
        cancel_event.set()


def _resolve_timeout_budget(
    call: spi.NodeCall, now: float
) -> tuple[float, float] | None:
    req_timeout = (
        validate_positive_finite("timeout_s", call.timeout_s)
        if call.timeout_s is not None
        else None
    )
    best_timeout: float | None = req_timeout
    best_deadline: float | None = now + req_timeout if req_timeout is not None else None
    for deadline in (call._deadline_mono, call._flow_deadline_mono):
        if deadline is None:
            continue
        rem = deadline - now
        if best_timeout is None or rem < best_timeout:
            best_timeout = rem
            best_deadline = deadline
    if best_timeout is None or best_deadline is None:
        return None
    return best_timeout, best_deadline


async def _raise_timeout_error(
    call: spi.NodeCall,
    attempt_call: spi.NodeCall,
    timeout_s: float,
    cause: BaseException | None = None,
) -> NoReturn:
    err = _build_timeout_error(attempt_call, timeout_s)
    await anyio.lowlevel.checkpoint()
    _latch_cancel_event(call.cancel_event, force=isinstance(err, FlowTimeoutError))
    if cause is None:
        raise err
    raise err from cause


class TimeoutMiddleware:
    """Built-in :class:`~streamlet.spi.Middleware` enforcing per-attempt timeout."""

    async def __call__(self, call: spi.NodeCall, call_next: spi.NextCall) -> Any:
        """Apply ``call.timeout_s`` via ``anyio.fail_after`` and ``cancel_event``."""
        budget = _resolve_timeout_budget(call, time.monotonic())
        if budget is None:
            return await call_next(call)
        effective_timeout, effective_deadline = budget
        if effective_timeout <= 0.0:
            expired_call = replace(call, _deadline_mono=effective_deadline)
            reported = call.timeout_s if call.timeout_s is not None else 0.0
            await _raise_timeout_error(call, expired_call, reported)
        flow_ctx = _FLOW_TIMEOUT_CTX.get()
        if (
            flow_ctx is not None
            and call._flow_deadline_mono is not None
            and effective_deadline >= call._flow_deadline_mono
        ):
            # LocalRunner._eval_root exclusively owns flow_timeout via its outer
            # fail_after scope; skip creating a competing inner scope here.
            return await call_next(call)
        return await self._run_with_scope(
            call, call_next, effective_timeout, effective_deadline
        )

    async def _run_with_scope(
        self,
        call: spi.NodeCall,
        call_next: spi.NextCall,
        effective_timeout: float,
        effective_deadline: float,
    ) -> Any:
        attempt_call = call
        try:
            with (
                anyio.fail_after(effective_timeout) as scope,
                _with_cancel_scope(scope),
            ):
                attempt_event = _AttemptCancelEvent(
                    parent=call.cancel_event,
                    scopes=_ACTIVE_CANCEL_SCOPES.get(),
                    per_attempt=True,
                )
                attempt_call = replace(
                    call,
                    timeout_s=effective_timeout,
                    cancel_event=attempt_event,
                    _deadline_mono=effective_deadline,
                )
                try:
                    result = await call_next(attempt_call)
                except anyio.get_cancelled_exc_class():
                    attempt_event.set()
                    _latch_cancel_event(call.cancel_event)
                    raise
                finally:
                    if scope.cancel_called:
                        attempt_event.set()
                    attempt_event.mark_finished()
        except TimeoutError as exc:
            if isinstance(exc, FlowTimeoutError):
                _latch_cancel_event(call.cancel_event, force=True)
                raise
            if not scope.cancelled_caught and not scope.cancel_called:
                raise
            await _raise_timeout_error(call, attempt_call, effective_timeout, exc)
        if scope.cancel_called:
            await _raise_timeout_error(call, attempt_call, effective_timeout)
        return result


def _reclamp_attempt_timeout(call: spi.NodeCall) -> spi.NodeCall:
    if call._flow_deadline_mono is None:
        return call
    remaining = call._flow_deadline_mono - time.monotonic()
    if remaining <= 0.0:
        raise _build_flow_timeout_error(
            call.run_id,
            call._flow_timeout_s,
            detail="before retry",
            node_name=call.spec.name,
        )
    effective_timeout = (
        remaining if call.timeout_s is None else min(call.timeout_s, remaining)
    )
    return replace(call, timeout_s=effective_timeout)


def _check_retry_budgets(
    call: spi.NodeCall,
    policy: RetryPolicy,
    attempt: int,
    start_mono: float,
    exc: Exception,
) -> float:
    node_name = call.spec.name
    if attempt >= policy.max_attempts:
        if policy.max_attempts == 1:
            raise exc
        raise RetryExhaustedError(
            f"Node {node_name!r} exhausted {policy.max_attempts} attempts: "
            f"{safe_str(exc)}",
            attempts=policy.max_attempts,
            last_exception=exc,
            node_name=node_name,
        ) from exc
    delay_s = policy.compute_delay(attempt)
    if (
        policy.max_duration_s is not None
        and (time.monotonic() - start_mono) + delay_s >= policy.max_duration_s
    ):
        raise RetryExhaustedError(
            f"Node {node_name!r} exceeded max_duration_s ({policy.max_duration_s}s)",
            attempts=attempt,
            last_exception=exc,
            node_name=node_name,
        ) from exc
    if (
        call._flow_deadline_mono is not None
        and time.monotonic() + delay_s >= call._flow_deadline_mono
    ):
        raise _build_flow_timeout_error(
            call.run_id,
            call._flow_timeout_s,
            detail="during retry backoff",
            node_name=node_name,
        ) from exc
    return delay_s


async def _invoke_attempt(call: spi.NodeCall, call_next: spi.NextCall) -> Any:
    attempt_event = _AttemptCancelEvent(
        parent=call.cancel_event,
        scopes=_ACTIVE_CANCEL_SCOPES.get(),
        deadline_mono=call._flow_deadline_mono,
        per_attempt=True,
    )
    attempt_call = replace(call, cancel_event=attempt_event)
    try:
        return await call_next(attempt_call)
    finally:
        attempt_event.mark_finished()


class RetryMiddleware:
    """Built-in :class:`~streamlet.spi.Middleware` enforcing ``RetryPolicy``."""

    async def __call__(self, call: spi.NodeCall, call_next: spi.NextCall) -> Any:
        """Retry failing attempts with capped exponential backoff and budget checks."""
        await _check_not_cancelled(call)
        policy = call.retry
        if policy is None:
            return await _invoke_attempt(call, call_next)
        start_mono = time.monotonic()
        attempt = 1
        while True:
            await _check_not_cancelled(call)
            try:
                attempt_call = _reclamp_attempt_timeout(replace(call, attempt=attempt))
                return await _invoke_attempt(attempt_call, call_next)
            except Exception as exc:
                if not policy.should_retry(exc):
                    raise
                delay_s = _check_retry_budgets(call, policy, attempt, start_mono, exc)
                if delay_s > 0.0:
                    await anyio.sleep(delay_s)
                attempt += 1


class LoggingMiddleware:
    """Built-in :class:`~streamlet.spi.Middleware` logging node lifecycle events."""

    def __init__(
        self, logger_name: str = "streamlet", level: int = logging.INFO
    ) -> None:
        self._logger = logging.getLogger(logger_name)
        self._level = level

    async def __call__(self, call: spi.NodeCall, call_next: spi.NextCall) -> Any:
        """Log node start, completion duration, suspension, cancellation, or failure."""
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
            duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            self._logger.log(
                self._level,
                "Node suspended: run_id=%s path=%s node=%s attempt=%d ms=%.2f",
                call.run_id,
                call.step_path,
                call.spec.name,
                call.attempt,
                duration_ms,
            )
            raise
        except anyio.get_cancelled_exc_class():
            duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            self._logger.log(
                self._level,
                "Node cancelled: run_id=%s path=%s node=%s attempt=%d ms=%.2f",
                call.run_id,
                call.step_path,
                call.spec.name,
                call.attempt,
                duration_ms,
            )
            raise
        except Exception as exc:
            duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            self._logger.log(
                self._level,
                "Node failed: run_id=%s path=%s node=%s attempt=%d ms=%.2f error=%s",
                call.run_id,
                call.step_path,
                call.spec.name,
                call.attempt,
                duration_ms,
                f"{type(exc).__name__}: {safe_str(exc)}",
            )
            raise
        duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        self._logger.log(
            self._level,
            "Node finished: run_id=%s path=%s node=%s attempt=%d ms=%.2f",
            call.run_id,
            call.step_path,
            call.spec.name,
            call.attempt,
            duration_ms,
        )
        return result


def default_middlewares(
    outer: Sequence[spi.Middleware] = (),
    attempt: Sequence[spi.Middleware] = (),
    *,
    validate: bool = True,
) -> tuple[spi.Middleware, ...]:
    """Build the default explicit onion middleware stack in outer-to-inner order.

    Default order:
    ``(*outer, RetryMiddleware(), *attempt, [PydanticValidationMiddleware()],
    TimeoutMiddleware())``.
    """
    stack: list[spi.Middleware] = [*outer, RetryMiddleware(), *attempt]
    if validate_bool("validate", validate):
        stack.append(PydanticValidationMiddleware())
    stack.append(TimeoutMiddleware())
    return tuple(stack)


def _toggle_validation_middleware(
    current: tuple[spi.Middleware, ...], validate: bool
) -> tuple[spi.Middleware, ...]:
    """Return ``current`` with :class:`PydanticValidationMiddleware` toggled."""
    if not validate_bool("validate", validate):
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
