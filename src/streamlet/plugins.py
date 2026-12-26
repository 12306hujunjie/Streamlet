"""Built-in pure-stdlib plugins: local executor, timeout, retry, and logging."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any, Final

from streamlet import spi
from streamlet.exceptions import FlowTimeoutError, NodeTimeoutError, RetryExhaustedError
from streamlet.ir import RetryPolicy, normalize_tags, validate_positive_finite
from streamlet.mermaid import MermaidCompiler, render_mermaid
from streamlet.runner import InterpreterRunner, await_with_timeout

__all__ = [
    "InterpreterRunner",
    "LocalExecutor",
    "LoggingObserver",
    "LoggingPlugin",
    "MermaidCompiler",
    "RetryMiddleware",
    "TimeoutMiddleware",
    "render_mermaid",
]


async def _run_in_daemon_thread(call: spi.NodeCall) -> Any:
    cancel_event = call.cancel_event or threading.Event()
    if cancel_event.is_set():
        raise asyncio.CancelledError("Task cancelled before worker thread started")
    effective_call = (
        call
        if call.cancel_event is not None
        else replace(call, cancel_event=cancel_event)
    )
    event_loop = asyncio.get_running_loop()
    done_event = asyncio.Event()
    ctx = contextvars.copy_context()
    result_box: list[Any] = []
    error_box: list[BaseException] = []

    def _worker() -> None:
        try:
            result_box.append(ctx.run(spi.run_node_callable_sync, effective_call))
        except BaseException as exc:
            error_box.append(exc)
        finally:
            with contextlib.suppress(RuntimeError):
                event_loop.call_soon_threadsafe(done_event.set)

    threading.Thread(target=_worker, daemon=True).start()
    try:
        await done_event.wait()
    except BaseException:
        cancel_event.set()
        raise
    if error_box:
        raise error_box[0]
    return result_box[0]


class LocalExecutor:
    """Default in-process :class:`~streamlet.spi.Executor` using stdlib ``asyncio``."""

    def __init__(self, tags: Iterable[str] | str | None = None) -> None:
        self._tags = normalize_tags(tags)

    @property
    def tags(self) -> frozenset[str]:
        """Capability tags advertised by this executor."""
        return self._tags

    async def execute(self, call: spi.NodeCall) -> Any:
        """Execute ``call`` locally with :func:`current_flow` mounted."""
        if call.spec.is_async:
            return await spi.run_node_callable(call)
        if call.timeout_s is None and call.cancel_event is None:
            return await asyncio.to_thread(spi.run_node_callable_sync, call)
        return await _run_in_daemon_thread(call)


def _build_timeout_error(call: spi.NodeCall, timeout_s: float) -> Exception:
    flow_deadline = call.flow_deadline_mono
    node_name = call.spec.name
    if flow_deadline is not None and time.monotonic() >= flow_deadline:
        return FlowTimeoutError(
            f"Flow {call.run_id!r} exceeded flow_timeout at {call.step_path!r}",
            timeout_seconds=timeout_s,
            node_name=node_name,
        )
    return NodeTimeoutError(
        f"Node {node_name!r} timed out ({timeout_s}s, attempt {call.attempt})",
        timeout_seconds=timeout_s,
        node_name=node_name,
    )


class TimeoutMiddleware:
    """Built-in :class:`~streamlet.spi.Middleware` enforcing per-attempt timeout."""

    async def __call__(self, call: spi.NodeCall, call_next: spi.NextCall) -> Any:
        """Apply ``call.timeout_s`` with cooperative ``cancel_event`` signaling."""
        if call.timeout_s is None:
            return await call_next(call)
        timeout_s = validate_positive_finite("timeout_s", call.timeout_s)
        cancel_event = call.cancel_event or threading.Event()
        owns_cancel_event = call.cancel_event is None
        attempt_call = replace(
            call,
            cancel_event=cancel_event,
            deadline_mono=time.monotonic() + timeout_s,
        )

        def _on_timeout() -> Exception:
            cancel_event.set()
            return _build_timeout_error(attempt_call, timeout_s)

        try:
            return await await_with_timeout(
                call_next(attempt_call), timeout_s, _on_timeout
            )
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        finally:
            if owns_cancel_event:
                cancel_event.set()


def _check_not_cancelled(call: spi.NodeCall) -> None:
    if call.cancel_event is not None and call.cancel_event.is_set():
        raise asyncio.CancelledError(f"Task {call.step_path!r} cancelled")


def _reclamp_attempt_timeout(call: spi.NodeCall) -> spi.NodeCall:
    if call.flow_deadline_mono is None:
        return call
    remaining = call.flow_deadline_mono - time.monotonic()
    if remaining <= 0.0:
        raise FlowTimeoutError(
            f"Flow run {call.run_id!r} exceeded flow_timeout before retry",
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
            f"Node {node_name!r} exhausted {policy.max_attempts} attempts: {exc}",
            attempts=policy.max_attempts,
            last_exception=exc,
            node_name=node_name,
        ) from exc
    delay_s = policy.compute_delay(attempt)
    if (
        policy.max_duration is not None
        and (time.monotonic() - start_mono) + delay_s >= policy.max_duration
    ):
        raise RetryExhaustedError(
            f"Node {node_name!r} exceeded max_duration ({policy.max_duration}s)",
            attempts=attempt,
            last_exception=exc,
            node_name=node_name,
        ) from exc
    if (
        call.flow_deadline_mono is not None
        and time.monotonic() + delay_s >= call.flow_deadline_mono
    ):
        raise FlowTimeoutError(
            f"Flow {call.run_id!r} exceeded flow_timeout during retry backoff",
            node_name=node_name,
        ) from exc
    return delay_s


class RetryMiddleware:
    """Built-in stdlib :class:`~streamlet.spi.Middleware` enforcing ``RetryPolicy``."""

    async def __call__(self, call: spi.NodeCall, call_next: spi.NextCall) -> Any:
        """Retry failing attempts with capped exponential backoff and budget checks."""
        _check_not_cancelled(call)
        policy = call.retry
        if policy is None:
            return await call_next(call)
        start_mono = time.monotonic()
        attempt = 1
        while True:
            _check_not_cancelled(call)
            try:
                attempt_call = _reclamp_attempt_timeout(replace(call, attempt=attempt))
                return await call_next(attempt_call)
            except Exception as exc:
                if not policy.should_retry(exc):
                    raise
                delay_s = _check_retry_budgets(call, policy, attempt, start_mono, exc)
                if call.emit is not None:
                    spec = call.spec
                    event = spi.NodeRetrying(
                        run_id=call.run_id,
                        timestamp_ns=time.time_ns(),
                        step_path=call.step_path,
                        node_id=spec.id,
                        node_name=spec.name,
                        attempt=attempt + 1,
                        error=spi.ErrorRecord.from_exception(exc),
                        delay_s=delay_s,
                    )
                    await call.emit(event)
                if delay_s > 0.0:
                    await asyncio.sleep(delay_s)
                attempt += 1


def _format_flow_finished(event: spi.FlowFinished) -> tuple[str, tuple[Any, ...]]:
    error_suffix = f" error={event.error.message}" if event.error else ""
    args = (
        event.run_id,
        event.status.value,
        event.duration_ns / 1_000_000.0,
        error_suffix,
    )
    return "Flow finished: run_id=%s status=%s duration_ms=%.2f%s", args


def _format_node_finished(event: spi.NodeFinished) -> tuple[str, tuple[Any, ...]]:
    args = (
        event.run_id,
        event.step_path,
        event.node_name,
        event.status.value,
        event.attempt,
        event.duration_ns / 1_000_000.0,
    )
    return (
        "Node finished: run_id=%s path=%s node=%s status=%s attempt=%d ms=%.2f",
        args,
    )


_LOG_FORMATTERS: Final[
    dict[type[Any], Callable[[Any], tuple[str, tuple[Any, ...]]]]
] = {
    spi.FlowStarted: lambda event: (
        "Flow started: run_id=%s name=%s",
        (event.run_id, event.flow_name),
    ),
    spi.FlowFinished: _format_flow_finished,
    spi.NodeStarted: lambda event: (
        "Node started: run_id=%s path=%s node=%s attempt=%d",
        (event.run_id, event.step_path, event.node_name, event.attempt),
    ),
    spi.NodeRetrying: lambda event: (
        "Node retrying: run_id=%s path=%s node=%s next_attempt=%d delay=%.3fs",
        (event.run_id, event.step_path, event.node_name, event.attempt, event.delay_s),
    ),
    spi.NodeFinished: _format_node_finished,
    spi.NodeSkipped: lambda event: (
        "Node skipped: run_id=%s path=%s node=%s",
        (event.run_id, event.step_path, event.node_name),
    ),
}


class LoggingObserver:
    """Built-in :class:`~streamlet.spi.Observer` logging structured lifecycle events."""

    def __init__(
        self, logger_name: str = "streamlet", level: int = logging.INFO
    ) -> None:
        self._logger = logging.getLogger(logger_name)
        self._level = level

    def __call__(self, event: spi.Event) -> None:
        """Log ``event`` using standard Python :mod:`logging`."""
        formatter = _LOG_FORMATTERS.get(type(event))
        if formatter is not None:
            template, format_args = formatter(event)
            self._logger.log(self._level, template, *format_args)


class LoggingPlugin:
    """Convenience :class:`~streamlet.spi.Plugin` mounting :class:`LoggingObserver`."""

    def __init__(
        self, logger_name: str = "streamlet", level: int = logging.INFO
    ) -> None:
        self._observer = LoggingObserver(logger_name=logger_name, level=level)

    def configure(self, builder: spi.RuntimeBuilder) -> None:
        """Attach :class:`LoggingObserver` to ``builder``."""
        builder.add_observer(self._observer)
