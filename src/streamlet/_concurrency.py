"""Internal AnyIO concurrency, cancellation, and structured task-group primitives."""

from __future__ import annotations

import math
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final, TypeVar

import anyio
import anyio.lowlevel

from streamlet._primitives import PASSTHROUGH_ERRORS, flatten_exception_group
from streamlet.exceptions import (
    FlowControlSignal,
    FlowTimeoutError,
    StreamletError,
    WiringError,
)
from streamlet.spi import NodeCall

_T = TypeVar("_T")
_UNSET: Final[object] = object()
_ACTIVE_CANCEL_SCOPES: ContextVar[tuple[anyio.CancelScope, ...]] = ContextVar(
    "streamlet_active_cancel_scopes", default=()
)
_BOUNDED_RUNNERS: ContextVar[frozenset[int]] = ContextVar(
    "streamlet_bounded_runners", default=frozenset()
)


@dataclass(slots=True)
class _FlowTimeoutContext:
    scope: anyio.CancelScope | None = None
    timed_out_node: str | None = None

    def record_node(self, node_name: str) -> None:
        if self.timed_out_node is None:
            self.timed_out_node = node_name


_FLOW_TIMEOUT_CTX: ContextVar[_FlowTimeoutContext | None] = ContextVar(
    "streamlet_flow_timeout_ctx", default=None
)


@contextmanager
def _with_cancel_scope(scope: anyio.CancelScope) -> Iterator[None]:
    token = _ACTIVE_CANCEL_SCOPES.set((*_ACTIVE_CANCEL_SCOPES.get(), scope))
    try:
        yield
    finally:
        _ACTIVE_CANCEL_SCOPES.reset(token)


@contextmanager
def _with_flow_timeout_ctx(ctx: _FlowTimeoutContext) -> Iterator[None]:
    token = _FLOW_TIMEOUT_CTX.set(ctx)
    try:
        yield
    finally:
        _FLOW_TIMEOUT_CTX.reset(token)


@contextmanager
def _reset_cancel_scopes() -> Iterator[None]:
    scopes_token = _ACTIVE_CANCEL_SCOPES.set(())
    flow_token = _FLOW_TIMEOUT_CTX.set(None)
    try:
        yield
    finally:
        _FLOW_TIMEOUT_CTX.reset(flow_token)
        _ACTIVE_CANCEL_SCOPES.reset(scopes_token)


def _has_inner_scope_cancelled(flow_scope: anyio.CancelScope) -> bool:
    seen_flow = False
    for scope in _ACTIVE_CANCEL_SCOPES.get():
        if scope is flow_scope:
            seen_flow = True
            continue
        if seen_flow and scope.cancel_called:
            return True
    return False


@contextmanager
def _guard_bounded_runner(runner_id: int, concurrency: int | None) -> Iterator[None]:
    if concurrency is None:
        yield
        return
    active = _BOUNDED_RUNNERS.get()
    if runner_id in active:
        raise WiringError(
            f"Cannot re-enter bounded Runtime/LocalRunner (concurrency={concurrency})"
        )
    token = _BOUNDED_RUNNERS.set(active | {runner_id})
    try:
        yield
    finally:
        _BOUNDED_RUNNERS.reset(token)


def _current_asyncio_task() -> Any:
    asyncio_mod = sys.modules.get("asyncio")
    if asyncio_mod is None:
        return None
    try:
        return asyncio_mod.current_task()
    except RuntimeError:
        return None


def _task_cancelling_count(task: Any) -> int:
    # AnyIO only balances Task.cancel() with Task.uncancel() on Python 3.11+,
    # so backported Task.cancelling() on Python 3.10 (e.g. backports.asyncio.runner)
    # stays permanently > 0 after any cancelled CancelScope exits.
    if sys.version_info >= (3, 11) and task is not None:
        cancelling = getattr(task, "cancelling", None)
        if callable(cancelling):
            return int(cancelling())
    return 0


def _is_current_task_cancelled(
    owner_task: Any = None, cancelling_baseline: int = 0
) -> bool:
    try:
        if anyio.current_effective_deadline() == -math.inf:
            return True
    except RuntimeError:
        return False
    current_task = _current_asyncio_task()
    baseline = cancelling_baseline if current_task is owner_task else 0
    return _task_cancelling_count(current_task) > baseline


async def _check_external_cancel(owner_task: Any, cancelling_baseline: int) -> None:
    await anyio.lowlevel.checkpoint()
    current_task = _current_asyncio_task()
    baseline = cancelling_baseline if current_task is owner_task else 0
    if _task_cancelling_count(current_task) > baseline:
        current_task.uncancel()
        current_task.cancel()
        await anyio.lowlevel.checkpoint()


class _AttemptCancelEvent(threading.Event):
    """Attempt-local cancel event isolated from outer events and post-return state."""

    def __init__(
        self,
        parent: threading.Event | None = None,
        scopes: tuple[anyio.CancelScope, ...] = (),
        deadline_mono: float | None = None,
        *,
        per_attempt: bool = False,
    ) -> None:
        super().__init__()
        self._parent = parent
        self._scopes = scopes
        self._deadline_mono = deadline_mono
        self._per_attempt = per_attempt
        self._owner_thread = threading.get_ident()
        self._owner_task: Any = _current_asyncio_task()
        self._cancelling_at_enter = _task_cancelling_count(self._owner_task)
        self._finished = False

    @property
    def is_per_attempt(self) -> bool:
        return self._per_attempt

    def mark_finished(self) -> None:
        self._finished = True
        self._owner_task = None

    def attach_scope(self, scope: anyio.CancelScope) -> None:
        self._scopes = (*self._scopes, scope)

    def covers(self, scopes: tuple[anyio.CancelScope, ...]) -> bool:
        return not self._finished and all(scope in self._scopes for scope in scopes)

    def _poll_persistent_cancelled(self) -> bool:
        if self._parent is not None and self._parent.is_set():
            return True
        if any(scope.cancel_called for scope in self._scopes):
            return True
        return (
            self._deadline_mono is not None and time.monotonic() >= self._deadline_mono
        )

    def _poll_task_cancelled(self) -> bool:
        return threading.get_ident() == self._owner_thread and (
            _is_current_task_cancelled(self._owner_task, self._cancelling_at_enter)
        )

    def is_set(self) -> bool:
        if super().is_set():
            return True
        if self._finished:
            return False
        if self._poll_persistent_cancelled():
            super().set()
            return True
        if self._poll_task_cancelled():
            if self._per_attempt:
                super().set()
            return True
        return False

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        if self._parent is None and not self._scopes and self._deadline_mono is None:
            return super().wait(timeout)
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while True:
            if self.is_set():
                return True
            if deadline is None:
                slice_s = 0.02
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return self.is_set()
                slice_s = min(0.02, remaining)
            if super().wait(slice_s):
                return True


async def _check_not_cancelled(
    call: NodeCall,
    cancel_event: threading.Event | None = None,
) -> None:
    await anyio.lowlevel.checkpoint()
    if (
        call._flow_deadline_mono is not None
        and time.monotonic() >= call._flow_deadline_mono
    ):
        if isinstance(call.cancel_event, _AttemptCancelEvent):
            call.cancel_event.set()
        raise _build_flow_timeout_error(
            call.run_id,
            call._flow_timeout_s,
            detail=f"before {call.step_path!r}",
            node_name=call.spec.name,
        )
    effective_event = call.cancel_event if cancel_event is None else cancel_event
    if effective_event is not None and effective_event.is_set():
        raise StreamletError(
            f"Task {call.step_path!r} cancelled",
            node_name=call.spec.name,
            retryable=False,
        )


def _build_flow_timeout_error(
    run_id: str,
    timeout_seconds: float | None,
    *,
    detail: str,
    node_name: str | None,
) -> FlowTimeoutError:
    return FlowTimeoutError(
        f"Flow {run_id!r} exceeded flow_timeout {detail}",
        timeout_seconds=timeout_seconds,
        node_name=node_name,
    )


def _unwrap_task_group_error(exc: BaseException) -> BaseException:
    flattened = flatten_exception_group(exc)
    if any(not isinstance(item, (Exception, FlowControlSignal)) for item in flattened):
        return exc
    for item in flattened:
        if isinstance(item, FlowControlSignal):
            return item
    for item in flattened:
        if isinstance(item, PASSTHROUGH_ERRORS):
            return item
    if len(flattened) == 1:
        return flattened[0]
    return exc


async def _run_parallel_branch(
    branch: Callable[[], Awaitable[_T]],
    index: int,
    results: list[Any],
    limiter: anyio.CapacityLimiter | None,
    cancel_scope: anyio.CancelScope,
) -> None:
    try:
        if limiter is None:
            results[index] = await branch()
        else:
            async with limiter:
                results[index] = await branch()
    except anyio.get_cancelled_exc_class():
        cancel_scope.cancel()
        raise


async def _run_parallel(
    branches: Sequence[Callable[[], Awaitable[_T]]], *, concurrency: int | None
) -> list[_T]:
    total = len(branches)
    if total == 1:
        return [await branches[0]()]

    results: list[Any] = [_UNSET] * total
    limiter = anyio.CapacityLimiter(concurrency) if concurrency is not None else None
    pending_exc: BaseException | None = None
    try:
        async with anyio.create_task_group() as task_group:
            with _with_cancel_scope(task_group.cancel_scope):
                for index in range(total):
                    task_group.start_soon(
                        _run_parallel_branch,
                        branches[index],
                        index,
                        results,
                        limiter,
                        task_group.cancel_scope,
                    )
    except BaseException as exc:
        unwrapped = _unwrap_task_group_error(exc)
        if unwrapped is exc:
            raise
        pending_exc = unwrapped
    if pending_exc is not None:
        raise pending_exc
    if any(item is _UNSET for item in results):
        await anyio.lowlevel.checkpoint()
        raise StreamletError(
            "Parallel branch cancelled unexpectedly",
            retryable=False,
        )
    return results
