"""Layer 3 (internal): AnyIO parallel task-group, cancel-scope, and timeout helpers."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any, Final, TypeVar

import anyio
import anyio.abc
import anyio.lowlevel

from streamlet._context import NodeCall
from streamlet._helpers import UNCATCHABLE_ERRORS, flatten_exception_group
from streamlet.exceptions import (
    FlowControlSignal,
    FlowDefinitionError,
    FlowTimeoutError,
    StreamletError,
)

_T = TypeVar("_T")
_UNSET: Final[object] = object()


# --- Core Concurrency Primitives ---


async def _run_parallel(
    branches: Sequence[Callable[[], Awaitable[_T]]], *, concurrency: int | None
) -> list[_T]:
    total = len(branches)
    if total == 1:
        return [await branches[0]()]
    limiter = anyio.CapacityLimiter(concurrency) if concurrency is not None else None

    def _start(task_group: anyio.abc.TaskGroup, results: list[Any]) -> None:
        for index in range(total):
            task_group.start_soon(
                _run_parallel_branch,
                branches[index],
                index,
                results,
                limiter,
                task_group.cancel_scope,
            )

    return await _run_task_group(total, _start)


async def _run_indexed_pool(
    total: int,
    run_item: Callable[[int], Awaitable[_T]],
    *,
    concurrency: int,
) -> list[_T]:
    if total == 1:
        return [await run_item(0)]
    next_idx = 0
    worker_count = min(concurrency, total)

    async def _worker(results: list[Any], cancel_scope: anyio.CancelScope) -> None:
        nonlocal next_idx
        try:
            while next_idx < total and not cancel_scope.cancel_called:
                index = next_idx
                next_idx += 1
                results[index] = await run_item(index)
        except anyio.get_cancelled_exc_class():
            cancel_scope.cancel()
            raise

    def _start(task_group: anyio.abc.TaskGroup, results: list[Any]) -> None:
        for _ in range(worker_count):
            task_group.start_soon(_worker, results, task_group.cancel_scope)

    return await _run_task_group(total, _start)


class _ScopedCancelEvent(threading.Event):
    """Cancel event scoped to active AnyIO scopes, deadlines, and attempt lifetime."""

    def __init__(
        self,
        parent: threading.Event | None = None,
        scopes: tuple[anyio.CancelScope, ...] = (),
        deadline_mono: float | None = None,
        *,
        is_attempt_scoped: bool = False,
    ) -> None:
        super().__init__()
        self._parent = parent
        self._scopes = scopes
        self._deadline_mono = deadline_mono
        self._is_attempt_scoped = is_attempt_scoped
        self._owner_thread = threading.get_ident()
        self._finished = False

    @property
    def is_attempt_scoped(self) -> bool:
        return self._is_attempt_scoped

    def mark_finished(self) -> None:
        self._finished = True

    def tracks_all_scopes(self, scopes: tuple[anyio.CancelScope, ...]) -> bool:
        return not self._finished and all(scope in self._scopes for scope in scopes)

    def is_set(self) -> bool:
        if super().is_set():
            return True
        if self._finished:
            return False
        if self._is_outer_or_deadline_cancelled():
            super().set()
            return True
        if self._is_async_task_cancelled():
            if self._is_attempt_scoped:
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
                poll_interval_seconds = 0.02
            else:
                remaining_seconds = deadline - time.monotonic()
                if remaining_seconds <= 0.0:
                    return self.is_set()
                poll_interval_seconds = min(0.02, remaining_seconds)
            if super().wait(poll_interval_seconds):
                return True

    def _is_outer_or_deadline_cancelled(self) -> bool:
        if self._parent is not None and self._parent.is_set():
            return True
        if any(scope.cancel_called for scope in self._scopes):
            return True
        return (
            self._deadline_mono is not None and time.monotonic() >= self._deadline_mono
        )

    def _is_async_task_cancelled(self) -> bool:
        return (
            threading.get_ident() == self._owner_thread and _is_current_task_cancelled()
        )


@dataclass(slots=True)
class _FlowTimeoutTracker:
    scope: anyio.CancelScope | None = None
    timed_out_node: str | None = None
    timed_out_path: str | None = None

    def record_node(self, node_name: str | None, node_path: str | None = None) -> None:
        if self.timed_out_node is None and self.timed_out_path is None:
            self.timed_out_node = node_name
            self.timed_out_path = node_path


def cap_timeout_to_flow_deadline(
    node_timeout_seconds: float | None,
    *,
    flow_deadline_mono: float | None,
    flow_timeout_seconds: float | None,
    run_id: str,
    node_name: str,
    detail: str,
    node_path: str | None = None,
) -> float | None:
    """Cap a node attempt timeout to the remaining flow deadline."""
    if flow_deadline_mono is None:
        return node_timeout_seconds
    remaining_seconds = flow_deadline_mono - time.monotonic()
    if remaining_seconds <= 0.0:
        raise _build_flow_timeout_error(
            run_id,
            flow_timeout_seconds,
            detail=detail,
            node_name=node_name,
            node_path=node_path,
        )
    if node_timeout_seconds is None:
        return remaining_seconds
    return min(node_timeout_seconds, remaining_seconds)


# --- ContextVar Tracking & Internal Helpers ---


# Track enclosing framework CancelScopes so sync worker threads can poll
# cancellation reliably; reset on LocalRunner.arun() entry so a
# CancelScope(shield=True) cleanup flow starts with an isolated scope stack.
_ACTIVE_CANCEL_SCOPES: ContextVar[tuple[anyio.CancelScope, ...]] = ContextVar(
    "streamlet_active_cancel_scopes", default=()
)
_ACTIVE_CONCURRENCY_LIMITED_RUNNERS: ContextVar[frozenset[int]] = ContextVar(
    "streamlet_active_concurrency_limited_runners", default=frozenset()
)
_FLOW_TIMEOUT_TRACKER: ContextVar[_FlowTimeoutTracker | None] = ContextVar(
    "streamlet_flow_timeout_tracker", default=None
)


class _ContextVarScope:
    __slots__ = ("_updates", "_tokens")

    def __init__(self, *updates: tuple[ContextVar[Any], Any]) -> None:
        self._updates = updates
        self._tokens: list[tuple[ContextVar[Any], Token[Any]]] = []

    def __enter__(self) -> None:
        self._tokens = [(var, var.set(val)) for var, val in self._updates]

    def __exit__(self, *_: object) -> None:
        for var, token in reversed(self._tokens):
            var.reset(token)
        self._tokens.clear()


def _with_cancel_scope(scope: anyio.CancelScope) -> _ContextVarScope:
    return _ContextVarScope(
        (_ACTIVE_CANCEL_SCOPES, (*_ACTIVE_CANCEL_SCOPES.get(), scope))
    )


def _with_flow_timeout_tracker(tracker: _FlowTimeoutTracker) -> _ContextVarScope:
    return _ContextVarScope((_FLOW_TIMEOUT_TRACKER, tracker))


def _reset_cancel_scopes() -> _ContextVarScope:
    return _ContextVarScope((_ACTIVE_CANCEL_SCOPES, ()), (_FLOW_TIMEOUT_TRACKER, None))


def _prevent_concurrency_reentry(
    runner_id: int, concurrency: int | None
) -> _ContextVarScope:
    if concurrency is None:
        return _ContextVarScope()
    active = _ACTIVE_CONCURRENCY_LIMITED_RUNNERS.get()
    if runner_id in active:
        raise FlowDefinitionError(
            f"Cannot re-enter bounded Runtime/LocalRunner (concurrency={concurrency}); "
            "this can deadlock the concurrency limiter; use a separate Runtime or "
            "return a dynamic Flow"
        )
    return _ContextVarScope((_ACTIVE_CONCURRENCY_LIMITED_RUNNERS, active | {runner_id}))


def _is_current_task_cancelled() -> bool:
    try:
        return anyio.current_effective_deadline() == -math.inf
    except RuntimeError:
        return False


async def _check_not_cancelled(
    call: NodeCall,
    cancel_event: threading.Event | None = None,
) -> None:
    await anyio.lowlevel.checkpoint()
    if (
        call._flow_deadline_mono is not None
        and time.monotonic() >= call._flow_deadline_mono
    ):
        if isinstance(call.cancel_event, _ScopedCancelEvent):
            call.cancel_event.set()
        raise _build_flow_timeout_error(
            call.run_id,
            call._flow_timeout_seconds,
            detail=f"before {call.node_path!r}",
            node_name=call.spec.name,
            node_path=call.node_path,
        )
    effective_event = call.cancel_event if cancel_event is None else cancel_event
    if effective_event is not None and effective_event.is_set():
        raise StreamletError(
            f"Task {call.node_path!r} cancelled",
            node_name=call.spec.name,
            node_path=call.node_path,
            retryable=False,
        )


def _build_flow_timeout_error(
    run_id: str,
    timeout_seconds: float | None,
    *,
    detail: str,
    node_name: str | None,
    node_path: str | None = None,
) -> FlowTimeoutError:
    suffix = f" while running {node_name!r}" if node_name else ""
    return FlowTimeoutError(
        f"Flow {run_id!r} exceeded flow_timeout {detail}{suffix}",
        timeout_seconds=timeout_seconds,
        node_name=node_name,
        node_path=node_path,
    )


def _unwrap_task_group_error(exc: BaseException) -> BaseException:
    flattened = flatten_exception_group(exc)
    if any(not isinstance(item, (Exception, FlowControlSignal)) for item in flattened):
        return exc
    for item in flattened:
        if isinstance(item, FlowControlSignal):
            return item
    for item in flattened:
        if isinstance(item, UNCATCHABLE_ERRORS):
            return item
    if len(flattened) == 1:
        return flattened[0]
    return exc


async def _run_task_group(
    total: int,
    starter: Callable[[anyio.abc.TaskGroup, list[Any]], None],
) -> list[Any]:
    results: list[Any] = [_UNSET] * total
    pending_exc: BaseException | None = None
    try:
        async with anyio.create_task_group() as task_group:
            with _with_cancel_scope(task_group.cancel_scope):
                starter(task_group, results)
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
