"""Layer 3 (internal): AnyIO parallel task-group and indexed worker-pool helpers."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Final, TypeVar

import anyio
import anyio.abc
import anyio.lowlevel

from streamlet._helpers import UNCATCHABLE_ERRORS
from streamlet.exceptions import StreamletError, _flatten_exception_group

_T = TypeVar("_T")
_UNSET: Final[object] = object()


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


def _unwrap_task_group_error(exc: BaseException) -> BaseException:
    flattened = _flatten_exception_group(exc)
    if any(not isinstance(item, Exception) for item in flattened):
        return exc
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
