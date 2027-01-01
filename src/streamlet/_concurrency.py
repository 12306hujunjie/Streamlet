"""Internal AnyIO fan-out helpers for parallel() and each()."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Final, TypeVar

import anyio

from streamlet.exceptions import FlowDefinitionError, StreamletError

_T = TypeVar("_T")
_UNSET: Final = object()


async def run_indexed(
    total: int, run_item: Callable[[int], Awaitable[_T]], *, limit: int | None
) -> list[_T]:
    """Run ``run_item(0..total-1)`` concurrently (bounded by ``limit``), in order.

    The first failure cancels siblings; a single leaf exception is re-raised
    unwrapped (``FlowDefinitionError`` wins), otherwise the group propagates.
    """
    if total == 1:
        return [await run_item(0)]
    results: list[Any] = [_UNSET] * total
    cursor = iter(range(total))

    async def worker() -> None:
        for index in cursor:
            results[index] = await run_item(index)

    failure: BaseException | None = None
    try:
        async with anyio.create_task_group() as tg:
            for _ in range(total if limit is None else min(limit, total)):
                tg.start_soon(worker)
    except BaseException as exc:
        failure = _unwrap(exc)
        if failure is exc:
            raise
    if failure is not None:
        raise failure  # outside ``except``: keeps the leaf's own __cause__ chain
    if any(item is _UNSET for item in results):
        raise StreamletError("Parallel branch cancelled unexpectedly")
    return results


def _unwrap(exc: BaseException) -> BaseException:
    leaves = _leaves(exc)
    if any(not isinstance(leaf, Exception) for leaf in leaves):
        return exc
    for leaf in leaves:
        if isinstance(leaf, FlowDefinitionError):
            return leaf
    return leaves[0] if len(leaves) == 1 else exc


def _leaves(exc: BaseException) -> list[BaseException]:
    children = getattr(exc, "exceptions", None)
    if not isinstance(children, tuple):
        return [exc]
    return [leaf for child in children for leaf in _leaves(child)]
