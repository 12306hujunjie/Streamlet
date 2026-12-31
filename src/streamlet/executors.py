"""Node execution seam: NodeExecutor protocol, LocalExecutor, run_node_callable."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol, runtime_checkable

from streamlet._helpers import normalize_tags
from streamlet.context import NodeCall, _run_with_context


@runtime_checkable
class NodeExecutor(Protocol):
    """Executes one leaf attempt; registered executors are chosen by ``tags``.

    Runtime picks the first executor in ``Runtime(executors=...)`` whose
    ``tags`` cover ``node.tags``; untagged or unmatched nodes use
    ``default_executor``. Inside ``execute`` the AnyIO effective deadline
    (``anyio.current_effective_deadline()``) already reflects the node budget.
    """

    @property
    def tags(self) -> frozenset[str]:
        """Capability tags served by this executor."""

    async def execute(self, call: NodeCall) -> Any:
        """Run one attempt of ``call`` and return its raw result."""


class LocalExecutor:
    """Default in-process executor (async on the loop, sync on a worker thread)."""

    def __init__(self, tags: Iterable[str] | str | None = None) -> None:
        self._tags = normalize_tags(tags)

    @property
    def tags(self) -> frozenset[str]:
        """Capability tags served by this executor."""
        return self._tags

    async def execute(self, call: NodeCall) -> Any:
        """Run ``call`` locally."""
        return await run_node_callable(call)


async def run_node_callable(call: NodeCall) -> Any:
    """Invoke ``call.spec.fn(*call.args, **call.kwargs)`` with context mounted.

    Building block for custom executors and workers: ``current_context()``
    works inside the node, sync callables run on an AnyIO worker thread with
    ``abandon_on_cancel=True``, and ``ctx.remaining_timeout()`` reflects the
    caller's AnyIO deadline.
    """
    return await _run_with_context(
        call, call.spec.fn, call.args, call.kwargs, is_async=call.spec.is_async
    )


__all__ = ["LocalExecutor", "NodeExecutor", "run_node_callable"]
