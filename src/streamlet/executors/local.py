"""Layer 5a: Default in-process LocalExecutor backed by anyio."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import anyio

from streamlet import _helpers
from streamlet._context import NodeCall, run_node_callable, run_node_callable_sync


class LocalExecutor:
    """Default in-process :class:`~streamlet.executors.NodeExecutor` backed by anyio."""

    def __init__(self, tags: Iterable[str] | str | None = None) -> None:
        self._tags = _helpers.normalize_tags(tags)

    @property
    def tags(self) -> frozenset[str]:
        """Capability tags advertised by this executor."""
        return self._tags

    async def execute(self, call: NodeCall) -> Any:
        """Execute ``call`` locally with :func:`current_context` mounted."""
        if call.spec.is_async:
            return await run_node_callable(call)
        return await anyio.to_thread.run_sync(
            run_node_callable_sync,
            call,
            abandon_on_cancel=True,
        )


__all__ = ["LocalExecutor"]
