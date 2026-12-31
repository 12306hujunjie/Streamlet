"""Layer 5a: Default in-process LocalExecutor backed by anyio."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from streamlet import _helpers
from streamlet._context import NodeCall, _run_local_node_call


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
        return await _run_local_node_call(call)


__all__ = ["LocalExecutor"]
