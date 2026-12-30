"""Layer 6a: Opt-in checkpoint/resume middleware backed by StateStore."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from streamlet._context import NextCall, NodeCall
from streamlet.storage import MemoryStore, StateStore


class CheckpointMiddleware:
    """Opt-in :class:`~streamlet.plugins.Middleware` for best-effort checkpoint resume.

    Not enabled in ``default_middlewares()``; mount explicitly via
    ``default_middlewares(before_retry=[checkpoint])``. Completed node results
    are stored under ``(f"{namespace_prefix}:{call.run_id}", key)`` so re-running
    with the same ``run_id`` and unchanged flow topology skips already-succeeded
    nodes. Failures, suspensions, and cancellations are never cached.
    """

    def __init__(
        self,
        store: StateStore | None = None,
        *,
        namespace_prefix: str = "checkpoint",
        key_fn: Callable[[NodeCall], str] | None = None,
    ) -> None:
        if store is not None and not isinstance(store, StateStore):
            raise TypeError(
                f"store must implement StateStore, got {type(store).__name__}"
            )
        if not isinstance(namespace_prefix, str) or not namespace_prefix.strip():
            raise ValueError("namespace_prefix must be a non-empty string")
        if key_fn is not None and not callable(key_fn):
            raise TypeError("key_fn must be callable or None")
        self._store: StateStore = MemoryStore() if store is None else store
        self._namespace_prefix = namespace_prefix
        self._key_fn = key_fn

    @property
    def store(self) -> StateStore:
        """Underlying :class:`~streamlet.storage.StateStore` backend."""
        return self._store

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Return cached output on hit; otherwise execute and cache normal returns."""
        namespace = self._namespace(call.run_id)
        key = (
            f"{call.node_path}:{call.structure_hash}"
            if self._key_fn is None
            else self._key_fn(call)
        )
        found, cached = await self._store.get(namespace, key)
        if found:
            return cached
        result = await call_next(call)
        await self._store.set(namespace, key, result)
        return result

    async def clear_run(self, run_id: str) -> None:
        """Delete all cached checkpoints for ``run_id``."""
        await self._store.clear_namespace(self._namespace(run_id))

    def _namespace(self, run_id: str) -> str:
        return f"{self._namespace_prefix}:{run_id}"


__all__ = ["CheckpointMiddleware"]
