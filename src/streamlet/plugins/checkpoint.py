"""Layer 6a: Opt-in checkpoint/resume middleware backed by StateStore."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from streamlet._context import NextCall, NodeCall
from streamlet.nodes import Flow
from streamlet.storage.protocol import StateStore


class CheckpointMiddleware:
    """Opt-in :class:`~streamlet.plugins.Middleware` for best-effort checkpoint resume.

    Not enabled in ``default_middlewares()``; mount explicitly via
    ``default_middlewares(before_retry=[checkpoint])``. Completed node results
    are stored under ``(f"{namespace_prefix}:{call.run_id}", key)`` so re-running
    with the same ``run_id`` and unchanged flow topology skips already-succeeded
    nodes. Failures, suspensions, and cancellations are never cached.

    When constructed with ``store=None`` (the default), the middleware shares
    the active :class:`~streamlet.Runtime`'s injected :class:`StateStore`
    under the isolated ``checkpoint:{run_id}`` namespace.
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
        self._store: StateStore | None = store
        self._bound_store: StateStore | None = None
        self._namespace_prefix = namespace_prefix
        self._key_fn = key_fn

    @property
    def store(self) -> StateStore | None:
        """Configured or last-bound :class:`~streamlet.storage.StateStore`."""
        return self._store if self._store is not None else self._bound_store

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Return cached output on hit; otherwise execute and cache normal returns."""
        target_store = self._resolve_call_store(call)
        namespace = self._namespace(call.run_id)
        key = (
            f"{call.node_path}:{call.structure_hash}"
            if self._key_fn is None
            else self._key_fn(call)
        )
        found, cached = await target_store.get(namespace, key)
        if found:
            return cached
        result = await call_next(call)
        if not isinstance(result, Flow):
            await target_store.set(namespace, key, result)
        return result

    async def clear_run(self, run_id: str, *, store: StateStore | None = None) -> None:
        """Delete all cached checkpoints for ``run_id``."""
        target_store = self._resolve_query_store(store, action="clear_run")
        await target_store.clear_namespace(self._namespace(run_id))

    def _namespace(self, run_id: str) -> str:
        return f"{self._namespace_prefix}:{run_id}"

    def _resolve_call_store(self, call: NodeCall) -> StateStore:
        if self._store is not None:
            return self._store
        if call.state is not None:
            store = call.state.store
            self._bound_store = store
            return store
        raise RuntimeError(
            "CheckpointMiddleware has no StateStore: pass store= to "
            "CheckpointMiddleware(...) or run via Runtime(store=...)"
        )

    def _resolve_query_store(
        self, store: StateStore | None, *, action: str
    ) -> StateStore:
        if store is not None:
            if not isinstance(store, StateStore):
                raise TypeError(
                    f"store must implement StateStore, got {type(store).__name__}"
                )
            return store
        if self._store is not None:
            return self._store
        if self._bound_store is not None:
            return self._bound_store
        raise RuntimeError(
            f"CheckpointMiddleware.{action}() has no StateStore bound yet; "
            "run a flow first or pass store=... explicitly"
        )


__all__ = ["CheckpointMiddleware"]
