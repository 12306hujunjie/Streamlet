"""Layer 6a: Opt-in checkpoint/resume middleware backed by StateStore."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from typing import Any

from streamlet import _helpers, _validation
from streamlet._context import NextCall, NodeCall
from streamlet.storage.protocol import StateStore


class _BoundCheckpointMiddleware:
    """Per-Runtime immutable checkpoint middleware bound to one StateStore."""

    __slots__ = (
        "_store",
        "_namespace_prefix",
        "_key_fn",
        "_version",
        "_include_args",
        "_validate_output",
    )

    def __init__(
        self,
        store: StateStore,
        namespace_prefix: str,
        key_fn: Callable[[NodeCall], str] | None,
        version: str,
        include_args: bool,
        validate_output: bool,
    ) -> None:
        self._store = store
        self._namespace_prefix = namespace_prefix
        self._key_fn = key_fn
        self._version = version
        self._include_args = include_args
        self._validate_output = validate_output

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        namespace = f"{self._namespace_prefix}:{call.run_id}"
        key = _build_checkpoint_key(
            call,
            key_fn=self._key_fn,
            version=self._version,
            include_args=self._include_args,
        )
        found, cached = await self._store.get(namespace, key)
        if found:
            if (
                self._validate_output
                and call.spec.metadata.get("validate") is not False
            ):
                plan = _validation._get_plan(call.spec.fn, node_name=call.spec.name)
                cached = _validation._validate_output(
                    plan,
                    cached,
                    node_name=call.spec.name,
                    node_path=call.node_path,
                )
            call.mark_cached()
            return cached
        result = await call_next(call)
        await self._store.set(namespace, key, result)
        return result


class CheckpointMiddleware:
    """Opt-in :class:`~streamlet.plugins.Middleware` for best-effort checkpoint resume.

    Not enabled in ``default_middlewares()``; mount explicitly via
    ``default_middlewares(before_retry=[checkpoint])``. Completed node results
    are stored under ``(f"{namespace_prefix}:{call.run_id}", key)`` so re-running
    with the same ``run_id`` and unchanged flow topology skips already-succeeded
    nodes. Because :class:`FallbackMiddleware` sits outside ``before_retry``,
    degraded fallback values, failures, and cancellations are never cached.

    When constructed with ``store=None`` (the default), :class:`~streamlet.Runtime`
    binds an isolated store handle per runtime (and rebinds on
    ``rt.override(store=...)``) with zero cross-runtime write races.
    """

    def __init__(
        self,
        store: StateStore | None = None,
        *,
        namespace_prefix: str = "checkpoint",
        key_fn: Callable[[NodeCall], str] | None = None,
        version: str = "",
        include_args: bool = False,
        validate_output: bool = True,
    ) -> None:
        if store is not None and not isinstance(store, StateStore):
            raise TypeError(
                f"store must implement StateStore, got {type(store).__name__}"
            )
        self._namespace_prefix = _helpers.validate_non_empty_str(
            "namespace_prefix", namespace_prefix
        )
        if key_fn is not None and not callable(key_fn):
            raise TypeError("key_fn must be callable or None")
        if not isinstance(version, str):
            raise TypeError(f"version must be a str, got {type(version).__name__}")
        self._include_args = _helpers.validate_bool("include_args", include_args)
        self._validate_output = _helpers.validate_bool(
            "validate_output", validate_output
        )
        self._store: StateStore | None = store
        self._bound_stores: list[StateStore] = []
        self._lock = threading.Lock()
        self._key_fn = key_fn
        self._version = version

    @property
    def store(self) -> StateStore | None:
        """Configured or uniquely bound :class:`~streamlet.storage.StateStore`."""
        if self._store is not None:
            return self._store
        with self._lock:
            if len(self._bound_stores) == 1:
                return self._bound_stores[0]
        return None

    def _bind_store(self, store: StateStore) -> _BoundCheckpointMiddleware:
        effective = self._store if self._store is not None else store
        if self._store is None:
            with self._lock:
                if not any(existing is store for existing in self._bound_stores):
                    self._bound_stores.append(store)
        return _BoundCheckpointMiddleware(
            effective,
            self._namespace_prefix,
            self._key_fn,
            self._version,
            self._include_args,
            self._validate_output,
        )

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Return cached output on hit; otherwise execute and cache normal returns."""
        target_store = self._resolve_call_store(call)
        bound = _BoundCheckpointMiddleware(
            target_store,
            self._namespace_prefix,
            self._key_fn,
            self._version,
            self._include_args,
            self._validate_output,
        )
        return await bound(call, call_next)

    async def clear_run(self, run_id: str, *, store: StateStore | None = None) -> None:
        """Delete all cached checkpoints for ``run_id``."""
        target_store = self._resolve_query_store(store, action="clear_run")
        await target_store.clear_namespace(f"{self._namespace_prefix}:{run_id}")

    def _resolve_call_store(self, call: NodeCall) -> StateStore:
        if self._store is not None:
            return self._store
        if call.state is not None:
            store = call.state.store
            with self._lock:
                if not any(existing is store for existing in self._bound_stores):
                    self._bound_stores.append(store)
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
        with self._lock:
            if len(self._bound_stores) == 1:
                return self._bound_stores[0]
            if len(self._bound_stores) > 1:
                raise RuntimeError(
                    f"CheckpointMiddleware.{action}() is bound to "
                    f"{len(self._bound_stores)} distinct stores; "
                    "pass store=... explicitly"
                )
        raise RuntimeError(
            f"CheckpointMiddleware.{action}() has no StateStore bound yet; "
            "run a flow first or pass store=... explicitly"
        )


def _build_checkpoint_key(
    call: NodeCall,
    *,
    key_fn: Callable[[NodeCall], str] | None,
    version: str,
    include_args: bool,
) -> str:
    if key_fn is not None:
        return key_fn(call)
    parts = [call.node_path, call.structure_hash]
    if version:
        parts.append(f"v={version}")
    if include_args:
        raw = json.dumps(
            [call.args, dict(call.kwargs)],
            sort_keys=True,
            default=repr,
            separators=(",", ":"),
        ).encode("utf-8")
        parts.append(f"a={hashlib.sha256(raw).hexdigest()[:16]}")
    return ":".join(parts)


__all__ = ["CheckpointMiddleware"]
