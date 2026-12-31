"""Layer 2a: Thread-safe bounded LRU in-memory StateStore implementation."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from streamlet import _helpers


class MemoryStore:
    """Thread-safe in-memory :class:`~streamlet.storage.StateStore` with LRU eviction.

    Each namespace holds an isolated key-value bucket. When inserting a new
    namespace pushes the active count above ``max_namespaces``, the least
    recently accessed namespace is evicted to prevent unbounded memory growth.
    """

    __slots__ = ("_max_namespaces", "_buckets", "_pins", "_lock")

    def __init__(self, *, max_namespaces: int = 1000) -> None:
        self._max_namespaces = _helpers.validate_positive_int(
            "max_namespaces", max_namespaces
        )
        self._buckets: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._pins: dict[str, int] = {}
        self._lock = threading.Lock()

    def _pin_namespace(self, namespace: str) -> None:
        with self._lock:
            self._pins[namespace] = self._pins.get(namespace, 0) + 1

    def _unpin_namespace(self, namespace: str) -> None:
        with self._lock:
            count = self._pins.get(namespace, 0)
            if count <= 1:
                self._pins.pop(namespace, None)
            else:
                self._pins[namespace] = count - 1
            self._evict_locked()

    def _evict_locked(self) -> None:
        overflow = len(self._buckets) - self._max_namespaces
        if overflow <= 0:
            return
        if not self._pins:
            for _ in range(overflow):
                self._buckets.popitem(last=False)
            return
        evictable: list[str] = []
        for ns in self._buckets:
            if self._pins.get(ns, 0) == 0:
                evictable.append(ns)
                if len(evictable) >= overflow:
                    break
        for ns in evictable:
            self._buckets.pop(ns, None)

    async def get(self, namespace: str, key: str) -> tuple[bool, Any]:
        """Return ``(True, value)`` on hit or ``(False, None)`` on miss."""
        with self._lock:
            bucket = self._buckets.get(namespace)
            if bucket is None or key not in bucket:
                return (False, None)
            self._buckets.move_to_end(namespace)
            return (True, bucket[key])

    async def set(self, namespace: str, key: str, value: Any) -> None:
        """Store ``value`` under ``(namespace, key)``, evicting LRU if full."""
        with self._lock:
            bucket = self._buckets.get(namespace)
            if bucket is None:
                bucket = {}
                self._buckets[namespace] = bucket
            else:
                self._buckets.move_to_end(namespace)
            bucket[key] = value
            self._evict_locked()

    async def delete(self, namespace: str, key: str) -> None:
        """Delete ``key`` from ``namespace`` and drop the bucket if it becomes empty."""
        with self._lock:
            bucket = self._buckets.get(namespace)
            if bucket is not None:
                bucket.pop(key, None)
                if not bucket:
                    self._buckets.pop(namespace, None)

    async def list_items(self, namespace: str) -> Mapping[str, Any]:
        """Return a read-only copy snapshot of all entries in ``namespace``."""
        with self._lock:
            bucket = self._buckets.get(namespace)
            snapshot = dict(bucket) if bucket is not None else {}
        return MappingProxyType(snapshot)

    async def clear_namespace(self, namespace: str) -> None:
        """Delete ``namespace`` and all keys inside it."""
        with self._lock:
            self._buckets.pop(namespace, None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._buckets)

    def __getstate__(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_namespaces": self._max_namespaces,
                "buckets": [(ns, dict(bucket)) for ns, bucket in self._buckets.items()],
            }

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        self._max_namespaces = state["max_namespaces"]
        self._buckets = OrderedDict(
            (ns, dict(bucket)) for ns, bucket in state["buckets"]
        )
        self._pins = {}
        self._lock = threading.Lock()


__all__ = ["MemoryStore"]
