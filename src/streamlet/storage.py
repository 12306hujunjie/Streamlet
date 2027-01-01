"""StateStore protocol and the default single-process MemoryStore."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from streamlet._helpers import validate_positive_int


@runtime_checkable
class StateStore(Protocol):
    """Async namespaced key-value store behind ``ctx.state``, tracking and caching.

    ``get`` returns ``(found, value)`` so a cached ``None`` is distinguishable.
    """

    async def get(self, namespace: str, key: str) -> tuple[bool, Any]:
        """Return ``(True, value)`` on hit, ``(False, None)`` on miss."""

    async def set(self, namespace: str, key: str, value: Any) -> None:
        """Store ``value`` under ``(namespace, key)``."""

    async def delete(self, namespace: str, key: str) -> None:
        """Remove ``key`` from ``namespace`` (no-op when absent)."""

    async def list_items(self, namespace: str) -> Mapping[str, Any]:
        """Return a read-only snapshot of ``namespace``."""

    async def clear_namespace(self, namespace: str) -> None:
        """Drop ``namespace`` and all of its keys (no-op when absent)."""


class MemoryStore:
    """Thread-safe in-process ``StateStore`` for scripts, tests and demos.

    Unbounded by default. ``max_namespaces=N`` turns on plain LRU eviction of
    whole namespaces, which may evict a still-running run's data: use a real
    backend for long-lived multi-tenant services.
    """

    __slots__ = ("_buckets", "_lock", "_max")

    def __init__(self, *, max_namespaces: int | None = None) -> None:
        if max_namespaces is not None:
            validate_positive_int("max_namespaces", max_namespaces)
        self._max = max_namespaces
        self._buckets: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    async def get(self, namespace: str, key: str) -> tuple[bool, Any]:
        """Return ``(True, value)`` on hit, ``(False, None)`` on miss."""
        with self._lock:
            bucket = self._buckets.get(namespace)
            if bucket is None or key not in bucket:
                return (False, None)
            self._buckets.move_to_end(namespace)
            return (True, bucket[key])

    async def set(self, namespace: str, key: str, value: Any) -> None:
        """Store ``value``; evict the least recently used namespace when bounded."""
        with self._lock:
            self._buckets.setdefault(namespace, {})[key] = value
            self._buckets.move_to_end(namespace)
            if self._max is not None and len(self._buckets) > self._max:
                self._buckets.popitem(last=False)

    async def delete(self, namespace: str, key: str) -> None:
        """Remove ``key``; drop the namespace once empty."""
        with self._lock:
            bucket = self._buckets.get(namespace)
            if bucket is not None:
                bucket.pop(key, None)
                if not bucket:
                    del self._buckets[namespace]

    async def list_items(self, namespace: str) -> Mapping[str, Any]:
        """Return a read-only copy of ``namespace``."""
        with self._lock:
            return MappingProxyType(dict(self._buckets.get(namespace, {})))

    async def clear_namespace(self, namespace: str) -> None:
        """Drop ``namespace``."""
        with self._lock:
            self._buckets.pop(namespace, None)


__all__ = ["MemoryStore", "StateStore"]
