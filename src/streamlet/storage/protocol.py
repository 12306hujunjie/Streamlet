"""Layer 2a: Pluggable async key-value StateStore protocol for state and plugins."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class StateStore(Protocol):
    """Minimal async namespaced key-value store shared by stateful plugins.

    Structural ``Protocol``: no base class inheritance is required (optional
    explicit inheritance lets ``mypy``/IDEs verify signatures at definition
    time). The five methods map cleanly to common storage backends:

    - **In-memory** (:class:`MemoryStore`): nested ``dict`` per namespace
    - **Redis**: ``HGET`` / ``HSET`` / ``HDEL`` / ``HGETALL`` / ``DEL`` on a Hash
    - **SQLite / Postgres**: rows keyed by ``(namespace, key)``
    - **Filesystem / Object storage**: ``{namespace}/{key}`` blobs

    ``get(namespace, key)`` returns ``(found, value)`` so callers can reliably
    distinguish a cache miss ``(False, None)`` from a cached ``None`` value
    ``(True, None)``.

    Note:
        ``@runtime_checkable`` only verifies attribute names at runtime; run
        ``mypy --strict`` to validate async signatures statically.
    """

    async def get(self, namespace: str, key: str) -> tuple[bool, Any]:
        """Return ``(True, value)`` on hit, or ``(False, None)`` on miss."""

    async def set(self, namespace: str, key: str, value: Any) -> None:
        """Store ``value`` under ``(namespace, key)``."""

    async def delete(self, namespace: str, key: str) -> None:
        """Remove ``key`` from ``namespace`` if present (no-op if absent)."""

    async def list_items(self, namespace: str) -> Mapping[str, Any]:
        """Return a read-only mapping snapshot of all items in ``namespace``."""

    async def clear_namespace(self, namespace: str) -> None:
        """Remove ``namespace`` and all keys stored under it (no-op if absent)."""


__all__ = ["StateStore"]
