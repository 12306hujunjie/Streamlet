"""Layer 2a: Structural Serializer protocol for pluggable byte serialization."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Serializer(Protocol):
    """Serialize and deserialize arbitrary workflow values to and from ``bytes``.

    Structural ``Protocol``: no base class inheritance is required (optional
    explicit inheritance lets ``mypy``/IDEs verify signatures at definition
    time).

    Built-in implementations in :mod:`streamlet.serializers`:
        - :class:`~streamlet.serializers.CloudPickleSerializer` — default
          serializer supporting arbitrary Python objects, closures, lambdas,
          and ``@node`` specs (trusted internal boundaries only).
        - :class:`~streamlet.serializers.JsonSerializer` — safe, human-readable
          UTF-8 JSON serializer for JSON-compatible payloads across languages
          or environments that forbid pickle.

    Note:
        ``@runtime_checkable`` only verifies attribute names at runtime; run
        ``mypy --strict`` to validate parameter and return types statically.
    """

    def dumps(self, value: Any) -> bytes:
        """Encode ``value`` into ``bytes``."""

    def loads(self, data: bytes) -> Any:
        """Decode ``data`` produced by :meth:`dumps` back into a Python value."""


__all__ = ["Serializer"]
