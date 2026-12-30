"""Layer 5b: Pluggable StateStore protocol and default MemoryStore backend."""

from __future__ import annotations

from streamlet.storage.memory import MemoryStore as MemoryStore
from streamlet.storage.protocol import StateStore as StateStore

__all__ = [
    "MemoryStore",
    "StateStore",
]
