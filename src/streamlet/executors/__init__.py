"""Layer 5b: Pluggable node executor protocol and default in-process implementation."""

from __future__ import annotations

from streamlet.executors.local import LocalExecutor as LocalExecutor
from streamlet.executors.protocol import NodeExecutor as NodeExecutor

__all__ = ["LocalExecutor", "NodeExecutor"]
