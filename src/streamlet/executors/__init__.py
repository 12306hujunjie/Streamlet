"""Layer 5b: Pluggable node executor protocol, LocalExecutor, and worker primitives."""

from __future__ import annotations

from streamlet._context import (
    NodeCall as NodeCall,
)
from streamlet._context import (
    run_node_callable as run_node_callable,
)
from streamlet._context import (
    run_node_callable_sync as run_node_callable_sync,
)
from streamlet.executors.local import LocalExecutor as LocalExecutor
from streamlet.executors.protocol import NodeExecutor as NodeExecutor
from streamlet.spec import resolve_node_ref as resolve_node_ref

__all__ = [
    "LocalExecutor",
    "NodeCall",
    "NodeExecutor",
    "resolve_node_ref",
    "run_node_callable",
    "run_node_callable_sync",
]
