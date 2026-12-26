"""Streamlet -- Lightweight declarative algebraic workflow IR & microkernel.

Top-level ``streamlet`` intentionally exports only the 15 everyday authoring
and execution symbols. Core IR internals live in ``streamlet.ir`` and
``streamlet.compiler``; extension SPIs and execution context live in
``streamlet.spi``; built-in validation lives in ``streamlet.validation``;
the default ``anyio`` local runtime suite lives in ``streamlet.local``;
and the Mermaid compiler lives in ``streamlet.mermaid``.
"""

from __future__ import annotations

from streamlet.dsl import Flow, Node, loop, named, node, par, safe
from streamlet.exceptions import StreamletError, WiringError
from streamlet.ir import Error, RetryPolicy
from streamlet.runtime import Runtime
from streamlet.spi import ErrorRecord, Result, current_flow

__version__ = "3.0.0a1"

__all__ = [
    "Error",
    "ErrorRecord",
    "Flow",
    "Node",
    "Result",
    "RetryPolicy",
    "Runtime",
    "StreamletError",
    "WiringError",
    "current_flow",
    "loop",
    "named",
    "node",
    "par",
    "safe",
]
