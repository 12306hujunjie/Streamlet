"""Streamlet -- Minimal declarative algebraic workflow IR & plugin microkernel.

Top-level ``streamlet`` intentionally exports only the 15 everyday authoring
and execution symbols. Core IR internals live in ``streamlet.ir`` and
``streamlet.compiler``; extension SPIs live in ``streamlet.spi``; built-in
stdlib plugins live in ``streamlet.plugins``; optional third-party plugins
live in ``streamlet.ext.*``.
"""

from __future__ import annotations

from streamlet.context import current_flow
from streamlet.dsl import Flow, Node, loop, named, node, par, safe
from streamlet.exceptions import StreamletError, WiringError
from streamlet.ir import Error, RetryPolicy
from streamlet.runtime import Runtime
from streamlet.spi import ErrorRecord, Result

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
