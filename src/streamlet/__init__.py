"""Lightweight Python workflow library for concurrent, resilient pipelines.

Compose plain sync and async functions into concurrent, resilient pipelines.
Top-level package facade: exports the 20 everyday symbols for defining,
composing, and running workflows. Advanced building blocks live in
``streamlet.nodes``, ``streamlet.spec``, ``streamlet.compiler``,
``streamlet.serializers``, ``streamlet.storage``, ``streamlet.executors``,
``streamlet.plugins``, ``streamlet.runners``, ``streamlet.runtime``,
``streamlet.flow``, and ``streamlet.exceptions``.
"""

from __future__ import annotations

from streamlet.exceptions import (
    FlowDefinitionError,
    InputValidationError,
    OutputValidationError,
    RoutingError,
    StreamletError,
)
from streamlet.flow import (
    Flow,
    Node,
    alias,
    each,
    loop,
    node,
    parallel,
    route,
    safe,
)
from streamlet.plugins import ErrorRecord, Result, current_context
from streamlet.runtime import Runtime
from streamlet.spec import CAUGHT_ERROR, RetryPolicy

__version__ = "3.0.0a1"

__all__ = [
    # Core authoring & execution (7)
    "node",
    "Node",
    "Flow",
    "Runtime",
    "RetryPolicy",
    "Result",
    "ErrorRecord",
    # Flow builders (7)
    "parallel",
    "each",
    "route",
    "loop",
    "safe",
    "alias",
    "CAUGHT_ERROR",
    # Execution context (1)
    "current_context",
    # Core exceptions (5)
    "StreamletError",
    "FlowDefinitionError",
    "InputValidationError",
    "OutputValidationError",
    "RoutingError",
]
