"""Lightweight Python workflow library for concurrent, resilient pipelines.

Compose plain sync and async functions into concurrent, resilient pipelines.
Top-level package facade: exports the 17 everyday symbols for defining,
composing, and running workflows. Advanced building blocks live in
``streamlet.nodes``, ``streamlet.spec``, ``streamlet.compiler``,
``streamlet.serializers``, ``streamlet.storage``, ``streamlet.executors``,
``streamlet.plugins``, ``streamlet.runners``, ``streamlet.runtime``,
``streamlet.flow``, and ``streamlet.exceptions``.
"""

from __future__ import annotations

from streamlet._context import RunState, current_context
from streamlet.exceptions import (
    ErrorRecord,
    FlowDefinitionError,
    InputValidationError,
    OutputValidationError,
    RoutingError,
    StreamletError,
)
from streamlet.flow import (
    Flow,
    Node,
    each,
    loop,
    node,
    parallel,
    route,
)
from streamlet.runtime import Runtime
from streamlet.spec import RetryPolicy

__version__ = "3.0.0a1"

__all__ = [
    # Core authoring & execution (6)
    "node",
    "Node",
    "Flow",
    "Runtime",
    "RetryPolicy",
    "ErrorRecord",
    # Flow builders (4)
    "parallel",
    "each",
    "route",
    "loop",
    # Execution context & state (2)
    "current_context",
    "RunState",
    # Core exceptions (5)
    "StreamletError",
    "FlowDefinitionError",
    "InputValidationError",
    "OutputValidationError",
    "RoutingError",
]
