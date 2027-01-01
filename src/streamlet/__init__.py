"""Streamlet: compose sync and async functions into concurrent, resilient flows.

The facade exports the 17 everyday symbols lazily (PEP 562) so that cold,
concurrent first imports of any submodule from several threads can never
deadlock on package/submodule import locks.
"""

from __future__ import annotations

import importlib as _importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from streamlet.context import RunState, current_context
    from streamlet.exceptions import (
        ErrorRecord,
        FlowDefinitionError,
        InputValidationError,
        OutputValidationError,
        RoutingError,
        StreamletError,
    )
    from streamlet.flow import each, loop, node, parallel, route
    from streamlet.nodes import Flow, Node
    from streamlet.runtime import Runtime
    from streamlet.spec import RetryPolicy

__version__ = "3.0.0a1"

_HOME = {
    "RunState": "context",
    "current_context": "context",
    "ErrorRecord": "exceptions",
    "FlowDefinitionError": "exceptions",
    "InputValidationError": "exceptions",
    "OutputValidationError": "exceptions",
    "RoutingError": "exceptions",
    "StreamletError": "exceptions",
    "each": "flow",
    "loop": "flow",
    "node": "flow",
    "parallel": "flow",
    "route": "flow",
    "Flow": "nodes",
    "Node": "nodes",
    "Runtime": "runtime",
    "RetryPolicy": "spec",
}


def __getattr__(name: str) -> Any:
    home = _HOME.get(name)
    if home is None:
        raise AttributeError(f"module 'streamlet' has no attribute {name!r}")
    value = getattr(_importlib.import_module(f"streamlet.{home}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *_HOME])


__all__ = [
    "node",
    "Node",
    "Flow",
    "Runtime",
    "RetryPolicy",
    "ErrorRecord",
    "parallel",
    "each",
    "route",
    "loop",
    "current_context",
    "RunState",
    "StreamletError",
    "FlowDefinitionError",
    "InputValidationError",
    "OutputValidationError",
    "RoutingError",
]
