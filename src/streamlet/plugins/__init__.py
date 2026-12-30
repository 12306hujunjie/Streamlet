"""Layer 4: Plugin protocols, execution context, outcomes, and serialization.

Four structural ``@runtime_checkable`` protocols are exposed; **no base class
inheritance is required** (explicit inheritance is optional for static checks):

- :class:`FlowRunner` (class) — run a whole flow via ``Runtime(runner=...)``
- :class:`NodeExecutor` (class) — run tagged nodes via ``Runtime(executors=...)``
- :class:`Middleware` (``async def`` fn or class) — intercept leaf execution
- :class:`ExtensionHandler` (``async def`` fn or class) — run ``CustomStep``

Submodule layout (prefer importing directly from ``streamlet.plugins``):

- ``outcomes`` (L4a): :class:`Result`, :class:`ErrorRecord`
- ``context`` (L4b): :class:`FlowContext`, :class:`NodeContext`,
  :class:`NodeCall`, :class:`ExtensionContext`, :data:`NO_PIPE`,
  :data:`NextCall`, :class:`ChildEvaluator`, :func:`current_context`,
  :func:`use_flow_context`, :func:`run_node_callable`,
  :func:`run_node_callable_sync`
- ``protocols`` (L4c): :class:`FlowRunner`, :class:`NodeExecutor`,
  :class:`Middleware`, :class:`ExtensionHandler`
"""

from __future__ import annotations

from typing import Any, cast

import cloudpickle

from streamlet._helpers import EMPTY_MAPPING
from streamlet.plugins.context import (
    NO_PIPE,
    ChildEvaluator,
    ExtensionContext,
    FlowContext,
    NextCall,
    NodeCall,
    NodeContext,
    current_context,
    run_node_callable,
    run_node_callable_sync,
    use_flow_context,
)
from streamlet.plugins.outcomes import (
    ErrorRecord,
    Result,
)
from streamlet.plugins.outcomes import (
    _error_record_from_exception as _error_record_from_exception,
)
from streamlet.plugins.protocols import (
    ExtensionHandler,
    FlowRunner,
    Middleware,
    NodeExecutor,
)

# --- Serialization Facade ---


def dumps(obj: Any) -> bytes:
    """Serialize ``obj`` (including closures, lambdas, and ``@node`` specs)."""
    return cast(bytes, cloudpickle.dumps(obj))


def loads(data: bytes) -> Any:
    """Deserialize bytes produced by :func:`dumps`."""
    return cloudpickle.loads(data)


__all__ = [
    # 4 core protocols & callback types (6)
    "FlowRunner",
    "NodeExecutor",
    "Middleware",
    "ExtensionHandler",
    "ChildEvaluator",
    "NextCall",
    # Execution context (4)
    "FlowContext",
    "NodeContext",
    "current_context",
    "use_flow_context",
    # Envelopes, outcomes & sentinels (6)
    "NodeCall",
    "ExtensionContext",
    "Result",
    "ErrorRecord",
    "NO_PIPE",
    "EMPTY_MAPPING",
    # Serialization & invocation helpers (4)
    "dumps",
    "loads",
    "run_node_callable",
    "run_node_callable_sync",
]
