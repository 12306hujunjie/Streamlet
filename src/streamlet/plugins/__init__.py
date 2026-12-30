"""Layer 6b: Middleware protocol, execution context/outcomes, and built-in middlewares.

The :class:`Middleware` ``@runtime_checkable`` protocol requires **no base
class inheritance** (explicit inheritance is optional for static checks);
implement either as an ``async def mw(call, call_next)`` function or as a class
defining ``async def __call__(self, call, call_next)``.

Companion 1-to-1 protocol packages:
- :mod:`streamlet.serializers` (:class:`Serializer`)
- :mod:`streamlet.storage` (:class:`StateStore`)
- :mod:`streamlet.executors` (:class:`NodeExecutor`, also re-exported here)
- :mod:`streamlet.runners` (:class:`FlowRunner`)

Built-in middleware plugins shipped in ``streamlet.plugins``:
- Core middlewares (5): :class:`FallbackMiddleware`,
  :class:`RetryMiddleware`, :class:`PydanticValidationMiddleware`,
  :class:`TimeoutMiddleware`, :class:`LoggingMiddleware`
- Opt-in stateful plugins (2, backed by :class:`~streamlet.storage.StateStore`,
  never enabled by default): :class:`RunTrackerMiddleware`,
  :class:`CheckpointMiddleware`
"""

from __future__ import annotations

from streamlet._context import (
    NO_PIPE as NO_PIPE,
)
from streamlet._context import (
    FlowContext as FlowContext,
)
from streamlet._context import (
    NextCall as NextCall,
)
from streamlet._context import (
    NodeCall as NodeCall,
)
from streamlet._context import (
    NodeContext as NodeContext,
)
from streamlet._context import (
    RunState as RunState,
)
from streamlet._context import (
    current_context as current_context,
)
from streamlet._context import (
    run_node_callable as run_node_callable,
)
from streamlet._context import (
    run_node_callable_sync as run_node_callable_sync,
)
from streamlet._context import (
    use_flow_context as use_flow_context,
)
from streamlet._helpers import EMPTY_MAPPING as EMPTY_MAPPING
from streamlet.exceptions import ErrorRecord as ErrorRecord
from streamlet.plugins.checkpoint import (
    CheckpointMiddleware as CheckpointMiddleware,
)
from streamlet.plugins.fallback import (
    FallbackMiddleware as FallbackMiddleware,
)
from streamlet.plugins.logging import LoggingMiddleware as LoggingMiddleware
from streamlet.plugins.protocols import (
    Middleware as Middleware,
)
from streamlet.plugins.protocols import (
    NodeExecutor as NodeExecutor,
)
from streamlet.plugins.protocols import (
    dumps as dumps,
)
from streamlet.plugins.protocols import (
    loads as loads,
)
from streamlet.plugins.retry import RetryMiddleware as RetryMiddleware
from streamlet.plugins.timeout import TimeoutMiddleware as TimeoutMiddleware
from streamlet.plugins.tracker import (
    NodeState as NodeState,
)
from streamlet.plugins.tracker import (
    NodeStatus as NodeStatus,
)
from streamlet.plugins.tracker import (
    RunTrackerMiddleware as RunTrackerMiddleware,
)
from streamlet.plugins.validation import (
    PydanticValidationMiddleware as PydanticValidationMiddleware,
)

__all__ = [
    # Middleware protocol & callback types (3)
    "Middleware",
    "NodeExecutor",
    "NextCall",
    # Execution context & state (5)
    "FlowContext",
    "NodeContext",
    "RunState",
    "current_context",
    "use_flow_context",
    # Envelopes, outcomes & sentinels (4)
    "NodeCall",
    "ErrorRecord",
    "NO_PIPE",
    "EMPTY_MAPPING",
    # Serialization & invocation helpers (4)
    "dumps",
    "loads",
    "run_node_callable",
    "run_node_callable_sync",
    # 5 core middleware plugins (5)
    "FallbackMiddleware",
    "RetryMiddleware",
    "PydanticValidationMiddleware",
    "TimeoutMiddleware",
    "LoggingMiddleware",
    # 2 opt-in stateful middleware plugins & records (4)
    "RunTrackerMiddleware",
    "NodeState",
    "NodeStatus",
    "CheckpointMiddleware",
]
