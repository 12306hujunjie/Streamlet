"""Layer 6b: Middleware protocol, execution context, and behavioral middlewares.

The :class:`Middleware` ``@runtime_checkable`` protocol requires **no base
class inheritance** (explicit inheritance is optional for static checks);
implement either as an ``async def mw(call, call_next)`` function or as a class
defining ``async def __call__(self, call, call_next)``.

Companion 1-to-1 protocol packages:
- :mod:`streamlet.serializers` (:class:`Serializer`)
- :mod:`streamlet.storage` (:class:`StateStore`)
- :mod:`streamlet.events` (:class:`EventSink`)
- :mod:`streamlet.executors` (:class:`NodeExecutor`)
- :mod:`streamlet.runners` (:class:`FlowRunner`)

Built-in behavioral middleware plugins shipped in ``streamlet.plugins`` (5):
- Core (4, enabled by default): :class:`FallbackMiddleware`,
  :class:`RetryMiddleware`, :class:`PydanticValidationMiddleware`,
  :class:`TimeoutMiddleware`
- Opt-in stateful (1, backed by :class:`~streamlet.storage.StateStore`,
  never enabled by default): :class:`CheckpointMiddleware`
"""

from __future__ import annotations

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
from streamlet.plugins.checkpoint import (
    CheckpointMiddleware as CheckpointMiddleware,
)
from streamlet.plugins.fallback import (
    FallbackMiddleware as FallbackMiddleware,
)
from streamlet.plugins.protocol import Middleware as Middleware
from streamlet.plugins.retry import RetryMiddleware as RetryMiddleware
from streamlet.plugins.timeout import TimeoutMiddleware as TimeoutMiddleware
from streamlet.plugins.validation import (
    PydanticValidationMiddleware as PydanticValidationMiddleware,
)

__all__ = [
    # Middleware protocol & callback types (2)
    "Middleware",
    "NextCall",
    # Execution context & state (5)
    "FlowContext",
    "NodeContext",
    "RunState",
    "current_context",
    "use_flow_context",
    # Envelope & invocation helpers (3)
    "NodeCall",
    "run_node_callable",
    "run_node_callable_sync",
    # 5 behavioral middleware plugins (5)
    "FallbackMiddleware",
    "RetryMiddleware",
    "PydanticValidationMiddleware",
    "TimeoutMiddleware",
    "CheckpointMiddleware",
]
