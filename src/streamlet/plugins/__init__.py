"""Layer 6b: Plugin protocols, context/outcomes, and 4 built-in middlewares.

Four structural ``@runtime_checkable`` protocols are exposed; **no base class
inheritance is required** (explicit inheritance is optional for static checks):

- :class:`FlowRunner` (class) — run a whole flow via ``Runtime(runner=...)``
- :class:`NodeExecutor` (class) — run tagged nodes via ``Runtime(executors=...)``
- :class:`Middleware` (``async def`` fn or class) — intercept leaf execution
- :class:`ExtensionHandler` (``async def`` fn or class) — run :class:`Extension`

Built-in middleware plugins shipped in ``streamlet.plugins``:

- Default stack (4): :class:`PydanticValidationMiddleware`,
  :class:`TimeoutMiddleware`, :class:`RetryMiddleware`,
  :class:`LoggingMiddleware`
- Opt-in stateful plugins (2, backed by :class:`~streamlet.storage.StateStore`):
  :class:`RunTrackerMiddleware`, :class:`CheckpointMiddleware`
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
from streamlet._results import ErrorRecord as ErrorRecord
from streamlet._results import Result as Result
from streamlet.plugins.checkpoint import (
    CheckpointMiddleware as CheckpointMiddleware,
)
from streamlet.plugins.logging import LoggingMiddleware as LoggingMiddleware
from streamlet.plugins.protocols import (
    ChildEvaluator as ChildEvaluator,
)
from streamlet.plugins.protocols import (
    ExtensionContext as ExtensionContext,
)
from streamlet.plugins.protocols import (
    ExtensionHandler as ExtensionHandler,
)
from streamlet.plugins.protocols import (
    FlowRunner as FlowRunner,
)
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
    # 4 default middleware plugins (4)
    "PydanticValidationMiddleware",
    "TimeoutMiddleware",
    "RetryMiddleware",
    "LoggingMiddleware",
    # 2 opt-in stateful middleware plugins & records (4)
    "RunTrackerMiddleware",
    "NodeState",
    "NodeStatus",
    "CheckpointMiddleware",
]
