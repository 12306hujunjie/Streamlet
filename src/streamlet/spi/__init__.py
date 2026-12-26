"""Service Provider Interfaces (SPI) and pure-stdlib DTOs for Streamlet v3.

This L1 microkernel package defines the five orthogonal extension protocols
(:class:`ExecutionBackend`, :class:`Checkpointer`, :class:`Middleware`,
:class:`EventSink`, :class:`Plugin`), the :class:`Codec` and
:class:`WorkerHook` protocols, lifecycle status enums, execution and
persistence DTOs, and the eight frozen lifecycle event types.

All types in this package depend strictly on the Python standard library and
L0/L1 modules (:mod:`streamlet.exceptions`, :mod:`streamlet.context`,
:mod:`streamlet.ast`).
"""

from __future__ import annotations

from streamlet.ast import Expr, ExprDescriptor, NodeSpec, RetryPolicy
from streamlet.context import FlowContext
from streamlet.exceptions import PauseToken, RunAlreadyExistsError
from streamlet.spi._events import (
    Event,
    FlowFinished,
    FlowPaused,
    FlowResumed,
    FlowStarted,
    NodeFinished,
    NodeQueued,
    NodeRetrying,
    NodeStarted,
)
from streamlet.spi._protocols import (
    Checkpointer,
    Codec,
    EventSink,
    ExecutionBackend,
    Middleware,
    NextFn,
    Plugin,
    RuntimeConfigBuilder,
    WorkerEnvBuilder,
)
from streamlet.spi._records import (
    BackendCapabilities,
    ExecutionHost,
    NodeCall,
    NodeOutcome,
    RetryingEmitter,
    RunRecord,
    StartedEmitter,
    StepRecord,
    WorkerEnv,
    WorkerHook,
)
from streamlet.spi._types import (
    UNSET,
    ErrorRecord,
    FlowStatus,
    NodeStatus,
    Result,
    SignalPaused,
    SignalRequest,
    SignalResult,
    SignalValue,
    UnsetType,
)

__all__ = [
    "UNSET",
    "BackendCapabilities",
    "Checkpointer",
    "Codec",
    "ErrorRecord",
    "Event",
    "EventSink",
    "ExecutionBackend",
    "ExecutionHost",
    "Expr",
    "ExprDescriptor",
    "FlowContext",
    "FlowFinished",
    "FlowPaused",
    "FlowResumed",
    "FlowStarted",
    "FlowStatus",
    "Middleware",
    "NextFn",
    "NodeCall",
    "NodeFinished",
    "NodeOutcome",
    "NodeQueued",
    "NodeRetrying",
    "NodeSpec",
    "NodeStarted",
    "NodeStatus",
    "PauseToken",
    "Plugin",
    "Result",
    "RetryPolicy",
    "RetryingEmitter",
    "RunAlreadyExistsError",
    "RunRecord",
    "RuntimeConfigBuilder",
    "SignalPaused",
    "SignalRequest",
    "SignalResult",
    "SignalValue",
    "StartedEmitter",
    "StepRecord",
    "UnsetType",
    "WorkerEnv",
    "WorkerEnvBuilder",
    "WorkerHook",
]
