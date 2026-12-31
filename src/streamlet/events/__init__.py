"""Layer 2c: Pluggable event sink protocol, live EventBus, RunTracker, and logging.

The :class:`EventSink` ``@runtime_checkable`` protocol requires **no base class
inheritance**; implement ``async def emit(self, event: FlowEvent) -> None`` and
attach via ``Runtime(events=...)``.
"""

from __future__ import annotations

from streamlet.events.logging import LoggingEventSink as LoggingEventSink
from streamlet.events.memory import MemoryEventBus as MemoryEventBus
from streamlet.events.protocol import EventKind as EventKind
from streamlet.events.protocol import EventSink as EventSink
from streamlet.events.protocol import FlowEvent as FlowEvent
from streamlet.events.tracker import ControlState as ControlState
from streamlet.events.tracker import NodeState as NodeState
from streamlet.events.tracker import NodeStatus as NodeStatus
from streamlet.events.tracker import RunSnapshot as RunSnapshot
from streamlet.events.tracker import RunStatus as RunStatus
from streamlet.events.tracker import RunTracker as RunTracker

__all__ = [
    "ControlState",
    "EventKind",
    "EventSink",
    "FlowEvent",
    "LoggingEventSink",
    "MemoryEventBus",
    "NodeState",
    "NodeStatus",
    "RunSnapshot",
    "RunStatus",
    "RunTracker",
]
