"""Run observability: EventSink protocol, FlowEvent, and the StateStore RunTracker."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal, Protocol, TypeAlias, runtime_checkable

from pydantic import TypeAdapter

from streamlet.exceptions import ErrorRecord
from streamlet.storage import StateStore

EventKind: TypeAlias = Literal[
    "flow.started",
    "flow.succeeded",
    "flow.failed",
    "flow.cancelled",
    "node.started",
    "node.retrying",
    "node.fallback",
    "node.succeeded",
    "node.failed",
    "node.cancelled",
]
_Status: TypeAlias = Literal["running", "succeeded", "failed", "cancelled"]


@dataclass(frozen=True, slots=True)
class FlowEvent:
    """Immutable lifecycle event; JSON via ``TypeAdapter(FlowEvent)``."""

    kind: EventKind
    run_id: str
    flow_name: str
    timestamp: float
    node_path: str | None = None
    node_name: str | None = None
    attempt: int | None = None
    duration_ms: float | None = None
    detail: Mapping[str, Any] = field(default_factory=dict)
    error: ErrorRecord | None = None


@runtime_checkable
class EventSink(Protocol):
    """Receives every ``FlowEvent``; failures are logged and never break a run."""

    async def emit(self, event: FlowEvent) -> None:
        """Handle one event."""


@dataclass(frozen=True, slots=True)
class NodeState:
    """Latest known state of one leaf node within a run."""

    node_path: str
    node_name: str
    status: _Status
    attempt: int = 1
    started_at: float | None = None
    finished_at: float | None = None
    duration_ms: float | None = None
    fallback_used: bool = False
    output: Any = None
    error: ErrorRecord | None = None


@dataclass(frozen=True, slots=True)
class RunSnapshot:
    """Progress snapshot of one run, assembled by :meth:`RunTracker.get_run`."""

    run_id: str
    flow_name: str
    status: _Status
    started_at: float | None = None
    finished_at: float | None = None
    duration_ms: float | None = None
    output: Any = None
    error: ErrorRecord | None = None
    nodes: Mapping[str, NodeState] = field(default_factory=dict)


_FLOW_KEY: Final = "$flow"
_NODE_ADAPTER: Final = TypeAdapter(NodeState)
_RUN_ADAPTER: Final = TypeAdapter(RunSnapshot)
_FLOW_STATUS: Final[dict[str, _Status]] = {
    "flow.started": "running",
    "flow.succeeded": "succeeded",
    "flow.failed": "failed",
    "flow.cancelled": "cancelled",
}
_NODE_STATUS: Final[dict[str, _Status]] = {
    "node.started": "running",
    "node.retrying": "running",
    "node.fallback": "running",
    "node.succeeded": "succeeded",
    "node.failed": "failed",
    "node.cancelled": "cancelled",
}


class RunTracker:
    """EventSink projecting events into ``trace:{run_id}`` of an explicit store.

    Every event is one blind single-key write of JSON data, so any
    ``StateStore`` backend works. ``flow.started`` clears the namespace first,
    so re-running a ``run_id`` starts from a clean snapshot.
    """

    def __init__(self, store: StateStore, *, record_output: bool = True) -> None:
        self._store = store
        self._record_output = record_output

    async def emit(self, event: FlowEvent) -> None:
        """Project one event."""
        namespace = f"trace:{event.run_id}"
        flow_status = _FLOW_STATUS.get(event.kind)
        if flow_status is not None:
            if flow_status == "running":
                await self._store.clear_namespace(namespace)
            run = RunSnapshot(
                run_id=event.run_id,
                flow_name=event.flow_name,
                status=flow_status,
                started_at=event.detail.get("started_at", event.timestamp),
                finished_at=None if flow_status == "running" else event.timestamp,
                duration_ms=event.duration_ms,
                output=self._output(event, flow_status),
                error=event.error,
            )
            await self._store.set(namespace, _FLOW_KEY, _dump(_RUN_ADAPTER, run))
            return
        node_status = _NODE_STATUS.get(event.kind)
        if node_status is None or event.node_path is None:
            return
        state = NodeState(
            node_path=event.node_path,
            node_name=event.node_name or "",
            status=node_status,
            attempt=event.attempt or 1,
            started_at=event.detail.get("started_at", event.timestamp),
            finished_at=None if node_status == "running" else event.timestamp,
            duration_ms=event.duration_ms,
            fallback_used=bool(event.detail.get("fallback_used"))
            or event.kind == "node.fallback",
            output=self._output(event, node_status),
            error=event.error,
        )
        await self._store.set(namespace, event.node_path, _dump(_NODE_ADAPTER, state))

    async def get_run(self, run_id: str) -> RunSnapshot | None:
        """Return the snapshot of ``run_id`` or ``None`` if never tracked."""
        items = await self._store.list_items(f"trace:{run_id}")
        if _FLOW_KEY not in items:
            return None
        run = _RUN_ADAPTER.validate_python(items[_FLOW_KEY])
        nodes = {
            key: _NODE_ADAPTER.validate_python(value)
            for key, value in items.items()
            if key != _FLOW_KEY
        }
        return replace(run, nodes=nodes)

    async def clear_run(self, run_id: str) -> None:
        """Delete everything tracked for ``run_id``."""
        await self._store.clear_namespace(f"trace:{run_id}")

    def _output(self, event: FlowEvent, status: _Status) -> Any:
        if not self._record_output or status != "succeeded":
            return None
        return event.detail.get("output")


def _dump(adapter: TypeAdapter[Any], value: Any) -> Any:
    return adapter.dump_python(value, mode="json", fallback=repr)


__all__ = [
    "EventKind",
    "EventSink",
    "FlowEvent",
    "NodeState",
    "RunSnapshot",
    "RunTracker",
]
