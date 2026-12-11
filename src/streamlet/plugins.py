"""Plugin protocols, artifact envelopes, and execution status events."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, Protocol, TypeAlias, TypeVar, runtime_checkable

from .ir import GraphSpec, NodeSpec, PortSpec

T = TypeVar("T")


class TaskStatus(str, Enum):
    """Lifecycle states emitted for every vertex execution."""

    PENDING = "PENDING"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    RETRYING = "RETRYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    SKIPPED = "SKIPPED"


@dataclass(frozen=True)
class TaskEvent:
    """Structured task lifecycle event delivered to FlowPlugins."""

    vertex_id: str
    node_name: str
    status: TaskStatus
    tags: frozenset[str] = field(default_factory=frozenset)
    attempt: int = 1
    error: str | None = None


@dataclass(frozen=True)
class ValueArtifact(Generic[T]):
    """In-memory materialized artifact envelope."""

    value: T


@dataclass(frozen=True)
class RefArtifact(Generic[T]):
    """Reference artifact pointing to an externalized payload."""

    uri: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StreamArtifact(Generic[T]):
    """Streaming artifact carrying a synchronous or asynchronous iterator."""

    stream: Any
    metadata: dict[str, Any] = field(default_factory=dict)


Artifact: TypeAlias = ValueArtifact[T] | RefArtifact[T] | StreamArtifact[T]


@runtime_checkable
class ArtifactStore(Protocol):
    """Pluggable storage seam for inter-node payloads."""

    async def put(
        self,
        value: Any,
        port: PortSpec,
        *,
        run_id: str,
        key: str,
    ) -> Artifact[Any]: ...

    async def get(self, artifact: Artifact[Any], port: PortSpec) -> Any: ...


@dataclass(frozen=True)
class ExecutionContext:
    """Per-attempt execution context handed to Runners."""

    run_id: str
    vertex_id: str
    attempt: int
    artifact_store: ArtifactStore
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Runner(Protocol):
    """Pluggable execution seam for tagged or custom node runtimes."""

    async def execute(
        self,
        spec: NodeSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        context: ExecutionContext,
    ) -> Artifact[Any]: ...


@runtime_checkable
class FlowPlugin(Protocol):
    """Observer seam for run and task lifecycle events."""

    def on_flow_start(self, graph: GraphSpec, run_id: str) -> Any: ...

    def on_task_event(self, event: TaskEvent) -> Any: ...

    def on_flow_end(
        self,
        graph: GraphSpec,
        run_id: str,
        error: BaseException | None = None,
    ) -> Any: ...
