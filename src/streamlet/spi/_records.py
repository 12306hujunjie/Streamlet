"""Execution, worker environment, and checkpoint persistence DTOs.

This L1 submodule depends strictly on the Python standard library,
:mod:`streamlet.exceptions`, :mod:`streamlet.context`, :mod:`streamlet.ast`,
and :mod:`streamlet.spi._types`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, TypeAlias, TypeVar, runtime_checkable

from streamlet.ast import ExprDescriptor, NodeSpec, RetryPolicy
from streamlet.context import FlowContext
from streamlet.exceptions import PauseToken
from streamlet.spi._types import ErrorRecord, FlowStatus, NodeStatus

__all__ = [
    "BackendCapabilities",
    "ExecutionHost",
    "NodeCall",
    "NodeOutcome",
    "RetryingEmitter",
    "RunRecord",
    "StartedEmitter",
    "StepRecord",
    "WorkerEnv",
    "WorkerHook",
]

_K = TypeVar("_K")
_V = TypeVar("_V")

_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})
_EMPTY_STR_MAPPING: Mapping[str, str] = MappingProxyType({})


def _freeze_mapping(mapping: Mapping[_K, _V]) -> Mapping[_K, _V]:
    """Return a read-only ``MappingProxyType`` view of ``mapping``."""
    if isinstance(mapping, MappingProxyType):
        return mapping
    return MappingProxyType(dict(mapping))


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """Orthogonal capability flags advertised by an :class:`ExecutionBackend`.

    Attributes:
        supports_retry: Backend honors node ``RetryPolicy`` declarations.
        supports_timeout: Backend honors per-attempt ``timeout_s`` declarations.
        event_sourced: Host replays the evaluator from an event log (mutually
            exclusive with :class:`Checkpointer`).
        blocking_wait: ``wait_signal`` suspends in place until a signal arrives
            instead of returning :class:`SignalPaused`.
        cross_process: Nodes execute across a process boundary, triggering
            ``validate_portable()`` before execution.
    """

    supports_retry: bool = False
    supports_timeout: bool = False
    event_sourced: bool = False
    blocking_wait: bool = False
    cross_process: bool = False


@runtime_checkable
class WorkerHook(Protocol):
    """Context-manager hook invoked inside workers around node execution."""

    def __call__(
        self,
        spec: NodeSpec,
        ctx: FlowContext,
        headers: Mapping[str, str],
    ) -> AbstractContextManager[None]:
        """Return a context manager wrapping execution of ``spec``."""


@dataclass(frozen=True, slots=True)
class WorkerEnv:
    """Immutable worker-side environment carrying local resources and hooks.

    Attributes:
        resources: Read-only mapping of worker-local resources.
        hooks: Immutable tuple of worker hooks applied around node execution.
    """

    resources: Mapping[str, Any] = _EMPTY_MAPPING
    hooks: tuple[WorkerHook, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "resources", _freeze_mapping(self.resources))
        object.__setattr__(self, "hooks", tuple(self.hooks))


StartedEmitter: TypeAlias = Callable[[int], Awaitable[None]]
RetryingEmitter: TypeAlias = Callable[[int, ErrorRecord, float], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class ExecutionHost:
    """Per-``NodeCall`` isolated host surface passed to ``ExecutionBackend.run_node``.

    Attributes:
        worker_env: Worker-side resources and hooks for in-process execution.
        on_started: Optional async callback invoked when an attempt begins.
        on_retrying: Optional async callback invoked before a retry backoff.
    """

    worker_env: WorkerEnv = field(default_factory=WorkerEnv)
    on_started: StartedEmitter | None = field(default=None, repr=False, compare=False)
    on_retrying: RetryingEmitter | None = field(default=None, repr=False, compare=False)

    async def emit_started(self, attempt: int) -> None:
        """Emit a ``NodeStarted`` notification for the 1-based ``attempt``."""
        if self.on_started is not None:
            await self.on_started(attempt)

    async def emit_retrying(
        self,
        attempt: int,
        error: ErrorRecord,
        delay_s: float,
    ) -> None:
        """Emit a ``NodeRetrying`` notification before sleeping ``delay_s``."""
        if self.on_retrying is not None:
            await self.on_retrying(attempt, error, delay_s)


@dataclass(frozen=True, slots=True)
class NodeCall:
    """Pure-data node invocation envelope passed through middleware to a backend.

    Attributes:
        run_id: Active workflow run identifier.
        flow_name: Logical workflow name.
        step_path: Canonical escaped step path of the node invocation.
        spec: Immutable :class:`NodeSpec` describing the target callable.
        args: Resolved positional arguments for the node call.
        kwargs: Read-only resolved keyword arguments for the node call.
        validate: Effective Pydantic validation flag for this call.
        timeout_s: Effective single-attempt timeout in seconds, or ``None``.
        retry: Effective :class:`RetryPolicy`, or ``None``.
        tags: Immutable tag set copied from the node specification.
        meta: Read-only node metadata mapping.
        metadata: Read-only run-level metadata mapping.
        headers: Read-only propagation headers (for example W3C ``traceparent``).
        is_replaying: Whether the backend is currently replaying history.
    """

    run_id: str
    flow_name: str
    step_path: str
    spec: NodeSpec
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = _EMPTY_MAPPING
    validate: bool = True
    timeout_s: float | None = None
    retry: RetryPolicy | None = None
    tags: frozenset[str] = frozenset()
    meta: Mapping[str, Any] = _EMPTY_MAPPING
    metadata: Mapping[str, Any] = _EMPTY_MAPPING
    headers: Mapping[str, str] = _EMPTY_STR_MAPPING
    is_replaying: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "kwargs", _freeze_mapping(self.kwargs))
        object.__setattr__(self, "meta", _freeze_mapping(self.meta))
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))
        object.__setattr__(self, "headers", _freeze_mapping(self.headers))


@dataclass(frozen=True, slots=True)
class NodeOutcome:
    """Lightweight control-plane outcome returned by ``ExecutionBackend.run_node``.

    Attributes:
        value: Local return value or opaque remote object handle.
        is_subflow: ``True`` when ``value`` represents a dynamically spawned
            subflow expression or descriptor.
        attempt: 1-based attempt number that produced this outcome.
        cached: ``True`` when short-circuited from a cache middleware.
    """

    value: Any
    is_subflow: bool = False
    attempt: int = 1
    cached: bool = False


@dataclass(frozen=True, slots=True)
class RunRecord:
    """Persistent record representing a workflow execution run.

    Attributes:
        run_id: Unique run identifier.
        topology_digest: Deterministic SHA-256 digest of the workflow topology.
        flow_name: Logical workflow name.
        flow_version: Optional user-supplied version tag for multi-version routing.
        status: Current :class:`FlowStatus` of the run.
        entry_args: Encoded positional entry arguments for replay/resume.
        entry_kwargs: Encoded keyword entry arguments for replay/resume.
        metadata: Run-level metadata dictionary.
        pending_tokens: Tuple of currently paused :class:`PauseToken` entries.
        error: Terminal :class:`ErrorRecord` when ``status`` is ``FAILED``.
        created_at_ns: Creation timestamp in nanoseconds.
        updated_at_ns: Last update timestamp in nanoseconds.
    """

    run_id: str
    topology_digest: str
    flow_name: str
    flow_version: str | None = None
    status: FlowStatus = FlowStatus.PENDING
    entry_args: tuple[Any, ...] = ()
    entry_kwargs: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    pending_tokens: tuple[PauseToken, ...] = ()
    error: ErrorRecord | None = None
    created_at_ns: int = 0
    updated_at_ns: int = 0


@dataclass(frozen=True, slots=True)
class StepRecord:
    """Persistent record for a single deterministic ``step_path`` within a run.

    Attributes:
        run_id: Owning workflow run identifier.
        step_path: Canonical escaped step path.
        node_id: Executing :attr:`NodeSpec.id` for leaf nodes, or ``None`` for
            control-flow checkpoints (such as ``$route``, ``wait``, ``$flow_result``).
        status: Recorded :class:`NodeStatus`.
        payload: Codec-encoded JSON-safe output payload.
        error: Recorded :class:`ErrorRecord` when failed or cancelled with error.
        subflow: Optional :class:`ExprDescriptor` persisted atomically with the
            spawning step.
        token: Optional :class:`PauseToken` persisted when ``status`` is ``PAUSED``.
        attempt: 1-based attempt number recorded for this step.
    """

    run_id: str
    step_path: str
    node_id: str | None = None
    status: NodeStatus = NodeStatus.COMPLETED
    payload: Any = None
    error: ErrorRecord | None = None
    subflow: ExprDescriptor | None = None
    token: PauseToken | None = None
    attempt: int = 1
