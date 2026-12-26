"""Service Provider Interfaces (SPI) and pure-stdlib DTOs for Streamlet v3.

This L1 microkernel module defines the five orthogonal extension protocols
(:class:`ExecutionBackend`, :class:`Checkpointer`, :class:`Middleware`,
:class:`EventSink`, :class:`Plugin`), the :class:`Codec` and
:class:`WorkerHook` protocols, lifecycle status enums, execution and
persistence DTOs, and the eight frozen lifecycle event types.

All types in this module depend strictly on the Python standard library and
L0/L1 modules (:mod:`streamlet.exceptions`, :mod:`streamlet.context`,
:mod:`streamlet.ast`).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import (
    Any,
    Final,
    Generic,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,
    runtime_checkable,
)

from streamlet.ast import Expr, ExprDescriptor, NodeSpec, RetryPolicy
from streamlet.context import FlowContext
from streamlet.exceptions import PauseToken, RunAlreadyExistsError, StreamletError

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

_T = TypeVar("_T")
_T_co = TypeVar("_T_co", covariant=True)
_U = TypeVar("_U")
_K = TypeVar("_K")
_V = TypeVar("_V")

_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})
_EMPTY_STR_MAPPING: Mapping[str, str] = MappingProxyType({})


def _freeze_mapping(mapping: Mapping[_K, _V]) -> Mapping[_K, _V]:
    """Return a read-only ``MappingProxyType`` view of ``mapping``."""
    if isinstance(mapping, MappingProxyType):
        return mapping
    return MappingProxyType(dict(mapping))


def _exc_qualified_name(exc_type: type[BaseException]) -> str:
    """Return the fully qualified class name for an exception type."""
    return f"{exc_type.__module__}.{exc_type.__qualname__}"


def _exc_match_candidates(exc_type: type[BaseException]) -> tuple[str, ...]:
    """Return canonical names matched against ``ErrorRecord.type_name``/``type_mro``."""
    qualified = _exc_qualified_name(exc_type)
    if exc_type.__module__ == "builtins":
        return (qualified, exc_type.__qualname__)
    return (qualified,)


class FlowStatus(str, Enum):
    """Lifecycle states of a workflow run."""

    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class NodeStatus(str, Enum):
    """Lifecycle states of an individual node or wait step."""

    QUEUED = "queued"
    RUNNING = "running"
    RETRYING = "retrying"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"
    PAUSED = "paused"


class UnsetType(Enum):
    """Singleton sentinel enum representing an omitted value."""

    UNSET = "UNSET"

    def __repr__(self) -> str:
        return "UNSET"


UNSET: Final[UnsetType] = UnsetType.UNSET


@dataclass(frozen=True, slots=True)
class ErrorRecord:
    """Immutable, serializable error representation shared across boundaries.

    Used uniformly for ``Catch`` error injection, :class:`Result` failures,
    persisted :class:`RunRecord` / :class:`StepRecord` failures, and retry/event
    notifications across local and distributed backends.

    Attributes:
        type_name: Fully qualified name of the raised exception class.
        type_mro: Tuple of fully qualified exception base class names in MRO order.
        message: Stringified exception message.
        retryable: Whether the error is eligible for retry by default.
        cause: Optional chained causal :class:`ErrorRecord`.
    """

    type_name: str
    type_mro: tuple[str, ...]
    message: str
    retryable: bool = False
    cause: ErrorRecord | None = None

    def matches(self, *exc_types: type[BaseException]) -> bool:
        """Return ``True`` if this record matches any of ``exc_types``.

        Matches against both ``type_name`` and ``type_mro`` so subclass and
        superclass checks behave identically across local and remote runs.

        Args:
            *exc_types: Exception classes to match against.

        Returns:
            ``True`` when at least one class in ``exc_types`` matches this
            error's recorded class or MRO; otherwise ``False``.
        """
        if not exc_types:
            return False
        recorded = frozenset((self.type_name, *self.type_mro))
        return any(
            candidate in recorded
            for exc_type in exc_types
            for candidate in _exc_match_candidates(exc_type)
        )

    @classmethod
    def from_exception(
        cls,
        exc: BaseException,
        *,
        retryable: bool | None = None,
    ) -> ErrorRecord:
        """Construct an immutable :class:`ErrorRecord` from a live exception.

        Args:
            exc: Raised exception instance.
            retryable: Explicit override for retryability. When omitted, reads
                ``exc.retryable`` if present, otherwise defaults to ``True`` for
                ``Exception`` instances and ``False`` for non-``Exception``
                ``BaseException`` subclasses.

        Returns:
            A frozen :class:`ErrorRecord` capturing the MRO and cause chain.
        """
        return cls._from_exception(exc, retryable=retryable, seen=frozenset())

    @classmethod
    def _from_exception(
        cls,
        exc: BaseException,
        *,
        retryable: bool | None,
        seen: frozenset[int],
    ) -> ErrorRecord:
        exc_type = type(exc)
        mro = tuple(
            _exc_qualified_name(base)
            for base in exc_type.__mro__
            if issubclass(base, BaseException)
        )
        if retryable is None:
            attr = getattr(exc, "retryable", None)
            resolved_retryable = (
                bool(attr) if attr is not None else isinstance(exc, Exception)
            )
        else:
            resolved_retryable = retryable

        next_seen = seen | {id(exc)}
        raw_cause = (
            exc.__cause__
            if exc.__cause__ is not None
            else (None if exc.__suppress_context__ else exc.__context__)
        )
        cause_record = (
            cls._from_exception(raw_cause, retryable=None, seen=next_seen)
            if raw_cause is not None and id(raw_cause) not in next_seen
            else None
        )
        return cls(
            type_name=_exc_qualified_name(exc_type),
            type_mro=mro,
            message=str(exc),
            retryable=resolved_retryable,
            cause=cause_record,
        )


@dataclass(frozen=True, slots=True)
class Result(Generic[_T_co]):
    """Immutable success-or-failure outcome produced by ``safe()`` nodes.

    Attributes:
        ok: ``True`` when the wrapped expression succeeded.
        value: Output value when ``ok`` is ``True``; ``None`` on failure.
        error: :class:`ErrorRecord` when ``ok`` is ``False``; ``None`` on success.
    """

    ok: bool
    value: _T_co | None = None
    error: ErrorRecord | None = None

    def __post_init__(self) -> None:
        if self.ok and self.error is not None:
            raise ValueError("Successful Result cannot carry an error")
        if not self.ok and self.error is None:
            raise ValueError("Failed Result must carry an ErrorRecord")
        if not self.ok and self.value is not None:
            raise ValueError("Failed Result cannot carry a value")

    def unwrap(self) -> _T_co:
        """Return the contained value on success or raise :class:`StreamletError`.

        Returns:
            The contained ``value`` when ``ok`` is ``True``.

        Raises:
            StreamletError: When ``ok`` is ``False``, preserving ``retryable``.
        """
        if self.error is not None:
            detail = (
                f"{self.error.type_name}: {self.error.message}"
                if self.error.message
                else self.error.type_name
            )
            raise StreamletError(detail, retryable=self.error.retryable)
        return cast(_T_co, self.value)

    @classmethod
    def success(cls, value: _U) -> Result[_U]:
        """Construct a successful :class:`Result` wrapping ``value``."""
        return Result(ok=True, value=value, error=None)

    @classmethod
    def failure(cls, error: ErrorRecord) -> Result[Any]:
        """Construct a failed :class:`Result` wrapping ``error``."""
        return Result(ok=False, value=None, error=error)


@dataclass(frozen=True, slots=True)
class SignalRequest:
    """Parameters passed to :meth:`ExecutionBackend.wait_signal`.

    Attributes:
        run_id: Active workflow run identifier.
        step_path: Canonical escaped step path of the ``Wait`` node.
        key: Logical signal key declared by the ``Wait`` node.
        schema: Optional schema type used by the backend to validate signals.
        timeout_s: Optional relative timeout declared by the ``Wait`` node.
        deadline_ns: Optional absolute timeout deadline in nanoseconds.
        signal: Supplied signal payload on resume, or :data:`UNSET` when absent.
    """

    run_id: str
    step_path: str
    key: str
    schema: Any = None
    timeout_s: float | None = None
    deadline_ns: int | None = None
    signal: Any = UNSET


@dataclass(frozen=True, slots=True)
class SignalValue:
    """Validated signal payload returned by :meth:`ExecutionBackend.wait_signal`."""

    value: Any


@dataclass(frozen=True, slots=True)
class SignalPaused:
    """Non-destructive pause result returned by :meth:`ExecutionBackend.wait_signal`."""

    token: PauseToken


SignalResult: TypeAlias = SignalValue | SignalPaused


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


@dataclass(frozen=True, slots=True)
class FlowStarted:
    """Lifecycle event emitted when a workflow run begins."""

    run_id: str
    timestamp_ns: int
    flow_name: str
    topology_digest: str
    step_path: str = ""
    flow_version: str | None = None


@dataclass(frozen=True, slots=True)
class FlowPaused:
    """Lifecycle event emitted when a workflow run suspends at pending wait points."""

    run_id: str
    timestamp_ns: int
    tokens: tuple[PauseToken, ...]
    step_path: str = ""


@dataclass(frozen=True, slots=True)
class FlowResumed:
    """Lifecycle event emitted when a paused workflow run resumes."""

    run_id: str
    timestamp_ns: int
    signal_keys: tuple[str, ...] = ()
    step_path: str = ""


@dataclass(frozen=True, slots=True)
class FlowFinished:
    """Lifecycle event emitted when a workflow run reaches a terminal status."""

    run_id: str
    timestamp_ns: int
    status: FlowStatus
    error: ErrorRecord | None = None
    duration_ns: int = 0
    step_path: str = ""


@dataclass(frozen=True, slots=True)
class NodeQueued:
    """Lifecycle event emitted when a ``NodeCall`` enters the middleware chain."""

    run_id: str
    timestamp_ns: int
    step_path: str
    node_id: str
    node_name: str


@dataclass(frozen=True, slots=True)
class NodeStarted:
    """Lifecycle event emitted when an execution backend starts a node attempt."""

    run_id: str
    timestamp_ns: int
    step_path: str
    node_id: str
    node_name: str
    attempt: int = 1


@dataclass(frozen=True, slots=True)
class NodeRetrying:
    """Lifecycle event emitted before a backend backs off for another attempt."""

    run_id: str
    timestamp_ns: int
    step_path: str
    node_id: str
    node_name: str
    attempt: int
    error: ErrorRecord
    delay_s: float


@dataclass(frozen=True, slots=True)
class NodeFinished:
    """Lifecycle event emitted when a node or wait step completes a transition."""

    run_id: str
    timestamp_ns: int
    step_path: str
    status: NodeStatus
    node_id: str | None = None
    node_name: str | None = None
    attempt: int = 1
    cached: bool = False
    error: ErrorRecord | None = None
    duration_ns: int = 0


Event: TypeAlias = (
    FlowStarted
    | FlowPaused
    | FlowResumed
    | FlowFinished
    | NodeQueued
    | NodeStarted
    | NodeRetrying
    | NodeFinished
)


@runtime_checkable
class ExecutionBackend(Protocol):
    """SPI 1: Execution backend delegating all non-pure runtime operations."""

    @property
    def capabilities(self) -> BackendCapabilities:
        """Declare orthogonal backend capabilities checked before execution."""

    async def run_node(
        self,
        call: NodeCall,
        host: ExecutionHost,
    ) -> NodeOutcome:
        """Execute a single leaf node invocation using per-call ``host``."""

    async def run_parallel(
        self,
        branches: Sequence[Callable[[], Awaitable[_T]]],
        *,
        concurrency: int | None = None,
    ) -> list[_T]:
        """Execute independent branches concurrently with fail-fast on errors."""

    async def resolve(self, value: Any) -> Any:
        """Materialize a lazy remote handle into a local Python value."""

    async def wait_signal(self, req: SignalRequest) -> SignalResult:
        """Validate a provided signal or return a non-destructive pause token."""

    async def shield(self, fn: Callable[[], Awaitable[_T]]) -> _T:
        """Run ``fn`` shielded from cancellation for final status persistence."""

    def now_ns(self) -> int:
        """Return a monotonic or deterministic timestamp in nanoseconds."""

    def new_run_id(self) -> str:
        """Allocate a fresh unique workflow run identifier."""

    def is_replaying(self) -> bool:
        """Return ``True`` when executing under event-sourced replay."""


@runtime_checkable
class Checkpointer(Protocol):
    """SPI 2: Persistent storage for JSON-safe ``RunRecord`` and ``StepRecord``."""

    async def save_run(self, record: RunRecord) -> None:
        """Persist a new ``RunRecord``, raising ``RunAlreadyExistsError`` on clash."""

    async def load_run(self, run_id: str) -> RunRecord | None:
        """Load the stored ``RunRecord`` for ``run_id``, or ``None`` if absent."""

    async def update_run_status(
        self,
        run_id: str,
        status: FlowStatus,
        *,
        pending_tokens: tuple[PauseToken, ...] = (),
        error: ErrorRecord | None = None,
    ) -> None:
        """Update status, active pause tokens, and terminal error for ``run_id``."""

    async def save_step(self, record: StepRecord) -> None:
        """Persist or overwrite a ``StepRecord`` at ``record.step_path``."""

    async def load_steps(self, run_id: str) -> dict[str, StepRecord]:
        """Load all persisted ``StepRecord`` entries for ``run_id``."""


@runtime_checkable
class Codec(Protocol):
    """Whitelist serializer for checkpoint envelopes and dynamic subflow descriptors."""

    def bind_scope(
        self,
        schemas: Iterable[Any],
        nodes: Mapping[str, NodeSpec],
    ) -> Codec:
        """Return a scoped codec view permitting ``schemas`` and ``nodes``."""

    def encode(self, value: Any) -> Any:
        """Encode a runtime value into a JSON-safe envelope."""

    def decode(self, payload: Any) -> Any:
        """Decode a JSON-safe envelope back into a runtime value."""

    def encode_expr(self, expr: Expr) -> ExprDescriptor:
        """Encode a dynamically spawned AST expression into an ``ExprDescriptor``."""

    def decode_expr(self, descriptor: ExprDescriptor) -> Expr:
        """Reconstruct a dynamically spawned AST expression using the whitelist."""


NextFn: TypeAlias = Callable[[NodeCall], Awaitable[NodeOutcome]]


@runtime_checkable
class Middleware(Protocol):
    """SPI 3: Orchestration-side interceptor around ``ExecutionBackend.run_node``."""

    @property
    def replay_safe(self) -> bool:
        """Return ``True`` if safe to execute under event-sourced replay."""

    async def __call__(
        self,
        call: NodeCall,
        call_next: NextFn,
    ) -> NodeOutcome:
        """Intercept ``call`` and optionally delegate to ``call_next``."""


@runtime_checkable
class EventSink(Protocol):
    """SPI 4: Lifecycle observer receiving frozen :data:`Event` objects."""

    def __call__(self, event: Event) -> Awaitable[None] | None:
        """Consume a lifecycle event synchronously or asynchronously."""


@runtime_checkable
class WorkerEnvBuilder(Protocol):
    """Builder surface exposed to plugins configuring remote worker environments."""

    def add_resource(self, key: str, value: Any) -> None:
        """Register a worker-local resource under ``key``."""

    def add_worker_hook(self, hook: WorkerHook) -> None:
        """Append a worker hook executed around node invocations."""


@runtime_checkable
class RuntimeConfigBuilder(WorkerEnvBuilder, Protocol):
    """Builder surface exposed to :meth:`Plugin.configure` during ``Runtime`` setup."""

    def add_middleware(self, middleware: Middleware) -> None:
        """Append an orchestration middleware."""

    def add_sink(self, sink: EventSink) -> None:
        """Append a lifecycle event sink."""

    def set_codec(self, codec: Codec) -> None:
        """Configure the checkpoint and dynamic subflow codec."""


@runtime_checkable
class Plugin(Protocol):
    """SPI 5: Immutable configuration hook executed once during ``Runtime`` init."""

    def configure(self, builder: RuntimeConfigBuilder) -> None:
        """Register middlewares, sinks, resources, worker hooks, and codec."""
