"""Five orthogonal Service Provider Interface (SPI) protocols plus ``Codec``.

This L1 submodule defines :class:`ExecutionBackend`, :class:`Checkpointer`,
:class:`Codec`, :class:`Middleware`, :class:`EventSink`,
:class:`WorkerEnvBuilder`, :class:`RuntimeConfigBuilder`, and :class:`Plugin`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import Any, Protocol, TypeAlias, TypeVar, runtime_checkable

from streamlet.ast import Expr, ExprDescriptor, NodeSpec
from streamlet.exceptions import PauseToken
from streamlet.spi._events import Event
from streamlet.spi._records import (
    BackendCapabilities,
    ExecutionHost,
    NodeCall,
    NodeOutcome,
    RunRecord,
    StepRecord,
    WorkerHook,
)
from streamlet.spi._types import ErrorRecord, FlowStatus, SignalRequest, SignalResult

__all__ = [
    "Checkpointer",
    "Codec",
    "EventSink",
    "ExecutionBackend",
    "Middleware",
    "NextFn",
    "Plugin",
    "RuntimeConfigBuilder",
    "WorkerEnvBuilder",
]

_T = TypeVar("_T")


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
