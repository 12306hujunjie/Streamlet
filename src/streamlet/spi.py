"""Two-tier Service Provider Interface (SPI) protocols and pure-stdlib DTOs."""

from __future__ import annotations

import inspect
import threading
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import (
    Any,
    Final,
    Generic,
    Literal,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,
    runtime_checkable,
)

from streamlet.compiler import CompiledFlow
from streamlet.context import FlowContext, NodeContext, use_flow_context
from streamlet.exceptions import StreamletError, SyncAwaitableError
from streamlet.ir import (
    EMPTY_MAPPING,
    ExtExpr,
    NodeSpec,
    RetryPolicy,
    freeze_mapping,
    resolve_callable_ref,
)

__all__ = [
    "ComposableFlowRunner",
    "ErrorRecord",
    "EvalChildFn",
    "Event",
    "Executor",
    "ExtensionContext",
    "ExtensionHandler",
    "FlowCompiler",
    "FlowContext",
    "FlowFinished",
    "FlowRunner",
    "FlowStarted",
    "FlowStatus",
    "Middleware",
    "MiddlewareStage",
    "NextCall",
    "NodeCall",
    "NodeContext",
    "NodeFinished",
    "NodeRetrying",
    "NodeSkipped",
    "NodeStarted",
    "NodeStatus",
    "Observer",
    "Plugin",
    "Result",
    "RuntimeBuilder",
    "RuntimeComponents",
    "ValueHandle",
    "ValueResolver",
    "is_value_handle",
    "resolve_callable_ref",
    "run_node_callable",
    "run_node_callable_sync",
]

_T_co = TypeVar("_T_co", covariant=True)
_U = TypeVar("_U")
TargetT_co = TypeVar("TargetT_co", covariant=True)
MiddlewareStage: TypeAlias = Literal["outer", "attempt"]
_TRANSIENT_CALL_FIELDS: Final[frozenset[str]] = frozenset(
    {"cancel_event", "deadline_mono", "flow_deadline_mono", "emit"}
)


def _freeze_attrs(obj: Any, *attr_names: str) -> None:
    for attr_name in attr_names:
        object.__setattr__(obj, attr_name, freeze_mapping(getattr(obj, attr_name)))


def _exception_qualname(exc_type: type[BaseException]) -> str:
    return f"{exc_type.__module__}.{exc_type.__qualname__}"


def _exception_match_candidates(exc_type: type[BaseException]) -> tuple[str, ...]:
    qualified = _exception_qualname(exc_type)
    if exc_type.__module__ == "builtins":
        return (qualified, exc_type.__qualname__)
    return (qualified,)


class FlowStatus(str, Enum):
    """Lifecycle status of a workflow execution."""

    RUNNING = "running"
    COMPLETED = "completed"
    SUSPENDED = "suspended"
    FAILED = "failed"
    CANCELLED = "cancelled"


class NodeStatus(str, Enum):
    """Lifecycle status of an individual workflow node."""

    RUNNING = "running"
    RETRYING = "retrying"
    COMPLETED = "completed"
    SUSPENDED = "suspended"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


def _extract_cause(exc: BaseException) -> BaseException | None:
    cause = exc.__cause__
    if cause is None:
        cause = getattr(exc, "last_exception", None)
    if cause is None and not exc.__suppress_context__:
        cause = exc.__context__
    return cause if isinstance(cause, BaseException) else None


@dataclass(frozen=True, slots=True)
class ErrorRecord:
    """Immutable, serializable error snapshot shared across local and remote runs."""

    type_name: str
    type_mro: tuple[str, ...]
    message: str
    retryable: bool = False
    cause: ErrorRecord | None = None

    def matches(self, *exc_types: type[BaseException]) -> bool:
        """Return ``True`` if this error's class or MRO matches any ``exc_types``."""
        if not exc_types:
            return False
        recorded = frozenset((self.type_name, *self.type_mro))
        return any(
            candidate in recorded
            for exc_type in exc_types
            for candidate in _exception_match_candidates(exc_type)
        )

    @classmethod
    def from_exception(
        cls,
        exc: BaseException,
        *,
        retryable: bool | None = None,
        _seen: frozenset[int] = frozenset(),
    ) -> ErrorRecord:
        """Capture a live exception and its cause chain into an :class:`ErrorRecord`."""
        exc_type = type(exc)
        mro = tuple(
            _exception_qualname(base)
            for base in exc_type.__mro__
            if issubclass(base, BaseException)
        )
        attr_retryable = getattr(exc, "retryable", None)
        if retryable is None:
            resolved_retryable = (
                isinstance(exc, Exception)
                if attr_retryable is None
                else bool(attr_retryable)
            )
        else:
            resolved_retryable = retryable
        next_seen = _seen | {id(exc)}
        raw_cause = _extract_cause(exc)
        cause_record = (
            cls.from_exception(raw_cause, _seen=next_seen)
            if raw_cause is not None and id(raw_cause) not in next_seen
            else None
        )
        return cls(
            type_name=_exception_qualname(exc_type),
            type_mro=mro,
            message=str(exc),
            retryable=resolved_retryable,
            cause=cause_record,
        )


@dataclass(frozen=True, slots=True)
class Result(Generic[_T_co]):
    """Immutable success-or-failure outcome produced by ``safe()``."""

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
        """Return ``value`` on success or raise :class:`StreamletError` on failure."""
        if self.error is not None:
            msg = self.error.message
            detail = f"{self.error.type_name}: {msg}" if msg else self.error.type_name
            raise StreamletError(detail, retryable=self.error.retryable)
        return cast(_T_co, self.value)

    @classmethod
    def success(cls, value: _U) -> Result[_U]:
        """Construct a successful :class:`Result`."""
        return Result(ok=True, value=value, error=None)

    @classmethod
    def failure(cls, error: ErrorRecord) -> Result[Any]:
        """Construct a failed :class:`Result`."""
        return Result(ok=False, value=None, error=error)


@dataclass(frozen=True, slots=True)
class _EventBase:
    run_id: str
    timestamp_ns: int


@dataclass(frozen=True, slots=True)
class FlowStarted(_EventBase):
    """Emitted once when a workflow run begins."""

    flow_name: str
    topology_digest: str


@dataclass(frozen=True, slots=True)
class FlowFinished(_EventBase):
    """Emitted once when a workflow run completes, suspends, fails, or is cancelled."""

    status: FlowStatus
    duration_ns: int = 0
    error: ErrorRecord | None = None


@dataclass(frozen=True, slots=True)
class _NodeEventBase(_EventBase):
    step_path: str
    node_id: str
    node_name: str


@dataclass(frozen=True, slots=True)
class NodeStarted(_NodeEventBase):
    """Emitted when a leaf node invocation begins."""

    attempt: int = 1
    tags: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class NodeRetrying(_NodeEventBase):
    """Emitted before sleeping for a retry attempt."""

    attempt: int
    error: ErrorRecord
    delay_s: float


@dataclass(frozen=True, slots=True)
class NodeFinished(_NodeEventBase):
    """Emitted when a leaf node finishes, suspends, fails, or is cancelled."""

    status: NodeStatus
    attempt: int = 1
    duration_ns: int = 0
    error: ErrorRecord | None = None
    tags: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class NodeSkipped(_NodeEventBase):
    """Emitted for leaf nodes on unselected ``Route`` or unentered ``Catch`` paths."""

    tags: frozenset[str] = frozenset()


Event: TypeAlias = (
    FlowStarted | FlowFinished | NodeStarted | NodeRetrying | NodeFinished | NodeSkipped
)


def _reconstruct_node_call(state: dict[str, Any]) -> NodeCall:
    return NodeCall(**state)


@dataclass(frozen=True, slots=True)
class NodeCall:
    """Immutable, pickle-safe leaf node invocation envelope."""

    run_id: str
    flow_name: str
    step_path: str
    spec: NodeSpec
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = EMPTY_MAPPING
    attempt: int = 1
    timeout_s: float | None = None
    retry: RetryPolicy | None = None
    metadata: Mapping[str, Any] = EMPTY_MAPPING
    resources: Mapping[str, Any] = EMPTY_MAPPING
    topology_digest: str = ""
    cancel_event: threading.Event | None = None
    deadline_mono: float | None = None
    flow_deadline_mono: float | None = None
    emit: Callable[[Event], Awaitable[None]] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "kwargs", freeze_mapping(self.kwargs, recursive=False))
        object.__setattr__(
            self, "resources", freeze_mapping(self.resources, recursive=False)
        )
        _freeze_attrs(self, "metadata")

    def __reduce__(self) -> tuple[Any, ...]:
        state = {
            call_field.name: getattr(self, call_field.name)
            for call_field in fields(self)
            if call_field.name not in _TRANSIENT_CALL_FIELDS
        }
        return (_reconstruct_node_call, (state,))


NextCall: TypeAlias = Callable[[NodeCall], Awaitable[Any]]


class EvalChildFn(Protocol):
    """Async callback evaluating a child expression of an :class:`ExtExpr`."""

    async def __call__(self, index: int, pipe_override: Any = ...) -> Any:
        """Evaluate child ``index`` with optional ``pipe_override``."""


@dataclass(frozen=True, slots=True)
class ExtensionContext:
    """Context supplied to an :class:`ExtensionHandler` for an :class:`ExtExpr`."""

    expr: ExtExpr
    step_path: str
    run_id: str
    flow_name: str
    pipe: Any
    has_pipe: bool
    entry_args: tuple[Any, ...]
    entry_kwargs: Mapping[str, Any]
    metadata: Mapping[str, Any]
    resources: Mapping[str, Any]
    eval_child: EvalChildFn = field(repr=False, compare=False)
    topology_digest: str = ""
    flow_deadline_mono: float | None = None
    emit: Callable[[Event], Awaitable[None]] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "entry_kwargs", freeze_mapping(self.entry_kwargs, recursive=False)
        )
        object.__setattr__(
            self, "resources", freeze_mapping(self.resources, recursive=False)
        )
        _freeze_attrs(self, "metadata")


@runtime_checkable
class FlowRunner(Protocol):
    """Tier-1 SPI: Execute an entire compiled workflow IR."""

    async def arun(
        self,
        compiled: CompiledFlow,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] = EMPTY_MAPPING,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] = EMPTY_MAPPING,
        flow_timeout: float | None = None,
    ) -> Any:
        """Execute ``compiled`` asynchronously and return its final value."""


@runtime_checkable
class FlowCompiler(Protocol[TargetT_co]):
    """Tier-1 SPI: Translate a compiled workflow IR into an external artifact."""

    def compile(self, compiled: CompiledFlow) -> TargetT_co:
        """Compile ``compiled`` into the target representation."""


@runtime_checkable
class Executor(Protocol):
    """Tier-2 SPI: Execute leaf node invocations matched by capability ``tags``."""

    @property
    def tags(self) -> frozenset[str]:
        """Capability tags advertised by this executor."""

    async def execute(self, call: NodeCall) -> Any:
        """Execute a single leaf task attempt."""


@runtime_checkable
class ValueHandle(Protocol):
    """Marker protocol for unmaterialized remote/stored value handles."""

    __streamlet_handle__: bool


def is_value_handle(value: Any) -> bool:
    """Return ``True`` when ``value`` is an unmaterialized :class:`ValueHandle`."""
    return getattr(value, "__streamlet_handle__", False) is True


@runtime_checkable
class ValueResolver(Protocol):
    """Tier-2 SPI: Materialize opaque remote handles at control boundaries."""

    async def resolve(self, value: Any) -> Any:
        """Materialize ``value`` into a local Python value when required."""


@runtime_checkable
class Middleware(Protocol):
    """Tier-2 SPI: Onion-style interceptor wrapping leaf node execution."""

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Intercept ``call`` and delegate downstream via ``call_next``."""


@runtime_checkable
class Observer(Protocol):
    """Tier-2 SPI: Lifecycle event observer (sync or async, exception-isolated)."""

    def __call__(self, event: Event) -> Awaitable[None] | None:
        """Consume a lifecycle :data:`Event`."""


@runtime_checkable
class ExtensionHandler(Protocol):
    """Tier-2 SPI: Evaluates custom :class:`ExtExpr` nodes inside the interpreter."""

    async def __call__(self, ctx: ExtensionContext) -> Any:
        """Evaluate the extension expression described by ``ctx``."""


@dataclass(frozen=True, slots=True)
class RuntimeComponents:
    """Frozen Tier-2 runtime components exposed to composable Tier-1 runners."""

    default_executor: Executor
    executors: tuple[tuple[Executor, frozenset[str]], ...] = ()
    middlewares: tuple[Middleware, ...] = ()
    observers: tuple[Observer, ...] = ()
    resources: Mapping[str, Any] = EMPTY_MAPPING
    extensions: Mapping[str, ExtensionHandler] = EMPTY_MAPPING
    resolver: ValueResolver | None = None
    concurrency: int | None = None
    strict_tags: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "resources", freeze_mapping(self.resources, recursive=False)
        )
        _freeze_attrs(self, "extensions")


@runtime_checkable
class ComposableFlowRunner(FlowRunner, Protocol):
    """Optional Tier-1 SPI for runners that compose with Tier-2 RuntimeComponents."""

    def with_components(self, components: RuntimeComponents) -> FlowRunner:
        """Return a runner bound to the assembled Tier-2 ``components``."""


@runtime_checkable
class RuntimeBuilder(Protocol):
    """Mutable configuration builder passed once to :meth:`Plugin.configure`."""

    def set_runner(self, runner: FlowRunner) -> None:
        """Configure a Tier-1 whole-flow :class:`FlowRunner`."""

    def set_default_executor(self, executor: Executor) -> None:
        """Replace the fallback :class:`Executor`."""

    def add_executor(
        self, executor: Executor, tags: Iterable[str] | str | None = None
    ) -> None:
        """Register a tag-routed :class:`Executor`."""

    def set_resolver(self, resolver: ValueResolver) -> None:
        """Configure a :class:`ValueResolver`."""

    def add_middleware(
        self, middleware: Middleware, *, stage: MiddlewareStage = "outer"
    ) -> None:
        """Append a :class:`Middleware` to the ``outer`` or ``attempt`` stage."""

    def add_observer(self, observer: Observer) -> None:
        """Append a lifecycle :class:`Observer`."""

    def add_resource(self, key: str, value: Any) -> None:
        """Register a read-only resource for ``current_flow().resource()``."""

    def add_extension(self, kind: str, handler: ExtensionHandler) -> None:
        """Register an :class:`ExtensionHandler` for ``ExtExpr(kind=...)``."""


@runtime_checkable
class Plugin(Protocol):
    """Immutable configuration plugin executed once during ``Runtime`` init."""

    def configure(self, builder: RuntimeBuilder) -> None:
        """Register executors, middlewares, observers, resources, or a runner."""


def _build_flow_context(call: NodeCall) -> FlowContext:
    cancel_event = call.cancel_event
    deadline_mono = call.deadline_mono
    if deadline_mono is None and call.timeout_s is not None:
        deadline_mono = time.monotonic() + call.timeout_s

    def _remaining_timeout() -> float | None:
        if deadline_mono is None:
            return None
        return max(0.0, deadline_mono - time.monotonic())

    def _is_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    node_context = NodeContext(
        path=call.step_path,
        attempt=call.attempt,
        _remaining_timeout=_remaining_timeout,
        _is_cancelled=_is_cancelled,
    )
    return FlowContext(
        run_id=call.run_id,
        name=call.flow_name,
        node=node_context,
        metadata=call.metadata,
        _resources=call.resources,
    )


def _check_sync_result(spec: NodeSpec, raw: Any) -> Any:
    if inspect.isawaitable(raw):
        if inspect.iscoroutine(raw):
            raw.close()
        raise SyncAwaitableError(
            f"Sync node {spec.id!r} returned awaitable ({type(raw).__name__!r})",
            node_name=spec.name,
        )
    return raw


def run_node_callable_sync(call: NodeCall) -> Any:
    """Invoke a synchronous ``NodeCall`` with :func:`current_flow` mounted."""
    if call.spec.is_async:
        raise TypeError(f"Async node {call.spec.id!r} cannot run via sync helper")
    with use_flow_context(_build_flow_context(call)):
        return _check_sync_result(call.spec, call.spec.fn(*call.args, **call.kwargs))


async def run_node_callable(call: NodeCall) -> Any:
    """Invoke a sync or async ``NodeCall`` with :func:`current_flow` mounted."""
    with use_flow_context(_build_flow_context(call)):
        if call.spec.is_async:
            return await call.spec.fn(*call.args, **call.kwargs)
        return _check_sync_result(call.spec, call.spec.fn(*call.args, **call.kwargs))
