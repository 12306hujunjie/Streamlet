"""Layer 4: Plugin protocols, execution context, outcomes, and serialization."""

from __future__ import annotations

import inspect
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractContextManager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, fields
from types import TracebackType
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

import cloudpickle

from streamlet import _helpers
from streamlet._helpers import EMPTY_MAPPING
from streamlet.compiler import CompiledFlow
from streamlet.exceptions import StreamletError, UnexpectedAwaitableError
from streamlet.steps import CustomStep, NodeSpec, RetryPolicy

_T_co = TypeVar("_T_co", covariant=True)
_U = TypeVar("_U")
_DefaultT = TypeVar("_DefaultT")

NextCall: TypeAlias = Callable[["NodeCall"], Awaitable[Any]]


# --- Four Core Plugin Protocols ---


@runtime_checkable
class FlowRunner(Protocol):
    """Execute an entire compiled workflow."""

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
class NodeExecutor(Protocol):
    """Execute leaf node invocations matched by capability ``tags``."""

    @property
    def tags(self) -> frozenset[str]:
        """Capability tags advertised by this executor."""

    async def execute(self, call: NodeCall) -> Any:
        """Execute a single leaf task attempt."""


@runtime_checkable
class Middleware(Protocol):
    """Layered interceptor wrapping leaf node execution."""

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Intercept ``call`` and delegate downstream via ``call_next``."""


@runtime_checkable
class ExtensionHandler(Protocol):
    """Evaluate custom :class:`~streamlet.steps.CustomStep` nodes inside a runner."""

    async def __call__(self, ctx: ExtensionContext) -> Any:
        """Evaluate the custom step described by ``ctx``."""


class _NoPipeType:
    __slots__ = ()

    def __repr__(self) -> str:
        return "NO_PIPE"

    def __reduce__(self) -> str:
        return "NO_PIPE"


NO_PIPE: Final[_NoPipeType] = _NoPipeType()


class ChildEvaluator(Protocol):
    """Protocol for ``ExtensionContext.eval_child`` child-flow evaluation callback."""

    async def __call__(self, index: int, pipe_override: Any = NO_PIPE) -> Any:
        """Evaluate child ``index`` with optional ``pipe_override``."""


# --- Execution Context ---


def current_context() -> FlowContext:
    """Return the active :class:`FlowContext` inside a running ``@node``."""
    ctx = _CURRENT_CONTEXT.get()
    if ctx is None:
        raise LookupError("current_context() may only be called inside a running @node")
    return ctx


def use_flow_context(ctx: FlowContext) -> AbstractContextManager[FlowContext]:
    """Mount ``ctx`` as the active :func:`current_context` for the enclosed block."""
    return _FlowContextScope(ctx)


@dataclass(frozen=True, slots=True)
class NodeContext:
    """Read-only per-attempt context for the currently executing node."""

    path: str
    attempt: int = 1
    last_error: ErrorRecord | None = None
    _remaining_timeout: Callable[[], float | None] | None = field(
        default=None, repr=False, compare=False
    )
    _is_cancelled: Callable[[], bool] | None = field(
        default=None, repr=False, compare=False
    )

    def remaining_timeout(self) -> float | None:
        """Return remaining seconds for this attempt, or ``None`` if unbounded."""
        if self._remaining_timeout is None:
            return None
        return self._remaining_timeout()

    def is_cancelled(self) -> bool:
        """Return ``True`` when cancellation or timeout has been signaled."""
        if self._is_cancelled is None:
            return False
        return self._is_cancelled()

    def __reduce__(self) -> tuple[Any, ...]:
        return (NodeContext, (self.path, self.attempt, self.last_error))


@dataclass(frozen=True, slots=True)
class FlowContext:
    """Read-only workflow execution context exposed by :func:`current_context`."""

    run_id: str
    name: str
    node: NodeContext
    metadata: Mapping[str, Any] = EMPTY_MAPPING
    _resources: Mapping[str, Any] = field(
        default=EMPTY_MAPPING, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _helpers.freeze_mapping(self.metadata))
        object.__setattr__(
            self,
            "_resources",
            _helpers.freeze_mapping(self._resources, recursive=False),
        )

    def resource(self, key: str) -> Any:
        """Look up a configured resource by ``key``, raising ``KeyError`` if absent."""
        return self._resources[key]


# --- Invocation Envelopes & Fault-Isolation Records ---


@dataclass(frozen=True, slots=True)
class NodeCall:
    """Immutable, serializable leaf node invocation envelope."""

    run_id: str
    flow_name: str
    step_path: str
    spec: NodeSpec
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = EMPTY_MAPPING
    attempt: int = 1
    timeout_seconds: float | None = None
    retry: RetryPolicy | None = None
    metadata: Mapping[str, Any] = EMPTY_MAPPING
    resources: Mapping[str, Any] = EMPTY_MAPPING
    structure_hash: str = ""
    cancel_event: threading.Event | None = None
    last_error: ErrorRecord | None = None
    _deadline_mono: float | None = field(default=None, repr=False, compare=False)
    _flow_deadline_mono: float | None = field(default=None, repr=False, compare=False)
    _flow_timeout_seconds: float | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", tuple(self.args))
        object.__setattr__(
            self, "kwargs", _helpers.freeze_mapping(self.kwargs, recursive=False)
        )
        object.__setattr__(self, "metadata", _helpers.freeze_mapping(self.metadata))
        object.__setattr__(
            self,
            "resources",
            _helpers.freeze_mapping(self.resources, recursive=False),
        )

    def remaining_timeout(self) -> float | None:
        """Return remaining seconds for this attempt, or ``None`` if unbounded."""
        return _compute_remaining_timeout(
            self._deadline_mono, self._flow_deadline_mono, self.timeout_seconds
        )

    def is_cancelled(self) -> bool:
        """Return ``True`` when cancellation or timeout has been signaled."""
        return self.cancel_event is not None and self.cancel_event.is_set()

    def __reduce__(self) -> tuple[Any, ...]:
        state = {
            call_field.name: getattr(self, call_field.name)
            for call_field in fields(self)
            if call_field.name not in _LOCAL_ONLY_CALL_FIELDS
        }
        return (_reconstruct_node_call, (state,))


@dataclass(frozen=True, slots=True)
class ExtensionContext:
    """Context supplied to an :class:`ExtensionHandler` for a :class:`CustomStep`."""

    step: CustomStep
    step_path: str
    run_id: str
    flow_name: str
    pipe: Any
    has_pipe: bool
    entry_args: tuple[Any, ...]
    entry_kwargs: Mapping[str, Any]
    metadata: Mapping[str, Any]
    resources: Mapping[str, Any]
    eval_child: ChildEvaluator = field(repr=False, compare=False)
    structure_hash: str = ""
    active_error: ErrorRecord | None = None
    _remaining_timeout: Callable[[], float | None] | None = field(
        default=None, repr=False, compare=False
    )
    _is_cancelled: Callable[[], bool] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "entry_args", tuple(self.entry_args))
        object.__setattr__(
            self,
            "entry_kwargs",
            _helpers.freeze_mapping(self.entry_kwargs, recursive=False),
        )
        object.__setattr__(self, "metadata", _helpers.freeze_mapping(self.metadata))
        object.__setattr__(
            self,
            "resources",
            _helpers.freeze_mapping(self.resources, recursive=False),
        )

    def remaining_timeout(self) -> float | None:
        """Return remaining workflow timeout in seconds, or ``None`` if unbounded."""
        if self._remaining_timeout is None:
            return None
        return self._remaining_timeout()

    def is_cancelled(self) -> bool:
        """Return ``True`` when an enclosing cancellation or timeout scope fired."""
        if self._is_cancelled is None:
            return False
        return self._is_cancelled()


@dataclass(frozen=True, slots=True)
class ErrorRecord:
    """Immutable, serializable error snapshot shared across local and remote runs."""

    type_name: str
    type_mro: tuple[str, ...]
    message: str
    retryable: bool = False
    cause: ErrorRecord | None = None
    node_name: str | None = None
    step_path: str | None = None
    sub_errors: tuple[ErrorRecord, ...] = ()

    def matches(self, *exc_types: type[BaseException]) -> bool:
        """Return ``True`` if this error's class, MRO, or all ``sub_errors`` match."""
        for exc_type in exc_types:
            if not (isinstance(exc_type, type) and issubclass(exc_type, BaseException)):
                raise TypeError(
                    "ErrorRecord.matches() expects BaseException subclasses, "
                    f"got {exc_type!r}"
                )
        if not exc_types:
            return False
        recorded = frozenset((self.type_name, *self.type_mro))
        if any(
            candidate in recorded
            for exc_type in exc_types
            for candidate in _exception_match_candidates(exc_type)
        ):
            return True
        return bool(self.sub_errors) and all(
            sub.matches(*exc_types) for sub in self.sub_errors
        )

    @classmethod
    def from_exception(
        cls,
        exc: BaseException,
        *,
        retryable: bool | None = None,
    ) -> ErrorRecord:
        """Capture a live exception and its cause chain into an :class:`ErrorRecord`."""
        return _error_record_from_exception(
            cls, exc, retryable=retryable, seen=frozenset()
        )


@dataclass(frozen=True, slots=True)
class Result(Generic[_T_co]):
    """Immutable success-or-failure outcome produced by ``safe()``."""

    ok: bool
    value: _T_co | None = None
    error: ErrorRecord | None = None

    def __post_init__(self) -> None:
        _helpers.validate_bool("ok", self.ok)
        if self.error is not None and not isinstance(self.error, ErrorRecord):
            raise TypeError(
                "Result error must be ErrorRecord or None, "
                f"got {type(self.error).__name__}"
            )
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
            raise StreamletError(
                detail,
                node_name=self.error.node_name,
                step_path=self.error.step_path,
                retryable=self.error.retryable,
                context={"error": self.error},
            )
        return cast(_T_co, self.value)

    def unwrap_or(self, default: _DefaultT) -> _T_co | _DefaultT:
        """Return ``value`` on success or ``default`` on failure."""
        if not self.ok:
            return default
        return cast(_T_co, self.value)

    def unwrap_error(self) -> ErrorRecord:
        """Return ``error`` on failure or raise ``ValueError`` on success."""
        if self.error is None:
            raise ValueError("Cannot call unwrap_error() on a successful Result")
        return self.error

    @classmethod
    def success(cls, value: _U) -> Result[_U]:
        """Construct a successful :class:`Result`."""
        return Result(ok=True, value=value, error=None)

    @classmethod
    def failure(cls, error: ErrorRecord) -> Result[Any]:
        """Construct a failed :class:`Result`."""
        return Result(ok=False, value=None, error=error)


# --- Serialization & Node Execution Helpers ---


def dumps(obj: Any) -> bytes:
    """Serialize ``obj`` (including closures, lambdas, and ``@node`` specs)."""
    return cast(bytes, cloudpickle.dumps(obj))


def loads(data: bytes) -> Any:
    """Deserialize bytes produced by :func:`dumps`."""
    return cloudpickle.loads(data)


def run_node_callable_sync(call: NodeCall) -> Any:
    """Invoke a synchronous ``NodeCall`` with :func:`current_context` mounted."""
    if call.spec.is_async:
        raise TypeError(
            f"Async node {call.spec.name!r} cannot run via run_node_callable_sync(); "
            "use run_node_callable() instead"
        )
    with use_flow_context(_build_flow_context(call)):
        return _check_sync_result(
            call.spec, call.spec.fn(*call.args, **call.kwargs), step_path=call.step_path
        )


async def run_node_callable(call: NodeCall) -> Any:
    """Invoke a sync or async ``NodeCall`` with :func:`current_context` mounted."""
    with use_flow_context(_build_flow_context(call)):
        if call.spec.is_async:
            return await call.spec.fn(*call.args, **call.kwargs)
        return _check_sync_result(
            call.spec, call.spec.fn(*call.args, **call.kwargs), step_path=call.step_path
        )


# --- Private State, Formatting, and Serialization Helpers ---


_CURRENT_CONTEXT: ContextVar[FlowContext | None] = ContextVar(
    "streamlet_current_context", default=None
)


class _FlowContextScope(AbstractContextManager[FlowContext]):
    __slots__ = ("_ctx", "_token")

    def __init__(self, ctx: FlowContext) -> None:
        self._ctx = ctx
        self._token: Token[FlowContext | None] | None = None

    def __enter__(self) -> FlowContext:
        self._token = _CURRENT_CONTEXT.set(self._ctx)
        return self._ctx

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._token is not None:
            _CURRENT_CONTEXT.reset(self._token)
            self._token = None


_LOCAL_ONLY_CALL_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "resources",
        "cancel_event",
        "_deadline_mono",
        "_flow_deadline_mono",
        "_flow_timeout_seconds",
    }
)


def _full_exception_type_name(exc_type: type[BaseException]) -> str:
    return f"{exc_type.__module__}.{exc_type.__qualname__}"


def _exception_match_candidates(exc_type: type[BaseException]) -> tuple[str, ...]:
    qualified = _full_exception_type_name(exc_type)
    if exc_type.__module__ == "builtins":
        return (qualified, exc_type.__qualname__)
    return (qualified,)


def _extract_cause(exc: BaseException) -> BaseException | None:
    cause = exc.__cause__
    if cause is None:
        cause = getattr(exc, "last_exception", None)
    if cause is None and not exc.__suppress_context__:
        cause = exc.__context__
    if cause is None:
        sub_exceptions = _helpers.exception_group_children(exc)
        if sub_exceptions is not None:
            cause = sub_exceptions[0]
    return cause if isinstance(cause, BaseException) else None


def _format_exception_message(exc: BaseException) -> str:
    base_msg = _helpers.safe_str(exc)
    if _helpers.exception_group_children(exc) is None:
        return base_msg
    leaves = _helpers.flatten_exception_group(exc)
    parts: list[str] = []
    for leaf in leaves:
        leaf_msg = _helpers.safe_str(leaf)
        parts.append(
            f"{type(leaf).__name__}: {leaf_msg}" if leaf_msg else type(leaf).__name__
        )
    summary = "; ".join(parts)
    return f"{base_msg} [{summary}]" if base_msg else f"[{summary}]"


def _error_record_from_exception(
    cls: type[ErrorRecord],
    exc: BaseException,
    *,
    retryable: bool | None,
    seen: frozenset[int],
    origin_lookup: Callable[[BaseException], tuple[str | None, str] | None]
    | None = None,
    default_origin: tuple[str | None, str] | None = None,
) -> ErrorRecord:
    exc_type = type(exc)
    mro = tuple(
        _full_exception_type_name(base)
        for base in exc_type.__mro__
        if issubclass(base, BaseException)
    )
    resolved_retryable = (
        _helpers.is_exception_retryable(exc) if retryable is None else retryable
    )
    next_seen = seen | {id(exc)}
    raw_cause = _extract_cause(exc)
    cause_record = (
        _error_record_from_exception(
            cls,
            raw_cause,
            retryable=None,
            seen=next_seen,
            origin_lookup=origin_lookup,
            default_origin=default_origin,
        )
        if raw_cause is not None and id(raw_cause) not in next_seen
        else None
    )
    origin = origin_lookup(exc) if origin_lookup is not None else None
    fallback = origin if origin is not None else default_origin
    raw_node_name = getattr(exc, "node_name", None)
    node_name = (
        raw_node_name
        if isinstance(raw_node_name, str)
        else (fallback[0] if fallback is not None else None)
    )
    raw_step_path = getattr(exc, "step_path", None)
    step_path = (
        raw_step_path
        if isinstance(raw_step_path, str)
        else (fallback[1] if fallback is not None else None)
    )
    if _helpers.exception_group_children(exc) is not None:
        sub_errors = tuple(
            _error_record_from_exception(
                cls,
                leaf,
                retryable=None,
                seen=next_seen,
                origin_lookup=origin_lookup,
                default_origin=default_origin,
            )
            for leaf in _helpers.flatten_exception_group(exc)
            if id(leaf) not in next_seen
        )
    else:
        sub_errors = ()
    return cls(
        type_name=_full_exception_type_name(exc_type),
        type_mro=mro,
        message=_format_exception_message(exc),
        retryable=resolved_retryable,
        cause=cause_record,
        node_name=node_name,
        step_path=step_path,
        sub_errors=sub_errors,
    )


def _compute_remaining_timeout(
    deadline_mono: float | None,
    flow_deadline_mono: float | None,
    timeout_seconds: float | None,
) -> float | None:
    now = time.monotonic()
    bounds: list[float] = []
    if deadline_mono is not None:
        bounds.append(deadline_mono - now)
    if flow_deadline_mono is not None:
        bounds.append(flow_deadline_mono - now)
    if timeout_seconds is not None:
        bounds.append(timeout_seconds)
    if not bounds:
        return None
    return max(0.0, min(bounds))


def _reconstruct_node_call(state: dict[str, Any]) -> NodeCall:
    return NodeCall(**state)


def _build_flow_context(call: NodeCall) -> FlowContext:
    cancel_event = call.cancel_event
    remaining_at_start = call.remaining_timeout()
    deadline_mono = (
        time.monotonic() + remaining_at_start
        if remaining_at_start is not None
        else None
    )
    flow_deadline_mono = call._flow_deadline_mono

    def _remaining_timeout() -> float | None:
        return _compute_remaining_timeout(deadline_mono, flow_deadline_mono, None)

    def _is_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    node_context = NodeContext(
        path=call.step_path,
        attempt=call.attempt,
        last_error=call.last_error,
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


def _check_sync_result(
    spec: NodeSpec, raw: Any, *, step_path: str | None = None
) -> Any:
    if inspect.isawaitable(raw):
        if inspect.iscoroutine(raw):
            raw.close()
        raise UnexpectedAwaitableError(
            f"Sync node {spec.name!r} returned awaitable ({type(raw).__name__!r}); "
            "declare the node with 'async def'",
            node_name=spec.name,
            step_path=step_path,
        )
    return raw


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
]
