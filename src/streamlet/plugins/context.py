"""Layer 4b: Execution context, invocation envelopes, and node call helpers."""

from __future__ import annotations

import inspect
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractContextManager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, fields
from types import TracebackType
from typing import Any, Final, Protocol, TypeAlias

from streamlet import _helpers
from streamlet._helpers import EMPTY_MAPPING
from streamlet.exceptions import UnexpectedAwaitableError
from streamlet.plugins.outcomes import ErrorRecord
from streamlet.steps import CustomStep, NodeSpec, RetryPolicy

NextCall: TypeAlias = Callable[["NodeCall"], Awaitable[Any]]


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


# --- Invocation Envelopes ---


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


# --- Node Invocation Helpers ---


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


# --- Private State, Timeout, and Reconstruction Helpers ---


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
    "ChildEvaluator",
    "ExtensionContext",
    "FlowContext",
    "NO_PIPE",
    "NextCall",
    "NodeCall",
    "NodeContext",
    "current_context",
    "run_node_callable",
    "run_node_callable_sync",
    "use_flow_context",
]
