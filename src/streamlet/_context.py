"""Layer 2b (internal): RunState, FlowContext, NodeCall envelope, and call helpers."""

from __future__ import annotations

import inspect
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from contextlib import AbstractContextManager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, fields
from types import TracebackType
from typing import Any, Final, TypeAlias

import anyio
import anyio.from_thread
import anyio.to_thread

from streamlet import _helpers
from streamlet._helpers import EMPTY_MAPPING
from streamlet.exceptions import ErrorRecord, UnexpectedAwaitableError
from streamlet.spec import NodeSpec, RetryPolicy
from streamlet.storage.protocol import StateStore

NextCall: TypeAlias = Callable[["NodeCall"], Awaitable[Any]]


class _NoPipeType:
    __slots__ = ()

    def __repr__(self) -> str:
        return "NO_PIPE"

    def __reduce__(self) -> str:
        return "NO_PIPE"


NO_PIPE: Final[_NoPipeType] = _NoPipeType()


# --- Per-Run Isolated State View ---


class RunState:
    """Run-scoped key-value state view backed by an injected :class:`StateStore`.

    All keys are isolated under ``f"state:{run_id}"`` so user workflow state
    never collides with ``RunTrackerMiddleware`` (``trace:{run_id}``) or
    ``CheckpointMiddleware`` (``checkpoint:{run_id}``).

    Use ``await ctx.state.<method>(...)`` in ``async def`` nodes, and
    ``ctx.state.<method>_sync(...)`` in plain ``def`` nodes running on worker
    threads.
    """

    __slots__ = ("_store", "_run_id", "_namespace")

    def __init__(self, store: StateStore, run_id: str) -> None:
        if not isinstance(store, StateStore):
            raise TypeError(
                f"store must implement StateStore, got {type(store).__name__}"
            )
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        self._store = store
        self._run_id = run_id
        self._namespace = f"state:{run_id}"

    @property
    def store(self) -> StateStore:
        """Return the underlying :class:`~streamlet.storage.StateStore` backend."""
        return self._store

    @property
    def run_id(self) -> str:
        """Return the ``run_id`` owning this state view."""
        return self._run_id

    @property
    def namespace(self) -> str:
        """Return the underlying ``StateStore`` namespace (``state:{run_id}``)."""
        return self._namespace

    async def get(self, key: str, default: Any = None) -> Any:
        """Return the value for ``key``, or ``default`` when absent."""
        _validate_state_key(key)
        found, value = await self._store.get(self._namespace, key)
        return value if found else default

    async def set(self, key: str, value: Any) -> None:
        """Store ``value`` under ``key`` for the current run."""
        _validate_state_key(key)
        await self._store.set(self._namespace, key, value)

    async def delete(self, key: str) -> None:
        """Remove ``key`` from the current run state if present."""
        _validate_state_key(key)
        await self._store.delete(self._namespace, key)

    async def keys(self) -> list[str]:
        """Return all keys currently stored for this run."""
        items = await self._store.list_items(self._namespace)
        return list(items.keys())

    async def clear(self) -> None:
        """Clear all state entries stored for this run."""
        await self._store.clear_namespace(self._namespace)

    def get_sync(self, key: str, default: Any = None) -> Any:
        """Synchronous bridge to :meth:`get` for plain ``def`` nodes."""
        return _run_state_sync("get", self.get, key, default)

    def set_sync(self, key: str, value: Any) -> None:
        """Synchronous bridge to :meth:`set` for plain ``def`` nodes."""
        _run_state_sync("set", self.set, key, value)

    def delete_sync(self, key: str) -> None:
        """Synchronous bridge to :meth:`delete` for plain ``def`` nodes."""
        _run_state_sync("delete", self.delete, key)

    def keys_sync(self) -> list[str]:
        """Synchronous bridge to :meth:`keys` for plain ``def`` nodes."""
        result: list[str] = _run_state_sync("keys", self.keys)
        return result

    def clear_sync(self) -> None:
        """Synchronous bridge to :meth:`clear` for plain ``def`` nodes."""
        _run_state_sync("clear", self.clear)

    def __repr__(self) -> str:
        return f"RunState(run_id={self._run_id!r})"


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
    _state: RunState | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _helpers.freeze_mapping(self.metadata))
        object.__setattr__(
            self,
            "_resources",
            _helpers.freeze_mapping(self._resources, recursive=False),
        )

    @property
    def state(self) -> RunState:
        """Return the per-run :class:`RunState` view backed by ``Runtime.store``."""
        if self._state is None:
            raise RuntimeError(
                "FlowContext has no StateStore configured; "
                "run via Runtime() or pass store= to LocalRunner()"
            )
        return self._state

    def resource(self, key: str) -> Any:
        """Look up a configured resource by ``key``, raising ``KeyError`` if absent."""
        return self._resources[key]


# --- Leaf Invocation Envelope ---


@dataclass(frozen=True, slots=True)
class NodeCall:
    """Immutable, serializable leaf node invocation envelope."""

    run_id: str
    flow_name: str
    node_path: str
    spec: NodeSpec
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = EMPTY_MAPPING
    attempt: int = 1
    timeout: float | None = None
    retry: RetryPolicy | None = None
    metadata: Mapping[str, Any] = EMPTY_MAPPING
    resources: Mapping[str, Any] = EMPTY_MAPPING
    structure_hash: str = ""
    cancel_event: threading.Event | None = None
    last_error: ErrorRecord | None = None
    state: RunState | None = field(default=None, repr=False, compare=False)
    _deadline_mono: float | None = field(default=None, repr=False, compare=False)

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
        return _compute_remaining_timeout(self._deadline_mono, self.timeout)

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
            call.spec, call.spec.fn(*call.args, **call.kwargs), node_path=call.node_path
        )


async def run_node_callable(call: NodeCall) -> Any:
    """Invoke a sync or async ``NodeCall`` with :func:`current_context` mounted.

    Async nodes execute directly on the active event loop; synchronous nodes
    are offloaded to an AnyIO worker thread so they do not block the loop and
    can safely call ``ctx.state.*_sync()``.
    """
    if call.spec.is_async:
        with use_flow_context(_build_flow_context(call)):
            return await call.spec.fn(*call.args, **call.kwargs)
    return await anyio.to_thread.run_sync(
        run_node_callable_sync,
        call,
        abandon_on_cancel=True,
    )


# --- Attempt Tracking Across Fallback, Retry & Tracker Middlewares ---


_CURRENT_ATTEMPT_BOX: ContextVar[list[int] | None] = ContextVar(
    "streamlet_current_attempt_box", default=None
)


class _AttemptTrackerScope(AbstractContextManager[list[int]]):
    __slots__ = ("_box", "_parent", "_token")

    def __init__(self, initial: int) -> None:
        self._box = [initial]
        self._parent: list[int] | None = None
        self._token: Token[list[int] | None] | None = None

    def __enter__(self) -> list[int]:
        self._parent = _CURRENT_ATTEMPT_BOX.get()
        self._token = _CURRENT_ATTEMPT_BOX.set(self._box)
        return self._box

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._parent is not None and self._box[0] > self._parent[0]:
            self._parent[0] = self._box[0]
        if self._token is not None:
            _CURRENT_ATTEMPT_BOX.reset(self._token)
            self._token = None


def _track_attempts(initial: int) -> AbstractContextManager[list[int]]:
    return _AttemptTrackerScope(initial)


def _record_attempt(attempt: int) -> None:
    box = _CURRENT_ATTEMPT_BOX.get()
    if box is not None:
        box[0] = attempt


class _ResetAttemptTrackerScope(AbstractContextManager[None]):
    __slots__ = ("_token",)

    def __init__(self) -> None:
        self._token: Token[list[int] | None] | None = None

    def __enter__(self) -> None:
        self._token = _CURRENT_ATTEMPT_BOX.set(None)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._token is not None:
            _CURRENT_ATTEMPT_BOX.reset(self._token)
            self._token = None


def _reset_attempt_tracker() -> AbstractContextManager[None]:
    return _ResetAttemptTrackerScope()


# --- Private State, Timeout, and Reconstruction Helpers ---


_CURRENT_CONTEXT: ContextVar[FlowContext | None] = ContextVar(
    "streamlet_current_context", default=None
)


class _FlowContextScope(AbstractContextManager[FlowContext]):
    __slots__ = ("_ctx", "_token", "_attempt_token")

    def __init__(self, ctx: FlowContext) -> None:
        self._ctx = ctx
        self._token: Token[FlowContext | None] | None = None
        self._attempt_token: Token[list[int] | None] | None = None

    def __enter__(self) -> FlowContext:
        self._token = _CURRENT_CONTEXT.set(self._ctx)
        self._attempt_token = _CURRENT_ATTEMPT_BOX.set(None)
        return self._ctx

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._attempt_token is not None:
            _CURRENT_ATTEMPT_BOX.reset(self._attempt_token)
            self._attempt_token = None
        if self._token is not None:
            _CURRENT_CONTEXT.reset(self._token)
            self._token = None


_LOCAL_ONLY_CALL_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "resources",
        "cancel_event",
        "state",
        "_deadline_mono",
    }
)


def _validate_state_key(key: Any) -> None:
    if not isinstance(key, str):
        raise TypeError(f"state key must be a str, got {type(key).__name__}")


def _run_state_sync(
    method_name: str,
    coro_fn: Callable[..., Coroutine[Any, Any, Any]],
    *args: Any,
) -> Any:
    try:
        anyio.get_cancelled_exc_class()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            f"Cannot call ctx.state.{method_name}_sync() from an async event-loop "
            f"thread; use 'await ctx.state.{method_name}(...)' instead"
        )
    try:
        anyio.from_thread.check_cancelled()
    except RuntimeError:
        return anyio.run(coro_fn, *args)
    return anyio.from_thread.run(coro_fn, *args)


def _compute_remaining_timeout(
    deadline_mono: float | None,
    timeout: float | None,
) -> float | None:
    bounds: list[float] = []
    if deadline_mono is not None:
        bounds.append(deadline_mono - time.monotonic())
    if timeout is not None:
        bounds.append(timeout)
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

    def _remaining_timeout() -> float | None:
        return _compute_remaining_timeout(deadline_mono, None)

    def _is_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    node_context = NodeContext(
        path=call.node_path,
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
        _state=call.state,
    )


def _check_sync_result(
    spec: NodeSpec, raw: Any, *, node_path: str | None = None
) -> Any:
    if inspect.isawaitable(raw):
        if inspect.iscoroutine(raw):
            raw.close()
        raise UnexpectedAwaitableError(
            f"Sync node {spec.name!r} returned awaitable ({type(raw).__name__!r}); "
            "declare the node with 'async def'",
            node_name=spec.name,
            node_path=node_path,
        )
    return raw
