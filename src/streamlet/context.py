"""Per-call data model: FlowContext, RunState, NodeCall and ``current_context()``."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Coroutine, Mapping
from contextlib import AbstractContextManager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any

import anyio
import anyio.from_thread
import anyio.to_thread

from streamlet._helpers import EMPTY_MAPPING
from streamlet.exceptions import ErrorRecord, FlowDefinitionError
from streamlet.spec import NodeSpec
from streamlet.storage import StateStore


class RunState:
    """Key-value view over ``StateStore`` namespace ``state:{run_id}``.

    Use ``await ctx.state.get(...)`` in ``async def`` nodes and the ``*_sync``
    twins in plain ``def`` nodes (which run on worker threads).
    """

    __slots__ = ("_namespace", "_run_id", "_store")

    def __init__(self, store: StateStore, run_id: str) -> None:
        self._store = store
        self._run_id = run_id
        self._namespace = f"state:{run_id}"

    @property
    def store(self) -> StateStore:
        """Backing ``StateStore``."""
        return self._store

    @property
    def run_id(self) -> str:
        """Run that owns this state namespace."""
        return self._run_id

    async def get(self, key: str, default: Any = None) -> Any:
        """Return the value for ``key`` or ``default``."""
        found, value = await self._store.get(self._namespace, key)
        return value if found else default

    async def set(self, key: str, value: Any) -> None:
        """Store ``value`` under ``key``."""
        await self._store.set(self._namespace, key, value)

    async def delete(self, key: str) -> None:
        """Remove ``key``."""
        await self._store.delete(self._namespace, key)

    async def keys(self) -> list[str]:
        """Return all keys of this run."""
        return list(await self._store.list_items(self._namespace))

    async def clear(self) -> None:
        """Remove every key of this run."""
        await self._store.clear_namespace(self._namespace)

    def get_sync(self, key: str, default: Any = None) -> Any:
        """Thread bridge for :meth:`get`."""
        return _bridge(self.get, key, default)

    def set_sync(self, key: str, value: Any) -> None:
        """Thread bridge for :meth:`set`."""
        _bridge(self.set, key, value)

    def delete_sync(self, key: str) -> None:
        """Thread bridge for :meth:`delete`."""
        _bridge(self.delete, key)

    def keys_sync(self) -> list[str]:
        """Thread bridge for :meth:`keys`."""
        keys: list[str] = _bridge(self.keys)
        return keys

    def clear_sync(self) -> None:
        """Thread bridge for :meth:`clear`."""
        _bridge(self.clear)

    def __repr__(self) -> str:
        return f"RunState(run_id={self._run_id!r})"


@dataclass(frozen=True, slots=True)
class NodeCall:
    """Immutable leaf invocation envelope seen by middlewares and executors."""

    run_id: str
    flow_name: str
    node_path: str
    spec: NodeSpec
    state: RunState
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = EMPTY_MAPPING
    attempt: int = 1
    last_error: ErrorRecord | None = None
    metadata: Mapping[str, Any] = EMPTY_MAPPING


@dataclass(frozen=True, slots=True)
class FlowContext:
    """Read-only view returned by :func:`current_context` inside a running node."""

    run_id: str
    flow_name: str
    state: RunState
    metadata: Mapping[str, Any] = EMPTY_MAPPING
    node_name: str = ""
    node_path: str = "/"
    attempt: int = 1
    last_error: ErrorRecord | None = None
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = EMPTY_MAPPING
    _deadline: float | None = field(default=None, repr=False, compare=False)
    _cancelled: threading.Event | None = field(default=None, repr=False, compare=False)

    def remaining_timeout(self) -> float | None:
        """Seconds left before the effective deadline, ``None`` when unbounded."""
        if self._deadline is None:
            return None
        return max(0.0, self._deadline - time.monotonic())

    def is_cancelled(self) -> bool:
        """``True`` once this call was cancelled or ran out of time."""
        if self._cancelled is not None and self._cancelled.is_set():
            return True
        return self._deadline is not None and time.monotonic() >= self._deadline


def current_context() -> FlowContext:
    """Return the active :class:`FlowContext` (only valid inside a running node)."""
    ctx = _CURRENT.get()
    if ctx is None:
        raise LookupError("current_context() may only be called inside a running node")
    return ctx


# --- package-internal (friend) helpers: imported by executors and runtime only ---


class _ContextScope(AbstractContextManager[FlowContext]):
    __slots__ = ("_ctx", "_token")

    def __init__(self, ctx: FlowContext) -> None:
        self._ctx = ctx
        self._token: Token[FlowContext | None] | None = None

    def __enter__(self) -> FlowContext:
        self._token = _CURRENT.set(self._ctx)
        return self._ctx

    def __exit__(self, *exc_info: object) -> None:
        if self._token is not None:
            _CURRENT.reset(self._token)


def _use_flow_context(ctx: FlowContext) -> AbstractContextManager[FlowContext]:
    return _ContextScope(ctx)


def _control_scope(
    run_id: str,
    flow_name: str,
    state: RunState,
    metadata: Mapping[str, Any],
    node_path: str,
) -> AbstractContextManager[FlowContext]:
    """Mount a node-less context for route ``key=`` / loop ``until=`` callbacks."""
    ctx = FlowContext(
        run_id=run_id,
        flow_name=flow_name,
        state=state,
        metadata=metadata,
        node_path=node_path,
        _deadline=_monotonic_deadline(),
    )
    return _use_flow_context(ctx)


async def _run_with_context(
    call: NodeCall,
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    is_async: bool,
) -> Any:
    """Run ``fn`` with ``current_context()`` mounted; sync callables go to a thread."""
    cancelled = threading.Event()
    ctx = FlowContext(
        run_id=call.run_id,
        flow_name=call.flow_name,
        state=call.state,
        metadata=call.metadata,
        node_name=call.spec.name,
        node_path=call.node_path,
        attempt=call.attempt,
        last_error=call.last_error,
        args=call.args,
        kwargs=call.kwargs,
        _deadline=_monotonic_deadline(),
        _cancelled=cancelled,
    )
    try:
        if is_async:
            with _use_flow_context(ctx):
                return await fn(*args, **kwargs)
        return await anyio.to_thread.run_sync(
            _call_sync, ctx, fn, args, kwargs, abandon_on_cancel=True
        )
    except anyio.get_cancelled_exc_class():
        cancelled.set()
        raise


def _monotonic_deadline() -> float | None:
    deadline = anyio.current_effective_deadline()
    if deadline == math.inf:
        return None
    return time.monotonic() + (deadline - anyio.current_time())


def _call_sync(
    ctx: FlowContext,
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> Any:
    with _use_flow_context(ctx):
        result = fn(*args, **kwargs)
    if isinstance(result, Coroutine):
        result.close()
        raise FlowDefinitionError(
            f"Sync node {ctx.node_name!r} returned a coroutine; declare it 'async def'",
            node_name=ctx.node_name,
            node_path=ctx.node_path,
        )
    return result


def _bridge(coro_fn: Callable[..., Coroutine[Any, Any, Any]], *args: Any) -> Any:
    try:
        anyio.get_cancelled_exc_class()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "ctx.state.*_sync() cannot run on the event loop thread; "
            "await the async API instead"
        )
    try:
        anyio.from_thread.check_cancelled()
    except RuntimeError:
        return anyio.run(coro_fn, *args)
    return anyio.from_thread.run(coro_fn, *args)


_CURRENT: ContextVar[FlowContext | None] = ContextVar("streamlet_context", default=None)

__all__ = ["FlowContext", "NodeCall", "RunState", "current_context"]
