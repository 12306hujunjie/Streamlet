"""Layer 2b (internal): RunState, FlowContext, NodeCall envelope, and call helpers."""

from __future__ import annotations

import inspect
import math
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from contextlib import AbstractContextManager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, fields, replace
from typing import Any, Final, TypeAlias

import anyio
import anyio.from_thread
import anyio.lowlevel
import anyio.to_thread

from streamlet import _helpers, _validation
from streamlet._helpers import EMPTY_MAPPING
from streamlet.events.protocol import EventSink, FlowEvent
from streamlet.exceptions import ErrorRecord, FlowDefinitionError, StreamletError
from streamlet.spec import NodeSpec, RetryPolicy, resolve_node_ref
from streamlet.storage.protocol import StateStore

NextCall: TypeAlias = Callable[["NodeCall"], Awaitable[Any]]


class _NoPipeType:
    __slots__ = ()

    def __repr__(self) -> str:
        return "NO_PIPE"

    def __reduce__(self) -> str:
        return "NO_PIPE"


NO_PIPE: Final[_NoPipeType] = _NoPipeType()


class _CallTracker:
    """Per-leaf mutable attempt/outcome tracker isolated per NodeCall invocation."""

    __slots__ = ("attempt", "fallback_used", "cached", "started_at")

    def __init__(
        self,
        attempt: int = 1,
        *,
        started_at: float | None = None,
    ) -> None:
        self.attempt = attempt
        self.fallback_used = False
        self.cached = False
        self.started_at = started_at


# --- Per-Run Isolated State View ---


class RunState:
    """Run-scoped key-value state view backed by an injected :class:`StateStore`.

    All keys are isolated under ``f"state:{run_id}"`` so user workflow state
    never collides with :class:`~streamlet.events.RunTracker` (``trace:{run_id}``)
    or :class:`~streamlet.plugins.CheckpointMiddleware` (``checkpoint:{run_id}``).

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
        _helpers.validate_non_empty_str("run_id", run_id)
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
    name: str = ""
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = EMPTY_MAPPING
    _remaining_timeout: Callable[[], float | None] | None = field(
        default=None, repr=False, compare=False
    )
    _is_cancelled: Callable[[], bool] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", tuple(self.args))
        object.__setattr__(
            self, "kwargs", _helpers.freeze_mapping(self.kwargs, recursive=False)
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
        return (
            NodeContext,
            (
                self.path,
                self.attempt,
                self.last_error,
                self.name,
                self.args,
                self.kwargs,
            ),
        )


@dataclass(frozen=True, slots=True)
class FlowContext:
    """Read-only workflow execution context exposed by :func:`current_context`."""

    run_id: str
    name: str
    node: NodeContext
    metadata: Mapping[str, Any] = EMPTY_MAPPING
    _state: RunState | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _helpers.freeze_mapping(self.metadata))

    @property
    def state(self) -> RunState:
        """Return the per-run :class:`RunState` view backed by ``Runtime.store``."""
        if self._state is None:
            raise RuntimeError(
                "FlowContext has no StateStore configured; "
                "run via Runtime() or pass store= to LocalRunner()"
            )
        return self._state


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
    structure_hash: str = ""
    cancel_event: threading.Event | None = None
    last_error: ErrorRecord | None = None
    state: RunState | None = field(default=None, repr=False, compare=False)
    _deadline_mono: float | None = field(default=None, repr=False, compare=False)
    _tracker: _CallTracker | None = field(default=None, repr=False, compare=False)
    _event_sink: EventSink | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", tuple(self.args))
        object.__setattr__(
            self, "kwargs", _helpers.freeze_mapping(self.kwargs, recursive=False)
        )
        object.__setattr__(self, "metadata", _helpers.freeze_mapping(self.metadata))

    @property
    def latest_attempt(self) -> int:
        """Return the latest attempt number observed for this leaf invocation."""
        return self._tracker.attempt if self._tracker is not None else self.attempt

    def remaining_timeout(self) -> float | None:
        """Return remaining seconds for this attempt, or ``None`` if unbounded."""
        return _compute_remaining_timeout(self._deadline_mono, self.timeout)

    def is_cancelled(self) -> bool:
        """Return ``True`` when cancellation or timeout has been signaled."""
        return self.cancel_event is not None and self.cancel_event.is_set()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this invocation envelope into a JSON-friendly dictionary."""
        ref = self.spec.ref
        if ref is None:
            raise ValueError(
                f"Cannot serialize NodeCall to dict: function for node "
                f"{self.spec.name!r} is not an importable top-level symbol "
                "(spec.ref is None)"
            )
        return {
            "run_id": self.run_id,
            "flow_name": self.flow_name,
            "node_path": self.node_path,
            "spec": {
                "ref": [ref[0], ref[1]],
                "name": self.spec.name,
                "is_async": self.spec.is_async,
                "tags": sorted(self.spec.tags),
                "timeout": self.spec.timeout,
                "metadata": _encode_call_value(self.spec.metadata),
            },
            "args": [_encode_call_value(arg) for arg in self.args],
            "kwargs": {k: _encode_call_value(v) for k, v in self.kwargs.items()},
            "attempt": self.attempt,
            "timeout": self.remaining_timeout(),
            "metadata": _encode_call_value(self.metadata),
            "structure_hash": self.structure_hash,
            "last_error": (
                self.last_error.to_dict() if self.last_error is not None else None
            ),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        store: StateStore | None = None,
        cancel_event: threading.Event | None = None,
    ) -> NodeCall:
        """Reconstruct a :class:`NodeCall` from a :meth:`to_dict` mapping."""
        if not isinstance(data, Mapping):
            raise TypeError(
                f"NodeCall.from_dict() expects a Mapping, got {type(data).__name__}"
            )
        if store is not None and not isinstance(store, StateStore):
            raise TypeError(
                f"store must implement StateStore, got {type(store).__name__}"
            )
        spec_data = data["spec"]
        if not isinstance(spec_data, Mapping):
            raise TypeError("NodeCall.spec must be a Mapping")
        ref = spec_data["ref"]
        if not isinstance(ref, (list, tuple)) or len(ref) != 2:
            raise ValueError("NodeCall.spec.ref must be a 2-element [module, qualname]")
        fn = resolve_node_ref(ref[0], ref[1])
        spec = NodeSpec(
            name=spec_data["name"],
            fn=fn,
            is_async=spec_data["is_async"],
            tags=frozenset(spec_data.get("tags", ())),
            timeout=spec_data.get("timeout"),
            metadata=spec_data.get("metadata") or EMPTY_MAPPING,
        )
        run_id = data["run_id"]
        run_state = RunState(store, run_id) if store is not None else None
        raw_error = data.get("last_error")
        last_error = ErrorRecord.from_dict(raw_error) if raw_error is not None else None
        return cls(
            run_id=run_id,
            flow_name=data["flow_name"],
            node_path=data["node_path"],
            spec=spec,
            args=tuple(data.get("args", ())),
            kwargs=data.get("kwargs") or EMPTY_MAPPING,
            attempt=data.get("attempt", 1),
            timeout=data.get("timeout"),
            metadata=data.get("metadata") or EMPTY_MAPPING,
            structure_hash=data.get("structure_hash", ""),
            cancel_event=cancel_event,
            last_error=last_error,
            state=run_state,
        )

    def __reduce__(self) -> tuple[Any, ...]:
        state = {
            call_field.name: getattr(self, call_field.name)
            for call_field in fields(self)
            if call_field.name not in _LOCAL_ONLY_CALL_FIELDS
        }
        return (_reconstruct_node_call, (state,))


# --- Shared Event Emission, Invocation & Cancellation Helpers ---


async def _emit_event(
    sink: EventSink | None,
    event: FlowEvent,
    *,
    shield: bool = False,
) -> None:
    if sink is None:
        return
    if not shield:
        await sink.emit(event)
        return
    with anyio.CancelScope(shield=True):
        try:
            await sink.emit(event)
        except Exception:
            return


def _is_current_task_cancelled() -> bool:
    try:
        return anyio.current_effective_deadline() == -math.inf
    except RuntimeError:
        return False


async def _check_not_cancelled(
    call: NodeCall,
    cancel_event: threading.Event | None = None,
) -> None:
    await anyio.lowlevel.checkpoint()
    effective_event = call.cancel_event if cancel_event is None else cancel_event
    if effective_event is not None and effective_event.is_set():
        raise StreamletError(
            f"Task {call.node_path!r} cancelled",
            node_name=call.spec.name,
            node_path=call.node_path,
            retryable=False,
        )


def _invoke_sync_with_context(
    call: NodeCall,
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> Any:
    finished = False
    try:
        with use_flow_context(_build_flow_context(call, is_finished=lambda: finished)):
            return _check_sync_result(
                call.spec,
                fn(*args, **kwargs),
                node_path=call.node_path,
            )
    finally:
        finished = True


async def _invoke_with_context(
    call: NodeCall,
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    is_async: bool,
) -> Any:
    cancel_event = call.cancel_event
    if is_async:
        finished = False
        try:
            with use_flow_context(
                _build_flow_context(call, is_finished=lambda: finished)
            ):
                return await fn(*args, **kwargs)
        except anyio.get_cancelled_exc_class():
            if cancel_event is not None:
                cancel_event.set()
            raise
        finally:
            finished = True
    try:
        return await anyio.to_thread.run_sync(
            _invoke_sync_with_context,
            call,
            fn,
            args,
            kwargs,
            abandon_on_cancel=True,
        )
    except anyio.get_cancelled_exc_class():
        if cancel_event is not None:
            cancel_event.set()
        raise


def run_node_callable_sync(call: NodeCall, *, validate: bool = False) -> Any:
    """Invoke a synchronous ``NodeCall`` with :func:`current_context` mounted."""
    _helpers.validate_bool("validate", validate)
    if call.spec.is_async:
        raise TypeError(
            f"Async node {call.spec.name!r} cannot run via run_node_callable_sync(); "
            "use run_node_callable() instead"
        )
    plan, effective_call = _prepare_validated_call(call, validate=validate)
    result = _invoke_sync_with_context(
        effective_call,
        effective_call.spec.fn,
        effective_call.args,
        effective_call.kwargs,
    )
    if plan is None:
        return result
    return _validation._validate_output(
        plan,
        result,
        node_name=effective_call.spec.name,
        node_path=effective_call.node_path,
    )


async def run_node_callable(call: NodeCall, *, validate: bool = False) -> Any:
    """Invoke a sync or async ``NodeCall`` with :func:`current_context` mounted.

    Async nodes execute directly on the active event loop; synchronous nodes
    are offloaded to an AnyIO worker thread so they do not block the loop and
    can safely call ``ctx.state.*_sync()``. Pass ``validate=True`` on remote
    JSON workers to coerce plain dictionaries back into Pydantic models and
    validate outputs.
    """
    _helpers.validate_bool("validate", validate)
    plan, effective_call = _prepare_validated_call(call, validate=validate)
    result = await _invoke_with_context(
        effective_call,
        effective_call.spec.fn,
        effective_call.args,
        effective_call.kwargs,
        is_async=effective_call.spec.is_async,
    )
    if plan is None:
        return result
    return _validation._validate_output(
        plan,
        result,
        node_name=effective_call.spec.name,
        node_path=effective_call.node_path,
    )


# --- Private Context Scope, Validation, Serialization & Timeout Helpers ---


class _FlowContextScope(AbstractContextManager[FlowContext]):
    __slots__ = ("_ctx", "_token")

    def __init__(self, ctx: FlowContext) -> None:
        self._ctx = ctx
        self._token: Token[FlowContext | None] | None = None

    def __enter__(self) -> FlowContext:
        self._token = _CURRENT_CONTEXT.set(self._ctx)
        return self._ctx

    def __exit__(self, *_: object) -> None:
        if self._token is not None:
            _CURRENT_CONTEXT.reset(self._token)


_CURRENT_CONTEXT: ContextVar[FlowContext | None] = ContextVar(
    "streamlet_current_context", default=None
)

_LOCAL_ONLY_CALL_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "cancel_event",
        "state",
        "_deadline_mono",
        "_tracker",
        "_event_sink",
    }
)


def _prepare_validated_call(
    call: NodeCall, *, validate: bool
) -> tuple[_validation._ValidationPlan | None, NodeCall]:
    if not validate or call.spec.metadata.get("validate") is False:
        return None, call
    plan = _validation._get_plan(call.spec.fn, node_name=call.spec.name)
    validated_args, validated_kwargs, changed = _validation._validate_inputs(
        plan,
        call.args,
        call.kwargs,
        node_name=call.spec.name,
        node_path=call.node_path,
    )
    effective_call = (
        replace(call, args=validated_args, kwargs=validated_kwargs) if changed else call
    )
    return plan, effective_call


def _encode_call_value(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json")
    if isinstance(value, ErrorRecord):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {str(k): _encode_call_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_call_value(item) for item in value]
    return value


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


def _build_flow_context(
    call: NodeCall,
    *,
    is_finished: Callable[[], bool] | None = None,
) -> FlowContext:
    cancel_event = call.cancel_event
    owner_thread = threading.get_ident()
    remaining_at_start = call.remaining_timeout()
    deadline_mono = (
        time.monotonic() + remaining_at_start
        if remaining_at_start is not None
        else None
    )

    def _remaining_timeout() -> float | None:
        return _compute_remaining_timeout(deadline_mono, None)

    def _is_cancelled() -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return True
        if (
            (is_finished is None or not is_finished())
            and threading.get_ident() == owner_thread
            and _is_current_task_cancelled()
        ):
            if cancel_event is not None:
                cancel_event.set()
            return True
        return False

    node_context = NodeContext(
        path=call.node_path,
        attempt=call.attempt,
        last_error=call.last_error,
        name=call.spec.name,
        args=call.args,
        kwargs=call.kwargs,
        _remaining_timeout=_remaining_timeout,
        _is_cancelled=_is_cancelled,
    )
    return FlowContext(
        run_id=call.run_id,
        name=call.flow_name,
        node=node_context,
        metadata=call.metadata,
        _state=call.state,
    )


def _check_sync_result(
    spec: NodeSpec, raw: Any, *, node_path: str | None = None
) -> Any:
    if inspect.isawaitable(raw):
        if inspect.iscoroutine(raw):
            raw.close()
        raise FlowDefinitionError(
            f"Sync node {spec.name!r} returned awaitable ({type(raw).__name__!r}); "
            "declare the node with 'async def'",
            node_name=spec.name,
            node_path=node_path,
        )
    return raw
