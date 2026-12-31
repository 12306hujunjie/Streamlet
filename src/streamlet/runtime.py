"""Layer 8: Composition Root — Runtime facade and default middleware stack.

:class:`Runtime` is the single Composition Root of Streamlet: it is the only
module that wires concrete default implementations (:class:`LocalRunner`,
:class:`LocalExecutor`, :class:`MemoryStore`, and core behavioral middlewares
via :func:`default_middlewares`: :class:`FallbackMiddleware`,
:class:`RetryMiddleware`, :class:`PydanticValidationMiddleware`, and
:class:`TimeoutMiddleware`). Opt-in event sinks (:class:`MemoryEventBus`,
:class:`RunTracker`, :class:`LoggingEventSink`) are attached via
``Runtime(events=...)``, and :class:`CheckpointMiddleware` is mounted via
``default_middlewares(before_retry=[checkpoint])``.
"""

from __future__ import annotations

import functools
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from types import EllipsisType, TracebackType
from typing import Any, TypeVar, cast

import anyio

from streamlet import _helpers, _session, nodes
from streamlet._context import _safe_emit
from streamlet.events.protocol import EventSink, FlowEvent
from streamlet.events.tracker import RunTracker
from streamlet.exceptions import FlowDefinitionError
from streamlet.executors import LocalExecutor, NodeExecutor
from streamlet.nodes import Flow
from streamlet.plugins import (
    CheckpointMiddleware,
    FallbackMiddleware,
    Middleware,
    PydanticValidationMiddleware,
    RetryMiddleware,
    TimeoutMiddleware,
)
from streamlet.runners import FlowRunner, LocalRunner
from streamlet.storage import MemoryStore, StateStore

OutT_co = TypeVar("OutT_co", covariant=True)


def default_middlewares(
    before_retry: Sequence[Middleware] = (),
    per_attempt: Sequence[Middleware] = (),
    *,
    outer: Sequence[Middleware] = (),
    after_validation: Sequence[Middleware] = (),
    validate: bool = True,
) -> tuple[Middleware, ...]:
    """Build the default explicit layered middleware stack in outer-to-inner order.

    Default order:
    ``(*outer, FallbackMiddleware(), *before_retry, RetryMiddleware(),
    TimeoutMiddleware(), *per_attempt, [PydanticValidationMiddleware()],
    *after_validation)``.

    Mounting :class:`FallbackMiddleware` outside ``before_retry`` ensures
    opt-in :class:`CheckpointMiddleware` in ``before_retry`` never caches
    degraded fallback values. Placing :class:`TimeoutMiddleware` outside
    ``per_attempt`` ensures per-attempt rate limits and locks respect
    ``@node(timeout=...)`` and observe a live decreasing
    ``call.remaining_timeout()``. Place custom outermost observers (e.g.
    tracing spans wrapping fallback) in ``outer``, and semantic caches needing
    validated/coerced inputs inside ``after_validation``.
    """
    stack: list[Middleware] = [
        *outer,
        FallbackMiddleware(),
        *before_retry,
        RetryMiddleware(),
        TimeoutMiddleware(),
        *per_attempt,
    ]
    if _helpers.validate_bool("validate", validate):
        stack.append(PydanticValidationMiddleware())
    stack.extend(after_validation)
    return tuple(stack)


@dataclass(frozen=True, slots=True, init=False)
class Runtime:
    """Immutable workflow runtime hosting a :class:`~streamlet.runners.FlowRunner`."""

    _runner: FlowRunner
    _raw_events: tuple[EventSink, ...]
    _raw_middlewares: tuple[Middleware, ...] | None

    def __init__(
        self,
        *,
        concurrency: int | None = None,
        validate: bool | None = None,
        middlewares: Sequence[Middleware] | None = None,
        executors: Sequence[NodeExecutor] = (),
        default_executor: NodeExecutor | None = None,
        strict_tags: bool = False,
        store: StateStore | None = None,
        events: EventSink | Sequence[EventSink] | None = None,
    ) -> None:
        if middlewares is not None and validate is not None:
            raise FlowDefinitionError(
                "Cannot specify both middlewares and validate in Runtime()"
            )
        effective_validate = (
            True if validate is None else _helpers.validate_bool("validate", validate)
        )
        raw_middlewares = (
            default_middlewares(validate=effective_validate)
            if middlewares is None
            else tuple(middlewares)
        )
        effective_store = _validate_store(store)
        raw_events = _normalize_raw_events(events)
        bound_middlewares = _bind_middlewares(raw_middlewares, effective_store)
        bound_events = _bind_events(raw_events, effective_store)
        local_runner = LocalRunner(
            default_executor=(
                default_executor if default_executor is not None else LocalExecutor()
            ),
            executors=tuple(executors),
            middlewares=bound_middlewares,
            concurrency=concurrency,
            strict_tags=_helpers.validate_bool("strict_tags", strict_tags),
            store=effective_store,
            event_sink=bound_events,
        )
        object.__setattr__(self, "_runner", local_runner)
        object.__setattr__(self, "_raw_events", raw_events)
        object.__setattr__(self, "_raw_middlewares", raw_middlewares)

    @classmethod
    def from_runner(cls, runner: FlowRunner) -> Runtime:
        """Wrap an arbitrary :class:`~streamlet.runners.FlowRunner` in a Runtime."""
        checked = _validate_runner(runner)
        return _reconstruct_runtime(checked, (), None)

    def run(self, flow: Flow[OutT_co], /, *args: Any, **kwargs: Any) -> OutT_co:
        """Execute ``flow`` synchronously forwarding all business arguments."""
        return self.run_with(flow, args=args, kwargs=kwargs)

    async def arun(self, flow: Flow[OutT_co], /, *args: Any, **kwargs: Any) -> OutT_co:
        """Execute ``flow`` asynchronously forwarding all business arguments."""
        return await self.arun_with(flow, args=args, kwargs=kwargs)

    def run_with(
        self,
        flow: Flow[OutT_co],
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> OutT_co:
        """Execute ``flow`` synchronously with explicit run options."""
        coro_factory = functools.partial(
            self.arun_with,
            flow,
            args,
            kwargs,
            run_id=run_id,
            flow_name=flow_name,
            metadata=metadata,
        )
        return cast(OutT_co, _run_sync(coro_factory))

    async def arun_with(
        self,
        flow: Flow[OutT_co],
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> OutT_co:
        """Execute ``flow`` asynchronously with explicit run options."""
        if isinstance(args, (str, bytes, bytearray)):
            raise TypeError(
                f"args must be a sequence of arguments (e.g. args=({args!r},)), "
                f"not {type(args).__name__}"
            )
        checked_flow = _validate_flow(flow)
        effective_run_id = run_id or uuid.uuid4().hex
        effective_flow_name = flow_name or nodes.default_flow_name(checked_flow)
        call_kwargs = _helpers.freeze_mapping(kwargs, recursive=False)
        call_metadata = _helpers.freeze_mapping(metadata)
        return cast(
            OutT_co,
            await self._runner.arun(
                checked_flow,
                tuple(args),
                call_kwargs,
                run_id=effective_run_id,
                flow_name=effective_flow_name,
                metadata=call_metadata,
            ),
        )

    def override(
        self,
        *,
        concurrency: int | None | EllipsisType = ...,
        validate: bool | EllipsisType = ...,
        middlewares: Sequence[Middleware] | EllipsisType = ...,
        executors: Sequence[NodeExecutor] | EllipsisType = ...,
        default_executor: NodeExecutor | None | EllipsisType = ...,
        strict_tags: bool | EllipsisType = ...,
        store: StateStore | None | EllipsisType = ...,
        events: EventSink | Sequence[EventSink] | None | EllipsisType = ...,
    ) -> Runtime:
        """Derive a new immutable :class:`Runtime` overriding selected options."""
        if not isinstance(self._runner, LocalRunner):
            raise FlowDefinitionError(
                "Cannot override LocalRunner options on a custom FlowRunner"
            )
        if not isinstance(validate, EllipsisType) and not isinstance(
            middlewares, EllipsisType
        ):
            raise FlowDefinitionError(
                "Cannot specify both middlewares and validate in override()"
            )
        updates: dict[str, Any] = {}
        if not isinstance(concurrency, EllipsisType):
            updates["concurrency"] = concurrency
        if not isinstance(executors, EllipsisType):
            updates["executors"] = tuple(executors)
        if not isinstance(default_executor, EllipsisType):
            updates["default_executor"] = (
                LocalExecutor() if default_executor is None else default_executor
            )
        if not isinstance(strict_tags, EllipsisType):
            updates["strict_tags"] = _helpers.validate_bool("strict_tags", strict_tags)

        store_changed = not isinstance(store, EllipsisType)
        effective_store = (
            _validate_store(store)
            if store_changed
            else (
                self._runner.store if self._runner.store is not None else MemoryStore()
            )
        )
        if store_changed:
            updates["store"] = effective_store

        base_raw_mws = (
            self._raw_middlewares
            if self._raw_middlewares is not None
            else self._runner.middlewares
        )
        new_raw_mws = base_raw_mws
        mws_changed = False
        if not isinstance(middlewares, EllipsisType):
            new_raw_mws = tuple(middlewares)
            mws_changed = True
        elif not isinstance(validate, EllipsisType):
            new_raw_mws = _toggle_validation_middleware(
                base_raw_mws, _helpers.validate_bool("validate", validate)
            )
            mws_changed = new_raw_mws != base_raw_mws
        if mws_changed or store_changed:
            updates["middlewares"] = _bind_middlewares(new_raw_mws, effective_store)

        events_changed = not isinstance(events, EllipsisType)
        new_raw_events = (
            self._raw_events
            if isinstance(events, EllipsisType)
            else _normalize_raw_events(events)
        )
        if events_changed or (store_changed and bool(new_raw_events)):
            updates["event_sink"] = _bind_events(new_raw_events, effective_store)

        if not updates and not mws_changed and not events_changed:
            return self
        return _reconstruct_runtime(
            replace(self._runner, **updates),
            new_raw_events,
            new_raw_mws,
        )

    @property
    def runner(self) -> FlowRunner:
        """Active :class:`~streamlet.runners.FlowRunner`."""
        return self._runner

    @property
    def store(self) -> StateStore | None:
        """Configured :class:`~streamlet.storage.StateStore` backing ``ctx.state``."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.store
        return None

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _reconstruct_runtime,
            (self._runner, self._raw_events, self._raw_middlewares),
        )

    def __enter__(self) -> Runtime:
        token = _CURRENT_RUNTIME.set(self)
        _ACTIVE_RUNTIME_STACK.set((*_ACTIVE_RUNTIME_STACK.get(), (self, token)))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        stack = _ACTIVE_RUNTIME_STACK.get()
        if not stack:
            raise RuntimeError("Runtime.__exit__() called without matching __enter__()")
        owner, token = stack[-1]
        if owner is not self:
            raise RuntimeError("Runtime context managers must be exited in LIFO order")
        _ACTIVE_RUNTIME_STACK.set(stack[:-1])
        _CURRENT_RUNTIME.reset(token)


def current_runtime() -> Runtime:
    """Return the active ``with rt:`` :class:`Runtime`, or a cached default."""
    active = _CURRENT_RUNTIME.get()
    if active is not None:
        return active
    global _DEFAULT_RUNTIME
    if _DEFAULT_RUNTIME is None:
        _DEFAULT_RUNTIME = Runtime()
    return _DEFAULT_RUNTIME


# --- Private Runtime Helpers ---


class _CompositeEventSink:
    __slots__ = ("_sinks",)

    def __init__(self, sinks: tuple[EventSink, ...]) -> None:
        self._sinks = sinks

    async def emit(self, event: FlowEvent) -> None:
        for sink in self._sinks:
            await _safe_emit(sink, event)


_CURRENT_RUNTIME: ContextVar[Runtime | None] = ContextVar(
    "streamlet_runtime", default=None
)
_ACTIVE_RUNTIME_STACK: ContextVar[tuple[tuple[Runtime, Token[Runtime | None]], ...]] = (
    ContextVar("streamlet_active_runtime_stack", default=())
)
_DEFAULT_RUNTIME: Runtime | None = None


def _reconstruct_runtime(
    runner: FlowRunner,
    raw_events: tuple[EventSink, ...],
    raw_middlewares: tuple[Middleware, ...] | None,
) -> Runtime:
    inst = object.__new__(Runtime)
    object.__setattr__(inst, "_runner", runner)
    object.__setattr__(inst, "_raw_events", raw_events)
    object.__setattr__(inst, "_raw_middlewares", raw_middlewares)
    return inst


def _normalize_raw_events(events: Any) -> tuple[EventSink, ...]:
    if events is None:
        return ()
    if isinstance(events, EventSink):
        return (events,)
    if isinstance(events, (str, bytes, bytearray)) or not isinstance(events, Sequence):
        raise TypeError(
            "events must be an EventSink, a sequence of EventSinks, or None, "
            f"got {type(events).__name__}"
        )
    normalized: list[EventSink] = []
    for sink in events:
        if not isinstance(sink, EventSink):
            raise TypeError(
                f"event sink must implement EventSink, got {type(sink).__name__}"
            )
        normalized.append(sink)
    return tuple(normalized)


def _bind_events(
    raw_events: tuple[EventSink, ...], store: StateStore
) -> EventSink | None:
    if not raw_events:
        return None
    bound: list[EventSink] = [
        sink._bind_store(store) if isinstance(sink, RunTracker) else sink
        for sink in raw_events
    ]
    return bound[0] if len(bound) == 1 else _CompositeEventSink(tuple(bound))


def _bind_middlewares(
    raw_middlewares: tuple[Middleware, ...], store: StateStore
) -> tuple[Middleware, ...]:
    return tuple(
        mw._bind_store(store) if isinstance(mw, CheckpointMiddleware) else mw
        for mw in raw_middlewares
    )


def _toggle_validation_middleware(
    raw_middlewares: tuple[Middleware, ...], want_validate: bool
) -> tuple[Middleware, ...]:
    items = list(raw_middlewares)
    has_validation = any(isinstance(mw, PydanticValidationMiddleware) for mw in items)
    if not want_validate and has_validation:
        return tuple(
            mw for mw in items if not isinstance(mw, PydanticValidationMiddleware)
        )
    if want_validate and not has_validation:
        items.append(PydanticValidationMiddleware())
        return tuple(items)
    return raw_middlewares


def _validate_flow(flow: Any) -> Flow[Any]:
    if isinstance(flow, Flow):
        return flow
    if callable(flow):
        name = getattr(flow, "__name__", None) or type(flow).__name__
        raise FlowDefinitionError(
            f"Expected Flow; got plain callable {name!r} "
            "(hint: wrap it with @node first)"
        )
    raise FlowDefinitionError(f"Expected Flow; got {type(flow).__name__}")


def _run_sync(func: Callable[[], Awaitable[Any]]) -> Any:
    try:
        anyio.get_cancelled_exc_class()
        in_loop = True
    except RuntimeError:
        in_loop = False
    if in_loop:
        raise FlowDefinitionError(
            "Cannot call sync Runtime.run()/run_with() inside a running event loop; "
            "use arun()/arun_with()"
        )
    return anyio.run(func)


def _validate_runner(runner: Any) -> FlowRunner:
    if not isinstance(runner, FlowRunner):
        raise TypeError("runner must implement FlowRunner")
    return runner


def _validate_store(store: Any) -> StateStore:
    if store is None:
        return MemoryStore()
    if not isinstance(store, StateStore):
        raise TypeError(f"store must implement StateStore, got {type(store).__name__}")
    return store


_session.register_runtime_hook(current_runtime)


__all__ = ["Runtime", "current_runtime", "default_middlewares"]
