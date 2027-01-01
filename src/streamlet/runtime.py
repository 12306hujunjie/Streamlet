"""Composition root and kernel: Runtime, current_runtime and the fixed leaf pipeline.

Every leaf runs through one fixed, ordered pipeline (outermost first)::

    Fallback -> user Middlewares -> Retry -> Timeout -> Validation -> Executor

Fallback, retry, timeout and validation are kernel semantics of ``@node``;
``Runtime(middlewares=...)`` only adds user layers and can never disable them.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import time
import uuid
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Final, TypeVar, cast

import anyio
import anyio.lowlevel

from streamlet._helpers import (
    attach_note,
    freeze_mapping,
    is_async_callable,
    safe_str,
    unwrap_callable,
    validate_positive_int,
)
from streamlet._validation import validate_inputs, validate_output
from streamlet.context import NodeCall, RunState, _control_scope, _run_with_context
from streamlet.events import EventKind, EventSink, FlowEvent
from streamlet.exceptions import (
    ErrorRecord,
    FlowDefinitionError,
    NodeTimeoutError,
    RetryExhaustedError,
)
from streamlet.executors import LocalExecutor, NodeExecutor
from streamlet.nodes.base import EvalSession, Flow, evaluate, require_flow
from streamlet.plugins import Middleware, NextCall
from streamlet.spec import NodeSpec, RetryPolicy
from streamlet.storage import MemoryStore, StateStore

OutT = TypeVar("OutT")
_LOGGER: Final = logging.getLogger("streamlet.events")
_CANCEL_EMIT_TIMEOUT: Final[float] = 5.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Runtime:
    """Immutable run configuration; ``rt.override(...)`` derives a variant."""

    concurrency: int | None = None
    validate: bool = True
    middlewares: Sequence[Middleware] = ()
    executors: Sequence[NodeExecutor] = ()
    default_executor: NodeExecutor = field(default_factory=LocalExecutor)
    strict_tags: bool = False
    store: StateStore = field(default_factory=MemoryStore)
    events: Sequence[EventSink] = ()

    def __post_init__(self) -> None:
        if self.concurrency is not None:
            validate_positive_int("concurrency", self.concurrency)
        for name in ("middlewares", "executors", "events"):
            value = getattr(self, name)
            if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
                raise TypeError(f"Runtime({name}=...) expects a sequence")
            object.__setattr__(self, name, tuple(value))
        for executor in self.executors:
            if not executor.tags:
                raise ValueError(
                    "Registered executors need >= 1 tag; use default_executor"
                )

    def run(self, flow: Flow[OutT], /, *args: Any, **kwargs: Any) -> OutT:
        """Run ``flow`` synchronously with business arguments."""
        return self.run_with(flow, args, kwargs)

    async def arun(self, flow: Flow[OutT], /, *args: Any, **kwargs: Any) -> OutT:
        """Run ``flow`` asynchronously with business arguments."""
        return await self.arun_with(flow, args, kwargs)

    def run_with(
        self,
        flow: Flow[OutT],
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        state: RunState | None = None,
    ) -> OutT:
        """Synchronous :meth:`arun_with` (not allowed inside a running event loop)."""
        try:
            anyio.get_cancelled_exc_class()
        except RuntimeError:
            pass
        else:
            raise FlowDefinitionError("Use arun()/arun_with() inside an event loop")
        job = functools.partial(
            self.arun_with,
            flow,
            args,
            kwargs,
            run_id=run_id,
            flow_name=flow_name,
            metadata=metadata,
            state=state,
        )
        return anyio.run(job)

    async def arun_with(
        self,
        flow: Flow[OutT],
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        state: RunState | None = None,
    ) -> OutT:
        """Run ``flow`` with explicit options; every call is one independent run.

        ``state=`` lets a child run share a parent's ``ctx.state`` (e.g.
        ``state=current_context().state``) without sharing its ``run_id``.
        """
        checked = require_flow(flow)
        if isinstance(args, (str, bytes, bytearray)):
            raise TypeError(f"args must be a sequence such as ({args!r},)")
        rid = run_id or uuid.uuid4().hex
        active = _ACTIVE_RUN_IDS.get()
        if rid in active:
            raise FlowDefinitionError(
                f"run_id {rid!r} is already running in this call chain; omit run_id "
                "for child runs and pass state= to share ctx.state"
            )
        token = _ACTIVE_RUN_IDS.set(active | {rid})
        try:
            run = _Run(
                self,
                run_id=rid,
                flow_name=flow_name or checked.default_name(),
                metadata=freeze_mapping(metadata),
                state=state if state is not None else RunState(self.store, rid),
            )
            frozen = freeze_mapping(kwargs, recursive=False)
            return cast(OutT, await run.execute(checked, tuple(args), frozen))
        finally:
            _ACTIVE_RUN_IDS.reset(token)

    def override(self, **changes: Any) -> Runtime:
        """Return a copy with ``changes`` applied (same store unless overridden)."""
        return replace(self, **changes)

    def __enter__(self) -> Runtime:
        _RUNTIMES.set((*_RUNTIMES.get(), self))
        return self

    def __exit__(self, *exc_info: object) -> None:
        _RUNTIMES.set(_RUNTIMES.get()[:-1])


def current_runtime() -> Runtime:
    """Innermost ``with rt:`` runtime, else the process-wide default ``Runtime()``."""
    stack = _RUNTIMES.get()
    return stack[-1] if stack else _DEFAULT_RUNTIME


class _Trace:
    """Per-leaf outcome observed by the kernel stages (never exposed)."""

    __slots__ = ("attempt", "fallback_used", "started")

    def __init__(self, started: float) -> None:
        self.attempt = 1
        self.fallback_used = False
        self.started = started


class _Run(EvalSession):
    """One flow run: implements the engine contract and the leaf pipeline."""

    def __init__(
        self,
        rt: Runtime,
        *,
        run_id: str,
        flow_name: str,
        metadata: Mapping[str, Any],
        state: RunState,
    ) -> None:
        self.concurrency = rt.concurrency
        self._rt = rt
        self._run_id = run_id
        self._flow_name = flow_name
        self._metadata = metadata
        self._state = state
        self._limiter = (
            anyio.CapacityLimiter(rt.concurrency)
            if rt.concurrency is not None
            else None
        )

    # --- engine contract -------------------------------------------------

    async def execute(
        self, flow: Flow[Any], args: tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> Any:
        started, t0 = time.time(), time.perf_counter()
        await self._emit("flow.started", None, detail={"started_at": started})
        try:
            result = await evaluate(flow, self, args, kwargs)
        except anyio.get_cancelled_exc_class():
            await self._emit(
                "flow.cancelled", None, t0, {"started_at": started}, shield=True
            )
            raise
        except Exception as exc:
            err = ErrorRecord.from_exception(exc)
            await self._emit(
                "flow.failed", None, t0, {"started_at": started}, error=err
            )
            raise
        detail = {"started_at": started, "output": result}
        await self._emit("flow.succeeded", None, t0, detail)
        return result

    def control_scope(self, node_path: str) -> AbstractContextManager[object]:
        return _control_scope(
            self._run_id, self._flow_name, self._state, self._metadata, node_path
        )

    async def run_leaf(
        self,
        spec: NodeSpec,
        node_path: str,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        call = NodeCall(
            run_id=self._run_id,
            flow_name=self._flow_name,
            node_path=node_path,
            spec=spec,
            state=self._state,
            args=args,
            kwargs=kwargs,
            metadata=self._metadata,
        )
        started, t0 = time.time(), time.perf_counter()
        trace = _Trace(started)
        await self._emit("node.started", call, detail={"started_at": started})
        try:
            result = await self._fallback(call, trace)
        except anyio.get_cancelled_exc_class():
            detail = {"started_at": started}
            await self._emit("node.cancelled", call, t0, detail, trace, shield=True)
            raise
        except Exception as exc:
            attach_note(
                exc,
                node_name=spec.name,
                node_path=node_path,
                attempt=trace.attempt,
                run_id=self._run_id,
            )
            err = ErrorRecord.from_exception(
                exc, attempts=trace.attempt, node_name=spec.name, node_path=node_path
            )
            detail = {"started_at": started, "fallback_used": trace.fallback_used}
            await self._emit("node.failed", call, t0, detail, trace, error=err)
            raise
        detail = {
            "started_at": started,
            "output": result,
            "fallback_used": trace.fallback_used,
        }
        await self._emit("node.succeeded", call, t0, detail, trace)
        return result

    # --- kernel pipeline (outermost first) ------------------------------

    async def _fallback(self, call: NodeCall, trace: _Trace) -> Any:
        chain = self._user_chain(trace)
        fallback = call.spec.fallback
        if fallback is None:
            return await chain(call)
        try:
            return await chain(call)
        except FlowDefinitionError:
            raise
        except Exception as exc:
            record = ErrorRecord.from_exception(
                exc,
                attempts=trace.attempt,
                node_name=call.spec.name,
                node_path=call.node_path,
            )
        trace.fallback_used = True
        await self._emit(
            "node.fallback",
            call,
            None,
            {"started_at": trace.started},
            trace,
            error=record,
        )
        target = unwrap_callable(fallback)
        return await _run_with_context(
            replace(call, attempt=record.attempts, last_error=record),
            target,
            (record,) if call.spec.fallback_arity == 1 else (),
            {},
            is_async=is_async_callable(target),
        )

    def _user_chain(self, trace: _Trace) -> NextCall:
        async def kernel(call: NodeCall) -> Any:
            return await self._retry(call, trace)

        chain: NextCall = kernel
        for middleware in reversed(self._rt.middlewares):
            chain = _bind(middleware, chain)
        return chain

    async def _retry(self, call: NodeCall, trace: _Trace) -> Any:
        policy = call.spec.retry
        if policy is None:
            return await self._attempt(call)
        history: list[str] = []
        if policy.max_total is None:
            return await self._retry_loop(call, policy, trace, None, history)
        deadline = anyio.current_time() + policy.max_total
        result: Any = None
        with anyio.CancelScope(deadline=deadline) as scope:
            result = await self._retry_loop(call, policy, trace, deadline, history)
        if not scope.cancel_called:
            return result
        await anyio.lowlevel.checkpoint()  # an expired outer deadline wins
        budget = NodeTimeoutError(
            f"Node {call.spec.name!r} exceeded max_total={policy.max_total}s",
            timeout=policy.max_total,
            node_name=call.spec.name,
            node_path=call.node_path,
        )
        if len(history) < trace.attempt:
            history.append(
                f"#{trace.attempt} streamlet.exceptions.NodeTimeoutError: {budget}"
            )
        raise _exhausted(
            call,
            f"exceeded max_total={policy.max_total}s",
            trace.attempt,
            budget,
            history,
        )

    async def _retry_loop(
        self,
        call: NodeCall,
        policy: RetryPolicy,
        trace: _Trace,
        deadline: float | None,
        history: list[str],
    ) -> Any:
        last_error: ErrorRecord | None = None
        while True:
            try:
                attempt_call = replace(
                    call, attempt=trace.attempt, last_error=last_error
                )
                return await self._attempt(attempt_call)
            except Exception as exc:
                last_error = ErrorRecord.from_exception(
                    exc,
                    attempts=trace.attempt,
                    node_name=call.spec.name,
                    node_path=call.node_path,
                )
                history.append(
                    f"#{trace.attempt} {last_error.type_name}: {last_error.message}"
                )
                delay = _next_delay(call, policy, exc, trace.attempt, deadline, history)
            detail = {
                "started_at": trace.started,
                "next_attempt": trace.attempt + 1,
                "delay": delay,
            }
            await self._emit(
                "node.retrying", call, None, detail, trace, error=last_error
            )
            await anyio.sleep(delay)
            trace.attempt += 1

    async def _attempt(self, call: NodeCall) -> Any:
        timeout = call.spec.timeout
        if timeout is None:
            return await self._validated(call)
        result: Any = None
        with anyio.CancelScope(deadline=anyio.current_time() + timeout) as scope:
            result = await self._validated(call)
        if scope.cancel_called:
            await anyio.lowlevel.checkpoint()  # an expired outer deadline wins
            raise NodeTimeoutError(
                f"Node {call.spec.name!r} timed out "
                f"({timeout}s, attempt {call.attempt})",
                timeout=timeout,
                node_name=call.spec.name,
                node_path=call.node_path,
            )
        return result

    async def _validated(self, call: NodeCall) -> Any:
        spec = call.spec
        if not (self._rt.validate and spec.validate):
            return await self._dispatch(call)
        args, kwargs = validate_inputs(
            spec.fn,
            call.args,
            call.kwargs,
            node_name=spec.name,
            node_path=call.node_path,
        )
        frozen = freeze_mapping(kwargs, recursive=False)
        result = await self._dispatch(replace(call, args=args, kwargs=frozen))
        return validate_output(
            spec.fn, result, node_name=spec.name, node_path=call.node_path
        )

    async def _dispatch(self, call: NodeCall) -> Any:
        executor = self._select_executor(call.spec)
        if self._limiter is None:
            return await executor.execute(call)
        async with self._limiter:
            return await executor.execute(call)

    def _select_executor(self, spec: NodeSpec) -> NodeExecutor:
        if spec.tags:
            for executor in self._rt.executors:
                if spec.tags <= executor.tags:
                    return executor
            if self._rt.strict_tags:
                raise FlowDefinitionError(
                    f"No executor covers tags {sorted(spec.tags)} "
                    f"of node {spec.name!r}",
                    node_name=spec.name,
                )
        return self._rt.default_executor

    # --- events ------------------------------------------------------------

    async def _emit(
        self,
        kind: EventKind,
        call: NodeCall | None,
        t0: float | None = None,
        detail: Mapping[str, Any] | None = None,
        trace: _Trace | None = None,
        *,
        error: ErrorRecord | None = None,
        shield: bool = False,
    ) -> None:
        if not self._rt.events:
            return
        event = FlowEvent(
            kind=kind,
            run_id=self._run_id,
            flow_name=self._flow_name,
            timestamp=time.time(),
            node_path=call.node_path if call is not None else None,
            node_name=call.spec.name if call is not None else None,
            attempt=trace.attempt if trace is not None else (1 if call else None),
            duration_ms=None if t0 is None else (time.perf_counter() - t0) * 1000.0,
            detail=dict(detail or {}),
            error=error,
        )
        if not shield:
            for sink in self._rt.events:
                await _safe_emit(sink, event)
            return
        with anyio.CancelScope(shield=True):
            for sink in self._rt.events:
                with anyio.move_on_after(_CANCEL_EMIT_TIMEOUT):
                    await _safe_emit(sink, event)


def _bind(middleware: Middleware, call_next: NextCall) -> NextCall:
    async def step(call: NodeCall) -> Any:
        return await middleware(call, call_next)

    return step


def _next_delay(
    call: NodeCall,
    policy: RetryPolicy,
    exc: Exception,
    attempt: int,
    deadline: float | None,
    history: list[str],
) -> float:
    """Return the backoff before the next attempt, or raise to stop retrying."""
    if not policy.should_retry(exc) or policy.max_attempts == 1:
        raise exc
    if attempt >= policy.max_attempts:
        raise _exhausted(call, f"exhausted {attempt} attempts", attempt, exc, history)
    delay = policy.compute_delay(attempt)
    if deadline is not None and anyio.current_time() + delay >= deadline:
        raise _exhausted(
            call, f"exceeded max_total={policy.max_total}s", attempt, exc, history
        )
    return delay


def _exhausted(
    call: NodeCall,
    reason: str,
    attempt: int,
    last: Exception,
    history: Sequence[str],
) -> RetryExhaustedError:
    err = RetryExhaustedError(
        f"Node {call.spec.name!r} {reason}: {type(last).__name__}: {safe_str(last)}",
        attempts=attempt,
        last_exception=last,
        attempt_errors=tuple(history),
        node_name=call.spec.name,
        node_path=call.node_path,
    )
    err.__cause__ = last
    _attach_history_note(err, history)
    return err


def _attach_history_note(err: RetryExhaustedError, history: Sequence[str]) -> None:
    add_note = getattr(err, "add_note", None)
    if len(history) <= 1 or not callable(add_note):
        return
    if len(history) <= 10:
        lines = list(history)
    else:
        lines = [
            *history[:5],
            f"... ({len(history) - 10} more attempt(s) omitted)",
            *history[-5:],
        ]
    with contextlib.suppress(Exception):
        add_note("Attempt history:\n" + "\n".join(f"  {line}" for line in lines))


async def _safe_emit(sink: EventSink, event: FlowEvent) -> None:
    try:
        await sink.emit(event)
    except Exception:
        _LOGGER.warning(
            "EventSink %s failed on %s (run_id=%s)",
            type(sink).__name__,
            event.kind,
            event.run_id,
            exc_info=True,
        )


_RUNTIMES: ContextVar[tuple[Runtime, ...]] = ContextVar(
    "streamlet_runtimes", default=()
)
_ACTIVE_RUN_IDS: ContextVar[frozenset[str]] = ContextVar(
    "streamlet_active_run_ids", default=frozenset()
)
_DEFAULT_RUNTIME: Final = Runtime()

__all__ = ["Runtime", "current_runtime"]
