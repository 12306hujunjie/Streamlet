"""Layer 7b: Pure-DIP default AnyIO LocalRunner and per-run session engine.

Execution flows through three explicit layers:

1. :class:`~streamlet.runtime.Runtime` — composition root holding the active
   :class:`~streamlet.runners.FlowRunner`, assembling default middlewares,
   :class:`~streamlet.storage.MemoryStore`, and bound event sinks.
2. :class:`LocalRunner` — pure-DIP runner depending only on protocols
   (:class:`~streamlet.executors.NodeExecutor`,
   :class:`~streamlet.plugins.Middleware`,
   :class:`~streamlet.storage.StateStore`, and
   :class:`~streamlet.events.EventSink`) with zero imports of concrete
   middlewares, storage backends, event implementations, or serializers.
3. ``_LocalRunSession`` — implements :class:`~streamlet._session.RunSession`,
   executing leaf nodes through the middleware chain while composite nodes
   evaluate themselves directly.
"""

from __future__ import annotations

import functools
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import anyio

from streamlet import _helpers, _session, nodes
from streamlet._context import (
    NO_PIPE,
    FlowContext,
    NextCall,
    NodeCall,
    NodeContext,
    RunState,
    _CallTracker,
    _check_not_cancelled,
    _emit_event,
    _enter_active_run,
    _exit_active_run,
)
from streamlet._helpers import EMPTY_MAPPING, NodePath
from streamlet._session import EvalContext, _ParallelOutput
from streamlet.events.protocol import EventSink, FlowEvent
from streamlet.exceptions import (
    ErrorRecord,
    FlowDefinitionError,
    RetryExhaustedError,
    _error_record_from_exception,
)
from streamlet.executors import LocalExecutor, NodeExecutor
from streamlet.nodes import Flow
from streamlet.plugins.protocol import Middleware
from streamlet.spec import NodeSpec
from streamlet.storage.protocol import StateStore, _NamespacePinnable


@dataclass(frozen=True, slots=True)
class LocalRunner:
    """Default :class:`~streamlet.runners.FlowRunner` executing flows via ``anyio``.

    Follows strict Dependency Inversion: imports no concrete middleware classes,
    storage implementations, event sink implementations, or serializers. Default
    middlewares and :class:`~streamlet.storage.MemoryStore` are assembled and
    injected by :class:`~streamlet.runtime.Runtime`; direct ``LocalRunner()``
    instantiation runs with ``middlewares=()``, ``store=None``, and
    ``event_sink=None`` unless provided explicitly.
    """

    default_executor: NodeExecutor = field(default_factory=LocalExecutor)
    executors: tuple[NodeExecutor, ...] = ()
    middlewares: tuple[Middleware, ...] = ()
    concurrency: int | None = None
    strict_tags: bool = False
    store: StateStore | None = None
    event_sink: EventSink | None = None

    def __post_init__(self) -> None:
        _ensure_protocol(self.default_executor, NodeExecutor, "default_executor")
        normalized_executors = _normalize_executors(self.executors)
        normalized_middlewares = tuple(
            _ensure_protocol(mw, Middleware, "middleware") for mw in self.middlewares
        )
        validated_concurrency = (
            _helpers.validate_positive_int("concurrency", self.concurrency)
            if self.concurrency is not None
            else None
        )
        if self.store is not None:
            _ensure_protocol(self.store, StateStore, "store")
        if self.event_sink is not None:
            _ensure_protocol(self.event_sink, EventSink, "event_sink")
        object.__setattr__(self, "executors", normalized_executors)
        object.__setattr__(self, "middlewares", normalized_middlewares)
        object.__setattr__(self, "concurrency", validated_concurrency)
        object.__setattr__(
            self, "strict_tags", _helpers.validate_bool("strict_tags", self.strict_tags)
        )

    async def arun(
        self,
        flow: Flow[Any],
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Any:
        """Execute ``flow`` asynchronously and return its final value."""
        digest = nodes.structure_hash(flow)
        limiter = (
            anyio.CapacityLimiter(self.concurrency)
            if self.concurrency is not None
            else None
        )
        effective_run_id = run_id or uuid.uuid4().hex
        run_state = (
            RunState(self.store, effective_run_id) if self.store is not None else None
        )
        path_prefix, is_nested, run_token = _enter_active_run(effective_run_id)
        pinned_store: _NamespacePinnable | None = None
        pinned_ns = ""
        store_obj: object = self.store
        try:
            if run_state is not None and isinstance(store_obj, _NamespacePinnable):
                store_obj._pin_namespace(run_state.namespace)
                pinned_store = store_obj
                pinned_ns = run_state.namespace
            session = _LocalRunSession(
                run_id=effective_run_id,
                flow_name=flow_name or nodes.default_flow_name(flow),
                structure_hash=digest,
                metadata=_helpers.freeze_mapping(metadata),
                concurrency=self.concurrency,
                middleware_chain=self._build_chain(limiter),
                run_state=run_state,
                event_sink=self.event_sink,
                nested_prefix=(
                    _helpers.format_node_path(path_prefix) if is_nested else None
                ),
            )
            root_ctx = EvalContext(
                node_path=path_prefix,
                entry_args=tuple(args),
                entry_kwargs=_helpers.freeze_mapping(kwargs, recursive=False),
                is_entry=True,
            )
            return await session.eval_root(flow, root_ctx)
        finally:
            if pinned_store is not None:
                pinned_store._unpin_namespace(pinned_ns)
            _exit_active_run(run_token)

    def _select_executor(self, spec: NodeSpec) -> NodeExecutor:
        if not spec.tags:
            return self.default_executor
        best_executor: NodeExecutor | None = None
        best_rank: tuple[int, int] | None = None
        for executor in self.executors:
            rank = _match_executor_rank(spec.tags, executor.tags)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_executor = executor
                best_rank = rank
        if best_executor is not None:
            return best_executor
        if self.strict_tags:
            raise FlowDefinitionError(
                f"No executor matches {sorted(spec.tags)!r} for node {spec.name!r} "
                "(strict_tags=True); register a matching NodeExecutor or set "
                "strict_tags=False",
                node_name=spec.name,
            )
        return self.default_executor

    def _build_chain(self, limiter: anyio.CapacityLimiter | None) -> NextCall:
        async def _dispatch_to_executor(call: NodeCall) -> Any:
            executor = self._select_executor(call.spec)
            await _check_not_cancelled(call)
            if limiter is None:
                return await executor.execute(call)
            async with limiter:
                await _check_not_cancelled(call)
                return await executor.execute(call)

        if not self.middlewares:
            return _dispatch_to_executor
        return functools.reduce(
            lambda next_call, mw: functools.partial(_invoke_middleware, mw, next_call),
            reversed(self.middlewares),
            _dispatch_to_executor,
        )


@dataclass(slots=True)
class _LocalRunSession:
    """Per-run execution session implementing ``_session.RunSession``."""

    run_id: str
    flow_name: str
    structure_hash: str
    metadata: Mapping[str, Any]
    concurrency: int | None
    middleware_chain: NextCall
    run_state: RunState | None = None
    event_sink: EventSink | None = None
    nested_prefix: str | None = None

    @property
    def has_events(self) -> bool:
        return self.event_sink is not None

    def make_control_context(self, node_path: str) -> FlowContext:
        return FlowContext(
            run_id=self.run_id,
            name=self.flow_name,
            node=NodeContext(path=node_path),
            metadata=self.metadata,
            _state=self.run_state,
        )

    async def emit_control_event(
        self,
        kind: Literal[
            "route.decided",
            "parallel.started",
            "parallel.finished",
            "each.started",
            "each.finished",
            "loop.step",
        ],
        node_path: str,
        detail: Mapping[str, Any],
        *,
        duration_ms: float | None = None,
        shield: bool = False,
    ) -> None:
        if self.event_sink is None:
            return
        await _emit_event(
            self.event_sink,
            FlowEvent(
                kind=kind,
                run_id=self.run_id,
                flow_name=self.flow_name,
                timestamp=time.time(),
                node_path=node_path,
                duration_ms=duration_ms,
                detail=detail,
            ),
            shield=shield,
        )

    async def eval_root(self, root: Flow[Any], root_ctx: EvalContext) -> Any:
        """Evaluate ``root`` and unwrap internal pipe sentinels."""
        sink = self.event_sink
        if sink is None:
            return _session.unwrap_pipe(await root._eval(self, root_ctx))
        started_wall = time.time()
        started_ns = time.perf_counter_ns()
        nested = self.nested_prefix is not None
        await _emit_event(
            sink,
            FlowEvent(
                kind="flow.started",
                run_id=self.run_id,
                flow_name=self.flow_name,
                timestamp=started_wall,
                node_path=self.nested_prefix,
                detail={"nested": True} if nested else EMPTY_MAPPING,
            ),
        )
        try:
            result = _session.unwrap_pipe(await root._eval(self, root_ctx))
        except anyio.get_cancelled_exc_class():
            await _emit_event(
                sink,
                FlowEvent(
                    kind="flow.cancelled",
                    run_id=self.run_id,
                    flow_name=self.flow_name,
                    timestamp=time.time(),
                    node_path=self.nested_prefix,
                    duration_ms=(time.perf_counter_ns() - started_ns) / 1_000_000.0,
                    detail=_flow_detail({"started_at": started_wall}, nested),
                ),
                shield=True,
            )
            raise
        except Exception as exc:
            err_record = _error_record_from_exception(
                ErrorRecord, exc, seen=frozenset(), include_exception=False
            )
            await _emit_event(
                sink,
                FlowEvent(
                    kind="flow.failed",
                    run_id=self.run_id,
                    flow_name=self.flow_name,
                    timestamp=time.time(),
                    node_path=self.nested_prefix,
                    duration_ms=(time.perf_counter_ns() - started_ns) / 1_000_000.0,
                    detail=_flow_detail({"started_at": started_wall}, nested),
                    error=err_record,
                ),
            )
            raise
        await _emit_event(
            sink,
            FlowEvent(
                kind="flow.succeeded",
                run_id=self.run_id,
                flow_name=self.flow_name,
                timestamp=time.time(),
                node_path=self.nested_prefix,
                duration_ms=(time.perf_counter_ns() - started_ns) / 1_000_000.0,
                detail=_flow_detail(
                    {"started_at": started_wall, "output": result}, nested
                ),
            ),
        )
        return result

    async def run_leaf(
        self,
        spec: NodeSpec,
        node_path: NodePath,
        ctx: EvalContext,
    ) -> Any:
        rendered_path = _helpers.format_node_path(node_path)
        args, kwargs = _build_call_args(spec, ctx)
        node_cancel_event = threading.Event()
        sink = self.event_sink
        started_wall: float | None = None
        started_ns = 0
        tags_list: list[str] | None = None
        if sink is not None:
            started_wall = time.time()
            started_ns = time.perf_counter_ns()
            if spec.tags:
                tags_list = sorted(spec.tags)
        tracker = _CallTracker(attempt=1, started_at=started_wall)
        call = NodeCall(
            run_id=self.run_id,
            flow_name=self.flow_name,
            node_path=rendered_path,
            spec=spec,
            args=args,
            kwargs=kwargs,
            timeout=spec.timeout,
            retry=spec.retry,
            metadata=self.metadata,
            structure_hash=self.structure_hash,
            cancel_event=node_cancel_event,
            state=self.run_state,
            _tracker=tracker,
            _event_sink=sink,
        )
        if sink is not None and started_wall is not None:
            await _emit_event(
                sink,
                FlowEvent(
                    kind="node.started",
                    run_id=self.run_id,
                    flow_name=self.flow_name,
                    timestamp=started_wall,
                    node_path=rendered_path,
                    node_name=spec.name,
                    attempt=1,
                    detail=(
                        {"tags": tags_list} if tags_list is not None else EMPTY_MAPPING
                    ),
                ),
            )
        try:
            result = await self.middleware_chain(call)
        except anyio.get_cancelled_exc_class():
            node_cancel_event.set()
            if sink is not None:
                await _emit_event(
                    sink,
                    FlowEvent(
                        kind="node.cancelled",
                        run_id=self.run_id,
                        flow_name=self.flow_name,
                        timestamp=time.time(),
                        node_path=rendered_path,
                        node_name=spec.name,
                        attempt=tracker.attempt,
                        duration_ms=(time.perf_counter_ns() - started_ns) / 1_000_000.0,
                        detail={"started_at": started_wall},
                    ),
                    shield=True,
                )
            raise
        except Exception as exc:
            attempt = (
                exc.attempts
                if isinstance(exc, RetryExhaustedError) and exc.attempts is not None
                else tracker.attempt
            )
            _helpers.attach_streamlet_note(
                exc,
                node_name=spec.name,
                node_path=rendered_path,
                attempt=attempt,
                run_id=self.run_id,
            )
            if sink is not None:
                err_record = _error_record_from_exception(
                    ErrorRecord,
                    exc,
                    seen=frozenset(),
                    default_origin=(spec.name, rendered_path),
                    attempts=attempt,
                    include_exception=False,
                )
                await _emit_event(
                    sink,
                    FlowEvent(
                        kind="node.failed",
                        run_id=self.run_id,
                        flow_name=self.flow_name,
                        timestamp=time.time(),
                        node_path=rendered_path,
                        node_name=spec.name,
                        attempt=attempt,
                        duration_ms=(time.perf_counter_ns() - started_ns) / 1_000_000.0,
                        detail=_with_tags(
                            {
                                "started_at": started_wall,
                                "fallback_used": tracker.fallback_used,
                            },
                            tags_list,
                        ),
                        error=err_record,
                    ),
                )
            raise
        if sink is not None:
            await _emit_event(
                sink,
                FlowEvent(
                    kind="node.succeeded",
                    run_id=self.run_id,
                    flow_name=self.flow_name,
                    timestamp=time.time(),
                    node_path=rendered_path,
                    node_name=spec.name,
                    attempt=tracker.attempt,
                    duration_ms=(time.perf_counter_ns() - started_ns) / 1_000_000.0,
                    detail=_with_tags(
                        {
                            "started_at": started_wall,
                            "output": result,
                            "fallback_used": tracker.fallback_used,
                            "cached": tracker.cached,
                        },
                        tags_list,
                    ),
                ),
            )
        return result


# --- Internal Validation, Dispatch, and Call-Arity Helpers ---


def _flow_detail(detail: dict[str, Any], nested: bool) -> dict[str, Any]:
    if nested:
        detail["nested"] = True
    return detail


def _with_tags(detail: dict[str, Any], tags: list[str] | None) -> dict[str, Any]:
    if tags is not None:
        detail["tags"] = tags
    return detail


def _ensure_protocol(obj: Any, proto: type[Any], label: str) -> Any:
    if not isinstance(obj, proto):
        raise TypeError(f"{label} must implement {proto.__name__}")
    return obj


def _normalize_executors(
    executors: Sequence[NodeExecutor],
) -> tuple[NodeExecutor, ...]:
    normalized: list[NodeExecutor] = []
    for executor in executors:
        _ensure_protocol(executor, NodeExecutor, "executor")
        raw_tags = executor.tags
        if not isinstance(raw_tags, (frozenset, set)):
            raise TypeError(
                "executor.tags must be a frozenset[str] or set[str], "
                f"got {type(raw_tags).__name__}"
            )
        if not _helpers.normalize_tags(raw_tags):
            raise ValueError("Registered executor needs >= 1 tag; use default_executor")
        normalized.append(executor)
    return tuple(normalized)


async def _invoke_middleware(
    middleware: Middleware,
    call_next: NextCall,
    call: NodeCall,
) -> Any:
    return await middleware(call, call_next)


def _build_call_args(
    spec: NodeSpec, ctx: EvalContext
) -> tuple[tuple[Any, ...], Mapping[str, Any]]:
    arity = spec.call_arity
    if ctx.is_entry:
        if ctx.allow_ignoring_entry_args and not arity.has_any_params:
            return (), EMPTY_MAPPING
        return ctx.entry_args, ctx.entry_kwargs
    if arity.required_kwonly is not None:
        raise FlowDefinitionError(
            f"Node {spec.name!r} is missing required keyword-only argument "
            f"{arity.required_kwonly!r}; provide a default or pass data via ctx.state",
            node_name=spec.name,
        )
    if ctx.pipe is NO_PIPE:
        if arity.min_pos > 0:
            raise FlowDefinitionError(
                f"Node {spec.name!r} requires {arity.min_pos} arg(s), but has no "
                "upstream output; share cross-step data via ctx.state",
                node_name=spec.name,
            )
        return (), EMPTY_MAPPING
    if arity.max_pos == 0:
        return (), EMPTY_MAPPING
    if isinstance(ctx.pipe, _ParallelOutput):
        vals = ctx.pipe.values
        if arity.min_pos == len(vals) or arity.only_star_args:
            return vals, EMPTY_MAPPING
        if arity.accepts(1):
            return (vals,), EMPTY_MAPPING
        raise FlowDefinitionError(
            f"Node {spec.name!r} cannot accept parallel({len(vals)}): requires "
            f"{arity.min_pos} positional arg(s) (expected {len(vals)} to unpack, "
            "or 1 to receive the tuple)",
            node_name=spec.name,
        )
    if arity.accepts(1):
        return (ctx.pipe,), EMPTY_MAPPING
    raise FlowDefinitionError(
        f"Node {spec.name!r} requires {arity.min_pos} positional arg(s), "
        "but upstream produces a single value; pass extra data via ctx.state",
        node_name=spec.name,
    )


def _match_executor_rank(
    node_tags: frozenset[str], exec_tags: frozenset[str] | set[str]
) -> tuple[int, int] | None:
    if "*" not in exec_tags:
        if node_tags <= exec_tags:
            return (0, len(exec_tags) - len(node_tags))
        return None
    required = exec_tags - {"*"}
    if required <= node_tags:
        return (1, -len(required))
    return None


__all__ = ["LocalRunner"]
