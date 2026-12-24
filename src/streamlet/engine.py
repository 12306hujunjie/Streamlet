"""Flask-style microkernel execution engine for compiled Streamlet DAGs."""

from __future__ import annotations

import asyncio
import functools
import inspect
import itertools
import logging
import sys
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias, cast, get_args, get_origin

from . import ir
from .exceptions import (
    MaxStepsError,
    NodeValidationError,
    RetryExhaustedError,
    WiringError,
)
from .ir import (
    FallbackVertex,
    FlowGraph,
    GraphNode,
    GraphSpec,
    LoopVertex,
    MapVertex,
    NodeSpec,
    ParallelVertex,
    Result,
    RouteTransition,
    ScopeVertex,
    TaskVertex,
    _FlowLike,
    _NodeLike,
    build_node_signature,
    is_union_origin,
    merge_bound_call,
    next_vertex_id,
    normalize_tags,
    unwrap_annotated,
    wrap_result_annotation,
)
from .plugins import (
    ArtifactRef,
    ArtifactStore,
    InMemoryStore,
    LocalWorker,
    NextTaskCall,
    Observer,
    RetryMiddleware,
    StreamletPlugin,
    TaskContext,
    TaskEvent,
    TaskMiddleware,
    TaskSpec,
    TaskStatus,
    TimeoutMiddleware,
    ValidationMiddleware,
    Worker,
)
from .retry import validate_positive_int
from .wiring import (
    _LIST_AGG_ORIGINS,
    BindingSource,
    BoundValueSource,
    DependsSource,
    EntryInputSource,
    FallbackErrorSource,
    PipeAggregateSource,
    PipeSource,
    PipeUnpackSource,
    _ExecutionPlan,
    _FallbackPlan,
    _LoopPlan,
    _MapPlan,
    _ScopePlan,
    _unwrap_until_spec,
    compile_wiring,
    resolve_unresolved_depends,
)

if TYPE_CHECKING:
    from .flow import Flow, Node

__all__ = ["Engine"]

logger = logging.getLogger(__name__)


class _UnsetType:
    """Private sentinel class for omitted optional fields."""


_UNSET = _UnsetType()
_DEFAULT_ROUTE_KEY = object()
_PASSTHROUGH_ERRORS: tuple[type[Exception], ...] = (WiringError, MaxStepsError)
_VAR_PARAM_KINDS: tuple[inspect._ParameterKind, ...] = (
    inspect.Parameter.VAR_POSITIONAL,
    inspect.Parameter.VAR_KEYWORD,
)


@dataclass(frozen=True)
class _RawValue:
    """Internal wrapper indicating a terminal task skipped ``store.put``."""

    value: Any


@dataclass(frozen=True)
class _ParallelOutput:
    """Internal wrapper carrying branch artifacts from a ``ParallelVertex``."""

    items: tuple[Any, ...]


class _StepCounter:
    """Counts only ``loop`` iterations and dynamic subflow expansions."""

    def __init__(self, max_steps: int) -> None:
        self._max_steps = max_steps
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    def increment(self, node_name: str | None = None) -> int:
        self._count += 1
        if self._count > self._max_steps:
            raise MaxStepsError(
                f"Execution exceeded max_steps limit of {self._max_steps}",
                node_name=node_name,
                steps=self._count,
                max_steps=self._max_steps,
            )
        return self._count


@dataclass(frozen=True)
class _NoPipe:
    """No upstream pipe value is active on the current edge."""


@dataclass(frozen=True)
class _SinglePipe:
    """Single upstream artifact passed across the current edge."""

    artifact: Any


@dataclass(frozen=True)
class _ParallelPipe:
    """Tuple of branch artifacts passed from a ``ParallelVertex``."""

    artifacts: tuple[Any, ...]


_PipeValue: TypeAlias = _NoPipe | _SinglePipe | _ParallelPipe
_NO_PIPE = _NoPipe()


@dataclass
class _RunScope:
    """Per-graph-call execution state with decoupled lifecycles.

    - ``frame_inputs``: activation frame local to the current ``GraphSpec``
      call (never inherited by child subgraphs).
    - ``node_artifacts``: ``Depends`` upstream node result cache.
    - ``pipe``: explicit edge pipe value (``_NoPipe | _SinglePipe | _ParallelPipe``).
    - ``fallback_error``: exception injected strictly into the immediate
      ``fallback`` branch frame.
    """

    frame_inputs: dict[str, Any] = field(default_factory=dict)
    node_artifacts: dict[int, Any] = field(default_factory=dict)
    pipe: _PipeValue = _NO_PIPE
    fallback_error: Exception | None = None

    def child_frame(
        self,
        frame_inputs: dict[str, Any] | None = None,
        *,
        pipe: _PipeValue = _NO_PIPE,
        fallback_error: Exception | None = None,
    ) -> _RunScope:
        """Create a fresh activation frame for a child ``GraphSpec`` call."""
        return _RunScope(
            frame_inputs=dict(frame_inputs) if frame_inputs is not None else {},
            node_artifacts=dict(self.node_artifacts),
            pipe=pipe,
            fallback_error=fallback_error,
        )

    def branch_scope(
        self,
        *,
        fallback_error: Exception | None | _UnsetType = _UNSET,
    ) -> _RunScope:
        """Clone this frame for a sibling/primary/fallback branch in the same graph."""
        return _RunScope(
            frame_inputs=dict(self.frame_inputs),
            node_artifacts=dict(self.node_artifacts),
            pipe=self.pipe,
            fallback_error=(
                self.fallback_error
                if isinstance(fallback_error, _UnsetType)
                else fallback_error
            ),
        )


@dataclass
class _Runtime:
    engine: Engine
    run_id: str
    step_counter: _StepCounter
    artifact_seq: Iterator[int] = field(default_factory=lambda: itertools.count(1))
    item_index: int | None = None
    iteration: int | None = None
    terminal_skip_put_id: str | None = None

    def next_store_key(self, vertex_id: str, name: str) -> str:
        """Allocate a unique immutable per-run SSA key for ``store.put``."""
        return f"{next(self.artifact_seq)}:{vertex_id}:{name}"

    def with_context(
        self,
        *,
        item_index: int | None | _UnsetType = _UNSET,
        iteration: int | None | _UnsetType = _UNSET,
        terminal_skip_put_id: str | None | _UnsetType = _UNSET,
    ) -> _Runtime:
        return _Runtime(
            engine=self.engine,
            run_id=self.run_id,
            step_counter=self.step_counter,
            artifact_seq=self.artifact_seq,
            item_index=(
                self.item_index if isinstance(item_index, _UnsetType) else item_index
            ),
            iteration=(
                self.iteration if isinstance(iteration, _UnsetType) else iteration
            ),
            terminal_skip_put_id=(
                self.terminal_skip_put_id
                if isinstance(terminal_skip_put_id, _UnsetType)
                else terminal_skip_put_id
            ),
        )

    async def emit_task_event(self, event: TaskEvent) -> None:
        await self.engine._emit_observer_hook("on_task_event", event)

    async def emit_status(
        self,
        task_id: str,
        node_name: str,
        status: TaskStatus,
        *,
        tags: frozenset[str] = frozenset(),
        attempt: int = 1,
        duration_ms: float = 0.0,
        error: str | None = None,
    ) -> None:
        await self.emit_task_event(
            TaskEvent(
                run_id=self.run_id,
                task_id=task_id,
                node_name=node_name,
                status=status,
                tags=tags,
                attempt=attempt,
                duration_ms=duration_ms,
                error=error,
                item_index=self.item_index,
                iteration=self.iteration,
            )
        )


def _format_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _elapsed_ms(start: float) -> float:
    return max(0.0, (time.perf_counter() - start) * 1000.0)


def _ensure_protocol(obj: Any, proto: type[Any], label: str) -> Any:
    if not isinstance(obj, proto):
        raise TypeError(
            f"{label} must implement {proto.__name__}, got {type(obj).__name__}"
        )
    return obj


async def _invoke_middleware(
    mw: TaskMiddleware,
    call_next: NextTaskCall,
    task: TaskSpec,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    ctx: TaskContext,
) -> Any:
    return await mw(call_next, task, args, kwargs, ctx)


def _record_cleanup_error(primary_exc: BaseException, cleanup_exc: Exception) -> None:
    if sys.version_info >= (3, 11):
        primary_exc.add_note(
            f"Sibling task cleanup error: {type(cleanup_exc).__name__}: {cleanup_exc}"
        )
    else:
        logger.exception("Sibling task cleanup error", exc_info=cleanup_exc)


async def _run_concurrent_tasks(coros: Sequence[Awaitable[Any]]) -> tuple[Any, ...]:
    tasks: list[asyncio.Task[Any]] = [asyncio.ensure_future(coro) for coro in coros]
    primary_exc: BaseException | None = None
    pending: list[asyncio.Task[Any]] = []
    try:
        results = await asyncio.gather(*tasks)
        return tuple(results)
    except BaseException as exc:
        primary_exc = exc
        pending = [t for t in tasks if not t.done()]
        for task in pending:
            task.cancel()

    cleanup_results = (
        await asyncio.gather(*pending, return_exceptions=True) if pending else ()
    )
    for item in cleanup_results:
        if isinstance(item, (KeyboardInterrupt, SystemExit)):
            raise item
        if isinstance(item, Exception):
            _record_cleanup_error(primary_exc, item)
    raise primary_exc


def _collect_from_task(
    vertex: TaskVertex, out: list[tuple[str, str, frozenset[str]]]
) -> None:
    out.append((vertex.id, vertex.spec.name, vertex.spec.tags))


def _collect_from_scope(
    vertex: ScopeVertex, out: list[tuple[str, str, frozenset[str]]]
) -> None:
    out.extend(_collect_vertices_by_ids(vertex.body, tuple(vertex.body.vertices)))


def _collect_from_parallel(
    vertex: ParallelVertex, out: list[tuple[str, str, frozenset[str]]]
) -> None:
    for branch in vertex.branches:
        out.extend(_collect_vertices_by_ids(branch, tuple(branch.vertices)))


def _collect_from_map(
    vertex: MapVertex, out: list[tuple[str, str, frozenset[str]]]
) -> None:
    out.extend(_collect_vertices_by_ids(vertex.body, tuple(vertex.body.vertices)))


def _collect_from_loop(
    vertex: LoopVertex, out: list[tuple[str, str, frozenset[str]]]
) -> None:
    out.extend(_collect_vertices_by_ids(vertex.body, tuple(vertex.body.vertices)))


def _collect_from_fallback(
    vertex: FallbackVertex, out: list[tuple[str, str, frozenset[str]]]
) -> None:
    out.extend(_collect_vertices_by_ids(vertex.primary, tuple(vertex.primary.vertices)))
    out.extend(
        _collect_vertices_by_ids(vertex.fallback, tuple(vertex.fallback.vertices))
    )


_VERTEX_COLLECTORS: dict[
    type[Any],
    Callable[[Any, list[tuple[str, str, frozenset[str]]]], None],
] = {
    TaskVertex: _collect_from_task,
    ScopeVertex: _collect_from_scope,
    ParallelVertex: _collect_from_parallel,
    MapVertex: _collect_from_map,
    LoopVertex: _collect_from_loop,
    FallbackVertex: _collect_from_fallback,
}


def _collect_vertices_by_ids(
    graph: GraphSpec,
    vertex_ids: Iterable[str],
) -> list[tuple[str, str, frozenset[str]]]:
    collected: list[tuple[str, str, frozenset[str]]] = []
    seen: set[str] = set()
    for vid in vertex_ids:
        if vid in seen:
            continue
        seen.add(vid)
        vertex = graph.vertices.get(vid)
        if vertex is None:
            continue
        collector = _VERTEX_COLLECTORS.get(type(vertex))
        if collector is not None:
            collector(vertex, collected)
    return collected


def _reachable_from(plan: _ExecutionPlan, start_id: str) -> set[str]:
    visited: set[str] = {start_id}
    queue: deque[str] = deque([start_id])
    while queue:
        cur = queue.popleft()
        nxt = plan.next_edges.get(cur)
        if nxt is not None and nxt not in visited:
            visited.add(nxt)
            queue.append(nxt)
            continue
        route = plan.route_edges.get(cur)
        if route is None:
            continue
        targets = list(route.cases.values())
        if route.default_id is not None:
            targets.append(route.default_id)
        for tgt in targets:
            if tgt not in visited:
                visited.add(tgt)
                queue.append(tgt)
    return visited


def _match_fallback_exception(
    exc: Exception,
    exc_types: tuple[type[Exception], ...],
) -> Exception | None:
    if isinstance(exc, exc_types):
        return exc
    if (
        isinstance(exc, RetryExhaustedError)
        and exc.last_exception is not None
        and isinstance(exc.last_exception, exc_types)
    ):
        return exc.last_exception
    return None


def _get_or_compile_flow(target: _FlowLike) -> tuple[FlowGraph, _ExecutionPlan]:
    cached_graph = getattr(target, "_flow_graph", None)
    cached_plan = getattr(target, "_plan", None)
    if isinstance(cached_graph, FlowGraph) and isinstance(cached_plan, _ExecutionPlan):
        return cached_graph, cached_plan
    return compile_wiring(target._graph_spec)


def _single_node_flow_graph(vid: str, spec: NodeSpec) -> FlowGraph:
    node = GraphNode(
        id=vid,
        name=spec.name,
        kind="subflow" if spec.output.is_subflow else "task",
        tags=spec.tags,
        retry=spec.retry,
        timeout=spec.timeout,
        parent_id=None,
        try_mode=spec.try_mode,
    )
    return FlowGraph(
        name=spec.name,
        entry_id=vid,
        output_ids=(vid,),
        nodes=(node,),
        edges=(),
    )


def _build_task_spec(vertex_id: str, spec: NodeSpec) -> TaskSpec:
    return TaskSpec(
        id=vertex_id,
        name=spec.name,
        fn=spec.fn,
        kind=spec.kind,
        signature=build_node_signature(spec),
        output_type=spec.output.annotation,
        tags=spec.tags,
        retry=spec.retry,
        timeout=spec.timeout,
        is_subflow=spec.output.is_subflow,
    )


def _commit_scope(target: _RunScope, source: _RunScope) -> None:
    target.node_artifacts.update(source.node_artifacts)
    target.pipe = source.pipe
    target.fallback_error = None


def _unwrap_raw(value: Any) -> Any:
    return value.value if isinstance(value, _RawValue) else value


def _collect_pos_only_args(
    spec: NodeSpec,
    resolved: dict[str, Any],
) -> tuple[list[Any], set[str]]:
    pos_only_params = [
        p for p in spec.params if p.param_kind == inspect.Parameter.POSITIONAL_ONLY
    ]
    last_pos_idx = max(
        (idx for idx, p in enumerate(pos_only_params) if p.name in resolved),
        default=-1,
    )
    pos_args = [
        resolved.get(p.name, p.default)
        for idx, p in enumerate(pos_only_params)
        if idx <= last_pos_idx
    ]
    return pos_args, {p.name for p in pos_only_params}


def _build_call_args_from_values(
    spec: NodeSpec,
    resolved: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    pos_args, regular_names = _collect_pos_only_args(spec, resolved)
    kw_args: dict[str, Any] = {}
    for p in spec.params:
        if p.param_kind in _VAR_PARAM_KINDS or p.name in regular_names:
            continue
        regular_names.add(p.name)
        if p.name in resolved:
            kw_args[p.name] = resolved[p.name]
    for key, val in spec.bound_kwargs.items():
        if key not in regular_names:
            kw_args[key] = val
    return tuple(pos_args), kw_args


def _validate_map_input_runtime(items_val: Any, map_name: str) -> list[Any]:
    if isinstance(items_val, (str, bytes, bytearray, Mapping)) or not isinstance(
        items_val, Iterable
    ):
        raise WiringError(
            f"Map input for {map_name!r} must be a non-string, non-mapping iterable, "
            f"got {type(items_val).__name__}"
        )
    return list(items_val)


def _select_route_target(
    route_key: Any,
    trans: RouteTransition,
) -> tuple[object, str]:
    try:
        matched = route_key in trans.cases
    except TypeError as exc:
        raise WiringError(
            f"Route key {route_key!r} of type {type(route_key).__name__} is unhashable"
        ) from exc
    if matched:
        return route_key, trans.cases[route_key]
    if trans.default_id is not None:
        return _DEFAULT_ROUTE_KEY, trans.default_id
    raise WiringError(
        f"Route key {route_key!r} did not match any case and no default branch exists"
    )


def _type_hint_or_any(tp: Any) -> Any:
    return Any if tp is inspect.Parameter.empty else tp


def _param_hint_maps(
    sig: inspect.Signature,
) -> tuple[list[Any], dict[str, Any], Any, Any]:
    pos_hints: list[Any] = []
    kw_hints: dict[str, Any] = {}
    var_pos_hint: Any = Any
    var_kw_hint: Any = Any
    for param in sig.parameters.values():
        hint = _type_hint_or_any(param.annotation)
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            pos_hints.append(hint)
        if param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            kw_hints[param.name] = hint
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            var_pos_hint = hint
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            var_kw_hint = hint
    return pos_hints, kw_hints, var_pos_hint, var_kw_hint


def _unwrap_optional(type_hint: Any) -> Any:
    base = unwrap_annotated(type_hint)
    if not is_union_origin(get_origin(base)):
        return base
    non_none = [
        arg for arg in get_args(base) if unwrap_annotated(arg) is not type(None)
    ]
    return unwrap_annotated(non_none[0]) if len(non_none) == 1 else base


def _expects_artifact_ref(type_hint: Any) -> bool:
    base = unwrap_annotated(type_hint)
    if base is ArtifactRef:
        return True
    if not is_union_origin(get_origin(base)):
        return False
    non_none = [
        unwrapped
        for arg in get_args(base)
        if (unwrapped := unwrap_annotated(arg)) is not type(None)
    ]
    return bool(non_none) and all(arg is ArtifactRef for arg in non_none)


def _map_over_hint(map_plan: _MapPlan) -> Any:
    return next(
        (
            _type_hint_or_any(p.annotation)
            for p in map_plan.body_plan.entry_params
            if p.name == map_plan.over_param
        ),
        Any,
    )


def _aggregate_elem_hint(type_hint: Any, index: int, count: int) -> Any:
    base = _unwrap_optional(type_hint)
    origin = get_origin(base)
    args = get_args(base)
    if not args:
        return Any
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return args[0]
        return args[index] if len(args) == count else Any
    return args[0] if origin in _LIST_AGG_ORIGINS else Any


def _initial_loop_artifact(loop_plan: _LoopPlan, scope: _RunScope) -> Any:
    if loop_plan.uses_pipe:
        return scope.pipe.artifact if isinstance(scope.pipe, _SinglePipe) else _UNSET
    if loop_plan.carry_port is not None:
        return scope.frame_inputs.get(loop_plan.carry_port.name, _UNSET)
    return _UNSET


class Engine:
    """Flask-style microkernel executing compiled Streamlet DAGs via 4 slots.

    Slots:
        1. :class:`ArtifactStore` (``set_store``, default :class:`InMemoryStore`).
        2. :class:`Worker` (``add_worker``, default :class:`LocalWorker`).
        3. :class:`TaskMiddleware` (``add_middleware``, FIFO outside defaults).
        4. :class:`Observer` (``add_observer``, exception-isolated hooks).
    """

    def __init__(
        self,
        *,
        workers: Sequence[Worker] | None = None,
        default_worker: Worker | None = None,
        store: ArtifactStore | None = None,
        middlewares: Sequence[TaskMiddleware] | None = None,
        observers: Sequence[Observer] | None = None,
        plugins: Sequence[StreamletPlugin] | None = None,
        use_defaults: bool = True,
        strict_tags: bool = False,
        max_steps: int = 10_000,
    ) -> None:
        self.extensions: dict[str, Any] = {}
        self._max_steps = validate_positive_int("max_steps", max_steps)
        self._use_defaults = bool(use_defaults)
        self._strict_tags = bool(strict_tags)
        self._default_worker: Worker = (
            _ensure_protocol(default_worker, Worker, "default_worker")
            if default_worker is not None
            else LocalWorker()
        )
        self._store: ArtifactStore = (
            _ensure_protocol(store, ArtifactStore, "store")
            if store is not None
            else InMemoryStore()
        )
        self._default_middlewares: tuple[TaskMiddleware, ...] = (
            (ValidationMiddleware(), TimeoutMiddleware(), RetryMiddleware())
            if self._use_defaults
            else ()
        )
        self._workers: list[tuple[Worker, frozenset[str]]] = []
        self._middlewares: list[TaskMiddleware] = []
        self._observers: list[Observer] = []
        self._plugins: list[StreamletPlugin] = []

        for worker in workers or ():
            self.add_worker(worker)
        for mw in middlewares or ():
            self.add_middleware(mw)
        for observer in observers or ():
            self.add_observer(observer)
        for plugin in plugins or ():
            self.register_plugin(plugin)

    @property
    def workers(self) -> tuple[Worker, ...]:
        """Registered tag-matched workers in registration order."""
        return tuple(worker for worker, _ in self._workers)

    @property
    def default_worker(self) -> Worker:
        """Fallback worker for untagged tasks (and unmatched when not strict)."""
        return self._default_worker

    @property
    def store(self) -> ArtifactStore:
        """Configured artifact store."""
        return self._store

    @property
    def middlewares(self) -> tuple[TaskMiddleware, ...]:
        """Mounted middleware stack in FIFO outer-to-inner execution order."""
        return (*self._middlewares, *self._default_middlewares)

    @property
    def observers(self) -> tuple[Observer, ...]:
        """Registered lifecycle observers."""
        return tuple(self._observers)

    @property
    def plugins(self) -> tuple[StreamletPlugin, ...]:
        """Registered plugins whose ``init_engine`` completed successfully."""
        return tuple(self._plugins)

    @property
    def strict_tags(self) -> bool:
        """Whether unmatched tagged tasks raise :class:`WiringError`."""
        return self._strict_tags

    @property
    def max_steps(self) -> int:
        """Maximum combined loop iterations and dynamic subflow expansions."""
        return self._max_steps

    def register_plugin(self, plugin: StreamletPlugin) -> None:
        """Validate and initialize a :class:`StreamletPlugin` on this engine.

        Records ``plugin`` only after ``plugin.init_engine(self)`` succeeds.
        """
        _ensure_protocol(plugin, StreamletPlugin, "plugin")
        plugin.init_engine(self)
        self._plugins.append(plugin)

    def add_worker(
        self,
        worker: Worker,
        tags: Iterable[str] | str | None = None,
    ) -> None:
        """Register a tag-matched worker.

        Uses ``worker.tags`` when ``tags`` is ``None``; otherwise overrides with
        ``tags`` so untagged third-party adapters can be mounted explicitly.

        Raises:
            TypeError: If ``worker`` does not implement :class:`Worker`.
            ValueError: If the effective tag set is empty.
        """
        _ensure_protocol(worker, Worker, "worker")
        effective_tags = (
            normalize_tags(worker.tags) if tags is None else normalize_tags(tags)
        )
        if not effective_tags:
            raise ValueError(
                "Registered worker must declare at least one non-empty tag"
            )
        self._workers.append((worker, effective_tags))

    def set_store(self, store: ArtifactStore) -> None:
        """Replace the engine's :class:`ArtifactStore`."""
        self._store = _ensure_protocol(store, ArtifactStore, "store")

    def add_middleware(self, middleware: TaskMiddleware) -> None:
        """Append a custom :class:`TaskMiddleware` in FIFO order outside defaults.

        Raises:
            ValueError: If ``use_defaults=True`` and a built-in
                :class:`RetryMiddleware` is supplied (prevents double retries).
        """
        _ensure_protocol(middleware, TaskMiddleware, "middleware")
        if self._use_defaults and isinstance(middleware, RetryMiddleware):
            raise ValueError(
                "RetryMiddleware is already mounted when use_defaults=True; "
                "pass use_defaults=False to install a custom RetryMiddleware"
            )
        self._middlewares.append(middleware)

    def add_observer(self, observer: Observer) -> None:
        """Register a lifecycle :class:`Observer`."""
        self._observers.append(_ensure_protocol(observer, Observer, "observer"))

    def run(
        self,
        target: Flow[Any] | Node[Any, Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Execute a :class:`Flow` or :class:`Node` synchronously.

        Raises:
            RuntimeError: If called while an asyncio event loop is already running.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.arun(target, *args, **kwargs))
        raise RuntimeError(
            "Engine.run() cannot be called inside a running event loop; "
            "use 'await engine.arun(...)' instead"
        )

    async def arun(
        self,
        target: Flow[Any] | Node[Any, Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Execute a :class:`Flow` or :class:`Node` asynchronously."""
        if isinstance(target, _NodeLike):
            return await self._arun_node(target, args, kwargs)
        if isinstance(target, _FlowLike):
            return await self._arun_flow(target, args, kwargs)
        raise TypeError(
            f"Engine.arun() expects a Flow or Node, got {type(target).__name__}"
        )

    async def _arun_node(
        self,
        target: _NodeLike,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        spec = target.spec
        vid = next_vertex_id("n")
        flow_graph = _single_node_flow_graph(vid, spec)
        run_id = uuid.uuid4().hex
        runtime = _Runtime(
            engine=self,
            run_id=run_id,
            step_counter=_StepCounter(self._max_steps),
        )
        flow_error: BaseException | None = None
        try:
            await self._emit_observer_hook("on_flow_start", run_id, flow_graph)
            merged_args, merged_kwargs = merge_bound_call(spec, args, kwargs)
            result = await self._execute_task(
                runtime,
                vid,
                spec,
                merged_args,
                merged_kwargs,
            )
            return _unwrap_raw(result)
        except BaseException as exc:
            flow_error = exc
            raise
        finally:
            await self._emit_observer_hook(
                "on_flow_end", run_id, flow_graph, flow_error, delay_cancel=True
            )

    async def _arun_flow(
        self,
        target: _FlowLike,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        flow_graph, plan = _get_or_compile_flow(target)
        # Enforce two-stage Depends before on_flow_start and execution step 0.
        resolve_unresolved_depends(plan)
        bound = plan.signature.bind(*args, **kwargs)
        # Keep only explicit caller arguments so each node/fallback keeps its
        # own default unless a required fallback parameter falls back to primary.
        run_id = uuid.uuid4().hex
        runtime = _Runtime(
            engine=self,
            run_id=run_id,
            step_counter=_StepCounter(self._max_steps),
        )
        scope = _RunScope(frame_inputs=dict(bound.arguments))
        flow_error: BaseException | None = None
        try:
            await self._emit_observer_hook("on_flow_start", run_id, flow_graph)
            raw_out = await self._execute_graph(runtime, plan, scope)
            return await self._finalize_output(raw_out)
        except BaseException as exc:
            flow_error = exc
            raise
        finally:
            await self._emit_observer_hook(
                "on_flow_end", run_id, flow_graph, flow_error, delay_cancel=True
            )

    def _select_worker(self, task: TaskSpec) -> Worker:
        if not task.tags:
            return self._default_worker
        best_worker: Worker | None = None
        best_slack = -1
        for worker, worker_tags in self._workers:
            if task.tags <= worker_tags:
                slack = len(worker_tags) - len(task.tags)
                if best_worker is None or slack < best_slack:
                    best_worker = worker
                    best_slack = slack
        if best_worker is not None:
            return best_worker
        if self._strict_tags:
            raise WiringError(
                f"No worker matches required tags {sorted(task.tags)!r} "
                f"for node {task.name!r}",
                node_name=task.name,
            )
        return self._default_worker

    def _build_chain(self) -> NextTaskCall:
        async def _terminal(
            task: TaskSpec,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            ctx: TaskContext,
        ) -> Any:
            worker = self._select_worker(task)
            return await worker.execute(task, args, kwargs, ctx)

        stack = (*self._middlewares, *self._default_middlewares)
        return functools.reduce(
            lambda nxt, mw: functools.partial(_invoke_middleware, mw, nxt),
            reversed(stack),
            _terminal,
        )

    async def _deref(self, value: Any, *, type_hint: Any = Any) -> Any:
        if isinstance(value, ArtifactRef):
            if _expects_artifact_ref(type_hint):
                return value
            return await self._store.get(value, type_hint=_type_hint_or_any(type_hint))
        return value

    async def _deref_call_args(
        self,
        sig: inspect.Signature,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        pos_hints, kw_hints, var_pos_hint, var_kw_hint = _param_hint_maps(sig)
        pos_list: list[Any] = [
            await self._deref(
                val,
                type_hint=pos_hints[idx] if idx < len(pos_hints) else var_pos_hint,
            )
            for idx, val in enumerate(args)
        ]
        deref_kw = {
            name: await self._deref(val, type_hint=kw_hints.get(name, var_kw_hint))
            for name, val in kwargs.items()
        }
        return tuple(pos_list), deref_kw

    async def _materialize(self, value: Any, *, type_hint: Any = Any) -> Any:
        unwrapped = _unwrap_raw(value)
        if isinstance(unwrapped, _ParallelOutput):
            return tuple([await self._materialize(item) for item in unwrapped.items])
        if isinstance(unwrapped, ArtifactRef):
            return await self._deref(unwrapped, type_hint=type_hint)
        return unwrapped

    async def _finalize_output(self, raw_out: Any) -> Any:
        unwrapped = _unwrap_raw(raw_out)
        if isinstance(unwrapped, _ParallelOutput):
            return tuple([await self._materialize(item) for item in unwrapped.items])
        return unwrapped

    async def _emit_observer_hook(
        self,
        hook_name: str,
        *args: Any,
        delay_cancel: bool = False,
    ) -> None:
        pending_cancel: asyncio.CancelledError | None = None
        for observer in self._observers:
            hook = getattr(observer, hook_name)
            try:
                res = hook(*args)
                if inspect.isawaitable(res):
                    await res
            except asyncio.CancelledError as exc:
                if not delay_cancel:
                    raise
                if pending_cancel is None:
                    pending_cancel = exc
            except Exception:
                logger.exception(
                    "Observer %s.%s raised an exception",
                    type(observer).__name__,
                    hook_name,
                )
        if pending_cancel is not None:
            raise pending_cancel

    async def _emit_skipped(
        self,
        runtime: _Runtime,
        graph: GraphSpec,
        vertex_ids: Iterable[str],
    ) -> None:
        for vid, name, tags in _collect_vertices_by_ids(graph, vertex_ids):
            await runtime.emit_status(vid, name, TaskStatus.SKIPPED, tags=tags)

    async def _resolve_source(
        self,
        source: BindingSource,
        scope: _RunScope,
        type_hint: Any,
        consumer_name: str,
    ) -> Any:
        resolver = _SOURCE_RESOLVERS.get(type(source))
        if resolver is None:
            raise WiringError(f"Unsupported binding source: {type(source).__name__}")
        return await resolver(self, source, scope, type_hint, consumer_name)

    async def _resolve_bindings(
        self,
        bindings: Mapping[str, BindingSource],
        scope: _RunScope,
        params_by_name: Mapping[str, Any],
        consumer_name: str,
    ) -> dict[str, Any]:
        resolved: dict[str, Any] = {}
        for name, source in bindings.items():
            hint = params_by_name.get(name, Any)
            val = await self._resolve_source(source, scope, hint, consumer_name)
            if val is not _UNSET:
                resolved[name] = val
        return resolved

    async def _run_dynamic_subflow(
        self,
        runtime: _Runtime,
        spec: NodeSpec,
        sub_plan: _ExecutionPlan,
    ) -> Any:
        runtime.step_counter.increment(node_name=spec.name)
        sub_scope = _RunScope()
        sub_runtime = runtime.with_context(terminal_skip_put_id=None)
        raw_sub = await self._execute_graph(sub_runtime, sub_plan, sub_scope)
        return await self._finalize_output(raw_sub)

    async def _persist_task_output(
        self,
        runtime: _Runtime,
        vertex_id: str,
        spec: NodeSpec,
        result: Any,
        *,
        skip_store_put: bool,
        type_hint: Any,
    ) -> Any:
        if isinstance(result, ArtifactRef):
            return result
        if skip_store_put:
            return _RawValue(result)
        return await self._store.put(
            result,
            run_id=runtime.run_id,
            key=runtime.next_store_key(vertex_id, spec.name),
            type_hint=_type_hint_or_any(type_hint),
        )

    async def _execute_subflow_output(
        self,
        runtime: _Runtime,
        vertex_id: str,
        spec: NodeSpec,
        subflow_obj: _FlowLike,
        *,
        skip_store_put: bool,
    ) -> Any:
        _, sub_plan = _get_or_compile_flow(subflow_obj)
        resolve_unresolved_depends(sub_plan)
        req_entry = [p.name for p in sub_plan.entry_params if not p.has_default]
        if req_entry:
            raise WiringError(
                f"Dynamic subflow returned by {spec.name!r} must not require "
                f"unbound entry parameter(s) {req_entry!r}",
                node_name=spec.name,
            )
        sub_out = await self._run_dynamic_subflow(runtime, spec, sub_plan)
        return await self._persist_task_output(
            runtime,
            vertex_id,
            spec,
            sub_out,
            skip_store_put=skip_store_put,
            type_hint=spec.output.subflow_output_type,
        )

    async def _execute_task(
        self,
        runtime: _Runtime,
        vertex_id: str,
        spec: NodeSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        skip_store_put: bool = False,
    ) -> Any:
        task_spec = _build_task_spec(vertex_id, spec)
        attempt_box = [1]

        def _record_attempt(attempt_num: int) -> None:
            attempt_box[0] = attempt_num

        ctx = TaskContext(
            run_id=runtime.run_id,
            task_id=vertex_id,
            store=self._store,
            attempt=1,
            cancel_event=None,
            metadata={},
            item_index=runtime.item_index,
            iteration=runtime.iteration,
            emit=runtime.emit_task_event,
            record_attempt=_record_attempt,
        )
        await runtime.emit_status(
            vertex_id, spec.name, TaskStatus.QUEUED, tags=spec.tags
        )
        t0 = time.perf_counter()
        await runtime.emit_status(
            vertex_id, spec.name, TaskStatus.RUNNING, tags=spec.tags
        )
        try:
            call_args, call_kwargs = await self._deref_call_args(
                task_spec.signature, args, kwargs
            )
            chain = self._build_chain()
            raw_result = await chain(task_spec, call_args, call_kwargs, ctx)
            if isinstance(raw_result, (*ir._REGISTERED_FLOW_TYPES, _FlowLike)):
                artifact = await self._execute_subflow_output(
                    runtime,
                    vertex_id,
                    spec,
                    cast("_FlowLike", raw_result),
                    skip_store_put=skip_store_put,
                )
            elif spec.output.is_subflow:
                raise NodeValidationError(
                    f"Subflow node {spec.name!r} must return a Flow, "
                    f"got {type(raw_result).__name__}",
                    phase="output",
                    node_name=spec.name,
                )
            else:
                # store.put runs strictly outside the middleware onion.
                artifact = await self._persist_task_output(
                    runtime,
                    vertex_id,
                    spec,
                    raw_result,
                    skip_store_put=skip_store_put,
                    type_hint=spec.output.annotation,
                )
        except asyncio.CancelledError:
            await runtime.emit_status(
                vertex_id,
                spec.name,
                TaskStatus.CANCELLED,
                tags=spec.tags,
                attempt=attempt_box[0],
                duration_ms=_elapsed_ms(t0),
            )
            raise
        except Exception as exc:
            await runtime.emit_status(
                vertex_id,
                spec.name,
                TaskStatus.FAILED,
                tags=spec.tags,
                attempt=attempt_box[0],
                duration_ms=_elapsed_ms(t0),
                error=_format_error(exc),
            )
            raise

        await runtime.emit_status(
            vertex_id,
            spec.name,
            TaskStatus.COMPLETED,
            tags=spec.tags,
            attempt=attempt_box[0],
            duration_ms=_elapsed_ms(t0),
        )
        return artifact

    async def _exec_task_vertex(
        self,
        runtime: _Runtime,
        plan: _ExecutionPlan,
        vertex: TaskVertex,
        scope: _RunScope,
    ) -> Any:
        bindings = plan.vertex_wiring.get(vertex.id, {})
        hints = {p.name: p.annotation for p in vertex.spec.params}
        resolved = await self._resolve_bindings(
            bindings, scope, hints, vertex.spec.name
        )
        args, kwargs = _build_call_args_from_values(vertex.spec, resolved)
        skip_put = runtime.terminal_skip_put_id == vertex.id
        artifact = await self._execute_task(
            runtime,
            vertex.id,
            vertex.spec,
            args,
            kwargs,
            skip_store_put=skip_put,
        )
        scope.node_artifacts[vertex.spec.uid] = artifact
        scope.pipe = _SinglePipe(artifact)
        scope.fallback_error = None
        return artifact

    async def _exec_scope_vertex(
        self,
        runtime: _Runtime,
        plan: _ExecutionPlan,
        vertex: ScopeVertex,
        scope: _RunScope,
    ) -> Any:
        scope_plan = plan.scope_plans[vertex.id]
        hints = {p.name: p.annotation for p in scope_plan.body_plan.entry_params}
        resolved = await self._resolve_bindings(
            scope_plan.entry_bindings, scope, hints, scope_plan.scope_name
        )
        inner_scope = scope.child_frame(resolved, fallback_error=scope.fallback_error)
        if not vertex.try_mode:
            out = await self._execute_graph(
                runtime.with_context(terminal_skip_put_id=None),
                scope_plan.body_plan,
                inner_scope,
            )
            _commit_scope(scope, inner_scope)
            return out
        return await self._exec_safe_scope(
            runtime, vertex, scope_plan, inner_scope, scope
        )

    async def _exec_safe_scope(
        self,
        runtime: _Runtime,
        vertex: ScopeVertex,
        scope_plan: _ScopePlan,
        inner_scope: _RunScope,
        outer_scope: _RunScope,
    ) -> Any:
        body_runtime = runtime.with_context(
            terminal_skip_put_id=scope_plan.terminal_skip_put_id
        )
        res_obj: Result[Any]
        try:
            raw = await self._execute_graph(
                body_runtime, scope_plan.body_plan, inner_scope
            )
            value = await self._materialize(
                raw, type_hint=scope_plan.body_plan.output_port.annotation
            )
            res_obj = Result(ok=True, value=value, node_name=scope_plan.scope_name)
        except _PASSTHROUGH_ERRORS:
            raise
        except Exception as exc:
            err_node = getattr(exc, "node_name", None) or scope_plan.scope_name
            res_obj = Result(ok=False, error=exc, node_name=err_node)

        # Store put stays strictly outside the safe() catch block.
        try:
            artifact = await self._store.put(
                res_obj,
                run_id=runtime.run_id,
                key=runtime.next_store_key(vertex.id, scope_plan.scope_name),
                type_hint=wrap_result_annotation(
                    scope_plan.body_plan.output_port.annotation
                ),
            )
        except Exception as exc:
            await runtime.emit_status(
                vertex.id,
                scope_plan.scope_name,
                TaskStatus.FAILED,
                error=_format_error(exc),
            )
            raise

        outer_scope.pipe = _SinglePipe(artifact)
        outer_scope.fallback_error = None
        return artifact

    async def _exec_parallel_vertex(
        self,
        runtime: _Runtime,
        plan: _ExecutionPlan,
        vertex: ParallelVertex,
        scope: _RunScope,
    ) -> Any:
        branch_plans = plan.parallel_plans[vertex.id]
        branch_scopes = [scope.branch_scope() for _ in branch_plans]
        sub_runtime = runtime.with_context(terminal_skip_put_id=None)
        coros = [
            self._execute_graph(sub_runtime, b_plan, b_scope)
            for b_plan, b_scope in zip(branch_plans, branch_scopes, strict=True)
        ]
        results = await _run_concurrent_tasks(coros)
        for b_scope in branch_scopes:
            scope.node_artifacts.update(b_scope.node_artifacts)
        items = tuple(_unwrap_raw(r) for r in results)
        scope.pipe = _ParallelPipe(items)
        scope.fallback_error = None
        return _ParallelOutput(items)

    async def _read_map_items(
        self,
        map_plan: _MapPlan,
        scope: _RunScope,
    ) -> list[Any]:
        if not map_plan.uses_pipe:
            over_src = map_plan.entry_bindings.get(map_plan.over_param)
            resolved = (
                None
                if over_src is None
                else await self._resolve_source(over_src, scope, Any, map_plan.map_name)
            )
            raw_val = None if resolved is _UNSET else await self._materialize(resolved)
            return _validate_map_input_runtime(raw_val, map_plan.map_name)
        if isinstance(scope.pipe, _ParallelPipe):
            target_hint = _map_over_hint(map_plan)
            raw_val = [
                await self._materialize(item, type_hint=target_hint)
                for item in scope.pipe.artifacts
            ]
        elif isinstance(scope.pipe, _SinglePipe):
            raw_val = await self._materialize(scope.pipe.artifact)
        else:
            raw_val = None
        return _validate_map_input_runtime(raw_val, map_plan.map_name)

    async def _exec_map_vertex(
        self,
        runtime: _Runtime,
        plan: _ExecutionPlan,
        vertex: MapVertex,
        scope: _RunScope,
    ) -> Any:
        map_plan = plan.map_plans[vertex.id]
        items = await self._read_map_items(map_plan, scope)
        if items:
            extra_bindings = {
                name: src
                for name, src in map_plan.entry_bindings.items()
                if name != map_plan.over_param
            }
            extra_hints = {
                p.name: p.annotation for p in map_plan.body_plan.entry_params
            }
            base_frame = (
                await self._resolve_bindings(
                    extra_bindings, scope, extra_hints, map_plan.map_name
                )
                if extra_bindings
                else {}
            )

            async def _run_item(idx: int, item: Any) -> Any:
                item_scope = scope.child_frame(
                    {**base_frame, map_plan.over_param: item},
                    fallback_error=scope.fallback_error,
                )
                item_runtime = runtime.with_context(
                    item_index=idx,
                    terminal_skip_put_id=None,
                )
                raw = await self._execute_graph(
                    item_runtime, map_plan.body_plan, item_scope
                )
                return await self._materialize(raw)

            results = list(
                await _run_concurrent_tasks(
                    [_run_item(idx, item) for idx, item in enumerate(items)]
                )
            )
        else:
            results = []
        artifact = await self._store.put(
            results,
            run_id=runtime.run_id,
            key=runtime.next_store_key(vertex.id, map_plan.map_name),
            type_hint=map_plan.output_type,
        )
        scope.pipe = _SinglePipe(artifact)
        scope.fallback_error = None
        return artifact

    async def _eval_loop_until(
        self,
        runtime: _Runtime,
        vertex: LoopVertex,
        loop_plan: _LoopPlan,
        current_art: Any,
        scope: _RunScope,
        iter_idx: int,
    ) -> bool:
        pred = vertex.until
        if pred is None:
            return False
        current_val = await self._materialize(
            current_art, type_hint=loop_plan.body_plan.output_port.annotation
        )
        iter_rt = runtime.with_context(iteration=iter_idx, terminal_skip_put_id=None)
        if loop_plan.until_flow_plan is not None:
            pred_frame = (
                {loop_plan.until_param_name: current_val}
                if loop_plan.until_param_name is not None
                else {}
            )
            pred_scope = scope.child_frame(pred_frame)
            pred_out = await self._execute_graph(
                iter_rt, loop_plan.until_flow_plan, pred_scope
            )
            return bool(await self._materialize(pred_out))
        if _unwrap_until_spec(pred) is not None:
            raise WiringError(
                f"Loop {loop_plan.loop_name!r} 'until' node predicate was not compiled"
            )
        if not callable(pred):
            raise TypeError(
                f"Loop 'until' predicate must be callable, got {type(pred).__name__}"
            )
        if inspect.iscoroutinefunction(pred):
            return bool(await pred(current_val))
        raw = await asyncio.to_thread(pred, current_val)
        if inspect.isawaitable(raw):
            return bool(await raw)
        return bool(raw)

    async def _prepare_loop_scope(
        self,
        loop_plan: _LoopPlan,
        scope: _RunScope,
    ) -> _RunScope:
        if loop_plan.uses_pipe:
            return scope.child_frame(
                pipe=scope.pipe, fallback_error=scope.fallback_error
            )
        if not loop_plan.entry_bindings:
            return scope.child_frame(fallback_error=scope.fallback_error)
        hints = {p.name: p.annotation for p in loop_plan.body_plan.entry_params}
        resolved = await self._resolve_bindings(
            loop_plan.entry_bindings, scope, hints, loop_plan.loop_name
        )
        return scope.child_frame(resolved, fallback_error=scope.fallback_error)

    async def _exec_loop_vertex(
        self,
        runtime: _Runtime,
        plan: _ExecutionPlan,
        vertex: LoopVertex,
        scope: _RunScope,
    ) -> Any:
        loop_plan = plan.loop_plans[vertex.id]
        carry_port = loop_plan.carry_port
        base_scope = await self._prepare_loop_scope(loop_plan, scope)
        current_art = _initial_loop_artifact(loop_plan, base_scope)
        for iter_idx in range(vertex.max_steps):
            runtime.step_counter.increment(node_name=loop_plan.loop_name)
            iter_scope = base_scope.branch_scope()
            if iter_idx > 0 and carry_port is not None:
                if loop_plan.uses_pipe:
                    iter_scope.pipe = _SinglePipe(current_art)
                else:
                    iter_scope.frame_inputs[carry_port.name] = current_art
            iter_rt = runtime.with_context(
                iteration=iter_idx, terminal_skip_put_id=None
            )
            raw_body_out = _unwrap_raw(
                await self._execute_graph(iter_rt, loop_plan.body_plan, iter_scope)
            )
            current_art = (
                await self._materialize(raw_body_out)
                if isinstance(raw_body_out, _ParallelOutput)
                else raw_body_out
            )
            if vertex.until is not None and await self._eval_loop_until(
                runtime, vertex, loop_plan, current_art, scope, iter_idx
            ):
                break
        else:
            if vertex.until is not None:
                raise MaxStepsError(
                    f"Loop {loop_plan.loop_name!r} exhausted max_steps="
                    f"{vertex.max_steps} without satisfying 'until'",
                    node_name=loop_plan.loop_name,
                    steps=runtime.step_counter.count,
                    max_steps=vertex.max_steps,
                )

        scope.pipe = _NO_PIPE if current_art is _UNSET else _SinglePipe(current_art)
        scope.fallback_error = None
        return current_art

    async def _exec_fallback_vertex(
        self,
        runtime: _Runtime,
        plan: _ExecutionPlan,
        vertex: FallbackVertex,
        scope: _RunScope,
    ) -> Any:
        fb_plan: _FallbackPlan = plan.fallback_plans[vertex.id]
        sub_runtime = runtime.with_context(terminal_skip_put_id=None)
        shared_inputs: dict[str, Any] | None = None
        if fb_plan.entry_bindings is None:
            primary_scope = scope.branch_scope()
        else:
            hints = {p.name: p.annotation for p in fb_plan.primary_plan.entry_params}
            shared_inputs = await self._resolve_bindings(
                fb_plan.entry_bindings, scope, hints, fb_plan.fallback_name
            )
            primary_scope = scope.child_frame(
                shared_inputs, fallback_error=scope.fallback_error
            )
        try:
            primary_out = await self._execute_graph(
                sub_runtime, fb_plan.primary_plan, primary_scope
            )
        except _PASSTHROUGH_ERRORS:
            raise
        except Exception as exc:
            matched: Exception | None = exc
            if fb_plan.fallback_error_types is not None:
                matched = _match_fallback_exception(exc, fb_plan.fallback_error_types)
            if matched is None:
                await self._emit_skipped(
                    runtime, vertex.fallback, tuple(vertex.fallback.vertices)
                )
                raise
            fb_scope = (
                scope.branch_scope(fallback_error=matched)
                if shared_inputs is None
                else scope.child_frame(shared_inputs, fallback_error=matched)
            )
            fb_out = await self._execute_graph(
                sub_runtime, fb_plan.fallback_plan, fb_scope
            )
            _commit_scope(scope, fb_scope)
            return fb_out

        await self._emit_skipped(
            runtime, vertex.fallback, tuple(vertex.fallback.vertices)
        )
        _commit_scope(scope, primary_scope)
        return primary_out

    async def _execute_graph(
        self,
        runtime: _Runtime,
        plan: _ExecutionPlan,
        scope: _RunScope,
    ) -> Any:
        cur_id: str | None = plan.graph.entry_id
        last_out: Any = None
        while cur_id is not None:
            vertex = plan.graph.vertices[cur_id]
            executor = _VERTEX_EXECUTORS.get(type(vertex))
            if executor is None:
                raise WiringError(f"Unsupported vertex type: {type(vertex).__name__}")
            last_out = await executor(self, runtime, plan, vertex, scope)
            next_id = plan.next_edges.get(cur_id)
            if next_id is not None:
                cur_id = next_id
                continue
            route = plan.route_edges.get(cur_id)
            if route is None:
                break
            scope.frame_inputs.clear()
            scope.pipe = _NO_PIPE
            scope.fallback_error = None
            route_key = await self._materialize(last_out)
            chosen_key, target_id = _select_route_target(route_key, route)
            all_ids: set[str] = set()
            for vids in route.branch_vertex_ids.values():
                all_ids.update(vids)
            all_ids.update(route.default_vertex_ids)
            chosen_ids = (
                set(route.default_vertex_ids)
                if chosen_key is _DEFAULT_ROUTE_KEY
                else set(route.branch_vertex_ids.get(chosen_key, ()))
            )
            reachable = _reachable_from(plan, target_id)
            skipped = all_ids - chosen_ids - reachable
            if skipped:
                await self._emit_skipped(runtime, plan.graph, skipped)
            cur_id = target_id
        return last_out


async def _resolve_bound_value(
    engine: Engine,
    source: BoundValueSource,
    _scope: _RunScope,
    type_hint: Any,
    _consumer_name: str,
) -> Any:
    return await engine._deref(source.value, type_hint=type_hint)


async def _resolve_depends(
    engine: Engine,
    source: DependsSource,
    scope: _RunScope,
    type_hint: Any,
    consumer_name: str,
) -> Any:
    val = scope.node_artifacts.get(source.node_uid, _UNSET)
    if val is _UNSET:
        if source.optional:
            return _UNSET
        raise WiringError(
            f"Missing runtime Depends({source.node_name!r}) value for "
            f"node {consumer_name!r}",
            node_name=consumer_name,
        )
    return await engine._deref(val, type_hint=type_hint)


async def _resolve_pipe(
    engine: Engine,
    _source: PipeSource,
    scope: _RunScope,
    type_hint: Any,
    consumer_name: str,
) -> Any:
    if isinstance(scope.pipe, _ParallelPipe):
        return tuple([await engine._materialize(item) for item in scope.pipe.artifacts])
    if isinstance(scope.pipe, _SinglePipe):
        return await engine._materialize(scope.pipe.artifact, type_hint=type_hint)
    raise WiringError(
        f"Missing upstream pipe value for node {consumer_name!r}",
        node_name=consumer_name,
    )


async def _resolve_pipe_unpack(
    engine: Engine,
    source: PipeUnpackSource,
    scope: _RunScope,
    type_hint: Any,
    consumer_name: str,
) -> Any:
    if not isinstance(scope.pipe, _ParallelPipe):
        raise WiringError(
            f"Expected parallel upstream pipe for node {consumer_name!r}",
            node_name=consumer_name,
        )
    return await engine._materialize(
        scope.pipe.artifacts[source.index], type_hint=type_hint
    )


async def _resolve_pipe_aggregate(
    engine: Engine,
    source: PipeAggregateSource,
    scope: _RunScope,
    type_hint: Any,
    consumer_name: str,
) -> Any:
    if isinstance(scope.pipe, _SinglePipe):
        return await engine._materialize(scope.pipe.artifact, type_hint=type_hint)
    if isinstance(scope.pipe, _ParallelPipe):
        count = len(scope.pipe.artifacts)
        items = [
            await engine._materialize(
                item, type_hint=_aggregate_elem_hint(type_hint, idx, count)
            )
            for idx, item in enumerate(scope.pipe.artifacts)
        ]
        return items if source.container == "list" else tuple(items)
    raise WiringError(
        f"Missing upstream pipe value for node {consumer_name!r}",
        node_name=consumer_name,
    )


async def _resolve_fallback_error(
    _engine: Engine,
    _source: FallbackErrorSource,
    scope: _RunScope,
    _type_hint: Any,
    _consumer_name: str,
) -> Any:
    return scope.fallback_error


async def _resolve_entry_input(
    engine: Engine,
    source: EntryInputSource,
    scope: _RunScope,
    type_hint: Any,
    _consumer_name: str,
) -> Any:
    val = scope.frame_inputs.get(source.input_name, _UNSET)
    if val is not _UNSET:
        return await engine._deref(val, type_hint=type_hint)
    if source.default is not inspect.Parameter.empty:
        return await engine._deref(source.default, type_hint=type_hint)
    return _UNSET


_SOURCE_RESOLVERS: dict[
    type[Any],
    Callable[[Engine, Any, _RunScope, Any, str], Awaitable[Any]],
] = {
    BoundValueSource: _resolve_bound_value,
    DependsSource: _resolve_depends,
    PipeSource: _resolve_pipe,
    PipeUnpackSource: _resolve_pipe_unpack,
    PipeAggregateSource: _resolve_pipe_aggregate,
    FallbackErrorSource: _resolve_fallback_error,
    EntryInputSource: _resolve_entry_input,
}

_VERTEX_EXECUTORS: dict[
    type[Any],
    Callable[[Engine, _Runtime, _ExecutionPlan, Any, _RunScope], Awaitable[Any]],
] = {
    TaskVertex: Engine._exec_task_vertex,
    ScopeVertex: Engine._exec_scope_vertex,
    ParallelVertex: Engine._exec_parallel_vertex,
    MapVertex: Engine._exec_map_vertex,
    LoopVertex: Engine._exec_loop_vertex,
    FallbackVertex: Engine._exec_fallback_vertex,
}
