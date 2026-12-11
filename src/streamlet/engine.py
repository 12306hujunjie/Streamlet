"""Pluggable execution engine, LocalRunner, and InMemoryArtifactStore."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import inspect
import sys
import threading
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping, Sequence
from dataclasses import is_dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .exceptions import (
    MaxStepsExceededException,
    NodeRetryExhaustedException,
    NodeTimeoutException,
    ValidationInputException,
    ValidationOutputException,
    WiringError,
)
from .ir import (
    BackEdgeTransition,
    GraphSpec,
    LoopVertex,
    MapVertex,
    NextTransition,
    NodeSpec,
    ParallelVertex,
    PortSpec,
    Result,
    RouteTransition,
    SubflowVertex,
    TaskVertex,
    Vertex,
    build_node_signature,
    build_port_spec,
    is_domain_type,
    normalize_tags,
    wrap_result_annotation,
)
from .plugins import (
    Artifact,
    ArtifactStore,
    ExecutionContext,
    FlowPlugin,
    RefArtifact,
    Runner,
    StreamArtifact,
    TaskEvent,
    TaskStatus,
    ValueArtifact,
)
from .wiring import (
    BoundValueSource,
    DomainSource,
    HoistedInputSource,
    OptionalScopeSource,
    PipeSource,
    ProducerNameSource,
    VertexWiring,
    WiringPlan,
    canonical_domain_key,
    compile_wiring,
    is_type_compatible,
)

__all__ = [
    "Engine",
    "InMemoryArtifactStore",
    "LocalRunner",
]

_T = TypeVar("_T")
_ANY_PORT = PortSpec(name="value", annotation=Any)
_RESULT_PORT = PortSpec(name="result", annotation=Result[Any])


class _SyncAwaitableRejected(Exception):
    """Internal marker preventing RetryConfig from retrying sync-awaitable errors."""

    def __init__(self, error: TypeError) -> None:
        super().__init__(str(error))
        self.error = error


class InMemoryArtifactStore:
    """Default in-memory ArtifactStore implementation."""

    async def put(
        self,
        value: Any,
        port: PortSpec,
        *,
        run_id: str,
        key: str,
    ) -> Artifact[Any]:
        del run_id, key
        if isinstance(value, (ValueArtifact, RefArtifact, StreamArtifact)):
            return value
        if port.is_stream:
            return StreamArtifact(stream=value)
        return ValueArtifact(value=value)

    async def get(self, artifact: Artifact[Any], port: PortSpec) -> Any:
        del port
        if isinstance(artifact, ValueArtifact):
            return artifact.value
        if isinstance(artifact, StreamArtifact):
            return artifact.stream
        raise TypeError(
            f"InMemoryArtifactStore cannot resolve RefArtifact {artifact.uri!r}; "
            "configure a custom ArtifactStore on Engine"
        )


def _validate_node_inputs(
    spec: NodeSpec,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    sig = build_node_signature(spec, exclude_bound=False)
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()

    port_by_name = {p.name: p for p in spec.params}
    for param_name, val in list(bound.arguments.items()):
        port = port_by_name.get(param_name)
        if port is None or port.adapter is None:
            continue
        try:
            if port.param_kind == inspect.Parameter.VAR_POSITIONAL:
                bound.arguments[param_name] = tuple(
                    port.adapter.validate_python(item) for item in val
                )
            elif port.param_kind == inspect.Parameter.VAR_KEYWORD:
                bound.arguments[param_name] = {
                    k: port.adapter.validate_python(v) for k, v in val.items()
                }
            else:
                bound.arguments[param_name] = port.adapter.validate_python(val)
        except ValidationError as exc:
            raise ValidationInputException(
                f"Input validation failed for parameter {param_name!r} of node "
                f"{spec.name!r}: {exc}",
                validation_error=exc,
                node_name=spec.name,
            ) from exc

    out_pos: list[Any] = []
    out_kw: dict[str, Any] = {}
    remaining_pos = len(args)
    for p in spec.params:
        val = bound.arguments[p.name]
        if p.param_kind == inspect.Parameter.VAR_POSITIONAL:
            out_pos.extend(val)
            remaining_pos = 0
        elif p.param_kind == inspect.Parameter.VAR_KEYWORD:
            out_kw.update(val)
        elif p.param_kind == inspect.Parameter.POSITIONAL_ONLY or (
            remaining_pos > 0 and p.name not in kwargs
        ):
            out_pos.append(val)
            remaining_pos = max(0, remaining_pos - 1)
        else:
            out_kw[p.name] = val

    return tuple(out_pos), out_kw


def _validate_node_output(spec: NodeSpec, value: Any) -> Any:
    if spec.output.adapter is None:
        return value
    try:
        return spec.output.adapter.validate_python(value)
    except ValidationError as exc:
        raise ValidationOutputException(
            f"Output validation failed for node {spec.name!r}: {exc}",
            validation_error=exc,
            node_name=spec.name,
        ) from exc


def _reject_sync_awaitable(result: Any, node_name: str) -> None:
    if not inspect.isawaitable(result):
        return
    if inspect.iscoroutine(result):
        result.close()
    raise _SyncAwaitableRejected(
        TypeError(
            f"sync node '{node_name}' returned an awaitable; "
            "define the node function with 'async def' instead"
        )
    )


def _invoke_sync_validated(
    spec: NodeSpec,
    call_args: tuple[Any, ...],
    call_kwargs: dict[str, Any],
) -> Any:
    raw = spec.fn(*call_args, **call_kwargs)
    _reject_sync_awaitable(raw, spec.name)
    return _validate_node_output(spec, raw)


def _run_sync_attempts(
    spec: NodeSpec,
    call_args: tuple[Any, ...],
    call_kwargs: dict[str, Any],
    *,
    cancel_event: threading.Event | None = None,
) -> Any:
    """Execute a sync node with RetryConfig and cooperative timeout cancellation."""
    cfg = spec.retry
    attempts = (cfg.retry_count + 1) if cfg is not None else 1
    for attempt_idx in range(attempts):
        if cancel_event is not None and cancel_event.is_set():
            return None
        try:
            return _invoke_sync_validated(spec, call_args, call_kwargs)
        except (KeyboardInterrupt, SystemExit):
            raise
        except _SyncAwaitableRejected as marker:
            raise marker.error from None
        except Exception as exc:
            if cfg is None or not cfg.should_retry(exc):
                raise
            if attempt_idx == cfg.retry_count:
                raise NodeRetryExhaustedException(
                    f"Node {spec.name!r} exhausted {cfg.retry_count} retries",
                    node_name=spec.name,
                    retry_count=cfg.retry_count,
                    last_exception=exc,
                ) from exc
            delay = cfg.get_delay(attempt_idx)
            if delay > 0:
                if cancel_event is not None:
                    if cancel_event.wait(delay):
                        return None
                else:
                    threading.Event().wait(delay)
    return None


async def _await_with_budget(
    coro: Coroutine[Any, Any, _T],
    timeout: float,
    node_name: str,
) -> _T:
    """Await a coroutine with a timeout preserving user-raised TimeoutError."""
    if sys.version_info >= (3, 11):
        try:
            async with asyncio.timeout(timeout) as cm:
                return await coro
        except TimeoutError as exc:
            if cm.expired():
                raise NodeTimeoutException(
                    f"Node {node_name!r} timed out after {timeout}s",
                    node_name=node_name,
                    timeout_seconds=timeout,
                ) from exc
            raise

    # Python 3.10 fallback
    task = asyncio.create_task(coro)
    loop = asyncio.get_running_loop()
    timed_out = False

    def _on_timeout() -> None:
        nonlocal timed_out
        timed_out = True
        task.cancel()

    handle = loop.call_later(timeout, _on_timeout)
    try:
        result = await task
        if timed_out:
            raise NodeTimeoutException(
                f"Node {node_name!r} timed out after {timeout}s",
                node_name=node_name,
                timeout_seconds=timeout,
            )
        return result
    except asyncio.CancelledError as exc:
        if timed_out:
            raise NodeTimeoutException(
                f"Node {node_name!r} timed out after {timeout}s",
                node_name=node_name,
                timeout_seconds=timeout,
            ) from exc
        raise
    finally:
        handle.cancel()
        if not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task


class LocalRunner:
    """Default in-process Runner executing single node attempts."""

    def execute_sync(
        self,
        spec: NodeSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """Execute a pure sync NodeSpec synchronously (preserving ContextVar)."""
        if spec.kind != "sync":
            raise TypeError(f"execute_sync only supports sync nodes, got {spec.kind!r}")
        call_args, call_kwargs = _validate_node_inputs(spec, args, kwargs)
        if spec.timeout is None:
            return _run_sync_attempts(spec, call_args, call_kwargs)

        done = threading.Event()
        cancel_event = threading.Event()
        ctx = contextvars.copy_context()
        result_box: list[Any] = []
        error_box: list[BaseException] = []

        def _worker() -> None:
            try:
                result_box.append(
                    ctx.run(
                        _run_sync_attempts,
                        spec,
                        call_args,
                        call_kwargs,
                        cancel_event=cancel_event,
                    )
                )
            except BaseException as exc:
                error_box.append(exc)
            finally:
                done.set()

        threading.Thread(target=_worker, daemon=True).start()
        if not done.wait(spec.timeout):
            cancel_event.set()
            raise NodeTimeoutException(
                f"Node {spec.name!r} timed out after {spec.timeout}s",
                node_name=spec.name,
                timeout_seconds=spec.timeout,
            )
        if error_box:
            raise error_box[0]
        return result_box[0]

    async def execute(
        self,
        spec: NodeSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        context: ExecutionContext,
    ) -> Artifact[Any]:
        if spec.kind in ("sync_stream", "async_stream"):
            raise NotImplementedError(
                f"LocalRunner does not execute streaming node {spec.name!r} "
                f"({spec.kind}); register a custom Runner plugin"
            )

        if context.metadata.get("_engine_validated"):
            call_args, call_kwargs = args, kwargs
        else:
            call_args, call_kwargs = _validate_node_inputs(spec, args, kwargs)

        async def _single_attempt() -> Any:
            if spec.kind == "async":
                raw = await spec.fn(*call_args, **call_kwargs)
                return _validate_node_output(spec, raw)

            ctx = contextvars.copy_context()
            if spec.timeout is None:
                return await asyncio.to_thread(
                    ctx.run,
                    _invoke_sync_validated,
                    spec,
                    call_args,
                    call_kwargs,
                )

            # Sync node with timeout: daemon thread + copy_context() + Event
            loop = asyncio.get_running_loop()
            async_done = asyncio.Event()
            result_box: list[Any] = []
            error_box: list[BaseException] = []

            def _worker() -> None:
                try:
                    result_box.append(
                        ctx.run(_invoke_sync_validated, spec, call_args, call_kwargs)
                    )
                except BaseException as exc:
                    error_box.append(exc)
                finally:
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(async_done.set)

            threading.Thread(target=_worker, daemon=True).start()
            await async_done.wait()
            if error_box:
                raise error_box[0]
            return result_box[0]

        if spec.timeout is not None and not context.metadata.get("_engine_managed"):
            val = await _await_with_budget(_single_attempt(), spec.timeout, spec.name)
        else:
            val = await _single_attempt()
        return ValueArtifact(value=val)


def _isolate_value(value: Any) -> Any:
    if isinstance(value, (dict, list, set, bytearray, BaseModel)) or is_dataclass(
        value
    ):
        try:
            return copy.deepcopy(value)
        except Exception:
            return copy.copy(value)
    return value


def _isolate_artifact(artifact: Artifact[Any]) -> Artifact[Any]:
    if isinstance(artifact, ValueArtifact):
        return ValueArtifact(value=_isolate_value(artifact.value))
    return artifact


class _RunScope:
    """Isolated runtime scope holding materialized or reference artifacts."""

    def __init__(
        self,
        *,
        named_artifacts: dict[str, Artifact[Any]] | None = None,
        domain_artifacts: dict[Any, dict[str, Artifact[Any]]] | None = None,
        hoisted_artifacts: dict[str, Artifact[Any]] | None = None,
        last_artifact: tuple[Artifact[Any], PortSpec] | None = None,
    ) -> None:
        self.named_artifacts: dict[str, Artifact[Any]] = (
            dict(named_artifacts) if named_artifacts else {}
        )
        self.domain_artifacts: dict[Any, dict[str, Artifact[Any]]] = (
            {k: dict(v) for k, v in domain_artifacts.items()}
            if domain_artifacts
            else {}
        )
        self.hoisted_artifacts: dict[str, Artifact[Any]] = (
            dict(hoisted_artifacts) if hoisted_artifacts else {}
        )
        self.last_artifact: tuple[Artifact[Any], PortSpec] | None = last_artifact
        self.written_named: set[str] = set()
        self.written_domain: set[tuple[Any, str]] = set()

    def clone(self) -> _RunScope:
        """Return a value-isolated deep-copied child scope for concurrent branches."""
        return _RunScope(
            named_artifacts={
                k: _isolate_artifact(v) for k, v in self.named_artifacts.items()
            },
            domain_artifacts={
                dk: {pn: _isolate_artifact(art) for pn, art in slots.items()}
                for dk, slots in self.domain_artifacts.items()
            },
            hoisted_artifacts={
                k: _isolate_artifact(v) for k, v in self.hoisted_artifacts.items()
            },
            last_artifact=(
                (_isolate_artifact(self.last_artifact[0]), self.last_artifact[1])
                if self.last_artifact is not None
                else None
            ),
        )

    def record_output(
        self,
        producer_name: str,
        artifact: Artifact[Any],
        port: PortSpec,
        *,
        effective_type: Any | None = None,
        is_domain: bool | None = None,
    ) -> None:
        eff_type = effective_type if effective_type is not None else port.annotation
        eff_domain = is_domain if is_domain is not None else port.is_domain
        self.named_artifacts[producer_name] = artifact
        self.written_named.add(producer_name)
        self.last_artifact = (artifact, port)
        if eff_domain:
            key = canonical_domain_key(eff_type)
            self.domain_artifacts.setdefault(key, {})[producer_name] = artifact
            self.written_domain.add((key, producer_name))


class _StepCounter:
    def __init__(self, max_steps: int) -> None:
        self.max_steps = max_steps
        self.count = 0

    def step(self, node_name: str | None = None) -> None:
        self.count += 1
        if self.count > self.max_steps:
            raise MaxStepsExceededException(
                f"Execution exceeded max_steps={self.max_steps}",
                node_name=node_name,
                steps=self.count,
                max_steps=self.max_steps,
            )


def _vertex_name(vertex: Vertex) -> str:
    if isinstance(vertex, ParallelVertex):
        return "parallel"
    if isinstance(vertex, LoopVertex):
        return vertex.body.name or "loop"
    return vertex.spec.name


def _vertex_tags(vertex: Vertex) -> frozenset[str]:
    if isinstance(vertex, (ParallelVertex, LoopVertex)):
        return frozenset()
    return vertex.spec.tags


def _collect_vertices_by_ids(
    graph: GraphSpec,
    vertex_ids: Iterable[str],
) -> list[Vertex]:
    items: list[Vertex] = []
    for vid in vertex_ids:
        v = graph.vertices.get(vid)
        if v is None:
            continue
        if isinstance(v, ParallelVertex):
            for branch in v.branches:
                items.extend(_collect_vertices_by_ids(branch, branch.vertices.keys()))
        elif isinstance(v, LoopVertex):
            items.extend(_collect_vertices_by_ids(v.body, v.body.vertices.keys()))
        else:
            items.append(v)
    return items


class Engine:
    """Pluggable execution engine orchestrating graphs, runners, stores, and plugins."""

    def __init__(
        self,
        default_runner: Runner | None = None,
        *,
        runners: Sequence[tuple[Iterable[str] | str, Runner] | Runner]
        | Mapping[Any, Runner]
        | None = None,
        artifact_store: ArtifactStore | None = None,
        plugins: Sequence[FlowPlugin] | None = None,
        strict_tags: bool = False,
        max_steps: int = 10_000,
    ) -> None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise TypeError(f"max_steps must be an int, got {type(max_steps).__name__}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.default_runner: Runner = default_runner or LocalRunner()
        self._runners: list[tuple[frozenset[str], Runner]] = []
        raw_runners: Any = runners
        if raw_runners is not None:
            if isinstance(raw_runners, Mapping):
                for raw_tags, runner in raw_runners.items():
                    self.register_runner(runner, raw_tags)
            elif isinstance(raw_runners, Sequence) and not isinstance(
                raw_runners, (str, bytes, bytearray)
            ):
                for entry in raw_runners:
                    if isinstance(entry, tuple) and len(entry) == 2:
                        raw_tags, runner = entry
                        self.register_runner(runner, raw_tags)
                    else:
                        self.register_runner(entry)
            else:
                raise TypeError(
                    "runners must be a Sequence or Mapping of Runner entries, "
                    f"got {type(raw_runners).__name__}"
                )
        self.artifact_store: ArtifactStore = artifact_store or InMemoryArtifactStore()
        self.plugins: tuple[FlowPlugin, ...] = tuple(plugins or ())
        self.strict_tags = strict_tags
        self.max_steps = max_steps

    @property
    def runners(self) -> tuple[tuple[frozenset[str], Runner], ...]:
        """Return registered `(capability_tags, runner)` pairs in registration order."""
        return tuple(self._runners)

    def register_runner(
        self,
        runner: Runner,
        tags: Iterable[str] | str | None = None,
    ) -> None:
        """Register a capability-tagged Runner plugin."""
        if not isinstance(runner, Runner):
            raise TypeError(
                f"runner must satisfy Runner protocol, got {type(runner).__name__}"
            )
        raw_tags = tags if tags is not None else getattr(runner, "tags", None)
        normalized = normalize_tags(raw_tags)
        if not normalized:
            raise ValueError(
                "Runner capability tags cannot be empty; provide non-empty tags "
                "or set runner.tags"
            )
        self._runners.append((normalized, runner))

    def _select_runner(self, spec: NodeSpec) -> Runner:
        if not spec.tags:
            return self.default_runner
        matches = [
            (idx, worker_tags, runner)
            for idx, (worker_tags, runner) in enumerate(self._runners)
            if spec.tags.issubset(worker_tags)
        ]
        if matches:
            _, _, best = min(
                matches,
                key=lambda item: (len(item[1]) - len(spec.tags), item[0]),
            )
            return best
        if self.strict_tags:
            req = sorted(spec.tags)
            avail = [sorted(w) for w, _ in self._runners]
            raise WiringError(
                f"No runner matches required tags {req!r} on node {spec.name!r}; "
                f"registered capabilities: {avail!r}",
                node_name=spec.name,
            )
        return self.default_runner

    async def _emit_plugin_hook(self, hook_name: str, *args: Any) -> None:
        for plugin in self.plugins:
            hook = getattr(plugin, hook_name, None)
            if hook is not None:
                res = hook(*args)
                if inspect.isawaitable(res):
                    await res

    async def _emit_vertex_status(
        self,
        vertex_id: str,
        spec: NodeSpec,
        status: TaskStatus,
        *,
        attempt: int = 1,
        error: str | None = None,
    ) -> None:
        await self._emit_plugin_hook(
            "on_task_event",
            TaskEvent(
                vertex_id=vertex_id,
                node_name=spec.name,
                status=status,
                tags=spec.tags,
                attempt=attempt,
                error=error,
            ),
        )

    async def _store_try_result(
        self,
        *,
        ok: bool,
        value: Any = None,
        error: Exception | None = None,
        node_name: str,
        run_id: str,
        key: str,
    ) -> Artifact[Any]:
        return await self.artifact_store.put(
            Result(ok=ok, value=value, error=error, node_name=node_name),
            _RESULT_PORT,
            run_id=run_id,
            key=key,
        )

    async def _wrap_try_success(
        self,
        artifact: Artifact[Any],
        port: PortSpec,
        *,
        node_name: str,
        run_id: str,
        key: str,
    ) -> Artifact[Any]:
        raw_val = await self.artifact_store.get(artifact, port)
        return await self._store_try_result(
            ok=True,
            value=raw_val,
            node_name=node_name,
            run_id=run_id,
            key=key,
        )

    def run(
        self,
        target: GraphSpec | Any,
        *args: Any,
        wiring: WiringPlan | None = None,
        **kwargs: Any,
    ) -> Any:
        """Synchronously execute a GraphSpec or Flow outside a running event loop."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.arun(target, *args, wiring=wiring, **kwargs))
        raise RuntimeError(
            "Engine.run() cannot be called from a running event loop; "
            "use 'await engine.arun(...)' instead"
        )

    async def arun(
        self,
        target: GraphSpec | Any,
        *args: Any,
        wiring: WiringPlan | None = None,
        **kwargs: Any,
    ) -> Any:
        """Asynchronously execute a GraphSpec or Flow."""
        if isinstance(target, GraphSpec):
            graph = target
            plan = wiring if wiring is not None else compile_wiring(graph)
        else:
            graph = target.graph
            plan = wiring if wiring is not None else target.wiring

        if plan.deferred_error is not None:
            raise plan.deferred_error

        bound = plan.signature.bind(*args, **kwargs)
        bound.apply_defaults()

        run_id = uuid.uuid4().hex
        scope = _RunScope()
        for hp in plan.hoisted_params:
            val = bound.arguments[hp.name]
            scope.hoisted_artifacts[hp.name] = await self.artifact_store.put(
                val,
                hp,
                run_id=run_id,
                key=f"input:{hp.name}",
            )

        counter = _StepCounter(self.max_steps)
        await self._emit_plugin_hook("on_flow_start", graph, run_id)
        try:
            final_art = await self._execute_graph(
                graph,
                plan,
                scope,
                run_id=run_id,
                counter=counter,
            )
        except BaseException as exc:
            await self._emit_plugin_hook("on_flow_end", graph, run_id, exc)
            raise

        await self._emit_plugin_hook("on_flow_end", graph, run_id, None)
        return await self.artifact_store.get(final_art, plan.output_port)

    async def _resolve_args(
        self,
        vw: VertexWiring,
        scope: _RunScope,
        *,
        override_pipe_name: str | None = None,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        args: list[Any] = []
        kwargs: dict[str, Any] = {}
        for binding in vw.bindings:
            param = binding.param
            src = binding.source
            if override_pipe_name is not None and param.name == override_pipe_name:
                if scope.last_artifact is None:
                    raise WiringError(
                        f"Missing loop carry-over value for {param.name!r}"
                    )
                val = await self.artifact_store.get(scope.last_artifact[0], param)
            elif isinstance(src, BoundValueSource):
                val = src.value
            elif isinstance(src, PipeSource):
                if scope.last_artifact is None:
                    raise WiringError(
                        f"Missing upstream pipe output for parameter {param.name!r}"
                    )
                val = await self.artifact_store.get(scope.last_artifact[0], param)
            elif isinstance(src, DomainSource):
                key = canonical_domain_key(src.domain_type)
                slots = scope.domain_artifacts.get(key, {})
                art = slots.get(src.producer_name)
                if art is None and len(slots) == 1:
                    art = next(iter(slots.values()))
                if art is None:
                    raise WiringError(
                        f"Missing Domain artifact {src.domain_type!r} "
                        f"for {param.name!r}"
                    )
                val = await self.artifact_store.get(art, param)
            elif isinstance(src, ProducerNameSource):
                art = scope.named_artifacts.get(src.producer_name)
                if art is None:
                    raise WiringError(
                        f"Missing named artifact {src.producer_name!r} "
                        f"for {param.name!r}"
                    )
                val = await self.artifact_store.get(art, param)
            elif isinstance(src, HoistedInputSource):
                art = scope.hoisted_artifacts.get(src.input_name)
                if art is None:
                    raise WiringError(
                        f"Missing flow argument {src.input_name!r} for {param.name!r}"
                    )
                val = await self.artifact_store.get(art, param)
            elif isinstance(src, OptionalScopeSource):
                art = None
                if src.producer_name is not None:
                    art = scope.named_artifacts.get(src.producer_name)
                if art is None and src.domain_type is not None:
                    key = canonical_domain_key(src.domain_type)
                    slots = scope.domain_artifacts.get(key, {})
                    if slots:
                        art = next(reversed(slots.values()))
                val = (
                    await self.artifact_store.get(art, param)
                    if art is not None
                    else param.default
                )

            if param.param_kind == inspect.Parameter.POSITIONAL_ONLY:
                args.append(val)
            else:
                kwargs[param.name] = val

        return tuple(args), kwargs

    async def _run_with_lifecycle(
        self,
        *,
        vertex_id: str,
        spec: NodeSpec,
        run_id: str,
        try_mode: bool,
        body: Callable[[], Awaitable[Artifact[Any]]],
    ) -> Artifact[Any]:
        """Run a vertex body with QUEUED/RUNNING/COMPLETED/FAILED/CANCELLED events."""
        await self._emit_vertex_status(vertex_id, spec, TaskStatus.QUEUED)
        await self._emit_vertex_status(vertex_id, spec, TaskStatus.RUNNING)
        try:
            artifact = await body()
        except asyncio.CancelledError:
            await self._emit_vertex_status(vertex_id, spec, TaskStatus.CANCELLED)
            raise
        except Exception as exc:
            if try_mode:
                art = await self._store_try_result(
                    ok=False,
                    error=exc,
                    node_name=spec.name,
                    run_id=run_id,
                    key=f"{vertex_id}:{spec.name}",
                )
                await self._emit_vertex_status(
                    vertex_id, spec, TaskStatus.COMPLETED, error=str(exc)
                )
                return art
            await self._emit_vertex_status(
                vertex_id, spec, TaskStatus.FAILED, error=str(exc)
            )
            raise

        await self._emit_vertex_status(vertex_id, spec, TaskStatus.COMPLETED)
        return artifact

    async def _invoke_runner_with_policies(
        self,
        *,
        vertex_id: str,
        spec: NodeSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        run_id: str,
    ) -> Artifact[Any]:
        """Enforce validation, retry (with attempt & RETRYING), and timeout budget."""
        runner = self._select_runner(spec)
        call_args, call_kwargs = _validate_node_inputs(spec, args, kwargs)
        cancel_event = threading.Event()
        cfg = spec.retry
        attempts = (cfg.retry_count + 1) if cfg is not None else 1

        async def _attempt_loop() -> Artifact[Any]:
            for attempt_idx in range(attempts):
                if cancel_event.is_set():
                    raise asyncio.CancelledError
                ctx = ExecutionContext(
                    run_id=run_id,
                    vertex_id=vertex_id,
                    attempt=attempt_idx + 1,
                    artifact_store=self.artifact_store,
                    metadata={
                        "_engine_validated": True,
                        "_engine_managed": True,
                        "_cancel_event": cancel_event,
                    },
                )
                try:
                    artifact = await runner.execute(spec, call_args, call_kwargs, ctx)
                    if (
                        isinstance(artifact, ValueArtifact)
                        and not spec.output.is_subflow
                        and not spec.output.is_stream
                    ):
                        validated = _validate_node_output(spec, artifact.value)
                        artifact = await self.artifact_store.put(
                            validated,
                            spec.output,
                            run_id=run_id,
                            key=f"{vertex_id}:{spec.name}",
                        )
                    return artifact
                except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
                    raise
                except _SyncAwaitableRejected as marker:
                    raise marker.error from None
                except Exception as exc:
                    if cfg is None or not cfg.should_retry(exc):
                        raise
                    if attempt_idx == cfg.retry_count:
                        raise NodeRetryExhaustedException(
                            f"Node {spec.name!r} exhausted {cfg.retry_count} retries",
                            node_name=spec.name,
                            retry_count=cfg.retry_count,
                            last_exception=exc,
                        ) from exc
                    await self._emit_vertex_status(
                        vertex_id,
                        spec,
                        TaskStatus.RETRYING,
                        attempt=attempt_idx + 2,
                        error=str(exc),
                    )
                    delay = cfg.get_delay(attempt_idx)
                    if delay > 0:
                        await asyncio.sleep(delay)
            raise AssertionError("unreachable")

        try:
            if spec.timeout is not None:
                return await _await_with_budget(
                    _attempt_loop(), spec.timeout, spec.name
                )
            return await _attempt_loop()
        finally:
            cancel_event.set()

    async def _run_node_spec(
        self,
        *,
        vertex_id: str,
        spec: NodeSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        run_id: str,
        try_mode: bool,
    ) -> Artifact[Any]:
        eff_try = try_mode or spec.try_mode

        async def _body() -> Artifact[Any]:
            artifact = await self._invoke_runner_with_policies(
                vertex_id=vertex_id,
                spec=spec,
                args=args,
                kwargs=kwargs,
                run_id=run_id,
            )
            if eff_try and not spec.output.is_subflow:
                return await self._wrap_try_success(
                    artifact,
                    spec.output,
                    node_name=spec.name,
                    run_id=run_id,
                    key=f"{vertex_id}:{spec.name}",
                )
            return artifact

        return await self._run_with_lifecycle(
            vertex_id=vertex_id,
            spec=spec,
            run_id=run_id,
            try_mode=eff_try,
            body=_body,
        )

    async def _execute_subflow_vertex(
        self,
        vertex: SubflowVertex,
        vw: VertexWiring,
        scope: _RunScope,
        *,
        run_id: str,
        counter: _StepCounter,
        override_pipe_name: str | None = None,
    ) -> Artifact[Any]:
        args, kwargs = await self._resolve_args(
            vw, scope, override_pipe_name=override_pipe_name
        )
        eff_try = vertex.try_mode or vertex.spec.try_mode

        async def _body() -> Artifact[Any]:
            plan_art = await self._invoke_runner_with_policies(
                vertex_id=vertex.id,
                spec=vertex.spec,
                args=args,
                kwargs=kwargs,
                run_id=run_id,
            )
            flow_obj = await self.artifact_store.get(plan_art, _ANY_PORT)
            if not (hasattr(flow_obj, "graph") and hasattr(flow_obj, "wiring")):
                raise ValidationOutputException(
                    f"Dynamic subflow node {vertex.spec.name!r} must return a Flow, "
                    f"got {type(flow_obj).__name__}",
                    node_name=vertex.spec.name,
                )
            sub_graph: GraphSpec = flow_obj.graph
            sub_wiring: WiringPlan = flow_obj.wiring
            child_scope = scope.clone()
            for hp in sub_wiring.hoisted_params:
                if hp.name in child_scope.hoisted_artifacts:
                    continue
                if hp.name in child_scope.named_artifacts:
                    child_scope.hoisted_artifacts[hp.name] = (
                        child_scope.named_artifacts[hp.name]
                    )
                    continue
                if hp.is_domain:
                    d_key = canonical_domain_key(hp.annotation)
                    slots = child_scope.domain_artifacts.get(d_key, {})
                    if len(slots) == 1:
                        child_scope.hoisted_artifacts[hp.name] = next(
                            iter(slots.values())
                        )
                        continue
                if hp.has_default:
                    child_scope.hoisted_artifacts[
                        hp.name
                    ] = await self.artifact_store.put(
                        hp.default,
                        hp,
                        run_id=run_id,
                        key=f"{vertex.id}:default:{hp.name}",
                    )
                    continue
                raise WiringError(
                    f"Missing parameter {hp.name!r} for dynamic subflow returned by "
                    f"{vertex.spec.name!r}",
                    node_name=vertex.spec.name,
                )

            sub_art = await self._execute_graph(
                sub_graph,
                sub_wiring,
                child_scope,
                run_id=run_id,
                counter=counter,
            )
            sub_out_port = build_port_spec(
                "return", vertex.spec.output.subflow_output_type
            )
            sub_val = await self.artifact_store.get(sub_art, sub_out_port)
            if sub_out_port.adapter is not None:
                try:
                    sub_val = sub_out_port.adapter.validate_python(sub_val)
                except ValidationError as exc:
                    raise ValidationOutputException(
                        f"Dynamic subflow output validation failed for "
                        f"{vertex.spec.name!r}: {exc}",
                        validation_error=exc,
                        node_name=vertex.spec.name,
                    ) from exc

            if eff_try:
                return await self._store_try_result(
                    ok=True,
                    value=sub_val,
                    node_name=vertex.spec.name,
                    run_id=run_id,
                    key=f"{vertex.id}:{vertex.spec.name}",
                )
            return await self.artifact_store.put(
                sub_val,
                sub_out_port,
                run_id=run_id,
                key=f"{vertex.id}:{vertex.spec.name}",
            )

        return await self._run_with_lifecycle(
            vertex_id=vertex.id,
            spec=vertex.spec,
            run_id=run_id,
            try_mode=eff_try,
            body=_body,
        )

    async def _run_concurrent_tasks(
        self,
        coros: Sequence[Coroutine[Any, Any, _T]],
    ) -> list[_T]:
        """Run branch coroutines concurrently with fail-fast sibling cancellation."""
        if not coros:
            return []
        tasks = [asyncio.create_task(c) for c in coros]
        pending = set(tasks)
        try:
            while pending:
                done, pending = await asyncio.wait(
                    pending,
                    return_when=asyncio.FIRST_EXCEPTION,
                )
                for task in done:
                    exc = task.exception()
                    if exc is not None:
                        for p in pending:
                            p.cancel()
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)
                        raise exc
            return [t.result() for t in tasks]
        except BaseException:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def _execute_parallel_vertex(
        self,
        vertex: ParallelVertex,
        vw: VertexWiring,
        branch_plans: tuple[WiringPlan, ...],
        scope: _RunScope,
        *,
        run_id: str,
        counter: _StepCounter,
        override_pipe_name: str | None = None,
    ) -> Artifact[Any]:
        async def _run_branch(
            branch: GraphSpec, bplan: WiringPlan
        ) -> tuple[Artifact[Any], _RunScope]:
            branch_scope = scope.clone()
            art = await self._execute_graph(
                branch,
                bplan,
                branch_scope,
                run_id=run_id,
                counter=counter,
                initial_override_pipe=override_pipe_name,
            )
            return art, branch_scope

        try:
            results = await self._run_concurrent_tasks(
                [
                    _run_branch(b, bp)
                    for b, bp in zip(vertex.branches, branch_plans, strict=True)
                ]
            )
        except Exception as exc:
            if vertex.try_mode:
                return await self._store_try_result(
                    ok=False,
                    error=exc,
                    node_name="parallel",
                    run_id=run_id,
                    key=f"{vertex.id}:parallel",
                )
            raise

        for _, bscope in results:
            for k in bscope.written_named:
                scope.named_artifacts[k] = bscope.named_artifacts[k]
                scope.written_named.add(k)
            for dk, pn in bscope.written_domain:
                scope.domain_artifacts.setdefault(dk, {})[pn] = bscope.domain_artifacts[
                    dk
                ][pn]
                scope.written_domain.add((dk, pn))

        if vw.parallel_mode == "homogeneous":
            values = [
                await self.artifact_store.get(art, bp.output_port)
                for (art, _), bp in zip(results, branch_plans, strict=True)
            ]
            if vertex.try_mode:
                return await self._store_try_result(
                    ok=True,
                    value=values,
                    node_name="parallel",
                    run_id=run_id,
                    key=f"{vertex.id}:parallel",
                )
            agg_port = PortSpec(name="parallel", annotation=vw.parallel_output_type)
            agg_art = await self.artifact_store.put(
                values,
                agg_port,
                run_id=run_id,
                key=f"{vertex.id}:parallel",
            )
            scope.last_artifact = (agg_art, agg_port)
            return agg_art

        scope.last_artifact = None
        last_art = results[-1][0]
        if vertex.try_mode:
            return await self._wrap_try_success(
                last_art,
                _ANY_PORT,
                node_name="parallel",
                run_id=run_id,
                key=f"{vertex.id}:parallel",
            )
        return last_art

    async def _execute_map_vertex(
        self,
        vertex: MapVertex,
        vw: VertexWiring,
        plan: WiringPlan,
        scope: _RunScope,
        *,
        run_id: str,
        counter: _StepCounter,
    ) -> Artifact[Any]:
        mapped_param = vw.mapped_param
        if mapped_param is None:
            raise WiringError(f"MapVertex {vertex.id!r} missing mapped_param")

        if vertex.has_bound_sequence:
            items_raw = vertex.bound_sequence
        else:
            if vw.mapped_from_hoisted is not None:
                seq_art = scope.hoisted_artifacts[vw.mapped_from_hoisted]
            elif scope.last_artifact is not None:
                seq_art = scope.last_artifact[0]
            else:
                raise WiringError(
                    f".map() on {vertex.spec.name!r} missing upstream sequence"
                )
            items_raw = await self.artifact_store.get(seq_art, _ANY_PORT)

        if not isinstance(items_raw, Iterable):
            raise TypeError(
                f".map() on {vertex.spec.name!r} requires an Iterable, "
                f"got {type(items_raw).__name__}"
            )
        items = list(items_raw)

        base_args, base_kwargs = await self._resolve_args(
            VertexWiring(
                bindings=tuple(
                    b for b in vw.bindings if b.param.name != mapped_param.name
                )
            ),
            scope,
        )

        body_graph = vertex.body_graph
        body_plan = (
            plan.map_body_plans.get(vertex.id) if body_graph is not None else None
        )

        async def _run_item(idx: int, item: Any) -> Any:
            if body_graph is not None and body_plan is not None:
                item_scope = scope.clone()
                pos_iter = iter(base_args)
                for p in vertex.spec.params:
                    if p.name == mapped_param.name:
                        val = _isolate_value(item)
                    elif p.param_kind == inspect.Parameter.POSITIONAL_ONLY:
                        val = _isolate_value(next(pos_iter))
                    else:
                        val = _isolate_value(base_kwargs[p.name])
                    item_scope.hoisted_artifacts[
                        p.name
                    ] = await self.artifact_store.put(
                        val,
                        p,
                        run_id=run_id,
                        key=f"{vertex.id}[{idx}]:{p.name}",
                    )
                art = await self._execute_graph(
                    body_graph,
                    body_plan,
                    item_scope,
                    run_id=run_id,
                    counter=counter,
                )
                return await self.artifact_store.get(art, body_plan.output_port)

            counter.step(vertex.spec.name)
            item_kwargs = {k: _isolate_value(v) for k, v in base_kwargs.items()}
            if mapped_param.param_kind == inspect.Parameter.POSITIONAL_ONLY:
                pos_iter = iter(base_args)
                pos_args: list[Any] = []
                for b in vw.bindings:
                    if b.param.param_kind == inspect.Parameter.POSITIONAL_ONLY:
                        if b.param.name == mapped_param.name:
                            pos_args.append(_isolate_value(item))
                        else:
                            pos_args.append(_isolate_value(next(pos_iter)))
                call_args = tuple(pos_args)
            else:
                call_args = tuple(_isolate_value(a) for a in base_args)
                item_kwargs[mapped_param.name] = _isolate_value(item)

            art = await self._run_node_spec(
                vertex_id=f"{vertex.id}[{idx}]",
                spec=vertex.spec,
                args=call_args,
                kwargs=item_kwargs,
                run_id=run_id,
                try_mode=vertex.spec.try_mode,
            )
            return await self.artifact_store.get(art, vertex.spec.output)

        try:
            mapped_values = await self._run_concurrent_tasks(
                [_run_item(i, item) for i, item in enumerate(items)]
            )
        except Exception as exc:
            if vertex.try_mode:
                return await self._store_try_result(
                    ok=False,
                    error=exc,
                    node_name=vertex.spec.name,
                    run_id=run_id,
                    key=f"{vertex.id}:map",
                )
            raise

        item_out = (
            wrap_result_annotation(vertex.spec.output.annotation)
            if vertex.spec.try_mode
            else vertex.spec.output.annotation
        )
        list_ann: Any = (
            list[item_out]  # type: ignore[valid-type]
            if item_out not in (inspect.Parameter.empty, Any)
            else list[Any]
        )
        agg_ann = wrap_result_annotation(list_ann) if vertex.try_mode else list_ann
        out_port = build_port_spec(vertex.spec.name, agg_ann)
        out_val: Any = (
            Result(
                ok=True,
                value=mapped_values,
                error=None,
                node_name=vertex.spec.name,
            )
            if vertex.try_mode
            else mapped_values
        )
        agg_art = await self.artifact_store.put(
            out_val,
            out_port,
            run_id=run_id,
            key=f"{vertex.id}:map",
        )
        scope.record_output(
            vertex.spec.name,
            agg_art,
            out_port,
            effective_type=agg_ann,
            is_domain=is_domain_type(agg_ann),
        )
        return agg_art

    async def _eval_predicate(
        self,
        pred: Any,
        value: Any,
        *,
        run_id: str = "predicate",
        vertex_id: str = "predicate",
    ) -> bool:
        if isinstance(pred, NodeSpec) or (
            hasattr(pred, "spec") and isinstance(pred.spec, NodeSpec)
        ):
            pred_spec = pred if isinstance(pred, NodeSpec) else pred.spec
            p_args, p_kwargs = (
                pred._merge_bound_call((value,), {})
                if hasattr(pred, "_merge_bound_call")
                else ((value,), {})
            )
            art = await self._invoke_runner_with_policies(
                vertex_id=vertex_id,
                spec=pred_spec,
                args=p_args,
                kwargs=p_kwargs,
                run_id=run_id,
            )
            return bool(await self.artifact_store.get(art, pred_spec.output))
        if hasattr(pred, "graph") and hasattr(pred, "wiring"):
            return bool(await self.arun(pred, value))
        if hasattr(pred, "arun") and callable(pred.arun):
            return bool(await pred.arun(value))
        res = pred(value)
        if inspect.isawaitable(res):
            res = await res
        return bool(res)

    async def _emit_skipped_vertices(
        self,
        graph: GraphSpec,
        vertex_ids: Iterable[str],
    ) -> None:
        for v in _collect_vertices_by_ids(graph, vertex_ids):
            await self._emit_plugin_hook(
                "on_task_event",
                TaskEvent(
                    vertex_id=v.id,
                    node_name=_vertex_name(v),
                    status=TaskStatus.SKIPPED,
                    tags=_vertex_tags(v),
                ),
            )

    async def _execute_loop_vertex(
        self,
        vertex: LoopVertex,
        plan: WiringPlan,
        scope: _RunScope,
        *,
        run_id: str,
        counter: _StepCounter,
        override_pipe_name: str | None = None,
    ) -> Artifact[Any]:
        body_plan = plan.loop_plans[vertex.id]
        carry_port = plan.loop_carry_port.get(vertex.id)
        carry_param = plan.loop_carry_param.get(vertex.id)
        loop_scope = scope.clone() if vertex.try_mode else scope
        loop_art: Artifact[Any] = ValueArtifact(value=None)
        override_entry: str | None = override_pipe_name
        saved_hoisted = dict(loop_scope.hoisted_artifacts)

        async def _run_loop() -> Artifact[Any]:
            nonlocal loop_art, override_entry
            if override_entry is None and vertex.initial_kwargs:
                entry_vw = body_plan.vertex_wiring.get(vertex.body.entry_id)
                port_by_name = (
                    {b.param.name: b.param for b in entry_vw.bindings}
                    if entry_vw is not None
                    else {}
                )
                for k, val in vertex.initial_kwargs.items():
                    hp = port_by_name.get(k) or build_port_spec(k, Any)
                    loop_scope.hoisted_artifacts[k] = await self.artifact_store.put(
                        val,
                        hp,
                        run_id=run_id,
                        key=f"{vertex.id}:init:{k}",
                    )
            for iter_idx in range(vertex.max_steps):
                loop_art = await self._execute_graph(
                    vertex.body,
                    body_plan,
                    loop_scope,
                    run_id=run_id,
                    counter=counter,
                    initial_override_pipe=override_entry,
                )
                out_val = await self.artifact_store.get(loop_art, body_plan.output_port)
                if vertex.until is not None and await self._eval_predicate(
                    vertex.until,
                    out_val,
                    run_id=run_id,
                    vertex_id=f"{vertex.id}:until",
                ):
                    break
                if iter_idx + 1 < vertex.max_steps and carry_param is not None:
                    loop_scope.hoisted_artifacts[carry_param] = loop_art
                    loop_scope.last_artifact = (loop_art, body_plan.output_port)
                    if carry_port is not None and carry_port.is_domain:
                        d_key = canonical_domain_key(carry_port.annotation)
                        slots = loop_scope.domain_artifacts.setdefault(d_key, {})
                        for existing_prod in list(slots.keys()):
                            slots[existing_prod] = loop_art
                            loop_scope.written_domain.add((d_key, existing_prod))
                        slots[carry_param] = loop_art
                        loop_scope.written_domain.add((d_key, carry_param))
                    override_entry = carry_param
            return loop_art

        def _record_loop_try(res_art: Artifact[Any]) -> None:
            loop_name = vertex.body.name or "loop"
            wrapped_ann = wrap_result_annotation(body_plan.output_port.annotation)
            try_port = build_port_spec(loop_name, wrapped_ann)
            scope.record_output(
                loop_name,
                res_art,
                try_port,
                effective_type=wrapped_ann,
                is_domain=is_domain_type(wrapped_ann),
            )

        try:
            try:
                final_art = await _run_loop()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if vertex.try_mode:
                    res_art = await self._store_try_result(
                        ok=False,
                        error=exc,
                        node_name=vertex.body.name or "loop",
                        run_id=run_id,
                        key=f"{vertex.id}:loop",
                    )
                    _record_loop_try(res_art)
                    return res_art
                raise
        finally:
            loop_scope.hoisted_artifacts = saved_hoisted

        if vertex.try_mode:
            res_art = await self._wrap_try_success(
                final_art,
                body_plan.output_port,
                node_name=vertex.body.name or "loop",
                run_id=run_id,
                key=f"{vertex.id}:loop",
            )
            _record_loop_try(res_art)
            return res_art

        scope.last_artifact = (final_art, body_plan.output_port)
        return final_art

    async def _execute_graph(
        self,
        graph: GraphSpec,
        plan: WiringPlan,
        scope: _RunScope,
        *,
        run_id: str,
        counter: _StepCounter,
        initial_override_pipe: str | None = None,
    ) -> Artifact[Any]:
        try:
            art = await self._execute_graph_inner(
                graph,
                plan,
                scope,
                run_id=run_id,
                counter=counter,
                initial_override_pipe=initial_override_pipe,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if graph.try_mode:
                return await self._store_try_result(
                    ok=False,
                    error=exc,
                    node_name=graph.name or "flow",
                    run_id=run_id,
                    key=f"flow:{graph.entry_id}",
                )
            raise

        if graph.try_mode:
            return await self._wrap_try_success(
                art,
                _ANY_PORT,
                node_name=graph.name or "flow",
                run_id=run_id,
                key=f"flow:{graph.entry_id}",
            )
        return art

    async def _execute_graph_inner(
        self,
        graph: GraphSpec,
        plan: WiringPlan,
        scope: _RunScope,
        *,
        run_id: str,
        counter: _StepCounter,
        initial_override_pipe: str | None = None,
    ) -> Artifact[Any]:
        next_edges: dict[str, str] = {}
        route_edges: dict[str, RouteTransition] = {}
        back_edges: dict[str, list[tuple[int, BackEdgeTransition]]] = {}

        for edge_idx, trans in enumerate(graph.transitions):
            if isinstance(trans, NextTransition):
                next_edges[trans.from_id] = trans.to_id
            elif isinstance(trans, RouteTransition):
                route_edges[trans.from_id] = trans
            elif isinstance(trans, BackEdgeTransition):
                back_edges.setdefault(trans.from_id, []).append((edge_idx, trans))

        edge_jumps: dict[int, int] = {}
        cur_id: str | None = graph.entry_id
        last_art: Artifact[Any] = ValueArtifact(value=None)
        override_pipe_on_next: str | None = initial_override_pipe

        while cur_id is not None:
            vertex = graph.vertices[cur_id]

            if not isinstance(vertex, LoopVertex):
                counter.step(_vertex_name(vertex))
            vw = plan.vertex_wiring.get(cur_id, VertexWiring())

            if isinstance(vertex, TaskVertex):
                args, kwargs = await self._resolve_args(
                    vw, scope, override_pipe_name=override_pipe_on_next
                )
                override_pipe_on_next = None
                last_art = await self._run_node_spec(
                    vertex_id=vertex.id,
                    spec=vertex.spec,
                    args=args,
                    kwargs=kwargs,
                    run_id=run_id,
                    try_mode=vertex.try_mode,
                )
                eff_port = vertex.spec.output
                eff_try = vertex.try_mode or vertex.spec.try_mode
                eff_type = (
                    wrap_result_annotation(eff_port.annotation)
                    if eff_try
                    else eff_port.annotation
                )
                scope.record_output(
                    vertex.spec.name,
                    last_art,
                    eff_port,
                    effective_type=eff_type,
                    is_domain=is_domain_type(eff_type),
                )
            elif isinstance(vertex, SubflowVertex):
                last_art = await self._execute_subflow_vertex(
                    vertex,
                    vw,
                    scope,
                    run_id=run_id,
                    counter=counter,
                    override_pipe_name=override_pipe_on_next,
                )
                override_pipe_on_next = None
                eff_try = vertex.try_mode or vertex.spec.try_mode
                eff_sub_type = (
                    wrap_result_annotation(vertex.spec.output.subflow_output_type)
                    if eff_try
                    else vertex.spec.output.subflow_output_type
                )
                sub_port = PortSpec(
                    name=vertex.spec.name,
                    annotation=eff_sub_type,
                    is_domain=is_domain_type(eff_sub_type),
                )
                scope.record_output(
                    vertex.spec.name,
                    last_art,
                    sub_port,
                    effective_type=eff_sub_type,
                    is_domain=sub_port.is_domain,
                )
            elif isinstance(vertex, ParallelVertex):
                last_art = await self._execute_parallel_vertex(
                    vertex,
                    vw,
                    plan.parallel_plans[vertex.id],
                    scope,
                    run_id=run_id,
                    counter=counter,
                    override_pipe_name=override_pipe_on_next,
                )
                override_pipe_on_next = None
            elif isinstance(vertex, MapVertex):
                override_pipe_on_next = None
                last_art = await self._execute_map_vertex(
                    vertex,
                    vw,
                    plan,
                    scope,
                    run_id=run_id,
                    counter=counter,
                )
            elif isinstance(vertex, LoopVertex):
                last_art = await self._execute_loop_vertex(
                    vertex,
                    plan,
                    scope,
                    run_id=run_id,
                    counter=counter,
                    override_pipe_name=override_pipe_on_next,
                )
                override_pipe_on_next = None

            jumped = False
            for edge_idx, edge in back_edges.get(cur_id, ()):
                out_val = await self.artifact_store.get(last_art, _ANY_PORT)
                should_jump = (
                    True
                    if edge.when is None
                    else await self._eval_predicate(
                        edge.when,
                        out_val,
                        run_id=run_id,
                        vertex_id=f"{cur_id}:back",
                    )
                )
                if should_jump:
                    jumps = edge_jumps.get(edge_idx, 0)
                    if jumps >= edge.max_jumps:
                        raise MaxStepsExceededException(
                            f"Back-edge {edge.from_id}->{edge.to_id} exceeded "
                            f"max_jumps={edge.max_jumps}",
                            node_name=_vertex_name(vertex),
                            steps=jumps,
                            max_steps=edge.max_jumps,
                        )
                    edge_jumps[edge_idx] = jumps + 1
                    if scope.last_artifact is not None:
                        target_vw = plan.vertex_wiring.get(edge.to_id)
                        if target_vw is not None and target_vw.bindings:
                            pipe_found = False
                            for b in target_vw.bindings:
                                if isinstance(b.source, PipeSource):
                                    pipe_found = True
                                    if is_type_compatible(
                                        scope.last_artifact[1].annotation,
                                        b.param.annotation,
                                    ):
                                        override_pipe_on_next = b.param.name
                                    break
                            if not pipe_found:
                                compat = [
                                    b.param
                                    for b in target_vw.bindings
                                    if isinstance(
                                        b.source, (HoistedInputSource, DomainSource)
                                    )
                                    and is_type_compatible(
                                        scope.last_artifact[1].annotation,
                                        b.param.annotation,
                                    )
                                ]
                                if len(compat) == 1:
                                    override_pipe_on_next = compat[0].name
                                elif len(compat) > 1:
                                    req = [p for p in compat if not p.has_default]
                                    if len(req) == 1:
                                        override_pipe_on_next = req[0].name
                                    else:
                                        cands = req if len(req) > 1 else compat
                                        raise WiringError(
                                            "Ambiguous back-edge carry-over between "
                                            f"parameters {[p.name for p in cands]!r} "
                                            f"on vertex {edge.to_id!r}"
                                        )
                        elif plan.loop_ambiguous_carry.get(edge.to_id):
                            ambig = plan.loop_ambiguous_carry[edge.to_id]
                            raise WiringError(
                                "Ambiguous back-edge carry-over between "
                                f"parameters {list(ambig)!r} on vertex {edge.to_id!r}"
                            )
                        elif edge.to_id in plan.loop_carry_param:
                            override_pipe_on_next = plan.loop_carry_param[edge.to_id]
                    cur_id = edge.to_id
                    jumped = True
                    break
            if jumped:
                continue

            if cur_id in route_edges:
                rtrans = route_edges[cur_id]
                route_key = await self.artifact_store.get(last_art, _ANY_PORT)
                try:
                    chosen_id = rtrans.cases.get(route_key)
                except TypeError as exc:
                    raise LookupError(
                        f"Unhashable route key {route_key!r} from node "
                        f"{_vertex_name(vertex)!r}"
                    ) from exc
                matched_case_key = route_key if chosen_id is not None else None
                if chosen_id is None:
                    chosen_id = rtrans.default_id
                if chosen_id is None:
                    raise LookupError(
                        f"No route matched key {route_key!r} from node "
                        f"{_vertex_name(vertex)!r}"
                    )
                for key, vids in rtrans.branch_vertex_ids.items():
                    if matched_case_key is None or key != matched_case_key:
                        await self._emit_skipped_vertices(graph, vids)
                if matched_case_key is not None and rtrans.default_vertex_ids:
                    await self._emit_skipped_vertices(graph, rtrans.default_vertex_ids)
                cur_id = chosen_id
                continue

            cur_id = next_edges.get(cur_id)

        return last_art
