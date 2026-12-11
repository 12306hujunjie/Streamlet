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
from typing import Any, TypeVar, cast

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
    ScopeVertex,
    TaskVertex,
    Vertex,
    build_node_signature,
    build_port_spec,
    is_domain_type,
    merge_bound_call,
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
    ParamBinding,
    PipeSource,
    ProducerNameSource,
    VertexWiring,
    WiringPlan,
    canonical_domain_key,
    compile_wiring,
    find_vertex_carry_port,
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
    explicit_args = set(bound.arguments)
    bound.apply_defaults()

    port_by_name = {p.name: p for p in spec.params}
    for param_name, val in list(bound.arguments.items()):
        if param_name not in explicit_args:
            val = _isolate_value(val)
            bound.arguments[param_name] = val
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
    if isinstance(value, (dict, list, set, bytearray, BaseModel)) or (
        is_dataclass(value) and not isinstance(value, type)
    ):
        try:
            return copy.deepcopy(value)
        except Exception:
            return copy.copy(value)
    if isinstance(value, tuple):
        items = tuple(_isolate_value(x) for x in value)
        if all(a is b for a, b in zip(items, value, strict=True)):
            return value
        if hasattr(type(value), "_fields"):
            return type(value)(*items)
        return items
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
        replace_domain: bool = False,
    ) -> None:
        eff_type = effective_type if effective_type is not None else port.annotation
        eff_domain = is_domain if is_domain is not None else port.is_domain
        self.named_artifacts[producer_name] = artifact
        self.written_named.add(producer_name)
        self.last_artifact = (artifact, port)
        if eff_domain:
            key = canonical_domain_key(eff_type)
            if replace_domain:
                self.replace_domain_artifact(key, producer_name, artifact)
            else:
                self.domain_artifacts.setdefault(key, {})[producer_name] = artifact
                self.written_domain.add((key, producer_name))

    def replace_domain_artifact(
        self,
        key: Any,
        producer_name: str,
        artifact: Artifact[Any],
    ) -> None:
        self.domain_artifacts[key] = {producer_name: artifact}
        self.written_domain = {
            entry for entry in self.written_domain if entry[0] != key
        }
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
    if isinstance(vertex, ScopeVertex):
        return vertex.name or vertex.body.name or "scope"
    if isinstance(vertex, MapVertex):
        return vertex.name or vertex.body.name or "map"
    return vertex.spec.name


def _vertex_tags(vertex: Vertex) -> frozenset[str]:
    return vertex.spec.tags if isinstance(vertex, TaskVertex) else frozenset()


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
        elif isinstance(v, (LoopVertex, ScopeVertex)):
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
        self.default_runner: Runner = (
            default_runner if default_runner is not None else LocalRunner()
        )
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
        self.artifact_store: ArtifactStore = (
            artifact_store if artifact_store is not None else InMemoryArtifactStore()
        )
        self.plugins: tuple[FlowPlugin, ...] = (
            tuple(plugins) if plugins is not None else ()
        )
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
        result_port: PortSpec = _RESULT_PORT,
    ) -> Artifact[Any]:
        return await self.artifact_store.put(
            Result(ok=ok, value=value, error=error, node_name=node_name),
            result_port,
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
        result_port: PortSpec = _RESULT_PORT,
    ) -> Artifact[Any]:
        raw_val = await self.artifact_store.get(artifact, port)
        return await self._store_try_result(
            ok=True,
            value=raw_val,
            node_name=node_name,
            run_id=run_id,
            key=key,
            result_port=result_port,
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
        """Asynchronously execute a GraphSpec, Flow, or Node."""
        if hasattr(target, "_to_flow") and callable(target._to_flow):
            target = target._to_flow()
        if isinstance(target, GraphSpec):
            graph = target
            plan = wiring if wiring is not None else compile_wiring(graph)
        elif hasattr(target, "graph") and hasattr(target, "wiring"):
            graph = target.graph
            plan = wiring if wiring is not None else target.wiring
        else:
            raise TypeError(
                "Engine expects a Flow, GraphSpec, or Node, "
                f"got {type(target).__name__}"
            )

        if plan.deferred_error is not None:
            raise plan.deferred_error

        bound = plan.signature.bind(*args, **kwargs)
        explicit_args = set(bound.arguments)
        bound.apply_defaults()

        run_id = uuid.uuid4().hex
        scope = _RunScope()
        for hp in plan.hoisted_params:
            val = bound.arguments[hp.name]
            if hp.name not in explicit_args:
                val = _isolate_value(val)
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
            final_val = await self.artifact_store.get(final_art, plan.output_port)
        except BaseException as exc:
            await self._emit_plugin_hook("on_flow_end", graph, run_id, exc)
            raise

        await self._emit_plugin_hook("on_flow_end", graph, run_id, None)
        return final_val

    async def _resolve_binding(
        self,
        binding: ParamBinding,
        scope: _RunScope,
        *,
        override_pipe_name: str | None = None,
    ) -> Any:
        param = binding.param
        src = binding.source
        if override_pipe_name is not None and param.name == override_pipe_name:
            if scope.last_artifact is None:
                raise WiringError(f"Missing loop carry-over value for {param.name!r}")
            return await self.artifact_store.get(scope.last_artifact[0], param)
        if isinstance(src, BoundValueSource):
            return _isolate_value(src.value)
        if isinstance(src, PipeSource):
            if scope.last_artifact is None:
                raise WiringError(
                    f"Missing upstream pipe output for parameter {param.name!r}"
                )
            return await self.artifact_store.get(scope.last_artifact[0], param)
        if isinstance(src, DomainSource):
            key = canonical_domain_key(src.domain_type)
            slots = scope.domain_artifacts.get(key, {})
            art = slots.get(src.producer_name)
            if art is None and len(slots) == 1:
                art = next(iter(slots.values()))
            if art is None:
                raise WiringError(
                    f"Missing Domain artifact {src.domain_type!r} for {param.name!r}"
                )
            return await self.artifact_store.get(art, param)
        if isinstance(src, ProducerNameSource):
            art = scope.named_artifacts.get(src.producer_name)
            if art is None:
                raise WiringError(
                    f"Missing named artifact {src.producer_name!r} for {param.name!r}"
                )
            return await self.artifact_store.get(art, param)
        if isinstance(src, HoistedInputSource):
            art = scope.hoisted_artifacts.get(src.input_name)
            if art is None:
                raise WiringError(
                    f"Missing flow argument {src.input_name!r} for {param.name!r}"
                )
            return await self.artifact_store.get(art, param)
        if isinstance(src, OptionalScopeSource):
            art = None
            if src.producer_name is not None:
                art = scope.named_artifacts.get(src.producer_name)
            if art is None and src.domain_type is not None:
                key = canonical_domain_key(src.domain_type)
                slots = scope.domain_artifacts.get(key, {})
                if slots:
                    art = next(reversed(slots.values()))
            return (
                await self.artifact_store.get(art, param)
                if art is not None
                else _isolate_value(param.default)
            )
        raise WiringError(f"Unsupported binding source {src!r} for {param.name!r}")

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
            val = await self._resolve_binding(
                binding, scope, override_pipe_name=override_pipe_name
            )
            if binding.param.param_kind == inspect.Parameter.POSITIONAL_ONLY:
                args.append(val)
            else:
                kwargs[binding.param.name] = val
        return tuple(args), kwargs

    async def _run_with_lifecycle(
        self,
        *,
        vertex_id: str,
        spec: NodeSpec,
        run_id: str,
        try_mode: bool,
        body: Callable[[], Awaitable[Artifact[Any]]],
        result_port: PortSpec = _RESULT_PORT,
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
                    result_port=result_port,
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
    ) -> Artifact[Any]:
        eff_try = spec.try_mode
        result_port = (
            build_port_spec("return", wrap_result_annotation(spec.output.annotation))
            if eff_try
            else _RESULT_PORT
        )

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
                    result_port=result_port,
                )
            return artifact

        return await self._run_with_lifecycle(
            vertex_id=vertex_id,
            spec=spec,
            run_id=run_id,
            try_mode=eff_try,
            body=_body,
            result_port=result_port,
        )

    async def _run_subflow_spec(
        self,
        *,
        vertex_id: str,
        spec: NodeSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        scope: _RunScope,
        run_id: str,
        counter: _StepCounter,
    ) -> Artifact[Any]:
        eff_try = spec.try_mode
        sub_out_port = build_port_spec("return", spec.output.subflow_output_type)
        result_port = (
            build_port_spec(
                "return", wrap_result_annotation(spec.output.subflow_output_type)
            )
            if eff_try
            else _RESULT_PORT
        )

        async def _body() -> Artifact[Any]:
            plan_art = await self._invoke_runner_with_policies(
                vertex_id=vertex_id,
                spec=spec,
                args=args,
                kwargs=kwargs,
                run_id=run_id,
            )
            flow_obj = (
                plan_art.value
                if isinstance(plan_art, ValueArtifact)
                else await self.artifact_store.get(plan_art, spec.output)
            )
            if not (hasattr(flow_obj, "graph") and hasattr(flow_obj, "wiring")):
                raise ValidationOutputException(
                    f"Dynamic subflow node {spec.name!r} must return a Flow, "
                    f"got {type(flow_obj).__name__}",
                    node_name=spec.name,
                )
            sub_graph: GraphSpec = flow_obj.graph
            sub_wiring: WiringPlan = flow_obj.wiring
            if sub_wiring.deferred_error is not None:
                raise sub_wiring.deferred_error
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
                        _isolate_value(hp.default),
                        hp,
                        run_id=run_id,
                        key=f"{vertex_id}:default:{hp.name}",
                    )
                    continue
                raise WiringError(
                    f"Missing parameter {hp.name!r} for dynamic subflow returned by "
                    f"{spec.name!r}",
                    node_name=spec.name,
                )

            sub_art = await self._execute_graph(
                sub_graph,
                sub_wiring,
                child_scope,
                run_id=run_id,
                counter=counter,
            )
            sub_val = await self.artifact_store.get(sub_art, sub_out_port)
            if sub_out_port.adapter is not None:
                try:
                    sub_val = sub_out_port.adapter.validate_python(sub_val)
                except ValidationError as exc:
                    raise ValidationOutputException(
                        f"Dynamic subflow output validation failed for "
                        f"{spec.name!r}: {exc}",
                        validation_error=exc,
                        node_name=spec.name,
                    ) from exc

            if eff_try:
                return await self._store_try_result(
                    ok=True,
                    value=sub_val,
                    node_name=spec.name,
                    run_id=run_id,
                    key=f"{vertex_id}:{spec.name}",
                    result_port=result_port,
                )
            return await self.artifact_store.put(
                sub_val,
                sub_out_port,
                run_id=run_id,
                key=f"{vertex_id}:{spec.name}",
            )

        return await self._run_with_lifecycle(
            vertex_id=vertex_id,
            spec=spec,
            run_id=run_id,
            try_mode=eff_try,
            body=_body,
            result_port=result_port,
        )

    async def _execute_scope_vertex(
        self,
        vertex: ScopeVertex,
        scope_plan: WiringPlan,
        scope: _RunScope,
        *,
        run_id: str,
        counter: _StepCounter,
        override_pipe_name: str | None = None,
    ) -> Artifact[Any]:
        exec_scope = scope.clone() if vertex.try_mode else scope
        saved_hoisted = dict(exec_scope.hoisted_artifacts)
        seeded_domains: list[tuple[Any, str]] = []
        scope_name = vertex.name or vertex.body.name or "scope"
        wrapped_ann = (
            wrap_result_annotation(scope_plan.output_type) if vertex.try_mode else None
        )
        try_port = (
            build_port_spec(scope_name, wrapped_ann)
            if wrapped_ann is not None
            else _RESULT_PORT
        )

        if vertex.bound_inputs:
            hp_by_name = {hp.name: hp for hp in scope_plan.hoisted_params}
            for k, val in vertex.bound_inputs.items():
                if k == override_pipe_name:
                    continue
                port = hp_by_name.get(k) or build_port_spec(k, Any)
                art = await self.artifact_store.put(
                    _isolate_value(val),
                    port,
                    run_id=run_id,
                    key=f"{vertex.id}:bound:{k}",
                )
                exec_scope.hoisted_artifacts[k] = art
                if port.is_domain:
                    d_key = canonical_domain_key(port.annotation)
                    if not exec_scope.domain_artifacts.get(d_key):
                        exec_scope.domain_artifacts[d_key] = {k: art}
                        seeded_domains.append((d_key, k))

        try:
            body_art = await self._execute_graph(
                vertex.body,
                scope_plan,
                exec_scope,
                run_id=run_id,
                counter=counter,
                initial_override_pipe=override_pipe_name,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if vertex.try_mode:
                err_art = await self._store_try_result(
                    ok=False,
                    error=exc,
                    node_name=scope_name,
                    run_id=run_id,
                    key=f"{vertex.id}:{scope_name}",
                    result_port=try_port,
                )
                scope.record_output(
                    scope_name,
                    err_art,
                    try_port,
                    effective_type=wrapped_ann,
                    is_domain=is_domain_type(wrapped_ann),
                )
                return err_art
            raise
        finally:
            if not vertex.try_mode:
                exec_scope.hoisted_artifacts = saved_hoisted
                for d_key, k in seeded_domains:
                    if (d_key, k) not in exec_scope.written_domain:
                        slots = exec_scope.domain_artifacts.get(d_key)
                        if slots is not None and k in slots:
                            slots.pop(k, None)
                            if not slots:
                                exec_scope.domain_artifacts.pop(d_key, None)

        if vertex.try_mode:
            inner_port = (
                scope_plan.output_port
                if scope_plan.output_port.annotation is not inspect.Parameter.empty
                else (
                    exec_scope.last_artifact[1]
                    if exec_scope.last_artifact is not None
                    else _ANY_PORT
                )
            )
            ok_art = await self._wrap_try_success(
                body_art,
                inner_port,
                node_name=scope_name,
                run_id=run_id,
                key=f"{vertex.id}:{scope_name}",
                result_port=try_port,
            )
            scope.record_output(
                scope_name,
                ok_art,
                try_port,
                effective_type=wrapped_ann,
                is_domain=is_domain_type(wrapped_ann),
            )
            return ok_art

        return body_art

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

        results = await self._run_concurrent_tasks(
            [
                _run_branch(b, bp)
                for b, bp in zip(vertex.branches, branch_plans, strict=True)
            ]
        )

        domain_branch_writers: dict[Any, list[tuple[int, str, Artifact[Any]]]] = {}
        for b_idx, (_, bscope) in enumerate(results):
            for k in bscope.written_named:
                scope.named_artifacts[k] = bscope.named_artifacts[k]
                scope.written_named.add(k)
            for dk, pn in bscope.written_domain:
                domain_branch_writers.setdefault(dk, []).append(
                    (b_idx, pn, bscope.domain_artifacts[dk][pn])
                )
        for dk, entries in domain_branch_writers.items():
            touched_branches = {b_idx for b_idx, _, _ in entries}
            unique_prods = {pn for _, pn, _ in entries}
            if len(touched_branches) == 1 and len(unique_prods) == 1:
                _, pn, art = entries[-1]
                scope.replace_domain_artifact(dk, pn, art)
            else:
                for _, pn, art in entries:
                    scope.domain_artifacts.setdefault(dk, {})[pn] = art
                    scope.written_domain.add((dk, pn))

        if vw.parallel_mode == "homogeneous":
            values = [
                await self.artifact_store.get(art, bp.output_port)
                for (art, _), bp in zip(results, branch_plans, strict=True)
            ]
            agg_port = build_port_spec("parallel", vw.parallel_output_type)
            agg_art = await self.artifact_store.put(
                values,
                agg_port,
                run_id=run_id,
                key=f"{vertex.id}:parallel",
            )
            scope.last_artifact = (agg_art, agg_port)
            return agg_art

        scope.last_artifact = None
        return results[-1][0]

    async def _execute_map_vertex(
        self,
        vertex: MapVertex,
        vw: VertexWiring,
        plan: WiringPlan,
        scope: _RunScope,
        *,
        run_id: str,
        counter: _StepCounter,
        override_pipe_name: str | None = None,
    ) -> Artifact[Any]:
        mapped_param = vw.mapped_param
        if mapped_param is None:
            raise WiringError(f"MapVertex {vertex.id!r} missing mapped_param")

        map_name = vertex.name or vertex.body.name or "map"
        body_plan = plan.map_body_plans[vertex.id]

        if override_pipe_name == mapped_param.name and scope.last_artifact is not None:
            seq_art, seq_port = scope.last_artifact
        elif vw.mapped_from_hoisted is not None:
            seq_art = scope.hoisted_artifacts[vw.mapped_from_hoisted]
            seq_ann: Any = (
                cast("Any", Sequence)[mapped_param.annotation]
                if mapped_param.annotation not in (inspect.Parameter.empty, Any)
                else Sequence[Any]
            )
            seq_port = next(
                (hp for hp in plan.hoisted_params if hp.name == vw.mapped_from_hoisted),
                None,
            ) or build_port_spec(mapped_param.name, seq_ann)
        elif scope.last_artifact is not None:
            seq_art, seq_port = scope.last_artifact
        else:
            raise WiringError(f".map() on {map_name!r} missing upstream sequence")

        items_raw = await self.artifact_store.get(seq_art, seq_port)
        if not isinstance(items_raw, Iterable):
            raise TypeError(
                f".map() on {map_name!r} requires an Iterable, "
                f"got {type(items_raw).__name__}"
            )
        items = list(items_raw)

        non_mapped_override = (
            override_pipe_name if override_pipe_name != mapped_param.name else None
        )
        base_by_name = {
            b.param.name: await self._resolve_binding(
                b, scope, override_pipe_name=non_mapped_override
            )
            for b in vw.bindings
            if b.param.name != mapped_param.name
        }

        item_out = body_plan.output_type
        list_ann: Any = (
            cast("Any", list)[item_out]
            if item_out not in (inspect.Parameter.empty, Any)
            else list[Any]
        )
        out_port = build_port_spec(map_name, list_ann)

        async def _run_item(idx: int, item: Any) -> Any:
            item_scope = scope.clone()
            item_art = await self.artifact_store.put(
                _isolate_value(item),
                mapped_param,
                run_id=run_id,
                key=f"{vertex.id}[{idx}]:{mapped_param.name}",
            )
            item_scope.hoisted_artifacts[mapped_param.name] = item_art
            if mapped_param.is_domain:
                item_scope.replace_domain_artifact(
                    canonical_domain_key(mapped_param.annotation),
                    mapped_param.name,
                    item_art,
                )
            for b in vw.bindings:
                if b.param.name == mapped_param.name:
                    continue
                item_scope.hoisted_artifacts[
                    b.param.name
                ] = await self.artifact_store.put(
                    _isolate_value(base_by_name[b.param.name]),
                    b.param,
                    run_id=run_id,
                    key=f"{vertex.id}[{idx}]:{b.param.name}",
                )
            art = await self._execute_graph(
                vertex.body,
                body_plan,
                item_scope,
                run_id=run_id,
                counter=counter,
            )
            return await self.artifact_store.get(art, body_plan.output_port)

        mapped_values = await self._run_concurrent_tasks(
            [_run_item(i, item) for i, item in enumerate(items)]
        )
        agg_art = await self.artifact_store.put(
            mapped_values,
            out_port,
            run_id=run_id,
            key=f"{vertex.id}:map",
        )
        scope.record_output(
            map_name,
            agg_art,
            out_port,
            effective_type=list_ann,
            is_domain=is_domain_type(list_ann),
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
            p_args, p_kwargs = merge_bound_call(
                pred_spec, (value,), {}, isolate=_isolate_value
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
        loop_art: Artifact[Any] = ValueArtifact(value=None)
        override_entry: str | None = override_pipe_name
        saved_hoisted = dict(scope.hoisted_artifacts)

        try:
            for iter_idx in range(vertex.max_steps):
                loop_art = await self._execute_graph(
                    vertex.body,
                    body_plan,
                    scope,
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
                    scope.hoisted_artifacts[carry_param] = loop_art
                    scope.last_artifact = (loop_art, body_plan.output_port)
                    if carry_port is not None and carry_port.is_domain:
                        d_key = canonical_domain_key(carry_port.annotation)
                        scope.replace_domain_artifact(d_key, carry_param, loop_art)
                    override_entry = carry_param
        finally:
            scope.hoisted_artifacts = saved_hoisted

        scope.last_artifact = (loop_art, body_plan.output_port)
        return loop_art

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

            if not isinstance(vertex, (LoopVertex, ScopeVertex)):
                counter.step(_vertex_name(vertex))
            vw = plan.vertex_wiring.get(cur_id, VertexWiring())

            if isinstance(vertex, TaskVertex):
                args, kwargs = await self._resolve_args(
                    vw, scope, override_pipe_name=override_pipe_on_next
                )
                override_pipe_on_next = None
                if vertex.spec.output.is_subflow:
                    last_art = await self._run_subflow_spec(
                        vertex_id=vertex.id,
                        spec=vertex.spec,
                        args=args,
                        kwargs=kwargs,
                        scope=scope,
                        run_id=run_id,
                        counter=counter,
                    )
                    raw_out_type = vertex.spec.output.subflow_output_type
                else:
                    last_art = await self._run_node_spec(
                        vertex_id=vertex.id,
                        spec=vertex.spec,
                        args=args,
                        kwargs=kwargs,
                        run_id=run_id,
                    )
                    raw_out_type = vertex.spec.output.annotation
                eff_type = (
                    wrap_result_annotation(raw_out_type)
                    if vertex.spec.try_mode
                    else raw_out_type
                )
                rec_port = (
                    build_port_spec(vertex.spec.name, eff_type)
                    if (vertex.spec.try_mode or vertex.spec.output.is_subflow)
                    else vertex.spec.output
                )
                eff_domain = is_domain_type(eff_type)
                out_domain_key = canonical_domain_key(eff_type) if eff_domain else None
                refined_domain = out_domain_key is not None and any(
                    b.param.is_domain
                    and (
                        canonical_domain_key(b.param.annotation) == out_domain_key
                        or is_type_compatible(eff_type, b.param.annotation)
                    )
                    for b in vw.bindings
                )
                scope.record_output(
                    vertex.spec.name,
                    last_art,
                    rec_port,
                    effective_type=eff_type,
                    is_domain=eff_domain,
                    replace_domain=refined_domain,
                )
            elif isinstance(vertex, ScopeVertex):
                last_art = await self._execute_scope_vertex(
                    vertex,
                    plan.scope_plans[vertex.id],
                    scope,
                    run_id=run_id,
                    counter=counter,
                    override_pipe_name=override_pipe_on_next,
                )
                override_pipe_on_next = None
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
                last_art = await self._execute_map_vertex(
                    vertex,
                    vw,
                    plan,
                    scope,
                    run_id=run_id,
                    counter=counter,
                    override_pipe_name=override_pipe_on_next,
                )
                override_pipe_on_next = None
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
            last_port = (
                scope.last_artifact[1] if scope.last_artifact is not None else _ANY_PORT
            )
            for edge_idx, edge in back_edges.get(cur_id, ()):
                out_val = await self.artifact_store.get(last_art, last_port)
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
                        carry_port, ambig = find_vertex_carry_port(
                            graph,
                            plan,
                            edge.to_id,
                            scope.last_artifact[1].annotation,
                            bound_names=plan.bound_names,
                        )
                        if ambig:
                            raise WiringError(
                                "Ambiguous back-edge carry-over between "
                                f"parameters {list(ambig)!r} on vertex {edge.to_id!r}"
                            )
                        if carry_port is not None:
                            override_pipe_on_next = carry_port.name
                            scope.hoisted_artifacts[carry_port.name] = last_art
                            if carry_port.is_domain:
                                d_key = canonical_domain_key(carry_port.annotation)
                                scope.replace_domain_artifact(
                                    d_key, carry_port.name, last_art
                                )
                    cur_id = edge.to_id
                    jumped = True
                    break
            if jumped:
                continue

            if cur_id in route_edges:
                rtrans = route_edges[cur_id]
                route_port = (
                    scope.last_artifact[1]
                    if scope.last_artifact is not None
                    else _ANY_PORT
                )
                route_key = await self.artifact_store.get(last_art, route_port)
                try:
                    matched_case = route_key in rtrans.cases
                except TypeError as exc:
                    raise LookupError(
                        f"Unhashable route key {route_key!r} from node "
                        f"{_vertex_name(vertex)!r}"
                    ) from exc
                chosen_id = (
                    rtrans.cases[route_key] if matched_case else rtrans.default_id
                )
                if chosen_id is None:
                    raise LookupError(
                        f"No route matched key {route_key!r} from node "
                        f"{_vertex_name(vertex)!r}"
                    )
                for key, vids in rtrans.branch_vertex_ids.items():
                    if not matched_case or key != route_key:
                        await self._emit_skipped_vertices(graph, vids)
                if matched_case and rtrans.default_vertex_ids:
                    await self._emit_skipped_vertices(graph, rtrans.default_vertex_ids)
                cur_id = chosen_id
                continue

            cur_id = next_edges.get(cur_id)

        return last_art
