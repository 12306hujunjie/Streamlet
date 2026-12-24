"""Extension SPI protocols, DTOs, built-in middlewares/worker/store, and Mermaid."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import inspect
import logging
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NoReturn,
    Protocol,
    TypeAlias,
    runtime_checkable,
)

from pydantic import ValidationError
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
)

from .exceptions import NodeTimeoutError, NodeValidationError, RetryExhaustedError
from .ir import (
    FlowGraph,
    GraphEdge,
    GraphNode,
    build_type_adapter,
    normalize_tags,
)
from .retry import RetryPolicy, validate_positive_finite

if TYPE_CHECKING:
    from .engine import Engine

__all__ = [
    "ArtifactRef",
    "ArtifactStore",
    "FlowGraph",
    "GraphEdge",
    "GraphNode",
    "InMemoryStore",
    "LocalWorker",
    "LoggingPlugin",
    "NextTaskCall",
    "Observer",
    "RetryMiddleware",
    "StreamletPlugin",
    "TaskContext",
    "TaskEvent",
    "TaskMiddleware",
    "TaskSpec",
    "TaskStatus",
    "TimeoutMiddleware",
    "ValidationMiddleware",
    "Worker",
    "render_mermaid",
]


class TaskStatus(str, Enum):
    """Lifecycle states emitted for every executed or skipped task."""

    QUEUED = "queued"
    RUNNING = "running"
    RETRYING = "retrying"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class ArtifactRef:
    """Zero-copy reference to an externally stored artifact.

    Note:
        This dataclass is shallow-frozen; callers should not mutate ``metadata``
        in place after publishing a reference.
    """

    uri: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskSpec:
    """Pure stdlib-typed task descriptor passed across workers and middlewares."""

    id: str
    name: str
    fn: Callable[..., Any]
    kind: Literal["sync", "async"]
    signature: inspect.Signature
    output_type: Any = Any
    tags: frozenset[str] = field(default_factory=frozenset)
    retry: RetryPolicy | None = None
    timeout: float | None = None
    is_subflow: bool = False


@dataclass(frozen=True)
class TaskEvent:
    """Structured task lifecycle event delivered to :class:`Observer` hooks."""

    run_id: str
    task_id: str
    node_name: str
    status: TaskStatus
    tags: frozenset[str] = field(default_factory=frozenset)
    attempt: int = 1
    duration_ms: float = 0.0
    error: str | None = None
    item_index: int | None = None
    iteration: int | None = None


@dataclass(frozen=True)
class TaskContext:
    """Explicit per-task execution context shared across middlewares and workers.

    Attributes:
        cancel_event: Optional cooperative **per-task** cancellation event.
            Callers must allocate a dedicated ``threading.Event`` per task and
            never share one event across concurrent or sibling tasks.
    """

    run_id: str
    task_id: str
    store: ArtifactStore
    attempt: int = 1
    cancel_event: threading.Event | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    item_index: int | None = None
    iteration: int | None = None
    emit: Callable[[TaskEvent], Awaitable[None]] | None = None
    record_attempt: Callable[[int], None] | None = None


NextTaskCall: TypeAlias = Callable[
    [TaskSpec, tuple[Any, ...], dict[str, Any], TaskContext],
    Awaitable[Any],
]


@runtime_checkable
class ArtifactStore(Protocol):
    """Pluggable storage seam for inter-node payloads."""

    async def put(
        self,
        value: Any,
        *,
        run_id: str,
        key: str,
        type_hint: Any = Any,
    ) -> Any:
        """Persist ``value`` and return the stored value or an :class:`ArtifactRef`."""
        ...

    async def get(self, ref_or_value: Any, *, type_hint: Any = Any) -> Any:
        """Dereference ``ref_or_value`` back into a usable Python value."""
        ...


@runtime_checkable
class Worker(Protocol):
    """Pluggable execution seam matched by capability ``tags``."""

    @property
    def tags(self) -> frozenset[str]:
        """Capability tags advertised by this worker."""
        ...

    async def execute(
        self,
        task: TaskSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ctx: TaskContext,
    ) -> Any:
        """Execute a single task attempt and return a plain value or reference."""
        ...


@runtime_checkable
class TaskMiddleware(Protocol):
    """Onion-style middleware wrapping task execution around a :class:`Worker`."""

    async def __call__(
        self,
        call_next: NextTaskCall,
        task: TaskSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ctx: TaskContext,
    ) -> Any:
        """Intercept task execution and delegate downstream via ``call_next``."""
        ...


@runtime_checkable
class Observer(Protocol):
    """Lifecycle observer with default no-op hooks."""

    def on_flow_start(self, run_id: str, graph: FlowGraph) -> Any:
        """Called once before a flow run begins."""
        return None

    def on_task_event(self, event: TaskEvent) -> Any:
        """Called on each task lifecycle state transition."""
        return None

    def on_flow_end(
        self,
        run_id: str,
        graph: FlowGraph,
        error: BaseException | None = None,
    ) -> Any:
        """Called once when a flow run finishes or raises."""
        return None


@runtime_checkable
class StreamletPlugin(Protocol):
    """Flask-style extension registering capabilities onto an ``Engine`` instance."""

    def init_engine(self, engine: Engine) -> None:
        """Configure ``engine`` without storing mutable engine state on ``self``."""
        ...


class InMemoryStore:
    """Default in-memory :class:`ArtifactStore` passing plain values directly."""

    async def put(
        self,
        value: Any,
        *,
        run_id: str,
        key: str,
        type_hint: Any = Any,
    ) -> Any:
        """Return ``value`` unchanged for in-process passing."""
        del run_id, key, type_hint
        return value

    async def get(self, ref_or_value: Any, *, type_hint: Any = Any) -> Any:
        """Return plain values unchanged and reject unresolved :class:`ArtifactRef`s."""
        del type_hint
        if isinstance(ref_or_value, ArtifactRef):
            raise TypeError(
                f"InMemoryStore cannot resolve ArtifactRef {ref_or_value.uri!r}; "
                "configure a custom ArtifactStore on Engine"
            )
        return ref_or_value


def _invoke_sync(
    fn: Callable[..., Any],
    node_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Invoke a sync task and reject returned awaitables as non-retryable."""
    result = fn(*args, **kwargs)
    if inspect.isawaitable(result):
        if inspect.iscoroutine(result):
            result.close()
        err = TypeError(
            f"sync node '{node_name}' returned an awaitable; "
            "define the node function with 'async def' instead"
        )
        setattr(err, "retryable", False)  # noqa: B010
        raise err
    return result


async def _run_in_daemon_thread(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    cancel_event: threading.Event | None,
) -> Any:
    """Run ``fn`` on a daemon thread preserving ``ContextVar`` state."""
    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError("Task cancelled before worker thread started")
    loop = asyncio.get_running_loop()
    async_done = asyncio.Event()
    ctx = contextvars.copy_context()
    result_box: list[Any] = []
    error_box: list[BaseException] = []

    def _worker() -> None:
        try:
            result_box.append(ctx.run(fn, *args, **kwargs))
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


class LocalWorker:
    """Default in-process :class:`Worker` for async and sync callables."""

    def __init__(self, tags: Iterable[str] | str | None = None) -> None:
        self._tags = normalize_tags(tags)

    @property
    def tags(self) -> frozenset[str]:
        """Capability tags advertised by this worker."""
        return self._tags

    async def execute(
        self,
        task: TaskSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ctx: TaskContext,
    ) -> Any:
        """Execute ``task`` locally, using a daemon thread when cancellable."""
        if task.kind == "async":
            return await task.fn(*args, **kwargs)
        if task.timeout is None and ctx.cancel_event is None:
            return await asyncio.to_thread(
                _invoke_sync,
                task.fn,
                task.name,
                args,
                kwargs,
            )
        return await _run_in_daemon_thread(
            _invoke_sync,
            (task.fn, task.name, args, kwargs),
            {},
            ctx.cancel_event,
        )


_PARAM_VALIDATORS: dict[inspect._ParameterKind, Callable[[Any, Any], Any]] = {
    inspect.Parameter.VAR_POSITIONAL: lambda adapter, val: tuple(
        adapter.validate_python(item) for item in val
    ),
    inspect.Parameter.VAR_KEYWORD: lambda adapter, val: {
        k: adapter.validate_python(v) for k, v in val.items()
    },
}


def _validate_inputs(
    task: TaskSpec,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    sig = task.signature
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()

    for param_name, param in sig.parameters.items():
        adapter = build_type_adapter(param.annotation)
        if adapter is None:
            continue
        val = bound.arguments[param_name]
        validator = _PARAM_VALIDATORS.get(param.kind)
        try:
            bound.arguments[param_name] = (
                validator(adapter, val)
                if validator is not None
                else adapter.validate_python(val)
            )
        except ValidationError as exc:
            raise NodeValidationError(
                f"Input validation failed for parameter {param_name!r} of node "
                f"{task.name!r}: {exc}",
                phase="input",
                validation_error=exc,
                node_name=task.name,
            ) from exc

    out_pos: list[Any] = []
    out_kw: dict[str, Any] = {}
    remaining_pos = len(args)
    for param in sig.parameters.values():
        val = bound.arguments[param.name]
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            out_pos.extend(val)
            remaining_pos = 0
        elif param.kind == inspect.Parameter.VAR_KEYWORD:
            out_kw.update(val)
        elif param.kind == inspect.Parameter.POSITIONAL_ONLY or (
            remaining_pos > 0 and param.name not in kwargs
        ):
            out_pos.append(val)
            remaining_pos = max(0, remaining_pos - 1)
        else:
            out_kw[param.name] = val
    return tuple(out_pos), out_kw


class ValidationMiddleware:
    """Validate node inputs and outputs using cached Pydantic ``TypeAdapter``s."""

    async def __call__(
        self,
        call_next: NextTaskCall,
        task: TaskSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ctx: TaskContext,
    ) -> Any:
        """Validate inputs before calling downstream and outputs afterward."""
        out_args, out_kwargs = _validate_inputs(task, args, kwargs)
        result = await call_next(task, out_args, out_kwargs, ctx)
        if task.is_subflow or isinstance(result, ArtifactRef):
            return result
        out_adapter = build_type_adapter(task.output_type)
        if out_adapter is None:
            return result
        try:
            return out_adapter.validate_python(result)
        except ValidationError as exc:
            raise NodeValidationError(
                f"Output validation failed for node {task.name!r}: {exc}",
                phase="output",
                validation_error=exc,
                node_name=task.name,
            ) from exc


async def _await_with_timeout_py310_flag(
    awaitable: Awaitable[Any],
    timeout: float,
    node_name: str,
    expired_flag: list[bool],
) -> Any:
    inner: asyncio.Future[Any] = asyncio.ensure_future(awaitable)
    loop = asyncio.get_running_loop()
    timed_out = False

    def _on_timeout() -> None:
        nonlocal timed_out
        if not inner.done() and inner.cancel():
            timed_out = True

    handle = loop.call_later(timeout, _on_timeout)
    try:
        done, _ = await asyncio.wait({inner})
        finished = next(iter(done))
        if finished.cancelled():
            if timed_out:
                expired_flag.append(True)
                raise NodeTimeoutError(
                    f"Node {node_name!r} timed out after {timeout}s",
                    node_name=node_name,
                    timeout_seconds=timeout,
                )
            raise asyncio.CancelledError()
        exc = finished.exception()
        if exc is not None:
            raise exc
        return finished.result()
    finally:
        handle.cancel()
        if not inner.done():
            inner.cancel()
            await asyncio.gather(inner, return_exceptions=True)


def _prepare_cancel_event(
    ctx: TaskContext,
) -> tuple[TaskContext, threading.Event, bool]:
    if ctx.cancel_event is not None:
        return ctx, ctx.cancel_event, False
    cancel_event = threading.Event()
    return dataclasses.replace(ctx, cancel_event=cancel_event), cancel_event, True


class TimeoutMiddleware:
    """Enforce a total execution timeout with cooperative ``cancel_event`` support.

    Caller-supplied ``ctx.cancel_event`` instances are strictly **per-task** and
    must never be shared across concurrent or sibling tasks. The event is set
    only when this middleware invocation itself times out or receives
    ``asyncio.CancelledError`` (never for an inner ``NodeTimeoutError``).
    """

    async def __call__(
        self,
        call_next: NextTaskCall,
        task: TaskSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ctx: TaskContext,
    ) -> Any:
        """Apply ``task.timeout`` across downstream retries and worker execution."""
        if task.timeout is None:
            return await call_next(task, args, kwargs, ctx)
        timeout = validate_positive_finite("timeout", task.timeout)
        ctx, cancel_event, owns_cancel_event = _prepare_cancel_event(ctx)
        expired_flag: list[bool] = []
        coro = call_next(task, args, kwargs, ctx)
        try:
            if sys.version_info >= (3, 11):
                try:
                    async with asyncio.timeout(timeout) as cm:
                        return await coro
                except TimeoutError as exc:
                    if not cm.expired():
                        raise
                    expired_flag.append(True)
                    raise NodeTimeoutError(
                        f"Node {task.name!r} timed out after {timeout}s",
                        node_name=task.name,
                        timeout_seconds=timeout,
                    ) from exc
            else:
                return await _await_with_timeout_py310_flag(
                    coro, timeout, task.name, expired_flag
                )
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        except NodeTimeoutError:
            if expired_flag:
                cancel_event.set()
            raise
        finally:
            if owns_cancel_event:
                cancel_event.set()


def _is_cancelled(cancel_event: threading.Event | None) -> bool:
    return cancel_event is not None and cancel_event.is_set()


def _raise_if_cancelled(cancel_event: threading.Event | None, message: str) -> None:
    if _is_cancelled(cancel_event):
        raise asyncio.CancelledError(message)


def _record_attempt(ctx: TaskContext, attempt_num: int) -> None:
    if ctx.record_attempt is not None:
        ctx.record_attempt(attempt_num)


def _build_retrying_event(
    ctx: TaskContext,
    task: TaskSpec,
    retry_state: RetryCallState,
    attempt_start: float,
) -> TaskEvent:
    exc = retry_state.outcome.exception() if retry_state.outcome is not None else None
    elapsed_ms = max(0.0, (time.monotonic() - attempt_start) * 1000.0)
    return TaskEvent(
        run_id=ctx.run_id,
        task_id=ctx.task_id,
        node_name=task.name,
        status=TaskStatus.RETRYING,
        tags=task.tags,
        attempt=retry_state.attempt_number + 1,
        duration_ms=elapsed_ms,
        error=f"{type(exc).__name__}: {exc}" if exc is not None else None,
        item_index=ctx.item_index,
        iteration=ctx.iteration,
    )


def _build_async_retrying(
    policy: RetryPolicy,
    task: TaskSpec,
    ctx: TaskContext,
    attempt_start_ref: list[float],
) -> AsyncRetrying:
    async def _cancellable_sleep(delay: float) -> None:
        _raise_if_cancelled(ctx.cancel_event, "Task cancelled during retry backoff")
        await asyncio.sleep(delay)
        _raise_if_cancelled(ctx.cancel_event, "Task cancelled during retry backoff")

    async def _before_sleep(retry_state: RetryCallState) -> None:
        _raise_if_cancelled(ctx.cancel_event, "Task cancelled before retry")
        if ctx.emit is not None:
            await ctx.emit(
                _build_retrying_event(ctx, task, retry_state, attempt_start_ref[0])
            )

    def _should_retry(exc: BaseException) -> bool:
        return not _is_cancelled(ctx.cancel_event) and policy.should_retry(exc)

    def _on_retry_error(retry_state: RetryCallState) -> NoReturn:
        outcome = retry_state.outcome
        raw_exc = outcome.exception() if outcome is not None else None
        last_exc = raw_exc if isinstance(raw_exc, Exception) else None
        raise RetryExhaustedError(
            f"Node {task.name!r} exhausted {policy.max_attempts} attempts",
            node_name=task.name,
            attempts=policy.max_attempts,
            last_exception=last_exc,
        ) from raw_exc

    return AsyncRetrying(
        stop=stop_after_attempt(policy.max_attempts),
        wait=policy.build_wait(),
        retry=retry_if_exception(_should_retry),
        before_sleep=_before_sleep,
        sleep=_cancellable_sleep,
        retry_error_callback=_on_retry_error,
    )


class RetryMiddleware:
    """Retry failing task attempts using Tenacity 9 and ``task.retry``."""

    async def __call__(
        self,
        call_next: NextTaskCall,
        task: TaskSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ctx: TaskContext,
    ) -> Any:
        """Execute ``call_next`` honoring ``RetryPolicy`` and cancellation events."""
        _raise_if_cancelled(ctx.cancel_event, "Task cancelled before attempt")
        policy = task.retry
        if policy is None or policy.max_attempts == 1:
            _record_attempt(ctx, 1)
            return await call_next(
                task, args, kwargs, dataclasses.replace(ctx, attempt=1)
            )

        attempt_start_ref = [time.monotonic()]
        retrying = _build_async_retrying(policy, task, ctx, attempt_start_ref)
        async for attempt in retrying:
            with attempt:
                _raise_if_cancelled(ctx.cancel_event, "Task cancelled before attempt")
                attempt_num = attempt.retry_state.attempt_number
                attempt_start_ref[0] = time.monotonic()
                _record_attempt(ctx, attempt_num)
                attempt_ctx = dataclasses.replace(ctx, attempt=attempt_num)
                return await call_next(task, args, kwargs, attempt_ctx)
        raise RuntimeError("Retry loop exited unexpectedly")


class _ObserverHost(Protocol):
    """Minimal Engine capability required by :class:`LoggingPlugin`."""

    def add_observer(self, observer: Observer) -> Any:
        """Attach an observer to the host engine."""
        ...


class LoggingPlugin:
    """Built-in :class:`Observer` and :class:`StreamletPlugin` logging events."""

    def __init__(
        self,
        logger_name: str = "streamlet",
        level: int = logging.INFO,
    ) -> None:
        self._logger = logging.getLogger(logger_name)
        self._level = level

    def init_engine(self, engine: _ObserverHost) -> None:
        """Register this observer on ``engine`` without keeping an engine reference."""
        engine.add_observer(self)

    def on_flow_start(self, run_id: str, graph: FlowGraph) -> None:
        """Log flow start metadata."""
        self._logger.log(
            self._level,
            "Flow started: run_id=%s name=%s nodes=%d",
            run_id,
            graph.name or "unnamed",
            len(graph.nodes),
        )

    def on_task_event(self, event: TaskEvent) -> None:
        """Log a single task lifecycle transition."""
        self._logger.log(
            self._level,
            "Task event: run_id=%s task_id=%s node=%s status=%s attempt=%d "
            "duration_ms=%.2f%s",
            event.run_id,
            event.task_id,
            event.node_name,
            event.status.value,
            event.attempt,
            event.duration_ms,
            f" error={event.error}" if event.error else "",
        )

    def on_flow_end(
        self,
        run_id: str,
        graph: FlowGraph,
        error: BaseException | None = None,
    ) -> None:
        """Log flow completion or terminal failure."""
        if error is not None:
            self._logger.log(
                self._level,
                "Flow failed: run_id=%s name=%s error=%s",
                run_id,
                graph.name or "unnamed",
                error,
            )
            return
        self._logger.log(
            self._level,
            "Flow completed: run_id=%s name=%s",
            run_id,
            graph.name or "unnamed",
        )


_CONTAINER_KINDS: frozenset[str] = frozenset(
    {"scope", "parallel", "map", "loop", "fallback"}
)
_NODE_SHAPE_TEMPLATES: dict[str, str] = {
    "subflow": '{indent}{id}[["{label}"]]',
}
_DEFAULT_NODE_SHAPE = '{indent}{id}["{label}"]'
_EDGE_TEMPLATES: dict[str, tuple[str, bool]] = {
    "next": ("{indent}{source} --> {target}", False),
    "route": ('{indent}{source} -->|"{label}"| {target}', False),
    "default": ('{indent}{source} -->|"{label}"| {target}', True),
    "loop": ('{indent}{source} -.->|"{label}"| {target}', True),
    "fallback": ('{indent}{source} -.->|"{label}"| {target}', True),
    "depends": ('{indent}{source} -.->|"{label}"| {target}', True),
}
_DEFAULT_EDGE_TEMPLATE: tuple[str, bool] = (
    '{indent}{source} -.->|"{label}"| {target}',
    True,
)


def _escape_mermaid_label(text: str) -> str:
    return (
        text.replace('"', "'")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("|", "#124;")
    )


def _format_node_label(node: GraphNode) -> str:
    markers = [f"@{tag}" for tag in sorted(node.tags)]
    if node.try_mode:
        markers.append("try")
    suffix = f" [{' '.join(markers)}]" if markers else ""
    return _escape_mermaid_label(f"{node.name}{suffix}")


def _format_edge_line(edge: GraphEdge, indent: str) -> str:
    template, fallback_to_kind = _EDGE_TEMPLATES.get(edge.kind, _DEFAULT_EDGE_TEMPLATE)
    raw_label = edge.label or (edge.kind if fallback_to_kind else "")
    if edge.kind == "route" and not raw_label:
        return f"{indent}{edge.source} --> {edge.target}"
    return template.format(
        indent=indent,
        source=edge.source,
        target=edge.target,
        label=_escape_mermaid_label(raw_label),
    )


def _render_mermaid_node(
    node: GraphNode,
    indent: str,
    children_by_parent: dict[str | None, list[GraphNode]],
    rendered_nodes: set[str],
    lines: list[str],
) -> None:
    if node.id in rendered_nodes:
        return
    rendered_nodes.add(node.id)
    label = _format_node_label(node)
    if node.kind not in _CONTAINER_KINDS:
        shape = _NODE_SHAPE_TEMPLATES.get(node.kind, _DEFAULT_NODE_SHAPE)
        lines.append(shape.format(indent=indent, id=node.id, label=label))
        return
    lines.append(f'{indent}subgraph {node.id}["{label}"]')
    lines.append(f"{indent}    direction TB")
    for child in children_by_parent.get(node.id, ()):
        _render_mermaid_node(
            child, indent + "    ", children_by_parent, rendered_nodes, lines
        )
    lines.append(f"{indent}end")


def render_mermaid(graph: FlowGraph) -> str:
    """Render an immutable :class:`FlowGraph` into Mermaid ``flowchart TD`` syntax.

    Supports nested subgraphs via ``GraphNode.parent_id``, subflow double-border
    nodes, safe label escaping, and dashed edges for ``depends``, ``loop``, and
    ``fallback`` relationships.

    Args:
        graph: Compiled public :class:`FlowGraph` snapshot.

    Returns:
        Mermaid diagram text.
    """
    lines: list[str] = ["flowchart TD"]
    node_ids = {node.id for node in graph.nodes}
    children_by_parent: dict[str | None, list[GraphNode]] = {}
    for node in graph.nodes:
        parent_key = node.parent_id if node.parent_id in node_ids else None
        children_by_parent.setdefault(parent_key, []).append(node)

    rendered_nodes: set[str] = set()
    # Root pass first; second pass ensures malformed parent_id cycles still render.
    for node in (*children_by_parent.get(None, ()), *graph.nodes):
        _render_mermaid_node(node, "    ", children_by_parent, rendered_nodes, lines)

    edge_lines = (_format_edge_line(edge, "    ") for edge in graph.edges)
    lines.extend(dict.fromkeys(edge_lines))
    return "\n".join(lines)
