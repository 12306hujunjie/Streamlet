"""Default Tier-1 :class:`FlowRunner` interpreting Flow IR via Tier-2 plugins."""

from __future__ import annotations

import asyncio
import functools
import inspect
import sys
import time
import uuid
import warnings
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Final, TypeAlias, TypeVar

from streamlet import ir, spi
from streamlet.compiler import CompiledFlow, PipeMode, compile_flow, to_static_path
from streamlet.exceptions import (
    FlowControlSignal,
    FlowControlSignalGroup,
    FlowTimeoutError,
    NodeTimeoutError,
    RetryExhaustedError,
    WiringError,
)
from streamlet.ir import EMPTY_MAPPING, Expr, NodeSpec, StepPath

__all__ = ["InterpreterRunner", "await_with_timeout"]

_T = TypeVar("_T")
_Outputs: TypeAlias = dict[StepPath, Any]
_MAX_SUBFLOW_DEPTH: Final[int] = 64
_PASSTHROUGH_ERRORS: Final[tuple[type[Exception], ...]] = (
    WiringError,
    FlowTimeoutError,
)


class _NoPipeType:
    __slots__ = ()


_NO_PIPE: Final[_NoPipeType] = _NoPipeType()
_ACTIVE_ATTEMPT: ContextVar[list[int] | None] = ContextVar("sl_attempt", default=None)


@dataclass(frozen=True, slots=True)
class _Frame:
    step_path: StepPath
    scope_prefixes: tuple[StepPath, ...]
    active_error: spi.ErrorRecord | None = None
    pipe: Any = _NO_PIPE
    entry_args: tuple[Any, ...] = ()
    entry_kwargs: Mapping[str, Any] = EMPTY_MAPPING
    is_entry: bool = False
    bound_args: tuple[Any, ...] = ()
    bound_kwargs: Mapping[str, Any] = EMPTY_MAPPING
    repeat_loop_path: StepPath | None = None
    bind_depth: int = 0

    def step(self, *segments: str, **updates: Any) -> _Frame:
        return replace(self, step_path=(*self.step_path, *segments), **updates)

    def with_pipe(self, pipe: Any = _NO_PIPE, **updates: Any) -> _Frame:
        return _Frame(
            step_path=self.step_path,
            scope_prefixes=self.scope_prefixes,
            active_error=self.active_error,
            pipe=pipe,
            **updates,
        )


@dataclass(slots=True)
class _RunState:
    runner: InterpreterRunner
    run_id: str
    flow_name: str
    compiled: CompiledFlow
    metadata: Mapping[str, Any]
    flow_deadline_mono: float | None
    chain: spi.NextCall
    subflow_depth: int = 0
    handle_executors: dict[int, spi.Executor] = field(default_factory=dict)

    @property
    def events_active(self) -> bool:
        return bool(self.runner._components.observers)


def _default_flow_name(expr: Expr) -> str:
    if isinstance(expr, ir.Named):
        return expr.alias
    if isinstance(expr, ir.NodeExpr):
        return expr.spec.name
    return "flow"


async def _emit_event(observers: tuple[spi.Observer, ...], event: spi.Event) -> None:
    for observer in observers:
        try:
            result = observer(event)
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            message = f"Observer {observer!r} failed: {type(exc).__name__}: {exc}"
            warnings.warn(message, RuntimeWarning, stacklevel=3)


async def _await_with_timeout_py310(
    coro: Awaitable[_T], timeout_s: float, on_timeout: Callable[[], BaseException]
) -> _T:
    task: asyncio.Future[_T] = asyncio.ensure_future(coro)
    timed_out = False

    def _fire_timeout() -> None:
        nonlocal timed_out
        if not task.done() and task.cancel():
            timed_out = True

    timer_handle = asyncio.get_running_loop().call_later(timeout_s, _fire_timeout)
    try:
        done, _ = await asyncio.wait({task})
        finished = next(iter(done))
        if finished.cancelled():
            raise on_timeout() if timed_out else asyncio.CancelledError()
        exc = finished.exception()
        if exc is not None:
            raise exc
        return finished.result()
    finally:
        timer_handle.cancel()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def await_with_timeout(
    coro: Awaitable[_T], timeout_s: float, on_timeout: Callable[[], BaseException]
) -> _T:
    """Await ``coro`` bounded by ``timeout_s``, raising ``on_timeout()`` on expiry."""
    if sys.version_info >= (3, 11):
        try:
            async with asyncio.timeout(timeout_s) as timeout_cm:
                return await coro
        except TimeoutError as exc:
            if not timeout_cm.expired():
                raise
            raise on_timeout() from exc
    return await _await_with_timeout_py310(coro, timeout_s, on_timeout)


def _append_signal(
    collected: list[FlowControlSignal], signal: FlowControlSignal
) -> None:
    has_group_metadata = signal.step_path is not None or signal.payload is not None
    if (
        isinstance(signal, FlowControlSignalGroup)
        and signal.signals
        and not has_group_metadata
    ):
        collected.extend(signal.signals)
    else:
        collected.append(signal)


def _collect_ordered_signals(
    branch_signals: Sequence[FlowControlSignal | None],
) -> list[FlowControlSignal]:
    collected: list[FlowControlSignal] = []
    for signal in branch_signals:
        if signal is not None:
            _append_signal(collected, signal)
    return collected


def _raise_signals(signals: list[FlowControlSignal]) -> None:
    if len(signals) == 1:
        raise signals[0]
    if signals:
        raise FlowControlSignalGroup(
            f"{len(signals)} branches suspended", signals=signals
        )


async def _gather_fail_fast(tasks: list[asyncio.Task[None]]) -> None:
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def _run_parallel(
    branches: Sequence[Callable[[], Awaitable[_T]]], *, concurrency: int | None
) -> list[_T]:
    total = len(branches)
    if total == 0:
        return []
    if total == 1:
        return [await branches[0]()]

    results: list[Any] = [None] * total
    branch_signals: list[FlowControlSignal | None] = [None] * total
    worker_count = total if concurrency is None else min(concurrency, total)
    next_index = 0

    async def _worker() -> None:
        nonlocal next_index
        while next_index < total:
            index = next_index
            next_index += 1
            try:
                results[index] = await branches[index]()
            except FlowControlSignal as signal:
                branch_signals[index] = signal

    worker_tasks = [asyncio.create_task(_worker()) for _ in range(worker_count)]
    try:
        await _gather_fail_fast(worker_tasks)
    except Exception:
        ordered_signals = _collect_ordered_signals(branch_signals)
        if ordered_signals:
            _raise_signals(ordered_signals)
        raise
    ordered_signals = _collect_ordered_signals(branch_signals)
    if ordered_signals:
        _raise_signals(ordered_signals)
    return results


def _route_key_equals(left: Any, right: Any) -> bool:
    return (isinstance(left, bool) == isinstance(right, bool)) and bool(left == right)


def _match_route(expr: ir.Route, key: Any, decision_path: str) -> tuple[str, Expr]:
    for index, (branch_key, branch_expr) in enumerate(expr.branches):
        if _route_key_equals(branch_key, key):
            return ir.route_branch_segment(index), branch_expr
    if expr.default is not None:
        return ir.PATH_ROUTE_DEFAULT, expr.default
    raise WiringError(f"Route at {decision_path!r} has no branch matching {key!r}")


def _match_catch(
    expr: ir.Catch, exc: Exception, record: spi.ErrorRecord
) -> tuple[str, Expr] | None:
    for index, (exc_types, handler) in enumerate(expr.handlers):
        if record.matches(*exc_types):
            return ir.catch_handler_segment(index), handler
    if isinstance(exc, RetryExhaustedError) and record.cause is not None:
        for index, (exc_types, handler) in enumerate(expr.handlers):
            if record.cause.matches(*exc_types):
                return ir.catch_handler_segment(index), handler
    if expr.default is not None:
        return ir.PATH_CATCH_DEFAULT, expr.default
    return None


def _collect_skipped_leaves(
    expr: Expr, base_path: StepPath, out: list[tuple[StepPath, NodeSpec]]
) -> None:
    if isinstance(expr, ir.NodeExpr):
        out.append(((*base_path, ir.node_segment(expr.spec.name)), expr.spec))
        return
    for segments, child in ir.iter_children_with_segments(expr):
        _collect_skipped_leaves(child, (*base_path, *segments), out)


def _resolve_bound_value(
    value: Any, site: StepPath, frame: _Frame, outputs: _Outputs, state: _RunState
) -> Any:
    if value is ir.Error:
        return frame.active_error
    if isinstance(value, ir.OutputRef):
        ref = state.compiled.resolved_refs[site]
        output_key = (*frame.scope_prefixes[ref.scope_depth], *ref.rel_path)
        return outputs[output_key]
    return value


def _build_call_args(
    leaf_static: StepPath, frame: _Frame, state: _RunState
) -> tuple[tuple[Any, ...], Mapping[str, Any]]:
    if frame.is_entry:
        overlap = sorted(set(frame.bound_kwargs) & set(frame.entry_kwargs))
        if overlap:
            raise WiringError(f"Duplicate entry keyword(s): {', '.join(overlap)}")
        merged_args = (*frame.bound_args, *frame.entry_args)
        merged_kwargs = {**frame.bound_kwargs, **frame.entry_kwargs}
        return merged_args, merged_kwargs
    if frame.pipe is _NO_PIPE:
        return frame.bound_args, frame.bound_kwargs
    if frame.repeat_loop_path is not None:
        mode = state.compiled.loop_repeat_modes[(frame.repeat_loop_path, leaf_static)]
    else:
        mode = state.compiled.pipe_modes[leaf_static]
    if mode is PipeMode.SINGLE:
        return (*frame.bound_args, frame.pipe), frame.bound_kwargs
    if mode is PipeMode.UNPACK_PAR:
        return (*frame.bound_args, *frame.pipe), frame.bound_kwargs
    return frame.bound_args, frame.bound_kwargs


def _extract_single_input(frame: _Frame, construct_name: str) -> Any:
    if not frame.is_entry:
        if frame.pipe is _NO_PIPE:
            raise WiringError(f"{construct_name} requires an upstream input value")
        return frame.pipe
    if frame.entry_kwargs or len(frame.entry_args) != 1:
        raise WiringError(
            f"{construct_name} at entry expects exactly 1 positional argument"
        )
    return frame.entry_args[0]


def _validate_map_items(value: Any) -> list[Any]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(
        value, Iterable
    ):
        raise WiringError(f"Map requires iterable, got {type(value).__name__}")
    return list(value)


def _clamp_timeout(
    node_timeout_s: float | None,
    flow_deadline_mono: float | None,
    run_id: str,
    step_path: str,
) -> float | None:
    if flow_deadline_mono is None:
        return node_timeout_s
    remaining = flow_deadline_mono - time.monotonic()
    if remaining <= 0.0:
        raise FlowTimeoutError(
            f"Flow {run_id!r} exceeded flow_timeout before {step_path!r}"
        )
    if node_timeout_s is None:
        return remaining
    return min(node_timeout_s, remaining)


def _unwrap_pipe_sentinel(value: Any) -> Any:
    return None if value is _NO_PIPE else value


def _ext_child_frame(
    expr: ir.ExtExpr,
    parent_frame: _Frame,
    segment: str,
    index: int,
    pipe_override: Any,
) -> _Frame:
    child_path = (*parent_frame.step_path, segment, f"c{index}")
    if pipe_override is _NO_PIPE:
        if expr.child_pipe == "empty":
            return _Frame(
                step_path=child_path,
                scope_prefixes=parent_frame.scope_prefixes,
                active_error=parent_frame.active_error,
            )
        return replace(parent_frame, step_path=child_path)
    if expr.child_pipe == "empty":
        raise WiringError(
            f"ExtExpr {expr.kind}:{expr.name!r} has child_pipe='empty' and cannot "
            "pass pipe_override to eval_child()"
        )
    if parent_frame.is_entry and expr.child_pipe == "inherit":
        return _Frame(
            step_path=child_path,
            scope_prefixes=parent_frame.scope_prefixes,
            active_error=parent_frame.active_error,
            pipe=pipe_override,
            entry_args=(pipe_override,),
            is_entry=True,
        )
    return _Frame(
        step_path=child_path,
        scope_prefixes=parent_frame.scope_prefixes,
        active_error=parent_frame.active_error,
        pipe=pipe_override,
    )


def _collect_resolvers(
    components: spi.RuntimeComponents,
) -> tuple[spi.ValueResolver, ...]:
    resolvers: list[spi.ValueResolver] = []
    seen_ids: set[int] = set()
    candidates: list[Any] = [
        components.resolver,
        components.default_executor,
        *(executor for executor, _ in components.executors),
    ]
    for candidate in candidates:
        if (
            candidate is not None
            and isinstance(candidate, spi.ValueResolver)
            and id(candidate) not in seen_ids
        ):
            seen_ids.add(id(candidate))
            resolvers.append(candidate)
    return tuple(resolvers)


def _record_handle_owners(
    value: Any, executor: spi.Executor, owners: dict[int, spi.Executor]
) -> None:
    if spi.is_value_handle(value):
        owners[id(value)] = executor
    elif type(value) in (tuple, list):
        for item in value:
            _record_handle_owners(item, executor, owners)
    elif isinstance(value, spi.Result) and value.ok:
        _record_handle_owners(value.value, executor, owners)


async def _invoke_middleware(
    middleware: spi.Middleware, call_next: spi.NextCall, call: spi.NodeCall
) -> Any:
    return await middleware(call, call_next)


class InterpreterRunner:
    """Default Tier-1 :class:`FlowRunner` driving Flow IR with Tier-2 plugins."""

    def __init__(
        self,
        *,
        default_executor: spi.Executor,
        executors: Sequence[tuple[spi.Executor, frozenset[str]]] = (),
        middlewares: Sequence[spi.Middleware] = (),
        observers: Sequence[spi.Observer] = (),
        resources: Mapping[str, Any] = EMPTY_MAPPING,
        extensions: Mapping[str, spi.ExtensionHandler] = EMPTY_MAPPING,
        resolver: spi.ValueResolver | None = None,
        concurrency: int | None = None,
        strict_tags: bool = False,
    ) -> None:
        if concurrency is not None:
            ir.validate_positive_int("concurrency", concurrency)
        components = spi.RuntimeComponents(
            default_executor=default_executor,
            executors=tuple(executors),
            middlewares=tuple(middlewares),
            observers=tuple(observers),
            resources=resources,
            extensions=extensions,
            resolver=resolver,
            concurrency=concurrency,
            strict_tags=bool(strict_tags),
        )
        self._components = components
        self._resolvers = _collect_resolvers(components)

    @classmethod
    def from_components(cls, components: spi.RuntimeComponents) -> InterpreterRunner:
        """Construct an :class:`InterpreterRunner` from :class:`RuntimeComponents`."""
        instance = cls.__new__(cls)
        instance._components = components
        instance._resolvers = _collect_resolvers(components)
        return instance

    def _select_executor(self, spec: NodeSpec) -> spi.Executor:
        if not spec.tags:
            return self._components.default_executor
        best_executor: spi.Executor | None = None
        best_slack = -1
        for executor, exec_tags in self._components.executors:
            if spec.tags <= exec_tags:
                slack = len(exec_tags) - len(spec.tags)
                if best_executor is None or slack < best_slack:
                    best_executor = executor
                    best_slack = slack
        if best_executor is not None:
            return best_executor
        if self._components.strict_tags:
            raise WiringError(
                f"No executor matches {sorted(spec.tags)!r}",
                node_name=spec.name,
            )
        return self._components.default_executor

    async def _resolve_value(self, value: Any) -> Any:
        current = value
        for resolver in self._resolvers:
            current = await resolver.resolve(current)
        return current

    async def _resolve_deep(self, value: Any) -> Any:
        if not self._resolvers:
            return value
        resolved = await self._resolve_value(value)
        if type(resolved) is tuple:
            return tuple([await self._resolve_deep(item) for item in resolved])
        if type(resolved) is list:
            return [await self._resolve_deep(item) for item in resolved]
        if isinstance(resolved, spi.Result) and resolved.ok:
            return spi.Result.success(await self._resolve_deep(resolved.value))
        return resolved

    async def _materialize_value_for_executor(
        self, value: Any, target_executor: spi.Executor, state: _RunState
    ) -> Any:
        if spi.is_value_handle(value):
            origin = state.handle_executors.get(id(value))
            if origin is target_executor or isinstance(
                target_executor, spi.ValueResolver
            ):
                return value
            return await self._resolve_deep(value)
        if type(value) is tuple:
            items = [
                await self._materialize_value_for_executor(item, target_executor, state)
                for item in value
            ]
            return tuple(items)
        if type(value) is list:
            return [
                await self._materialize_value_for_executor(item, target_executor, state)
                for item in value
            ]
        if isinstance(value, spi.Result) and value.ok:
            inner = await self._materialize_value_for_executor(
                value.value, target_executor, state
            )
            return value if inner is value.value else spi.Result.success(inner)
        return value

    async def _materialize_call_args(
        self,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        target_executor: spi.Executor,
        state: _RunState,
    ) -> tuple[tuple[Any, ...], Mapping[str, Any]]:
        if not self._resolvers or isinstance(target_executor, spi.ValueResolver):
            return args, kwargs
        resolved_args = tuple(
            [
                await self._materialize_value_for_executor(arg, target_executor, state)
                for arg in args
            ]
        )
        resolved_kwargs = {
            key: await self._materialize_value_for_executor(val, target_executor, state)
            for key, val in kwargs.items()
        }
        return resolved_args, resolved_kwargs

    def _check_extensions(self, compiled: CompiledFlow) -> None:
        missing = sorted(
            kind
            for kind in compiled.ext_kinds
            if kind not in self._components.extensions
        )
        if missing:
            raise WiringError(f"Missing ExtensionHandler for kind(s): {missing!r}")

    def _build_chain(self, semaphore: asyncio.Semaphore | None) -> spi.NextCall:
        async def _terminal(call: spi.NodeCall) -> Any:
            attempt_box = _ACTIVE_ATTEMPT.get()
            if attempt_box is not None and call.attempt > attempt_box[0]:
                attempt_box[0] = call.attempt
            executor = self._select_executor(call.spec)
            if semaphore is None:
                return await executor.execute(call)
            async with semaphore:
                return await executor.execute(call)

        if not self._components.middlewares:
            return _terminal
        return functools.reduce(
            lambda next_call, mw: functools.partial(_invoke_middleware, mw, next_call),
            reversed(self._components.middlewares),
            _terminal,
        )

    async def arun(
        self,
        compiled: CompiledFlow,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] = EMPTY_MAPPING,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] = EMPTY_MAPPING,
        flow_timeout: float | None = None,
    ) -> Any:
        """Execute ``compiled`` asynchronously and return the resolved final value."""
        if flow_timeout is not None:
            ir.validate_positive_finite("flow_timeout", flow_timeout)
        self._check_extensions(compiled)
        semaphore = (
            asyncio.Semaphore(self._components.concurrency)
            if self._components.concurrency
            else None
        )
        effective_run_id = run_id if run_id is not None else uuid.uuid4().hex
        effective_flow_name = (
            _default_flow_name(compiled.expr) if flow_name is None else flow_name
        )
        flow_deadline = (
            time.monotonic() + flow_timeout if flow_timeout is not None else None
        )
        state = _RunState(
            runner=self,
            run_id=effective_run_id,
            flow_name=effective_flow_name,
            compiled=compiled,
            metadata=ir.freeze_mapping(metadata),
            flow_deadline_mono=flow_deadline,
            chain=self._build_chain(semaphore),
        )
        start_ns = time.time_ns()
        if state.events_active:
            await self._emit(
                spi.FlowStarted(
                    run_id=effective_run_id,
                    timestamp_ns=start_ns,
                    flow_name=effective_flow_name,
                    topology_digest=compiled.topology_digest,
                )
            )
        return await self._run_root(state, args, kwargs, flow_timeout, start_ns)

    async def _emit(self, event: spi.Event) -> None:
        await _emit_event(self._components.observers, event)

    async def _run_root(
        self,
        state: _RunState,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        flow_timeout: float | None,
        start_ns: int,
    ) -> Any:
        root_frame = _Frame(
            step_path=(),
            scope_prefixes=((),),
            entry_args=tuple(args),
            entry_kwargs=dict(kwargs),
            is_entry=True,
        )
        coro = self._eval_and_resolve(state.compiled.expr, root_frame, state)
        try:
            if flow_timeout is not None:

                def _on_flow_timeout() -> FlowTimeoutError:
                    message = (
                        f"Flow {state.run_id!r} exceeded flow_timeout ({flow_timeout}s)"
                    )
                    return FlowTimeoutError(message, timeout_seconds=flow_timeout)

                result = await await_with_timeout(coro, flow_timeout, _on_flow_timeout)
            else:
                result = await coro
        except FlowControlSignal:
            await self._finish_flow(state, spi.FlowStatus.SUSPENDED, start_ns)
            raise
        except Exception as exc:
            status = (
                spi.FlowStatus.CANCELLED
                if isinstance(exc, FlowTimeoutError)
                else spi.FlowStatus.FAILED
            )
            await self._finish_flow(
                state, status, start_ns, spi.ErrorRecord.from_exception(exc)
            )
            raise
        except BaseException:
            await self._finish_flow(state, spi.FlowStatus.CANCELLED, start_ns)
            raise
        await self._finish_flow(state, spi.FlowStatus.COMPLETED, start_ns)
        return result

    async def _eval_and_resolve(
        self, expr: Expr, frame: _Frame, state: _RunState
    ) -> Any:
        raw = await self._eval(expr, frame, {}, state)
        if raw is _NO_PIPE:
            return None
        return await self._resolve_deep(raw)

    async def _finish_flow(
        self,
        state: _RunState,
        status: spi.FlowStatus,
        start_ns: int,
        error: spi.ErrorRecord | None = None,
    ) -> None:
        if state.events_active:
            end_ns = time.time_ns()
            event = spi.FlowFinished(
                run_id=state.run_id,
                timestamp_ns=end_ns,
                status=status,
                duration_ns=max(0, end_ns - start_ns),
                error=error,
            )
            await asyncio.shield(self._emit(event))

    async def _emit_skipped(
        self,
        branch_pairs: Iterable[tuple[str, Expr]],
        chosen_segment: str | None,
        base_path: StepPath,
        state: _RunState,
    ) -> None:
        if not state.events_active:
            return
        skipped: list[tuple[StepPath, NodeSpec]] = []
        for segment, branch_expr in branch_pairs:
            if segment != chosen_segment:
                _collect_skipped_leaves(branch_expr, (*base_path, segment), skipped)
        timestamp_ns = time.time_ns()
        for leaf_path, spec in skipped:
            event = spi.NodeSkipped(
                run_id=state.run_id,
                timestamp_ns=timestamp_ns,
                step_path=ir.format_step_path(leaf_path),
                node_id=spec.id,
                node_name=spec.name,
                tags=spec.tags,
            )
            await self._emit(event)

    async def _emit_node_done(
        self,
        state: _RunState,
        spec: NodeSpec,
        step_path: str,
        status: spi.NodeStatus,
        start_ns: int,
        attempt: int,
        error: spi.ErrorRecord | None = None,
    ) -> None:
        if state.events_active:
            end_ns = time.time_ns()
            event = spi.NodeFinished(
                run_id=state.run_id,
                timestamp_ns=end_ns,
                step_path=step_path,
                node_id=spec.id,
                node_name=spec.name,
                status=status,
                attempt=attempt,
                duration_ns=max(0, end_ns - start_ns),
                error=error,
                tags=spec.tags,
            )
            await self._emit(event)

    async def _eval(
        self, expr: Expr, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        return await _EVAL_HANDLERS[type(expr)](self, expr, frame, outputs, state)

    async def _invoke_call(
        self, call: spi.NodeCall, state: _RunState, attempt_box: list[int]
    ) -> Any:
        spec = call.spec
        step_path = call.step_path
        start_ns = time.time_ns() if state.events_active else 0
        if state.events_active:
            await self._emit(
                spi.NodeStarted(
                    run_id=state.run_id,
                    timestamp_ns=start_ns,
                    step_path=step_path,
                    node_id=spec.id,
                    node_name=spec.name,
                    attempt=1,
                    tags=spec.tags,
                )
            )
        token = _ACTIVE_ATTEMPT.set(attempt_box) if state.events_active else None
        try:
            raw = await state.chain(call)
        except FlowControlSignal:
            await self._emit_node_done(
                state,
                spec,
                step_path,
                spi.NodeStatus.SUSPENDED,
                start_ns,
                attempt_box[0],
            )
            raise
        except Exception as exc:
            if isinstance(exc, RetryExhaustedError) and exc.attempts is not None:
                attempt_box[0] = max(attempt_box[0], exc.attempts)
            status = (
                spi.NodeStatus.CANCELLED
                if isinstance(exc, (NodeTimeoutError, FlowTimeoutError))
                else spi.NodeStatus.FAILED
            )
            await self._emit_node_done(
                state,
                spec,
                step_path,
                status,
                start_ns,
                attempt_box[0],
                spi.ErrorRecord.from_exception(exc),
            )
            raise
        except BaseException:
            await self._emit_node_done(
                state,
                spec,
                step_path,
                spi.NodeStatus.CANCELLED,
                start_ns,
                attempt_box[0],
            )
            raise
        finally:
            if token is not None:
                _ACTIVE_ATTEMPT.reset(token)
        await self._emit_node_done(
            state, spec, step_path, spi.NodeStatus.COMPLETED, start_ns, attempt_box[0]
        )
        return raw

    async def _eval_node(
        self, expr: ir.NodeExpr, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        spec = expr.spec
        node_path = (*frame.step_path, ir.node_segment(spec.name))
        rendered_path = ir.format_step_path(node_path)
        leaf_static = to_static_path(node_path[len(frame.scope_prefixes[0]) :])
        target_executor = self._select_executor(spec)
        args, kwargs = _build_call_args(leaf_static, frame, state)
        args, kwargs = await self._materialize_call_args(
            args, kwargs, target_executor, state
        )
        effective_timeout = _clamp_timeout(
            spec.timeout_s, state.flow_deadline_mono, state.run_id, rendered_path
        )
        attempt_box = [1]

        async def _emit_from_middleware(event: spi.Event) -> None:
            if isinstance(event, spi.NodeRetrying) and event.attempt > attempt_box[0]:
                attempt_box[0] = event.attempt
            if state.events_active:
                await self._emit(event)

        call = spi.NodeCall(
            run_id=state.run_id,
            flow_name=state.flow_name,
            step_path=rendered_path,
            spec=spec,
            args=args,
            kwargs=kwargs,
            timeout_s=effective_timeout,
            retry=spec.retry,
            metadata=state.metadata,
            resources=self._components.resources,
            topology_digest=state.compiled.topology_digest,
            flow_deadline_mono=state.flow_deadline_mono,
            emit=_emit_from_middleware if state.events_active else None,
        )
        raw = await self._invoke_call(call, state, attempt_box)
        if self._resolvers:
            _record_handle_owners(raw, target_executor, state.handle_executors)
        subflow_expr = ir.extract_subflow_expr(raw)
        result = (
            await self._run_subflow(node_path, subflow_expr, state)
            if subflow_expr is not None
            else raw
        )
        if leaf_static in state.compiled.retained_paths:
            outputs[node_path] = None if spec.void else result
        return _NO_PIPE if spec.void else result

    async def _run_subflow(
        self, node_path: StepPath, subflow_expr: Expr, state: _RunState
    ) -> Any:
        if state.subflow_depth >= _MAX_SUBFLOW_DEPTH:
            raise RecursionError(
                f"Dynamic subflow exceeded depth ({_MAX_SUBFLOW_DEPTH})"
            )
        compiled_subflow = compile_flow(subflow_expr)
        self._check_extensions(compiled_subflow)
        subflow_path = (*node_path, ir.PATH_SUBFLOW)
        subflow_state = replace(
            state,
            compiled=compiled_subflow,
            subflow_depth=state.subflow_depth + 1,
        )
        subflow_frame = _Frame(
            step_path=subflow_path,
            scope_prefixes=(subflow_path,),
            is_entry=True,
        )
        raw = await self._eval(compiled_subflow.expr, subflow_frame, {}, subflow_state)
        return _unwrap_pipe_sentinel(raw)

    async def _eval_bind(
        self, expr: ir.Bind, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        bind_static = to_static_path(frame.step_path[len(frame.scope_prefixes[0]) :])
        prefix = (*bind_static, *("$bind",) * frame.bind_depth)
        resolved_args = tuple(
            _resolve_bound_value(
                arg, (*prefix, f"$arg[{index}]"), frame, outputs, state
            )
            for index, arg in enumerate(expr.args)
        )
        resolved_kwargs = {
            key: _resolve_bound_value(
                val, (*prefix, f"$kw[{key}]"), frame, outputs, state
            )
            for key, val in expr.kwargs.items()
        }
        next_bind_depth = frame.bind_depth + 1 if isinstance(expr.expr, ir.Bind) else 0
        child_frame = replace(
            frame,
            bound_args=(*resolved_args, *frame.bound_args),
            bound_kwargs={**resolved_kwargs, **frame.bound_kwargs},
            bind_depth=next_bind_depth,
        )
        result = await self._eval(expr.expr, child_frame, outputs, state)
        if bind_static in state.compiled.retained_paths:
            outputs[frame.step_path] = _unwrap_pipe_sentinel(result)
        return result

    async def _eval_seq(
        self, expr: ir.Seq, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        current_frame = frame
        result: Any = _NO_PIPE
        for index, step in enumerate(expr.steps):
            result = await self._eval(
                step, current_frame.step(ir.seq_segment(index)), outputs, state
            )
            current_frame = frame.with_pipe(result)
        return result

    async def _eval_par(
        self, expr: ir.Par, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        branch_outputs = [dict(outputs) for _ in expr.branches]
        branch_tasks = [
            functools.partial(
                self._eval,
                branch,
                frame.step(ir.par_segment(index)),
                branch_outputs[index],
                state,
            )
            for index, branch in enumerate(expr.branches)
        ]
        results = await _run_parallel(
            branch_tasks, concurrency=self._components.concurrency
        )
        for local_outputs in branch_outputs:
            outputs.update(local_outputs)
        return tuple(_unwrap_pipe_sentinel(result) for result in results)

    async def _eval_map(
        self, expr: ir.Map, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        raw_input = _extract_single_input(frame, "Map")
        resolved_input = await self._resolve_value(raw_input)
        items = _validate_map_items(resolved_input)
        if not items:
            return []
        concurrency = (
            self._components.concurrency
            if expr.concurrency is None
            else expr.concurrency
        )
        item_tasks: list[Callable[[], Awaitable[Any]]] = []
        for index, item in enumerate(items):
            item_path = (*frame.step_path, ir.map_segment(index))
            item_frame = _Frame(
                step_path=item_path,
                scope_prefixes=(*frame.scope_prefixes, item_path),
                active_error=frame.active_error,
                pipe=item,
            )
            item_tasks.append(
                functools.partial(
                    self._eval, expr.body, item_frame, dict(outputs), state
                )
            )
        results = await _run_parallel(item_tasks, concurrency=concurrency)
        return [_unwrap_pipe_sentinel(result) for result in results]

    async def _eval_route(
        self, expr: ir.Route, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        decision_path = ir.format_step_path((*frame.step_path, ir.PATH_ROUTE_DECISION))
        route_key = await self._resolve_value(_extract_single_input(frame, "Route"))
        selected_segment, selected_expr = _match_route(expr, route_key, decision_path)
        branch_pairs = [
            (ir.route_branch_segment(index), branch)
            for index, (_, branch) in enumerate(expr.branches)
        ]
        if expr.default is not None:
            branch_pairs.append((ir.PATH_ROUTE_DEFAULT, expr.default))
        await self._emit_skipped(branch_pairs, selected_segment, frame.step_path, state)
        next_frame = frame.with_pipe().step(selected_segment)
        return await self._eval(selected_expr, next_frame, dict(outputs), state)

    async def _eval_catch(
        self, expr: ir.Catch, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        fallback_pairs = [
            (ir.catch_handler_segment(index), handler)
            for index, (_, handler) in enumerate(expr.handlers)
        ]
        if expr.default is not None:
            fallback_pairs.append((ir.PATH_CATCH_DEFAULT, expr.default))
        try:
            result = await self._eval(
                expr.primary,
                frame.step(ir.PATH_CATCH_TRY),
                dict(outputs),
                state,
            )
        except _PASSTHROUGH_ERRORS:
            raise
        except Exception as exc:
            error_record = spi.ErrorRecord.from_exception(exc)
            matched = _match_catch(expr, exc, error_record)
            chosen_segment = matched[0] if matched is not None else None
            await self._emit_skipped(
                fallback_pairs, chosen_segment, frame.step_path, state
            )
            if matched is None:
                raise
            segment, fallback_expr = matched
            fallback_frame = replace(
                frame,
                step_path=(*frame.step_path, segment),
                active_error=error_record,
                bound_args=(),
                bound_kwargs=EMPTY_MAPPING,
                bind_depth=0,
            )
            return await self._eval(fallback_expr, fallback_frame, dict(outputs), state)
        await self._emit_skipped(fallback_pairs, None, frame.step_path, state)
        return result

    async def _eval_safe(
        self, expr: ir.Safe, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        try:
            value = await self._eval(
                expr.expr, frame.step(ir.PATH_SAFE), dict(outputs), state
            )
        except _PASSTHROUGH_ERRORS:
            raise
        except Exception as exc:
            return spi.Result.failure(spi.ErrorRecord.from_exception(exc))
        return spi.Result.success(_unwrap_pipe_sentinel(value))

    async def _eval_loop(
        self, expr: ir.Loop, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        loop_static = to_static_path(frame.step_path[len(frame.scope_prefixes[0]) :])
        current_frame = frame
        last_value: Any = _NO_PIPE
        for iteration in range(expr.max_steps):
            iter_path = (*frame.step_path, ir.loop_segment(iteration))
            iter_frame = replace(
                current_frame,
                step_path=iter_path,
                scope_prefixes=(*frame.scope_prefixes, iter_path),
            )
            value = await self._eval(expr.body, iter_frame, dict(outputs), state)
            if expr.until is not None:
                resolved = await self._resolve_value(_unwrap_pipe_sentinel(value))
                predicate_result = expr.until(resolved)
                if inspect.isawaitable(predicate_result):
                    predicate_result = await predicate_result
                if predicate_result:
                    return resolved
                last_value = _NO_PIPE if value is _NO_PIPE else resolved
            else:
                last_value = value
            current_frame = frame.with_pipe(last_value, repeat_loop_path=loop_static)
        return last_value

    async def _eval_named(
        self, expr: ir.Named, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        segment = ir.named_segment(expr.alias)
        named_path = (*frame.step_path, segment)
        named_static = to_static_path(named_path[len(frame.scope_prefixes[0]) :])
        result = await self._eval(expr.expr, frame.step(segment), outputs, state)
        if named_static in state.compiled.retained_paths:
            outputs[named_path] = _unwrap_pipe_sentinel(result)
        return result

    async def _eval_ext(
        self, expr: ir.ExtExpr, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        handler = self._components.extensions.get(expr.kind)
        if handler is None:
            raise WiringError(f"No ExtensionHandler registered for kind={expr.kind!r}")
        segment = ir.ext_segment(expr.kind, expr.name)
        ext_path = (*frame.step_path, segment)
        ext_static = to_static_path(ext_path[len(frame.scope_prefixes[0]) :])

        async def _eval_child(index: int, pipe_override: Any = _NO_PIPE) -> Any:
            child_frame = _ext_child_frame(expr, frame, segment, index, pipe_override)
            return await self._eval(
                expr.children[index], child_frame, dict(outputs), state
            )

        ext_context = spi.ExtensionContext(
            expr=expr,
            step_path=ir.format_step_path(ext_path),
            run_id=state.run_id,
            flow_name=state.flow_name,
            pipe=_unwrap_pipe_sentinel(frame.pipe),
            has_pipe=frame.pipe is not _NO_PIPE,
            entry_args=frame.entry_args,
            entry_kwargs=frame.entry_kwargs,
            metadata=state.metadata,
            resources=self._components.resources,
            eval_child=_eval_child,
            topology_digest=state.compiled.topology_digest,
            flow_deadline_mono=state.flow_deadline_mono,
            emit=self._emit if state.events_active else None,
        )
        result = await handler(ext_context)
        if ext_static in state.compiled.retained_paths:
            outputs[ext_path] = None if expr.pipe_out == "empty" else result
        return _NO_PIPE if expr.pipe_out == "empty" else result


_EvalFn: TypeAlias = Callable[
    [InterpreterRunner, Any, _Frame, _Outputs, _RunState], Awaitable[Any]
]
_EVAL_HANDLERS: Final[dict[type[Any], _EvalFn]] = {
    ir.NodeExpr: InterpreterRunner._eval_node,
    ir.Bind: InterpreterRunner._eval_bind,
    ir.Seq: InterpreterRunner._eval_seq,
    ir.Par: InterpreterRunner._eval_par,
    ir.Map: InterpreterRunner._eval_map,
    ir.Route: InterpreterRunner._eval_route,
    ir.Catch: InterpreterRunner._eval_catch,
    ir.Safe: InterpreterRunner._eval_safe,
    ir.Loop: InterpreterRunner._eval_loop,
    ir.Named: InterpreterRunner._eval_named,
    ir.ExtExpr: InterpreterRunner._eval_ext,
}
