"""Layer 7: Default AnyIO local runner, local executor, and built-in middlewares."""

from __future__ import annotations

import functools
import hashlib
import inspect
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, TypeAlias

import anyio
import anyio.lowlevel

from streamlet import plugins, steps
from streamlet._concurrency import (
    _ACTIVE_CANCEL_SCOPES,
    _FLOW_TIMEOUT_TRACKER,
    _build_flow_timeout_error,
    _check_not_cancelled,
    _FlowTimeoutTracker,
    _prevent_concurrency_reentry,
    _reset_cancel_scopes,
    _run_parallel,
    _ScopedCancelEvent,
    _with_cancel_scope,
    _with_flow_timeout_tracker,
)
from streamlet._helpers import (
    EMPTY_MAPPING,
    UNCATCHABLE_ERRORS,
    assert_all_step_types_covered,
    exception_group_children,
    flatten_exception_group,
    freeze_mapping,
    normalize_tags,
    validate_bool,
    validate_positive_finite,
    validate_positive_int,
)
from streamlet._middlewares import (
    LoggingMiddleware,
    RetryMiddleware,
    TimeoutMiddleware,
    default_middlewares,
)
from streamlet._route_key import format_route_key, route_key_equals
from streamlet.compiler import CompiledFlow, PipeMode, compile_flow, to_static_path
from streamlet.exceptions import (
    FlowDefinitionError,
    FlowTimeoutError,
    InputValidationError,
    RetryExhaustedError,
    RoutingError,
)
from streamlet.steps import FlowStep, NodeSpec, StepPath

__all__ = [
    "LocalExecutor",
    "LocalRunner",
    "LoggingMiddleware",
    "RetryMiddleware",
    "TimeoutMiddleware",
    "default_middlewares",
]

_MAX_SUBFLOW_DEPTH: Final[int] = 64


# --- Public Local Runner & Local Executor ---


@dataclass(frozen=True, slots=True)
class LocalRunner:
    """Default :class:`~streamlet.plugins.FlowRunner` executing flows via ``anyio``."""

    default_executor: plugins.NodeExecutor = field(
        default_factory=lambda: LocalExecutor()
    )
    executors: tuple[plugins.NodeExecutor, ...] = ()
    middlewares: tuple[plugins.Middleware, ...] = field(
        default_factory=default_middlewares
    )
    resources: Mapping[str, Any] = EMPTY_MAPPING
    extensions: Mapping[str, plugins.ExtensionHandler] = EMPTY_MAPPING
    concurrency: int | None = None
    strict_tags: bool = False

    def __post_init__(self) -> None:
        _ensure_protocol(
            self.default_executor, plugins.NodeExecutor, "default_executor"
        )
        normalized_executors = _normalize_executors(self.executors)
        normalized_middlewares = tuple(
            _ensure_protocol(mw, plugins.Middleware, "middleware")
            for mw in self.middlewares
        )
        normalized_resources = freeze_mapping(self.resources, recursive=False)
        normalized_extensions = _normalize_extensions(self.extensions)
        validated_concurrency = (
            validate_positive_int("concurrency", self.concurrency)
            if self.concurrency is not None
            else None
        )
        object.__setattr__(self, "executors", normalized_executors)
        object.__setattr__(self, "middlewares", normalized_middlewares)
        object.__setattr__(self, "resources", normalized_resources)
        object.__setattr__(self, "extensions", normalized_extensions)
        object.__setattr__(self, "concurrency", validated_concurrency)
        object.__setattr__(
            self, "strict_tags", validate_bool("strict_tags", self.strict_tags)
        )

    async def arun(
        self,
        compiled: CompiledFlow,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        flow_timeout: float | None = None,
    ) -> Any:
        """Execute ``compiled`` asynchronously and return its final value."""
        if flow_timeout is not None:
            flow_timeout = validate_positive_finite("flow_timeout", flow_timeout)
        self._check_extensions(compiled)
        limiter = (
            anyio.CapacityLimiter(self.concurrency)
            if self.concurrency is not None
            else None
        )
        effective_run_id = run_id or uuid.uuid4().hex
        effective_flow_name = flow_name or steps.default_flow_name(compiled.step)
        flow_deadline = (
            time.monotonic() + flow_timeout if flow_timeout is not None else None
        )
        state = _RunState(
            run_id=effective_run_id,
            flow_name=effective_flow_name,
            compiled=compiled,
            structure_hash=compiled.structure_hash,
            metadata=freeze_mapping(metadata),
            flow_deadline_mono=flow_deadline,
            flow_timeout_s=flow_timeout,
            middleware_chain=self._build_chain(limiter),
        )
        root_ctx = _EvalContext(
            step_path=(),
            scope_path_stack=((),),
            entry_args=tuple(args),
            entry_kwargs=freeze_mapping(kwargs, recursive=False),
            is_entry=True,
        )
        with (
            _prevent_concurrency_reentry(id(self), self.concurrency),
            _reset_cancel_scopes(),
        ):
            return await self._eval_root(compiled.step, root_ctx, state, flow_timeout)

    async def _eval_root(
        self,
        step: FlowStep,
        root_ctx: _EvalContext,
        state: _RunState,
        flow_timeout: float | None,
    ) -> Any:
        if flow_timeout is None:
            return _no_input_to_none(await self._eval_step(step, root_ctx, {}, state))
        tracker = _FlowTimeoutTracker()
        try:
            with anyio.fail_after(flow_timeout) as scope, _with_cancel_scope(scope):
                tracker.scope = scope
                with _with_flow_timeout_tracker(tracker):
                    raw = await self._eval_step(step, root_ctx, {}, state)
        except BaseException as exc:
            resolved = _resolve_root_timeout_error(
                exc, scope, tracker, state.run_id, flow_timeout
            )
            if resolved is None:
                raise
            await anyio.lowlevel.checkpoint()
            if resolved is exc:
                raise
            cause = exc if isinstance(exc, TimeoutError) else None
            raise resolved from cause
        if scope.cancel_called:
            await anyio.lowlevel.checkpoint()
            raise _build_flow_timeout_error(
                state.run_id,
                flow_timeout,
                detail=f"({flow_timeout}s)",
                node_name=tracker.timed_out_node,
            )
        return _no_input_to_none(raw)

    async def _eval_step(
        self,
        step: FlowStep,
        ctx: _EvalContext,
        saved_outputs: _SavedOutputs,
        state: _RunState,
    ) -> Any:
        return await _EVAL_HANDLERS[type(step)](self, step, ctx, saved_outputs, state)

    async def _eval_node(
        self,
        step: steps.NodeStep,
        ctx: _EvalContext,
        saved_outputs: _SavedOutputs,
        state: _RunState,
    ) -> Any:
        spec = step.spec
        node_path = (*ctx.step_path, steps.node_segment(spec.name))
        rendered_path = steps.format_step_path(node_path)
        leaf_static = ctx.local_static_path(node_path)
        args, kwargs = _build_call_args(leaf_static, ctx, state)
        effective_timeout = _cap_timeout_to_flow_deadline(
            spec.timeout_seconds,
            state.flow_deadline_mono,
            state.flow_timeout_s,
            state.run_id,
            rendered_path,
            spec.name,
        )
        node_cancel_event = _ScopedCancelEvent(
            scopes=_ACTIVE_CANCEL_SCOPES.get(),
            deadline_mono=state.flow_deadline_mono,
        )
        call = plugins.NodeCall(
            run_id=state.run_id,
            flow_name=state.flow_name,
            step_path=rendered_path,
            spec=spec,
            args=args,
            kwargs=kwargs,
            timeout_seconds=effective_timeout,
            retry=spec.retry,
            metadata=state.metadata,
            resources=self.resources,
            structure_hash=state.structure_hash,
            cancel_event=node_cancel_event,
            _flow_deadline_mono=state.flow_deadline_mono,
            _flow_timeout_s=state.flow_timeout_s,
        )
        try:
            raw = await state.middleware_chain(call)
        except anyio.get_cancelled_exc_class():
            node_cancel_event.set()
            raise
        finally:
            _record_flow_timeout_node(spec.name)
            node_cancel_event.mark_finished()
        subflow_step = steps.extract_subflow_step(raw)
        result = (
            await self._run_subflow(node_path, subflow_step, state)
            if subflow_step is not None
            else raw
        )
        if leaf_static in state.compiled.saved_output_paths:
            saved_outputs[node_path] = result
        return plugins.NO_PIPE if spec.discard_output else result

    async def _run_subflow(
        self, node_path: StepPath, subflow_step: FlowStep, state: _RunState
    ) -> Any:
        if state.subflow_depth >= _MAX_SUBFLOW_DEPTH:
            raise RecursionError(
                f"Dynamic subflow exceeded depth ({_MAX_SUBFLOW_DEPTH})"
            )
        compiled_subflow = compile_flow(subflow_step)
        self._check_extensions(compiled_subflow)
        subflow_path = (*node_path, steps.PATH_SUBFLOW)
        subflow_state = replace(
            state,
            compiled=compiled_subflow,
            structure_hash=_derive_subflow_hash(
                state.structure_hash, compiled_subflow.structure_hash
            ),
            subflow_depth=state.subflow_depth + 1,
        )
        subflow_ctx = _EvalContext(
            step_path=subflow_path,
            scope_path_stack=(subflow_path,),
            is_entry=True,
        )
        raw = await self._eval_step(
            compiled_subflow.step, subflow_ctx, {}, subflow_state
        )
        return _no_input_to_none(raw)

    async def _eval_bind(
        self,
        step: steps.BoundStep,
        ctx: _EvalContext,
        saved_outputs: _SavedOutputs,
        state: _RunState,
    ) -> Any:
        bind_static = ctx.local_static_path(ctx.step_path)
        resolved_args = tuple(
            _resolve_bound_value(
                arg,
                steps.bound_arg_path(bind_static, ctx.bind_depth, index),
                ctx,
                saved_outputs,
                state,
            )
            for index, arg in enumerate(step.args)
        )
        resolved_kwargs = {
            key: _resolve_bound_value(
                val,
                steps.bound_kwarg_path(bind_static, ctx.bind_depth, key),
                ctx,
                saved_outputs,
                state,
            )
            for key, val in step.kwargs.items()
        }
        next_bind_depth = (
            ctx.bind_depth + 1 if isinstance(step.step, steps.BoundStep) else 0
        )
        child_ctx = replace(
            ctx,
            bound_args=(*resolved_args, *ctx.bound_args),
            bound_kwargs={**resolved_kwargs, **ctx.bound_kwargs},
            bind_depth=next_bind_depth,
        )
        result = await self._eval_step(step.step, child_ctx, saved_outputs, state)
        if bind_static in state.compiled.saved_output_paths:
            saved_outputs[ctx.step_path] = _no_input_to_none(result)
        return result

    async def _eval_sequence(
        self,
        step: steps.SequenceStep,
        ctx: _EvalContext,
        saved_outputs: _SavedOutputs,
        state: _RunState,
    ) -> Any:
        current_ctx = ctx
        result: Any = plugins.NO_PIPE
        for index, child in enumerate(step.steps):
            result = await self._eval_step(
                child,
                current_ctx.enter(steps.sequence_segment(index)),
                saved_outputs,
                state,
            )
            current_ctx = ctx.with_pipe(result)
        return result

    async def _eval_parallel(
        self,
        step: steps.ParallelStep,
        ctx: _EvalContext,
        saved_outputs: _SavedOutputs,
        state: _RunState,
    ) -> Any:
        branch_outputs = [_clone_outputs(saved_outputs) for _ in step.branches]
        branch_tasks = [
            functools.partial(
                self._eval_step,
                branch,
                ctx.enter(steps.parallel_segment(index)),
                branch_outputs[index],
                state,
            )
            for index, branch in enumerate(step.branches)
        ]
        results = await _run_parallel(branch_tasks, concurrency=self.concurrency)
        for local_outputs in branch_outputs:
            saved_outputs.update(local_outputs)
        return tuple(_no_input_to_none(result) for result in results)

    async def _eval_each(
        self,
        step: steps.EachStep,
        ctx: _EvalContext,
        saved_outputs: _SavedOutputs,
        state: _RunState,
    ) -> Any:
        items = _validate_each_items(_extract_single_input(ctx, "each()"))
        if not items:
            return []
        concurrency = self.concurrency if step.concurrency is None else step.concurrency
        item_tasks: list[Callable[[], Awaitable[Any]]] = []
        for index, item in enumerate(items):
            item_path = (*ctx.step_path, steps.each_segment(index))
            item_ctx = _EvalContext(
                step_path=item_path,
                scope_path_stack=(*ctx.scope_path_stack, item_path),
                active_error=ctx.active_error,
                pipe=item,
            )
            item_tasks.append(
                functools.partial(
                    self._eval_step,
                    step.body,
                    item_ctx,
                    _clone_outputs(saved_outputs),
                    state,
                )
            )
        results = await _run_parallel(item_tasks, concurrency=concurrency)
        return [_no_input_to_none(result) for result in results]

    async def _eval_route(
        self,
        step: steps.RouteStep,
        ctx: _EvalContext,
        saved_outputs: _SavedOutputs,
        state: _RunState,
    ) -> Any:
        decision_path = steps.format_step_path(
            (*ctx.step_path, steps.PATH_ROUTE_DECISION)
        )
        route_key = _extract_single_input(ctx, "route()")
        selected_segment, selected_step = self._match_route(
            step, route_key, decision_path
        )
        next_ctx = ctx.with_pipe().enter(selected_segment)
        return await self._eval_step(
            selected_step, next_ctx, _clone_outputs(saved_outputs), state
        )

    async def _eval_catch(
        self,
        step: steps.CatchStep,
        ctx: _EvalContext,
        saved_outputs: _SavedOutputs,
        state: _RunState,
    ) -> Any:
        try:
            return await self._eval_step(
                step.primary,
                ctx.enter(steps.PATH_CATCH_TRY),
                _clone_outputs(saved_outputs),
                state,
            )
        except Exception as exc:
            if _contains_uncatchable_error(exc):
                raise
            error_record = plugins.ErrorRecord.from_exception(exc)
            matched = self._match_catch(step, exc, error_record)
            if matched is None:
                raise
            segment, fallback_step = matched
            fallback_ctx = replace(
                ctx,
                step_path=(*ctx.step_path, segment),
                active_error=error_record,
                bound_args=(),
                bound_kwargs=EMPTY_MAPPING,
                bind_depth=0,
            )
            return await self._eval_step(
                fallback_step, fallback_ctx, _clone_outputs(saved_outputs), state
            )

    async def _eval_safe(
        self,
        step: steps.SafeStep,
        ctx: _EvalContext,
        saved_outputs: _SavedOutputs,
        state: _RunState,
    ) -> Any:
        try:
            value = await self._eval_step(
                step.step,
                ctx.enter(steps.PATH_SAFE),
                _clone_outputs(saved_outputs),
                state,
            )
        except Exception as exc:
            if _contains_uncatchable_error(exc):
                raise
            return plugins.Result.failure(plugins.ErrorRecord.from_exception(exc))
        return plugins.Result.success(_no_input_to_none(value))

    async def _eval_loop(
        self,
        step: steps.LoopStep,
        ctx: _EvalContext,
        saved_outputs: _SavedOutputs,
        state: _RunState,
    ) -> Any:
        loop_static = ctx.local_static_path(ctx.step_path)
        current_ctx = ctx
        last_value: Any = plugins.NO_PIPE
        for iteration in range(step.max_steps):
            iter_path = (*ctx.step_path, steps.loop_segment(iteration))
            iter_ctx = replace(
                current_ctx,
                step_path=iter_path,
                scope_path_stack=(*ctx.scope_path_stack, iter_path),
            )
            value = await self._eval_step(
                step.body, iter_ctx, _clone_outputs(saved_outputs), state
            )
            last_value = value
            if step.until is not None:
                predicate_result = step.until(_no_input_to_none(value))
                if inspect.isawaitable(predicate_result):
                    predicate_result = await predicate_result
                if predicate_result:
                    return last_value
            current_ctx = ctx.with_pipe(last_value, repeat_loop_path=loop_static)
        return last_value

    async def _eval_alias(
        self,
        step: steps.AliasStep,
        ctx: _EvalContext,
        saved_outputs: _SavedOutputs,
        state: _RunState,
    ) -> Any:
        segment = steps.alias_segment(step.alias)
        alias_path = (*ctx.step_path, segment)
        alias_static = ctx.local_static_path(alias_path)
        result = await self._eval_step(
            step.step, ctx.enter(segment), saved_outputs, state
        )
        if alias_static in state.compiled.saved_output_paths:
            saved_outputs[alias_path] = _no_input_to_none(result)
        return result

    async def _eval_custom(
        self,
        step: steps.CustomStep,
        ctx: _EvalContext,
        saved_outputs: _SavedOutputs,
        state: _RunState,
    ) -> Any:
        handler = self.extensions.get(step.kind)
        if handler is None:
            raise FlowDefinitionError(
                f"No ExtensionHandler registered for kind={step.kind!r}"
            )
        segment = steps.custom_segment(step.kind, step.name)
        custom_path = (*ctx.step_path, segment)
        custom_static = ctx.local_static_path(custom_path)
        child_counts: dict[int, int] = {}

        async def _eval_child(index: int, pipe_override: Any = plugins.NO_PIPE) -> Any:
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or not (0 <= index < len(step.children))
            ):
                raise IndexError(
                    f"CustomStep {step.kind}:{step.name!r} child index {index!r} "
                    "out of range"
                )
            count = child_counts.get(index, 0) + 1
            child_counts[index] = count
            child_segment = steps.custom_child_segment(index, count)
            child_ctx = _custom_child_context(
                step, ctx, segment, child_segment, pipe_override
            )
            child_result = await self._eval_step(
                step.children[index], child_ctx, _clone_outputs(saved_outputs), state
            )
            return _no_input_to_none(child_result)

        flow_deadline = state.flow_deadline_mono
        cancel_event = _ScopedCancelEvent(
            scopes=_ACTIVE_CANCEL_SCOPES.get(),
            deadline_mono=flow_deadline,
            is_attempt_scoped=True,
        )
        ext_context = plugins.ExtensionContext(
            step=step,
            step_path=steps.format_step_path(custom_path),
            run_id=state.run_id,
            flow_name=state.flow_name,
            pipe=_no_input_to_none(ctx.pipe),
            has_pipe=ctx.pipe is not plugins.NO_PIPE,
            entry_args=ctx.entry_args,
            entry_kwargs=ctx.entry_kwargs,
            metadata=state.metadata,
            resources=self.resources,
            eval_child=_eval_child,
            structure_hash=state.structure_hash,
            active_error=ctx.active_error,
            _remaining_timeout=functools.partial(
                _custom_remaining_timeout, flow_deadline
            ),
            _is_cancelled=cancel_event.is_set,
        )
        try:
            result = await handler(ext_context)
        except anyio.get_cancelled_exc_class():
            cancel_event.set()
            raise
        finally:
            cancel_event.mark_finished()
        if custom_static in state.compiled.saved_output_paths:
            saved_outputs[custom_path] = result
        return plugins.NO_PIPE if step.pipe_out == "empty" else result

    def _select_executor(self, spec: NodeSpec) -> plugins.NodeExecutor:
        if not spec.tags:
            return self.default_executor
        best_executor: plugins.NodeExecutor | None = None
        min_extra_tags = -1
        for executor in self.executors:
            exec_tags = executor.tags
            if spec.tags <= exec_tags:
                extra_tag_count = len(exec_tags) - len(spec.tags)
                if best_executor is None or extra_tag_count < min_extra_tags:
                    best_executor = executor
                    min_extra_tags = extra_tag_count
        if best_executor is not None:
            return best_executor
        if self.strict_tags:
            raise FlowDefinitionError(
                f"No executor matches {sorted(spec.tags)!r}",
                node_name=spec.name,
            )
        return self.default_executor

    def _check_extensions(self, compiled: CompiledFlow) -> None:
        missing = sorted(
            kind for kind in compiled.custom_kinds if kind not in self.extensions
        )
        if missing:
            raise FlowDefinitionError(
                f"Missing ExtensionHandler for kind(s): {missing!r}"
            )

    def _build_chain(self, limiter: anyio.CapacityLimiter | None) -> plugins.NextCall:
        async def _dispatch_to_executor(call: plugins.NodeCall) -> Any:
            executor = self._select_executor(call.spec)
            if limiter is None:
                return await _execute_with_cancel(executor, call)
            await _check_not_cancelled(call)
            async with limiter:
                return await _execute_with_cancel(executor, call)

        if not self.middlewares:
            return _dispatch_to_executor
        return functools.reduce(
            lambda next_call, mw: functools.partial(_invoke_middleware, mw, next_call),
            reversed(self.middlewares),
            _dispatch_to_executor,
        )

    @staticmethod
    def _match_route(
        step: steps.RouteStep, key: Any, decision_path: str
    ) -> tuple[str, FlowStep]:
        for index, (branch_key, branch_step) in enumerate(step.branches):
            if route_key_equals(branch_key, key):
                return steps.route_branch_segment(index), branch_step
        if step.default is not None:
            return steps.PATH_ROUTE_DEFAULT, step.default
        raise RoutingError(
            f"route() at {decision_path!r} has no branch matching "
            f"{format_route_key(key)}",
            step_path=decision_path,
        )

    @staticmethod
    def _leaf_matches_types(
        leaf: BaseException, exc_types: tuple[type[Exception], ...]
    ) -> bool:
        leaf_record = plugins.ErrorRecord.from_exception(leaf)
        if leaf_record.matches(*exc_types):
            return True
        return (
            isinstance(leaf, RetryExhaustedError)
            and leaf_record.cause is not None
            and leaf_record.cause.matches(*exc_types)
        )

    @classmethod
    def _handler_matches(
        cls,
        exc: Exception,
        record: plugins.ErrorRecord,
        leaves: list[BaseException] | None,
        exc_types: tuple[type[Exception], ...],
    ) -> bool:
        if record.matches(*exc_types):
            return True
        if (
            isinstance(exc, RetryExhaustedError)
            and record.cause is not None
            and record.cause.matches(*exc_types)
        ):
            return True
        return leaves is not None and all(
            cls._leaf_matches_types(leaf, exc_types) for leaf in leaves
        )

    @classmethod
    def _match_catch(
        cls, step: steps.CatchStep, exc: Exception, record: plugins.ErrorRecord
    ) -> tuple[str, FlowStep] | None:
        leaves = (
            flatten_exception_group(exc)
            if exception_group_children(exc) is not None
            else None
        )
        for index, (exc_types, handler) in enumerate(step.handlers):
            if cls._handler_matches(exc, record, leaves, exc_types):
                return steps.catch_handler_segment(index), handler
        if step.default is not None:
            return steps.PATH_CATCH_DEFAULT, step.default
        return None


class LocalExecutor:
    """Default in-process :class:`~streamlet.plugins.NodeExecutor` backed by anyio."""

    def __init__(self, tags: Iterable[str] | str | None = None) -> None:
        self._tags = normalize_tags(tags)

    @property
    def tags(self) -> frozenset[str]:
        """Capability tags advertised by this executor."""
        return self._tags

    async def execute(self, call: plugins.NodeCall) -> Any:
        """Execute ``call`` locally with :func:`current_context` mounted."""
        if call.spec.is_async:
            return await plugins.run_node_callable(call)
        return await anyio.to_thread.run_sync(
            plugins.run_node_callable_sync,
            call,
            abandon_on_cancel=True,
        )


# --- Internal Evaluation State, Helpers & Dispatch Table ---


_SavedOutputs: TypeAlias = dict[StepPath, Any]


@dataclass(frozen=True, slots=True)
class _EvalContext:
    step_path: StepPath
    scope_path_stack: tuple[StepPath, ...]
    active_error: plugins.ErrorRecord | None = None
    pipe: Any = plugins.NO_PIPE
    entry_args: tuple[Any, ...] = ()
    entry_kwargs: Mapping[str, Any] = EMPTY_MAPPING
    is_entry: bool = False
    bound_args: tuple[Any, ...] = ()
    bound_kwargs: Mapping[str, Any] = EMPTY_MAPPING
    repeat_loop_path: StepPath | None = None
    bind_depth: int = 0
    pipe_overridden: bool = False

    def enter(self, *segments: str, **updates: Any) -> _EvalContext:
        return replace(self, step_path=(*self.step_path, *segments), **updates)

    def with_pipe(self, pipe: Any = plugins.NO_PIPE, **updates: Any) -> _EvalContext:
        return _EvalContext(
            step_path=self.step_path,
            scope_path_stack=self.scope_path_stack,
            active_error=self.active_error,
            pipe=pipe,
            **updates,
        )

    def local_static_path(self, full_path: StepPath) -> StepPath:
        """Strip this compiled flow's root prefix and normalize dynamic segments."""
        return to_static_path(full_path[len(self.scope_path_stack[0]) :])


@dataclass(slots=True)
class _RunState:
    run_id: str
    flow_name: str
    compiled: CompiledFlow
    structure_hash: str
    metadata: Mapping[str, Any]
    flow_deadline_mono: float | None
    flow_timeout_s: float | None
    middleware_chain: plugins.NextCall
    subflow_depth: int = 0


def _ensure_protocol(obj: Any, proto: type[Any], label: str) -> Any:
    if not isinstance(obj, proto):
        raise TypeError(f"{label} must implement {proto.__name__}")
    return obj


def _normalize_executors(
    executors: Sequence[plugins.NodeExecutor],
) -> tuple[plugins.NodeExecutor, ...]:
    normalized: list[plugins.NodeExecutor] = []
    for executor in executors:
        _ensure_protocol(executor, plugins.NodeExecutor, "executor")
        raw_tags = executor.tags
        if not isinstance(raw_tags, (frozenset, set)):
            raise TypeError(
                "executor.tags must be a frozenset[str] or set[str], "
                f"got {type(raw_tags).__name__}"
            )
        if not normalize_tags(raw_tags):
            raise ValueError("Registered executor needs >= 1 tag; use default_executor")
        normalized.append(executor)
    return tuple(normalized)


def _normalize_extensions(
    extensions: Mapping[str, plugins.ExtensionHandler] | None,
) -> Mapping[str, plugins.ExtensionHandler]:
    frozen = freeze_mapping(extensions, recursive=False)
    if not frozen:
        return EMPTY_MAPPING
    validated: dict[str, plugins.ExtensionHandler] = {}
    for kind, handler in frozen.items():
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("Extension kind must be a non-empty string")
        validated[kind] = _ensure_protocol(handler, plugins.ExtensionHandler, "handler")
    return freeze_mapping(validated, recursive=False)


def _derive_subflow_hash(parent_hash: str, subflow_hash: str) -> str:
    payload = f"{parent_hash}\x1f{subflow_hash}".encode()
    return hashlib.sha256(payload).hexdigest()


def _contains_uncatchable_error(exc: BaseException) -> bool:
    return any(
        isinstance(leaf, UNCATCHABLE_ERRORS) for leaf in flatten_exception_group(exc)
    )


def _extract_flow_timeout(exc: BaseException) -> FlowTimeoutError | None:
    if isinstance(exc, FlowTimeoutError):
        return exc
    if exception_group_children(exc) is None:
        return None
    flattened = flatten_exception_group(exc)
    if any(not isinstance(item, Exception) for item in flattened):
        return None
    for item in flattened:
        if isinstance(item, FlowTimeoutError):
            return item
    return None


def _resolve_root_timeout_error(
    exc: BaseException,
    scope: anyio.CancelScope,
    tracker: _FlowTimeoutTracker,
    run_id: str,
    flow_timeout: float,
) -> FlowTimeoutError | None:
    extracted = _extract_flow_timeout(exc)
    if extracted is not None:
        return extracted
    if isinstance(exc, TimeoutError) and (
        scope.cancelled_caught or scope.cancel_called
    ):
        node_name = getattr(exc, "node_name", None)
        resolved_node = (
            node_name if isinstance(node_name, str) else tracker.timed_out_node
        )
        return _build_flow_timeout_error(
            run_id,
            flow_timeout,
            detail=f"({flow_timeout}s)",
            node_name=resolved_node,
        )
    return None


def _record_flow_timeout_node(node_name: str) -> None:
    tracker = _FLOW_TIMEOUT_TRACKER.get()
    if (
        tracker is not None
        and tracker.scope is not None
        and tracker.scope.cancel_called
    ):
        tracker.record_node(node_name)


def _clone_outputs(saved_outputs: _SavedOutputs) -> _SavedOutputs:
    return dict(saved_outputs) if saved_outputs else {}


def _resolve_bound_value(
    value: Any,
    site: StepPath,
    ctx: _EvalContext,
    saved_outputs: _SavedOutputs,
    state: _RunState,
) -> Any:
    if value is steps.CAUGHT_ERROR:
        return ctx.active_error
    if isinstance(value, steps.OutputRef):
        ref = state.compiled.resolved_refs[site]
        output_key = (*ctx.scope_path_stack[ref.scope_depth], *ref.rel_path)
        return saved_outputs[output_key]
    return value


def _check_override_mode(mode: PipeMode) -> None:
    if mode is PipeMode.NONE:
        raise FlowDefinitionError(
            "Cannot pass pipe_override into child_pipe='inherit' when upstream "
            "pipe is empty; set child_pipe='single'"
        )
    if mode is PipeMode.UNPACK_PAR:
        raise FlowDefinitionError(
            "Cannot pass pipe_override into child_pipe='inherit' with parallel "
            "unpacking; set child_pipe='single'"
        )


def _build_call_args(
    leaf_static: StepPath, ctx: _EvalContext, state: _RunState
) -> tuple[tuple[Any, ...], Mapping[str, Any]]:
    if ctx.is_entry:
        if state.compiled.pipe_modes.get(leaf_static) is PipeMode.DISCARD:
            return ctx.bound_args, ctx.bound_kwargs
        overlap = sorted(set(ctx.bound_kwargs) & set(ctx.entry_kwargs))
        if overlap:
            raise FlowDefinitionError(
                f"Duplicate entry keyword(s): {', '.join(overlap)}"
            )
        merged_args = (*ctx.bound_args, *ctx.entry_args)
        merged_kwargs = {**ctx.bound_kwargs, **ctx.entry_kwargs}
        return merged_args, merged_kwargs
    if ctx.pipe is plugins.NO_PIPE:
        return ctx.bound_args, ctx.bound_kwargs
    if ctx.repeat_loop_path is not None:
        mode = state.compiled.loop_repeat_modes[(ctx.repeat_loop_path, leaf_static)]
    else:
        mode = state.compiled.pipe_modes[leaf_static]
    if ctx.pipe_overridden:
        _check_override_mode(mode)
    if mode is PipeMode.SINGLE:
        return (*ctx.bound_args, ctx.pipe), ctx.bound_kwargs
    if mode is PipeMode.UNPACK_PAR:
        return (*ctx.bound_args, *ctx.pipe), ctx.bound_kwargs
    return ctx.bound_args, ctx.bound_kwargs


def _extract_single_input(ctx: _EvalContext, construct_name: str) -> Any:
    if not ctx.is_entry:
        if ctx.pipe is plugins.NO_PIPE:
            raise FlowDefinitionError(
                f"{construct_name} requires an upstream input value"
            )
        return ctx.pipe
    if ctx.entry_kwargs or len(ctx.entry_args) != 1:
        raise FlowDefinitionError(
            f"{construct_name} at entry expects exactly 1 positional argument"
        )
    return ctx.entry_args[0]


def _validate_each_items(value: Any) -> list[Any]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(
        value, Iterable
    ):
        raise InputValidationError(
            f"each() requires an iterable, got {type(value).__name__}"
        )
    return list(value)


def _cap_timeout_to_flow_deadline(
    node_timeout_seconds: float | None,
    flow_deadline_mono: float | None,
    flow_timeout_s: float | None,
    run_id: str,
    step_path: str,
    node_name: str,
) -> float | None:
    if flow_deadline_mono is None:
        return node_timeout_seconds
    remaining_s = flow_deadline_mono - time.monotonic()
    if remaining_s <= 0.0:
        raise _build_flow_timeout_error(
            run_id,
            flow_timeout_s,
            detail=f"before {step_path!r}",
            node_name=node_name,
        )
    if node_timeout_seconds is None:
        return remaining_s
    return min(node_timeout_seconds, remaining_s)


def _no_input_to_none(value: Any) -> Any:
    return None if value is plugins.NO_PIPE else value


def _custom_remaining_timeout(flow_deadline: float | None) -> float | None:
    if flow_deadline is None:
        return None
    return max(0.0, flow_deadline - time.monotonic())


def _custom_child_context(
    step: steps.CustomStep,
    parent_ctx: _EvalContext,
    segment: str,
    child_segment: str,
    pipe_override: Any,
) -> _EvalContext:
    child_path = (*parent_ctx.step_path, segment, child_segment)
    child_scopes = (*parent_ctx.scope_path_stack, child_path)
    if pipe_override is plugins.NO_PIPE:
        if step.child_pipe == "empty":
            return _EvalContext(
                step_path=child_path,
                scope_path_stack=child_scopes,
                active_error=parent_ctx.active_error,
            )
        if step.child_pipe == "single":
            if parent_ctx.pipe is plugins.NO_PIPE:
                raise FlowDefinitionError(
                    f"CustomStep {step.kind}:{step.name!r} has child_pipe='single' "
                    "and requires an upstream pipe or explicit pipe_override in "
                    "eval_child()"
                )
            return _EvalContext(
                step_path=child_path,
                scope_path_stack=child_scopes,
                active_error=parent_ctx.active_error,
                pipe=parent_ctx.pipe,
            )
        return replace(parent_ctx, step_path=child_path, scope_path_stack=child_scopes)
    if step.child_pipe == "empty":
        raise FlowDefinitionError(
            f"CustomStep {step.kind}:{step.name!r} has child_pipe='empty' and cannot "
            "pass pipe_override to eval_child()"
        )
    if step.child_pipe == "inherit":
        if parent_ctx.is_entry:
            return _EvalContext(
                step_path=child_path,
                scope_path_stack=child_scopes,
                active_error=parent_ctx.active_error,
                pipe=plugins.NO_PIPE,
                entry_args=(pipe_override,),
                entry_kwargs=parent_ctx.entry_kwargs,
                is_entry=True,
            )
        return _EvalContext(
            step_path=child_path,
            scope_path_stack=child_scopes,
            active_error=parent_ctx.active_error,
            pipe=pipe_override,
            repeat_loop_path=parent_ctx.repeat_loop_path,
            pipe_overridden=True,
        )
    return _EvalContext(
        step_path=child_path,
        scope_path_stack=child_scopes,
        active_error=parent_ctx.active_error,
        pipe=pipe_override,
    )


async def _execute_with_cancel(
    executor: plugins.NodeExecutor, call: plugins.NodeCall
) -> Any:
    active_scopes = _ACTIVE_CANCEL_SCOPES.get()
    existing = call.cancel_event
    if (
        isinstance(existing, _ScopedCancelEvent)
        and existing.is_attempt_scoped
        and existing.tracks_all_scopes(active_scopes)
    ):
        await _check_not_cancelled(call, existing)
        try:
            return await executor.execute(call)
        except anyio.get_cancelled_exc_class():
            existing.set()
            raise

    cancel_event = _ScopedCancelEvent(
        parent=existing,
        scopes=active_scopes,
        is_attempt_scoped=True,
    )
    await _check_not_cancelled(call, cancel_event)
    effective_call = replace(call, cancel_event=cancel_event)
    try:
        return await executor.execute(effective_call)
    except anyio.get_cancelled_exc_class():
        cancel_event.set()
        raise
    finally:
        cancel_event.mark_finished()


async def _invoke_middleware(
    middleware: plugins.Middleware,
    call_next: plugins.NextCall,
    call: plugins.NodeCall,
) -> Any:
    return await middleware(call, call_next)


_EvalFn: TypeAlias = Callable[
    [LocalRunner, Any, _EvalContext, _SavedOutputs, _RunState], Awaitable[Any]
]
_EVAL_HANDLERS: Final[dict[type[Any], _EvalFn]] = {
    steps.NodeStep: LocalRunner._eval_node,
    steps.BoundStep: LocalRunner._eval_bind,
    steps.SequenceStep: LocalRunner._eval_sequence,
    steps.ParallelStep: LocalRunner._eval_parallel,
    steps.EachStep: LocalRunner._eval_each,
    steps.RouteStep: LocalRunner._eval_route,
    steps.CatchStep: LocalRunner._eval_catch,
    steps.SafeStep: LocalRunner._eval_safe,
    steps.LoopStep: LocalRunner._eval_loop,
    steps.AliasStep: LocalRunner._eval_alias,
    steps.CustomStep: LocalRunner._eval_custom,
}
assert_all_step_types_covered(_EVAL_HANDLERS, steps.STEP_TYPES, "runner._EVAL_HANDLERS")
