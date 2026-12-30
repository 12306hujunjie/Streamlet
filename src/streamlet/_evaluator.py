"""Layer 7a (internal): Compiled flow step evaluator and run-session engine."""

from __future__ import annotations

import functools
import hashlib
import inspect
import time
import weakref
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Final, TypeAlias

import anyio
import anyio.lowlevel

from streamlet import _concurrency, _helpers, _route_key, _step_ops, plugins, steps
from streamlet._helpers import EMPTY_MAPPING
from streamlet.compiler import CompiledFlow, PipeMode, compile_flow, to_static_path
from streamlet.exceptions import (
    FlowDefinitionError,
    FlowTimeoutError,
    InputValidationError,
    RetryExhaustedError,
    RoutingError,
)
from streamlet.steps import FlowStep, StepPath

_MAX_SUBFLOW_DEPTH: Final[int] = 64
_SavedOutputs: TypeAlias = dict[StepPath, Any]
_ErrorOriginRef: TypeAlias = "weakref.ref[BaseException] | BaseException"
_ErrorOriginEntry: TypeAlias = "tuple[_ErrorOriginRef, tuple[str | None, str]]"


# --- Evaluation Context & Run Session ---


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


def check_extensions(
    compiled: CompiledFlow, extensions: Mapping[str, plugins.ExtensionHandler]
) -> None:
    """Verify every custom step kind in ``compiled`` has a registered handler."""
    missing = sorted(kind for kind in compiled.custom_kinds if kind not in extensions)
    if missing:
        raise FlowDefinitionError(f"Missing ExtensionHandler for kind(s): {missing!r}")


@dataclass(slots=True)
class _RunSession:
    """Per-run execution session holding shared run state and step evaluators."""

    run_id: str
    flow_name: str
    compiled: CompiledFlow
    structure_hash: str
    metadata: Mapping[str, Any]
    resources: Mapping[str, Any]
    extensions: Mapping[str, plugins.ExtensionHandler]
    concurrency: int | None
    flow_deadline_mono: float | None
    flow_timeout_seconds: float | None
    middleware_chain: plugins.NextCall
    subflow_depth: int = 0
    error_origins: dict[int, _ErrorOriginEntry] = field(default_factory=dict)

    async def eval_root(self, step: FlowStep, root_ctx: _EvalContext) -> Any:
        """Evaluate the root step, owning the outer ``flow_timeout`` scope."""
        try:
            return await self._eval_root_inner(step, root_ctx)
        finally:
            self.error_origins.clear()

    async def _eval_root_inner(self, step: FlowStep, root_ctx: _EvalContext) -> Any:
        flow_timeout = self.flow_timeout_seconds
        if flow_timeout is None:
            return _no_input_to_none(await self._eval_step(step, root_ctx, {}))
        tracker = _concurrency._FlowTimeoutTracker()
        raw: Any = plugins.NO_PIPE
        try:
            with (
                anyio.CancelScope(
                    deadline=anyio.current_time() + flow_timeout
                ) as scope,
                _concurrency._with_cancel_scope(scope),
            ):
                tracker.scope = scope
                with _concurrency._with_flow_timeout_tracker(tracker):
                    raw = await self._eval_step(step, root_ctx, {})
        except BaseException as exc:
            extracted = _extract_flow_timeout(exc)
            if extracted is None:
                raise
            await anyio.lowlevel.checkpoint()
            if extracted is exc:
                raise
            raise extracted from None
        if scope.cancelled_caught or scope.cancel_called:
            await anyio.lowlevel.checkpoint()
            raise _concurrency._build_flow_timeout_error(
                self.run_id,
                flow_timeout,
                detail=f"({flow_timeout}s)",
                node_name=tracker.timed_out_node,
                step_path=tracker.timed_out_path,
            )
        return _no_input_to_none(raw)

    def _store_error_origin(
        self,
        exc: BaseException,
        origin: tuple[str | None, str],
        *,
        overwrite: bool = False,
    ) -> None:
        key = id(exc)
        existing = self.error_origins.get(key)
        if existing is not None and _error_origin_matches(existing, exc):
            if not overwrite:
                return
            self.error_origins.pop(key, None)
        origins = self.error_origins

        def _cleanup(ref: weakref.ref[BaseException]) -> None:
            current = origins.get(key)
            if current is not None and current[0] is ref:
                origins.pop(key, None)

        holder: _ErrorOriginRef
        try:
            holder = weakref.ref(exc, _cleanup)
        except TypeError:
            holder = exc
        origins[key] = (holder, origin)

    def _record_error_origin(
        self,
        exc: BaseException,
        node_name: str | None,
        step_path: str,
        *,
        overwrite: bool = False,
    ) -> None:
        origin = (node_name, step_path)
        self._store_error_origin(exc, origin, overwrite=overwrite)
        if isinstance(exc, RetryExhaustedError) and exc.last_exception is not None:
            self._record_error_origin(
                exc.last_exception, node_name, step_path, overwrite=overwrite
            )
        if _helpers.exception_group_children(exc) is not None:
            for leaf in _helpers.flatten_exception_group(exc):
                self._store_error_origin(leaf, origin, overwrite=overwrite)

    def _lookup_error_origin(self, exc: BaseException) -> tuple[str | None, str] | None:
        entry = self.error_origins.get(id(exc))
        if entry is not None and _error_origin_matches(entry, exc):
            return entry[1]
        return None

    def _clear_error_origin(
        self, exc: BaseException, keep_ids: set[int] | None = None
    ) -> None:
        for item in _iter_exception_chain(exc):
            key = id(item)
            if keep_ids is not None and key in keep_ids:
                continue
            entry = self.error_origins.get(key)
            if entry is not None and _error_origin_matches(entry, item):
                self.error_origins.pop(key, None)

    def _error_record(self, exc: BaseException) -> plugins.ErrorRecord:
        return plugins._error_record_from_exception(
            plugins.ErrorRecord,
            exc,
            retryable=None,
            seen=frozenset(),
            origin_lookup=self._lookup_error_origin,
        )

    async def _eval_step(
        self, step: FlowStep, ctx: _EvalContext, saved_outputs: _SavedOutputs
    ) -> Any:
        return await _EVAL_HANDLERS[type(step)](self, step, ctx, saved_outputs)

    async def _eval_node(
        self, step: steps.NodeStep, ctx: _EvalContext, saved_outputs: _SavedOutputs
    ) -> Any:
        spec = step.spec
        node_path = (*ctx.step_path, _step_ops.node_segment(spec.name))
        rendered_path = _step_ops.format_step_path(node_path)
        leaf_static = ctx.local_static_path(node_path)
        args, kwargs = _build_call_args(leaf_static, ctx, self.compiled)
        effective_timeout = _concurrency.cap_timeout_to_flow_deadline(
            spec.timeout_seconds,
            flow_deadline_mono=self.flow_deadline_mono,
            flow_timeout_seconds=self.flow_timeout_seconds,
            run_id=self.run_id,
            node_name=spec.name,
            detail=f"before {rendered_path!r}",
            step_path=rendered_path,
        )
        node_cancel_event = _concurrency._ScopedCancelEvent(
            scopes=_concurrency._ACTIVE_CANCEL_SCOPES.get(),
            deadline_mono=self.flow_deadline_mono,
        )
        call = plugins.NodeCall(
            run_id=self.run_id,
            flow_name=self.flow_name,
            step_path=rendered_path,
            spec=spec,
            args=args,
            kwargs=kwargs,
            timeout_seconds=effective_timeout,
            retry=spec.retry,
            metadata=self.metadata,
            resources=self.resources,
            structure_hash=self.structure_hash,
            cancel_event=node_cancel_event,
            _flow_deadline_mono=self.flow_deadline_mono,
            _flow_timeout_seconds=self.flow_timeout_seconds,
        )
        try:
            raw = await self.middleware_chain(call)
        except anyio.get_cancelled_exc_class():
            node_cancel_event.set()
            raise
        except Exception as exc:
            self._record_error_origin(exc, spec.name, rendered_path, overwrite=True)
            attempt = (
                exc.attempts
                if isinstance(exc, RetryExhaustedError) and exc.attempts is not None
                else call.attempt
            )
            _helpers.attach_streamlet_note(
                exc,
                node_name=spec.name,
                step_path=rendered_path,
                attempt=attempt,
                run_id=self.run_id,
            )
            raise
        finally:
            _record_flow_timeout_node(spec.name, rendered_path)
            node_cancel_event.mark_finished()
        subflow_step = steps.extract_subflow_step(raw)
        result = (
            await self._run_subflow(node_path, subflow_step)
            if subflow_step is not None
            else raw
        )
        if leaf_static in self.compiled.saved_output_paths:
            saved_outputs[node_path] = result
        return plugins.NO_PIPE if spec.discard_output else result

    async def _run_subflow(self, node_path: StepPath, subflow_step: FlowStep) -> Any:
        if self.subflow_depth >= _MAX_SUBFLOW_DEPTH:
            raise RecursionError(
                f"Dynamic subflow exceeded depth ({_MAX_SUBFLOW_DEPTH})"
            )
        compiled_subflow = compile_flow(subflow_step)
        check_extensions(compiled_subflow, self.extensions)
        subflow_path = (*node_path, _step_ops.PATH_SUBFLOW)
        subflow_session = replace(
            self,
            compiled=compiled_subflow,
            structure_hash=_derive_subflow_hash(
                self.structure_hash, compiled_subflow.structure_hash
            ),
            subflow_depth=self.subflow_depth + 1,
        )
        subflow_ctx = _EvalContext(
            step_path=subflow_path,
            scope_path_stack=(subflow_path,),
            is_entry=True,
        )
        raw = await subflow_session._eval_step(compiled_subflow.step, subflow_ctx, {})
        return _no_input_to_none(raw)

    async def _eval_bind(
        self, step: steps.BoundStep, ctx: _EvalContext, saved_outputs: _SavedOutputs
    ) -> Any:
        bind_static = ctx.local_static_path(ctx.step_path)
        resolved_args = tuple(
            _resolve_bound_value(
                arg,
                _step_ops.bound_arg_path(bind_static, ctx.bind_depth, index),
                ctx,
                saved_outputs,
                self.compiled,
            )
            for index, arg in enumerate(step.args)
        )
        resolved_kwargs = {
            key: _resolve_bound_value(
                val,
                _step_ops.bound_kwarg_path(bind_static, ctx.bind_depth, key),
                ctx,
                saved_outputs,
                self.compiled,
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
        result = await self._eval_step(step.step, child_ctx, saved_outputs)
        if bind_static in self.compiled.saved_output_paths:
            saved_outputs[ctx.step_path] = _no_input_to_none(result)
        return result

    async def _eval_sequence(
        self, step: steps.SequenceStep, ctx: _EvalContext, saved_outputs: _SavedOutputs
    ) -> Any:
        current_ctx = ctx
        result: Any = plugins.NO_PIPE
        for index, child in enumerate(step.steps):
            result = await self._eval_step(
                child,
                current_ctx.enter(_step_ops.sequence_segment(index)),
                saved_outputs,
            )
            current_ctx = ctx.with_pipe(result)
        return result

    async def _eval_parallel(
        self, step: steps.ParallelStep, ctx: _EvalContext, saved_outputs: _SavedOutputs
    ) -> Any:
        branch_outputs = [_clone_outputs(saved_outputs) for _ in step.branches]
        branch_tasks = [
            functools.partial(
                self._eval_step,
                branch,
                ctx.enter(_step_ops.parallel_segment(index)),
                branch_outputs[index],
            )
            for index, branch in enumerate(step.branches)
        ]
        results = await _concurrency._run_parallel(
            branch_tasks, concurrency=self.concurrency
        )
        for local_outputs in branch_outputs:
            saved_outputs.update(local_outputs)
        return tuple(_no_input_to_none(result) for result in results)

    async def _eval_each(
        self, step: steps.EachStep, ctx: _EvalContext, saved_outputs: _SavedOutputs
    ) -> Any:
        items = _validate_each_items(
            _extract_single_input(ctx, "each()"),
            step_path=_step_ops.format_step_path(ctx.step_path),
        )
        if not items:
            return []
        concurrency = self.concurrency if step.concurrency is None else step.concurrency

        async def _run_item(index: int) -> Any:
            item_path = (*ctx.step_path, _step_ops.each_segment(index))
            item_ctx = _EvalContext(
                step_path=item_path,
                scope_path_stack=(*ctx.scope_path_stack, item_path),
                active_error=ctx.active_error,
                pipe=items[index],
            )
            return await self._eval_step(
                step.body, item_ctx, _clone_outputs(saved_outputs)
            )

        if concurrency is not None:
            results = await _concurrency._run_indexed_pool(
                len(items), _run_item, concurrency=concurrency
            )
        else:
            item_tasks = [
                functools.partial(_run_item, index) for index in range(len(items))
            ]
            results = await _concurrency._run_parallel(item_tasks, concurrency=None)
        return [_no_input_to_none(result) for result in results]

    async def _eval_route(
        self, step: steps.RouteStep, ctx: _EvalContext, saved_outputs: _SavedOutputs
    ) -> Any:
        decision_path = _step_ops.format_step_path(
            (*ctx.step_path, _step_ops.PATH_ROUTE_DECISION)
        )
        route_key = _extract_single_input(ctx, "route()")
        selected_segment, selected_step = _match_route(step, route_key, decision_path)
        next_ctx = ctx.with_pipe().enter(selected_segment)
        return await self._eval_step(
            selected_step, next_ctx, _clone_outputs(saved_outputs)
        )

    async def _eval_catch(
        self, step: steps.CatchStep, ctx: _EvalContext, saved_outputs: _SavedOutputs
    ) -> Any:
        try:
            return await self._eval_step(
                step.primary,
                ctx.enter(_step_ops.PATH_CATCH_TRY),
                _clone_outputs(saved_outputs),
            )
        except Exception as exc:
            if _contains_uncatchable_error(exc):
                raise
            error_record = self._error_record(exc)
            matched = _match_catch(step, error_record)
            if matched is None:
                raise
            self._clear_error_origin(exc)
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
                fallback_step, fallback_ctx, _clone_outputs(saved_outputs)
            )

    async def _eval_safe(
        self, step: steps.SafeStep, ctx: _EvalContext, saved_outputs: _SavedOutputs
    ) -> Any:
        try:
            value = await self._eval_step(
                step.step,
                ctx.enter(_step_ops.PATH_SAFE),
                _clone_outputs(saved_outputs),
            )
        except Exception as exc:
            if _contains_uncatchable_error(exc):
                raise
            error_record = self._error_record(exc)
            self._clear_error_origin(exc)
            return plugins.Result.failure(error_record)
        return plugins.Result.success(_no_input_to_none(value))

    async def _eval_loop(
        self, step: steps.LoopStep, ctx: _EvalContext, saved_outputs: _SavedOutputs
    ) -> Any:
        loop_static = ctx.local_static_path(ctx.step_path)
        current_ctx = ctx
        last_value: Any = plugins.NO_PIPE
        for iteration in range(step.max_steps):
            iter_path = (*ctx.step_path, _step_ops.loop_segment(iteration))
            iter_ctx = replace(
                current_ctx,
                step_path=iter_path,
                scope_path_stack=(*ctx.scope_path_stack, iter_path),
            )
            value = await self._eval_step(
                step.body, iter_ctx, _clone_outputs(saved_outputs)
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
        self, step: steps.AliasStep, ctx: _EvalContext, saved_outputs: _SavedOutputs
    ) -> Any:
        segment = _step_ops.alias_segment(step.alias)
        alias_path = (*ctx.step_path, segment)
        alias_static = ctx.local_static_path(alias_path)
        result = await self._eval_step(step.step, ctx.enter(segment), saved_outputs)
        if alias_static in self.compiled.saved_output_paths:
            saved_outputs[alias_path] = _no_input_to_none(result)
        return result

    async def _eval_custom(
        self, step: steps.CustomStep, ctx: _EvalContext, saved_outputs: _SavedOutputs
    ) -> Any:
        handler = self.extensions.get(step.kind)
        if handler is None:
            raise FlowDefinitionError(
                f"No ExtensionHandler registered for kind={step.kind!r}"
            )
        segment = _step_ops.custom_segment(step.kind, step.name)
        custom_path = (*ctx.step_path, segment)
        rendered_path = _step_ops.format_step_path(custom_path)
        custom_static = ctx.local_static_path(custom_path)
        child_counts: dict[int, int] = {}
        child_errors: list[BaseException] = []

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
            child_segment = _step_ops.custom_child_segment(index, count)
            child_ctx = _custom_child_context(
                step, ctx, segment, child_segment, pipe_override
            )
            try:
                child_result = await self._eval_step(
                    step.children[index], child_ctx, _clone_outputs(saved_outputs)
                )
            except Exception as child_exc:
                child_errors.append(child_exc)
                raise
            return _no_input_to_none(child_result)

        flow_deadline = self.flow_deadline_mono
        cancel_event = _concurrency._ScopedCancelEvent(
            scopes=_concurrency._ACTIVE_CANCEL_SCOPES.get(),
            deadline_mono=flow_deadline,
            is_attempt_scoped=True,
        )
        ext_context = plugins.ExtensionContext(
            step=step,
            step_path=rendered_path,
            run_id=self.run_id,
            flow_name=self.flow_name,
            pipe=_no_input_to_none(ctx.pipe),
            has_pipe=ctx.pipe is not plugins.NO_PIPE,
            entry_args=ctx.entry_args,
            entry_kwargs=ctx.entry_kwargs,
            metadata=self.metadata,
            resources=self.resources,
            eval_child=_eval_child,
            structure_hash=self.structure_hash,
            active_error=ctx.active_error,
            _remaining_timeout=functools.partial(
                _custom_remaining_timeout, flow_deadline
            ),
            _is_cancelled=cancel_event.is_set,
        )
        escaping_exc: BaseException | None = None
        try:
            result = await handler(ext_context)
        except anyio.get_cancelled_exc_class() as exc:
            escaping_exc = exc
            cancel_event.set()
            raise
        except Exception as exc:
            escaping_exc = exc
            self._record_error_origin(exc, None, rendered_path)
            _helpers.attach_streamlet_note(
                exc,
                node_name=None,
                step_path=rendered_path,
                run_id=self.run_id,
            )
            raise
        except BaseException as exc:
            escaping_exc = exc
            raise
        finally:
            if child_errors:
                kept_ids = (
                    _collect_exception_chain_ids(escaping_exc)
                    if escaping_exc is not None
                    else set()
                )
                for err in child_errors:
                    self._clear_error_origin(err, kept_ids)
            _record_flow_timeout_node(None, rendered_path)
            cancel_event.mark_finished()
        if custom_static in self.compiled.saved_output_paths:
            saved_outputs[custom_path] = result
        return plugins.NO_PIPE if step.pipe_out == "empty" else result


# --- Root Timeout & Node Call Helpers ---


def _iter_exception_chain(root: BaseException) -> Iterator[BaseException]:
    visited: set[int] = set()
    stack: list[BaseException] = [root]
    while stack:
        current = stack.pop()
        current_id = id(current)
        if current_id in visited:
            continue
        visited.add(current_id)
        yield current
        if (
            isinstance(current, RetryExhaustedError)
            and current.last_exception is not None
        ):
            stack.append(current.last_exception)
        sub_exceptions = _helpers.exception_group_children(current)
        if sub_exceptions is not None:
            stack.extend(sub_exceptions)
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None and not current.__suppress_context__:
            stack.append(current.__context__)


def _collect_exception_chain_ids(root: BaseException) -> set[int]:
    return {id(exc) for exc in _iter_exception_chain(root)}


def _extract_flow_timeout(exc: BaseException) -> FlowTimeoutError | None:
    if isinstance(exc, FlowTimeoutError):
        return exc
    if _helpers.exception_group_children(exc) is None:
        return None
    flattened = _helpers.flatten_exception_group(exc)
    if any(not isinstance(item, Exception) for item in flattened):
        return None
    for item in flattened:
        if isinstance(item, FlowTimeoutError):
            return item
    return None


def _record_flow_timeout_node(
    node_name: str | None, step_path: str | None = None
) -> None:
    tracker = _concurrency._FLOW_TIMEOUT_TRACKER.get()
    if (
        tracker is not None
        and tracker.scope is not None
        and tracker.scope.cancel_called
    ):
        tracker.record_node(node_name, step_path)


def _build_call_args(
    leaf_static: StepPath, ctx: _EvalContext, compiled: CompiledFlow
) -> tuple[tuple[Any, ...], Mapping[str, Any]]:
    if ctx.is_entry:
        if compiled.pipe_modes.get(leaf_static) is PipeMode.DISCARD:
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
        mode = compiled.loop_repeat_modes[(ctx.repeat_loop_path, leaf_static)]
    else:
        mode = compiled.pipe_modes[leaf_static]
    if ctx.pipe_overridden:
        _check_override_mode(mode)
    if mode is PipeMode.SINGLE:
        return (*ctx.bound_args, ctx.pipe), ctx.bound_kwargs
    if mode is PipeMode.UNPACK_PARALLEL:
        return (*ctx.bound_args, *ctx.pipe), ctx.bound_kwargs
    return ctx.bound_args, ctx.bound_kwargs


def _check_override_mode(mode: PipeMode) -> None:
    if mode is PipeMode.NONE:
        raise FlowDefinitionError(
            "Cannot pass pipe_override into child_pipe='inherit' when upstream "
            "pipe is empty; set child_pipe='single'"
        )
    if mode is PipeMode.UNPACK_PARALLEL:
        raise FlowDefinitionError(
            "Cannot pass pipe_override into child_pipe='inherit' with parallel "
            "unpacking; set child_pipe='single'"
        )


def _resolve_bound_value(
    value: Any,
    site: StepPath,
    ctx: _EvalContext,
    saved_outputs: _SavedOutputs,
    compiled: CompiledFlow,
) -> Any:
    if value is steps.CAUGHT_ERROR:
        return ctx.active_error
    if isinstance(value, steps.OutputRef):
        ref = compiled.resolved_refs[site]
        output_key = (*ctx.scope_path_stack[ref.scope_depth], *ref.relative_path)
        return saved_outputs[output_key]
    return value


# --- Route, Catch, Each, Custom & Utility Helpers ---


def _format_available_route_keys(step: steps.RouteStep) -> str:
    formatted = [
        _route_key.format_route_key(branch_key) for branch_key, _ in step.branches
    ]
    if len(formatted) > 8:
        return ", ".join(formatted[:8]) + ", ..."
    return ", ".join(formatted)


def _match_route(
    step: steps.RouteStep, key: Any, decision_path: str
) -> tuple[str, FlowStep]:
    for index, (branch_key, branch_step) in enumerate(step.branches):
        if _route_key.route_key_equals(branch_key, key):
            return _step_ops.route_branch_segment(index), branch_step
    if step.default is not None:
        return _step_ops.PATH_ROUTE_DEFAULT, step.default
    preview = _format_available_route_keys(step)
    raise RoutingError(
        f"route() at {decision_path!r} has no branch matching "
        f"{_route_key.format_route_key(key)} "
        f"(available keys: {preview}; add a branch or pass default=...)",
        step_path=decision_path,
    )


def _record_matches_handler(
    record: plugins.ErrorRecord, exc_types: tuple[type[Exception], ...]
) -> bool:
    if record.matches(*exc_types):
        return True
    if (
        record.matches(RetryExhaustedError)
        and record.cause is not None
        and record.cause.matches(*exc_types)
    ):
        return True
    return bool(record.sub_errors) and all(
        _record_matches_handler(sub, exc_types) for sub in record.sub_errors
    )


def _match_catch(
    step: steps.CatchStep, record: plugins.ErrorRecord
) -> tuple[str, FlowStep] | None:
    for index, (exc_types, handler) in enumerate(step.handlers):
        if _record_matches_handler(record, exc_types):
            return _step_ops.catch_handler_segment(index), handler
    if step.default is not None:
        return _step_ops.PATH_CATCH_DEFAULT, step.default
    return None


def _contains_uncatchable_error(exc: BaseException) -> bool:
    return any(
        isinstance(leaf, _helpers.UNCATCHABLE_ERRORS)
        for leaf in _helpers.flatten_exception_group(exc)
    )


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


def _validate_each_items(value: Any, *, step_path: str | None = None) -> list[Any]:
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise InputValidationError(
            "each() rejects str/bytes/Mapping to avoid splitting characters or dict "
            f"keys (got {type(value).__name__}); wrap it in a list or pass "
            ".items()/.values()",
            step_path=step_path,
        )
    if not isinstance(value, Iterable):
        raise InputValidationError(
            f"each() requires an iterable, got {type(value).__name__}",
            step_path=step_path,
        )
    return list(value)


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
    has_override = pipe_override is not plugins.NO_PIPE
    if step.child_pipe == "empty":
        if has_override:
            raise FlowDefinitionError(
                f"CustomStep {step.kind}:{step.name!r} has child_pipe='empty' and "
                "cannot pass pipe_override to eval_child()"
            )
        return _EvalContext(
            step_path=child_path,
            scope_path_stack=child_scopes,
            active_error=parent_ctx.active_error,
        )
    if step.child_pipe == "single":
        pipe_value = pipe_override if has_override else parent_ctx.pipe
        if pipe_value is plugins.NO_PIPE:
            raise FlowDefinitionError(
                f"CustomStep {step.kind}:{step.name!r} has child_pipe='single' "
                "and requires an upstream pipe or explicit pipe_override in "
                "eval_child()"
            )
        return _EvalContext(
            step_path=child_path,
            scope_path_stack=child_scopes,
            active_error=parent_ctx.active_error,
            pipe=pipe_value,
        )
    if not has_override:
        return replace(parent_ctx, step_path=child_path, scope_path_stack=child_scopes)
    if parent_ctx.is_entry:
        return _EvalContext(
            step_path=child_path,
            scope_path_stack=child_scopes,
            active_error=parent_ctx.active_error,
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


def _derive_subflow_hash(parent_hash: str, subflow_hash: str) -> str:
    payload = f"{parent_hash}\x1f{subflow_hash}".encode()
    return hashlib.sha256(payload).hexdigest()


def _clone_outputs(saved_outputs: _SavedOutputs) -> _SavedOutputs:
    return dict(saved_outputs) if saved_outputs else {}


def _error_origin_matches(entry: _ErrorOriginEntry, exc: BaseException) -> bool:
    holder = entry[0]
    return holder() is exc if isinstance(holder, weakref.ref) else holder is exc


def _no_input_to_none(value: Any) -> Any:
    return None if value is plugins.NO_PIPE else value


_EvalFn: TypeAlias = Callable[
    [_RunSession, Any, _EvalContext, _SavedOutputs], Awaitable[Any]
]
_EVAL_HANDLERS: Final[dict[type[Any], _EvalFn]] = {
    steps.NodeStep: _RunSession._eval_node,
    steps.BoundStep: _RunSession._eval_bind,
    steps.SequenceStep: _RunSession._eval_sequence,
    steps.ParallelStep: _RunSession._eval_parallel,
    steps.EachStep: _RunSession._eval_each,
    steps.RouteStep: _RunSession._eval_route,
    steps.CatchStep: _RunSession._eval_catch,
    steps.SafeStep: _RunSession._eval_safe,
    steps.LoopStep: _RunSession._eval_loop,
    steps.AliasStep: _RunSession._eval_alias,
    steps.CustomStep: _RunSession._eval_custom,
}
_helpers.assert_all_step_types_covered(
    _EVAL_HANDLERS, steps.STEP_TYPES, "_evaluator._EVAL_HANDLERS"
)
