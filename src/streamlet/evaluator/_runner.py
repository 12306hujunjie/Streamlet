"""Top-level :class:`Evaluator` lifecycle, 11-node dispatch, and shielded exit.

This L1 submodule binds the 11 AST evaluators into a table-driven dispatcher
and implements :meth:`Evaluator.aexecute`, :meth:`Evaluator.aresume`, and
:meth:`Evaluator.acancel`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final, TypeAlias

from streamlet.ast import (
    Bind,
    Catch,
    Expr,
    Loop,
    Map,
    Named,
    NodeExpr,
    Par,
    Route,
    Safe,
    Seq,
    StepPath,
    Wait,
)
from streamlet.evaluator._branching import (
    eval_catch,
    eval_map,
    eval_par,
    eval_route,
    eval_safe,
)
from streamlet.evaluator._flow_ops import (
    eval_bind,
    eval_loop,
    eval_named,
    eval_seq,
)
from streamlet.evaluator._nodes import eval_node
from streamlet.evaluator._state import (
    EMPTY_MAPPING,
    FLOW_RESULT_PATH,
    TERMINAL_FLOW_STATUSES,
    EvalCursor,
    EvalExprFn,
    EvalInput,
    Paused,
    RunState,
    default_flow_name,
    emit_event,
    ensure_compiled,
    match_signals,
)
from streamlet.evaluator._wait import eval_wait
from streamlet.exceptions import (
    FlowPausedSignal,
    FlowTimeoutError,
    ReplayDeterminismError,
    WiringError,
)
from streamlet.spi import (
    Checkpointer,
    Codec,
    ErrorRecord,
    EventSink,
    ExecutionBackend,
    FlowFinished,
    FlowPaused,
    FlowResumed,
    FlowStarted,
    FlowStatus,
    Middleware,
    NodeStatus,
    RunRecord,
    StepRecord,
    WorkerEnv,
)
from streamlet.validator import (
    CompiledFlow,
    check_backend_capabilities,
    validate_executed_prefix,
)

__all__ = ["Evaluator"]

_NodeHandler: TypeAlias = Callable[
    [Any, EvalCursor, EvalInput, dict[StepPath, Any], RunState, EvalExprFn],
    Awaitable[Any],
]

_EVALUATORS: Final[dict[type[Any], _NodeHandler]] = {
    NodeExpr: eval_node,
    Bind: eval_bind,
    Seq: eval_seq,
    Par: eval_par,
    Map: eval_map,
    Route: eval_route,
    Catch: eval_catch,
    Safe: eval_safe,
    Loop: eval_loop,
    Wait: eval_wait,
    Named: eval_named,
}


async def _eval_expr(
    expr: Expr,
    cursor: EvalCursor,
    eval_input: EvalInput,
    outputs: dict[StepPath, Any],
    state: RunState,
) -> Any:
    return await _EVALUATORS[type(expr)](
        expr,
        cursor,
        eval_input,
        outputs,
        state,
        _eval_expr,
    )


async def _finalize_paused(state: RunState, paused: Paused) -> None:
    async def _finish() -> None:
        if state.checkpointer is not None:
            await state.checkpointer.update_run_status(
                state.run_id,
                FlowStatus.PAUSED,
                pending_tokens=paused.tokens,
            )
        if state.events_active:
            await emit_event(
                state.sinks,
                FlowPaused(
                    run_id=state.run_id,
                    timestamp_ns=state.backend.now_ns(),
                    tokens=paused.tokens,
                ),
            )

    await state.backend.shield(_finish)


async def _finalize_terminal(
    state: RunState,
    status: FlowStatus,
    started_at_ns: int,
    *,
    error: ErrorRecord | None = None,
) -> None:
    async def _finish() -> None:
        if state.checkpointer is not None:
            await state.checkpointer.update_run_status(
                state.run_id,
                status,
                error=error,
            )
        if state.events_active:
            now_ns = state.backend.now_ns()
            await emit_event(
                state.sinks,
                FlowFinished(
                    run_id=state.run_id,
                    timestamp_ns=now_ns,
                    status=status,
                    error=error,
                    duration_ns=max(0, now_ns - started_at_ns),
                ),
            )

    await state.backend.shield(_finish)


async def _run_root(
    state: RunState,
    entry_args: tuple[Any, ...],
    entry_kwargs: Mapping[str, Any],
    started_at_ns: int,
) -> Any:
    root_cursor = EvalCursor(step_path=(), scope_prefixes=((),))
    root_input = EvalInput(
        entry_args=entry_args,
        entry_kwargs=entry_kwargs,
        is_entry=True,
    )
    try:
        raw_result = await _eval_expr(
            state.compiled.expr,
            root_cursor,
            root_input,
            {},
            state,
        )
    except Exception as exc:
        status = (
            FlowStatus.CANCELLED
            if isinstance(exc, FlowTimeoutError)
            else FlowStatus.FAILED
        )
        await _finalize_terminal(
            state,
            status,
            started_at_ns,
            error=ErrorRecord.from_exception(exc),
        )
        raise
    except BaseException:
        await _finalize_terminal(state, FlowStatus.CANCELLED, started_at_ns)
        raise

    if isinstance(raw_result, Paused):
        await _finalize_paused(state, raw_result)
        raise FlowPausedSignal(state.run_id, raw_result.tokens)

    result = await state.backend.resolve(raw_result)
    if state.checkpointer is not None:
        await state.checkpointer.save_step(
            StepRecord(
                run_id=state.run_id,
                step_path=FLOW_RESULT_PATH,
                status=NodeStatus.COMPLETED,
                payload=state.encode(result),
            )
        )
        await state.checkpointer.update_run_status(
            state.run_id,
            FlowStatus.COMPLETED,
        )
    if state.events_active:
        now_ns = state.backend.now_ns()
        await emit_event(
            state.sinks,
            FlowFinished(
                run_id=state.run_id,
                timestamp_ns=now_ns,
                status=FlowStatus.COMPLETED,
                duration_ns=max(0, now_ns - started_at_ns),
            ),
        )
    return result


class Evaluator:
    """Pure-stdlib asynchronous workflow evaluator driven by orthogonal SPIs.

    Owns exclusive read/write access to ``checkpointer`` (when configured) and
    delegates all non-pure runtime operations to ``backend``.
    """

    def __init__(
        self,
        backend: ExecutionBackend,
        *,
        checkpointer: Checkpointer | None = None,
        codec: Codec | None = None,
        middlewares: Sequence[Middleware] = (),
        sinks: Sequence[EventSink] = (),
    ) -> None:
        self._backend = backend
        self._checkpointer = checkpointer
        self._codec = codec
        self._middlewares = tuple(middlewares)
        self._sinks = tuple(sinks)

    def _bind_codec(self, compiled: CompiledFlow) -> Codec | None:
        if self._codec is None:
            return None
        return self._codec.bind_scope(compiled.wait_schemas, compiled.all_node_specs)

    async def aexecute(
        self,
        expr: Expr | CompiledFlow,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        flow_version: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        concurrency: int | None = None,
        validate: bool = True,
        worker_env: WorkerEnv | None = None,
    ) -> Any:
        """Compile, verify capabilities, and execute a workflow run from step 0."""
        compiled = ensure_compiled(expr)
        check_backend_capabilities(
            compiled,
            self._backend.capabilities,
            has_checkpointer=self._checkpointer is not None,
            middlewares=self._middlewares,
        )
        scoped_codec = self._bind_codec(compiled)
        effective_run_id = run_id if run_id is not None else self._backend.new_run_id()
        effective_name = (
            flow_name if flow_name is not None else default_flow_name(compiled.expr)
        )
        effective_meta: Mapping[str, Any] = (
            MappingProxyType(dict(metadata)) if metadata else EMPTY_MAPPING
        )
        entry_args = tuple(args)
        entry_kwargs: Mapping[str, Any] = dict(kwargs) if kwargs else {}
        started_at_ns = self._backend.now_ns()

        state = RunState(
            run_id=effective_run_id,
            flow_name=effective_name,
            compiled=compiled,
            backend=self._backend,
            checkpointer=self._checkpointer,
            base_codec=self._codec,
            scoped_codec=scoped_codec,
            middlewares=self._middlewares,
            sinks=self._sinks,
            metadata=effective_meta,
            concurrency=concurrency,
            validate=validate,
            worker_env=worker_env if worker_env is not None else WorkerEnv(),
        )

        if self._checkpointer is not None:
            encoded_args = tuple(state.encode(arg) for arg in entry_args)
            encoded_kwargs = {k: state.encode(v) for k, v in entry_kwargs.items()}
            await self._checkpointer.save_run(
                RunRecord(
                    run_id=effective_run_id,
                    topology_digest=compiled.topology_digest,
                    flow_name=effective_name,
                    flow_version=flow_version,
                    status=FlowStatus.RUNNING,
                    entry_args=encoded_args,
                    entry_kwargs=encoded_kwargs,
                    metadata=dict(effective_meta),
                    created_at_ns=started_at_ns,
                    updated_at_ns=started_at_ns,
                )
            )

        if state.events_active:
            await emit_event(
                state.sinks,
                FlowStarted(
                    run_id=effective_run_id,
                    timestamp_ns=started_at_ns,
                    flow_name=effective_name,
                    topology_digest=compiled.topology_digest,
                    flow_version=flow_version,
                ),
            )

        return await _run_root(state, entry_args, entry_kwargs, started_at_ns)

    async def aresume(
        self,
        expr: Expr | CompiledFlow,
        run_id: str,
        *,
        signals: Mapping[str, Any] | None = None,
        allow_downstream_changes: bool = False,
        concurrency: int | None = None,
        validate: bool = True,
        worker_env: WorkerEnv | None = None,
    ) -> Any:
        """Resume a persisted workflow run, supplying optional wait signals."""
        if self._checkpointer is None:
            raise WiringError("aresume requires a configured Checkpointer")
        run = await self._checkpointer.load_run(run_id)
        if run is None:
            raise KeyError(f"Unknown run_id: {run_id!r}")
        if run.status is FlowStatus.CANCELLED:
            raise WiringError(f"Cannot resume cancelled run {run_id!r}")

        compiled = ensure_compiled(expr)
        scoped_codec = self._bind_codec(compiled)
        steps = await self._checkpointer.load_steps(run_id)

        if run.status is FlowStatus.COMPLETED:
            final_step = steps.get(FLOW_RESULT_PATH)
            if final_step is None:
                raise ReplayDeterminismError(
                    f"Completed run {run_id!r} is missing {FLOW_RESULT_PATH!r}"
                )
            return (
                scoped_codec.decode(final_step.payload)
                if scoped_codec is not None
                else final_step.payload
            )

        check_backend_capabilities(
            compiled,
            self._backend.capabilities,
            has_checkpointer=True,
            middlewares=self._middlewares,
        )
        if allow_downstream_changes:
            validate_executed_prefix(compiled, steps)
        elif run.topology_digest != compiled.topology_digest:
            raise ReplayDeterminismError(
                f"Topology digest mismatch for run {run_id!r}: "
                f"persisted {run.topology_digest}, compiled {compiled.topology_digest}"
            )

        matched_signals, pending_map = match_signals(run.pending_tokens, signals)
        started_at_ns = self._backend.now_ns()
        state = RunState(
            run_id=run_id,
            flow_name=run.flow_name,
            compiled=compiled,
            backend=self._backend,
            checkpointer=self._checkpointer,
            base_codec=self._codec,
            scoped_codec=scoped_codec,
            middlewares=self._middlewares,
            sinks=self._sinks,
            metadata=MappingProxyType(dict(run.metadata)),
            concurrency=concurrency,
            validate=validate,
            worker_env=worker_env if worker_env is not None else WorkerEnv(),
            history=steps,
            matched_signals=matched_signals,
            pending_tokens=pending_map,
        )

        await self._checkpointer.update_run_status(run_id, FlowStatus.RUNNING)
        if state.events_active:
            await emit_event(
                state.sinks,
                FlowResumed(
                    run_id=run_id,
                    timestamp_ns=started_at_ns,
                    signal_keys=tuple(signals.keys()) if signals else (),
                ),
            )

        entry_args = tuple(state.decode(arg) for arg in run.entry_args)
        entry_kwargs = {k: state.decode(v) for k, v in run.entry_kwargs.items()}
        return await _run_root(state, entry_args, entry_kwargs, started_at_ns)

    async def acancel(self, run_id: str) -> bool:
        """Cancel an active or paused persisted workflow run."""
        if self._checkpointer is None:
            raise WiringError("acancel requires a configured Checkpointer")
        run = await self._checkpointer.load_run(run_id)
        if run is None or run.status in TERMINAL_FLOW_STATUSES:
            return False

        checkpointer = self._checkpointer
        sinks = self._sinks
        backend = self._backend

        async def _finish_cancel() -> None:
            await checkpointer.update_run_status(run_id, FlowStatus.CANCELLED)
            if sinks and not backend.is_replaying():
                await emit_event(
                    sinks,
                    FlowFinished(
                        run_id=run_id,
                        timestamp_ns=backend.now_ns(),
                        status=FlowStatus.CANCELLED,
                    ),
                )

        await backend.shield(_finish_cancel)
        return True
