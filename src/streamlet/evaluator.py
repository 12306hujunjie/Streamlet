"""Pure-stdlib asynchronous workflow evaluator for Streamlet v3.

This L1 microkernel module evaluates statically validated :class:`CompiledFlow`
AST expressions using an immutable :class:`EvalCursor`, table-driven dispatch
across all 11 AST node types, isolated concurrent branch output maps with
static ``retained_expr_ids`` garbage collection, non-destructive pause
propagation, and exclusive :class:`~streamlet.spi.Checkpointer` ownership.

All I/O, scheduling, retry/timeout handling, signal validation, cancellation
shielding, clocks, and run IDs are delegated strictly through
:class:`~streamlet.spi.ExecutionBackend`.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Final, TypeAlias

from streamlet.ast import (
    PATH_CATCH_DEFAULT,
    PATH_CATCH_TRY,
    PATH_FLOW_RESULT,
    PATH_ROUTE_DECISION,
    PATH_ROUTE_DEFAULT,
    PATH_SAFE,
    PATH_SUBFLOW,
    Bind,
    Catch,
    Error,
    Expr,
    ExprDescriptor,
    Loop,
    Map,
    Named,
    NodeExpr,
    NodeSpec,
    OutputRef,
    Par,
    Route,
    Safe,
    Seq,
    StepPath,
    Wait,
    catch_handler_segment,
    format_step_path,
    loop_segment,
    map_segment,
    named_segment,
    node_segment,
    par_segment,
    route_branch_segment,
    seq_segment,
    wait_segment,
    walk_expr,
)
from streamlet.exceptions import (
    AmbiguousSignalError,
    FlowPausedSignal,
    FlowTimeoutError,
    NodeTimeoutError,
    PauseToken,
    ReplayDeterminismError,
    WaitTimeoutError,
    WiringError,
)
from streamlet.spi import (
    UNSET,
    Checkpointer,
    Codec,
    ErrorRecord,
    Event,
    EventSink,
    ExecutionBackend,
    ExecutionHost,
    FlowFinished,
    FlowPaused,
    FlowResumed,
    FlowStarted,
    FlowStatus,
    Middleware,
    NextFn,
    NodeCall,
    NodeFinished,
    NodeOutcome,
    NodeQueued,
    NodeRetrying,
    NodeStarted,
    NodeStatus,
    Result,
    RunRecord,
    SignalPaused,
    SignalRequest,
    SignalValue,
    StepRecord,
    WorkerEnv,
)
from streamlet.validator import (
    CompiledFlow,
    PipeMode,
    check_backend_capabilities,
    compile_flow,
    to_static_path,
    validate_executed_prefix,
)

__all__ = [
    "MAX_SUBFLOW_DEPTH",
    "EvalCursor",
    "Evaluator",
]

MAX_SUBFLOW_DEPTH: Final[int] = 64

_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})
_EMPTY_STR_MAPPING: Mapping[str, str] = MappingProxyType({})
_FLOW_RESULT_PATH: Final[str] = format_step_path((PATH_FLOW_RESULT,))
_TERMINAL_FLOW_STATUSES: Final[frozenset[FlowStatus]] = frozenset(
    {FlowStatus.COMPLETED, FlowStatus.FAILED, FlowStatus.CANCELLED}
)
_EXPR_TYPES: Final[tuple[type[Any], ...]] = (
    NodeExpr,
    Bind,
    Seq,
    Par,
    Map,
    Route,
    Catch,
    Safe,
    Loop,
    Wait,
    Named,
)


class _NoPipeType:
    """Internal sentinel distinguishing absence of piped data from ``None``."""

    __slots__ = ()


_NO_PIPE: Final[_NoPipeType] = _NoPipeType()


@dataclass(frozen=True, slots=True)
class _Paused:
    """Internal non-destructive pause marker returned without raising."""

    tokens: tuple[PauseToken, ...]


@dataclass(frozen=True, slots=True)
class EvalCursor:
    """Immutable evaluation cursor threaded downward through AST execution.

    Attributes:
        step_path: Current deterministic path segments from workflow root.
        scope_prefixes: Stack of enclosing dynamic scope prefixes (root ``()``
            at index ``0``, pushed on each ``Map`` item or ``Loop`` iteration).
        active_error: Active :class:`ErrorRecord` inside a ``Catch`` fallback,
            or ``None`` outside fallback scope.
    """

    step_path: StepPath
    scope_prefixes: tuple[StepPath, ...]
    active_error: ErrorRecord | None = None


@dataclass(frozen=True, slots=True)
class _EvalInput:
    """Immutable input bundle passed to an expression's entry layer."""

    pipe: Any = _NO_PIPE
    entry_args: tuple[Any, ...] = ()
    entry_kwargs: Mapping[str, Any] = _EMPTY_MAPPING
    is_entry: bool = False
    bound_args: tuple[Any, ...] = ()
    bound_kwargs: Mapping[str, Any] = _EMPTY_MAPPING
    in_loop_repeat: bool = False


@dataclass(slots=True)
class _RunState:
    """Per-run execution state shared across AST evaluation."""

    run_id: str
    flow_name: str
    compiled: CompiledFlow
    backend: ExecutionBackend
    checkpointer: Checkpointer | None
    base_codec: Codec | None
    scoped_codec: Codec | None
    middlewares: tuple[Middleware, ...]
    sinks: tuple[EventSink, ...]
    metadata: Mapping[str, Any]
    concurrency: int | None
    validate: bool
    worker_env: WorkerEnv
    history: Mapping[str, StepRecord] = field(default_factory=dict)
    matched_signals: Mapping[str, Any] = field(default_factory=dict)
    pending_tokens: Mapping[str, PauseToken] = field(default_factory=dict)
    subflow_depth: int = 0

    @property
    def events_active(self) -> bool:
        """Return ``True`` only when sinks exist and backend is not replaying."""
        return bool(self.sinks) and not self.backend.is_replaying()

    def encode(self, value: Any) -> Any:
        """Encode ``value`` using the scoped codec, or pass through when unset."""
        if self.scoped_codec is None:
            return value
        return self.scoped_codec.encode(value)

    def decode(self, payload: Any) -> Any:
        """Decode ``payload`` using the scoped codec, or pass through when unset."""
        if self.scoped_codec is None:
            return payload
        return self.scoped_codec.decode(payload)

    def encode_expr(self, expr: Expr) -> ExprDescriptor:
        """Encode a dynamically spawned AST expression via the scoped codec."""
        if self.scoped_codec is None:
            raise WiringError(
                "Persisting a dynamic subflow with a Checkpointer requires a Codec"
            )
        return self.scoped_codec.encode_expr(expr)

    def decode_expr(self, descriptor: ExprDescriptor) -> Expr:
        """Decode an :class:`ExprDescriptor` back into an AST expression."""
        if self.scoped_codec is None:
            raise WiringError(
                "Decoding a dynamic subflow ExprDescriptor requires a Codec"
            )
        return self.scoped_codec.decode_expr(descriptor)

    def for_subflow(self, sub_compiled: CompiledFlow) -> _RunState:
        """Create a child run state for a dynamically spawned subflow."""
        next_codec = (
            self.base_codec.bind_scope(
                sub_compiled.wait_schemas,
                sub_compiled.all_node_specs,
            )
            if self.base_codec is not None
            else None
        )
        return _RunState(
            run_id=self.run_id,
            flow_name=self.flow_name,
            compiled=sub_compiled,
            backend=self.backend,
            checkpointer=self.checkpointer,
            base_codec=self.base_codec,
            scoped_codec=next_codec,
            middlewares=self.middlewares,
            sinks=self.sinks,
            metadata=self.metadata,
            concurrency=self.concurrency,
            validate=self.validate,
            worker_env=self.worker_env,
            history=self.history,
            matched_signals=self.matched_signals,
            pending_tokens=self.pending_tokens,
            subflow_depth=self.subflow_depth + 1,
        )


def _ensure_compiled(expr: Expr | CompiledFlow) -> CompiledFlow:
    if isinstance(expr, CompiledFlow):
        return expr
    return compile_flow(expr)


def _default_flow_name(expr: Expr) -> str:
    if isinstance(expr, Named):
        return expr.alias
    if isinstance(expr, NodeExpr):
        return expr.spec.name
    return "flow"


async def _emit_event(sinks: tuple[EventSink, ...], event: Event) -> None:
    """Deliver ``event`` to every sink, isolating sink errors via warnings."""
    for sink in sinks:
        try:
            result = sink(event)
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            warnings.warn(
                f"EventSink {sink!r} failed with {type(exc).__name__}: {exc}",
                RuntimeWarning,
                stacklevel=3,
            )


def _match_signals(
    pending_tokens: tuple[PauseToken, ...],
    signals: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, PauseToken]]:
    """Deterministically match resume signals to pending pause tokens."""
    by_path: dict[str, PauseToken] = {tok.step_path: tok for tok in pending_tokens}
    if not signals:
        return {}, by_path

    by_key: dict[str, list[PauseToken]] = {}
    for tok in pending_tokens:
        by_key.setdefault(tok.key, []).append(tok)

    matched: dict[str, Any] = {}
    logical_items: list[tuple[str, Any]] = []
    for sig_key, sig_val in signals.items():
        if sig_key in by_path:
            matched[sig_key] = sig_val
        else:
            logical_items.append((sig_key, sig_val))

    for sig_key, sig_val in logical_items:
        candidates = by_key.get(sig_key)
        if not candidates:
            continue
        if len(candidates) > 1:
            paths = ", ".join(tok.step_path for tok in candidates)
            raise AmbiguousSignalError(
                f"Signal key {sig_key!r} ambiguously matches {len(candidates)} "
                f"pending wait points: [{paths}]; address by exact step_path"
            )
        target_path = candidates[0].step_path
        matched.setdefault(target_path, sig_val)

    return matched, by_path


def _resolve_bound_value(
    value: Any,
    cursor: EvalCursor,
    outputs: Mapping[StepPath, Any],
    state: _RunState,
) -> Any:
    if value is Error:
        return cursor.active_error
    if isinstance(value, OutputRef):
        ref = state.compiled.resolved_refs[id(value.target)]
        key = (*cursor.scope_prefixes[ref.scope_depth], *ref.rel_path)
        return outputs[key]
    return value


def _build_node_call_args(
    leaf_static: StepPath,
    eval_input: _EvalInput,
    state: _RunState,
) -> tuple[tuple[Any, ...], Mapping[str, Any]]:
    """Assemble positional and keyword arguments for a leaf ``NodeExpr``."""
    if eval_input.is_entry:
        overlap = sorted(set(eval_input.bound_kwargs) & set(eval_input.entry_kwargs))
        if overlap:
            raise WiringError(
                f"Duplicate entry keyword argument(s) already bound: "
                f"{', '.join(overlap)}"
            )
        return (
            (*eval_input.bound_args, *eval_input.entry_args),
            {**eval_input.bound_kwargs, **eval_input.entry_kwargs},
        )

    mode = (
        state.compiled.loop_repeat_modes[leaf_static]
        if eval_input.in_loop_repeat
        else state.compiled.pipe_modes[leaf_static]
    )
    if mode is PipeMode.SINGLE:
        args = (*eval_input.bound_args, eval_input.pipe)
    elif mode is PipeMode.UNPACK_PAR:
        args = (*eval_input.bound_args, *eval_input.pipe)
    else:
        args = eval_input.bound_args
    return args, eval_input.bound_kwargs


def _extract_single_input(eval_input: _EvalInput, construct_name: str) -> Any:
    """Extract the single input value for a ``Map`` or ``Route`` node."""
    if not eval_input.is_entry:
        return eval_input.pipe
    if eval_input.entry_kwargs or len(eval_input.entry_args) != 1:
        raise WiringError(
            f"{construct_name} at workflow entry expects exactly 1 positional "
            f"argument and no keyword arguments"
        )
    return eval_input.entry_args[0]


def _route_key_equals(branch_key: Any, route_key: Any) -> bool:
    if isinstance(branch_key, bool) != isinstance(route_key, bool):
        return False
    return bool(branch_key == route_key)


def _match_route_branch(
    expr: Route,
    route_key: Any,
    decision_path: str,
) -> tuple[str, Expr]:
    for idx, (branch_key, branch_expr) in enumerate(expr.branches):
        if _route_key_equals(branch_key, route_key):
            return route_branch_segment(idx), branch_expr
    if expr.default is not None:
        return PATH_ROUTE_DEFAULT, expr.default
    raise WiringError(
        f"Route at {decision_path!r} has no branch matching {route_key!r} "
        "and no default branch"
    )


def _lookup_route_branch(
    expr: Route,
    branch_tag: str,
    decision_path: str,
) -> Expr:
    if branch_tag == PATH_ROUTE_DEFAULT and expr.default is not None:
        return expr.default
    for idx, (_, branch_expr) in enumerate(expr.branches):
        if route_branch_segment(idx) == branch_tag:
            return branch_expr
    raise ReplayDeterminismError(
        f"Persisted route branch {branch_tag!r} at {decision_path!r} "
        "does not exist in workflow"
    )


def _match_catch_handler(
    expr: Catch,
    err_record: ErrorRecord,
) -> tuple[str, Expr] | None:
    for idx, (exc_type, handler) in enumerate(expr.handlers):
        if err_record.matches(exc_type):
            return catch_handler_segment(idx), handler
    if expr.default is not None:
        return PATH_CATCH_DEFAULT, expr.default
    return None


def _collect_allowed_spawn_ids(spawns: tuple[Expr, ...]) -> set[str]:
    allowed: set[str] = set()
    visited: set[int] = set()
    queue: list[Expr] = list(spawns)
    while queue:
        current = queue.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        for node in walk_expr(current):
            if isinstance(node, NodeExpr):
                allowed.add(node.spec.id)
                for nested in node.spec.spawns:
                    if id(nested) not in visited:
                        queue.append(nested)
    return allowed


def _validate_spawn_whitelist(spec: NodeSpec, sub_expr: Expr) -> None:
    if not spec.spawns:
        raise WiringError(
            f"Node {spec.id!r} dynamically spawned a subflow without declaring "
            "spawns=... (required when Checkpointer or cross_process is active)"
        )
    allowed_ids = _collect_allowed_spawn_ids(spec.spawns)
    for node in walk_expr(sub_expr):
        if isinstance(node, NodeExpr) and node.spec.id not in allowed_ids:
            raise WiringError(
                f"Dynamic subflow from node {spec.id!r} contains undeclared "
                f"node {node.spec.id!r}; declare it in spawns=..."
            )


def _extract_subflow_expr(
    spec: NodeSpec,
    raw_sub: Any,
    state: _RunState,
) -> tuple[Expr, ExprDescriptor | None]:
    if isinstance(raw_sub, ExprDescriptor):
        return state.decode_expr(raw_sub), raw_sub
    candidate = raw_sub
    if not isinstance(candidate, _EXPR_TYPES) and hasattr(candidate, "expr"):
        candidate = candidate.expr
    if not isinstance(candidate, _EXPR_TYPES):
        raise WiringError(
            f"Dynamic subflow node {spec.id!r} returned non-Expr object "
            f"of type {type(raw_sub).__name__!r}"
        )
    return candidate, None


def _build_execution_host(
    spec: NodeSpec,
    step_path_str: str,
    state: _RunState,
) -> ExecutionHost:
    """Create a per-``NodeCall`` isolated host with zero-allocation fast path."""
    if not state.events_active:
        return ExecutionHost(worker_env=state.worker_env)

    async def _on_started(attempt: int) -> None:
        await _emit_event(
            state.sinks,
            NodeStarted(
                run_id=state.run_id,
                timestamp_ns=state.backend.now_ns(),
                step_path=step_path_str,
                node_id=spec.id,
                node_name=spec.name,
                attempt=attempt,
            ),
        )

    async def _on_retrying(
        attempt: int,
        error: ErrorRecord,
        delay_s: float,
    ) -> None:
        await _emit_event(
            state.sinks,
            NodeRetrying(
                run_id=state.run_id,
                timestamp_ns=state.backend.now_ns(),
                step_path=step_path_str,
                node_id=spec.id,
                node_name=spec.name,
                attempt=attempt,
                error=error,
                delay_s=delay_s,
            ),
        )

    return ExecutionHost(
        worker_env=state.worker_env,
        on_started=_on_started,
        on_retrying=_on_retrying,
    )


async def _invoke_with_middlewares(
    call: NodeCall,
    host: ExecutionHost,
    state: _RunState,
) -> NodeOutcome:
    """Run ``call`` through the middleware onion into ``backend.run_node``."""
    if not state.middlewares:
        return await state.backend.run_node(call, host)

    async def _terminal(current_call: NodeCall) -> NodeOutcome:
        return await state.backend.run_node(current_call, host)

    next_fn: NextFn = _terminal
    for mw in reversed(state.middlewares):
        prev_next = next_fn
        current_mw = mw

        async def _layer(
            current_call: NodeCall,
            _mw: Middleware = current_mw,
            _next: NextFn = prev_next,
        ) -> NodeOutcome:
            return await _mw(current_call, _next)

        next_fn = _layer

    return await next_fn(call)


def _elapsed_ns(start_ns: int | None, end_ns: int) -> int:
    if start_ns is None:
        return 0
    return max(0, end_ns - start_ns)


async def _execute_node_call(
    spec: NodeSpec,
    step_path_str: str,
    leaf_static: StepPath,
    eval_input: _EvalInput,
    state: _RunState,
) -> NodeOutcome:
    """Build ``NodeCall``/``ExecutionHost``, emit lifecycle events, and execute."""
    call_args, call_kwargs = _build_node_call_args(leaf_static, eval_input, state)
    effective_validate = state.validate if spec.validate is None else spec.validate
    call = NodeCall(
        run_id=state.run_id,
        flow_name=state.flow_name,
        step_path=step_path_str,
        spec=spec,
        args=call_args,
        kwargs=call_kwargs,
        validate=effective_validate,
        timeout_s=spec.timeout_s,
        retry=spec.retry,
        tags=spec.tags,
        meta=spec.meta,
        metadata=state.metadata,
        headers=_EMPTY_STR_MAPPING,
        is_replaying=state.backend.is_replaying(),
    )
    host = _build_execution_host(spec, step_path_str, state)
    start_ns: int | None = None
    if state.events_active:
        start_ns = state.backend.now_ns()
        await _emit_event(
            state.sinks,
            NodeQueued(
                run_id=state.run_id,
                timestamp_ns=start_ns,
                step_path=step_path_str,
                node_id=spec.id,
                node_name=spec.name,
            ),
        )

    try:
        outcome = await _invoke_with_middlewares(call, host, state)
    except Exception as exc:
        if state.events_active:
            end_ns = state.backend.now_ns()
            status = (
                NodeStatus.CANCELLED
                if isinstance(exc, NodeTimeoutError)
                else NodeStatus.FAILED
            )
            await _emit_event(
                state.sinks,
                NodeFinished(
                    run_id=state.run_id,
                    timestamp_ns=end_ns,
                    step_path=step_path_str,
                    status=status,
                    node_id=spec.id,
                    node_name=spec.name,
                    error=ErrorRecord.from_exception(exc),
                    duration_ns=_elapsed_ns(start_ns, end_ns),
                ),
            )
        raise
    except BaseException:
        if state.events_active:
            end_ns = state.backend.now_ns()
            await _emit_event(
                state.sinks,
                NodeFinished(
                    run_id=state.run_id,
                    timestamp_ns=end_ns,
                    step_path=step_path_str,
                    status=NodeStatus.CANCELLED,
                    node_id=spec.id,
                    node_name=spec.name,
                    duration_ns=_elapsed_ns(start_ns, end_ns),
                ),
            )
        raise

    if state.events_active:
        end_ns = state.backend.now_ns()
        await _emit_event(
            state.sinks,
            NodeFinished(
                run_id=state.run_id,
                timestamp_ns=end_ns,
                step_path=step_path_str,
                status=NodeStatus.COMPLETED,
                node_id=spec.id,
                node_name=spec.name,
                attempt=outcome.attempt,
                cached=outcome.cached,
                duration_ns=_elapsed_ns(start_ns, end_ns),
            ),
        )
    return outcome


async def _run_subflow(
    expr: NodeExpr,
    node_path: StepPath,
    sub_compiled: CompiledFlow,
    outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    """Execute a validated dynamically spawned subflow under ``$sub``."""
    sub_path = (*node_path, PATH_SUBFLOW)
    sub_cursor = EvalCursor(step_path=sub_path, scope_prefixes=(sub_path,))
    sub_state = state.for_subflow(sub_compiled)
    result = await _eval_expr(
        sub_compiled.expr,
        sub_cursor,
        _EvalInput(is_entry=True),
        {},
        sub_state,
    )
    if isinstance(result, _Paused):
        return result
    final_val = None if expr.spec.void else result
    if id(expr) in state.compiled.retained_expr_ids:
        outputs[node_path] = final_val
    return final_val


def _compile_subflow(sub_expr: Expr, state: _RunState) -> CompiledFlow:
    """Compile and capability-check a dynamically spawned subflow."""
    sub_compiled = compile_flow(sub_expr)
    check_backend_capabilities(
        sub_compiled,
        state.backend.capabilities,
        has_checkpointer=state.checkpointer is not None,
        middlewares=state.middlewares,
    )
    return sub_compiled


async def _handle_subflow_outcome(
    expr: NodeExpr,
    node_path: StepPath,
    step_path_str: str,
    outcome: NodeOutcome,
    outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    """Enforce depth/whitelist, compile, persist atomically, and run subflow."""
    if state.subflow_depth >= MAX_SUBFLOW_DEPTH:
        raise RecursionError(
            f"Dynamic subflow exceeded maximum recursion depth ({MAX_SUBFLOW_DEPTH})"
        )
    raw_sub = await state.backend.resolve(outcome.value)
    sub_expr, descriptor = _extract_subflow_expr(expr.spec, raw_sub, state)
    if state.checkpointer is not None or state.backend.capabilities.cross_process:
        _validate_spawn_whitelist(expr.spec, sub_expr)
    sub_compiled = _compile_subflow(sub_expr, state)
    if state.checkpointer is not None:
        saved_descriptor = (
            descriptor if descriptor is not None else state.encode_expr(sub_expr)
        )
        await state.checkpointer.save_step(
            StepRecord(
                run_id=state.run_id,
                step_path=step_path_str,
                node_id=expr.spec.id,
                status=NodeStatus.COMPLETED,
                subflow=saved_descriptor,
                attempt=outcome.attempt,
            )
        )
    return await _run_subflow(expr, node_path, sub_compiled, outputs, state)


async def _eval_node(
    expr: NodeExpr,
    cursor: EvalCursor,
    eval_input: _EvalInput,
    outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    node_path = (*cursor.step_path, node_segment(expr.spec.name))
    step_path_str = format_step_path(node_path)
    recorded = state.history.get(step_path_str)

    if recorded is not None:
        if recorded.node_id != expr.spec.id:
            raise ReplayDeterminismError(
                f"Step {step_path_str!r} recorded node_id={recorded.node_id!r}, "
                f"expected {expr.spec.id!r}"
            )
        if recorded.status is NodeStatus.COMPLETED:
            if recorded.subflow is not None:
                sub_expr = state.decode_expr(recorded.subflow)
                sub_compiled = _compile_subflow(sub_expr, state)
                return await _run_subflow(expr, node_path, sub_compiled, outputs, state)
            replayed = None if expr.spec.void else state.decode(recorded.payload)
            if id(expr) in state.compiled.retained_expr_ids:
                outputs[node_path] = replayed
            return replayed

    root_prefix_len = len(cursor.scope_prefixes[0])
    leaf_static = to_static_path(node_path[root_prefix_len:])
    outcome = await _execute_node_call(
        expr.spec,
        step_path_str,
        leaf_static,
        eval_input,
        state,
    )
    if outcome.is_subflow:
        return await _handle_subflow_outcome(
            expr,
            node_path,
            step_path_str,
            outcome,
            outputs,
            state,
        )

    final_val = None if expr.spec.void else outcome.value
    if state.checkpointer is not None:
        final_val = await state.backend.resolve(final_val)
        await state.checkpointer.save_step(
            StepRecord(
                run_id=state.run_id,
                step_path=step_path_str,
                node_id=expr.spec.id,
                status=NodeStatus.COMPLETED,
                payload=state.encode(final_val),
                attempt=outcome.attempt,
            )
        )
    if id(expr) in state.compiled.retained_expr_ids:
        outputs[node_path] = final_val
    return final_val


async def _eval_bind(
    expr: Bind,
    cursor: EvalCursor,
    eval_input: _EvalInput,
    outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    resolved_args = tuple(
        _resolve_bound_value(arg, cursor, outputs, state) for arg in expr.args
    )
    resolved_kwargs = {
        key: _resolve_bound_value(val, cursor, outputs, state)
        for key, val in expr.kwargs.items()
    }
    child_input = replace(
        eval_input,
        bound_args=(*resolved_args, *eval_input.bound_args),
        bound_kwargs={**resolved_kwargs, **eval_input.bound_kwargs},
    )
    result = await _eval_expr(expr.expr, cursor, child_input, outputs, state)
    if isinstance(result, _Paused):
        return result
    if id(expr) in state.compiled.retained_expr_ids:
        outputs[cursor.step_path] = result
    return result


async def _eval_seq(
    expr: Seq,
    cursor: EvalCursor,
    eval_input: _EvalInput,
    outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    current_input = eval_input
    result: Any = None
    for idx, step in enumerate(expr.steps):
        step_cursor = EvalCursor(
            step_path=(*cursor.step_path, seq_segment(idx)),
            scope_prefixes=cursor.scope_prefixes,
            active_error=cursor.active_error,
        )
        result = await _eval_expr(step, step_cursor, current_input, outputs, state)
        if isinstance(result, _Paused):
            return result
        current_input = _EvalInput(
            pipe=result,
            is_entry=False,
            in_loop_repeat=False,
        )
    return result


async def _eval_par(
    expr: Par,
    cursor: EvalCursor,
    eval_input: _EvalInput,
    outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    branch_outputs: list[dict[StepPath, Any]] = [
        dict(outputs) for _ in range(len(expr.branches))
    ]
    branches: list[Callable[[], Awaitable[Any]]] = []

    for idx, branch in enumerate(expr.branches):
        branch_cursor = EvalCursor(
            step_path=(*cursor.step_path, par_segment(idx)),
            scope_prefixes=cursor.scope_prefixes,
            active_error=cursor.active_error,
        )
        local_outputs = branch_outputs[idx]

        async def _run_branch(
            _expr: Expr = branch,
            _cursor: EvalCursor = branch_cursor,
            _outputs: dict[StepPath, Any] = local_outputs,
        ) -> Any:
            return await _eval_expr(_expr, _cursor, eval_input, _outputs, state)

        branches.append(_run_branch)

    results = await state.backend.run_parallel(branches, concurrency=state.concurrency)
    paused_tokens = tuple(
        token for item in results if isinstance(item, _Paused) for token in item.tokens
    )
    if paused_tokens:
        return _Paused(tokens=paused_tokens)

    for local_outputs in branch_outputs:
        outputs.update(local_outputs)
    return tuple(results)


async def _eval_map(
    expr: Map,
    cursor: EvalCursor,
    eval_input: _EvalInput,
    outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    raw_seq = _extract_single_input(eval_input, "Map")
    resolved_seq = await state.backend.resolve(raw_seq)
    items = list(resolved_seq)
    if not items:
        return []

    effective_concurrency = (
        expr.concurrency if expr.concurrency is not None else state.concurrency
    )
    branches: list[Callable[[], Awaitable[Any]]] = []

    for idx, item in enumerate(items):
        item_path = (*cursor.step_path, map_segment(idx))
        item_cursor = EvalCursor(
            step_path=item_path,
            scope_prefixes=(*cursor.scope_prefixes, item_path),
            active_error=cursor.active_error,
        )
        item_input = _EvalInput(
            pipe=item,
            is_entry=False,
            in_loop_repeat=False,
        )
        item_outputs = dict(outputs)

        async def _run_item(
            _cursor: EvalCursor = item_cursor,
            _input: _EvalInput = item_input,
            _outputs: dict[StepPath, Any] = item_outputs,
        ) -> Any:
            return await _eval_expr(expr.body, _cursor, _input, _outputs, state)

        branches.append(_run_item)

    results = await state.backend.run_parallel(
        branches,
        concurrency=effective_concurrency,
    )
    paused_tokens = tuple(
        token for item in results if isinstance(item, _Paused) for token in item.tokens
    )
    if paused_tokens:
        return _Paused(tokens=paused_tokens)
    return results


async def _eval_route(
    expr: Route,
    cursor: EvalCursor,
    eval_input: _EvalInput,
    outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    decision_path = format_step_path((*cursor.step_path, PATH_ROUTE_DECISION))
    recorded = state.history.get(decision_path)

    if recorded is not None and recorded.status is NodeStatus.COMPLETED:
        branch_tag = state.decode(recorded.payload)
        if not isinstance(branch_tag, str):
            raise ReplayDeterminismError(
                f"Persisted route decision at {decision_path!r} is not a string"
            )
        selected = _lookup_route_branch(expr, branch_tag, decision_path)
    else:
        raw_key = _extract_single_input(eval_input, "Route")
        route_key = await state.backend.resolve(raw_key)
        branch_tag, selected = _match_route_branch(expr, route_key, decision_path)
        if state.checkpointer is not None:
            await state.checkpointer.save_step(
                StepRecord(
                    run_id=state.run_id,
                    step_path=decision_path,
                    status=NodeStatus.COMPLETED,
                    payload=state.encode(branch_tag),
                )
            )

    branch_cursor = EvalCursor(
        step_path=(*cursor.step_path, branch_tag),
        scope_prefixes=cursor.scope_prefixes,
        active_error=cursor.active_error,
    )
    branch_input = _EvalInput(
        is_entry=False,
        in_loop_repeat=False,
    )
    return await _eval_expr(selected, branch_cursor, branch_input, dict(outputs), state)


async def _eval_catch(
    expr: Catch,
    cursor: EvalCursor,
    eval_input: _EvalInput,
    outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    try_path = (*cursor.step_path, PATH_CATCH_TRY)
    try_path_str = format_step_path(try_path)
    recorded_try = state.history.get(try_path_str)

    err_record: ErrorRecord | None = None
    if (
        recorded_try is not None
        and recorded_try.status is NodeStatus.FAILED
        and recorded_try.error is not None
    ):
        err_record = recorded_try.error
    else:
        primary_cursor = EvalCursor(
            step_path=try_path,
            scope_prefixes=cursor.scope_prefixes,
            active_error=cursor.active_error,
        )
        primary_outputs = dict(outputs)
        try:
            primary_result = await _eval_expr(
                expr.primary,
                primary_cursor,
                eval_input,
                primary_outputs,
                state,
            )
        except Exception as exc:
            err_record = ErrorRecord.from_exception(exc)
            matched = _match_catch_handler(expr, err_record)
            if matched is None:
                raise
            if state.checkpointer is not None:
                await state.checkpointer.save_step(
                    StepRecord(
                        run_id=state.run_id,
                        step_path=try_path_str,
                        status=NodeStatus.FAILED,
                        error=err_record,
                    )
                )
            return await _run_catch_fallback(
                matched,
                cursor,
                eval_input,
                err_record,
                outputs,
                state,
            )

        if isinstance(primary_result, _Paused):
            return primary_result
        outputs.update(primary_outputs)
        return primary_result

    matched = _match_catch_handler(expr, err_record)
    if matched is None:
        raise ReplayDeterminismError(
            f"Persisted Catch failure at {try_path_str!r} no longer matches any handler"
        )
    return await _run_catch_fallback(
        matched,
        cursor,
        eval_input,
        err_record,
        outputs,
        state,
    )


async def _run_catch_fallback(
    matched: tuple[str, Expr],
    cursor: EvalCursor,
    eval_input: _EvalInput,
    err_record: ErrorRecord,
    outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    fb_seg, fb_expr = matched
    fb_cursor = EvalCursor(
        step_path=(*cursor.step_path, fb_seg),
        scope_prefixes=cursor.scope_prefixes,
        active_error=err_record,
    )
    fb_input = _EvalInput(
        pipe=eval_input.pipe,
        entry_args=eval_input.entry_args,
        entry_kwargs=eval_input.entry_kwargs,
        is_entry=eval_input.is_entry,
        in_loop_repeat=eval_input.in_loop_repeat,
    )
    return await _eval_expr(fb_expr, fb_cursor, fb_input, dict(outputs), state)


async def _eval_safe(
    expr: Safe,
    cursor: EvalCursor,
    eval_input: _EvalInput,
    outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    safe_path = (*cursor.step_path, PATH_SAFE)
    safe_path_str = format_step_path(safe_path)
    recorded = state.history.get(safe_path_str)
    if (
        recorded is not None
        and recorded.status is NodeStatus.FAILED
        and recorded.error is not None
    ):
        return Result.failure(recorded.error)

    safe_cursor = EvalCursor(
        step_path=safe_path,
        scope_prefixes=cursor.scope_prefixes,
        active_error=cursor.active_error,
    )
    try:
        value = await _eval_expr(
            expr.expr,
            safe_cursor,
            eval_input,
            dict(outputs),
            state,
        )
    except Exception as exc:
        err_record = ErrorRecord.from_exception(exc)
        if state.checkpointer is not None:
            await state.checkpointer.save_step(
                StepRecord(
                    run_id=state.run_id,
                    step_path=safe_path_str,
                    status=NodeStatus.FAILED,
                    error=err_record,
                )
            )
        return Result.failure(err_record)
    if isinstance(value, _Paused):
        return value
    return Result.success(value)


async def _eval_loop(
    expr: Loop,
    cursor: EvalCursor,
    eval_input: _EvalInput,
    outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    current_input = eval_input
    last_val: Any = None
    for idx in range(expr.max_steps):
        iter_path = (*cursor.step_path, loop_segment(idx))
        iter_cursor = EvalCursor(
            step_path=iter_path,
            scope_prefixes=(*cursor.scope_prefixes, iter_path),
            active_error=cursor.active_error,
        )
        val = await _eval_expr(
            expr.body,
            iter_cursor,
            current_input,
            dict(outputs),
            state,
        )
        if isinstance(val, _Paused):
            return val
        if expr.until is not None:
            resolved = await state.backend.resolve(val)
            if expr.until(resolved):
                return resolved
            last_val = resolved
        else:
            last_val = val
        current_input = _EvalInput(
            pipe=last_val,
            is_entry=False,
            in_loop_repeat=True,
        )
    return last_val


async def _expire_wait(
    expr: Wait,
    step_path_str: str,
    paused_token: PauseToken | None,
    state: _RunState,
) -> None:
    timeout_err = WaitTimeoutError(
        f"Wait {expr.key!r} at {step_path_str!r} exceeded deadline"
    )
    err_record = ErrorRecord.from_exception(timeout_err)
    if state.checkpointer is not None:
        await state.checkpointer.save_step(
            StepRecord(
                run_id=state.run_id,
                step_path=step_path_str,
                status=NodeStatus.CANCELLED,
                error=err_record,
                token=paused_token,
            )
        )
    if state.events_active:
        await _emit_event(
            state.sinks,
            NodeFinished(
                run_id=state.run_id,
                timestamp_ns=state.backend.now_ns(),
                step_path=step_path_str,
                status=NodeStatus.CANCELLED,
                error=err_record,
            ),
        )
    raise timeout_err


def _resolve_wait_deadline(
    expr: Wait,
    paused_token: PauseToken | None,
    backend: ExecutionBackend,
) -> int | None:
    if paused_token is not None:
        return paused_token.deadline_ns
    if expr.timeout_s is not None:
        return backend.now_ns() + int(expr.timeout_s * 1_000_000_000)
    return None


async def _record_wait_outcome(
    step_path_str: str,
    sig_res: SignalValue | SignalPaused,
    state: _RunState,
) -> Any:
    if isinstance(sig_res, SignalValue):
        if state.checkpointer is not None:
            await state.checkpointer.save_step(
                StepRecord(
                    run_id=state.run_id,
                    step_path=step_path_str,
                    status=NodeStatus.COMPLETED,
                    payload=state.encode(sig_res.value),
                )
            )
        if state.events_active:
            await _emit_event(
                state.sinks,
                NodeFinished(
                    run_id=state.run_id,
                    timestamp_ns=state.backend.now_ns(),
                    step_path=step_path_str,
                    status=NodeStatus.COMPLETED,
                ),
            )
        return sig_res.value

    if state.checkpointer is not None:
        await state.checkpointer.save_step(
            StepRecord(
                run_id=state.run_id,
                step_path=step_path_str,
                status=NodeStatus.PAUSED,
                token=sig_res.token,
            )
        )
    if state.events_active:
        await _emit_event(
            state.sinks,
            NodeFinished(
                run_id=state.run_id,
                timestamp_ns=state.backend.now_ns(),
                step_path=step_path_str,
                status=NodeStatus.PAUSED,
            ),
        )
    return _Paused(tokens=(sig_res.token,))


async def _eval_wait(
    expr: Wait,
    cursor: EvalCursor,
    _eval_input: _EvalInput,
    _outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    step_path_str = format_step_path((*cursor.step_path, wait_segment(expr.key)))
    recorded = state.history.get(step_path_str)

    if recorded is not None:
        if recorded.status is NodeStatus.COMPLETED:
            return state.decode(recorded.payload)
        if recorded.status is NodeStatus.CANCELLED:
            msg = (
                recorded.error.message
                if recorded.error is not None
                else f"Wait {expr.key!r} timed out"
            )
            raise WaitTimeoutError(msg)

    paused_token = (
        recorded.token
        if recorded is not None and recorded.status is NodeStatus.PAUSED
        else state.pending_tokens.get(step_path_str)
    )
    deadline_ns = _resolve_wait_deadline(expr, paused_token, state.backend)
    if (
        paused_token is not None
        and deadline_ns is not None
        and state.backend.now_ns() > deadline_ns
    ):
        await _expire_wait(expr, step_path_str, paused_token, state)

    sig = state.matched_signals.get(step_path_str, UNSET)
    if (
        paused_token is not None
        and sig is UNSET
        and not state.backend.capabilities.blocking_wait
    ):
        return _Paused(tokens=(paused_token,))

    req = SignalRequest(
        run_id=state.run_id,
        step_path=step_path_str,
        key=expr.key,
        schema=expr.schema,
        timeout_s=expr.timeout_s,
        deadline_ns=deadline_ns,
        signal=sig,
    )
    sig_res = await state.backend.wait_signal(req)
    return await _record_wait_outcome(step_path_str, sig_res, state)


async def _eval_named(
    expr: Named,
    cursor: EvalCursor,
    eval_input: _EvalInput,
    outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    named_path = (*cursor.step_path, named_segment(expr.alias))
    child_cursor = EvalCursor(
        step_path=named_path,
        scope_prefixes=cursor.scope_prefixes,
        active_error=cursor.active_error,
    )
    result = await _eval_expr(expr.expr, child_cursor, eval_input, outputs, state)
    if isinstance(result, _Paused):
        return result
    if id(expr) in state.compiled.retained_expr_ids:
        outputs[named_path] = result
    return result


_EvaluatorFn: TypeAlias = Callable[
    [Any, EvalCursor, _EvalInput, dict[StepPath, Any], _RunState],
    Awaitable[Any],
]

_EVALUATORS: Final[dict[type[Any], _EvaluatorFn]] = {
    NodeExpr: _eval_node,
    Bind: _eval_bind,
    Seq: _eval_seq,
    Par: _eval_par,
    Map: _eval_map,
    Route: _eval_route,
    Catch: _eval_catch,
    Safe: _eval_safe,
    Loop: _eval_loop,
    Wait: _eval_wait,
    Named: _eval_named,
}


async def _eval_expr(
    expr: Expr,
    cursor: EvalCursor,
    eval_input: _EvalInput,
    outputs: dict[StepPath, Any],
    state: _RunState,
) -> Any:
    return await _EVALUATORS[type(expr)](expr, cursor, eval_input, outputs, state)


async def _finalize_paused(state: _RunState, paused: _Paused) -> None:
    async def _finish() -> None:
        if state.checkpointer is not None:
            await state.checkpointer.update_run_status(
                state.run_id,
                FlowStatus.PAUSED,
                pending_tokens=paused.tokens,
            )
        if state.events_active:
            await _emit_event(
                state.sinks,
                FlowPaused(
                    run_id=state.run_id,
                    timestamp_ns=state.backend.now_ns(),
                    tokens=paused.tokens,
                ),
            )

    await state.backend.shield(_finish)


async def _finalize_terminal(
    state: _RunState,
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
            await _emit_event(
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
    state: _RunState,
    entry_args: tuple[Any, ...],
    entry_kwargs: Mapping[str, Any],
    started_at_ns: int,
) -> Any:
    root_cursor = EvalCursor(step_path=(), scope_prefixes=((),))
    root_input = _EvalInput(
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

    if isinstance(raw_result, _Paused):
        await _finalize_paused(state, raw_result)
        raise FlowPausedSignal(state.run_id, raw_result.tokens)

    result = await state.backend.resolve(raw_result)
    if state.checkpointer is not None:
        await state.checkpointer.save_step(
            StepRecord(
                run_id=state.run_id,
                step_path=_FLOW_RESULT_PATH,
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
        await _emit_event(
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
        """Compile, verify capabilities, and execute a workflow run from step 0.

        Args:
            expr: Raw AST expression or pre-compiled :class:`CompiledFlow`.
            args: Entry positional arguments bound solely to the entry layer.
            kwargs: Entry keyword arguments bound solely to the entry layer.
            run_id: Optional caller-supplied unique run identifier.
            flow_name: Optional logical workflow name.
            flow_version: Optional workflow version tag persisted on ``RunRecord``.
            metadata: Optional read-only run metadata dictionary.
            concurrency: Optional default concurrency cap for ``Par``/``Map``.
            validate: Default Pydantic validation flag forwarded in ``NodeCall``.
            worker_env: Optional worker environment forwarded via ``ExecutionHost``.

        Returns:
            Materialized workflow result on completion.

        Raises:
            WiringError: If static wiring, capability, or portability checks fail.
            RunAlreadyExistsError: If ``run_id`` already exists in ``checkpointer``.
            FlowPausedSignal: If one or more ``Wait`` nodes pause the run.
        """
        compiled = _ensure_compiled(expr)
        check_backend_capabilities(
            compiled,
            self._backend.capabilities,
            has_checkpointer=self._checkpointer is not None,
            middlewares=self._middlewares,
        )
        scoped_codec = self._bind_codec(compiled)
        effective_run_id = run_id if run_id is not None else self._backend.new_run_id()
        effective_name = (
            flow_name if flow_name is not None else _default_flow_name(compiled.expr)
        )
        effective_meta: Mapping[str, Any] = (
            MappingProxyType(dict(metadata)) if metadata else _EMPTY_MAPPING
        )
        entry_args = tuple(args)
        entry_kwargs: Mapping[str, Any] = dict(kwargs) if kwargs else {}
        started_at_ns = self._backend.now_ns()

        state = _RunState(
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
            await _emit_event(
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
        """Resume a persisted workflow run, supplying optional wait signals.

        Idempotently returns the saved ``$flow_result`` when the run is already
        ``COMPLETED``, rejects ``CANCELLED`` runs with :class:`WiringError`,
        and pre-matches ``signals`` deterministically before re-entering
        evaluation.

        Args:
            expr: Raw AST expression or pre-compiled :class:`CompiledFlow`.
            run_id: Identifier of an existing persisted run.
            signals: Optional mapping from exact ``step_path`` or unique logical
                wait ``key`` to signal payload.
            allow_downstream_changes: When ``True``, validates only already
                executed/paused prefix steps instead of requiring an exact
                ``topology_digest`` match.
            concurrency: Optional default concurrency cap for ``Par``/``Map``.
            validate: Default Pydantic validation flag forwarded in ``NodeCall``.
            worker_env: Optional worker environment forwarded via ``ExecutionHost``.

        Returns:
            Materialized workflow result on completion.

        Raises:
            WiringError: If no checkpointer is configured, run is ``CANCELLED``,
                or capability checks fail.
            KeyError: If ``run_id`` is not found in ``checkpointer``.
            ReplayDeterminismError: If topology digest or executed prefix diverges.
            AmbiguousSignalError: If a logical signal key matches multiple paused
                wait points.
            FlowPausedSignal: If remaining wait points pause the run again.
        """
        if self._checkpointer is None:
            raise WiringError("aresume requires a configured Checkpointer")
        run = await self._checkpointer.load_run(run_id)
        if run is None:
            raise KeyError(f"Unknown run_id: {run_id!r}")
        if run.status is FlowStatus.CANCELLED:
            raise WiringError(f"Cannot resume cancelled run {run_id!r}")

        compiled = _ensure_compiled(expr)
        scoped_codec = self._bind_codec(compiled)
        steps = await self._checkpointer.load_steps(run_id)

        if run.status is FlowStatus.COMPLETED:
            final_step = steps.get(_FLOW_RESULT_PATH)
            if final_step is None:
                raise ReplayDeterminismError(
                    f"Completed run {run_id!r} is missing {_FLOW_RESULT_PATH!r}"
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

        matched_signals, pending_map = _match_signals(run.pending_tokens, signals)
        started_at_ns = self._backend.now_ns()
        state = _RunState(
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
            await _emit_event(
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
        """Cancel an active or paused persisted workflow run.

        Args:
            run_id: Identifier of the persisted run to cancel.

        Returns:
            ``True`` if the run transitioned from an active/paused state to
            ``CANCELLED``; ``False`` if the run does not exist or is already in
            a terminal state (``COMPLETED``, ``FAILED``, ``CANCELLED``).

        Raises:
            WiringError: If no checkpointer is configured.
        """
        if self._checkpointer is None:
            raise WiringError("acancel requires a configured Checkpointer")
        run = await self._checkpointer.load_run(run_id)
        if run is None or run.status in _TERMINAL_FLOW_STATUSES:
            return False

        checkpointer = self._checkpointer
        sinks = self._sinks
        backend = self._backend

        async def _finish_cancel() -> None:
            await checkpointer.update_run_status(run_id, FlowStatus.CANCELLED)
            if sinks and not backend.is_replaying():
                await _emit_event(
                    sinks,
                    FlowFinished(
                        run_id=run_id,
                        timestamp_ns=backend.now_ns(),
                        status=FlowStatus.CANCELLED,
                    ),
                )

        await backend.shield(_finish_cancel)
        return True
