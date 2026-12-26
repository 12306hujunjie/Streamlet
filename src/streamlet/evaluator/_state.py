"""Shared evaluation cursor, run state, signal matching, and argument helpers.

This L1 submodule depends exclusively on the Python standard library and
L0/L1 modules (:mod:`streamlet.exceptions`, :mod:`streamlet.ast`,
:mod:`streamlet.spi`, :mod:`streamlet.validator`).
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final, TypeAlias

from streamlet.ast import (
    PATH_FLOW_RESULT,
    Bind,
    Catch,
    Error,
    Expr,
    ExprDescriptor,
    Loop,
    Map,
    Named,
    NodeExpr,
    OutputRef,
    Par,
    Route,
    Safe,
    Seq,
    StepPath,
    Wait,
    format_step_path,
)
from streamlet.exceptions import AmbiguousSignalError, PauseToken, WiringError
from streamlet.spi import (
    Checkpointer,
    Codec,
    ErrorRecord,
    Event,
    EventSink,
    ExecutionBackend,
    FlowStatus,
    Middleware,
    StepRecord,
    WorkerEnv,
)
from streamlet.validator import CompiledFlow, PipeMode, compile_flow

__all__ = [
    "EMPTY_MAPPING",
    "EMPTY_STR_MAPPING",
    "EXPR_TYPES",
    "FLOW_RESULT_PATH",
    "MAX_SUBFLOW_DEPTH",
    "NO_PIPE",
    "TERMINAL_FLOW_STATUSES",
    "EvalCursor",
    "EvalExprFn",
    "EvalInput",
    "Paused",
    "RunState",
    "build_node_call_args",
    "default_flow_name",
    "emit_event",
    "ensure_compiled",
    "extract_single_input",
    "match_signals",
    "resolve_bound_value",
]

MAX_SUBFLOW_DEPTH: Final[int] = 64

EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})
EMPTY_STR_MAPPING: Mapping[str, str] = MappingProxyType({})
FLOW_RESULT_PATH: Final[str] = format_step_path((PATH_FLOW_RESULT,))
TERMINAL_FLOW_STATUSES: Final[frozenset[FlowStatus]] = frozenset(
    {FlowStatus.COMPLETED, FlowStatus.FAILED, FlowStatus.CANCELLED}
)
EXPR_TYPES: Final[tuple[type[Any], ...]] = (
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


NO_PIPE: Final[_NoPipeType] = _NoPipeType()


@dataclass(frozen=True, slots=True)
class Paused:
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
class EvalInput:
    """Immutable input bundle passed to an expression's entry layer."""

    pipe: Any = NO_PIPE
    entry_args: tuple[Any, ...] = ()
    entry_kwargs: Mapping[str, Any] = EMPTY_MAPPING
    is_entry: bool = False
    bound_args: tuple[Any, ...] = ()
    bound_kwargs: Mapping[str, Any] = EMPTY_MAPPING
    in_loop_repeat: bool = False


@dataclass(slots=True)
class RunState:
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

    def for_subflow(self, sub_compiled: CompiledFlow) -> RunState:
        """Create a child run state for a dynamically spawned subflow."""
        next_codec = (
            self.base_codec.bind_scope(
                sub_compiled.wait_schemas,
                sub_compiled.all_node_specs,
            )
            if self.base_codec is not None
            else None
        )
        return RunState(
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


EvalExprFn: TypeAlias = Callable[
    [Expr, EvalCursor, EvalInput, dict[StepPath, Any], RunState],
    Awaitable[Any],
]


def ensure_compiled(expr: Expr | CompiledFlow) -> CompiledFlow:
    """Return ``expr`` if already compiled, otherwise compile it."""
    if isinstance(expr, CompiledFlow):
        return expr
    return compile_flow(expr)


def default_flow_name(expr: Expr) -> str:
    """Derive a default workflow name from the root expression."""
    if isinstance(expr, Named):
        return expr.alias
    if isinstance(expr, NodeExpr):
        return expr.spec.name
    return "flow"


async def emit_event(sinks: tuple[EventSink, ...], event: Event) -> None:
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


def match_signals(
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


def resolve_bound_value(
    value: Any,
    cursor: EvalCursor,
    outputs: Mapping[StepPath, Any],
    state: RunState,
) -> Any:
    """Resolve ``Error`` sentinel or ``OutputRef`` bound values in scope."""
    if value is Error:
        return cursor.active_error
    if isinstance(value, OutputRef):
        ref = state.compiled.resolved_refs[id(value.target)]
        key = (*cursor.scope_prefixes[ref.scope_depth], *ref.rel_path)
        return outputs[key]
    return value


def build_node_call_args(
    leaf_static: StepPath,
    eval_input: EvalInput,
    state: RunState,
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


def extract_single_input(eval_input: EvalInput, construct_name: str) -> Any:
    """Extract the single input value for a ``Map`` or ``Route`` node."""
    if not eval_input.is_entry:
        return eval_input.pipe
    if eval_input.entry_kwargs or len(eval_input.entry_args) != 1:
        raise WiringError(
            f"{construct_name} at workflow entry expects exactly 1 positional "
            f"argument and no keyword arguments"
        )
    return eval_input.entry_args[0]
