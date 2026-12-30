"""Layer 7b: Pure-DIP default AnyIO LocalRunner and per-run session engine.

Execution flows through three explicit layers:

1. :class:`~streamlet.runtime.Runtime` — composition root holding the active
   :class:`~streamlet.runners.FlowRunner`, assembling default middlewares and
   :class:`~streamlet.storage.MemoryStore`.
2. :class:`LocalRunner` — pure-DIP runner depending only on protocols
   (:class:`~streamlet.executors.NodeExecutor`,
   :class:`~streamlet.plugins.Middleware`, and
   :class:`~streamlet.storage.StateStore`) with zero imports of concrete
   middlewares, storage backends, or serializers.
3. ``_LocalRunSession`` — implements :class:`~streamlet._session.RunSession`
   (1 method + 1 property), executing leaf nodes through the middleware chain
   while composite nodes evaluate themselves directly.
"""

from __future__ import annotations

import functools
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import anyio

from streamlet import _helpers, _session, nodes
from streamlet._context import (
    NO_PIPE,
    NextCall,
    NodeCall,
    RunState,
    _check_not_cancelled,
    _reset_attempt_tracker,
)
from streamlet._helpers import EMPTY_MAPPING, NodePath
from streamlet._session import EvalContext, _ParallelOutput
from streamlet.exceptions import FlowDefinitionError, RetryExhaustedError
from streamlet.executors import LocalExecutor, NodeExecutor
from streamlet.nodes import Flow
from streamlet.plugins.protocol import Middleware
from streamlet.spec import NodeSpec
from streamlet.storage.protocol import StateStore


@dataclass(frozen=True, slots=True)
class LocalRunner:
    """Default :class:`~streamlet.runners.FlowRunner` executing flows via ``anyio``.

    Follows strict Dependency Inversion: imports no concrete middleware classes,
    storage implementations, or serializers. Default middlewares and
    :class:`~streamlet.storage.MemoryStore` are assembled and injected by
    :class:`~streamlet.runtime.Runtime`; direct ``LocalRunner()`` instantiation
    runs with ``middlewares=()`` and ``store=None`` unless provided explicitly.
    """

    default_executor: NodeExecutor = field(default_factory=LocalExecutor)
    executors: tuple[NodeExecutor, ...] = ()
    middlewares: tuple[Middleware, ...] = ()
    concurrency: int | None = None
    strict_tags: bool = False
    store: StateStore | None = None

    def __post_init__(self) -> None:
        _ensure_protocol(self.default_executor, NodeExecutor, "default_executor")
        normalized_executors = _normalize_executors(self.executors)
        normalized_middlewares = tuple(
            _ensure_protocol(mw, Middleware, "middleware") for mw in self.middlewares
        )
        validated_concurrency = (
            _helpers.validate_positive_int("concurrency", self.concurrency)
            if self.concurrency is not None
            else None
        )
        if self.store is not None:
            _ensure_protocol(self.store, StateStore, "store")
        object.__setattr__(self, "executors", normalized_executors)
        object.__setattr__(self, "middlewares", normalized_middlewares)
        object.__setattr__(self, "concurrency", validated_concurrency)
        object.__setattr__(
            self, "strict_tags", _helpers.validate_bool("strict_tags", self.strict_tags)
        )

    async def arun(
        self,
        flow: Flow[Any],
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Any:
        """Execute ``flow`` asynchronously and return its final value."""
        digest = nodes.structure_hash(flow)
        limiter = (
            anyio.CapacityLimiter(self.concurrency)
            if self.concurrency is not None
            else None
        )
        effective_run_id = run_id or uuid.uuid4().hex
        run_state = (
            RunState(self.store, effective_run_id) if self.store is not None else None
        )
        session = _LocalRunSession(
            run_id=effective_run_id,
            flow_name=flow_name or nodes.default_flow_name(flow),
            structure_hash=digest,
            metadata=_helpers.freeze_mapping(metadata),
            concurrency=self.concurrency,
            middleware_chain=self._build_chain(limiter),
            run_state=run_state,
        )
        root_ctx = EvalContext(
            node_path=(),
            entry_args=tuple(args),
            entry_kwargs=_helpers.freeze_mapping(kwargs, recursive=False),
            is_entry=True,
        )
        with _reset_attempt_tracker():
            return await session.eval_root(flow, root_ctx)

    def _select_executor(self, spec: NodeSpec) -> NodeExecutor:
        if not spec.tags:
            return self.default_executor
        best_executor: NodeExecutor | None = None
        best_rank: tuple[int, int] | None = None
        for executor in self.executors:
            rank = _match_executor_rank(spec.tags, executor.tags)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_executor = executor
                best_rank = rank
        if best_executor is not None:
            return best_executor
        if self.strict_tags:
            raise FlowDefinitionError(
                f"No executor matches {sorted(spec.tags)!r} for node {spec.name!r} "
                "(strict_tags=True); register a matching NodeExecutor or set "
                "strict_tags=False",
                node_name=spec.name,
            )
        return self.default_executor

    def _build_chain(self, limiter: anyio.CapacityLimiter | None) -> NextCall:
        async def _dispatch_to_executor(call: NodeCall) -> Any:
            executor = self._select_executor(call.spec)
            await _check_not_cancelled(call)
            if limiter is None:
                return await executor.execute(call)
            async with limiter:
                await _check_not_cancelled(call)
                return await executor.execute(call)

        if not self.middlewares:
            return _dispatch_to_executor
        return functools.reduce(
            lambda next_call, mw: functools.partial(_invoke_middleware, mw, next_call),
            reversed(self.middlewares),
            _dispatch_to_executor,
        )


@dataclass(slots=True)
class _LocalRunSession:
    """Per-run execution session implementing ``_session.RunSession``."""

    run_id: str
    flow_name: str
    structure_hash: str
    metadata: Mapping[str, Any]
    concurrency: int | None
    middleware_chain: NextCall
    run_state: RunState | None = None

    async def eval_root(self, root: Flow[Any], root_ctx: EvalContext) -> Any:
        """Evaluate ``root`` and unwrap internal pipe sentinels."""
        return _session.unwrap_pipe(await root._eval(self, root_ctx))

    async def run_leaf(
        self,
        spec: NodeSpec,
        node_path: NodePath,
        ctx: EvalContext,
    ) -> Any:
        rendered_path = _helpers.format_node_path(node_path)
        args, kwargs = _build_call_args(spec, ctx)
        node_cancel_event = threading.Event()
        call = NodeCall(
            run_id=self.run_id,
            flow_name=self.flow_name,
            node_path=rendered_path,
            spec=spec,
            args=args,
            kwargs=kwargs,
            timeout=spec.timeout,
            retry=spec.retry,
            metadata=self.metadata,
            structure_hash=self.structure_hash,
            cancel_event=node_cancel_event,
            state=self.run_state,
        )
        try:
            return await self.middleware_chain(call)
        except anyio.get_cancelled_exc_class():
            node_cancel_event.set()
            raise
        except Exception as exc:
            attempt = (
                exc.attempts
                if isinstance(exc, RetryExhaustedError) and exc.attempts is not None
                else call.attempt
            )
            _helpers.attach_streamlet_note(
                exc,
                node_name=spec.name,
                node_path=rendered_path,
                attempt=attempt,
                run_id=self.run_id,
            )
            raise


# --- Internal Validation, Dispatch, and Call-Arity Helpers ---


def _ensure_protocol(obj: Any, proto: type[Any], label: str) -> Any:
    if not isinstance(obj, proto):
        raise TypeError(f"{label} must implement {proto.__name__}")
    return obj


def _normalize_executors(
    executors: Sequence[NodeExecutor],
) -> tuple[NodeExecutor, ...]:
    normalized: list[NodeExecutor] = []
    for executor in executors:
        _ensure_protocol(executor, NodeExecutor, "executor")
        raw_tags = executor.tags
        if not isinstance(raw_tags, (frozenset, set)):
            raise TypeError(
                "executor.tags must be a frozenset[str] or set[str], "
                f"got {type(raw_tags).__name__}"
            )
        if not _helpers.normalize_tags(raw_tags):
            raise ValueError("Registered executor needs >= 1 tag; use default_executor")
        normalized.append(executor)
    return tuple(normalized)


async def _invoke_middleware(
    middleware: Middleware,
    call_next: NextCall,
    call: NodeCall,
) -> Any:
    return await middleware(call, call_next)


def _build_call_args(
    spec: NodeSpec, ctx: EvalContext
) -> tuple[tuple[Any, ...], Mapping[str, Any]]:
    arity = spec.call_arity
    if ctx.is_entry:
        if ctx.allow_ignoring_entry_args and not arity.has_any_params:
            return (), EMPTY_MAPPING
        return ctx.entry_args, ctx.entry_kwargs
    if arity.required_kwonly is not None:
        raise FlowDefinitionError(
            f"Node {spec.name!r} is missing required keyword-only argument "
            f"{arity.required_kwonly!r}; provide a default or pass data via ctx.state",
            node_name=spec.name,
        )
    if ctx.pipe is NO_PIPE:
        if arity.min_pos > 0:
            raise FlowDefinitionError(
                f"Node {spec.name!r} requires {arity.min_pos} arg(s), but has no "
                "upstream output; share cross-step data via ctx.state",
                node_name=spec.name,
            )
        return (), EMPTY_MAPPING
    if arity.max_pos == 0:
        return (), EMPTY_MAPPING
    if isinstance(ctx.pipe, _ParallelOutput):
        vals = ctx.pipe.values
        if arity.min_pos == len(vals) or arity.only_star_args:
            return vals, EMPTY_MAPPING
        if arity.accepts(1):
            return (vals,), EMPTY_MAPPING
        raise FlowDefinitionError(
            f"Node {spec.name!r} cannot accept parallel({len(vals)}): requires "
            f"{arity.min_pos} positional arg(s) (expected {len(vals)} to unpack, "
            "or 1 to receive the tuple)",
            node_name=spec.name,
        )
    if arity.accepts(1):
        return (ctx.pipe,), EMPTY_MAPPING
    raise FlowDefinitionError(
        f"Node {spec.name!r} requires {arity.min_pos} positional arg(s), "
        "but upstream produces a single value; pass extra data via ctx.state",
        node_name=spec.name,
    )


def _match_executor_rank(
    node_tags: frozenset[str], exec_tags: frozenset[str] | set[str]
) -> tuple[int, int] | None:
    if "*" not in exec_tags:
        if node_tags <= exec_tags:
            return (0, len(exec_tags) - len(node_tags))
        return None
    required = exec_tags - {"*"}
    if required <= node_tags:
        return (1, -len(required))
    return None


__all__ = ["LocalRunner"]
