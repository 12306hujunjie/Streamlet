"""Layer 7b: Pure-DIP default AnyIO LocalRunner and per-run session engine.

Execution flows through three explicit layers:

1. :class:`~streamlet.runtime.Runtime` — composition root holding the active
   :class:`~streamlet.runners.FlowRunner`, assembling default middlewares,
   :class:`~streamlet.storage.MemoryStore`, and
   :class:`~streamlet.serializers.CloudPickleSerializer`, and caching compiled
   flows via ``_WeakFlowCache``.
2. :class:`LocalRunner` — pure-DIP runner depending only on protocols
   (:class:`~streamlet.executors.NodeExecutor`,
   :class:`~streamlet.plugins.Middleware`,
   :class:`~streamlet.storage.StateStore`, and
   :class:`~streamlet.serializers.Serializer`) with zero imports of concrete
   middlewares, storage backends, or serializers.
3. ``_LocalRunSession`` — implements :class:`~streamlet._session.RunSession`
   (1 method + 1 property), executing leaf nodes through the middleware chain
   and compiling dynamic subflows while composite nodes evaluate themselves
   directly.
"""

from __future__ import annotations

import functools
import hashlib
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, cast

import anyio

from streamlet import _concurrency, _helpers, _node_path, _session, nodes
from streamlet._context import (
    NO_PIPE,
    NextCall,
    NodeCall,
    RunState,
    _reset_attempt_tracker,
)
from streamlet._helpers import EMPTY_MAPPING
from streamlet._session import EvalContext
from streamlet.compiler import CompiledFlow, PipeMode, compile_flow
from streamlet.exceptions import FlowDefinitionError, RetryExhaustedError
from streamlet.executors import LocalExecutor, NodeExecutor
from streamlet.nodes import Flow
from streamlet.plugins.protocol import Middleware
from streamlet.serializers.protocol import Serializer
from streamlet.spec import NodePath, NodeSpec
from streamlet.storage.protocol import StateStore

_MAX_SUBFLOW_DEPTH: Final[int] = 64


# --- Public Local Runner ---


@dataclass(frozen=True, slots=True)
class LocalRunner:
    """Default :class:`~streamlet.runners.FlowRunner` executing flows via ``anyio``.

    Follows strict Dependency Inversion: imports no concrete middleware classes,
    storage implementations, or serializers. Default middlewares,
    :class:`~streamlet.storage.MemoryStore`, and
    :class:`~streamlet.serializers.CloudPickleSerializer` are assembled and
    injected by :class:`~streamlet.runtime.Runtime`; direct ``LocalRunner()``
    instantiation runs with ``middlewares=()``, ``store=None``, and
    ``serializer=None`` unless provided explicitly.
    """

    default_executor: NodeExecutor = field(default_factory=LocalExecutor)
    executors: tuple[NodeExecutor, ...] = ()
    middlewares: tuple[Middleware, ...] = ()
    resources: Mapping[str, Any] = EMPTY_MAPPING
    concurrency: int | None = None
    strict_tags: bool = False
    store: StateStore | None = None
    serializer: Serializer | None = None

    def __post_init__(self) -> None:
        _ensure_protocol(self.default_executor, NodeExecutor, "default_executor")
        normalized_executors = _normalize_executors(self.executors)
        normalized_middlewares = tuple(
            _ensure_protocol(mw, Middleware, "middleware") for mw in self.middlewares
        )
        normalized_resources = _helpers.freeze_mapping(self.resources, recursive=False)
        validated_concurrency = (
            _helpers.validate_positive_int("concurrency", self.concurrency)
            if self.concurrency is not None
            else None
        )
        if self.store is not None:
            _ensure_protocol(self.store, StateStore, "store")
        if self.serializer is not None:
            _ensure_protocol(self.serializer, Serializer, "serializer")
        object.__setattr__(self, "executors", normalized_executors)
        object.__setattr__(self, "middlewares", normalized_middlewares)
        object.__setattr__(self, "resources", normalized_resources)
        object.__setattr__(self, "concurrency", validated_concurrency)
        object.__setattr__(
            self, "strict_tags", _helpers.validate_bool("strict_tags", self.strict_tags)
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
    ) -> Any:
        """Execute ``compiled`` asynchronously and return its final value."""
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
            flow_name=flow_name or nodes.default_flow_name(compiled.root),
            compiled=compiled,
            structure_hash=compiled.structure_hash,
            metadata=_helpers.freeze_mapping(metadata),
            resources=self.resources,
            concurrency=self.concurrency,
            middleware_chain=self._build_chain(limiter),
            run_state=run_state,
        )
        root_ctx = EvalContext(
            node_path=(),
            root_prefix_len=0,
            entry_args=tuple(args),
            entry_kwargs=_helpers.freeze_mapping(kwargs, recursive=False),
            is_entry=True,
        )
        with (
            _concurrency._prevent_concurrency_reentry(id(self), self.concurrency),
            _concurrency._reset_cancel_scopes(),
            _reset_attempt_tracker(),
        ):
            return await session.eval_root(compiled.root, root_ctx)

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
            if limiter is None:
                return await _execute_with_cancel(executor, call)
            await _concurrency._check_not_cancelled(call)
            async with limiter:
                return await _execute_with_cancel(executor, call)

        if not self.middlewares:
            return _dispatch_to_executor
        return functools.reduce(
            lambda next_call, mw: functools.partial(_invoke_middleware, mw, next_call),
            reversed(self.middlewares),
            _dispatch_to_executor,
        )


# --- Local Run Session (Implements _session.RunSession) ---


@dataclass(slots=True)
class _LocalRunSession:
    """Per-run execution session implementing ``_session.RunSession``."""

    run_id: str
    flow_name: str
    compiled: CompiledFlow
    structure_hash: str
    metadata: Mapping[str, Any]
    resources: Mapping[str, Any]
    concurrency: int | None
    middleware_chain: NextCall
    run_state: RunState | None = None
    subflow_depth: int = 0

    async def eval_root(self, root: Flow[Any], root_ctx: EvalContext) -> Any:
        """Evaluate ``root`` and normalize ``NO_PIPE`` to ``None``."""
        return _session.no_pipe_to_none(await root._eval(self, root_ctx))

    async def run_leaf(
        self,
        spec: NodeSpec,
        node_path: NodePath,
        leaf_static: NodePath,
        ctx: EvalContext,
    ) -> Any:
        rendered_path = _node_path.format_node_path(node_path)
        args, kwargs = _build_call_args(leaf_static, ctx, self.compiled)
        node_cancel_event = _concurrency._ScopedCancelEvent(
            scopes=_concurrency._ACTIVE_CANCEL_SCOPES.get(),
        )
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
            resources=self.resources,
            structure_hash=self.structure_hash,
            cancel_event=node_cancel_event,
            state=self.run_state,
        )
        try:
            raw = await self.middleware_chain(call)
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
        finally:
            node_cancel_event.mark_finished()
        if isinstance(raw, Flow):
            return await self._run_subflow(node_path, raw)
        return raw

    async def _run_subflow(self, node_path: NodePath, subflow: Flow[Any]) -> Any:
        if self.subflow_depth >= _MAX_SUBFLOW_DEPTH:
            raise RecursionError(
                f"Dynamic subflow exceeded depth ({_MAX_SUBFLOW_DEPTH})"
            )
        compiled_subflow = _compile_subflow(subflow)
        subflow_path = (*node_path, _node_path.PATH_SUBFLOW)
        subflow_session = replace(
            self,
            compiled=compiled_subflow,
            structure_hash=_derive_subflow_hash(
                self.structure_hash, compiled_subflow.structure_hash
            ),
            subflow_depth=self.subflow_depth + 1,
        )
        subflow_ctx = EvalContext(
            node_path=subflow_path,
            root_prefix_len=len(subflow_path),
            is_entry=True,
        )
        raw = await compiled_subflow.root._eval(subflow_session, subflow_ctx)
        return _session.no_pipe_to_none(raw)


# --- Internal Validation, Execution, and Call Helpers ---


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


async def _execute_with_cancel(executor: NodeExecutor, call: NodeCall) -> Any:
    active_scopes = _concurrency._ACTIVE_CANCEL_SCOPES.get()
    existing = call.cancel_event
    if (
        isinstance(existing, _concurrency._ScopedCancelEvent)
        and existing.is_attempt_scoped
        and existing.tracks_all_scopes(active_scopes)
    ):
        await _concurrency._check_not_cancelled(call, existing)
        try:
            return await executor.execute(call)
        except anyio.get_cancelled_exc_class():
            existing.set()
            raise

    cancel_event = _concurrency._ScopedCancelEvent(
        scopes=active_scopes,
        parent=existing,
        is_attempt_scoped=True,
    )
    await _concurrency._check_not_cancelled(call, cancel_event)
    effective_call = replace(call, cancel_event=cancel_event)
    try:
        return await executor.execute(effective_call)
    except anyio.get_cancelled_exc_class():
        cancel_event.set()
        raise
    finally:
        cancel_event.mark_finished()


async def _invoke_middleware(
    middleware: Middleware,
    call_next: NextCall,
    call: NodeCall,
) -> Any:
    return await middleware(call, call_next)


def _build_call_args(
    leaf_static: NodePath, ctx: EvalContext, compiled: CompiledFlow
) -> tuple[tuple[Any, ...], Mapping[str, Any]]:
    if ctx.is_entry:
        if compiled.pipe_modes.get(leaf_static) is PipeMode.DISCARD:
            return (), EMPTY_MAPPING
        return ctx.entry_args, ctx.entry_kwargs
    if ctx.pipe is NO_PIPE:
        return (), EMPTY_MAPPING
    if ctx.repeat_loop_path is not None:
        mode = compiled.loop_repeat_modes[(ctx.repeat_loop_path, leaf_static)]
    else:
        mode = compiled.pipe_modes[leaf_static]
    if mode is PipeMode.SINGLE:
        return (ctx.pipe,), EMPTY_MAPPING
    if mode is PipeMode.UNPACK_PARALLEL:
        return tuple(ctx.pipe), EMPTY_MAPPING
    return (), EMPTY_MAPPING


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


def _compile_subflow(subflow: Flow[Any]) -> CompiledFlow:
    try:
        compile_hook = _session.get_compile_hook()
    except RuntimeError:
        return compile_flow(subflow)
    return cast(CompiledFlow, compile_hook(subflow))


def _derive_subflow_hash(parent_hash: str, subflow_hash: str) -> str:
    payload = f"{parent_hash}\x1f{subflow_hash}".encode()
    return hashlib.sha256(payload).hexdigest()


__all__ = ["LocalRunner"]
