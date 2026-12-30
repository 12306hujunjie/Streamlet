"""Layer 7b: Pure-DIP default AnyIO LocalRunner and per-run session engine.

Execution flows through three explicit layers:

1. :class:`~streamlet.runtime.Runtime` — composition root holding the active
   :class:`~streamlet.runners.FlowRunner`, assembling default middlewares, and
   caching compiled flows via ``_WeakFlowCache``.
2. :class:`LocalRunner` — pure-DIP runner depending only on protocols
   (:class:`~streamlet.executors.NodeExecutor` and
   :class:`~streamlet.plugins.Middleware`) with zero imports of concrete
   middlewares.
3. ``_LocalRunSession`` — implements :class:`~streamlet.nodes.RunSession`
   (5 methods + 1 property), owning weak-ref ``error_origins`` attribution and
   dynamic subflow compilation while composite nodes evaluate themselves
   directly.
"""

from __future__ import annotations

import functools
import hashlib
import uuid
import weakref
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, TypeAlias

import anyio

from streamlet import _concurrency, _helpers, _node_path, nodes
from streamlet._context import NO_PIPE, NextCall, NodeCall
from streamlet._helpers import EMPTY_MAPPING
from streamlet._results import ErrorRecord, _error_record_from_exception
from streamlet.compiler import CompiledFlow, PipeMode, compile_flow
from streamlet.exceptions import FlowDefinitionError, RetryExhaustedError
from streamlet.executors import LocalExecutor, NodeExecutor
from streamlet.nodes import AnyNode, EvalContext, Flow, SavedOutputs
from streamlet.plugins.protocols import Middleware
from streamlet.spec import CAUGHT_ERROR, NodePath, NodeSpec

_MAX_SUBFLOW_DEPTH: Final[int] = 64
_ErrorOriginRef: TypeAlias = "weakref.ref[BaseException] | BaseException"
_ErrorOriginEntry: TypeAlias = "tuple[_ErrorOriginRef, tuple[str | None, str]]"


# --- Public Local Runner ---


@dataclass(frozen=True, slots=True)
class LocalRunner:
    """Default :class:`~streamlet.runners.FlowRunner` executing flows via ``anyio``.

    Follows strict Dependency Inversion: imports no concrete middleware classes.
    Default middlewares are assembled and injected by
    :class:`~streamlet.runtime.Runtime`; direct ``LocalRunner()`` instantiation
    runs with ``middlewares=()`` unless provided explicitly.
    """

    default_executor: NodeExecutor = field(default_factory=LocalExecutor)
    executors: tuple[NodeExecutor, ...] = ()
    middlewares: tuple[Middleware, ...] = ()
    resources: Mapping[str, Any] = EMPTY_MAPPING
    concurrency: int | None = None
    strict_tags: bool = False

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
        session = _LocalRunSession(
            run_id=run_id or uuid.uuid4().hex,
            flow_name=flow_name or nodes.default_flow_name(compiled.root),
            compiled=compiled,
            structure_hash=compiled.structure_hash,
            metadata=_helpers.freeze_mapping(metadata),
            resources=self.resources,
            concurrency=self.concurrency,
            middleware_chain=self._build_chain(limiter),
        )
        root_ctx = EvalContext(
            node_path=(),
            scope_path_stack=((),),
            entry_args=tuple(args),
            entry_kwargs=_helpers.freeze_mapping(kwargs, recursive=False),
            is_entry=True,
        )
        with (
            _concurrency._prevent_concurrency_reentry(id(self), self.concurrency),
            _concurrency._reset_cancel_scopes(),
        ):
            return await session.eval_root(compiled.root, root_ctx)

    def _select_executor(self, spec: NodeSpec) -> NodeExecutor:
        if not spec.tags:
            return self.default_executor
        best_executor: NodeExecutor | None = None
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


# --- Local Run Session (Implements nodes.RunSession) ---


@dataclass(slots=True)
class _LocalRunSession:
    """Per-run execution session implementing :class:`~streamlet.nodes.RunSession`."""

    run_id: str
    flow_name: str
    compiled: CompiledFlow
    structure_hash: str
    metadata: Mapping[str, Any]
    resources: Mapping[str, Any]
    concurrency: int | None
    middleware_chain: NextCall
    subflow_depth: int = 0
    error_origins: dict[int, _ErrorOriginEntry] = field(default_factory=dict)

    async def eval_root(self, root: AnyNode, root_ctx: EvalContext) -> Any:
        """Evaluate ``root`` and release tracked error origins on exit."""
        try:
            return _no_pipe_to_none(await root._eval(self, root_ctx, {}))
        finally:
            self.error_origins.clear()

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
            timeout_seconds=spec.timeout_seconds,
            retry=spec.retry,
            metadata=self.metadata,
            resources=self.resources,
            structure_hash=self.structure_hash,
            cancel_event=node_cancel_event,
        )
        try:
            raw = await self.middleware_chain(call)
        except anyio.get_cancelled_exc_class():
            node_cancel_event.set()
            raise
        except Exception as exc:
            self._record_error_origin(exc, spec.name, rendered_path)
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
        compiled_subflow = compile_flow(subflow)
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
            scope_path_stack=(subflow_path,),
            is_entry=True,
        )
        raw = await compiled_subflow.root._eval(subflow_session, subflow_ctx, {})
        return _no_pipe_to_none(raw)

    def capture_error(self, exc: BaseException) -> ErrorRecord:
        return _error_record_from_exception(
            ErrorRecord,
            exc,
            retryable=None,
            seen=frozenset(),
            origin_lookup=self._lookup_error_origin,
        )

    def release_error(self, exc: BaseException) -> None:
        self._clear_error_origin(exc)

    def resolve_ref(
        self,
        value: Any,
        site: NodePath,
        ctx: EvalContext,
        saved: SavedOutputs,
    ) -> Any:
        if value is CAUGHT_ERROR:
            return ctx.active_error
        if isinstance(value, nodes.OutputRef):
            ref = self.compiled.resolved_refs[site]
            output_key = (*ctx.scope_path_stack[ref.scope_depth], *ref.relative_path)
            return saved[output_key]
        return value

    def save_output(
        self,
        static_path: NodePath,
        runtime_path: NodePath,
        value: Any,
        saved: SavedOutputs,
    ) -> None:
        if static_path in self.compiled.saved_output_paths:
            saved[runtime_path] = value

    def _store_error_origin(
        self,
        exc: BaseException,
        origin: tuple[str | None, str],
    ) -> None:
        key = id(exc)
        existing = self.error_origins.get(key)
        if existing is not None and _error_origin_matches(existing, exc):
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
        node_path: str,
    ) -> None:
        origin = (node_name, node_path)
        self._store_error_origin(exc, origin)
        if isinstance(exc, RetryExhaustedError) and exc.last_exception is not None:
            self._record_error_origin(exc.last_exception, node_name, node_path)
        if _helpers.exception_group_children(exc) is not None:
            for leaf in _helpers.flatten_exception_group(exc):
                self._store_error_origin(leaf, origin)

    def _lookup_error_origin(self, exc: BaseException) -> tuple[str | None, str] | None:
        entry = self.error_origins.get(id(exc))
        if entry is not None and _error_origin_matches(entry, exc):
            return entry[1]
        return None

    def _clear_error_origin(self, exc: BaseException) -> None:
        for item in _iter_exception_chain(exc):
            key = id(item)
            entry = self.error_origins.get(key)
            if entry is not None and _error_origin_matches(entry, item):
                self.error_origins.pop(key, None)


# --- Internal Validation, Execution, and Attribution Helpers ---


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


def _build_call_args(
    leaf_static: NodePath, ctx: EvalContext, compiled: CompiledFlow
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
    if ctx.pipe is NO_PIPE:
        return ctx.bound_args, ctx.bound_kwargs
    if ctx.repeat_loop_path is not None:
        mode = compiled.loop_repeat_modes[(ctx.repeat_loop_path, leaf_static)]
    else:
        mode = compiled.pipe_modes[leaf_static]
    if mode is PipeMode.SINGLE:
        return (*ctx.bound_args, ctx.pipe), ctx.bound_kwargs
    if mode is PipeMode.UNPACK_PARALLEL:
        return (*ctx.bound_args, *ctx.pipe), ctx.bound_kwargs
    return ctx.bound_args, ctx.bound_kwargs


def _derive_subflow_hash(parent_hash: str, subflow_hash: str) -> str:
    payload = f"{parent_hash}\x1f{subflow_hash}".encode()
    return hashlib.sha256(payload).hexdigest()


def _error_origin_matches(entry: _ErrorOriginEntry, exc: BaseException) -> bool:
    holder = entry[0]
    return holder() is exc if isinstance(holder, weakref.ref) else holder is exc


def _no_pipe_to_none(value: Any) -> Any:
    return None if value is NO_PIPE else value


__all__ = ["LocalRunner"]
