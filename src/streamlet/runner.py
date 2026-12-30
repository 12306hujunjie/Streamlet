"""Layer 7: Default AnyIO local runner, local executor, and run-session engine.

Execution flows through three explicit layers:

1. :class:`~streamlet.runtime.Runtime` — immutable facade holding the active
   runner, compiling and caching flows via ``_WeakFlowCache``.
2. :class:`LocalRunner` — builds the middleware chain, selects tag-matched
   :class:`~streamlet.plugins.NodeExecutor` instances, and spawns one
   ``_LocalRunSession`` per run.
3. ``_LocalRunSession`` — implements :class:`~streamlet.nodes.RunSession`
   (6 methods + 1 property), owning ``flow_timeout`` cancellation, weak-ref
   ``error_origins`` attribution, dynamic subflow compilation, and extension
   handler execution while composite nodes evaluate themselves directly.
"""

from __future__ import annotations

import functools
import hashlib
import time
import uuid
import weakref
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, TypeAlias

import anyio
import anyio.lowlevel

from streamlet import _concurrency, _helpers, _node_path, nodes, plugins
from streamlet._context import NO_PIPE
from streamlet._helpers import EMPTY_MAPPING
from streamlet._results import ErrorRecord, _error_record_from_exception
from streamlet.compiler import CompiledFlow, PipeMode, compile_flow
from streamlet.exceptions import (
    FlowDefinitionError,
    FlowTimeoutError,
    RetryExhaustedError,
)
from streamlet.nodes import AnyNode, EvalContext, Extension, Flow, SavedOutputs
from streamlet.plugins import (
    LoggingMiddleware as LoggingMiddleware,
)
from streamlet.plugins import (
    PydanticValidationMiddleware,
)
from streamlet.plugins import (
    RetryMiddleware as RetryMiddleware,
)
from streamlet.plugins import (
    TimeoutMiddleware as TimeoutMiddleware,
)
from streamlet.spec import CAUGHT_ERROR, NodePath, NodeSpec

_MAX_SUBFLOW_DEPTH: Final[int] = 64
_ErrorOriginRef: TypeAlias = "weakref.ref[BaseException] | BaseException"
_ErrorOriginEntry: TypeAlias = "tuple[_ErrorOriginRef, tuple[str | None, str]]"


# --- Default Middleware Stack ---


def default_middlewares(
    before_retry: Sequence[plugins.Middleware] = (),
    per_attempt: Sequence[plugins.Middleware] = (),
    *,
    validate: bool = True,
) -> tuple[plugins.Middleware, ...]:
    """Build the default explicit layered middleware stack in outer-to-inner order.

    Default order:
    ``(*before_retry, RetryMiddleware(), *per_attempt,
    [PydanticValidationMiddleware()], TimeoutMiddleware())``.
    """
    stack: list[plugins.Middleware] = [*before_retry, RetryMiddleware(), *per_attempt]
    if _helpers.validate_bool("validate", validate):
        stack.append(PydanticValidationMiddleware())
    stack.append(TimeoutMiddleware())
    return tuple(stack)


def _toggle_validation_middleware(
    current: tuple[plugins.Middleware, ...], validate: bool
) -> tuple[plugins.Middleware, ...]:
    if not _helpers.validate_bool("validate", validate):
        return tuple(
            mw for mw in current if not isinstance(mw, PydanticValidationMiddleware)
        )
    if any(isinstance(mw, PydanticValidationMiddleware) for mw in current):
        return current
    items = list(current)
    timeout_indices = [
        idx for idx, mw in enumerate(items) if isinstance(mw, TimeoutMiddleware)
    ]
    if timeout_indices:
        items.insert(timeout_indices[0], PydanticValidationMiddleware())
        return tuple(items)
    items.append(PydanticValidationMiddleware())
    return tuple(items)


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
        normalized_resources = _helpers.freeze_mapping(self.resources, recursive=False)
        normalized_extensions = _normalize_extensions(self.extensions)
        validated_concurrency = (
            _helpers.validate_positive_int("concurrency", self.concurrency)
            if self.concurrency is not None
            else None
        )
        object.__setattr__(self, "executors", normalized_executors)
        object.__setattr__(self, "middlewares", normalized_middlewares)
        object.__setattr__(self, "resources", normalized_resources)
        object.__setattr__(self, "extensions", normalized_extensions)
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
        flow_timeout: float | None = None,
    ) -> Any:
        """Execute ``compiled`` asynchronously and return its final value."""
        if flow_timeout is not None:
            flow_timeout = _helpers.validate_positive_finite(
                "flow_timeout", flow_timeout
            )
        _check_extensions(compiled, self.extensions)
        limiter = (
            anyio.CapacityLimiter(self.concurrency)
            if self.concurrency is not None
            else None
        )
        flow_deadline = (
            time.monotonic() + flow_timeout if flow_timeout is not None else None
        )
        session = _LocalRunSession(
            run_id=run_id or uuid.uuid4().hex,
            flow_name=flow_name or nodes.default_flow_name(compiled.root),
            compiled=compiled,
            structure_hash=compiled.structure_hash,
            metadata=_helpers.freeze_mapping(metadata),
            resources=self.resources,
            extensions=self.extensions,
            concurrency=self.concurrency,
            flow_deadline_mono=flow_deadline,
            flow_timeout_seconds=flow_timeout,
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
                f"No executor matches {sorted(spec.tags)!r} for node {spec.name!r} "
                "(strict_tags=True); register a matching NodeExecutor or set "
                "strict_tags=False",
                node_name=spec.name,
            )
        return self.default_executor

    def _build_chain(self, limiter: anyio.CapacityLimiter | None) -> plugins.NextCall:
        async def _dispatch_to_executor(call: plugins.NodeCall) -> Any:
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


class LocalExecutor:
    """Default in-process :class:`~streamlet.plugins.NodeExecutor` backed by anyio."""

    def __init__(self, tags: Iterable[str] | str | None = None) -> None:
        self._tags = _helpers.normalize_tags(tags)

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
    extensions: Mapping[str, plugins.ExtensionHandler]
    concurrency: int | None
    flow_deadline_mono: float | None
    flow_timeout_seconds: float | None
    middleware_chain: plugins.NextCall
    subflow_depth: int = 0
    error_origins: dict[int, _ErrorOriginEntry] = field(default_factory=dict)

    async def eval_root(self, root: AnyNode, root_ctx: EvalContext) -> Any:
        """Evaluate ``root``, owning the outer ``flow_timeout`` scope."""
        try:
            return await self._eval_root_inner(root, root_ctx)
        finally:
            self.error_origins.clear()

    async def _eval_root_inner(self, root: AnyNode, root_ctx: EvalContext) -> Any:
        flow_timeout = self.flow_timeout_seconds
        if flow_timeout is None:
            return _no_pipe_to_none(await root._eval(self, root_ctx, {}))
        tracker = _concurrency._FlowTimeoutTracker()
        raw: Any = NO_PIPE
        try:
            with (
                anyio.CancelScope(
                    deadline=anyio.current_time() + flow_timeout
                ) as scope,
                _concurrency._with_cancel_scope(scope),
            ):
                tracker.scope = scope
                with _concurrency._with_flow_timeout_tracker(tracker):
                    raw = await root._eval(self, root_ctx, {})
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
                node_path=tracker.timed_out_path,
            )
        return _no_pipe_to_none(raw)

    async def run_leaf(
        self,
        spec: NodeSpec,
        node_path: NodePath,
        leaf_static: NodePath,
        ctx: EvalContext,
    ) -> Any:
        rendered_path = _node_path.format_node_path(node_path)
        args, kwargs = _build_call_args(leaf_static, ctx, self.compiled)
        effective_timeout = _concurrency.cap_timeout_to_flow_deadline(
            spec.timeout_seconds,
            flow_deadline_mono=self.flow_deadline_mono,
            flow_timeout_seconds=self.flow_timeout_seconds,
            run_id=self.run_id,
            node_name=spec.name,
            detail=f"before {rendered_path!r}",
            node_path=rendered_path,
        )
        node_cancel_event = _concurrency._ScopedCancelEvent(
            scopes=_concurrency._ACTIVE_CANCEL_SCOPES.get(),
            deadline_mono=self.flow_deadline_mono,
        )
        call = plugins.NodeCall(
            run_id=self.run_id,
            flow_name=self.flow_name,
            node_path=rendered_path,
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
                node_path=rendered_path,
                attempt=attempt,
                run_id=self.run_id,
            )
            raise
        finally:
            _record_flow_timeout_node(spec.name, rendered_path)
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
        _check_extensions(compiled_subflow, self.extensions)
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

    async def run_extension(
        self, node: Extension, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        handler = self.extensions.get(node.kind)
        if handler is None:
            raise FlowDefinitionError(
                f"No ExtensionHandler registered for kind={node.kind!r}"
            )
        segment = _node_path.extension_segment(node.kind, node.name)
        ext_path = (*ctx.node_path, segment)
        rendered_path = _node_path.format_node_path(ext_path)
        ext_static = ctx.local_static_path(ext_path)
        child_counts: dict[int, int] = {}
        child_errors: list[BaseException] = []

        async def _eval_child(index: int, pipe_override: Any = NO_PIPE) -> Any:
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or not (0 <= index < len(node.children))
            ):
                raise IndexError(
                    f"Extension {node.kind}:{node.name!r} child index {index!r} "
                    "out of range"
                )
            count = child_counts.get(index, 0) + 1
            child_counts[index] = count
            child_segment = _node_path.extension_child_segment(index, count)
            child_ctx = _extension_child_context(
                node, ctx, segment, child_segment, pipe_override
            )
            try:
                child_result = await node.children[index]._eval(
                    self, child_ctx, _clone_outputs(saved)
                )
            except Exception as child_exc:
                child_errors.append(child_exc)
                raise
            return _no_pipe_to_none(child_result)

        flow_deadline = self.flow_deadline_mono
        cancel_event = _concurrency._ScopedCancelEvent(
            scopes=_concurrency._ACTIVE_CANCEL_SCOPES.get(),
            deadline_mono=flow_deadline,
            is_attempt_scoped=True,
        )
        ext_context = plugins.ExtensionContext(
            node=node,
            node_path=rendered_path,
            run_id=self.run_id,
            flow_name=self.flow_name,
            pipe=_no_pipe_to_none(ctx.pipe),
            has_pipe=ctx.pipe is not NO_PIPE,
            entry_args=ctx.entry_args,
            entry_kwargs=ctx.entry_kwargs,
            metadata=self.metadata,
            resources=self.resources,
            eval_child=_eval_child,
            structure_hash=self.structure_hash,
            active_error=ctx.active_error,
            _remaining_timeout=functools.partial(
                _extension_remaining_timeout, flow_deadline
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
                node_path=rendered_path,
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
        self.save_output(ext_static, ext_path, result, saved)
        return NO_PIPE if node.pipe_out == "empty" else result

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
        node_path: str,
        *,
        overwrite: bool = False,
    ) -> None:
        origin = (node_name, node_path)
        self._store_error_origin(exc, origin, overwrite=overwrite)
        if isinstance(exc, RetryExhaustedError) and exc.last_exception is not None:
            self._record_error_origin(
                exc.last_exception, node_name, node_path, overwrite=overwrite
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


# --- Internal Validation, Execution, and Attribution Helpers ---


def _check_extensions(
    compiled: CompiledFlow, extensions: Mapping[str, plugins.ExtensionHandler]
) -> None:
    missing = sorted(
        kind for kind in compiled.extension_kinds if kind not in extensions
    )
    if missing:
        raise FlowDefinitionError(f"Missing ExtensionHandler for kind(s): {missing!r}")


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
        if not _helpers.normalize_tags(raw_tags):
            raise ValueError("Registered executor needs >= 1 tag; use default_executor")
        normalized.append(executor)
    return tuple(normalized)


def _normalize_extensions(
    extensions: Mapping[str, plugins.ExtensionHandler] | None,
) -> Mapping[str, plugins.ExtensionHandler]:
    frozen = _helpers.freeze_mapping(extensions, recursive=False)
    if not frozen:
        return EMPTY_MAPPING
    validated: dict[str, plugins.ExtensionHandler] = {}
    for kind, handler in frozen.items():
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("Extension kind must be a non-empty string")
        validated[kind] = _ensure_protocol(handler, plugins.ExtensionHandler, "handler")
    return _helpers.freeze_mapping(validated, recursive=False)


async def _execute_with_cancel(
    executor: plugins.NodeExecutor, call: plugins.NodeCall
) -> Any:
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
        parent=existing,
        scopes=active_scopes,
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
    middleware: plugins.Middleware,
    call_next: plugins.NextCall,
    call: plugins.NodeCall,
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
    node_name: str | None, node_path: str | None = None
) -> None:
    tracker = _concurrency._FLOW_TIMEOUT_TRACKER.get()
    if (
        tracker is not None
        and tracker.scope is not None
        and tracker.scope.cancel_called
    ):
        tracker.record_node(node_name, node_path)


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


def _extension_remaining_timeout(flow_deadline: float | None) -> float | None:
    if flow_deadline is None:
        return None
    return max(0.0, flow_deadline - time.monotonic())


def _extension_child_context(
    node: Extension,
    parent_ctx: EvalContext,
    segment: str,
    child_segment: str,
    pipe_override: Any,
) -> EvalContext:
    child_path = (*parent_ctx.node_path, segment, child_segment)
    child_scopes = (*parent_ctx.scope_path_stack, child_path)
    has_override = pipe_override is not NO_PIPE
    if node.child_pipe == "empty":
        if has_override:
            raise FlowDefinitionError(
                f"Extension {node.kind}:{node.name!r} has child_pipe='empty' and "
                "cannot pass pipe_override to eval_child()"
            )
        return EvalContext(
            node_path=child_path,
            scope_path_stack=child_scopes,
            active_error=parent_ctx.active_error,
        )
    if node.child_pipe == "single":
        pipe_value = pipe_override if has_override else parent_ctx.pipe
        if pipe_value is NO_PIPE:
            raise FlowDefinitionError(
                f"Extension {node.kind}:{node.name!r} has child_pipe='single' "
                "and requires an upstream pipe or explicit pipe_override in "
                "eval_child()"
            )
        return EvalContext(
            node_path=child_path,
            scope_path_stack=child_scopes,
            active_error=parent_ctx.active_error,
            pipe=pipe_value,
        )
    if not has_override:
        return replace(parent_ctx, node_path=child_path, scope_path_stack=child_scopes)
    if parent_ctx.is_entry:
        return EvalContext(
            node_path=child_path,
            scope_path_stack=child_scopes,
            active_error=parent_ctx.active_error,
            entry_args=(pipe_override,),
            entry_kwargs=parent_ctx.entry_kwargs,
            is_entry=True,
        )
    return EvalContext(
        node_path=child_path,
        scope_path_stack=child_scopes,
        active_error=parent_ctx.active_error,
        pipe=pipe_override,
        repeat_loop_path=parent_ctx.repeat_loop_path,
        pipe_overridden=True,
    )


def _derive_subflow_hash(parent_hash: str, subflow_hash: str) -> str:
    payload = f"{parent_hash}\x1f{subflow_hash}".encode()
    return hashlib.sha256(payload).hexdigest()


def _clone_outputs(saved_outputs: SavedOutputs) -> SavedOutputs:
    return dict(saved_outputs) if saved_outputs else {}


def _error_origin_matches(entry: _ErrorOriginEntry, exc: BaseException) -> bool:
    holder = entry[0]
    return holder() is exc if isinstance(holder, weakref.ref) else holder is exc


def _no_pipe_to_none(value: Any) -> Any:
    return None if value is NO_PIPE else value


__all__ = [
    "LocalExecutor",
    "LocalRunner",
    "LoggingMiddleware",
    "RetryMiddleware",
    "TimeoutMiddleware",
    "default_middlewares",
]
