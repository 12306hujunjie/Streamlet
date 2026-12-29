"""Layer 7: Default AnyIO local runner, local executor, and built-in middlewares."""

from __future__ import annotations

import functools
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import anyio

from streamlet import _concurrency, _evaluator, _helpers, plugins, steps
from streamlet._helpers import EMPTY_MAPPING
from streamlet._middlewares import (
    LoggingMiddleware,
    RetryMiddleware,
    TimeoutMiddleware,
    default_middlewares,
)
from streamlet.compiler import CompiledFlow
from streamlet.exceptions import FlowDefinitionError
from streamlet.steps import NodeSpec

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
        _evaluator.check_extensions(compiled, self.extensions)
        limiter = (
            anyio.CapacityLimiter(self.concurrency)
            if self.concurrency is not None
            else None
        )
        flow_deadline = (
            time.monotonic() + flow_timeout if flow_timeout is not None else None
        )
        session = _evaluator._RunSession(
            run_id=run_id or uuid.uuid4().hex,
            flow_name=flow_name or steps.default_flow_name(compiled.step),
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
        root_ctx = _evaluator._EvalContext(
            step_path=(),
            scope_path_stack=((),),
            entry_args=tuple(args),
            entry_kwargs=_helpers.freeze_mapping(kwargs, recursive=False),
            is_entry=True,
        )
        with (
            _concurrency._prevent_concurrency_reentry(id(self), self.concurrency),
            _concurrency._reset_cancel_scopes(),
        ):
            return await session.eval_root(compiled.step, root_ctx)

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


# --- Internal Validation & Execution Helpers ---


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


__all__ = [
    "LocalExecutor",
    "LocalRunner",
    "LoggingMiddleware",
    "RetryMiddleware",
    "TimeoutMiddleware",
    "default_middlewares",
]
