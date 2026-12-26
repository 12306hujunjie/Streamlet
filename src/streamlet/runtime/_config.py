"""Internal configuration builder, frozen config snapshot, and context helpers.

Pure-stdlib at import time; ``anyio`` is imported lazily only inside
:func:`run_anyio_sync`.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Protocol, TypeAlias, runtime_checkable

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
    Wait,
)
from streamlet.exceptions import FlowTimeoutError, NodeTimeoutError, WiringError
from streamlet.spi import (
    UNSET,
    Checkpointer,
    Codec,
    EventSink,
    ExecutionBackend,
    Middleware,
    NextFn,
    NodeCall,
    NodeOutcome,
    Plugin,
    UnsetType,
    WorkerEnv,
    WorkerHook,
)
from streamlet.validator import CompiledFlow

__all__ = [
    "EMPTY_MAPPING",
    "FlowDeadlineMiddleware",
    "FlowLike",
    "FrozenRuntimeConfig",
    "RuntimeConfigBuilder",
    "assert_not_reentering",
    "build_frozen_config",
    "derive_frozen_config",
    "enter_bounded_run",
    "exit_bounded_run",
    "get_active_runtime",
    "pop_active_runtime",
    "push_active_runtime",
    "run_anyio_sync",
    "unwrap_flow",
    "validate_concurrency",
    "validate_flow_timeout",
]

EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})


@runtime_checkable
class _HasExpr(Protocol):
    """Duck-typed protocol for surface DSL objects exposing ``.expr``."""

    @property
    def expr(self) -> Expr:
        """Return the underlying immutable AST expression."""


FlowLike: TypeAlias = Expr | CompiledFlow | _HasExpr


class RuntimeConfigBuilder:
    """Mutable builder passed once to each :class:`Plugin` during ``Runtime`` init.

    Implements :class:`streamlet.spi.RuntimeConfigBuilder`. All collected items
    are frozen into immutable containers when :class:`Runtime` finishes
    initializing.
    """

    __slots__ = (
        "_codec",
        "_middlewares",
        "_resources",
        "_sinks",
        "_worker_hooks",
    )

    def __init__(self) -> None:
        self._middlewares: list[Middleware] = []
        self._sinks: list[EventSink] = []
        self._resources: dict[str, Any] = {}
        self._worker_hooks: list[WorkerHook] = []
        self._codec: Codec | None = None

    def add_middleware(self, middleware: Middleware) -> None:
        """Append an orchestration middleware."""
        self._middlewares.append(middleware)

    def add_sink(self, sink: EventSink) -> None:
        """Append a lifecycle event sink."""
        self._sinks.append(sink)

    def add_resource(self, key: str, value: Any) -> None:
        """Register a worker-local resource under ``key``."""
        self._resources[key] = value

    def add_worker_hook(self, hook: WorkerHook) -> None:
        """Append a worker hook executed around node invocations."""
        self._worker_hooks.append(hook)

    def set_codec(self, codec: Codec) -> None:
        """Configure the checkpoint and dynamic subflow codec."""
        self._codec = codec


@dataclass(frozen=True, slots=True)
class FrozenRuntimeConfig:
    """Immutable internal snapshot of direct and plugin-registered runtime config."""

    backend: ExecutionBackend | None
    checkpointer: Checkpointer | None
    raw_middlewares: tuple[Middleware, ...]
    raw_sinks: tuple[EventSink, ...]
    plugins: tuple[Plugin, ...]
    raw_resources: Mapping[str, Any]
    concurrency: int | None
    validate: bool
    plugin_middlewares: tuple[Middleware, ...]
    plugin_sinks: tuple[EventSink, ...]
    plugin_resources: Mapping[str, Any]
    plugin_worker_hooks: tuple[WorkerHook, ...]
    plugin_codec: Codec | None
    middlewares: tuple[Middleware, ...]
    sinks: tuple[EventSink, ...]
    resources: Mapping[str, Any]
    worker_env: WorkerEnv


def _assemble_frozen_config(
    *,
    backend: ExecutionBackend | None,
    checkpointer: Checkpointer | None,
    raw_middlewares: tuple[Middleware, ...],
    raw_sinks: tuple[EventSink, ...],
    plugins: tuple[Plugin, ...],
    raw_resources: Mapping[str, Any],
    concurrency: int | None,
    validate: bool,
    plugin_middlewares: tuple[Middleware, ...],
    plugin_sinks: tuple[EventSink, ...],
    plugin_resources: Mapping[str, Any],
    plugin_worker_hooks: tuple[WorkerHook, ...],
    plugin_codec: Codec | None,
) -> FrozenRuntimeConfig:
    merged_resources: Mapping[str, Any] = (
        MappingProxyType({**plugin_resources, **raw_resources})
        if (plugin_resources or raw_resources)
        else EMPTY_MAPPING
    )
    return FrozenRuntimeConfig(
        backend=backend,
        checkpointer=checkpointer,
        raw_middlewares=raw_middlewares,
        raw_sinks=raw_sinks,
        plugins=plugins,
        raw_resources=raw_resources,
        concurrency=concurrency,
        validate=validate,
        plugin_middlewares=plugin_middlewares,
        plugin_sinks=plugin_sinks,
        plugin_resources=plugin_resources,
        plugin_worker_hooks=plugin_worker_hooks,
        plugin_codec=plugin_codec,
        middlewares=(*raw_middlewares, *plugin_middlewares),
        sinks=(*raw_sinks, *plugin_sinks),
        resources=merged_resources,
        worker_env=WorkerEnv(
            resources=merged_resources,
            hooks=plugin_worker_hooks,
        ),
    )


def build_frozen_config(
    *,
    backend: ExecutionBackend | None,
    checkpointer: Checkpointer | None,
    middlewares: Sequence[Middleware],
    sinks: Sequence[EventSink],
    plugins: Sequence[Plugin],
    resources: Mapping[str, Any] | None,
    concurrency: int | None,
    validate: bool,
) -> FrozenRuntimeConfig:
    """Validate inputs, execute ``Plugin.configure`` once, and freeze config."""
    validate_concurrency(concurrency)
    plugin_tuple = tuple(plugins)
    builder = RuntimeConfigBuilder()
    for plugin in plugin_tuple:
        plugin.configure(builder)
    return _assemble_frozen_config(
        backend=backend,
        checkpointer=checkpointer,
        raw_middlewares=tuple(middlewares),
        raw_sinks=tuple(sinks),
        plugins=plugin_tuple,
        raw_resources=(
            MappingProxyType(dict(resources)) if resources else EMPTY_MAPPING
        ),
        concurrency=concurrency,
        validate=validate,
        plugin_middlewares=tuple(builder._middlewares),
        plugin_sinks=tuple(builder._sinks),
        plugin_resources=(
            MappingProxyType(dict(builder._resources))
            if builder._resources
            else EMPTY_MAPPING
        ),
        plugin_worker_hooks=tuple(builder._worker_hooks),
        plugin_codec=builder._codec,
    )


def derive_frozen_config(
    base: FrozenRuntimeConfig,
    *,
    backend: ExecutionBackend | None | UnsetType = UNSET,
    checkpointer: Checkpointer | None | UnsetType = UNSET,
    middlewares: Sequence[Middleware] | UnsetType = UNSET,
    sinks: Sequence[EventSink] | UnsetType = UNSET,
    plugins: Sequence[Plugin] | UnsetType = UNSET,
    resources: Mapping[str, Any] | None | UnsetType = UNSET,
    concurrency: int | None | UnsetType = UNSET,
    validate: bool | UnsetType = UNSET,
) -> FrozenRuntimeConfig:
    """Derive a new :class:`FrozenRuntimeConfig` without duplicating plugins."""
    next_backend = base.backend if isinstance(backend, UnsetType) else backend
    next_cp = base.checkpointer if isinstance(checkpointer, UnsetType) else checkpointer
    next_mws = (
        base.raw_middlewares
        if isinstance(middlewares, UnsetType)
        else tuple(middlewares)
    )
    next_sinks = base.raw_sinks if isinstance(sinks, UnsetType) else tuple(sinks)
    next_resources: Mapping[str, Any] = (
        base.raw_resources
        if isinstance(resources, UnsetType)
        else (MappingProxyType(dict(resources)) if resources else EMPTY_MAPPING)
    )
    next_concurrency = (
        base.concurrency if isinstance(concurrency, UnsetType) else concurrency
    )
    next_validate = base.validate if isinstance(validate, UnsetType) else validate

    if not isinstance(plugins, UnsetType):
        return build_frozen_config(
            backend=next_backend,
            checkpointer=next_cp,
            middlewares=next_mws,
            sinks=next_sinks,
            plugins=plugins,
            resources=next_resources,
            concurrency=next_concurrency,
            validate=next_validate,
        )

    validate_concurrency(next_concurrency)
    return _assemble_frozen_config(
        backend=next_backend,
        checkpointer=next_cp,
        raw_middlewares=next_mws,
        raw_sinks=next_sinks,
        plugins=base.plugins,
        raw_resources=next_resources,
        concurrency=next_concurrency,
        validate=next_validate,
        plugin_middlewares=base.plugin_middlewares,
        plugin_sinks=base.plugin_sinks,
        plugin_resources=base.plugin_resources,
        plugin_worker_hooks=base.plugin_worker_hooks,
        plugin_codec=base.plugin_codec,
    )


class FlowDeadlineMiddleware:
    """Internal replay-safe middleware clamping node timeouts to ``flow_timeout``."""

    replay_safe: bool = True

    def __init__(self, backend: ExecutionBackend, deadline_ns: int) -> None:
        self._backend = backend
        self._deadline_ns = deadline_ns

    async def __call__(self, call: NodeCall, call_next: NextFn) -> NodeOutcome:
        remaining_ns = self._deadline_ns - self._backend.now_ns()
        if remaining_ns <= 0:
            raise FlowTimeoutError(
                f"Flow run {call.run_id!r} exceeded flow_timeout before "
                f"step {call.step_path!r}"
            )
        remaining_s = remaining_ns / 1_000_000_000.0
        clamped_by_flow = call.timeout_s is None or remaining_s < call.timeout_s
        effective_timeout = remaining_s if clamped_by_flow else call.timeout_s
        clamped_call = replace(call, timeout_s=effective_timeout)
        try:
            return await call_next(clamped_call)
        except NodeTimeoutError as exc:
            if clamped_by_flow:
                raise FlowTimeoutError(
                    f"Flow run {call.run_id!r} exceeded flow_timeout at "
                    f"step {call.step_path!r}"
                ) from exc
            raise


def validate_concurrency(concurrency: int | None) -> None:
    """Ensure ``concurrency`` is ``None`` or an integer ``>= 1``."""
    if concurrency is not None and (isinstance(concurrency, bool) or concurrency < 1):
        raise ValueError(f"concurrency must be >= 1, got {concurrency!r}")


def validate_flow_timeout(flow_timeout: float | None) -> None:
    """Ensure ``flow_timeout`` is ``None`` or a finite number ``> 0``."""
    if flow_timeout is None:
        return
    if (
        isinstance(flow_timeout, bool)
        or not math.isfinite(flow_timeout)
        or flow_timeout <= 0
    ):
        raise ValueError(
            f"flow_timeout must be a finite number > 0, got {flow_timeout!r}"
        )


def unwrap_flow(flow: FlowLike) -> Expr | CompiledFlow:
    """Extract an AST :data:`Expr` or :class:`CompiledFlow` from ``flow``."""
    if isinstance(flow, CompiledFlow):
        return flow
    candidate: Any = flow.expr if isinstance(flow, _HasExpr) else flow
    if not isinstance(
        candidate,
        (NodeExpr, Bind, Seq, Par, Map, Route, Catch, Safe, Loop, Wait, Named),
    ):
        raise WiringError(
            f"Expected a Flow, CompiledFlow, or AST Expr; got {type(flow).__name__!r}"
        )
    return candidate


def run_anyio_sync(coro_fn: Callable[[], Awaitable[Any]]) -> Any:
    """Execute ``coro_fn`` synchronously via a lazily imported ``anyio.run``."""
    import anyio

    return anyio.run(coro_fn)


_CURRENT_RUNTIME: ContextVar[Any] = ContextVar(
    "streamlet_current_runtime",
    default=None,
)
_RUNTIME_TOKENS: ContextVar[tuple[Token[Any], ...]] = ContextVar(
    "streamlet_runtime_tokens",
    default=(),
)
_ACTIVE_BOUNDED_RUNTIMES: ContextVar[frozenset[int]] = ContextVar(
    "streamlet_active_bounded_runtimes",
    default=frozenset(),
)


def get_active_runtime() -> Any:
    """Return the currently active context-bound runtime, or ``None``."""
    return _CURRENT_RUNTIME.get()


def push_active_runtime(runtime: Any) -> None:
    """Bind ``runtime`` as active in the current context and push its reset token."""
    token = _CURRENT_RUNTIME.set(runtime)
    _RUNTIME_TOKENS.set((*_RUNTIME_TOKENS.get(), token))


def pop_active_runtime() -> None:
    """Pop and restore the previous active runtime context."""
    tokens = _RUNTIME_TOKENS.get()
    _RUNTIME_TOKENS.set(tokens[:-1])
    _CURRENT_RUNTIME.reset(tokens[-1])


def assert_not_reentering(runtime_id: int, concurrency: int | None) -> None:
    """Raise :class:`WiringError` if re-entering an active bounded runtime."""
    if concurrency is not None and runtime_id in _ACTIVE_BOUNDED_RUNTIMES.get():
        raise WiringError(
            f"Cannot re-enter a bounded Runtime (concurrency={concurrency}) "
            "from inside a running node; return a dynamic Flow instead"
        )


def enter_bounded_run(
    runtime_id: int,
    concurrency: int | None,
) -> Token[frozenset[int]] | None:
    """Guard against re-entry and mark ``runtime_id`` active when bounded."""
    assert_not_reentering(runtime_id, concurrency)
    if concurrency is None:
        return None
    active = _ACTIVE_BOUNDED_RUNTIMES.get()
    return _ACTIVE_BOUNDED_RUNTIMES.set(active | {runtime_id})


def exit_bounded_run(token: Token[frozenset[int]] | None) -> None:
    """Reset the bounded-runtime active set when leaving an execution."""
    if token is not None:
        _ACTIVE_BOUNDED_RUNTIMES.reset(token)
