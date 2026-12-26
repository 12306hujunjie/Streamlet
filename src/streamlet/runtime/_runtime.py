"""Immutable :class:`Runtime` implementation and :func:`current_runtime`.

Pure-stdlib at import time; L2 defaults (:class:`LocalBackend`,
:class:`JsonCodec`, and ``anyio``) are loaded lazily inside execution paths.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Any

from streamlet.evaluator import Evaluator
from streamlet.exceptions import FlowTimeoutError
from streamlet.runtime._config import (
    FlowDeadlineMiddleware,
    FlowLike,
    FrozenRuntimeConfig,
    assert_not_reentering,
    build_frozen_config,
    derive_frozen_config,
    enter_bounded_run,
    exit_bounded_run,
    get_active_runtime,
    pop_active_runtime,
    push_active_runtime,
    run_anyio_sync,
    unwrap_flow,
    validate_flow_timeout,
)
from streamlet.spi import (
    UNSET,
    Checkpointer,
    Codec,
    EventSink,
    ExecutionBackend,
    Middleware,
    Plugin,
    UnsetType,
    WorkerEnv,
    WorkerHook,
)

__all__ = [
    "Runtime",
    "current_runtime",
]

_DEFAULT_RUNTIME: Runtime | None = None


class Runtime:
    """Immutable workflow execution runtime configured by 8 orthogonal parameters.

    Plugins passed in ``plugins`` execute :meth:`Plugin.configure` exactly once
    during ``Runtime.__init__``; all resulting middlewares, sinks, resources,
    worker hooks, and codec are frozen into immutable structures. Use
    :meth:`with_` to derive modified runtimes without mutating or re-running
    unchanged plugins, and ``with rt:`` to bind the active context runtime.

    Args:
        backend: Optional :class:`ExecutionBackend` (lazily defaults to
            :class:`~streamlet.local_backend.LocalBackend` on execution).
        checkpointer: Optional :class:`Checkpointer` for pause/resume and
            crash recovery.
        middlewares: Ordered orchestration middlewares.
        sinks: Lifecycle event observers.
        plugins: Immutable configuration plugins executed once during init.
        resources: Worker-local resources exposed via ``current_flow().resource()``.
        concurrency: Optional concurrency limit for ``Par``/``Map`` and per-run
            leaf execution (>= 1).
        validate: Default Pydantic input/output validation flag.
    """

    __slots__ = ("_cfg",)
    _cfg: FrozenRuntimeConfig

    def __init__(
        self,
        backend: ExecutionBackend | None = None,
        checkpointer: Checkpointer | None = None,
        middlewares: Sequence[Middleware] = (),
        sinks: Sequence[EventSink] = (),
        plugins: Sequence[Plugin] = (),
        resources: Mapping[str, Any] | None = None,
        concurrency: int | None = None,
        validate: bool = True,
    ) -> None:
        cfg = build_frozen_config(
            backend=backend,
            checkpointer=checkpointer,
            middlewares=middlewares,
            sinks=sinks,
            plugins=plugins,
            resources=resources,
            concurrency=concurrency,
            validate=validate,
        )
        object.__setattr__(self, "_cfg", cfg)

    @classmethod
    def _from_config(cls, cfg: FrozenRuntimeConfig) -> Runtime:
        instance = cls.__new__(cls)
        object.__setattr__(instance, "_cfg", cfg)
        return instance

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            f"Runtime is immutable and does not allow setting {name!r}; "
            "use Runtime.with_(...) to derive a new instance"
        )

    def __delattr__(self, name: str) -> None:
        raise AttributeError(
            f"Runtime is immutable and does not allow deleting {name!r}"
        )

    @property
    def backend(self) -> ExecutionBackend | None:
        """Configured :class:`ExecutionBackend`, or ``None`` for lazy default."""
        return self._cfg.backend

    @property
    def checkpointer(self) -> Checkpointer | None:
        """Configured :class:`Checkpointer`, or ``None``."""
        return self._cfg.checkpointer

    @property
    def middlewares(self) -> tuple[Middleware, ...]:
        """Frozen tuple of direct and plugin-registered middlewares."""
        return self._cfg.middlewares

    @property
    def sinks(self) -> tuple[EventSink, ...]:
        """Frozen tuple of direct and plugin-registered event sinks."""
        return self._cfg.sinks

    @property
    def plugins(self) -> tuple[Plugin, ...]:
        """Frozen tuple of plugins configured on this runtime."""
        return self._cfg.plugins

    @property
    def resources(self) -> Mapping[str, Any]:
        """Read-only mapping of merged plugin and runtime resources."""
        return self._cfg.resources

    @property
    def concurrency(self) -> int | None:
        """Configured concurrency cap, or ``None`` if unbounded."""
        return self._cfg.concurrency

    @property
    def validate(self) -> bool:
        """Default Pydantic validation flag."""
        return self._cfg.validate

    @property
    def codec(self) -> Codec | None:
        """Custom :class:`Codec` configured by a plugin, or ``None``."""
        return self._cfg.plugin_codec

    @property
    def worker_hooks(self) -> tuple[WorkerHook, ...]:
        """Frozen tuple of plugin-registered worker hooks."""
        return self._cfg.plugin_worker_hooks

    @property
    def worker_env(self) -> WorkerEnv:
        """Immutable :class:`WorkerEnv` carrying merged resources and hooks."""
        return self._cfg.worker_env

    def with_(
        self,
        *,
        backend: ExecutionBackend | None | UnsetType = UNSET,
        checkpointer: Checkpointer | None | UnsetType = UNSET,
        middlewares: Sequence[Middleware] | UnsetType = UNSET,
        sinks: Sequence[EventSink] | UnsetType = UNSET,
        plugins: Sequence[Plugin] | UnsetType = UNSET,
        resources: Mapping[str, Any] | None | UnsetType = UNSET,
        concurrency: int | None | UnsetType = UNSET,
        validate: bool | UnsetType = UNSET,
    ) -> Runtime:
        """Derive a new immutable :class:`Runtime` overriding selected fields."""
        derived_cfg = derive_frozen_config(
            self._cfg,
            backend=backend,
            checkpointer=checkpointer,
            middlewares=middlewares,
            sinks=sinks,
            plugins=plugins,
            resources=resources,
            concurrency=concurrency,
            validate=validate,
        )
        return Runtime._from_config(derived_cfg)

    def __enter__(self) -> Runtime:
        push_active_runtime(self)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        pop_active_runtime()

    def _resolve_backend(self) -> ExecutionBackend:
        cfg = self._cfg
        if cfg.backend is None:
            from streamlet.local_backend import LocalBackend

            return LocalBackend(
                default_concurrency=cfg.concurrency,
                leaf_concurrency=cfg.concurrency,
            )
        scoped_fn = getattr(cfg.backend, "scoped", None)
        if callable(scoped_fn):
            scoped_backend: ExecutionBackend = scoped_fn(
                concurrency=cfg.concurrency,
                leaf_concurrency=cfg.concurrency,
            )
            return scoped_backend
        return cfg.backend

    def _resolve_codec(self) -> Codec | None:
        cfg = self._cfg
        if cfg.plugin_codec is not None:
            return cfg.plugin_codec
        if cfg.checkpointer is not None:
            from streamlet.codec import JsonCodec

            return JsonCodec()
        return None

    def _build_evaluator(
        self,
        backend: ExecutionBackend,
        *,
        extra_middlewares: tuple[Middleware, ...] = (),
    ) -> Evaluator:
        cfg = self._cfg
        return Evaluator(
            backend,
            checkpointer=cfg.checkpointer,
            codec=self._resolve_codec(),
            middlewares=(*extra_middlewares, *cfg.middlewares),
            sinks=cfg.sinks,
        )

    async def aexecute(
        self,
        flow: FlowLike,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        flow_version: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        flow_timeout: float | None = None,
    ) -> Any:
        """Execute ``flow`` asynchronously with explicit runtime options."""
        validate_flow_timeout(flow_timeout)
        target = unwrap_flow(flow)
        cfg = self._cfg
        reentry_token = enter_bounded_run(id(self), cfg.concurrency)
        try:
            backend = self._resolve_backend()
            if flow_timeout is None:
                evaluator = self._build_evaluator(backend)
                return await evaluator.aexecute(
                    target,
                    args=args,
                    kwargs=kwargs,
                    run_id=run_id,
                    flow_name=flow_name,
                    flow_version=flow_version,
                    metadata=metadata,
                    concurrency=cfg.concurrency,
                    validate=cfg.validate,
                    worker_env=cfg.worker_env,
                )

            deadline_ns = backend.now_ns() + int(flow_timeout * 1_000_000_000)
            deadline_mw = FlowDeadlineMiddleware(backend, deadline_ns)
            evaluator = self._build_evaluator(
                backend,
                extra_middlewares=(deadline_mw,),
            )
            import anyio

            holder: list[Any] = []
            with anyio.move_on_after(flow_timeout) as scope:
                holder.append(
                    await evaluator.aexecute(
                        target,
                        args=args,
                        kwargs=kwargs,
                        run_id=run_id,
                        flow_name=flow_name,
                        flow_version=flow_version,
                        metadata=metadata,
                        concurrency=cfg.concurrency,
                        validate=cfg.validate,
                        worker_env=cfg.worker_env,
                    )
                )
            if scope.cancelled_caught:
                raise FlowTimeoutError(
                    f"Flow execution exceeded flow_timeout of {flow_timeout}s"
                )
            return holder[0]
        finally:
            exit_bounded_run(reentry_token)

    def execute(
        self,
        flow: FlowLike,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        flow_version: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        flow_timeout: float | None = None,
    ) -> Any:
        """Execute ``flow`` synchronously with explicit runtime options."""
        validate_flow_timeout(flow_timeout)
        assert_not_reentering(id(self), self._cfg.concurrency)

        async def _call() -> Any:
            return await self.aexecute(
                flow,
                args=args,
                kwargs=kwargs,
                run_id=run_id,
                flow_name=flow_name,
                flow_version=flow_version,
                metadata=metadata,
                flow_timeout=flow_timeout,
            )

        return run_anyio_sync(_call)

    async def arun(self, flow: FlowLike, /, *args: Any, **kwargs: Any) -> Any:
        """Execute ``flow`` asynchronously forwarding all business arguments."""
        return await self.aexecute(flow, args=args, kwargs=kwargs)

    def run(self, flow: FlowLike, /, *args: Any, **kwargs: Any) -> Any:
        """Execute ``flow`` synchronously forwarding all business arguments."""
        return self.execute(flow, args=args, kwargs=kwargs)

    async def aresume(
        self,
        flow: FlowLike,
        run_id: str,
        *,
        signals: Mapping[str, Any] | None = None,
        allow_downstream_changes: bool = False,
    ) -> Any:
        """Resume a persisted workflow run asynchronously."""
        target = unwrap_flow(flow)
        cfg = self._cfg
        reentry_token = enter_bounded_run(id(self), cfg.concurrency)
        try:
            backend = self._resolve_backend()
            evaluator = self._build_evaluator(backend)
            return await evaluator.aresume(
                target,
                run_id,
                signals=signals,
                allow_downstream_changes=allow_downstream_changes,
                concurrency=cfg.concurrency,
                validate=cfg.validate,
                worker_env=cfg.worker_env,
            )
        finally:
            exit_bounded_run(reentry_token)

    def resume(
        self,
        flow: FlowLike,
        run_id: str,
        *,
        signals: Mapping[str, Any] | None = None,
        allow_downstream_changes: bool = False,
    ) -> Any:
        """Resume a persisted workflow run synchronously."""
        assert_not_reentering(id(self), self._cfg.concurrency)

        async def _call() -> Any:
            return await self.aresume(
                flow,
                run_id,
                signals=signals,
                allow_downstream_changes=allow_downstream_changes,
            )

        return run_anyio_sync(_call)

    async def acancel(self, run_id: str) -> bool:
        """Cancel an active or paused persisted run asynchronously."""
        backend = self._resolve_backend()
        evaluator = self._build_evaluator(backend)
        return await evaluator.acancel(run_id)

    def cancel(self, run_id: str) -> bool:
        """Cancel an active or paused persisted run synchronously."""

        async def _call() -> bool:
            return await self.acancel(run_id)

        return bool(run_anyio_sync(_call))


def current_runtime() -> Runtime:
    """Return the active ``with rt:`` :class:`Runtime`, or a cached default."""
    active = get_active_runtime()
    if isinstance(active, Runtime):
        return active
    global _DEFAULT_RUNTIME
    if _DEFAULT_RUNTIME is None:
        _DEFAULT_RUNTIME = Runtime()
    return _DEFAULT_RUNTIME
