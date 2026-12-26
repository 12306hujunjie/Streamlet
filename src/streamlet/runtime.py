"""Immutable :class:`Runtime` hosting Tier-1 runners and Tier-2 plugins."""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from enum import Enum
from types import TracebackType
from typing import Any, Final, Protocol, TypeAlias, TypeVar, runtime_checkable

from streamlet import ir, spi
from streamlet.compiler import CompiledFlow, compile_flow
from streamlet.exceptions import WiringError
from streamlet.ir import EMPTY_MAPPING, Expr
from streamlet.plugins import (
    InterpreterRunner,
    LocalExecutor,
    RetryMiddleware,
    TimeoutMiddleware,
)

__all__ = ["Runtime", "current_runtime"]

_SlotT = TypeVar("_SlotT")


class _UnsetType(Enum):
    UNSET = "UNSET"


_UNSET: Final[_UnsetType] = _UnsetType.UNSET


@runtime_checkable
class _HasExpr(Protocol):
    @property
    def expr(self) -> Expr: ...


FlowLike: TypeAlias = Expr | CompiledFlow | _HasExpr


def _ensure_protocol(obj: Any, proto: type[Any], label: str) -> Any:
    if not isinstance(obj, proto):
        raise TypeError(f"{label} must implement {proto.__name__}")
    return obj


def _normalize_executor_entry(
    executor: spi.Executor, tags: Iterable[str] | str | None = None
) -> tuple[spi.Executor, frozenset[str]]:
    _ensure_protocol(executor, spi.Executor, "executor")
    effective_tags = ir.normalize_tags(executor.tags if tags is None else tags)
    if not effective_tags:
        raise ValueError("Registered executor needs >= 1 tag; use default_executor")
    return executor, effective_tags


def _normalize_extensions(
    extensions: Mapping[str, spi.ExtensionHandler] | None,
) -> Mapping[str, spi.ExtensionHandler]:
    if not extensions:
        return EMPTY_MAPPING
    validated = {
        kind: _ensure_protocol(handler, spi.ExtensionHandler, "handler")
        for kind, handler in extensions.items()
    }
    return ir.freeze_mapping(validated)


def _resolve_slot(
    override: _SlotT | None | _UnsetType, plugin_value: _SlotT | None
) -> _SlotT | None:
    if isinstance(override, _UnsetType):
        return plugin_value
    return override


@dataclass(slots=True)
class _PluginBuilder:
    runner: spi.FlowRunner | None = None
    default_executor: spi.Executor | None = None
    executors: list[tuple[spi.Executor, frozenset[str]]] = field(default_factory=list)
    resolver: spi.ValueResolver | None = None
    outer_middlewares: list[spi.Middleware] = field(default_factory=list)
    attempt_middlewares: list[spi.Middleware] = field(default_factory=list)
    observers: list[spi.Observer] = field(default_factory=list)
    resources: dict[str, Any] = field(default_factory=dict)
    extensions: dict[str, spi.ExtensionHandler] = field(default_factory=dict)

    def set_runner(self, runner: spi.FlowRunner) -> None:
        self.runner = _ensure_protocol(runner, spi.FlowRunner, "runner")

    def set_default_executor(self, executor: spi.Executor) -> None:
        self.default_executor = _ensure_protocol(
            executor, spi.Executor, "default_executor"
        )

    def add_executor(
        self, executor: spi.Executor, tags: Iterable[str] | str | None = None
    ) -> None:
        self.executors.append(_normalize_executor_entry(executor, tags))

    def set_resolver(self, resolver: spi.ValueResolver) -> None:
        self.resolver = _ensure_protocol(resolver, spi.ValueResolver, "resolver")

    def add_middleware(
        self, middleware: spi.Middleware, *, stage: spi.MiddlewareStage = "outer"
    ) -> None:
        validated = _ensure_protocol(middleware, spi.Middleware, "middleware")
        if stage not in ("outer", "attempt"):
            raise ValueError(f"Invalid middleware stage: {stage!r}")
        target = (
            self.outer_middlewares if stage == "outer" else self.attempt_middlewares
        )
        target.append(validated)

    def add_observer(self, observer: spi.Observer) -> None:
        self.observers.append(_ensure_protocol(observer, spi.Observer, "observer"))

    def add_resource(self, key: str, value: Any) -> None:
        self.resources[key] = value

    def add_extension(self, kind: str, handler: spi.ExtensionHandler) -> None:
        if not kind or not kind.strip():
            raise ValueError("Extension kind must be a non-empty string")
        self.extensions[kind] = _ensure_protocol(
            handler, spi.ExtensionHandler, "handler"
        )


@dataclass(frozen=True, slots=True)
class _Config:
    runner: spi.FlowRunner | None | _UnsetType = _UNSET
    default_executor: spi.Executor | None | _UnsetType = _UNSET
    executors: tuple[tuple[spi.Executor, frozenset[str]], ...] = ()
    resolver: spi.ValueResolver | None | _UnsetType = _UNSET
    middlewares: tuple[spi.Middleware, ...] = ()
    attempt_middlewares: tuple[spi.Middleware, ...] = ()
    observers: tuple[spi.Observer, ...] = ()
    resources: Mapping[str, Any] = EMPTY_MAPPING
    extensions: Mapping[str, spi.ExtensionHandler] = EMPTY_MAPPING
    plugins: tuple[spi.Plugin, ...] = ()
    concurrency: int | None = None
    strict_tags: bool = False
    use_defaults: bool = True


@dataclass(frozen=True, slots=True)
class _PluginSnapshot:
    runner: spi.FlowRunner | None = None
    default_executor: spi.Executor | None = None
    executors: tuple[tuple[spi.Executor, frozenset[str]], ...] = ()
    resolver: spi.ValueResolver | None = None
    outer_middlewares: tuple[spi.Middleware, ...] = ()
    attempt_middlewares: tuple[spi.Middleware, ...] = ()
    observers: tuple[spi.Observer, ...] = ()
    resources: Mapping[str, Any] = EMPTY_MAPPING
    extensions: Mapping[str, spi.ExtensionHandler] = EMPTY_MAPPING


@dataclass(frozen=True, slots=True)
class _FrozenRuntime:
    raw: _Config
    snapshot: _PluginSnapshot
    runner: spi.FlowRunner
    components: spi.RuntimeComponents | None


def _run_plugins(plugins: tuple[spi.Plugin, ...]) -> _PluginSnapshot:
    if not plugins:
        return _PluginSnapshot()
    builder = _PluginBuilder()
    for plugin in plugins:
        _ensure_protocol(plugin, spi.Plugin, "plugin").configure(builder)
    return _PluginSnapshot(
        runner=builder.runner,
        default_executor=builder.default_executor,
        executors=tuple(builder.executors),
        resolver=builder.resolver,
        outer_middlewares=tuple(builder.outer_middlewares),
        attempt_middlewares=tuple(builder.attempt_middlewares),
        observers=tuple(builder.observers),
        resources=ir.freeze_mapping(builder.resources, recursive=False),
        extensions=ir.freeze_mapping(builder.extensions),
    )


def _merge_middlewares(
    outer: tuple[spi.Middleware, ...],
    attempt: tuple[spi.Middleware, ...],
    use_defaults: bool,
) -> tuple[spi.Middleware, ...]:
    if not use_defaults:
        return (*outer, *attempt)
    for middleware in (*outer, *attempt):
        if isinstance(middleware, (RetryMiddleware, TimeoutMiddleware)):
            raise ValueError(
                f"{type(middleware).__name__} mounted with use_defaults=True"
            )
    return (*outer, RetryMiddleware(), *attempt, TimeoutMiddleware())


def _build_components(raw: _Config, snapshot: _PluginSnapshot) -> spi.RuntimeComponents:
    resolved_default_executor = _resolve_slot(
        raw.default_executor, snapshot.default_executor
    )
    default_executor = (
        resolved_default_executor
        if resolved_default_executor is not None
        else LocalExecutor()
    )
    middlewares = _merge_middlewares(
        (*raw.middlewares, *snapshot.outer_middlewares),
        snapshot.attempt_middlewares,
        raw.use_defaults,
    )
    return spi.RuntimeComponents(
        default_executor=default_executor,
        executors=(*raw.executors, *snapshot.executors),
        middlewares=middlewares,
        observers=(*raw.observers, *snapshot.observers),
        resources=ir.freeze_mapping(
            {**snapshot.resources, **raw.resources}, recursive=False
        ),
        extensions=ir.freeze_mapping({**snapshot.extensions, **raw.extensions}),
        resolver=_resolve_slot(raw.resolver, snapshot.resolver),
        concurrency=raw.concurrency,
        strict_tags=raw.strict_tags,
    )


def _has_tier2_options(raw: _Config, snapshot: _PluginSnapshot) -> bool:
    effective_default_executor = _resolve_slot(
        raw.default_executor, snapshot.default_executor
    )
    effective_resolver = _resolve_slot(raw.resolver, snapshot.resolver)
    return bool(
        effective_default_executor is not None
        or effective_resolver is not None
        or raw.executors
        or snapshot.executors
        or raw.middlewares
        or snapshot.outer_middlewares
        or snapshot.attempt_middlewares
        or raw.observers
        or snapshot.observers
        or raw.resources
        or snapshot.resources
        or raw.extensions
        or snapshot.extensions
        or raw.concurrency is not None
        or raw.strict_tags
    )


def _assemble_runtime(raw: _Config, snapshot: _PluginSnapshot) -> _FrozenRuntime:
    if raw.concurrency is not None:
        ir.validate_positive_int("concurrency", raw.concurrency)
    custom_runner = _resolve_slot(raw.runner, snapshot.runner)
    if custom_runner is not None:
        if isinstance(custom_runner, spi.ComposableFlowRunner):
            components = _build_components(raw, snapshot)
            bound_runner = _ensure_protocol(
                custom_runner.with_components(components), spi.FlowRunner, "runner"
            )
            return _FrozenRuntime(
                raw=raw,
                snapshot=snapshot,
                runner=bound_runner,
                components=components,
            )
        if _has_tier2_options(raw, snapshot):
            raise WiringError(
                "Plain Tier-1 FlowRunner cannot combine with Tier-2 options; "
                "implement with_components(components)"
            )
        return _FrozenRuntime(
            raw=raw,
            snapshot=snapshot,
            runner=custom_runner,
            components=None,
        )
    components = _build_components(raw, snapshot)
    return _FrozenRuntime(
        raw=raw,
        snapshot=snapshot,
        runner=InterpreterRunner.from_components(components),
        components=components,
    )


def _ensure_optional(value: Any, proto: type[Any], label: str) -> Any:
    return None if value is None else _ensure_protocol(value, proto, label)


_OPTION_NORMALIZERS: Final[dict[str, Callable[[Any], Any]]] = {
    "runner": lambda value: _ensure_optional(value, spi.FlowRunner, "runner"),
    "default_executor": lambda value: _ensure_optional(
        value, spi.Executor, "default_executor"
    ),
    "executors": lambda values: tuple(
        _normalize_executor_entry(executor) for executor in values
    ),
    "resolver": lambda value: _ensure_optional(value, spi.ValueResolver, "resolver"),
    "middlewares": lambda values: tuple(
        _ensure_protocol(mw, spi.Middleware, "middleware") for mw in values
    ),
    "observers": lambda values: tuple(
        _ensure_protocol(obs, spi.Observer, "observer") for obs in values
    ),
    "resources": lambda value: ir.freeze_mapping(value, recursive=False),
    "extensions": _normalize_extensions,
    "plugins": tuple,
    "concurrency": lambda value: value,
    "strict_tags": bool,
    "use_defaults": bool,
}


def _apply_overrides(base: _Config, overrides: Mapping[str, Any]) -> _Config:
    updates = {
        key: _OPTION_NORMALIZERS[key](value)
        for key, value in overrides.items()
        if not isinstance(value, _UnsetType)
    }
    return replace(base, **updates) if updates else base


def _compile_target(flow: FlowLike) -> CompiledFlow:
    if isinstance(flow, CompiledFlow):
        return flow
    expr: Any = flow.expr if isinstance(flow, _HasExpr) else flow
    if not isinstance(expr, ir.EXPR_TYPES):
        raise WiringError(f"Expected Flow/CompiledFlow/Expr; got {type(flow).__name__}")
    return compile_flow(expr)


def _run_sync(coro_factory: Callable[[], Coroutine[Any, Any, Any]]) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())
    raise RuntimeError(
        "Cannot call sync Runtime.run()/execute() inside a running event loop; "
        "use arun()/aexecute()"
    )


_CURRENT_RUNTIME: ContextVar[Runtime | None] = ContextVar("sl_rt", default=None)
_RUNTIME_TOKENS: ContextVar[tuple[Token[Runtime | None], ...]] = ContextVar(
    "sl_toks", default=()
)
_BOUNDED_RUNTIMES: ContextVar[frozenset[int]] = ContextVar(
    "sl_bounded", default=frozenset()
)
_DEFAULT_RUNTIME: Runtime | None = None


class Runtime:
    """Immutable workflow runtime bridging Tier-1 runners and Tier-2 plugins."""

    __slots__ = ("_cfg",)
    _cfg: _FrozenRuntime

    def __init__(
        self,
        runner: spi.FlowRunner | None = None,
        *,
        executors: Sequence[spi.Executor] = (),
        default_executor: spi.Executor | None = None,
        middlewares: Sequence[spi.Middleware] = (),
        observers: Sequence[spi.Observer] = (),
        plugins: Sequence[spi.Plugin] = (),
        resources: Mapping[str, Any] | None = None,
        extensions: Mapping[str, spi.ExtensionHandler] | None = None,
        resolver: spi.ValueResolver | None = None,
        concurrency: int | None = None,
        strict_tags: bool = False,
        use_defaults: bool = True,
    ) -> None:
        overrides: dict[str, Any] = {
            "runner": _UNSET if runner is None else runner,
            "executors": executors,
            "default_executor": (
                _UNSET if default_executor is None else default_executor
            ),
            "middlewares": middlewares,
            "observers": observers,
            "plugins": plugins,
            "resources": resources,
            "extensions": extensions,
            "resolver": _UNSET if resolver is None else resolver,
            "concurrency": concurrency,
            "strict_tags": strict_tags,
            "use_defaults": use_defaults,
        }
        raw = _apply_overrides(_Config(), overrides)
        snapshot = _run_plugins(raw.plugins)
        object.__setattr__(self, "_cfg", _assemble_runtime(raw, snapshot))

    @classmethod
    def _from_frozen(cls, frozen: _FrozenRuntime) -> Runtime:
        instance = cls.__new__(cls)
        object.__setattr__(instance, "_cfg", frozen)
        return instance

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"Runtime is immutable; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"Runtime is immutable; cannot delete {name!r}")

    @property
    def runner(self) -> spi.FlowRunner:
        """Active Tier-1 :class:`FlowRunner`."""
        return self._cfg.runner

    @property
    def components(self) -> spi.RuntimeComponents | None:
        """Frozen Tier-2 :class:`RuntimeComponents`, or ``None`` for plain runners."""
        return self._cfg.components

    @property
    def executors(self) -> tuple[spi.Executor, ...]:
        """Registered tag-routed executors."""
        components = self._cfg.components
        return tuple(ex for ex, _ in components.executors) if components else ()

    @property
    def default_executor(self) -> spi.Executor | None:
        """Default fallback executor."""
        components = self._cfg.components
        return components.default_executor if components else None

    @property
    def resolver(self) -> spi.ValueResolver | None:
        """Configured :class:`ValueResolver`, or ``None``."""
        components = self._cfg.components
        return components.resolver if components else None

    @property
    def middlewares(self) -> tuple[spi.Middleware, ...]:
        """Mounted middleware stack in outer-to-inner execution order."""
        components = self._cfg.components
        return components.middlewares if components else ()

    @property
    def observers(self) -> tuple[spi.Observer, ...]:
        """Mounted lifecycle observers."""
        components = self._cfg.components
        return components.observers if components else ()

    @property
    def plugins(self) -> tuple[spi.Plugin, ...]:
        """Registered plugins."""
        return self._cfg.raw.plugins

    @property
    def resources(self) -> Mapping[str, Any]:
        """Read-only mapping of merged resources."""
        components = self._cfg.components
        return components.resources if components else EMPTY_MAPPING

    @property
    def extensions(self) -> Mapping[str, spi.ExtensionHandler]:
        """Read-only mapping of registered :class:`ExtExpr` handlers."""
        components = self._cfg.components
        return components.extensions if components else EMPTY_MAPPING

    @property
    def concurrency(self) -> int | None:
        """Configured concurrency cap, or ``None``."""
        return self._cfg.raw.concurrency

    @property
    def strict_tags(self) -> bool:
        """Whether unmatched tagged nodes raise :class:`WiringError`."""
        return self._cfg.raw.strict_tags

    def with_(
        self,
        *,
        runner: spi.FlowRunner | None | _UnsetType = _UNSET,
        executors: Sequence[spi.Executor] | _UnsetType = _UNSET,
        default_executor: spi.Executor | None | _UnsetType = _UNSET,
        middlewares: Sequence[spi.Middleware] | _UnsetType = _UNSET,
        observers: Sequence[spi.Observer] | _UnsetType = _UNSET,
        plugins: Sequence[spi.Plugin] | _UnsetType = _UNSET,
        resources: Mapping[str, Any] | None | _UnsetType = _UNSET,
        extensions: Mapping[str, spi.ExtensionHandler] | None | _UnsetType = _UNSET,
        resolver: spi.ValueResolver | None | _UnsetType = _UNSET,
        concurrency: int | None | _UnsetType = _UNSET,
        strict_tags: bool | _UnsetType = _UNSET,
        use_defaults: bool | _UnsetType = _UNSET,
    ) -> Runtime:
        """Derive a new immutable :class:`Runtime` overriding selected options."""
        overrides: dict[str, Any] = {
            "runner": runner,
            "executors": executors,
            "default_executor": default_executor,
            "middlewares": middlewares,
            "observers": observers,
            "plugins": plugins,
            "resources": resources,
            "extensions": extensions,
            "resolver": resolver,
            "concurrency": concurrency,
            "strict_tags": strict_tags,
            "use_defaults": use_defaults,
        }
        next_raw = _apply_overrides(self._cfg.raw, overrides)
        snapshot = (
            self._cfg.snapshot
            if isinstance(plugins, _UnsetType)
            else _run_plugins(next_raw.plugins)
        )
        return Runtime._from_frozen(_assemble_runtime(next_raw, snapshot))

    def __enter__(self) -> Runtime:
        token = _CURRENT_RUNTIME.set(self)
        _RUNTIME_TOKENS.set((*_RUNTIME_TOKENS.get(), token))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        tokens = _RUNTIME_TOKENS.get()
        _RUNTIME_TOKENS.set(tokens[:-1])
        _CURRENT_RUNTIME.reset(tokens[-1])

    async def aexecute(
        self,
        flow: FlowLike,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        flow_timeout: float | None = None,
    ) -> Any:
        """Compile and execute ``flow`` asynchronously with explicit options."""
        if flow_timeout is not None:
            ir.validate_positive_finite("flow_timeout", flow_timeout)
        compiled = _compile_target(flow)
        concurrency = self._cfg.raw.concurrency
        if concurrency is not None and id(self) in _BOUNDED_RUNTIMES.get():
            raise WiringError(
                f"Cannot re-enter bounded Runtime (concurrency={concurrency})"
            )
        bounded_token = (
            _BOUNDED_RUNTIMES.set(_BOUNDED_RUNTIMES.get() | {id(self)})
            if concurrency is not None
            else None
        )
        call_kwargs = dict(kwargs) if kwargs else EMPTY_MAPPING
        call_metadata = metadata if metadata is not None else EMPTY_MAPPING
        try:
            return await self._cfg.runner.arun(
                compiled,
                tuple(args),
                call_kwargs,
                run_id=run_id,
                flow_name=flow_name,
                metadata=call_metadata,
                flow_timeout=flow_timeout,
            )
        finally:
            if bounded_token is not None:
                _BOUNDED_RUNTIMES.reset(bounded_token)

    def execute(
        self,
        flow: FlowLike,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        flow_timeout: float | None = None,
    ) -> Any:
        """Compile and execute ``flow`` synchronously with explicit options."""
        coro_factory = functools.partial(
            self.aexecute,
            flow,
            args,
            kwargs,
            run_id=run_id,
            flow_name=flow_name,
            metadata=metadata,
            flow_timeout=flow_timeout,
        )
        return _run_sync(coro_factory)

    async def arun(self, flow: FlowLike, /, *args: Any, **kwargs: Any) -> Any:
        """Execute ``flow`` asynchronously forwarding all business arguments."""
        return await self.aexecute(flow, args=args, kwargs=kwargs)

    def run(self, flow: FlowLike, /, *args: Any, **kwargs: Any) -> Any:
        """Execute ``flow`` synchronously forwarding all business arguments."""
        return self.execute(flow, args=args, kwargs=kwargs)


def current_runtime() -> Runtime:
    """Return the active ``with rt:`` :class:`Runtime`, or a cached default."""
    active = _CURRENT_RUNTIME.get()
    if active is not None:
        return active
    global _DEFAULT_RUNTIME
    if _DEFAULT_RUNTIME is None:
        _DEFAULT_RUNTIME = Runtime()
    return _DEFAULT_RUNTIME
