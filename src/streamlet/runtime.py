"""Thin immutable :class:`Runtime` facade hosting :class:`FlowRunner` instances."""

from __future__ import annotations

import functools
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import replace
from types import EllipsisType, TracebackType
from typing import Any, Protocol, TypeAlias, TypeVar, overload

import anyio

from streamlet import ir, spi
from streamlet._middlewares import _toggle_validation_middleware, default_middlewares
from streamlet._primitives import (
    EMPTY_MAP,
    freeze_mapping,
    validate_bool,
    validate_positive_finite,
)
from streamlet.compiler import CompiledFlow, compile_flow
from streamlet.exceptions import WiringError
from streamlet.ir import Expr
from streamlet.local import LocalExecutor, LocalRunner

__all__ = ["Runtime", "current_runtime"]

OutT_co = TypeVar("OutT_co", covariant=True)


class _TypedFlow(Protocol[OutT_co]):
    @property
    def expr(self) -> Expr: ...

    def run(self, /, *args: Any, **kwargs: Any) -> OutT_co: ...


FlowLike: TypeAlias = Expr | CompiledFlow | _TypedFlow[Any]


def _compile_target(flow: FlowLike) -> CompiledFlow:
    if isinstance(flow, CompiledFlow):
        return flow
    expr = ir.extract_subflow_expr(flow)
    if expr is None:
        raise WiringError(f"Expected Flow/CompiledFlow/Expr; got {type(flow).__name__}")
    return compile_flow(expr)


def _run_sync(func: Callable[[], Awaitable[Any]]) -> Any:
    try:
        anyio.get_cancelled_exc_class()
        in_loop = True
    except RuntimeError:
        in_loop = False
    if in_loop:
        raise WiringError(
            "Cannot call sync Runtime.run()/execute() inside a running event loop; "
            "use arun()/aexecute()"
        )
    return anyio.run(func)


def _validate_runner(runner: Any) -> spi.FlowRunner:
    if not isinstance(runner, spi.FlowRunner):
        raise TypeError("runner must implement FlowRunner")
    return runner


def _has_local_init_options(
    *,
    default_executor: spi.Executor | None,
    executors: Sequence[spi.Executor],
    middlewares: Sequence[spi.Middleware] | None,
    resources: Mapping[str, Any] | None,
    extensions: Mapping[str, spi.ExtensionHandler] | None,
    concurrency: int | None,
    strict_tags: bool,
    validate: bool | None,
) -> bool:
    return bool(
        default_executor is not None
        or executors
        or middlewares is not None
        or resources is not None
        or extensions is not None
        or concurrency is not None
        or strict_tags
        or validate is not None
    )


def _resolve_middleware_override(
    current: tuple[spi.Middleware, ...],
    middlewares: Sequence[spi.Middleware] | EllipsisType,
    validate: bool | EllipsisType,
) -> tuple[spi.Middleware, ...] | None:
    if not isinstance(middlewares, EllipsisType):
        if not isinstance(validate, EllipsisType):
            raise WiringError("Cannot specify both middlewares and validate in with_()")
        return tuple(middlewares)
    if not isinstance(validate, EllipsisType):
        return _toggle_validation_middleware(
            current, validate_bool("validate", validate)
        )
    return None


def _collect_local_updates(
    current_middlewares: tuple[spi.Middleware, ...],
    *,
    default_executor: spi.Executor | None | EllipsisType,
    executors: Sequence[spi.Executor] | EllipsisType,
    middlewares: Sequence[spi.Middleware] | EllipsisType,
    resources: Mapping[str, Any] | None | EllipsisType,
    extensions: Mapping[str, spi.ExtensionHandler] | None | EllipsisType,
    concurrency: int | None | EllipsisType,
    strict_tags: bool | EllipsisType,
    validate: bool | EllipsisType,
) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    resolved_middlewares = _resolve_middleware_override(
        current_middlewares, middlewares, validate
    )
    if resolved_middlewares is not None:
        updates["middlewares"] = resolved_middlewares
    if not isinstance(default_executor, EllipsisType):
        updates["default_executor"] = (
            LocalExecutor() if default_executor is None else default_executor
        )
    if not isinstance(concurrency, EllipsisType):
        updates["concurrency"] = concurrency
    if not isinstance(strict_tags, EllipsisType):
        updates["strict_tags"] = validate_bool("strict_tags", strict_tags)
    if not isinstance(executors, EllipsisType):
        updates["executors"] = tuple(executors)
    if not isinstance(resources, EllipsisType):
        updates["resources"] = EMPTY_MAP if resources is None else resources
    if not isinstance(extensions, EllipsisType):
        updates["extensions"] = EMPTY_MAP if extensions is None else extensions
    return updates


_CURRENT_RUNTIME: ContextVar[Runtime | None] = ContextVar(
    "streamlet_runtime", default=None
)
_RUNTIME_TOKENS: ContextVar[tuple[tuple[Runtime, Token[Runtime | None]], ...]] = (
    ContextVar("streamlet_runtime_tokens", default=())
)
_DEFAULT_RUNTIME: Runtime | None = None


class Runtime:
    """Immutable workflow runtime hosting a :class:`~streamlet.spi.FlowRunner`."""

    __slots__ = ("_runner",)
    _runner: spi.FlowRunner

    @overload
    def __init__(self, runner: spi.FlowRunner) -> None: ...

    @overload
    def __init__(
        self,
        *,
        concurrency: int | None = None,
        resources: Mapping[str, Any] | None = None,
        validate: bool | None = None,
        middlewares: Sequence[spi.Middleware] | None = None,
        executors: Sequence[spi.Executor] = (),
        default_executor: spi.Executor | None = None,
        strict_tags: bool = False,
        extensions: Mapping[str, spi.ExtensionHandler] | None = None,
    ) -> None: ...

    def __init__(
        self,
        runner: spi.FlowRunner | None = None,
        *,
        concurrency: int | None = None,
        resources: Mapping[str, Any] | None = None,
        validate: bool | None = None,
        middlewares: Sequence[spi.Middleware] | None = None,
        executors: Sequence[spi.Executor] = (),
        default_executor: spi.Executor | None = None,
        strict_tags: bool = False,
        extensions: Mapping[str, spi.ExtensionHandler] | None = None,
    ) -> None:
        validated_strict = validate_bool("strict_tags", strict_tags)
        if runner is not None:
            if _has_local_init_options(
                default_executor=default_executor,
                executors=executors,
                middlewares=middlewares,
                resources=resources,
                extensions=extensions,
                concurrency=concurrency,
                strict_tags=validated_strict,
                validate=validate,
            ):
                raise WiringError(
                    "Cannot combine custom FlowRunner with LocalRunner options; "
                    "wrap LocalRunner directly in your FlowRunner instead"
                )
            object.__setattr__(self, "_runner", _validate_runner(runner))
            return

        if middlewares is not None and validate is not None:
            raise WiringError(
                "Cannot specify both middlewares and validate in Runtime()"
            )
        effective_validate = (
            True if validate is None else validate_bool("validate", validate)
        )
        effective_middlewares = (
            default_middlewares(validate=effective_validate)
            if middlewares is None
            else tuple(middlewares)
        )
        local_runner = LocalRunner(
            default_executor=(
                default_executor if default_executor is not None else LocalExecutor()
            ),
            executors=tuple(executors),
            middlewares=effective_middlewares,
            resources=EMPTY_MAP if resources is None else resources,
            extensions=EMPTY_MAP if extensions is None else extensions,
            concurrency=concurrency,
            strict_tags=validated_strict,
        )
        object.__setattr__(self, "_runner", local_runner)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"Runtime is immutable; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"Runtime is immutable; cannot delete {name!r}")

    def __reduce__(self) -> tuple[Any, ...]:
        return (Runtime, (self._runner,))

    @property
    def runner(self) -> spi.FlowRunner:
        """Active Tier-1 :class:`~streamlet.spi.FlowRunner`."""
        return self._runner

    @property
    def default_executor(self) -> spi.Executor | None:
        """Fallback executor when backed by :class:`LocalRunner`, else ``None``."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.default_executor
        return None

    @property
    def executors(self) -> tuple[spi.Executor, ...]:
        """Registered tag-routed executors when backed by :class:`LocalRunner`."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.executors
        return ()

    @property
    def middlewares(self) -> tuple[spi.Middleware, ...]:
        """Explicit middleware stack when backed by :class:`LocalRunner`."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.middlewares
        return ()

    @property
    def resources(self) -> Mapping[str, Any]:
        """Read-only resource mapping when backed by :class:`LocalRunner`."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.resources
        return EMPTY_MAP

    @property
    def extensions(self) -> Mapping[str, spi.ExtensionHandler]:
        """Read-only extension handler mapping when backed by :class:`LocalRunner`."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.extensions
        return EMPTY_MAP

    @property
    def concurrency(self) -> int | None:
        """Configured concurrency cap when backed by :class:`LocalRunner`."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.concurrency
        return None

    @property
    def strict_tags(self) -> bool:
        """Whether unmatched tagged nodes raise :class:`WiringError`."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.strict_tags
        return False

    @overload
    def with_(self, *, runner: spi.FlowRunner) -> Runtime: ...

    @overload
    def with_(
        self,
        *,
        default_executor: spi.Executor | None | EllipsisType = ...,
        executors: Sequence[spi.Executor] | EllipsisType = ...,
        middlewares: Sequence[spi.Middleware] | EllipsisType = ...,
        resources: Mapping[str, Any] | None | EllipsisType = ...,
        extensions: Mapping[str, spi.ExtensionHandler] | None | EllipsisType = ...,
        concurrency: int | None | EllipsisType = ...,
        strict_tags: bool | EllipsisType = ...,
        validate: bool | EllipsisType = ...,
    ) -> Runtime: ...

    def with_(
        self,
        *,
        runner: spi.FlowRunner | EllipsisType = ...,
        default_executor: spi.Executor | None | EllipsisType = ...,
        executors: Sequence[spi.Executor] | EllipsisType = ...,
        middlewares: Sequence[spi.Middleware] | EllipsisType = ...,
        resources: Mapping[str, Any] | None | EllipsisType = ...,
        extensions: Mapping[str, spi.ExtensionHandler] | None | EllipsisType = ...,
        concurrency: int | None | EllipsisType = ...,
        strict_tags: bool | EllipsisType = ...,
        validate: bool | EllipsisType = ...,
    ) -> Runtime:
        """Derive a new immutable :class:`Runtime` overriding selected options."""
        current_mw = (
            self._runner.middlewares if isinstance(self._runner, LocalRunner) else ()
        )
        updates = _collect_local_updates(
            current_mw,
            default_executor=default_executor,
            executors=executors,
            middlewares=middlewares,
            resources=resources,
            extensions=extensions,
            concurrency=concurrency,
            strict_tags=strict_tags,
            validate=validate,
        )
        if not isinstance(runner, EllipsisType):
            if updates:
                raise WiringError(
                    "Cannot combine runner with LocalRunner overrides in with_()"
                )
            return Runtime(runner=_validate_runner(runner))
        if not updates:
            return self
        if not isinstance(self._runner, LocalRunner):
            raise WiringError(
                "Cannot override LocalRunner options on a custom FlowRunner"
            )
        return Runtime(runner=replace(self._runner, **updates))

    def __enter__(self) -> Runtime:
        token = _CURRENT_RUNTIME.set(self)
        _RUNTIME_TOKENS.set((*_RUNTIME_TOKENS.get(), (self, token)))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        tokens = _RUNTIME_TOKENS.get()
        if not tokens:
            raise RuntimeError("Runtime.__exit__() called without matching __enter__()")
        owner, token = tokens[-1]
        if owner is not self:
            raise RuntimeError("Runtime context managers must be exited in LIFO order")
        _RUNTIME_TOKENS.set(tokens[:-1])
        _CURRENT_RUNTIME.reset(token)

    @overload
    async def aexecute(
        self,
        flow: _TypedFlow[OutT_co],
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        flow_timeout: float | None = None,
    ) -> OutT_co: ...

    @overload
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
    ) -> Any: ...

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
            flow_timeout = validate_positive_finite("flow_timeout", flow_timeout)
        compiled = _compile_target(flow)
        effective_run_id = run_id or uuid.uuid4().hex
        effective_flow_name = flow_name or ir.default_flow_name(compiled.expr)
        call_kwargs = freeze_mapping(kwargs, recursive=False)
        call_metadata = freeze_mapping(metadata)
        return await self._runner.arun(
            compiled,
            tuple(args),
            call_kwargs,
            run_id=effective_run_id,
            flow_name=effective_flow_name,
            metadata=call_metadata,
            flow_timeout=flow_timeout,
        )

    @overload
    def execute(
        self,
        flow: _TypedFlow[OutT_co],
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        flow_timeout: float | None = None,
    ) -> OutT_co: ...

    @overload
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
    ) -> Any: ...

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

    @overload
    async def arun(
        self, flow: _TypedFlow[OutT_co], /, *args: Any, **kwargs: Any
    ) -> OutT_co: ...

    @overload
    async def arun(self, flow: FlowLike, /, *args: Any, **kwargs: Any) -> Any: ...

    async def arun(self, flow: FlowLike, /, *args: Any, **kwargs: Any) -> Any:
        """Execute ``flow`` asynchronously forwarding all business arguments."""
        return await self.aexecute(flow, args=args, kwargs=kwargs)

    @overload
    def run(
        self, flow: _TypedFlow[OutT_co], /, *args: Any, **kwargs: Any
    ) -> OutT_co: ...

    @overload
    def run(self, flow: FlowLike, /, *args: Any, **kwargs: Any) -> Any: ...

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
