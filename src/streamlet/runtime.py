"""Layer 8: Composition Root — Runtime facade and default middleware stack.

:class:`Runtime` is the single Composition Root of Streamlet: it is the only
module that wires concrete default implementations (:class:`LocalRunner`,
:class:`LocalExecutor`, :class:`MemoryStore`, and core middlewares via
:func:`default_middlewares`: :class:`FallbackMiddleware`,
:class:`RetryMiddleware`, :class:`PydanticValidationMiddleware`, and
:class:`TimeoutMiddleware`, with :class:`LoggingMiddleware` available on
demand). Opt-in stateful plugins (:class:`RunTrackerMiddleware` and
:class:`CheckpointMiddleware`) are never loaded by default and must be mounted
explicitly via ``middlewares=default_middlewares(before_retry=[...])``.
"""

from __future__ import annotations

import functools
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import replace
from types import EllipsisType, TracebackType
from typing import Any, TypeVar, cast, overload

import anyio

from streamlet import _helpers, _session, nodes
from streamlet.exceptions import FlowDefinitionError
from streamlet.executors import LocalExecutor, NodeExecutor
from streamlet.nodes import Flow
from streamlet.plugins import (
    FallbackMiddleware,
    Middleware,
    PydanticValidationMiddleware,
    RetryMiddleware,
    TimeoutMiddleware,
)
from streamlet.runners import FlowRunner, LocalRunner
from streamlet.storage import MemoryStore, StateStore

OutT_co = TypeVar("OutT_co", covariant=True)


def default_middlewares(
    before_retry: Sequence[Middleware] = (),
    per_attempt: Sequence[Middleware] = (),
    *,
    validate: bool = True,
) -> tuple[Middleware, ...]:
    """Build the default explicit layered middleware stack in outer-to-inner order.

    Default order:
    ``(*before_retry, FallbackMiddleware(), RetryMiddleware(), *per_attempt,
    [PydanticValidationMiddleware()], TimeoutMiddleware())``.

    Opt-in middlewares (:class:`~streamlet.plugins.LoggingMiddleware`,
    :class:`~streamlet.plugins.RunTrackerMiddleware`,
    :class:`~streamlet.plugins.CheckpointMiddleware`) are never enabled by
    default; pass them via ``before_retry`` or ``per_attempt``.
    """
    stack: list[Middleware] = [
        *before_retry,
        FallbackMiddleware(),
        RetryMiddleware(),
        *per_attempt,
    ]
    if _helpers.validate_bool("validate", validate):
        stack.append(PydanticValidationMiddleware())
    stack.append(TimeoutMiddleware())
    return tuple(stack)


class Runtime:
    """Immutable workflow runtime hosting a :class:`~streamlet.runners.FlowRunner`."""

    __slots__ = ("_runner",)
    _runner: FlowRunner

    @overload
    def __init__(self, runner: FlowRunner) -> None: ...

    @overload
    def __init__(
        self,
        *,
        concurrency: int | None = None,
        validate: bool | None = None,
        middlewares: Sequence[Middleware] | None = None,
        executors: Sequence[NodeExecutor] = (),
        default_executor: NodeExecutor | None = None,
        strict_tags: bool = False,
        store: StateStore | None = None,
    ) -> None: ...

    def __init__(
        self,
        runner: FlowRunner | None = None,
        *,
        concurrency: int | None = None,
        validate: bool | None = None,
        middlewares: Sequence[Middleware] | None = None,
        executors: Sequence[NodeExecutor] = (),
        default_executor: NodeExecutor | None = None,
        strict_tags: bool = False,
        store: StateStore | None = None,
    ) -> None:
        validated_strict = _helpers.validate_bool("strict_tags", strict_tags)
        if runner is not None:
            has_local_options = (
                any(
                    option is not None
                    for option in (
                        default_executor,
                        middlewares,
                        concurrency,
                        validate,
                        store,
                    )
                )
                or bool(executors)
                or validated_strict
            )
            if has_local_options:
                raise FlowDefinitionError(
                    "Cannot combine custom FlowRunner with LocalRunner options; "
                    "wrap LocalRunner directly in your FlowRunner instead"
                )
            object.__setattr__(self, "_runner", _validate_runner(runner))
            return

        if middlewares is not None and validate is not None:
            raise FlowDefinitionError(
                "Cannot specify both middlewares and validate in Runtime()"
            )
        effective_validate = (
            True if validate is None else _helpers.validate_bool("validate", validate)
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
            concurrency=concurrency,
            strict_tags=validated_strict,
            store=_validate_store(store),
        )
        object.__setattr__(self, "_runner", local_runner)

    def run(self, flow: Flow[OutT_co], /, *args: Any, **kwargs: Any) -> OutT_co:
        """Execute ``flow`` synchronously forwarding all business arguments."""
        return self.run_with(flow, args=args, kwargs=kwargs)

    async def arun(self, flow: Flow[OutT_co], /, *args: Any, **kwargs: Any) -> OutT_co:
        """Execute ``flow`` asynchronously forwarding all business arguments."""
        return await self.arun_with(flow, args=args, kwargs=kwargs)

    def run_with(
        self,
        flow: Flow[OutT_co],
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> OutT_co:
        """Execute ``flow`` synchronously with explicit run options."""
        coro_factory = functools.partial(
            self.arun_with,
            flow,
            args,
            kwargs,
            run_id=run_id,
            flow_name=flow_name,
            metadata=metadata,
        )
        return cast(OutT_co, _run_sync(coro_factory))

    async def arun_with(
        self,
        flow: Flow[OutT_co],
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> OutT_co:
        """Execute ``flow`` asynchronously with explicit run options."""
        if isinstance(args, (str, bytes, bytearray)):
            raise TypeError(
                f"args must be a sequence of arguments (e.g. args=({args!r},)), "
                f"not {type(args).__name__}"
            )
        checked_flow = _validate_flow(flow)
        effective_run_id = run_id or uuid.uuid4().hex
        effective_flow_name = flow_name or nodes.default_flow_name(checked_flow)
        call_kwargs = _helpers.freeze_mapping(kwargs, recursive=False)
        call_metadata = _helpers.freeze_mapping(metadata)
        return cast(
            OutT_co,
            await self._runner.arun(
                checked_flow,
                tuple(args),
                call_kwargs,
                run_id=effective_run_id,
                flow_name=effective_flow_name,
                metadata=call_metadata,
            ),
        )

    @overload
    def override(self, *, runner: FlowRunner) -> Runtime: ...

    @overload
    def override(
        self,
        *,
        concurrency: int | None | EllipsisType = ...,
        middlewares: Sequence[Middleware] | EllipsisType = ...,
        executors: Sequence[NodeExecutor] | EllipsisType = ...,
        default_executor: NodeExecutor | None | EllipsisType = ...,
        strict_tags: bool | EllipsisType = ...,
        store: StateStore | None | EllipsisType = ...,
    ) -> Runtime: ...

    def override(
        self,
        *,
        runner: FlowRunner | EllipsisType = ...,
        concurrency: int | None | EllipsisType = ...,
        middlewares: Sequence[Middleware] | EllipsisType = ...,
        executors: Sequence[NodeExecutor] | EllipsisType = ...,
        default_executor: NodeExecutor | None | EllipsisType = ...,
        strict_tags: bool | EllipsisType = ...,
        store: StateStore | None | EllipsisType = ...,
    ) -> Runtime:
        """Derive a new immutable :class:`Runtime` overriding selected options."""
        updates: dict[str, Any] = {}
        if not isinstance(concurrency, EllipsisType):
            updates["concurrency"] = concurrency
        if not isinstance(middlewares, EllipsisType):
            updates["middlewares"] = tuple(middlewares)
        if not isinstance(executors, EllipsisType):
            updates["executors"] = tuple(executors)
        if not isinstance(default_executor, EllipsisType):
            updates["default_executor"] = (
                LocalExecutor() if default_executor is None else default_executor
            )
        if not isinstance(strict_tags, EllipsisType):
            updates["strict_tags"] = _helpers.validate_bool("strict_tags", strict_tags)
        if not isinstance(store, EllipsisType):
            updates["store"] = _validate_store(store)
        if not isinstance(runner, EllipsisType):
            if updates:
                raise FlowDefinitionError(
                    "Cannot combine runner with LocalRunner overrides in override()"
                )
            return Runtime(runner=_validate_runner(runner))
        if not updates:
            return self
        if not isinstance(self._runner, LocalRunner):
            raise FlowDefinitionError(
                "Cannot override LocalRunner options on a custom FlowRunner"
            )
        return Runtime(runner=replace(self._runner, **updates))

    @property
    def runner(self) -> FlowRunner:
        """Active :class:`~streamlet.runners.FlowRunner`."""
        return self._runner

    @property
    def store(self) -> StateStore | None:
        """Configured :class:`~streamlet.storage.StateStore` backing ``ctx.state``."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.store
        return None

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"Runtime is immutable; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"Runtime is immutable; cannot delete {name!r}")

    def __reduce__(self) -> tuple[Any, ...]:
        return (Runtime, (self._runner,))

    def __enter__(self) -> Runtime:
        token = _CURRENT_RUNTIME.set(self)
        _ACTIVE_RUNTIME_STACK.set((*_ACTIVE_RUNTIME_STACK.get(), (self, token)))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        stack = _ACTIVE_RUNTIME_STACK.get()
        if not stack:
            raise RuntimeError("Runtime.__exit__() called without matching __enter__()")
        owner, token = stack[-1]
        if owner is not self:
            raise RuntimeError("Runtime context managers must be exited in LIFO order")
        _ACTIVE_RUNTIME_STACK.set(stack[:-1])
        _CURRENT_RUNTIME.reset(token)


def current_runtime() -> Runtime:
    """Return the active ``with rt:`` :class:`Runtime`, or a cached default."""
    active = _CURRENT_RUNTIME.get()
    if active is not None:
        return active
    global _DEFAULT_RUNTIME
    if _DEFAULT_RUNTIME is None:
        _DEFAULT_RUNTIME = Runtime()
    return _DEFAULT_RUNTIME


# --- Private Runtime Helpers ---


_CURRENT_RUNTIME: ContextVar[Runtime | None] = ContextVar(
    "streamlet_runtime", default=None
)
_ACTIVE_RUNTIME_STACK: ContextVar[tuple[tuple[Runtime, Token[Runtime | None]], ...]] = (
    ContextVar("streamlet_active_runtime_stack", default=())
)
_DEFAULT_RUNTIME: Runtime | None = None


def _validate_flow(flow: Any) -> Flow[Any]:
    if isinstance(flow, Flow):
        return flow
    if callable(flow):
        name = getattr(flow, "__name__", None) or type(flow).__name__
        raise FlowDefinitionError(
            f"Expected Flow; got plain callable {name!r} "
            "(hint: wrap it with @node first)"
        )
    raise FlowDefinitionError(f"Expected Flow; got {type(flow).__name__}")


def _run_sync(func: Callable[[], Awaitable[Any]]) -> Any:
    try:
        anyio.get_cancelled_exc_class()
        in_loop = True
    except RuntimeError:
        in_loop = False
    if in_loop:
        raise FlowDefinitionError(
            "Cannot call sync Runtime.run()/run_with() inside a running event loop; "
            "use arun()/arun_with()"
        )
    return anyio.run(func)


def _validate_runner(runner: Any) -> FlowRunner:
    if not isinstance(runner, FlowRunner):
        raise TypeError("runner must implement FlowRunner")
    return runner


def _validate_store(store: Any) -> StateStore:
    if store is None:
        return MemoryStore()
    if not isinstance(store, StateStore):
        raise TypeError(f"store must implement StateStore, got {type(store).__name__}")
    return store


_session.register_runtime_hook(current_runtime)


__all__ = ["Runtime", "current_runtime", "default_middlewares"]
