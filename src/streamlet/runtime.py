"""Layer 8: Composition Root — Runtime facade, default stack, and weak cache.

:class:`Runtime` is the single Composition Root of Streamlet: it is the only
module that wires concrete default implementations (:class:`LocalRunner`,
:class:`LocalExecutor`, :class:`MemoryStore`, :class:`CloudPickleSerializer`,
and core middlewares via :func:`default_middlewares`: :class:`FallbackMiddleware`,
:class:`RetryMiddleware`, :class:`PydanticValidationMiddleware`, and
:class:`TimeoutMiddleware`, with :class:`LoggingMiddleware` available on
demand). Opt-in stateful plugins (:class:`RunTrackerMiddleware` and
:class:`CheckpointMiddleware`) are never loaded by default and must be mounted
explicitly via ``middlewares=default_middlewares(before_retry=[...])``.
"""

from __future__ import annotations

import functools
import threading
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import replace
from types import EllipsisType, TracebackType
from typing import Any, Final, TypeAlias, TypeVar, overload

import anyio

from streamlet import _helpers, _session, compiler, nodes
from streamlet._helpers import EMPTY_MAPPING
from streamlet.compiler import _CachedPlan
from streamlet.exceptions import FlowDefinitionError
from streamlet.executors import LocalExecutor, NodeExecutor
from streamlet.nodes import AnyNode, CompiledFlow, Flow
from streamlet.nodes.tree import _as_node
from streamlet.plugins import (
    FallbackMiddleware,
    Middleware,
    PydanticValidationMiddleware,
    RetryMiddleware,
    TimeoutMiddleware,
)
from streamlet.runners import FlowRunner, LocalRunner
from streamlet.serializers import CloudPickleSerializer, Serializer
from streamlet.storage import MemoryStore, StateStore

OutT_co = TypeVar("OutT_co", covariant=True)


# --- Default Middleware Stack (Composition Root) ---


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


# --- Public Runtime Facade ---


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
        resources: Mapping[str, Any] | None = None,
        validate: bool | None = None,
        middlewares: Sequence[Middleware] | None = None,
        executors: Sequence[NodeExecutor] = (),
        default_executor: NodeExecutor | None = None,
        strict_tags: bool = False,
        store: StateStore | None = None,
        serializer: Serializer | None = None,
    ) -> None: ...

    def __init__(
        self,
        runner: FlowRunner | None = None,
        *,
        concurrency: int | None = None,
        resources: Mapping[str, Any] | None = None,
        validate: bool | None = None,
        middlewares: Sequence[Middleware] | None = None,
        executors: Sequence[NodeExecutor] = (),
        default_executor: NodeExecutor | None = None,
        strict_tags: bool = False,
        store: StateStore | None = None,
        serializer: Serializer | None = None,
    ) -> None:
        validated_strict = _helpers.validate_bool("strict_tags", strict_tags)
        if runner is not None:
            has_local_options = (
                any(
                    option is not None
                    for option in (
                        default_executor,
                        middlewares,
                        resources,
                        concurrency,
                        validate,
                        store,
                        serializer,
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
        effective_store = _validate_store(store)
        effective_serializer = _validate_serializer(serializer)
        local_runner = LocalRunner(
            default_executor=(
                default_executor if default_executor is not None else LocalExecutor()
            ),
            executors=tuple(executors),
            middlewares=effective_middlewares,
            resources=EMPTY_MAPPING if resources is None else resources,
            concurrency=concurrency,
            strict_tags=validated_strict,
            store=effective_store,
            serializer=effective_serializer,
        )
        object.__setattr__(self, "_runner", local_runner)

    @overload
    def run(self, flow: Flow[OutT_co], /, *args: Any, **kwargs: Any) -> OutT_co: ...

    @overload
    def run(self, flow: FlowLike, /, *args: Any, **kwargs: Any) -> Any: ...

    def run(self, flow: FlowLike, /, *args: Any, **kwargs: Any) -> Any:
        """Execute ``flow`` synchronously forwarding all business arguments."""
        return self.run_with(flow, args=args, kwargs=kwargs)

    @overload
    async def arun(
        self, flow: Flow[OutT_co], /, *args: Any, **kwargs: Any
    ) -> OutT_co: ...

    @overload
    async def arun(self, flow: FlowLike, /, *args: Any, **kwargs: Any) -> Any: ...

    async def arun(self, flow: FlowLike, /, *args: Any, **kwargs: Any) -> Any:
        """Execute ``flow`` asynchronously forwarding all business arguments."""
        return await self.arun_with(flow, args=args, kwargs=kwargs)

    @overload
    def run_with(
        self,
        flow: Flow[OutT_co],
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> OutT_co: ...

    @overload
    def run_with(
        self,
        flow: FlowLike,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Any: ...

    def run_with(
        self,
        flow: FlowLike,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Any:
        """Compile and execute ``flow`` synchronously with explicit run options."""
        coro_factory = functools.partial(
            self.arun_with,
            flow,
            args,
            kwargs,
            run_id=run_id,
            flow_name=flow_name,
            metadata=metadata,
        )
        return _run_sync(coro_factory)

    @overload
    async def arun_with(
        self,
        flow: Flow[OutT_co],
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> OutT_co: ...

    @overload
    async def arun_with(
        self,
        flow: FlowLike,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Any: ...

    async def arun_with(
        self,
        flow: FlowLike,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Any:
        """Compile and execute ``flow`` asynchronously with explicit run options."""
        if isinstance(args, (str, bytes, bytearray)):
            raise TypeError(
                f"args must be a sequence of arguments (e.g. args=({args!r},)), "
                f"not {type(args).__name__}"
            )
        compiled = _ensure_compiled(flow)
        effective_run_id = run_id or uuid.uuid4().hex
        effective_flow_name = flow_name or nodes.default_flow_name(compiled.root)
        call_kwargs = _helpers.freeze_mapping(kwargs, recursive=False)
        call_metadata = _helpers.freeze_mapping(metadata)
        return await self._runner.arun(
            compiled,
            tuple(args),
            call_kwargs,
            run_id=effective_run_id,
            flow_name=effective_flow_name,
            metadata=call_metadata,
        )

    @overload
    def override(self, *, runner: FlowRunner) -> Runtime: ...

    @overload
    def override(
        self,
        *,
        concurrency: int | None | EllipsisType = ...,
        resources: Mapping[str, Any] | None | EllipsisType = ...,
        validate: bool | EllipsisType = ...,
        middlewares: Sequence[Middleware] | EllipsisType = ...,
        executors: Sequence[NodeExecutor] | EllipsisType = ...,
        default_executor: NodeExecutor | None | EllipsisType = ...,
        strict_tags: bool | EllipsisType = ...,
        store: StateStore | None | EllipsisType = ...,
        serializer: Serializer | None | EllipsisType = ...,
    ) -> Runtime: ...

    def override(
        self,
        *,
        runner: FlowRunner | EllipsisType = ...,
        concurrency: int | None | EllipsisType = ...,
        resources: Mapping[str, Any] | None | EllipsisType = ...,
        validate: bool | EllipsisType = ...,
        middlewares: Sequence[Middleware] | EllipsisType = ...,
        executors: Sequence[NodeExecutor] | EllipsisType = ...,
        default_executor: NodeExecutor | None | EllipsisType = ...,
        strict_tags: bool | EllipsisType = ...,
        store: StateStore | None | EllipsisType = ...,
        serializer: Serializer | None | EllipsisType = ...,
    ) -> Runtime:
        """Derive a new immutable :class:`Runtime` overriding selected options."""
        current_middlewares = (
            self._runner.middlewares if isinstance(self._runner, LocalRunner) else ()
        )
        updates = _build_local_updates(
            current_middlewares,
            middlewares,
            validate,
            {
                "default_executor": default_executor,
                "concurrency": concurrency,
                "strict_tags": strict_tags,
                "executors": executors,
                "resources": resources,
                "store": store,
                "serializer": serializer,
            },
        )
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
    def default_executor(self) -> NodeExecutor | None:
        """Fallback executor when backed by :class:`LocalRunner`, else ``None``."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.default_executor
        return None

    @property
    def executors(self) -> tuple[NodeExecutor, ...]:
        """Registered tag-routed executors when backed by :class:`LocalRunner`."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.executors
        return ()

    @property
    def middlewares(self) -> tuple[Middleware, ...]:
        """Explicit middleware stack when backed by :class:`LocalRunner`."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.middlewares
        return ()

    @property
    def resources(self) -> Mapping[str, Any]:
        """Read-only resource mapping when backed by :class:`LocalRunner`."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.resources
        return EMPTY_MAPPING

    @property
    def concurrency(self) -> int | None:
        """Configured concurrency cap when backed by :class:`LocalRunner`."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.concurrency
        return None

    @property
    def strict_tags(self) -> bool:
        """Whether unmatched tagged nodes raise :class:`FlowDefinitionError`."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.strict_tags
        return False

    @property
    def store(self) -> StateStore | None:
        """Configured :class:`~streamlet.storage.StateStore` backing ``ctx.state``."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.store
        return None

    @property
    def serializer(self) -> Serializer | None:
        """Configured :class:`~streamlet.serializers.Serializer` for this runtime."""
        if isinstance(self._runner, LocalRunner):
            return self._runner.serializer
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


# --- Identity-Keyed Weak Flow Compile Cache & Internal Helpers ---


FlowLike: TypeAlias = Flow[Any] | CompiledFlow

_COMPILE_CACHE_MAXSIZE: Final[int] = 4096


class _WeakFlowCache:
    """Thread-safe bounded identity-keyed weak cache holding detached plans.

    Keying by ``id(root)`` with a ``weakref.ref`` identity check prevents strong
    reference cycles (``CompiledFlow`` -> ``root`` -> closure -> ``root``) so
    temporary flows are reclaimed immediately by GC once out of scope.
    """

    __slots__ = ("_entries", "_lock", "_maxsize")

    def __init__(self, *, maxsize: int = _COMPILE_CACHE_MAXSIZE) -> None:
        self._entries: OrderedDict[int, tuple[weakref.ref[AnyNode], _CachedPlan]] = (
            OrderedDict()
        )
        self._lock = threading.RLock()
        self._maxsize = maxsize

    def get_or_compile(self, flow: Flow[Any]) -> CompiledFlow:
        root = _as_node(flow)
        key = id(root)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry[0]() is root:
                self._entries.move_to_end(key)
                return entry[1].materialize(root)
        plan = compiler._compile_plan(root)

        def _evict(dead_ref: weakref.ref[AnyNode], entry_key: int = key) -> None:
            with self._lock:
                current = self._entries.get(entry_key)
                if current is not None and current[0] is dead_ref:
                    self._entries.pop(entry_key, None)

        ref = weakref.ref(root, _evict)
        with self._lock:
            self._entries.pop(key, None)
            self._entries[key] = (ref, plan)
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)
        return plan.materialize(root)


_COMPILE_CACHE: Final[_WeakFlowCache] = _WeakFlowCache()

_CURRENT_RUNTIME: ContextVar[Runtime | None] = ContextVar(
    "streamlet_runtime", default=None
)
_ACTIVE_RUNTIME_STACK: ContextVar[tuple[tuple[Runtime, Token[Runtime | None]], ...]] = (
    ContextVar("streamlet_active_runtime_stack", default=())
)
_DEFAULT_RUNTIME: Runtime | None = None


def _ensure_compiled(flow: Any) -> CompiledFlow:
    if isinstance(flow, CompiledFlow):
        return flow
    if isinstance(flow, Flow):
        return _COMPILE_CACHE.get_or_compile(flow)
    if callable(flow):
        name = getattr(flow, "__name__", None) or type(flow).__name__
        raise FlowDefinitionError(
            f"Expected Flow or CompiledFlow; got plain callable {name!r} "
            "(hint: wrap it with @node first)"
        )
    raise FlowDefinitionError(
        f"Expected Flow or CompiledFlow; got {type(flow).__name__}"
    )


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


def _validate_serializer(serializer: Any) -> Serializer:
    if serializer is None:
        return CloudPickleSerializer()
    if not isinstance(serializer, Serializer):
        raise TypeError(
            f"serializer must implement Serializer, got {type(serializer).__name__}"
        )
    return serializer


def _toggle_validation_middleware(
    current: tuple[Middleware, ...], validate: bool
) -> tuple[Middleware, ...]:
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


def _resolve_middleware_override(
    current: tuple[Middleware, ...],
    middlewares: Sequence[Middleware] | EllipsisType,
    validate: bool | EllipsisType,
) -> tuple[Middleware, ...] | None:
    if not isinstance(middlewares, EllipsisType):
        if not isinstance(validate, EllipsisType):
            raise FlowDefinitionError(
                "Cannot specify both middlewares and validate in override()"
            )
        return tuple(middlewares)
    if not isinstance(validate, EllipsisType):
        return _toggle_validation_middleware(
            current, _helpers.validate_bool("validate", validate)
        )
    return None


def _build_local_updates(
    current_middlewares: tuple[Middleware, ...],
    middlewares: Sequence[Middleware] | EllipsisType,
    validate: bool | EllipsisType,
    raw_fields: Mapping[str, Any],
) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    resolved_middlewares = _resolve_middleware_override(
        current_middlewares, middlewares, validate
    )
    if resolved_middlewares is not None:
        updates["middlewares"] = resolved_middlewares
    normalizers: dict[str, Callable[[Any], Any]] = {
        "default_executor": lambda val: LocalExecutor() if val is None else val,
        "concurrency": lambda val: val,
        "strict_tags": lambda val: _helpers.validate_bool("strict_tags", val),
        "executors": tuple,
        "resources": lambda val: EMPTY_MAPPING if val is None else val,
        "store": _validate_store,
        "serializer": _validate_serializer,
    }
    for key, value in raw_fields.items():
        if not isinstance(value, EllipsisType):
            updates[key] = normalizers[key](value)
    return updates


_session.register_hooks(
    get_runtime=current_runtime,
    compile_flow=_COMPILE_CACHE.get_or_compile,
)


__all__ = ["Runtime", "current_runtime", "default_middlewares"]
