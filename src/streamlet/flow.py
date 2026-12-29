"""Layer 9: User-facing Flow/Node wrappers, flow builders, and @node decorator."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from typing import (
    Any,
    Final,
    Generic,
    Literal,
    ParamSpec,
    Protocol,
    TypeVar,
    cast,
    overload,
)

from streamlet import _helpers, _route_key, steps
from streamlet._helpers import EMPTY_MAPPING
from streamlet.compiler import CompiledFlow, compile_flow
from streamlet.exceptions import FlowDefinitionError
from streamlet.plugins import Result
from streamlet.runtime import current_runtime
from streamlet.steps import FlowStep, NodeSpec, OutputRef, RetryPolicy

P = ParamSpec("P")
R = TypeVar("R")
R_co = TypeVar("R_co", covariant=True)
OutT = TypeVar("OutT")
OutT_co = TypeVar("OutT_co", covariant=True)
_NextT = TypeVar("_NextT")
_AltT = TypeVar("_AltT")
_T1 = TypeVar("_T1")
_T2 = TypeVar("_T2")
_T3 = TypeVar("_T3")
_T4 = TypeVar("_T4")
_T5 = TypeVar("_T5")
_T6 = TypeVar("_T6")


# --- Public Flow & Node Wrappers ---


class Flow(Generic[OutT_co]):
    """Immutable declarative workflow wrapper around a :data:`FlowStep`."""

    __slots__ = ("_step", "_compiled")
    _step: FlowStep
    _compiled: CompiledFlow | None
    _is_streamlet_flow: Final[bool] = True

    def __init__(self, step: FlowStep) -> None:
        if not isinstance(step, steps.STEP_TYPES):
            raise FlowDefinitionError(
                f"Flow expects a FlowStep, got {type(step).__name__!r}"
            )
        object.__setattr__(self, "_step", step)
        object.__setattr__(self, "_compiled", None)

    @property
    def step(self) -> FlowStep:
        """Return the underlying immutable workflow step."""
        return self._step

    @property
    def output(self) -> OutputRef:
        """Return an :class:`OutputRef` referencing this step's output."""
        return OutputRef(self._step)

    def compile(self) -> CompiledFlow:
        """Statically compile and validate this flow into a :class:`CompiledFlow`."""
        compiled = self._compiled
        if compiled is None:
            compiled = compile_flow(self._step)
            object.__setattr__(self, "_compiled", compiled)
        return compiled

    def run(self, /, *args: Any, **kwargs: Any) -> OutT_co:
        """Execute synchronously via the active :class:`Runtime`."""
        return current_runtime().run(self, *args, **kwargs)

    async def arun(self, /, *args: Any, **kwargs: Any) -> OutT_co:
        """Execute asynchronously via the active :class:`Runtime`."""
        return await current_runtime().arun(self, *args, **kwargs)

    def run_with(
        self,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        flow_timeout: float | None = None,
    ) -> OutT_co:
        """Execute synchronously via the active :class:`Runtime` with run options."""
        return current_runtime().run_with(
            self,
            args=args,
            kwargs=kwargs,
            run_id=run_id,
            flow_name=flow_name,
            metadata=metadata,
            flow_timeout=flow_timeout,
        )

    async def arun_with(
        self,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        flow_timeout: float | None = None,
    ) -> OutT_co:
        """Execute asynchronously via the active :class:`Runtime` with run options."""
        return await current_runtime().arun_with(
            self,
            args=args,
            kwargs=kwargs,
            run_id=run_id,
            flow_name=flow_name,
            metadata=metadata,
            flow_timeout=flow_timeout,
        )

    @overload
    def __rshift__(self, other: Flow[_NextT]) -> Flow[_NextT]: ...

    @overload
    def __rshift__(self, other: Mapping[Any, Flow[_NextT]]) -> Flow[_NextT]: ...

    @overload
    def __rshift__(self, other: list[Any] | Mapping[Any, Any]) -> Flow[Any]: ...

    def __rshift__(self, other: Any) -> Flow[Any]:
        return Flow(
            steps.flatten_sequence(self._step, _to_step(other, allow_route=True))
        )

    def __rrshift__(self, other: list[Any]) -> Flow[OutT_co]:
        return Flow(steps.flatten_sequence(_to_step(other), self._step))

    @overload
    def __or__(self, other: Flow[_AltT]) -> Flow[OutT_co | _AltT]: ...

    @overload
    def __or__(self, other: Mapping[Any, Flow[_AltT]]) -> Flow[OutT_co | _AltT]: ...

    @overload
    def __or__(self, other: list[Any] | Mapping[Any, Any]) -> Flow[Any]: ...

    def __or__(self, other: Any) -> Flow[Any]:
        return Flow(_to_catch(self._step, other))

    def __ror__(self, other: list[Any]) -> Flow[Any]:
        return Flow(steps.CatchStep(primary=_to_step(other), default=self._step))

    def __mul__(self, count: int) -> Flow[OutT_co]:
        return Flow(
            steps.LoopStep(body=self._step, max_steps=_validate_repeat_count(count))
        )

    def __rmul__(self, count: int) -> Flow[OutT_co]:
        return self.__mul__(count)

    def __call__(self, /, *args: Any, **kwargs: Any) -> Flow[OutT_co]:
        """Declaratively pre-fill arguments onto this workflow's entry step."""
        return Flow(steps.BoundStep(self._step, args=args, kwargs=kwargs))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(
            f"{type(self).__name__} is immutable; cannot delete {name!r}"
        )

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Flow):
            return self._step == other._step
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._step)

    def __reduce__(self) -> tuple[Any, ...]:
        return (Flow, (self._step,))

    def __repr__(self) -> str:
        return f"Flow({_format_step(self._step)})"


class Node(Flow[R_co], Generic[P, R_co]):
    """Immutable leaf workflow node wrapping a Python callable."""

    __slots__ = ("_spec",)
    _spec: NodeSpec

    def __init__(self, spec: NodeSpec) -> None:
        super().__init__(steps.NodeStep(spec))
        object.__setattr__(self, "_spec", spec)

    @property
    def spec(self) -> NodeSpec:
        """Return the underlying immutable :class:`NodeSpec`."""
        return self._spec

    @property
    def fn(self) -> Callable[P, Any]:
        """Return the original wrapped Python callable."""
        return cast(Callable[P, Any], self._spec.fn)

    @property
    def id(self) -> str:
        """Return the deterministic node identifier."""
        return self._spec.id

    @property
    def name(self) -> str:
        """Return the logical display and step-path node name."""
        return self._spec.name

    @property
    def discard_output(self) -> bool:
        """Return whether this node discards its return value from the pipe."""
        return self._spec.discard_output

    @property
    def metadata(self) -> Mapping[str, Any]:
        """Return the frozen node metadata mapping."""
        return self._spec.metadata

    def run(self, /, *args: P.args, **kwargs: P.kwargs) -> R_co:
        """Execute synchronously via the active :class:`Runtime`."""
        return current_runtime().run(self, *args, **kwargs)

    async def arun(self, /, *args: P.args, **kwargs: P.kwargs) -> R_co:
        """Execute asynchronously via the active :class:`Runtime`."""
        return await current_runtime().arun(self, *args, **kwargs)

    def __reduce__(self) -> tuple[Any, ...]:
        return (Node, (self._spec,))

    def __repr__(self) -> str:
        return f"Node({self._spec.id!r})"


# --- Flow Builders ---


@overload
def parallel(branch1: Flow[_T1], /) -> Flow[tuple[_T1]]: ...


@overload
def parallel(branch1: Flow[_T1], branch2: Flow[_T2], /) -> Flow[tuple[_T1, _T2]]: ...


@overload
def parallel(
    branch1: Flow[_T1], branch2: Flow[_T2], branch3: Flow[_T3], /
) -> Flow[tuple[_T1, _T2, _T3]]: ...


@overload
def parallel(
    branch1: Flow[_T1], branch2: Flow[_T2], branch3: Flow[_T3], branch4: Flow[_T4], /
) -> Flow[tuple[_T1, _T2, _T3, _T4]]: ...


@overload
def parallel(
    branch1: Flow[_T1],
    branch2: Flow[_T2],
    branch3: Flow[_T3],
    branch4: Flow[_T4],
    branch5: Flow[_T5],
    /,
) -> Flow[tuple[_T1, _T2, _T3, _T4, _T5]]: ...


@overload
def parallel(
    branch1: Flow[_T1],
    branch2: Flow[_T2],
    branch3: Flow[_T3],
    branch4: Flow[_T4],
    branch5: Flow[_T5],
    branch6: Flow[_T6],
    /,
) -> Flow[tuple[_T1, _T2, _T3, _T4, _T5, _T6]]: ...


@overload
def parallel(
    branch1: Flow[Any] | list[Any], /, *branches: Flow[Any] | list[Any]
) -> Flow[tuple[Any, ...]]: ...


def parallel(*branches: Flow[Any] | list[Any]) -> Flow[tuple[Any, ...]]:
    """Run multiple branches concurrently and collect their outputs as a tuple."""
    if not branches:
        raise FlowDefinitionError("parallel() requires at least one branch")
    return Flow(
        steps.ParallelStep(branches=tuple(_to_step(branch) for branch in branches))
    )


@overload
def each(body: Flow[OutT], *, concurrency: int | None = None) -> Flow[list[OutT]]: ...


@overload
def each(body: list[Any], *, concurrency: int | None = None) -> Flow[list[Any]]: ...


def each(
    body: Flow[Any] | list[Any], *, concurrency: int | None = None
) -> Flow[list[Any]]:
    """Apply ``body`` concurrently to each element of an upstream iterable."""
    return Flow(steps.EachStep(body=_to_step(body), concurrency=concurrency))


@overload
def route(
    branches: Mapping[Any, Flow[OutT]],
    *,
    default: None = None,
) -> Flow[OutT]: ...


@overload
def route(
    branches: Mapping[Any, Flow[OutT]],
    *,
    default: Flow[_AltT] | None,
) -> Flow[OutT | _AltT]: ...


@overload
def route(
    branches: Mapping[Any, Flow[Any] | list[Any]],
    *,
    default: Flow[Any] | list[Any] | None = None,
) -> Flow[Any]: ...


def route(
    branches: Mapping[Any, Flow[Any] | list[Any]],
    *,
    default: Flow[Any] | list[Any] | None = None,
) -> Flow[Any]:
    """Construct a conditional routing :class:`Flow` keyed by upstream output."""
    return Flow(_mapping_to_route(branches, default=default))


@overload
def loop(
    body: Flow[OutT],
    *,
    until: Callable[[OutT], Any] | None = None,
    max_steps: int = 100,
) -> Flow[OutT]: ...


@overload
def loop(
    body: list[Any], *, until: Callable[[Any], Any] | None = None, max_steps: int = 100
) -> Flow[Any]: ...


def loop(
    body: Flow[Any] | list[Any],
    *,
    until: Callable[[Any], Any] | None = None,
    max_steps: int = 100,
) -> Flow[Any]:
    """Repeat ``body`` up to ``max_steps`` times, stopping when ``until`` holds."""
    return Flow(steps.LoopStep(body=_to_step(body), max_steps=max_steps, until=until))


@overload
def safe(target: Flow[OutT]) -> Flow[Result[OutT]]: ...


@overload
def safe(target: list[Any]) -> Flow[Result[Any]]: ...


def safe(target: Flow[Any] | list[Any]) -> Flow[Result[Any]]:
    """Wrap ``target`` so normal returns or exceptions resolve to :class:`Result`."""
    return Flow(steps.SafeStep(step=_to_step(target)))


@overload
def alias(name: str, target: Flow[OutT]) -> Flow[OutT]: ...


@overload
def alias(name: str, target: list[Any]) -> Flow[Any]: ...


def alias(name: str, target: Flow[Any] | list[Any]) -> Flow[Any]:
    """Attach a ``name`` to ``target`` for unambiguous ``.output`` references."""
    return Flow(steps.AliasStep(alias=name, step=_to_step(target)))


def custom_step(
    kind: str,
    name: str,
    *,
    config: Mapping[str, Any] | None = None,
    children: Sequence[Flow[Any] | list[Any]] = (),
    pipe_out: Literal["single", "empty"] = "single",
    child_pipe: Literal["inherit", "single", "empty"] = "inherit",
) -> Flow[Any]:
    """Construct a custom extension :class:`Flow` backed by :class:`CustomStep`."""
    resolved_config = EMPTY_MAPPING if config is None else config
    child_steps = tuple(_to_step(child) for child in children)
    return Flow(
        steps.CustomStep(
            kind=kind,
            name=name,
            config=resolved_config,
            children=child_steps,
            pipe_out=pipe_out,
            child_pipe=child_pipe,
        )
    )


# --- @node Decorator & Typed Overloads ---


class _NodeDecorator(Protocol):
    @overload
    def __call__(
        self, fn: Callable[P, Coroutine[Any, Any, Flow[R]]], /
    ) -> Node[P, R]: ...

    @overload
    def __call__(self, fn: Callable[P, Coroutine[Any, Any, R]], /) -> Node[P, R]: ...

    @overload
    def __call__(self, fn: Callable[P, Flow[R]], /) -> Node[P, R]: ...

    @overload
    def __call__(self, fn: Callable[P, R], /) -> Node[P, R]: ...


class _DiscardOutputNodeDecorator(Protocol):
    def __call__(self, fn: Callable[P, Any], /) -> Node[P, None]: ...


class _AnyNodeDecorator(Protocol):
    def __call__(self, fn: Callable[P, Any], /) -> Node[P, Any]: ...


@overload
def node(
    fn: Callable[P, Any],
    /,
    *,
    id: str | None = None,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    discard_output: Literal[True],
    metadata: Mapping[str, Any] | None = None,
) -> Node[P, None]: ...


@overload
def node(
    fn: Callable[P, Coroutine[Any, Any, Flow[R]]],
    /,
    *,
    id: str | None = None,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    discard_output: Literal[False] = False,
    metadata: Mapping[str, Any] | None = None,
) -> Node[P, R]: ...


@overload
def node(
    fn: Callable[P, Coroutine[Any, Any, R]],
    /,
    *,
    id: str | None = None,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    discard_output: Literal[False] = False,
    metadata: Mapping[str, Any] | None = None,
) -> Node[P, R]: ...


@overload
def node(
    fn: Callable[P, Flow[R]],
    /,
    *,
    id: str | None = None,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    discard_output: Literal[False] = False,
    metadata: Mapping[str, Any] | None = None,
) -> Node[P, R]: ...


@overload
def node(
    fn: Callable[P, R],
    /,
    *,
    id: str | None = None,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    discard_output: Literal[False] = False,
    metadata: Mapping[str, Any] | None = None,
) -> Node[P, R]: ...


@overload
def node(
    fn: Callable[P, Any],
    /,
    *,
    id: str | None = None,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    discard_output: bool,
    metadata: Mapping[str, Any] | None = None,
) -> Node[P, Any]: ...


@overload
def node(
    *,
    id: str | None = None,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    discard_output: Literal[True],
    metadata: Mapping[str, Any] | None = None,
) -> _DiscardOutputNodeDecorator: ...


@overload
def node(
    *,
    id: str | None = None,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    discard_output: Literal[False] = False,
    metadata: Mapping[str, Any] | None = None,
) -> _NodeDecorator: ...


@overload
def node(
    *,
    id: str | None = None,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    discard_output: bool,
    metadata: Mapping[str, Any] | None = None,
) -> _AnyNodeDecorator: ...


def node(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    id: str | None = None,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    discard_output: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> Any:
    """Decorate a sync or async Python function as a composable :class:`Node`."""

    def _wrap(target: Any) -> Node[Any, Any]:
        if isinstance(target, staticmethod):
            target = target.__func__
        _validate_callable(target)
        module = getattr(target, "__module__", None) or type(target).__module__
        qualname = getattr(target, "__qualname__", None) or type(target).__qualname__
        target_name = getattr(target, "__name__", None) or type(target).__name__
        resolved_name = target_name if name is None else name
        _helpers.inspect_signature(target, node_name=resolved_name)
        is_async = inspect.iscoroutinefunction(target) or inspect.iscoroutinefunction(
            type(target).__call__
        )
        if retry is None or isinstance(retry, RetryPolicy):
            retry_policy = retry
        else:
            retry_policy = RetryPolicy(
                max_attempts=_helpers.validate_positive_int("retry", retry)
            )
        spec = NodeSpec(
            id=f"{module}.{qualname}" if id is None else id,
            name=resolved_name,
            fn=target,
            is_async=is_async,
            tags=_helpers.normalize_tags(tags),
            retry=retry_policy,
            timeout_seconds=timeout,
            discard_output=discard_output,
            metadata=EMPTY_MAPPING if metadata is None else metadata,
        )
        return Node(spec)

    return _wrap(fn) if fn is not None else _wrap


# --- Internal Coercion & Callable Validation Helpers ---


def _list_to_step(items: list[Any]) -> FlowStep:
    if not items:
        raise FlowDefinitionError("Parallel or each() list expression cannot be empty")
    if len(items) == 2 and items[1] is Ellipsis:
        if items[0] is Ellipsis:
            raise FlowDefinitionError("each() target cannot be Ellipsis")
        return steps.EachStep(body=_to_step(items[0]))
    if any(item is Ellipsis for item in items):
        raise FlowDefinitionError("each() list syntax requires exactly [step, ...]")
    return steps.ParallelStep(branches=tuple(_to_step(item) for item in items))


def _mapping_to_route(
    branches: Mapping[Any, Any], *, default: Any = None
) -> steps.RouteStep:
    if not isinstance(branches, Mapping):
        raise FlowDefinitionError(
            f"route() expects a Mapping of branches, got {type(branches).__name__!r}"
        )
    branch_items: list[tuple[Any, FlowStep]] = []
    ellipsis_default: FlowStep | None = None
    for key, branch in branches.items():
        if key is Ellipsis:
            if default is not None:
                raise FlowDefinitionError(
                    "Cannot specify both '...' branch and default= in route()"
                )
            ellipsis_default = _to_step(branch)
        else:
            branch_items.append((key, _to_step(branch)))
    default_step = (
        ellipsis_default
        if ellipsis_default is not None
        else (_to_step(default) if default is not None else None)
    )
    return steps.RouteStep(branches=tuple(branch_items), default=default_step)


def _to_step(obj: Any, *, allow_route: bool = False) -> FlowStep:
    if isinstance(obj, Flow):
        return obj.step
    if isinstance(obj, list):
        return _list_to_step(obj)
    if allow_route and isinstance(obj, Mapping):
        return _mapping_to_route(obj)
    expected = "Flow, list, or route dict" if allow_route else "Flow or list"
    if callable(obj):
        name = getattr(obj, "__name__", None) or type(obj).__name__
        raise FlowDefinitionError(
            f"Expected {expected}, got plain callable {name!r} "
            "(hint: wrap it with @node first)"
        )
    raise FlowDefinitionError(f"Expected {expected}, got {type(obj).__name__!r}")


def _to_catch(primary: FlowStep, other: Any) -> steps.CatchStep:
    if not isinstance(other, Mapping):
        return steps.CatchStep(primary=primary, default=_to_step(other))
    handlers: list[tuple[tuple[type[Exception], ...], FlowStep]] = []
    default: FlowStep | None = None
    for key, handler_obj in other.items():
        if key is Ellipsis:
            default = _to_step(handler_obj)
        elif isinstance(key, tuple):
            if not key:
                raise FlowDefinitionError("Catch exception tuple cannot be empty")
            handlers.append((key, _to_step(handler_obj)))
        else:
            handlers.append(((key,), _to_step(handler_obj)))
    return steps.CatchStep(primary=primary, handlers=tuple(handlers), default=default)


def _validate_repeat_count(count: Any) -> int:
    try:
        return _helpers.validate_positive_int("repeat count", count)
    except (TypeError, ValueError) as exc:
        raise FlowDefinitionError(str(exc)) from exc


def _is_generator_callable(fn: Any) -> bool:
    if inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn):
        return True
    if not inspect.isroutine(fn) and not isinstance(fn, type):
        call_method = type(fn).__call__
        return inspect.isgeneratorfunction(call_method) or inspect.isasyncgenfunction(
            call_method
        )
    return False


def _validate_callable(fn: Any) -> None:
    if isinstance(fn, Flow):
        raise FlowDefinitionError(
            "@node cannot wrap an existing Flow or Node; compose it directly"
        )
    if isinstance(fn, functools.partial):
        raise FlowDefinitionError(
            "functools.partial is not supported; use step(k=v) binding"
        )
    if not callable(fn):
        raise FlowDefinitionError(
            f"@node expects a callable, got {type(fn).__name__!r}"
        )
    if _is_generator_callable(fn):
        raise FlowDefinitionError(f"@node does not support generator function {fn!r}")


def _format_step_grouped(step: FlowStep) -> str:
    rendered = _format_step(step)
    if isinstance(step, (steps.SequenceStep, steps.CatchStep)):
        return f"({rendered})"
    return rendered


def _format_route_step(step: steps.RouteStep) -> str:
    parts = [
        f"{_route_key.format_route_key(key)}: {_format_step(branch)}"
        for key, branch in step.branches
    ]
    if step.default is not None:
        parts.append(f"...: {_format_step(step.default)}")
    return f"route({{{', '.join(parts)}}})"


def _format_catch_step(step: steps.CatchStep) -> str:
    lhs = _format_step_grouped(step.primary)
    if not step.handlers and step.default is not None:
        return f"{lhs} | {_format_step_grouped(step.default)}"
    parts = [
        f"{_format_exc_types(exc_types)}: {_format_step(handler)}"
        for exc_types, handler in step.handlers
    ]
    if step.default is not None:
        parts.append(f"...: {_format_step(step.default)}")
    return f"{lhs} | {{{', '.join(parts)}}}"


def _format_exc_types(exc_types: tuple[type[Exception], ...]) -> str:
    if len(exc_types) == 1:
        return exc_types[0].__name__
    return f"({', '.join(exc_type.__name__ for exc_type in exc_types)})"


def _format_step(step: FlowStep) -> str:
    match step:
        case steps.NodeStep(spec=spec):
            return spec.name
        case steps.BoundStep(step=inner):
            return f"{_format_step(inner)}(...)"
        case steps.SequenceStep(steps=children):
            return " >> ".join(_format_step_grouped(child) for child in children)
        case steps.ParallelStep(branches=branches):
            return f"parallel({', '.join(_format_step(branch) for branch in branches)})"
        case steps.EachStep(body=body, concurrency=concurrency):
            rendered_body = _format_step(body)
            suffix = f", concurrency={concurrency}" if concurrency is not None else ""
            return f"each({rendered_body}{suffix})"
        case steps.RouteStep():
            return _format_route_step(step)
        case steps.CatchStep():
            return _format_catch_step(step)
        case steps.SafeStep(step=inner):
            return f"safe({_format_step(inner)})"
        case steps.LoopStep(body=body, max_steps=max_steps, until=until):
            until_part = ", until=..." if until is not None else ""
            return f"loop({_format_step(body)}{until_part}, max_steps={max_steps})"
        case steps.AliasStep(alias=name, step=inner):
            return f"alias({name!r}, {_format_step(inner)})"
        case steps.CustomStep(kind=kind, name=name):
            return f"custom({kind!r}, {name!r})"


__all__ = [
    "Flow",
    "Node",
    "alias",
    "custom_step",
    "each",
    "loop",
    "node",
    "parallel",
    "route",
    "safe",
]
