"""Layer 4b: User-facing flow builders and typed @node decorator."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from typing import (
    Any,
    Literal,
    ParamSpec,
    Protocol,
    TypeVar,
    overload,
)

from streamlet import _helpers, nodes
from streamlet._helpers import EMPTY_MAPPING
from streamlet._results import Result
from streamlet.exceptions import FlowDefinitionError
from streamlet.nodes import Alias, Each, Extension, Flow, Loop, Node, Parallel, Safe
from streamlet.spec import NodeSpec, RetryPolicy

P = ParamSpec("P")
R = TypeVar("R")
OutT = TypeVar("OutT")
_AltT = TypeVar("_AltT")
_T1 = TypeVar("_T1")
_T2 = TypeVar("_T2")
_T3 = TypeVar("_T3")
_T4 = TypeVar("_T4")
_T5 = TypeVar("_T5")
_T6 = TypeVar("_T6")


# --- Flow Builders (8 Symmetric Pairs with Node Classes) ---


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
    return Parallel(branches=tuple(nodes._coerce_flow(branch) for branch in branches))


@overload
def each(body: Flow[OutT], *, concurrency: int | None = None) -> Flow[list[OutT]]: ...


@overload
def each(body: list[Any], *, concurrency: int | None = None) -> Flow[list[Any]]: ...


def each(
    body: Flow[Any] | list[Any], *, concurrency: int | None = None
) -> Flow[list[Any]]:
    """Apply ``body`` concurrently to each element of an upstream iterable."""
    return Each(body=nodes._coerce_flow(body), concurrency=concurrency)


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
    return nodes._coerce_route(branches, default=default)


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
    return Loop(body=nodes._coerce_flow(body), max_steps=max_steps, until=until)


@overload
def safe(target: Flow[OutT]) -> Flow[Result[OutT]]: ...


@overload
def safe(target: list[Any]) -> Flow[Result[Any]]: ...


def safe(target: Flow[Any] | list[Any]) -> Flow[Result[Any]]:
    """Wrap ``target`` so normal returns or exceptions resolve to :class:`Result`."""
    return Safe(target=nodes._coerce_flow(target))


@overload
def alias(name: str, target: Flow[OutT]) -> Flow[OutT]: ...


@overload
def alias(name: str, target: list[Any]) -> Flow[Any]: ...


def alias(name: str, target: Flow[Any] | list[Any]) -> Flow[Any]:
    """Attach a ``name`` to ``target`` for unambiguous ``.output`` references."""
    return Alias(alias=name, target=nodes._coerce_flow(target))


def extension(
    kind: str,
    name: str,
    *,
    config: Mapping[str, Any] | None = None,
    children: Sequence[Flow[Any] | list[Any]] = (),
    pipe_out: Literal["single", "empty"] = "single",
    child_pipe: Literal["inherit", "single", "empty"] = "inherit",
) -> Extension:
    """Construct an extension node backed by :class:`~streamlet.nodes.Extension`."""
    resolved_config = EMPTY_MAPPING if config is None else config
    child_nodes = tuple(nodes._coerce_flow(child) for child in children)
    return Extension(
        kind=kind,
        name=name,
        config=resolved_config,
        children=child_nodes,
        pipe_out=pipe_out,
        child_pipe=child_pipe,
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


# --- Internal Callable Validation Helpers ---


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
            "functools.partial is not supported; use node(k=v) binding"
        )
    if not callable(fn):
        raise FlowDefinitionError(
            f"@node expects a callable, got {type(fn).__name__!r}"
        )
    if _is_generator_callable(fn):
        raise FlowDefinitionError(f"@node does not support generator function {fn!r}")


__all__ = [
    "Flow",
    "Node",
    "alias",
    "each",
    "extension",
    "loop",
    "node",
    "parallel",
    "route",
    "safe",
]
