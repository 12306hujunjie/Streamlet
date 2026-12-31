"""User-facing builders: ``@node``, ``parallel``, ``each``, ``route``, ``loop``."""

from __future__ import annotations

import functools
from collections.abc import Callable, Coroutine, Iterable, Mapping
from typing import Any, Generic, Literal, ParamSpec, Protocol, TypeVar, overload

from streamlet._helpers import (
    is_async_callable,
    is_generator_callable,
    normalize_tags,
    unwrap_callable,
)
from streamlet.exceptions import ErrorRecord, FlowDefinitionError
from streamlet.nodes import Each, Flow, Loop, Node, Parallel, Route
from streamlet.nodes.base import require_flow
from streamlet.nodes.node import as_retry_policy
from streamlet.spec import NodeSpec, RetryPolicy

P = ParamSpec("P")
R = TypeVar("R")
OutT = TypeVar("OutT")
_AltT = TypeVar("_AltT")
_FbT = TypeVar("_FbT")
_FbT_co = TypeVar("_FbT_co", covariant=True)
_T1 = TypeVar("_T1")
_T2 = TypeVar("_T2")
_T3 = TypeVar("_T3")
_T4 = TypeVar("_T4")
_T5 = TypeVar("_T5")
_T6 = TypeVar("_T6")


@overload
def parallel(b1: Flow[_T1], /) -> Flow[tuple[_T1]]: ...
@overload
def parallel(b1: Flow[_T1], b2: Flow[_T2], /) -> Flow[tuple[_T1, _T2]]: ...
@overload
def parallel(
    b1: Flow[_T1], b2: Flow[_T2], b3: Flow[_T3], /
) -> Flow[tuple[_T1, _T2, _T3]]: ...
@overload
def parallel(
    b1: Flow[_T1], b2: Flow[_T2], b3: Flow[_T3], b4: Flow[_T4], /
) -> Flow[tuple[_T1, _T2, _T3, _T4]]: ...
@overload
def parallel(
    b1: Flow[_T1], b2: Flow[_T2], b3: Flow[_T3], b4: Flow[_T4], b5: Flow[_T5], /
) -> Flow[tuple[_T1, _T2, _T3, _T4, _T5]]: ...
@overload
def parallel(
    b1: Flow[_T1],
    b2: Flow[_T2],
    b3: Flow[_T3],
    b4: Flow[_T4],
    b5: Flow[_T5],
    b6: Flow[_T6],
    /,
) -> Flow[tuple[_T1, _T2, _T3, _T4, _T5, _T6]]: ...
@overload
def parallel(b1: Flow[Any], /, *branches: Flow[Any]) -> Flow[tuple[Any, ...]]: ...
def parallel(*branches: Flow[Any]) -> Flow[tuple[Any, ...]]:
    """Run branches concurrently and collect their outputs as a tuple."""
    return Parallel(branches=tuple(require_flow(b) for b in branches))


def each(body: Flow[OutT], *, concurrency: int | None = None) -> Flow[list[OutT]]:
    """Apply ``body`` concurrently to each element of the upstream iterable."""
    return Each(body=require_flow(body), concurrency=concurrency)


@overload
def route(
    branches: Mapping[Any, Flow[OutT]],
    *,
    key: Callable[[Any], Any] | None = None,
    default: None = None,
) -> Flow[OutT]: ...
@overload
def route(
    branches: Mapping[Any, Flow[OutT]],
    *,
    key: Callable[[Any], Any] | None = None,
    default: Flow[_AltT] | None,
) -> Flow[OutT | _AltT]: ...
def route(
    branches: Mapping[Any, Flow[Any]],
    *,
    key: Callable[[Any], Any] | None = None,
    default: Flow[Any] | None = None,
) -> Flow[Any]:
    """Branch on the upstream value (or on ``key(upstream)``, forwarding upstream)."""
    if not isinstance(branches, Mapping):
        raise FlowDefinitionError("route() expects a Mapping of branches")
    return Route(
        branches=tuple((k, require_flow(b)) for k, b in branches.items()),
        default=None if default is None else require_flow(default),
        key=key,
    )


def loop(
    body: Flow[OutT],
    *,
    until: Callable[[OutT], Any] | None = None,
    max_steps: int = 100,
    on_exhausted: Literal["return", "raise"] = "return",
) -> Flow[OutT]:
    """Repeat ``body`` up to ``max_steps`` times, stopping when ``until`` holds."""
    return Loop(
        body=require_flow(body),
        max_steps=max_steps,
        until=until,
        on_exhausted=on_exhausted,
    )


class _NodeDecorator(Protocol):
    @overload
    def __call__(self, fn: Callable[P, Coroutine[Any, Any, R]], /) -> Node[P, R]: ...
    @overload
    def __call__(self, fn: Callable[P, R], /) -> Node[P, R]: ...


class _FallbackNodeDecorator(Protocol, Generic[_FbT_co]):
    @overload
    def __call__(
        self, fn: Callable[P, Coroutine[Any, Any, R]], /
    ) -> Node[P, R | _FbT_co]: ...
    @overload
    def __call__(self, fn: Callable[P, R], /) -> Node[P, R | _FbT_co]: ...


_AsyncFallback = (
    Callable[[], Coroutine[Any, Any, _FbT]]
    | Callable[[ErrorRecord], Coroutine[Any, Any, _FbT]]
)
_SyncFallback = Callable[[], _FbT] | Callable[[ErrorRecord], _FbT]


@overload
def node(
    fn: Callable[P, Coroutine[Any, Any, R]],
    /,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    validate: bool = True,
    metadata: Mapping[str, Any] | None = None,
    fallback: None = None,
) -> Node[P, R]: ...
@overload
def node(
    fn: Callable[P, R],
    /,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    validate: bool = True,
    metadata: Mapping[str, Any] | None = None,
    fallback: None = None,
) -> Node[P, R]: ...
@overload
def node(
    fn: Callable[P, Coroutine[Any, Any, R]],
    /,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    validate: bool = True,
    metadata: Mapping[str, Any] | None = None,
    fallback: _AsyncFallback[_FbT],
) -> Node[P, R | _FbT]: ...
@overload
def node(
    fn: Callable[P, Coroutine[Any, Any, R]],
    /,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    validate: bool = True,
    metadata: Mapping[str, Any] | None = None,
    fallback: _SyncFallback[_FbT],
) -> Node[P, R | _FbT]: ...
@overload
def node(
    fn: Callable[P, R],
    /,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    validate: bool = True,
    metadata: Mapping[str, Any] | None = None,
    fallback: _AsyncFallback[_FbT],
) -> Node[P, R | _FbT]: ...
@overload
def node(
    fn: Callable[P, R],
    /,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    validate: bool = True,
    metadata: Mapping[str, Any] | None = None,
    fallback: _SyncFallback[_FbT],
) -> Node[P, R | _FbT]: ...
@overload
def node(
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    validate: bool = True,
    metadata: Mapping[str, Any] | None = None,
    fallback: None = None,
) -> _NodeDecorator: ...
@overload
def node(
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    validate: bool = True,
    metadata: Mapping[str, Any] | None = None,
    fallback: _AsyncFallback[_FbT],
) -> _FallbackNodeDecorator[_FbT]: ...
@overload
def node(
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    validate: bool = True,
    metadata: Mapping[str, Any] | None = None,
    fallback: _SyncFallback[_FbT],
) -> _FallbackNodeDecorator[_FbT]: ...
def node(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    validate: bool = True,
    metadata: Mapping[str, Any] | None = None,
    fallback: Callable[..., Any] | None = None,
) -> Any:
    """Turn a sync or async callable into a composable :class:`Node`."""

    def wrap(target: Any) -> Node[Any, Any]:
        target = unwrap_callable(target)
        if isinstance(target, Flow) or isinstance(fallback, Flow):
            raise FlowDefinitionError("@node wraps plain callables, not Flow/Node")
        if not callable(target) or is_generator_callable(target):
            raise FlowDefinitionError(
                f"@node expects a non-generator callable: {target!r}"
            )
        spec = NodeSpec(
            name=name if name is not None else _default_name(target),
            fn=target,
            is_async=is_async_callable(target),
            tags=normalize_tags(tags),
            retry=as_retry_policy(retry),
            timeout=timeout,
            validate=validate,
            metadata=metadata if metadata is not None else {},
            fallback=fallback,
        )
        return Node(spec)

    return wrap(fn) if fn is not None else wrap


def _default_name(target: Any) -> str:
    while isinstance(target, functools.partial):
        target = target.func
    return str(getattr(target, "__name__", None) or type(target).__name__)


__all__ = ["each", "loop", "node", "parallel", "route"]
