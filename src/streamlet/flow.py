"""Layer 4e: User-facing flow builders and typed @node decorator."""

from __future__ import annotations

import functools
from collections.abc import Callable, Coroutine, Iterable, Mapping
from typing import (
    Any,
    Generic,
    Literal,
    ParamSpec,
    Protocol,
    TypeVar,
    overload,
)

from streamlet import _helpers
from streamlet._helpers import EMPTY_MAPPING
from streamlet.exceptions import ErrorRecord, FlowDefinitionError
from streamlet.nodes import Each, Flow, Loop, Node, Parallel, Route
from streamlet.nodes.base import _require_flow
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


# --- Flow Builders (4 Symmetric Combinators + @node + >>) ---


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
def parallel(branch1: Flow[Any], /, *branches: Flow[Any]) -> Flow[tuple[Any, ...]]: ...


def parallel(*branches: Flow[Any]) -> Flow[tuple[Any, ...]]:
    """Run multiple branches concurrently and collect their outputs as a tuple."""
    if not branches:
        raise FlowDefinitionError("parallel() requires at least one branch")
    return Parallel(branches=tuple(_require_flow(branch) for branch in branches))


def each(body: Flow[OutT], *, concurrency: int | None = None) -> Flow[list[OutT]]:
    """Apply ``body`` concurrently to each element of an upstream iterable."""
    return Each(body=_require_flow(body), concurrency=concurrency)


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
    """Construct a conditional routing :class:`Flow`.

    When ``key`` is omitted, the upstream output itself is used as the branch
    lookup key and is consumed (branches receive no upstream value). When
    ``key`` is provided (sync or async), ``key(upstream)`` selects the branch
    while the original upstream object is forwarded directly to that branch.
    """
    if not isinstance(branches, Mapping):
        raise FlowDefinitionError(
            f"route() expects a Mapping of branches, got {type(branches).__name__!r}"
        )
    branch_items: list[tuple[Any, Flow[Any]]] = []
    ellipsis_default: Flow[Any] | None = None
    for branch_key, branch in branches.items():
        if branch_key is Ellipsis:
            if default is not None:
                raise FlowDefinitionError(
                    "Cannot specify both '...' branch and default= in route()"
                )
            ellipsis_default = _require_flow(branch)
        else:
            branch_items.append((branch_key, _require_flow(branch)))
    default_node = (
        ellipsis_default
        if ellipsis_default is not None
        else (_require_flow(default) if default is not None else None)
    )
    return Route(branches=tuple(branch_items), default=default_node, key=key)


def loop(
    body: Flow[OutT],
    *,
    until: Callable[[OutT], Any] | None = None,
    max_steps: int = 100,
    on_exhausted: Literal["return", "raise"] = "return",
) -> Flow[OutT]:
    """Repeat ``body`` up to ``max_steps`` times, stopping when ``until`` holds."""
    return Loop(
        body=_require_flow(body),
        max_steps=max_steps,
        until=until,
        on_exhausted=on_exhausted,
    )


# --- @node Decorator & Typed Overloads ---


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


# Direct-call node(fn, ...) overloads


@overload
def node(
    fn: Callable[P, Coroutine[Any, Any, R]],
    /,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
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
    metadata: Mapping[str, Any] | None = None,
    fallback: Callable[[], Coroutine[Any, Any, _FbT]]
    | Callable[[ErrorRecord], Coroutine[Any, Any, _FbT]],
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
    metadata: Mapping[str, Any] | None = None,
    fallback: Callable[[], _FbT] | Callable[[ErrorRecord], _FbT],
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
    metadata: Mapping[str, Any] | None = None,
    fallback: Callable[[], Coroutine[Any, Any, _FbT]]
    | Callable[[ErrorRecord], Coroutine[Any, Any, _FbT]],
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
    metadata: Mapping[str, Any] | None = None,
    fallback: Callable[[], _FbT] | Callable[[ErrorRecord], _FbT],
) -> Node[P, R | _FbT]: ...


# Decorator-factory @node(...) overloads


@overload
def node(
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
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
    metadata: Mapping[str, Any] | None = None,
    fallback: Callable[[], Coroutine[Any, Any, _FbT]],
) -> _FallbackNodeDecorator[_FbT]: ...


@overload
def node(
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    metadata: Mapping[str, Any] | None = None,
    fallback: Callable[[ErrorRecord], Coroutine[Any, Any, _FbT]],
) -> _FallbackNodeDecorator[_FbT]: ...


@overload
def node(
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    metadata: Mapping[str, Any] | None = None,
    fallback: Callable[[], _FbT],
) -> _FallbackNodeDecorator[_FbT]: ...


@overload
def node(
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    metadata: Mapping[str, Any] | None = None,
    fallback: Callable[[ErrorRecord], _FbT],
) -> _FallbackNodeDecorator[_FbT]: ...


def node(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    metadata: Mapping[str, Any] | None = None,
    fallback: Callable[..., Any] | None = None,
) -> Any:
    """Decorate a sync or async Python function as a composable :class:`Node`."""

    def _wrap(target: Any) -> Node[Any, Any]:
        if isinstance(target, staticmethod):
            target = target.__func__
        _validate_callable(target)
        target_name = getattr(target, "__name__", None) or type(target).__name__
        resolved_name = target_name if name is None else name
        if isinstance(fallback, Flow):
            raise FlowDefinitionError(
                "Node fallback must be a plain callable, not a Flow/Node",
                node_name=resolved_name,
            )
        is_async = _helpers.is_async_callable(target)
        if retry is None or isinstance(retry, RetryPolicy):
            retry_policy = retry
        else:
            retry_policy = RetryPolicy(
                max_attempts=_helpers.validate_positive_int("retry", retry)
            )
        spec = NodeSpec(
            name=resolved_name,
            fn=target,
            is_async=is_async,
            tags=_helpers.normalize_tags(tags),
            retry=retry_policy,
            timeout=timeout,
            metadata=EMPTY_MAPPING if metadata is None else metadata,
            fallback=fallback,
        )
        return Node(spec)

    return _wrap(fn) if fn is not None else _wrap


def _validate_callable(fn: Any) -> None:
    if isinstance(fn, Flow):
        raise FlowDefinitionError(
            "@node cannot wrap an existing Flow or Node; compose it directly"
        )
    if isinstance(fn, functools.partial):
        raise FlowDefinitionError(
            "functools.partial is not supported; wrap it in a plain function or "
            "pass shared values via ctx.state"
        )
    if not callable(fn):
        raise FlowDefinitionError(
            f"@node expects a callable, got {type(fn).__name__!r}"
        )
    if _helpers.is_generator_callable(fn):
        raise FlowDefinitionError(f"@node does not support generator function {fn!r}")


__all__ = [
    "Flow",
    "Node",
    "each",
    "loop",
    "node",
    "parallel",
    "route",
]
