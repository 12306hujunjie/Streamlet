"""Typed ``Node[P, R]`` wrapper and four-overload ``@node`` decorator."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import (
    Any,
    Generic,
    Literal,
    ParamSpec,
    Protocol,
    TypeVar,
    cast,
    overload,
)

from streamlet.ast import Expr, NodeExpr, NodeSpec, RetryPolicy
from streamlet.dsl._flow import Flow, coerce_spawn_item
from streamlet.exceptions import WiringError

__all__ = ["Node", "node"]

P = ParamSpec("P")
R = TypeVar("R")
R_co = TypeVar("R_co", covariant=True)

_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})


class Node(Flow[R_co], Generic[P, R_co]):
    """Immutable leaf workflow node produced by :func:`node`.

    Subclass of :class:`Flow` preserving the wrapped callable's parameter
    specification ``P`` and return type ``R_co`` for static type checkers.
    """

    __slots__ = ("_spec",)

    def __init__(self, spec: NodeSpec) -> None:
        super().__init__(NodeExpr(spec))
        self._spec = spec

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
        """Return the node display and step-path segment name."""
        return self._spec.name

    def __repr__(self) -> str:
        return f"Node({self._spec.id!r})"


class _TypedNodeDecorator(Protocol):
    """Decorator protocol returning ``Node[P, R]`` for sync and async callables."""

    @overload
    def __call__(self, fn: Callable[P, Coroutine[Any, Any, R]], /) -> Node[P, R]: ...

    @overload
    def __call__(self, fn: Callable[P, R], /) -> Node[P, R]: ...


class _VoidNodeDecorator(Protocol):
    """Decorator protocol returning ``Node[P, None]`` for ``@node(void=True)``."""

    def __call__(self, fn: Callable[P, Any], /) -> Node[P, None]: ...


def _build_node(
    fn: Any,
    *,
    node_id: str | None,
    name: str | None,
    retry: RetryPolicy | None,
    timeout: float | None,
    validate: bool | None,
    void: bool,
    tags: Iterable[str],
    meta: Mapping[str, Any] | None,
    spawns: Sequence[Flow[Any] | NodeSpec | Expr],
) -> Node[Any, Any]:
    if isinstance(fn, functools.partial):
        raise WiringError(
            "functools.partial is not supported by @node; "
            "use declarative step(k=v) binding instead"
        )
    if not callable(fn):
        raise WiringError(f"@node expects a callable, got {type(fn).__name__!r}")

    mod = getattr(fn, "__module__", None) or type(fn).__module__
    qualname = getattr(fn, "__qualname__", None) or type(fn).__qualname__
    fn_name = getattr(fn, "__name__", None) or type(fn).__name__

    spec = NodeSpec(
        id=node_id if node_id is not None else f"{mod}.{qualname}",
        name=name if name is not None else fn_name,
        fn=fn,
        is_async=inspect.iscoroutinefunction(fn),
        retry=retry,
        timeout_s=timeout,
        validate=validate,
        void=void,
        tags=frozenset(tags),
        meta=MappingProxyType(dict(meta)) if meta else _EMPTY_MAPPING,
        spawns=tuple(coerce_spawn_item(item) for item in spawns),
    )
    return Node(spec)


@overload
def node(fn: Callable[P, Coroutine[Any, Any, R]], /) -> Node[P, R]: ...


@overload
def node(fn: Callable[P, R], /) -> Node[P, R]: ...


@overload
def node(
    *,
    id: str | None = None,
    name: str | None = None,
    retry: RetryPolicy | None = None,
    timeout: float | None = None,
    validate: bool | None = None,
    void: Literal[True],
    tags: Iterable[str] = (),
    meta: Mapping[str, Any] | None = None,
    spawns: Sequence[Flow[Any] | NodeSpec | Expr] = (),
) -> _VoidNodeDecorator: ...


@overload
def node(
    *,
    id: str | None = None,
    name: str | None = None,
    retry: RetryPolicy | None = None,
    timeout: float | None = None,
    validate: bool | None = None,
    void: Literal[False] = False,
    tags: Iterable[str] = (),
    meta: Mapping[str, Any] | None = None,
    spawns: Sequence[Flow[Any] | NodeSpec | Expr] = (),
) -> _TypedNodeDecorator: ...


def node(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    id: str | None = None,
    name: str | None = None,
    retry: RetryPolicy | None = None,
    timeout: float | None = None,
    validate: bool | None = None,
    void: bool = False,
    tags: Iterable[str] = (),
    meta: Mapping[str, Any] | None = None,
    spawns: Sequence[Flow[Any] | NodeSpec | Expr] = (),
) -> Any:
    """Decorate a sync or async Python function as a declarative :class:`Node`.

    Supports both bare ``@node`` and parameterized ``@node(...)`` forms.
    Rejects :class:`functools.partial` with :class:`WiringError`.

    Args:
        fn: Target callable when used as bare ``@node``.
        id: Optional globally unique deterministic node identifier.
        name: Optional display and step-path segment name.
        retry: Optional :class:`RetryPolicy`.
        timeout: Optional per-attempt timeout in seconds.
        validate: Optional node-level Pydantic validation override.
        void: When ``True``, validates return annotation (if any) then clears
            the pipeline output.
        tags: Optional iterable of string tags.
        meta: Optional metadata mapping copied into read-only storage.
        spawns: Declared nodes or flows that this node may dynamically spawn.

    Returns:
        A :class:`Node` when ``fn`` is provided, or a decorator returning one.
    """
    if fn is not None:
        return _build_node(
            fn,
            node_id=id,
            name=name,
            retry=retry,
            timeout=timeout,
            validate=validate,
            void=void,
            tags=tags,
            meta=meta,
            spawns=spawns,
        )

    def _decorator(target: Callable[..., Any]) -> Node[Any, Any]:
        return _build_node(
            target,
            node_id=id,
            name=name,
            retry=retry,
            timeout=timeout,
            validate=validate,
            void=void,
            tags=tags,
            meta=meta,
            spawns=spawns,
        )

    return _decorator
