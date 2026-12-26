"""AST traversal helpers and deterministic SHA-256 topology digest."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from enum import Enum
from typing import Any, Final

from streamlet.ast._nodes import (
    Bind,
    Catch,
    Error,
    Expr,
    Loop,
    Map,
    Named,
    NodeExpr,
    OutputRef,
    Par,
    Route,
    Safe,
    Seq,
    Wait,
)

__all__ = [
    "iter_children",
    "topology_digest",
    "walk_expr",
]


def _children_empty(_expr: Any) -> tuple[Expr, ...]:
    return ()


def _children_bind(expr: Bind) -> tuple[Expr, ...]:
    return (expr.expr,)


def _children_seq(expr: Seq) -> tuple[Expr, ...]:
    return expr.steps


def _children_par(expr: Par) -> tuple[Expr, ...]:
    return expr.branches


def _children_map(expr: Map) -> tuple[Expr, ...]:
    return (expr.body,)


def _children_route(expr: Route) -> tuple[Expr, ...]:
    branches = tuple(branch for _, branch in expr.branches)
    if expr.default is None:
        return branches
    return (*branches, expr.default)


def _children_catch(expr: Catch) -> tuple[Expr, ...]:
    handlers = tuple(handler for _, handler in expr.handlers)
    if expr.default is None:
        return (expr.primary, *handlers)
    return (expr.primary, *handlers, expr.default)


def _children_safe(expr: Safe) -> tuple[Expr, ...]:
    return (expr.expr,)


def _children_loop(expr: Loop) -> tuple[Expr, ...]:
    return (expr.body,)


def _children_named(expr: Named) -> tuple[Expr, ...]:
    return (expr.expr,)


_CHILD_EXTRACTORS: Final[dict[type[Any], Callable[[Any], tuple[Expr, ...]]]] = {
    NodeExpr: _children_empty,
    Bind: _children_bind,
    Seq: _children_seq,
    Par: _children_par,
    Map: _children_map,
    Route: _children_route,
    Catch: _children_catch,
    Safe: _children_safe,
    Loop: _children_loop,
    Wait: _children_empty,
    Named: _children_named,
}


def iter_children(expr: Expr) -> tuple[Expr, ...]:
    """Return the immediate child expressions of ``expr`` in canonical order."""
    return _CHILD_EXTRACTORS[type(expr)](expr)


def walk_expr(expr: Expr) -> Iterator[Expr]:
    """Yield ``expr`` and all descendant AST nodes in pre-order depth-first order."""
    stack: list[Expr] = [expr]
    while stack:
        current = stack.pop()
        yield current
        children = iter_children(current)
        if children:
            stack.extend(reversed(children))


def _canonical_route_key(key: Any) -> Any:
    """Encode a route key into a deterministic JSON-serializable marker."""
    if isinstance(key, Enum):
        enum_type = type(key)
        return [
            "enum",
            f"{enum_type.__module__}.{enum_type.__qualname__}",
            _canonical_route_key(key.value),
        ]
    if key is None or isinstance(key, (bool, int, float, str)):
        return [type(key).__name__, key]
    if isinstance(key, tuple):
        return ["tuple", [_canonical_route_key(item) for item in key]]
    key_type = type(key)
    return ["other", f"{key_type.__module__}.{key_type.__qualname__}", str(key)]


def _canonical_bound_value(value: Any) -> Any:
    """Encode a bound argument structurally without hashing arbitrary values."""
    if value is Error:
        return ["error"]
    if isinstance(value, OutputRef):
        return ["ref", _canonical_expr(value.target)]
    return ["value"]


def _type_marker(obj: Any) -> str | None:
    if obj is None:
        return None
    if isinstance(obj, type):
        return f"{obj.__module__}.{obj.__qualname__}"
    return repr(obj)


def _canonical_node(expr: NodeExpr) -> Any:
    return ["node", expr.spec.id, expr.spec.name, expr.spec.void]


def _canonical_bind(expr: Bind) -> Any:
    args = [_canonical_bound_value(arg) for arg in expr.args]
    kwargs = [
        [key, _canonical_bound_value(expr.kwargs[key])] for key in sorted(expr.kwargs)
    ]
    return ["bind", _canonical_expr(expr.expr), args, kwargs]


def _canonical_seq(expr: Seq) -> Any:
    return ["seq", [_canonical_expr(step) for step in expr.steps]]


def _canonical_par(expr: Par) -> Any:
    return ["par", [_canonical_expr(branch) for branch in expr.branches]]


def _canonical_map(expr: Map) -> Any:
    return ["map", _canonical_expr(expr.body)]


def _canonical_route(expr: Route) -> Any:
    branches = [
        [_canonical_route_key(key), _canonical_expr(branch)]
        for key, branch in expr.branches
    ]
    default = None if expr.default is None else _canonical_expr(expr.default)
    return ["route", branches, default]


def _canonical_catch(expr: Catch) -> Any:
    handlers = [
        [f"{exc.__module__}.{exc.__qualname__}", _canonical_expr(handler)]
        for exc, handler in expr.handlers
    ]
    default = None if expr.default is None else _canonical_expr(expr.default)
    return ["catch", _canonical_expr(expr.primary), handlers, default]


def _canonical_safe(expr: Safe) -> Any:
    return ["safe", _canonical_expr(expr.expr)]


def _callable_marker(fn: Callable[..., Any]) -> str:
    """Return a deterministic qualified name marker for any callable."""
    mod = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if isinstance(mod, str) and isinstance(qualname, str):
        return f"{mod}.{qualname}"
    fn_type = type(fn)
    return f"{fn_type.__module__}.{fn_type.__qualname__}"


def _canonical_loop(expr: Loop) -> Any:
    until_name = None if expr.until is None else _callable_marker(expr.until)
    return ["loop", _canonical_expr(expr.body), expr.max_steps, until_name]


def _canonical_wait(expr: Wait) -> Any:
    return ["wait", expr.key, _type_marker(expr.schema)]


def _canonical_named(expr: Named) -> Any:
    return ["named", expr.alias, _canonical_expr(expr.expr)]


_CANONICALIZERS: Final[dict[type[Any], Callable[[Any], Any]]] = {
    NodeExpr: _canonical_node,
    Bind: _canonical_bind,
    Seq: _canonical_seq,
    Par: _canonical_par,
    Map: _canonical_map,
    Route: _canonical_route,
    Catch: _canonical_catch,
    Safe: _canonical_safe,
    Loop: _canonical_loop,
    Wait: _canonical_wait,
    Named: _canonical_named,
}


def _canonical_expr(expr: Expr) -> Any:
    return _CANONICALIZERS[type(expr)](expr)


def topology_digest(expr: Expr) -> str:
    """Compute a deterministic SHA-256 digest of workflow topology and node IDs.

    Excludes runtime tuning parameters (``retry``, ``timeout_s``, ``tags``,
    ``meta``, ``validate``, ``Map.concurrency``, and ``Wait.timeout_s``) so
    operational tuning does not invalidate in-flight persisted runs.

    Args:
        expr: Root AST expression to digest.

    Returns:
        64-character lowercase hexadecimal SHA-256 digest.
    """
    encoded = json.dumps(
        _canonical_expr(expr),
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
