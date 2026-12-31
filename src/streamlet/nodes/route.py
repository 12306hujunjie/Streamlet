"""Conditional branching node."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TypeAlias, TypeVar

from streamlet._helpers import PATH_ROUTE_DECISION, PATH_ROUTE_DEFAULT, format_node_path
from streamlet.exceptions import FlowDefinitionError, RoutingError
from streamlet.nodes.base import EvalContext, EvalSession, Flow, require_flow

OutT_co = TypeVar("OutT_co", covariant=True)
RouteKey: TypeAlias = str | int | bool | Enum


def _lookup_key(key: Any) -> tuple[bool, Any]:
    return (type(key) is bool, key)  # keep True and 1 apart


def _safe_repr(obj: object) -> str:
    try:
        return repr(obj)
    except Exception as exc:
        return f"<{type(obj).__name__}: __repr__ raised {type(exc).__name__}>"


@dataclass(frozen=True, slots=True, repr=False)
class Route(Flow[OutT_co]):
    """Branch table keyed by the upstream value or by ``key(upstream)``."""

    branches: tuple[tuple[RouteKey, Flow[Any]], ...] = ()
    default: Flow[Any] | None = None
    key: Callable[[Any], Any] | None = None
    _lookup: Mapping[tuple[bool, Any], tuple[str, Flow[Any]]] = field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        frozen = tuple((k, require_flow(b)) for k, b in self.branches)
        if not frozen and self.default is None:
            raise FlowDefinitionError("route() requires at least one branch or default")
        if self.default is not None:
            require_flow(self.default)
        if self.key is not None and not callable(self.key):
            raise FlowDefinitionError("route() key must be callable")
        lookup: dict[tuple[bool, Any], tuple[str, Flow[Any]]] = {}
        for index, (branch_key, branch) in enumerate(frozen):
            if not isinstance(branch_key, (str, int, Enum)):
                raise FlowDefinitionError(
                    "Route key must be str, int, bool or Enum, "
                    f"got {_safe_repr(branch_key)}"
                )
            if _lookup_key(branch_key) in lookup:
                raise FlowDefinitionError(f"Duplicate route key: {branch_key!r}")
            lookup[_lookup_key(branch_key)] = (f"r{index}", branch)
        object.__setattr__(self, "branches", frozen)
        object.__setattr__(self, "_lookup", lookup)

    def format_expr(self) -> str:
        """Render the branch table."""
        parts = [f"{_safe_repr(k)}: {b.format_expr()}" for k, b in self.branches]
        if self.default is not None:
            parts.append(f"default: {self.default.format_expr()}")
        return f"route({{{', '.join(parts)}}}{', key=...' if self.key else ''})"

    async def _eval(self, session: EvalSession, ctx: EvalContext) -> Any:
        decision = format_node_path((*ctx.node_path, PATH_ROUTE_DECISION))
        upstream = ctx.single_input("route()")
        if self.key is None:
            segment, branch = self._match(upstream, decision)
            return await branch._eval(session, ctx.with_pipe().enter(segment))
        with session.control_scope(decision):
            selected = self.key(upstream)
            if inspect.isawaitable(selected):
                selected = await selected
        segment, branch = self._match(selected, decision)
        return await branch._eval(
            session, ctx.enter(segment, allow_ignoring_entry_args=True)
        )

    def _match(self, key: Any, decision: str) -> tuple[str, Flow[Any]]:
        try:
            matched = self._lookup.get(_lookup_key(key))
        except TypeError:
            matched = None
        if matched is not None:
            return matched
        if self.default is not None:
            return PATH_ROUTE_DEFAULT, self.default
        raise RoutingError(
            f"route() at {decision!r} has no branch for {_safe_repr(key)}; "
            "add a branch or pass default=",
            node_path=decision,
        )
