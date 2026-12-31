"""Layer 4b: Route conditional branching node and RouteKey type alias."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TypeAlias, TypeVar

from streamlet import _helpers, _session
from streamlet._context import use_flow_context
from streamlet._helpers import NodePath
from streamlet._session import EvalContext, RunSession
from streamlet.exceptions import FlowDefinitionError, RoutingError
from streamlet.nodes.base import Flow

OutT_co = TypeVar("OutT_co", covariant=True)
RouteKey: TypeAlias = str | int | bool | Enum


def _route_lookup_key(key: Any) -> tuple[bool, Any]:
    """Isolate Python ``bool`` from ``int`` while preserving ``IntEnum == int``."""
    return (type(key) is bool, key)


@dataclass(frozen=True, slots=True, repr=False)
class Route(Flow[OutT_co]):
    """Conditional branch table keyed by upstream value or optional ``key`` selector."""

    branches: tuple[tuple[RouteKey, Flow[Any]], ...] = ()
    default: Flow[Any] | None = None
    key: Callable[[Any], Any] | None = None
    _lookup: Mapping[tuple[bool, Any], tuple[str, Flow[Any]]] = field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        branches = tuple((branch_key, branch) for branch_key, branch in self.branches)
        if not branches and self.default is None:
            raise FlowDefinitionError("Route requires at least one branch or a default")
        if self.key is not None and not callable(self.key):
            raise FlowDefinitionError("Route key selector must be callable")
        lookup: dict[tuple[bool, Any], tuple[str, Flow[Any]]] = {}
        for index, (branch_key, branch) in enumerate(branches):
            if not isinstance(branch_key, (str, int, Enum)):
                raise FlowDefinitionError(
                    "Route key must be str, int, bool, or Enum, "
                    f"got {type(branch_key).__name__!r}"
                )
            norm = _route_lookup_key(branch_key)
            if norm in lookup:
                raise FlowDefinitionError(
                    f"Duplicate route key: {_format_route_key(branch_key)}"
                )
            lookup[norm] = (_helpers.route_branch_segment(index), branch)
        object.__setattr__(self, "branches", branches)
        object.__setattr__(self, "_lookup", lookup)

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield branch nodes under ``r{index}`` and optional default ``r*``."""
        for index, (_, branch) in enumerate(self.branches):
            yield ((_helpers.route_branch_segment(index),), branch)
        if self.default is not None:
            yield ((_helpers.PATH_ROUTE_DEFAULT,), self.default)

    def hash_tokens(self) -> list[Any]:
        """Return deterministic hash tokens including route keys and selector."""
        keys = [
            [
                _helpers.qualified_name(type(branch_key)),
                branch_key.name
                if isinstance(branch_key, Enum) and branch_key.name
                else (branch_key.value if isinstance(branch_key, Enum) else branch_key),
            ]
            for branch_key, _ in self.branches
        ]
        return [
            "Route",
            len(self.branches),
            keys,
            self.default is not None,
            _helpers.qualified_name(self.key) if self.key is not None else None,
        ]

    def format_expr(self) -> str:
        """Format this route branch table."""
        parts = [
            f"{_format_route_key(branch_key)}: {branch.format_expr()}"
            for branch_key, branch in self.branches
        ]
        if self.default is not None:
            parts.append(f"...: {self.default.format_expr()}")
        key_part = ", key=..." if self.key is not None else ""
        return f"route({{{', '.join(parts)}}}{key_part})"

    async def _eval(self, session: RunSession, ctx: EvalContext) -> Any:
        decision_path = _helpers.format_node_path(
            (*ctx.node_path, _helpers.PATH_ROUTE_DECISION)
        )
        upstream = _session.extract_single_input(ctx, "route()")
        if self.key is None:
            route_key = upstream
            selected_segment, selected_node = self._match_branch(
                route_key, decision_path
            )
            if session.has_events:
                await session.emit_control_event(
                    "route.decided",
                    decision_path,
                    {"key": route_key, "branch": selected_segment},
                )
            next_ctx = ctx.with_pipe().enter(selected_segment)
            return await selected_node._eval(session, next_ctx)

        with use_flow_context(session.make_control_context(decision_path)):
            route_key = self.key(upstream)
            if inspect.isawaitable(route_key):
                route_key = await route_key
        selected_segment, selected_node = self._match_branch(route_key, decision_path)
        if session.has_events:
            await session.emit_control_event(
                "route.decided",
                decision_path,
                {"key": route_key, "branch": selected_segment},
            )
        next_ctx = ctx.enter(selected_segment, allow_ignoring_entry_args=True)
        return await selected_node._eval(session, next_ctx)

    def _match_branch(self, key: Any, decision_path: str) -> tuple[str, Flow[Any]]:
        try:
            matched = self._lookup.get(_route_lookup_key(key))
        except TypeError:
            matched = None
        if matched is not None:
            return matched
        if self.default is not None:
            return _helpers.PATH_ROUTE_DEFAULT, self.default
        formatted = [_format_route_key(branch_key) for branch_key, _ in self.branches]
        preview = (
            ", ".join(formatted[:8]) + ", ..."
            if len(formatted) > 8
            else ", ".join(formatted)
        )
        raise RoutingError(
            f"route() at {decision_path!r} has no branch matching "
            f"{_format_route_key(key)} "
            f"(available keys: {preview}; add a branch or pass default=...)",
            node_path=decision_path,
        )


def _format_route_key(key: Any) -> str:
    if isinstance(key, Enum) and key.name:
        return f"{type(key).__name__}.{key.name}"
    try:
        return repr(key)
    except Exception:
        return f"<{type(key).__name__} repr failed>"


__all__ = ["Route", "RouteKey"]
