"""Layer 4b: Route conditional branching node and RouteKey type alias."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeAlias, TypeVar

from streamlet import _helpers, _node_path, _session
from streamlet._node_path import NodePath
from streamlet._session import EvalContext, RunSession, SavedOutputs
from streamlet.exceptions import FlowDefinitionError, RoutingError
from streamlet.nodes.base import Flow

OutT_co = TypeVar("OutT_co", covariant=True)
RouteKey: TypeAlias = str | int | bool | Enum


@dataclass(frozen=True, slots=True, repr=False)
class Route(Flow[OutT_co]):
    """Conditional branch table keyed by upstream ``str | int | bool | Enum``."""

    branches: tuple[tuple[RouteKey, Flow[Any]], ...] = ()
    default: Flow[Any] | None = None

    def __post_init__(self) -> None:
        branches = tuple((key, branch) for key, branch in self.branches)
        if not branches and self.default is None:
            raise FlowDefinitionError("Route requires at least one branch or a default")
        seen: set[RouteKey] = set()
        for key, _ in branches:
            if not isinstance(key, (str, int, Enum)):
                raise FlowDefinitionError(
                    "Route key must be str, int, bool, or Enum, "
                    f"got {type(key).__name__!r}"
                )
            if key in seen:
                raise FlowDefinitionError(
                    f"Duplicate route key: {_format_route_key(key)}"
                )
            seen.add(key)
        object.__setattr__(self, "branches", branches)

    def _output_label(self) -> str:
        return "route()"

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield branch nodes under ``r{index}`` and optional default ``r*``."""
        for index, (_, branch) in enumerate(self.branches):
            yield ((_node_path.route_branch_segment(index),), branch)
        if self.default is not None:
            yield ((_node_path.PATH_ROUTE_DEFAULT,), self.default)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return deterministic hash tokens including route keys."""
        del output_paths
        keys = [
            [
                _helpers.qualified_name(type(key)),
                key.name
                if isinstance(key, Enum) and key.name
                else (key.value if isinstance(key, Enum) else key),
            ]
            for key, _ in self.branches
        ]
        return ["Route", len(self.branches), keys, self.default is not None]

    def format_expr(self) -> str:
        """Format this route branch table."""
        parts = [
            f"{_format_route_key(key)}: {branch.format_expr()}"
            for key, branch in self.branches
        ]
        if self.default is not None:
            parts.append(f"...: {self.default.format_expr()}")
        return f"route({{{', '.join(parts)}}})"

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        decision_path = _node_path.format_node_path(
            (*ctx.node_path, _node_path.PATH_ROUTE_DECISION)
        )
        route_key = _session.extract_single_input(ctx, "route()")
        selected_segment, selected_node = self._match_branch(route_key, decision_path)
        next_ctx = ctx.with_pipe().enter(selected_segment)
        return await selected_node._eval(
            session, next_ctx, _session.clone_outputs(saved)
        )

    def _match_branch(self, key: Any, decision_path: str) -> tuple[str, Flow[Any]]:
        lookup = {
            branch_key: (_node_path.route_branch_segment(index), branch_node)
            for index, (branch_key, branch_node) in enumerate(self.branches)
        }
        try:
            matched = lookup.get(key)
        except TypeError:
            matched = None
        if matched is not None:
            return matched
        if self.default is not None:
            return _node_path.PATH_ROUTE_DEFAULT, self.default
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


# --- Private Route Key Formatting ---


def _format_route_key(key: Any) -> str:
    if isinstance(key, Enum) and key.name:
        return f"{type(key).__name__}.{key.name}"
    try:
        return repr(key)
    except Exception:
        return f"<{type(key).__name__} repr failed>"


__all__ = ["Route", "RouteKey"]
