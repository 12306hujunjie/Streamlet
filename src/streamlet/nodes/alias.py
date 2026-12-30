"""Layer 4b: Alias wrapper node for unambiguous .output references."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from streamlet import _node_path, _session
from streamlet._node_path import NodePath
from streamlet._session import EvalContext, RunSession, SavedOutputs
from streamlet.nodes.base import Flow

OutT_co = TypeVar("OutT_co", covariant=True)


@dataclass(frozen=True, slots=True, repr=False)
class Alias(Flow[OutT_co]):
    """Named wrapper node enabling unambiguous ``.output`` references."""

    alias: str
    target: Flow[OutT_co]

    def __post_init__(self) -> None:
        _node_path.require_non_empty_str("Alias alias", self.alias)

    def default_name(self) -> str:
        """Return this alias name as the default flow name."""
        return self.alias

    def _output_path(self, base: NodePath) -> NodePath | None:
        return (*base, _node_path.alias_segment(self.alias))

    def _supports_output_ref(self) -> bool:
        return True

    def _discard_output_name(self) -> str | None:
        return self.target._discard_output_name()

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield the aliased target under ``n[{alias}]``."""
        yield ((_node_path.alias_segment(self.alias),), self.target)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structure-hash tokens for this alias."""
        del output_paths
        return ["Alias", self.alias]

    def format_expr(self) -> str:
        """Format this alias expression."""
        return f"alias({self.alias!r}, {self.target.format_expr()})"

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        segment = _node_path.alias_segment(self.alias)
        alias_path = (*ctx.node_path, segment)
        alias_static = ctx.local_static_path(alias_path)
        result = await self.target._eval(session, ctx.enter(segment), saved)
        session.save_output(
            alias_static, alias_path, _session.no_pipe_to_none(result), saved
        )
        return result


__all__ = ["Alias"]
