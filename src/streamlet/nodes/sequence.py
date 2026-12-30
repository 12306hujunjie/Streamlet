"""Layer 4b: Sequence pipeline node and associative flatten_sequence helper."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from streamlet import _node_path
from streamlet._context import NO_PIPE
from streamlet._node_path import NodePath
from streamlet._session import EvalContext, RunSession, SavedOutputs
from streamlet.exceptions import FlowDefinitionError
from streamlet.nodes.base import Flow, _format_grouped

OutT_co = TypeVar("OutT_co", covariant=True)


@dataclass(frozen=True, slots=True, repr=False)
class Sequence(Flow[OutT_co]):
    """Sequential pipeline node with automatic associative flattening."""

    nodes: tuple[Flow[Any], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", _flatten_nodes(self.nodes))

    def _output_label(self) -> str:
        return "pipeline (>>)"

    def _needs_grouping(self) -> bool:
        return True

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield sequential children under ``s{index}`` segments."""
        for index, item in enumerate(self.nodes):
            yield ((_node_path.sequence_segment(index),), item)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structure-hash tokens for this sequence."""
        del output_paths
        return ["Sequence", len(self.nodes)]

    def format_expr(self) -> str:
        """Format this sequence with ``>>`` separators."""
        return " >> ".join(_format_grouped(child) for child in self.nodes)

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        current_ctx = ctx
        result: Any = NO_PIPE
        for index, child in enumerate(self.nodes):
            result = await child._eval(
                session,
                current_ctx.enter(_node_path.sequence_segment(index)),
                saved,
            )
            current_ctx = ctx.with_pipe(result)
        return result


def flatten_sequence(*nodes: Flow[Any]) -> Flow[Any]:
    """Compose nodes sequentially with associative flattening."""
    flat = _flatten_nodes(nodes)
    if len(flat) == 1:
        return flat[0]
    return Sequence(nodes=flat)


# --- Private Sequence Helpers ---


def _flatten_nodes(nodes: Iterable[Flow[Any]]) -> tuple[Flow[Any], ...]:
    flat = [
        inner
        for item in nodes
        for inner in (item.nodes if isinstance(item, Sequence) else (item,))
    ]
    if not flat:
        raise FlowDefinitionError("Sequence requires at least one node")
    return tuple(flat)


__all__ = ["Sequence", "flatten_sequence"]
