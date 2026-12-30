"""Layer 4b: Safe fault-isolation node returning Result."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from streamlet import _node_path, _session
from streamlet._node_path import NodePath
from streamlet._results import Result
from streamlet._session import EvalContext, RunSession, SavedOutputs
from streamlet.nodes.base import Flow, _contains_uncatchable_error

OutT_co = TypeVar("OutT_co", covariant=True)


@dataclass(frozen=True, slots=True, repr=False)
class Safe(Flow[Result[OutT_co]]):
    """Fault-isolation node capturing outcomes into :class:`Result`."""

    target: Flow[OutT_co]

    def _output_label(self) -> str:
        return "safe()"

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield the wrapped target under the ``safe`` segment."""
        yield ((_node_path.PATH_SAFE,), self.target)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structure-hash tokens for this ``safe()`` wrapper."""
        del output_paths
        return ["Safe"]

    def format_expr(self) -> str:
        """Format this ``safe()`` expression."""
        return f"safe({self.target.format_expr()})"

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        try:
            value = await self.target._eval(
                session,
                ctx.enter(_node_path.PATH_SAFE),
                _session.clone_outputs(saved),
            )
        except Exception as exc:
            if _contains_uncatchable_error(exc):
                raise
            error_record = session.capture_error(exc)
            session.release_error(exc)
            return Result.failure(error_record)
        return Result.success(_session.no_pipe_to_none(value))


__all__ = ["Safe"]
