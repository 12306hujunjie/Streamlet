"""Layer 4b: Parallel fan-out workflow node."""

from __future__ import annotations

import functools
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from streamlet import _concurrency, _node_path, _session
from streamlet._node_path import NodePath
from streamlet._session import EvalContext, RunSession, SavedOutputs
from streamlet.exceptions import FlowDefinitionError
from streamlet.nodes.base import Flow

OutT_co = TypeVar("OutT_co", covariant=True)


@dataclass(frozen=True, slots=True, repr=False)
class Parallel(Flow[OutT_co]):
    """Static parallel fan-out returning a tuple of branch outputs."""

    branches: tuple[Flow[Any], ...]

    def __post_init__(self) -> None:
        branches = tuple(self.branches)
        if not branches:
            raise FlowDefinitionError("Parallel requires at least one branch")
        object.__setattr__(self, "branches", branches)

    def _output_label(self) -> str:
        return "parallel()"

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield parallel branches under ``p{index}`` segments."""
        for index, branch in enumerate(self.branches):
            yield ((_node_path.parallel_segment(index),), branch)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structure-hash tokens for this parallel fan-out."""
        del output_paths
        return ["Parallel", len(self.branches)]

    def format_expr(self) -> str:
        """Format this parallel fan-out expression."""
        rendered = ", ".join(branch.format_expr() for branch in self.branches)
        return f"parallel({rendered})"

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        branch_outputs = [_session.clone_outputs(saved) for _ in self.branches]
        branch_tasks = [
            functools.partial(
                branch._eval,
                session,
                ctx.enter(_node_path.parallel_segment(index)),
                branch_outputs[index],
            )
            for index, branch in enumerate(self.branches)
        ]
        results = await _concurrency._run_parallel(
            branch_tasks, concurrency=session.concurrency
        )
        for local_outputs in branch_outputs:
            saved.update(local_outputs)
        return tuple(_session.no_pipe_to_none(result) for result in results)


__all__ = ["Parallel"]
