"""Static parallel fan-out node."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeVar

from streamlet._concurrency import run_indexed
from streamlet.exceptions import FlowDefinitionError
from streamlet.nodes.base import (
    EvalContext,
    EvalSession,
    Flow,
    ParallelOutput,
    require_flow,
    unwrap_pipe,
)

OutT_co = TypeVar("OutT_co", covariant=True)


@dataclass(frozen=True, slots=True, repr=False)
class Parallel(Flow[OutT_co]):
    """Run branches concurrently; the result is a tuple in branch order."""

    branches: tuple[Flow[Any], ...]

    def __post_init__(self) -> None:
        frozen = tuple(require_flow(b) for b in self.branches)
        if not frozen:
            raise FlowDefinitionError("parallel() requires at least one branch")
        object.__setattr__(self, "branches", frozen)

    def format_expr(self) -> str:
        """Render ``parallel(a, b)``."""
        return f"parallel({', '.join(b.format_expr() for b in self.branches)})"

    async def _eval(self, session: EvalSession, ctx: EvalContext) -> Any:
        async def branch(index: int) -> Any:
            child = ctx.enter(f"p{index}", allow_ignoring_entry_args=True)
            return unwrap_pipe(await self.branches[index]._eval(session, child))

        results = await run_indexed(
            len(self.branches), branch, limit=session.concurrency
        )
        return ParallelOutput(tuple(results))
