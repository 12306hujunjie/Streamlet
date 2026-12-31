"""Layer 4b: Parallel fan-out workflow node."""

from __future__ import annotations

import functools
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import anyio

from streamlet import _concurrency, _helpers, _session
from streamlet._helpers import NodePath
from streamlet._session import EvalContext, RunSession, _ParallelOutput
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

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield parallel branches under ``p{index}`` segments."""
        for index, branch in enumerate(self.branches):
            yield ((_helpers.parallel_segment(index),), branch)

    def hash_tokens(self) -> list[Any]:
        """Return structure-hash tokens for this parallel fan-out."""
        return ["Parallel", len(self.branches)]

    def format_expr(self) -> str:
        """Format this parallel fan-out expression."""
        rendered = ", ".join(branch.format_expr() for branch in self.branches)
        return f"parallel({rendered})"

    async def _eval(self, session: RunSession, ctx: EvalContext) -> Any:
        branch_tasks = [
            functools.partial(
                branch._eval,
                session,
                ctx.enter(
                    _helpers.parallel_segment(index),
                    allow_ignoring_entry_args=True,
                ),
            )
            for index, branch in enumerate(self.branches)
        ]
        if not session.has_events:
            results = await _concurrency._run_parallel(
                branch_tasks, concurrency=session.concurrency
            )
            return _ParallelOutput(
                tuple(_session.unwrap_pipe(result) for result in results)
            )
        return await self._eval_with_events(session, ctx, branch_tasks)

    async def _eval_with_events(
        self,
        session: RunSession,
        ctx: EvalContext,
        branch_tasks: Sequence[Callable[[], Awaitable[Any]]],
    ) -> Any:
        parallel_path = _helpers.format_node_path(
            (*ctx.node_path, _helpers.PATH_PARALLEL_CONTROL)
        )
        branch_count = len(self.branches)
        await session.emit_control_event(
            "parallel.started",
            parallel_path,
            {"branches": branch_count},
        )
        started_ns = time.perf_counter_ns()
        status = "failed"
        is_cancel = False
        try:
            results = await _concurrency._run_parallel(
                branch_tasks, concurrency=session.concurrency
            )
            status = "succeeded"
        except anyio.get_cancelled_exc_class():
            status = "cancelled"
            is_cancel = True
            raise
        finally:
            elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
            await session.emit_control_event(
                "parallel.finished",
                parallel_path,
                {"branches": branch_count, "status": status},
                duration_ms=elapsed_ms,
                shield=is_cancel,
            )
        return _ParallelOutput(
            tuple(_session.unwrap_pipe(result) for result in results)
        )


__all__ = ["Parallel"]
