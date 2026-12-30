"""Layer 4b: Loop bounded iteration workflow node."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any, TypeVar

from streamlet import _helpers, _node_path, _session
from streamlet._context import NO_PIPE
from streamlet._node_path import NodePath
from streamlet._session import EvalContext, RunSession, SavedOutputs
from streamlet.exceptions import FlowDefinitionError
from streamlet.nodes.base import Flow

OutT_co = TypeVar("OutT_co", covariant=True)


@dataclass(frozen=True, slots=True, repr=False)
class Loop(Flow[OutT_co]):
    """Bounded loop node supporting fixed counts and predicate stopping."""

    body: Flow[OutT_co]
    max_steps: int
    until: Callable[[Any], Any] | None = None

    def __post_init__(self) -> None:
        try:
            validated = _helpers.validate_positive_int("max_steps", self.max_steps)
        except (TypeError, ValueError) as exc:
            raise FlowDefinitionError(str(exc)) from exc
        object.__setattr__(self, "max_steps", validated)
        if self.until is not None and not callable(self.until):
            raise FlowDefinitionError("Loop until predicate must be callable")

    def _output_label(self) -> str:
        return "loop()"

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield the loop body under the ``i*`` wildcard segment."""
        yield ((_node_path.PATH_LOOP_WILDCARD,), self.body)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structure-hash tokens for this loop."""
        del output_paths
        return [
            "Loop",
            self.max_steps,
            _helpers.qualified_name(self.until) if self.until else None,
        ]

    def format_expr(self) -> str:
        """Format this loop expression."""
        until_part = ", until=..." if self.until is not None else ""
        return (
            f"loop({self.body.format_expr()}{until_part}, max_steps={self.max_steps})"
        )

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        loop_static = ctx.local_static_path(ctx.node_path)
        current_ctx = ctx
        last_value: Any = NO_PIPE
        for iteration in range(self.max_steps):
            iter_path = (*ctx.node_path, _node_path.loop_segment(iteration))
            iter_ctx = replace(
                current_ctx,
                node_path=iter_path,
                scope_path_stack=(*ctx.scope_path_stack, iter_path),
            )
            value = await self.body._eval(
                session, iter_ctx, _session.clone_outputs(saved)
            )
            last_value = value
            if self.until is not None:
                predicate_result = self.until(_session.no_pipe_to_none(value))
                if inspect.isawaitable(predicate_result):
                    predicate_result = await predicate_result
                if predicate_result:
                    return last_value
            current_ctx = ctx.with_pipe(last_value, repeat_loop_path=loop_static)
        return last_value


__all__ = ["Loop"]
