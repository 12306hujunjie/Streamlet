"""Layer 4b: Loop bounded iteration workflow node."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any, Literal, TypeVar

from streamlet import _helpers, _session
from streamlet._context import NO_PIPE, use_flow_context
from streamlet._helpers import NodePath
from streamlet._session import EvalContext, RunSession
from streamlet.exceptions import FlowDefinitionError, LoopExhaustedError
from streamlet.nodes.base import Flow

OutT_co = TypeVar("OutT_co", covariant=True)


@dataclass(frozen=True, slots=True, repr=False)
class Loop(Flow[OutT_co]):
    """Bounded loop node supporting fixed counts and predicate stopping."""

    body: Flow[OutT_co]
    max_steps: int
    until: Callable[[Any], Any] | None = None
    on_exhausted: Literal["return", "raise"] = "return"

    def __post_init__(self) -> None:
        try:
            validated = _helpers.validate_positive_int("max_steps", self.max_steps)
        except (TypeError, ValueError) as exc:
            raise FlowDefinitionError(str(exc)) from exc
        object.__setattr__(self, "max_steps", validated)
        if self.until is not None and not callable(self.until):
            raise FlowDefinitionError("Loop until predicate must be callable")
        if self.on_exhausted not in ("return", "raise"):
            raise FlowDefinitionError(
                "Loop on_exhausted must be 'return' or 'raise', "
                f"got {self.on_exhausted!r}"
            )
        if self.on_exhausted == "raise" and self.until is None:
            raise FlowDefinitionError(
                "loop(on_exhausted='raise') requires an 'until' predicate"
            )

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield the loop body under the ``i*`` wildcard segment."""
        yield ((_helpers.PATH_LOOP_WILDCARD,), self.body)

    def hash_tokens(self) -> list[Any]:
        """Return structure-hash tokens for this loop."""
        return [
            "Loop",
            self.max_steps,
            _helpers.qualified_name(self.until) if self.until else None,
            self.on_exhausted,
        ]

    def format_expr(self) -> str:
        """Format this loop expression."""
        until_part = ", until=..." if self.until is not None else ""
        exhausted_part = (
            ", on_exhausted='raise'" if self.on_exhausted == "raise" else ""
        )
        return (
            f"loop({self.body.format_expr()}{until_part}, "
            f"max_steps={self.max_steps}{exhausted_part})"
        )

    async def _eval(self, session: RunSession, ctx: EvalContext) -> Any:
        loop_path = _helpers.format_node_path(
            (*ctx.node_path, _helpers.PATH_LOOP_CONTROL)
        )
        current_ctx = ctx
        last_value: Any = NO_PIPE
        for iteration in range(self.max_steps):
            iter_path = (*ctx.node_path, _helpers.loop_segment(iteration))
            iter_ctx = replace(current_ctx, node_path=iter_path)
            value = await self.body._eval(session, iter_ctx)
            last_value = value
            done = False
            if self.until is not None:
                until_path = _helpers.format_node_path(
                    (*iter_path, _helpers.PATH_LOOP_CONTROL)
                )
                with use_flow_context(session.make_control_context(until_path)):
                    predicate_result = self.until(_session.unwrap_pipe(value))
                    if inspect.isawaitable(predicate_result):
                        predicate_result = await predicate_result
                done = bool(predicate_result)
            if session.has_events:
                await session.emit_control_event(
                    "loop.step",
                    loop_path,
                    {
                        "step": iteration + 1,
                        "max_steps": self.max_steps,
                        "done": done,
                    },
                )
            if done:
                return last_value
            current_ctx = ctx.with_pipe(last_value)
        if self.on_exhausted == "raise":
            raise LoopExhaustedError(
                f"loop() reached max_steps={self.max_steps} without satisfying 'until'",
                max_steps=self.max_steps,
                last_value=_session.unwrap_pipe(last_value),
                node_path=loop_path,
            )
        return last_value


__all__ = ["Loop"]
