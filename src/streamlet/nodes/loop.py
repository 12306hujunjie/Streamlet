"""Bounded loop node."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal, TypeVar

from streamlet._helpers import (
    PATH_LOOP_CONTROL,
    format_node_path,
    validate_positive_int,
)
from streamlet.exceptions import FlowDefinitionError, LoopExhaustedError
from streamlet.nodes.base import (
    NO_PIPE,
    EvalContext,
    EvalSession,
    Flow,
    require_flow,
    unwrap_pipe,
)

OutT_co = TypeVar("OutT_co", covariant=True)


@dataclass(frozen=True, slots=True, repr=False)
class Loop(Flow[OutT_co]):
    """Repeat ``body`` up to ``max_steps`` times, stopping once ``until`` holds."""

    body: Flow[OutT_co]
    max_steps: int
    until: Callable[[Any], Any] | None = None
    on_exhausted: Literal["return", "raise"] = "return"

    def __post_init__(self) -> None:
        require_flow(self.body)
        try:
            validate_positive_int("max_steps", self.max_steps)
        except (TypeError, ValueError) as exc:
            raise FlowDefinitionError(str(exc)) from exc
        if self.until is not None and not callable(self.until):
            raise FlowDefinitionError("loop until must be callable")
        if self.on_exhausted not in ("return", "raise"):
            raise FlowDefinitionError("loop on_exhausted must be 'return' or 'raise'")
        if self.on_exhausted == "raise" and self.until is None:
            raise FlowDefinitionError("loop(on_exhausted='raise') requires until=")

    def format_expr(self) -> str:
        """Render ``loop(body, max_steps=n)``."""
        until = ", until=..." if self.until is not None else ""
        return f"loop({self.body.format_expr()}{until}, max_steps={self.max_steps})"

    async def _eval(self, session: EvalSession, ctx: EvalContext) -> Any:
        current, value = ctx, NO_PIPE
        for step in range(self.max_steps):
            step_path = (*ctx.node_path, f"i{step}")
            value = await self.body._eval(
                session, replace(current, node_path=step_path)
            )
            if self.until is not None:
                control = format_node_path((*step_path, PATH_LOOP_CONTROL))
                with session.control_scope(control):
                    done = self.until(unwrap_pipe(value))
                    if inspect.isawaitable(done):
                        done = await done
                if done:
                    return value
            current = ctx.with_pipe(value)
        if self.on_exhausted == "raise":
            raise LoopExhaustedError(
                f"loop() reached max_steps={self.max_steps} without satisfying until",
                max_steps=self.max_steps,
                last_value=unwrap_pipe(value),
                node_path=format_node_path(ctx.node_path),
            )
        return value
