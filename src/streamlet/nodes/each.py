"""Dynamic fan-out node applying a body to every upstream item."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from streamlet._concurrency import run_indexed
from streamlet._helpers import format_node_path, validate_positive_int
from streamlet.exceptions import FlowDefinitionError, InputValidationError
from streamlet.nodes.base import (
    EvalContext,
    EvalSession,
    Flow,
    require_flow,
    unwrap_pipe,
)

OutT_co = TypeVar("OutT_co", covariant=True)


@dataclass(frozen=True, slots=True, repr=False)
class Each(Flow[OutT_co]):
    """Apply ``body`` to each upstream item concurrently; results keep item order."""

    body: Flow[Any]
    concurrency: int | None = None

    def __post_init__(self) -> None:
        require_flow(self.body)
        if self.concurrency is not None:
            try:
                validate_positive_int("concurrency", self.concurrency)
            except (TypeError, ValueError) as exc:
                raise FlowDefinitionError(str(exc)) from exc

    def format_expr(self) -> str:
        """Render ``each(body)``."""
        limit = "" if self.concurrency is None else f", concurrency={self.concurrency}"
        return f"each({self.body.format_expr()}{limit})"

    async def _eval(self, session: EvalSession, ctx: EvalContext) -> Any:
        items = _items(ctx.single_input("each()"), format_node_path(ctx.node_path))
        if not items:
            return []

        async def item(index: int) -> Any:
            child = EvalContext(
                node_path=(*ctx.node_path, f"e{index}"), pipe=items[index]
            )
            return unwrap_pipe(await self.body._eval(session, child))

        limits = [n for n in (self.concurrency, session.concurrency) if n is not None]
        return await run_indexed(
            len(items), item, limit=min(limits) if limits else None
        )


def _items(value: Any, node_path: str) -> list[Any]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(
        value, Iterable
    ):
        raise InputValidationError(
            "each() needs a non-string, non-mapping iterable, "
            f"got {type(value).__name__}",
            node_path=node_path,
        )
    return list(value)
