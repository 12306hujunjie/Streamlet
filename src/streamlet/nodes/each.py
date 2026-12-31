"""Layer 4b: Each dynamic parallel fan-out node."""

from __future__ import annotations

import functools
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from streamlet import _concurrency, _helpers, _session
from streamlet._helpers import NodePath
from streamlet._session import EvalContext, RunSession
from streamlet.exceptions import FlowDefinitionError, InputValidationError
from streamlet.nodes.base import Flow

OutT_co = TypeVar("OutT_co", covariant=True)


@dataclass(frozen=True, slots=True, repr=False)
class Each(Flow[OutT_co]):
    """Dynamic parallel fan-out applying ``body`` over each item in an iterable."""

    body: Flow[Any]
    concurrency: int | None = None

    def __post_init__(self) -> None:
        if self.concurrency is not None:
            try:
                validated = _helpers.validate_positive_int(
                    "concurrency", self.concurrency
                )
            except (TypeError, ValueError) as exc:
                raise FlowDefinitionError(str(exc)) from exc
            object.__setattr__(self, "concurrency", validated)

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield the body node under the ``e*`` wildcard segment."""
        yield ((_helpers.PATH_EACH_WILDCARD,), self.body)

    def hash_tokens(self) -> list[Any]:
        """Return structure-hash tokens for this ``each()`` node."""
        return ["Each"]

    def format_expr(self) -> str:
        """Format this ``each()`` expression."""
        rendered_body = self.body.format_expr()
        suffix = (
            f", concurrency={self.concurrency}" if self.concurrency is not None else ""
        )
        return f"each({rendered_body}{suffix})"

    async def _eval(self, session: RunSession, ctx: EvalContext) -> Any:
        each_path = _helpers.format_node_path(
            (*ctx.node_path, _helpers.PATH_EACH_CONTROL)
        )
        items = _validate_each_items(
            _session.extract_single_input(ctx, "each()"),
            node_path=_helpers.format_node_path(ctx.node_path),
        )
        if session.has_events:
            await session.emit_control_event(
                "each.started",
                each_path,
                {"total": len(items)},
            )
        if not items:
            return []
        limit = _effective_concurrency(self.concurrency, session.concurrency)

        async def _run_item(index: int) -> Any:
            item_path = (*ctx.node_path, _helpers.each_segment(index))
            item_ctx = EvalContext(node_path=item_path, pipe=items[index])
            return await self.body._eval(session, item_ctx)

        if limit is not None:
            results = await _concurrency._run_indexed_pool(
                len(items), _run_item, concurrency=limit
            )
        else:
            item_tasks = [
                functools.partial(_run_item, index) for index in range(len(items))
            ]
            results = await _concurrency._run_parallel(item_tasks, concurrency=None)
        return [_session.unwrap_pipe(result) for result in results]


def _effective_concurrency(
    each_concurrency: int | None, session_concurrency: int | None
) -> int | None:
    if each_concurrency is None:
        return session_concurrency
    if session_concurrency is None:
        return each_concurrency
    return min(each_concurrency, session_concurrency)


def _validate_each_items(value: Any, *, node_path: str | None = None) -> list[Any]:
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise InputValidationError(
            "each() rejects str/bytes/Mapping to avoid splitting characters or dict "
            f"keys (got {type(value).__name__}); wrap it in a list or pass "
            ".items()/.values()",
            node_path=node_path,
        )
    if not isinstance(value, Iterable):
        raise InputValidationError(
            f"each() requires an iterable, got {type(value).__name__}",
            node_path=node_path,
        )
    return list(value)


__all__ = ["Each"]
