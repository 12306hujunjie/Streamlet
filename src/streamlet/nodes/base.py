"""Layer 4a: Flow base class, Sequence node, and associative flatten_sequence."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from collections.abc import Sequence as PySequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar, cast

from streamlet import _helpers, _session
from streamlet._context import NO_PIPE
from streamlet._helpers import NodePath
from streamlet._session import EvalContext, RunSession
from streamlet.exceptions import FlowDefinitionError

OutT_co = TypeVar("OutT_co", covariant=True)
_NextT = TypeVar("_NextT")


class Flow(ABC, Generic[OutT_co]):
    """Immutable declarative workflow node and composable flow base class."""

    __slots__ = ("_cached_hash",)

    def run(self, /, *args: Any, **kwargs: Any) -> OutT_co:
        """Execute synchronously via the active :class:`~streamlet.Runtime`."""
        return cast(OutT_co, _session.get_runtime().run(self, *args, **kwargs))

    async def arun(self, /, *args: Any, **kwargs: Any) -> OutT_co:
        """Execute asynchronously via the active :class:`~streamlet.Runtime`."""
        return cast(OutT_co, await _session.get_runtime().arun(self, *args, **kwargs))

    def run_with(
        self,
        args: PySequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> OutT_co:
        """Execute synchronously via the active runtime with explicit run options."""
        return cast(
            OutT_co,
            _session.get_runtime().run_with(
                self,
                args=args,
                kwargs=kwargs,
                run_id=run_id,
                flow_name=flow_name,
                metadata=metadata,
            ),
        )

    async def arun_with(
        self,
        args: PySequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> OutT_co:
        """Execute asynchronously via the active runtime with explicit run options."""
        return cast(
            OutT_co,
            await _session.get_runtime().arun_with(
                self,
                args=args,
                kwargs=kwargs,
                run_id=run_id,
                flow_name=flow_name,
                metadata=metadata,
            ),
        )

    def __rshift__(self, other: Flow[_NextT]) -> Flow[_NextT]:
        """Compose this flow sequentially with ``other``."""
        return cast(Flow[_NextT], flatten_sequence(self, _require_flow(other)))

    def default_name(self) -> str:
        """Return the default display flow name derived from this node."""
        return "flow"

    def _needs_grouping(self) -> bool:
        return False

    @abstractmethod
    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield ``(relative_segments, child_node)`` pairs in canonical order."""

    @abstractmethod
    def hash_tokens(self) -> list[Any]:
        """Return deterministic structure-hash token payload for this node."""

    @abstractmethod
    def format_expr(self) -> str:
        """Return human-readable DSL expression for ``repr``."""

    @abstractmethod
    async def _eval(self, session: RunSession, ctx: EvalContext) -> Any:
        """Evaluate this node asynchronously within ``session``."""

    def __repr__(self) -> str:
        return f"Flow({self.format_expr()})"


@dataclass(frozen=True, slots=True, repr=False)
class Sequence(Flow[OutT_co]):
    """Sequential pipeline node with automatic associative flattening."""

    nodes: tuple[Flow[Any], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", _flatten_nodes(self.nodes))

    def _needs_grouping(self) -> bool:
        return True

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield sequential children under ``s{index}`` segments."""
        for index, item in enumerate(self.nodes):
            yield ((_helpers.sequence_segment(index),), item)

    def hash_tokens(self) -> list[Any]:
        """Return structure-hash tokens for this sequence."""
        return ["Sequence", len(self.nodes)]

    def format_expr(self) -> str:
        """Format this sequence with ``>>`` separators."""
        return " >> ".join(_format_grouped(child) for child in self.nodes)

    async def _eval(self, session: RunSession, ctx: EvalContext) -> Any:
        current_ctx = ctx
        result: Any = NO_PIPE
        for index, child in enumerate(self.nodes):
            result = await child._eval(
                session,
                current_ctx.enter(_helpers.sequence_segment(index)),
            )
            current_ctx = ctx.with_pipe(result)
        return result


def flatten_sequence(*nodes: Flow[Any]) -> Flow[Any]:
    """Compose nodes sequentially with associative flattening."""
    flat = _flatten_nodes(nodes)
    if len(flat) == 1:
        return flat[0]
    return Sequence(nodes=flat)


# --- Private Formatting & Coercion Helpers ---


def _flatten_nodes(nodes: Iterable[Flow[Any]]) -> tuple[Flow[Any], ...]:
    flat = [
        inner
        for item in nodes
        for inner in (item.nodes if isinstance(item, Sequence) else (item,))
    ]
    if not flat:
        raise FlowDefinitionError("Sequence requires at least one node")
    return tuple(flat)


def _format_grouped(node: Flow[Any]) -> str:
    rendered = node.format_expr()
    return f"({rendered})" if node._needs_grouping() else rendered


def _require_flow(obj: Any) -> Flow[Any]:
    if isinstance(obj, Flow):
        return obj
    if callable(obj):
        name = getattr(obj, "__name__", None) or type(obj).__name__
        raise FlowDefinitionError(
            f"Expected Flow, got plain callable {name!r} "
            "(hint: wrap it with @node first)"
        )
    raise FlowDefinitionError(f"Expected Flow, got {type(obj).__name__!r}")


__all__ = ["Flow", "Sequence", "flatten_sequence"]
