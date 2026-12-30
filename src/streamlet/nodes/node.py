"""Layer 4b: Leaf workflow Node directly owning its NodeSpec."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Generic, ParamSpec, TypeVar, cast

from streamlet import _node_path, _session
from streamlet._context import NO_PIPE
from streamlet._node_path import NodePath
from streamlet._session import EvalContext, RunSession, SavedOutputs
from streamlet.nodes.base import Flow
from streamlet.spec import NodeSpec

P = ParamSpec("P")
R_co = TypeVar("R_co", covariant=True)


@dataclass(frozen=True, slots=True, repr=False)
class Node(Flow[R_co], Generic[P, R_co]):
    """Immutable leaf workflow node directly owning its :class:`NodeSpec`."""

    spec: NodeSpec

    @property
    def fn(self) -> Callable[P, Any]:
        """Return the original wrapped Python callable."""
        return cast(Callable[P, Any], self.spec.fn)

    @property
    def id(self) -> str:
        """Return the deterministic node identifier."""
        return self.spec.id

    @property
    def name(self) -> str:
        """Return the logical display and node-path name."""
        return self.spec.name

    @property
    def discard_output(self) -> bool:
        """Return whether this node discards its return value from the pipe."""
        return self.spec.discard_output

    @property
    def metadata(self) -> Mapping[str, Any]:
        """Return the frozen node metadata mapping."""
        return self.spec.metadata

    def run(self, /, *args: P.args, **kwargs: P.kwargs) -> R_co:
        """Execute synchronously via the active :class:`~streamlet.Runtime`."""
        return cast(R_co, _session.get_runtime().run(self, *args, **kwargs))

    async def arun(self, /, *args: P.args, **kwargs: P.kwargs) -> R_co:
        """Execute asynchronously via the active :class:`~streamlet.Runtime`."""
        return cast(R_co, await _session.get_runtime().arun(self, *args, **kwargs))

    def default_name(self) -> str:
        """Return this leaf node's logical name."""
        return self.spec.name

    def _output_path(self, base: NodePath) -> NodePath | None:
        return (*base, _node_path.node_segment(self.spec.name))

    def _supports_output_ref(self) -> bool:
        return True

    def _discard_output_name(self) -> str | None:
        return self.spec.name if self.spec.discard_output else None

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield no children for a leaf node."""
        return iter(())

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structure-hash tokens for this leaf node."""
        del output_paths
        return ["Node", self.spec.id, self.spec.name, self.spec.discard_output]

    def format_expr(self) -> str:
        """Return the leaf node's display name."""
        return self.spec.name

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        node_path = (*ctx.node_path, _node_path.node_segment(self.spec.name))
        leaf_static = ctx.local_static_path(node_path)
        result = await session.run_leaf(self.spec, node_path, leaf_static, ctx)
        session.save_output(leaf_static, node_path, result, saved)
        return NO_PIPE if self.spec.discard_output else result

    def __reduce__(self) -> tuple[Any, ...]:
        return (Node, (self.spec,))

    def __repr__(self) -> str:
        return f"Node({self.spec.id!r})"


__all__ = ["Node"]
