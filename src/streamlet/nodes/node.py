"""Layer 4b: Leaf workflow Node directly owning its NodeSpec."""

from __future__ import annotations

from collections.abc import Callable, Coroutine, Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any, Generic, ParamSpec, TypeVar, cast, overload

from streamlet import _helpers, _node_path, _session
from streamlet._context import NO_PIPE
from streamlet._node_path import NodePath
from streamlet._session import EvalContext, RunSession
from streamlet.exceptions import ErrorRecord, FlowDefinitionError
from streamlet.nodes.base import Flow
from streamlet.spec import NodeSpec, RetryPolicy

P = ParamSpec("P")
R_co = TypeVar("R_co", covariant=True)
_FbT = TypeVar("_FbT")


@dataclass(frozen=True, slots=True, repr=False)
class Node(Flow[R_co], Generic[P, R_co]):
    """Immutable leaf workflow node directly owning its :class:`NodeSpec`."""

    spec: NodeSpec

    @property
    def fn(self) -> Callable[P, Any]:
        """Return the original wrapped Python callable."""
        return cast(Callable[P, Any], self.spec.fn)

    @property
    def name(self) -> str:
        """Return the logical display and node-path name."""
        return self.spec.name

    @property
    def tags(self) -> frozenset[str]:
        """Return capability tags declared on this leaf node."""
        return self.spec.tags

    @property
    def retry(self) -> RetryPolicy | None:
        """Return the configured retry policy, or ``None``."""
        return self.spec.retry

    @property
    def timeout(self) -> float | None:
        """Return the configured per-attempt timeout in seconds, or ``None``."""
        return self.spec.timeout

    @property
    def discard_output(self) -> bool:
        """Return whether this node discards its return value from the pipe."""
        return self.spec.discard_output

    @property
    def metadata(self) -> Mapping[str, Any]:
        """Return the frozen node metadata mapping."""
        return self.spec.metadata

    @property
    def fallback(self) -> Callable[..., Any] | None:
        """Return the configured node-level fallback callable, or ``None``."""
        return self.spec.fallback

    def with_name(self, name: str) -> Node[P, R_co]:
        """Return a new immutable :class:`Node` with updated display ``name``."""
        _node_path.require_non_empty_str("Node name", name)
        return Node(replace(self.spec, name=name))

    @overload
    def with_fallback(self, fallback: None) -> Node[P, R_co]: ...

    @overload
    def with_fallback(
        self, fallback: Callable[[], Coroutine[Any, Any, _FbT]]
    ) -> Node[P, R_co | _FbT]: ...

    @overload
    def with_fallback(
        self, fallback: Callable[[ErrorRecord], Coroutine[Any, Any, _FbT]]
    ) -> Node[P, R_co | _FbT]: ...

    @overload
    def with_fallback(self, fallback: Callable[[], _FbT]) -> Node[P, R_co | _FbT]: ...

    @overload
    def with_fallback(
        self, fallback: Callable[[ErrorRecord], _FbT]
    ) -> Node[P, R_co | _FbT]: ...

    def with_fallback(self, fallback: Callable[..., Any] | None) -> Node[P, Any]:
        """Return a new immutable :class:`Node` with updated ``fallback``."""
        if isinstance(fallback, Flow):
            raise FlowDefinitionError(
                "Node fallback must be a plain callable, not a Flow/Node",
                node_name=self.spec.name,
            )
        return Node(replace(self.spec, fallback=fallback))

    def run(self, /, *args: P.args, **kwargs: P.kwargs) -> R_co:
        """Execute synchronously via the active :class:`~streamlet.Runtime`."""
        return cast(R_co, _session.get_runtime().run(self, *args, **kwargs))

    async def arun(self, /, *args: P.args, **kwargs: P.kwargs) -> R_co:
        """Execute asynchronously via the active :class:`~streamlet.Runtime`."""
        return cast(R_co, await _session.get_runtime().arun(self, *args, **kwargs))

    def default_name(self) -> str:
        """Return this leaf node's logical name."""
        return self.spec.name

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield no children for a leaf node."""
        return iter(())

    def hash_tokens(self) -> list[Any]:
        """Return deterministic structure-hash tokens for this leaf node."""
        return [
            "Node",
            _helpers.qualified_name(self.spec.fn),
            self.spec.name,
            sorted(self.spec.tags),
            self.spec.timeout,
            _retry_hash_tokens(self.spec.retry),
            self.spec.discard_output,
            _helpers.qualified_name(self.spec.fallback)
            if self.spec.fallback is not None
            else None,
        ]

    def format_expr(self) -> str:
        """Return the leaf node's display expression."""
        if self.spec.fallback is not None:
            return f"{self.spec.name}(fallback=...)"
        return self.spec.name

    async def _eval(self, session: RunSession, ctx: EvalContext) -> Any:
        node_path = (*ctx.node_path, _node_path.node_segment(self.spec.name))
        leaf_static = ctx.local_static_path(node_path)
        result = await session.run_leaf(self.spec, node_path, leaf_static, ctx)
        return NO_PIPE if self.spec.discard_output else result

    def __reduce__(self) -> tuple[Any, ...]:
        return (Node, (self.spec,))

    def __repr__(self) -> str:
        parts = [repr(self.spec.name)]
        if self.spec.fallback is not None:
            parts.append("fallback=...")
        return f"Node({', '.join(parts)})"


def _retry_hash_tokens(policy: RetryPolicy | None) -> list[Any] | None:
    if policy is None:
        return None
    return [
        policy.max_attempts,
        policy.delay_seconds,
        policy.backoff_factor,
        policy.max_delay_seconds,
        policy.max_total_seconds,
        [_helpers.qualified_name(exc_type) for exc_type in policy.retry_on],
        policy.jitter,
        _helpers.qualified_name(policy.retry_if)
        if policy.retry_if is not None
        else None,
    ]


__all__ = ["Node"]
