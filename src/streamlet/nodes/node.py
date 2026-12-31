"""Layer 4b: Leaf workflow Node directly owning its NodeSpec."""

from __future__ import annotations

from collections.abc import Callable, Coroutine, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from types import EllipsisType
from typing import Any, Generic, ParamSpec, TypeVar, cast, overload

from streamlet import _helpers, _session
from streamlet._helpers import EMPTY_MAPPING, NodePath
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
    def metadata(self) -> Mapping[str, Any]:
        """Return the frozen node metadata mapping."""
        return self.spec.metadata

    @property
    def fallback(self) -> Callable[..., Any] | None:
        """Return the configured node-level fallback callable, or ``None``."""
        return self.spec.fallback

    def with_name(self, name: str) -> Node[P, R_co]:
        """Return a new immutable :class:`Node` with updated display ``name``."""
        _helpers.require_non_empty_str("Node name", name)
        return Node(replace(self.spec, name=name))

    def with_options(
        self,
        *,
        name: str | EllipsisType = ...,
        tags: Iterable[str] | str | None | EllipsisType = ...,
        retry: int | RetryPolicy | None | EllipsisType = ...,
        timeout: float | None | EllipsisType = ...,
        metadata: Mapping[str, Any] | None | EllipsisType = ...,
    ) -> Node[P, R_co]:
        """Return a new immutable :class:`Node` with updated operational options."""
        updates: dict[str, Any] = {}
        if not isinstance(name, EllipsisType):
            _helpers.require_non_empty_str("Node name", name)
            updates["name"] = name
        if not isinstance(tags, EllipsisType):
            updates["tags"] = _helpers.normalize_tags(tags)
        if not isinstance(retry, EllipsisType):
            if retry is None or isinstance(retry, RetryPolicy):
                updates["retry"] = retry
            else:
                updates["retry"] = RetryPolicy(
                    max_attempts=_helpers.validate_positive_int("retry", retry)
                )
        if not isinstance(timeout, EllipsisType):
            updates["timeout"] = timeout
        if not isinstance(metadata, EllipsisType):
            updates["metadata"] = EMPTY_MAPPING if metadata is None else metadata
        if not updates:
            return self
        return Node(replace(self.spec, **updates))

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
        """Return semantic structure-hash tokens (excluding timeout/retry/tags)."""
        return [
            "Node",
            _helpers.qualified_name(self.spec.fn),
            self.spec.name,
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
        node_path = (*ctx.node_path, _helpers.node_segment(self.spec.name))
        return await session.run_leaf(self.spec, node_path, ctx)

    def __reduce__(self) -> tuple[Any, ...]:
        return (Node, (self.spec,))

    def __repr__(self) -> str:
        parts = [repr(self.spec.name)]
        if self.spec.fallback is not None:
            parts.append("fallback=...")
        return f"Node({', '.join(parts)})"


__all__ = ["Node"]
