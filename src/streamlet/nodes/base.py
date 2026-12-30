"""Layer 4a: Flow base class, sequential >> operator hook, and hash slot."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from collections.abc import Sequence as PySequence
from typing import Any, Generic, TypeVar, cast

from streamlet import _session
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
        return cast(Flow[_NextT], _build_sequence(self, _require_flow(other)))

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


# --- Private Sequence Builder Hook & Helpers ---


_SEQUENCE_BUILDER: Callable[..., Flow[Any]] | None = None


def _register_sequence_builder(builder: Callable[..., Flow[Any]]) -> None:
    global _SEQUENCE_BUILDER
    _SEQUENCE_BUILDER = builder


def _build_sequence(left: Flow[Any], right: Flow[Any]) -> Flow[Any]:
    if _SEQUENCE_BUILDER is None:
        raise RuntimeError(
            "Streamlet sequence builder is not registered; "
            "import 'streamlet.nodes' first"
        )
    return _SEQUENCE_BUILDER(left, right)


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


__all__ = ["Flow"]
