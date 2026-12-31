"""Flow base class, Sequence, evaluation context and the engine contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from typing import Any, Final, Generic, TypeVar, cast

from streamlet._helpers import EMPTY_MAPPING, NodePath
from streamlet.exceptions import FlowDefinitionError
from streamlet.spec import NodeSpec

OutT_co = TypeVar("OutT_co", covariant=True)
_NextT = TypeVar("_NextT")


class _NoPipe:
    __slots__ = ()

    def __repr__(self) -> str:
        return "NO_PIPE"


NO_PIPE: Final = _NoPipe()


@dataclass(frozen=True, slots=True)
class ParallelOutput:
    """Marks ``parallel()`` results so the next node may unpack them."""

    values: tuple[Any, ...]


def unwrap_pipe(value: Any) -> Any:
    """Turn internal pipe markers into user-visible values."""
    if value is NO_PIPE:
        return None
    if isinstance(value, ParallelOutput):
        return value.values
    return value


@dataclass(frozen=True, slots=True)
class EvalContext:
    """Per-position evaluation state threaded down the immutable node tree."""

    node_path: NodePath
    pipe: Any = NO_PIPE
    entry_args: tuple[Any, ...] = ()
    entry_kwargs: Mapping[str, Any] = EMPTY_MAPPING
    is_entry: bool = False
    allow_ignoring_entry_args: bool = False

    def enter(self, *segments: str, **updates: Any) -> EvalContext:
        """Child context with ``segments`` appended to the path."""
        return replace(self, node_path=(*self.node_path, *segments), **updates)

    def with_pipe(self, pipe: Any = NO_PIPE) -> EvalContext:
        """Non-entry context carrying ``pipe`` at the same path."""
        return EvalContext(node_path=self.node_path, pipe=pipe)

    def single_input(self, construct: str) -> Any:
        """Return the one upstream (or entry) value consumed by each/route."""
        if not self.is_entry:
            if self.pipe is NO_PIPE:
                raise FlowDefinitionError(f"{construct} requires an upstream value")
            return unwrap_pipe(self.pipe)
        if self.entry_kwargs or len(self.entry_args) != 1:
            raise FlowDefinitionError(
                f"{construct} at entry expects exactly 1 argument"
            )
        return self.entry_args[0]


class EvalSession(ABC):
    """The only contract the node tree needs from the engine (``runtime._Run``)."""

    concurrency: int | None

    @abstractmethod
    async def run_leaf(
        self,
        spec: NodeSpec,
        node_path: str,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        """Execute one leaf node through the kernel pipeline."""

    @abstractmethod
    def control_scope(self, node_path: str) -> AbstractContextManager[object]:
        """Mount ``current_context()`` for route ``key=`` / loop ``until=``."""


class Flow(ABC, Generic[OutT_co]):
    """Immutable, composable workflow node (``a >> b``)."""

    __slots__ = ()

    def run(self, /, *args: Any, **kwargs: Any) -> OutT_co:
        """Run synchronously on the active ``Runtime``."""
        from streamlet.runtime import current_runtime

        return current_runtime().run(self, *args, **kwargs)

    async def arun(self, /, *args: Any, **kwargs: Any) -> OutT_co:
        """Run asynchronously on the active ``Runtime``."""
        from streamlet.runtime import current_runtime

        return await current_runtime().arun(self, *args, **kwargs)

    def __rshift__(self, other: Flow[_NextT]) -> Flow[_NextT]:
        """Compose sequentially."""
        return cast(Flow[_NextT], Sequence(nodes=(self, require_flow(other))))

    def default_name(self) -> str:
        """Default ``flow_name`` used by runs of this flow."""
        return "flow"

    def _needs_grouping(self) -> bool:
        """Whether ``format_expr`` must be parenthesized inside ``>>``."""
        return False

    @abstractmethod
    def format_expr(self) -> str:
        """Readable DSL expression used by ``repr``."""

    @abstractmethod
    async def _eval(self, session: EvalSession, ctx: EvalContext) -> Any:
        """Evaluate this node within ``session``."""

    def __repr__(self) -> str:
        return f"Flow({self.format_expr()})"


@dataclass(frozen=True, slots=True, repr=False)
class Sequence(Flow[OutT_co]):
    """Sequential pipeline, flattened associatively."""

    nodes: tuple[Flow[Any], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", _flatten(self.nodes))

    def _needs_grouping(self) -> bool:
        """Sequences are grouped when nested in another expression."""
        return True

    def format_expr(self) -> str:
        """Render ``a >> b``."""
        return " >> ".join(
            f"({n.format_expr()})" if n._needs_grouping() else n.format_expr()
            for n in self.nodes
        )

    async def _eval(self, session: EvalSession, ctx: EvalContext) -> Any:
        """Evaluate children in order, piping each result into the next."""
        result: Any = NO_PIPE
        current = ctx
        for index, child in enumerate(self.nodes):
            result = await child._eval(session, current.enter(f"s{index}"))
            current = ctx.with_pipe(result)
        return result


async def evaluate(
    flow: Flow[Any],
    session: EvalSession,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> Any:
    """Evaluate ``flow`` as a run root and return the user-visible result."""
    root = EvalContext(
        node_path=(), entry_args=args, entry_kwargs=kwargs, is_entry=True
    )
    return unwrap_pipe(await flow._eval(session, root))


def require_flow(obj: object) -> Flow[Any]:
    """Return ``obj`` if it is a Flow, else raise a newcomer-friendly error."""
    if isinstance(obj, Flow):
        return obj
    hint = " (hint: wrap it with @node first)" if callable(obj) else ""
    raise FlowDefinitionError(f"Expected Flow, got {type(obj).__name__!r}{hint}")


def _flatten(nodes: Iterable[Flow[Any]]) -> tuple[Flow[Any], ...]:
    flat = tuple(
        inner
        for item in nodes
        for inner in (
            item.nodes if isinstance(item, Sequence) else (require_flow(item),)
        )
    )
    if not flat:
        raise FlowDefinitionError("Sequence requires at least one node")
    return flat
