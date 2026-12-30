"""Layer 4a: Flow base class, PipeMode, CompiledFlow artifacts, and operator hooks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from collections.abc import Sequence as PySequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Generic, TypeVar, cast, overload

from streamlet import _helpers, _session
from streamlet._node_path import NodePath
from streamlet._session import EvalContext, RunSession
from streamlet.exceptions import FlowDefinitionError
from streamlet.spec import NodeSpec

OutT_co = TypeVar("OutT_co", covariant=True)
_NextT = TypeVar("_NextT")


# --- Core Unified Base: Flow ---


class Flow(ABC, Generic[OutT_co]):
    """Immutable declarative workflow node and composable flow base class."""

    __slots__ = ("__weakref__",)

    def compile(self) -> CompiledFlow:
        """Statically compile and validate this flow into a :class:`CompiledFlow`."""
        return cast(CompiledFlow, _session.get_compile_hook()(self))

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

    @overload
    def __rshift__(self, other: Flow[_NextT]) -> Flow[_NextT]: ...

    @overload
    def __rshift__(self, other: Mapping[Any, Flow[_NextT]]) -> Flow[_NextT]: ...

    @overload
    def __rshift__(self, other: list[Any] | Mapping[Any, Any]) -> Flow[Any]: ...

    def __rshift__(self, other: Any) -> Flow[Any]:
        return _get_builders().sequence(self, _coerce_flow(other, allow_route=True))

    def __rrshift__(self, other: list[Any]) -> Flow[OutT_co]:
        return cast(Flow[OutT_co], _get_builders().sequence(_coerce_flow(other), self))

    def __mul__(self, count: int) -> Flow[OutT_co]:
        return cast(
            Flow[OutT_co],
            _get_builders().loop(self, _validate_repeat_count(count)),
        )

    def __rmul__(self, count: int) -> Flow[OutT_co]:
        return self.__mul__(count)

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


# --- Compiled Flow Artifacts ---


class PipeMode(str, Enum):
    """Static wiring mode resolved for each non-entry leaf invocation."""

    NONE = "none"
    SINGLE = "single"
    UNPACK_PARALLEL = "unpack_parallel"
    DISCARD = "discard"


@dataclass(frozen=True, slots=True)
class CompiledFlow:
    """Frozen, serializable compilation artifact consumed by runners."""

    root: Flow[Any]
    structure_hash: str
    node_specs: Mapping[NodePath, NodeSpec]
    pipe_modes: Mapping[NodePath, PipeMode]
    loop_repeat_modes: Mapping[tuple[NodePath, NodePath], PipeMode]

    @property
    def tags(self) -> frozenset[str]:
        """Union of all capability tags declared across compiled node specs."""
        return frozenset(tag for spec in self.node_specs.values() for tag in spec.tags)


# --- Private Operator Builder Registry & Coercion Helpers ---


@dataclass(frozen=True, slots=True)
class _NodeBuilders:
    sequence: Callable[..., Flow[Any]]
    parallel: Callable[[tuple[Flow[Any], ...]], Flow[Any]]
    each: Callable[[Flow[Any]], Flow[Any]]
    route: Callable[[tuple[tuple[Any, Flow[Any]], ...], Flow[Any] | None], Flow[Any]]
    loop: Callable[[Flow[Any], int], Flow[Any]]


_NODE_BUILDERS: _NodeBuilders | None = None


def _register_node_builders(
    *,
    sequence: Callable[..., Flow[Any]],
    parallel: Callable[[tuple[Flow[Any], ...]], Flow[Any]],
    each: Callable[[Flow[Any]], Flow[Any]],
    route: Callable[[tuple[tuple[Any, Flow[Any]], ...], Flow[Any] | None], Flow[Any]],
    loop: Callable[[Flow[Any], int], Flow[Any]],
) -> None:
    global _NODE_BUILDERS
    _NODE_BUILDERS = _NodeBuilders(
        sequence=sequence,
        parallel=parallel,
        each=each,
        route=route,
        loop=loop,
    )


def _get_builders() -> _NodeBuilders:
    if _NODE_BUILDERS is None:
        raise RuntimeError(
            "Streamlet node builders are not registered; import 'streamlet.nodes' first"
        )
    return _NODE_BUILDERS


def _format_grouped(node: Flow[Any]) -> str:
    rendered = node.format_expr()
    return f"({rendered})" if node._needs_grouping() else rendered


def _list_to_flow(items: list[Any]) -> Flow[Any]:
    if not items:
        raise FlowDefinitionError("Parallel or each() list expression cannot be empty")
    builders = _get_builders()
    if len(items) == 2 and items[1] is Ellipsis:
        if items[0] is Ellipsis:
            raise FlowDefinitionError("each() target cannot be Ellipsis")
        return builders.each(_coerce_flow(items[0]))
    if any(item is Ellipsis for item in items):
        raise FlowDefinitionError("each() list syntax requires exactly [node, ...]")
    return builders.parallel(tuple(_coerce_flow(item) for item in items))


def _coerce_route(branches: Mapping[Any, Any], *, default: Any = None) -> Flow[Any]:
    if not isinstance(branches, Mapping):
        raise FlowDefinitionError(
            f"route() expects a Mapping of branches, got {type(branches).__name__!r}"
        )
    branch_items: list[tuple[Any, Flow[Any]]] = []
    ellipsis_default: Flow[Any] | None = None
    for key, branch in branches.items():
        if key is Ellipsis:
            if default is not None:
                raise FlowDefinitionError(
                    "Cannot specify both '...' branch and default= in route()"
                )
            ellipsis_default = _coerce_flow(branch)
        else:
            branch_items.append((key, _coerce_flow(branch)))
    default_node = (
        ellipsis_default
        if ellipsis_default is not None
        else (_coerce_flow(default) if default is not None else None)
    )
    return _get_builders().route(tuple(branch_items), default_node)


def _coerce_flow(obj: Any, *, allow_route: bool = False) -> Flow[Any]:
    if isinstance(obj, Flow):
        return obj
    if isinstance(obj, list):
        return _list_to_flow(obj)
    if allow_route and isinstance(obj, Mapping):
        return _coerce_route(obj)
    expected = "Flow, list, or route dict" if allow_route else "Flow or list"
    if callable(obj):
        name = getattr(obj, "__name__", None) or type(obj).__name__
        raise FlowDefinitionError(
            f"Expected {expected}, got plain callable {name!r} "
            "(hint: wrap it with @node first)"
        )
    raise FlowDefinitionError(f"Expected {expected}, got {type(obj).__name__!r}")


def _validate_repeat_count(count: Any) -> int:
    try:
        return _helpers.validate_positive_int("repeat count", count)
    except (TypeError, ValueError) as exc:
        raise FlowDefinitionError(str(exc)) from exc


__all__ = [
    "CompiledFlow",
    "Flow",
    "PipeMode",
]
