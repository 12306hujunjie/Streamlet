"""Layer 4a: Flow base class, OutputRef, CompiledFlow artifacts, and operator hooks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from collections.abc import Sequence as PySequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Generic, TypeVar, cast, overload

from streamlet import _helpers, _session
from streamlet._node_path import NodePath
from streamlet._session import EvalContext, RunSession, SavedOutputs
from streamlet.exceptions import FlowDefinitionError
from streamlet.spec import NodeSpec

OutT_co = TypeVar("OutT_co", covariant=True)
_NextT = TypeVar("_NextT")
_AltT = TypeVar("_AltT")


# --- Core Unified Base: Flow ---


class Flow(ABC, Generic[OutT_co]):
    """Immutable declarative workflow node and composable flow base class."""

    __slots__ = ("__weakref__",)

    @property
    def output(self) -> OutputRef:
        """Return an :class:`OutputRef` referencing this node's output."""
        return OutputRef(self)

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

    @overload
    def __or__(self, other: Flow[_AltT]) -> Flow[OutT_co | _AltT]: ...

    @overload
    def __or__(self, other: Mapping[Any, Flow[_AltT]]) -> Flow[OutT_co | _AltT]: ...

    @overload
    def __or__(self, other: list[Any] | Mapping[Any, Any]) -> Flow[Any]: ...

    def __or__(self, other: Any) -> Flow[Any]:
        return _coerce_catch(self, other)

    def __ror__(self, other: list[Any]) -> Flow[Any]:
        return _get_builders().catch(_coerce_flow(other), (), self)

    def __mul__(self, count: int) -> Flow[OutT_co]:
        return cast(
            Flow[OutT_co],
            _get_builders().loop(self, _validate_repeat_count(count)),
        )

    def __rmul__(self, count: int) -> Flow[OutT_co]:
        return self.__mul__(count)

    def __call__(self, /, *args: Any, **kwargs: Any) -> Flow[OutT_co]:
        """Declaratively pre-fill arguments onto this workflow's entry node."""
        return cast(Flow[OutT_co], _get_builders().bound(self, args, kwargs))

    def default_name(self) -> str:
        """Return the default display flow name derived from this node."""
        return "flow"

    def _output_path(self, base: NodePath) -> NodePath | None:
        return None

    def _output_label(self) -> str:
        return type(self).__name__

    def _supports_output_ref(self) -> bool:
        return False

    def _discard_output_name(self) -> str | None:
        return None

    def _needs_grouping(self) -> bool:
        return False

    @abstractmethod
    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield ``(relative_segments, child_node)`` pairs in canonical order."""

    @abstractmethod
    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return deterministic structure-hash token payload for this node."""

    @abstractmethod
    def format_expr(self) -> str:
        """Return human-readable DSL expression for ``repr``."""

    @abstractmethod
    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        """Evaluate this node asynchronously within ``session``."""

    def __repr__(self) -> str:
        return f"Flow({self.format_expr()})"


# --- OutputRef & Compiled Flow Artifacts ---


@dataclass(frozen=True, slots=True)
class OutputRef:
    """Output reference to a ``Node``, ``Bound``, or ``Alias``."""

    target: Flow[Any]

    def __post_init__(self) -> None:
        if not isinstance(self.target, Flow) or not self.target._supports_output_ref():
            target_label = (
                self.target._output_label()
                if isinstance(self.target, Flow)
                else type(self.target).__name__
            )
            raise FlowDefinitionError(
                f"Cannot read .output directly from {target_label}; "
                "wrap with alias('name', flow)"
            )
        discarded_name = self.target._discard_output_name()
        if discarded_name is not None:
            raise FlowDefinitionError(
                f"Cannot reference .output of discard_output node {discarded_name!r}"
            )


class PipeMode(str, Enum):
    """Static wiring mode resolved for each non-entry leaf invocation."""

    NONE = "none"
    SINGLE = "single"
    UNPACK_PARALLEL = "unpack_parallel"
    DISCARD = "discard"


@dataclass(frozen=True, slots=True)
class ResolvedRef:
    """Process-independent location for an ``OutputRef``."""

    target_static_path: NodePath
    scope_depth: int
    relative_path: NodePath


@dataclass(frozen=True, slots=True)
class CompiledFlow:
    """Frozen, serializable compilation artifact consumed by runners.

    ``resolved_refs`` maps each bound argument path to its :class:`ResolvedRef`.
    """

    root: Flow[Any]
    structure_hash: str
    node_specs: Mapping[str, NodeSpec]
    pipe_modes: Mapping[NodePath, PipeMode]
    loop_repeat_modes: Mapping[tuple[NodePath, NodePath], PipeMode]
    resolved_refs: Mapping[NodePath, ResolvedRef]
    saved_output_paths: frozenset[NodePath]

    @property
    def tags(self) -> frozenset[str]:
        """Union of all capability tags declared across compiled node specs."""
        return frozenset(tag for spec in self.node_specs.values() for tag in spec.tags)


# --- Private Operator Builder Registry & Coercion Helpers ---


@dataclass(frozen=True, slots=True)
class _NodeBuilders:
    bound: Callable[[Flow[Any], tuple[Any, ...], Mapping[str, Any]], Flow[Any]]
    sequence: Callable[..., Flow[Any]]
    parallel: Callable[[tuple[Flow[Any], ...]], Flow[Any]]
    each: Callable[[Flow[Any]], Flow[Any]]
    route: Callable[[tuple[tuple[Any, Flow[Any]], ...], Flow[Any] | None], Flow[Any]]
    loop: Callable[[Flow[Any], int], Flow[Any]]
    catch: Callable[
        [
            Flow[Any],
            tuple[tuple[tuple[type[Exception], ...], Flow[Any]], ...],
            Flow[Any] | None,
        ],
        Flow[Any],
    ]


_NODE_BUILDERS: _NodeBuilders | None = None


def _register_node_builders(
    *,
    bound: Callable[[Flow[Any], tuple[Any, ...], Mapping[str, Any]], Flow[Any]],
    sequence: Callable[..., Flow[Any]],
    parallel: Callable[[tuple[Flow[Any], ...]], Flow[Any]],
    each: Callable[[Flow[Any]], Flow[Any]],
    route: Callable[[tuple[tuple[Any, Flow[Any]], ...], Flow[Any] | None], Flow[Any]],
    loop: Callable[[Flow[Any], int], Flow[Any]],
    catch: Callable[
        [
            Flow[Any],
            tuple[tuple[tuple[type[Exception], ...], Flow[Any]], ...],
            Flow[Any] | None,
        ],
        Flow[Any],
    ],
) -> None:
    global _NODE_BUILDERS
    _NODE_BUILDERS = _NodeBuilders(
        bound=bound,
        sequence=sequence,
        parallel=parallel,
        each=each,
        route=route,
        loop=loop,
        catch=catch,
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


def _contains_uncatchable_error(exc: BaseException) -> bool:
    return any(
        isinstance(leaf, _helpers.UNCATCHABLE_ERRORS)
        for leaf in _helpers.flatten_exception_group(exc)
    )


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


def _coerce_catch(primary: Flow[Any], other: Any) -> Flow[Any]:
    builders = _get_builders()
    if not isinstance(other, Mapping):
        return builders.catch(primary, (), _coerce_flow(other))
    handlers: list[tuple[tuple[type[Exception], ...], Flow[Any]]] = []
    default: Flow[Any] | None = None
    for key, handler_obj in other.items():
        if key is Ellipsis:
            default = _coerce_flow(handler_obj)
        elif isinstance(key, tuple):
            if not key:
                raise FlowDefinitionError("Catch exception tuple cannot be empty")
            handlers.append((key, _coerce_flow(handler_obj)))
        else:
            handlers.append(((key,), _coerce_flow(handler_obj)))
    return builders.catch(primary, tuple(handlers), default)


def _validate_repeat_count(count: Any) -> int:
    try:
        return _helpers.validate_positive_int("repeat count", count)
    except (TypeError, ValueError) as exc:
        raise FlowDefinitionError(str(exc)) from exc


__all__ = [
    "CompiledFlow",
    "Flow",
    "OutputRef",
    "PipeMode",
    "ResolvedRef",
]
