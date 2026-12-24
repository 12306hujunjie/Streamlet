"""Zero-method-chain DSL (``@node``, ``Node``, ``Flow``, ``safe``, ``loop``)."""

from __future__ import annotations

import builtins
import collections.abc
import functools
import inspect
import types
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    NoReturn,
    ParamSpec,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,
    get_origin,
    overload,
)

from .engine import Engine
from .exceptions import WiringError
from .ir import (
    _NON_SEQUENCE_TYPES,
    _VAR_PARAM_KINDS,
    FallbackVertex,
    FlowGraph,
    GraphSpec,
    LoopVertex,
    MapVertex,
    NextTransition,
    NodeSpec,
    ParallelVertex,
    Result,
    RouteTransition,
    ScopeVertex,
    TaskVertex,
    Transition,
    Vertex,
    _get_raw_annotations,
    build_node_signature,
    inspect_callable,
    next_node_uid,
    next_vertex_id,
    normalize_tags,
    register_flow_type,
    unwrap_annotated,
)
from .plugins import render_mermaid
from .retry import RetryPolicy, validate_positive_finite, validate_positive_int
from .wiring import _ExecutionPlan, compile_wiring

__all__ = ["Flow", "Node", "loop", "node", "safe"]

P = ParamSpec("P")
R = TypeVar("R")
OutT = TypeVar("OutT")

_STREAM_ORIGINS: tuple[Any, ...] = (
    collections.abc.AsyncIterator,
    collections.abc.AsyncGenerator,
    collections.abc.AsyncIterable,
    collections.abc.Iterator,
    collections.abc.Generator,
)
_VERTEX_PREFIXES: dict[type[Any], str] = {
    TaskVertex: "v",
    ScopeVertex: "s",
    ParallelVertex: "p",
    MapVertex: "m",
    LoopVertex: "l",
    FallbackVertex: "f",
}


def _validate_timeout(value: Any) -> float | None:
    return None if value is None else validate_positive_finite("timeout", value)


def _validate_retry(value: Any) -> RetryPolicy | None:
    if value is None or isinstance(value, RetryPolicy):
        return value
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            "retry must be an int >= 1, RetryPolicy, or None, "
            f"got {type(value).__name__}"
        )
    return RetryPolicy(max_attempts=validate_positive_int("retry", value))


def _is_stream_annotation(tp: Any) -> bool:
    base = unwrap_annotated(tp)
    origin = get_origin(base)
    return (origin if origin is not None else base) in _STREAM_ORIGINS


def _is_generator_callable(fn: Any) -> bool:
    return inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn)


def _has_unresolved_port(fn: Callable[..., Any], spec: NodeSpec) -> bool:
    raw = _get_raw_annotations(fn)
    if not raw:
        return False
    if "return" in raw and spec.output.annotation is inspect.Parameter.empty:
        return True
    return any(
        p.name in raw and p.annotation is inspect.Parameter.empty for p in spec.params
    )


def _unwrap_callable_target(fn: Any) -> Any:
    try:
        return inspect.unwrap(fn)
    except Exception:
        return fn


def _capture_caller_locals(fn: Callable[..., Any]) -> dict[str, Any]:
    if "<locals>" not in getattr(fn, "__qualname__", ""):
        return {}
    target = _unwrap_callable_target(fn)
    raw_globals = getattr(target, "__globals__", None)
    if not isinstance(raw_globals, Mapping):
        raw_globals = None
    blocked = set(vars(builtins))
    if raw_globals is not None:
        blocked.update(raw_globals)
    module_globals = globals()
    frame: types.FrameType | None = None
    cur: types.FrameType | None = None
    try:
        frame = inspect.currentframe()
        cur = frame.f_back if frame is not None else None
        while cur is not None and cur.f_globals is module_globals:
            cur = cur.f_back
        if cur is None or (
            raw_globals is not None and cur.f_globals is not raw_globals
        ):
            return {}
        return {key: val for key, val in cur.f_locals.items() if key not in blocked}
    finally:
        del cur, frame


def _singleton_graph(vertex: Vertex, *, name: str | None) -> GraphSpec:
    return GraphSpec(
        vertices={vertex.id: vertex},
        transitions=(),
        entry_id=vertex.id,
        output_vertex_ids=(vertex.id,),
        name=name,
    )


def _clone_route(t: RouteTransition, remap: Callable[[str], str]) -> Transition:
    return RouteTransition(
        from_id=remap(t.from_id),
        cases={k: remap(tid) for k, tid in t.cases.items()},
        default_id=remap(t.default_id) if t.default_id is not None else None,
        branch_vertex_ids={
            k: tuple(remap(bvid) for bvid in vids)
            for k, vids in t.branch_vertex_ids.items()
        },
        default_vertex_ids=tuple(remap(bvid) for bvid in t.default_vertex_ids),
    )


_VERTEX_CLONERS: dict[type[Any], Callable[[str, Any], Vertex]] = {
    TaskVertex: lambda nvid, v: TaskVertex(id=nvid, spec=v.spec),
    ScopeVertex: lambda nvid, v: ScopeVertex(
        id=nvid,
        body=_clone_graph(v.body),
        try_mode=v.try_mode,
        bound_inputs=dict(v.bound_inputs),
        name=v.name,
    ),
    ParallelVertex: lambda nvid, v: ParallelVertex(
        id=nvid, branches=tuple(_clone_graph(b) for b in v.branches)
    ),
    MapVertex: lambda nvid, v: MapVertex(
        id=nvid, body=_clone_graph(v.body), name=v.name
    ),
    LoopVertex: lambda nvid, v: LoopVertex(
        id=nvid,
        body=_clone_graph(v.body),
        max_steps=v.max_steps,
        until=(
            Flow(_clone_graph(v.until._graph_spec))
            if isinstance(v.until, Flow)
            else v.until
        ),
    ),
    FallbackVertex: lambda nvid, v: FallbackVertex(
        id=nvid,
        primary=_clone_graph(v.primary),
        fallback=_clone_graph(v.fallback),
        name=v.name,
    ),
}

_TRANSITION_CLONERS: dict[
    type[Any], Callable[[Any, Callable[[str], str]], Transition]
] = {
    NextTransition: lambda t, remap: NextTransition(
        from_id=remap(t.from_id), to_id=remap(t.to_id)
    ),
    RouteTransition: _clone_route,
}


def _clone_graph(graph: GraphSpec) -> GraphSpec:
    id_map: dict[str, str] = {}

    def _remap(vid: str) -> str:
        if vid not in id_map:
            prefix = _VERTEX_PREFIXES.get(type(graph.vertices.get(vid)), "v")
            id_map[vid] = next_vertex_id(prefix)
        return id_map[vid]

    new_vertices: dict[str, Vertex] = {}
    for vid, vertex in graph.vertices.items():
        cloner = _VERTEX_CLONERS.get(type(vertex))
        if cloner is None:
            raise WiringError(f"Unsupported vertex type: {type(vertex).__name__}")
        nvid = _remap(vid)
        new_vertices[nvid] = cloner(nvid, vertex)

    new_transitions: list[Transition] = []
    for trans in graph.transitions:
        trans_cloner = _TRANSITION_CLONERS.get(type(trans))
        if trans_cloner is None:
            raise WiringError(f"Unsupported transition type: {type(trans).__name__}")
        new_transitions.append(trans_cloner(trans, _remap))

    return GraphSpec(
        vertices=new_vertices,
        transitions=tuple(new_transitions),
        entry_id=_remap(graph.entry_id),
        output_vertex_ids=tuple(_remap(oid) for oid in graph.output_vertex_ids),
        name=graph.name,
    )


def _reject_partial(_item: Any) -> NoReturn:
    raise TypeError(
        "functools.partial is not supported in the Streamlet DSL; "
        "decorate the function with @node and bind keyword arguments "
        "with step(param=value)"
    )


def _parse_list_step(items: Any) -> GraphSpec:
    if (
        isinstance(items, _NON_SEQUENCE_TYPES)
        or not isinstance(items, Sequence)
        or (isinstance(items, tuple) and hasattr(items, "_fields"))
    ):
        raise TypeError(
            f"Expected Node, Flow, or Sequence of steps, got {type(items).__name__}"
        )
    elems = tuple(items)
    if not elems:
        raise WiringError("Step list cannot be empty")
    if any(elem is Ellipsis for elem in elems):
        if len(elems) == 2 and elems[1] is Ellipsis and elems[0] is not Ellipsis:
            body = _coerce_to_graph(elems[0])
            name = body.name or "map"
            return _singleton_graph(
                MapVertex(id=next_vertex_id("m"), body=body, name=name), name=name
            )
        raise WiringError(
            "Invalid ellipsis placement in step list; only '[step, ...]' is valid"
        )
    branches = tuple(_coerce_to_graph(elem) for elem in elems)
    return _singleton_graph(
        ParallelVertex(id=next_vertex_id("p"), branches=branches), name="parallel"
    )


def _coerce_mapping(_item: Any) -> GraphSpec:
    raise WiringError("Conditional dict {...} requires an upstream step before '>>'")


def _coerce_to_graph(item: Any) -> GraphSpec:
    for cls, handler in _COERCE_HANDLERS:
        if isinstance(item, cls):
            return handler(item)
    return _parse_list_step(item)


def _pipe_route_dict(left: GraphSpec, right: Mapping[Any, object]) -> GraphSpec:
    if not right:
        raise WiringError("Conditional branch dict cannot be empty")
    merged_vertices = dict(left.vertices)
    merged_transitions = list(left.transitions)
    cases: dict[Any, str] = {}
    branch_vertex_ids: dict[Any, tuple[str, ...]] = {}
    default_id: str | None = None
    default_vertex_ids: tuple[str, ...] = ()
    new_outputs: list[str] = []

    for key, target in right.items():
        bg = _coerce_to_graph(target)
        merged_vertices.update(bg.vertices)
        merged_transitions.extend(bg.transitions)
        new_outputs.extend(bg.output_vertex_ids)
        vids = tuple(bg.vertices.keys())
        if key is Ellipsis:
            default_id, default_vertex_ids = bg.entry_id, vids
        else:
            cases[key], branch_vertex_ids[key] = bg.entry_id, vids

    for out_id in left.output_vertex_ids:
        merged_transitions.append(
            RouteTransition(
                from_id=out_id,
                cases=dict(cases),
                default_id=default_id,
                branch_vertex_ids=dict(branch_vertex_ids),
                default_vertex_ids=default_vertex_ids,
            )
        )
    return GraphSpec(
        vertices=merged_vertices,
        transitions=tuple(merged_transitions),
        entry_id=left.entry_id,
        output_vertex_ids=tuple(new_outputs),
        name=left.name,
    )


def _pipe_graphs(left: GraphSpec, right: Any) -> GraphSpec:
    if isinstance(right, Mapping):
        return _pipe_route_dict(left, right)
    rg = _coerce_to_graph(right)
    merged_transitions = [
        *left.transitions,
        *rg.transitions,
        *(
            NextTransition(from_id=oid, to_id=rg.entry_id)
            for oid in left.output_vertex_ids
        ),
    ]
    return GraphSpec(
        vertices={**left.vertices, **rg.vertices},
        transitions=tuple(merged_transitions),
        entry_id=left.entry_id,
        output_vertex_ids=rg.output_vertex_ids,
        name=f"{left.name or 'flow'}>>{rg.name or 'step'}",
    )


def _fallback_graphs(left: Any, right: Any) -> GraphSpec:
    primary, fallback = _coerce_to_graph(left), _coerce_to_graph(right)
    name = f"{primary.name or 'primary'}|{fallback.name or 'fallback'}"
    return _singleton_graph(
        FallbackVertex(
            id=next_vertex_id("f"), primary=primary, fallback=fallback, name=name
        ),
        name=name,
    )


def _validate_bind_kwargs(
    kind: str,
    name: str,
    param_kinds: Mapping[str, object],
    kwargs: Mapping[str, Any],
    *,
    already_bound_hint: bool = False,
) -> None:
    bad_pos = sorted(
        k for k in kwargs if param_kinds.get(k) == inspect.Parameter.POSITIONAL_ONLY
    )
    if bad_pos:
        raise WiringError(
            f"Cannot bind positional-only parameter(s) {bad_pos!r} by keyword on "
            f"{kind} {name!r}",
            node_name=name,
        )
    if any(pk == inspect.Parameter.VAR_KEYWORD for pk in param_kinds.values()):
        return
    valid = {
        pname
        for pname, pk in param_kinds.items()
        if pk not in _VAR_PARAM_KINDS and pk != inspect.Parameter.POSITIONAL_ONLY
    }
    unknown = sorted(set(kwargs) - valid)
    if not unknown:
        return
    reason = "unknown or already-bound" if already_bound_hint else "unknown"
    hint = f"; available parameters: {sorted(valid)}" if already_bound_hint else ""
    raise WiringError(
        f"Cannot bind {reason} parameter(s) {unknown!r} on {kind} {name!r}{hint}",
        node_name=name,
    )


def _pos_args_error(kind: str, name: str) -> TypeError:
    return TypeError(
        f"{kind} {name!r} does not accept positional arguments when called directly; "
        "use .run(...) or await .arun(...) to execute, or keyword arguments "
        "step(param=value) to bind"
    )


class _Composable(Generic[OutT]):
    """Shared pipeline composition operators for :class:`Flow` and :class:`Node`."""

    @overload
    def __rshift__(self, other: Node[Any, R]) -> Flow[R]: ...
    @overload
    def __rshift__(self, other: Flow[R]) -> Flow[R]: ...
    @overload
    def __rshift__(
        self, other: Sequence[object] | Mapping[Any, object]
    ) -> Flow[Any]: ...
    def __rshift__(self, other: _PipeTarget) -> Flow[Any]:
        return Flow(_pipe_graphs(_coerce_to_graph(self), other))

    def __rrshift__(self, other: _StepInput) -> Flow[OutT]:
        return Flow(_pipe_graphs(_coerce_to_graph(other), self))

    @overload
    def __or__(self, other: Node[Any, R]) -> Flow[OutT | R]: ...
    @overload
    def __or__(self, other: Flow[R]) -> Flow[OutT | R]: ...
    @overload
    def __or__(self, other: Sequence[object]) -> Flow[Any]: ...
    def __or__(self, other: _StepInput) -> Flow[Any]:
        return Flow(_fallback_graphs(self, other))

    def __ror__(self, other: _StepInput) -> Flow[Any]:
        return Flow(_fallback_graphs(other, self))

    def __mul__(self, times: int) -> Flow[OutT]:
        return loop(
            cast("Flow[Any] | Node[Any, Any]", self),
            max_steps=validate_positive_int("repeat count", times),
        )

    def __rmul__(self, times: int) -> Flow[OutT]:
        return self.__mul__(times)


class Flow(_Composable[OutT]):
    """Compiled declarative workflow DAG supporting sync and async execution.

    Note:
        Python operator precedence parses ``a >> b | c`` as ``(a >> b) | c``.
        Because ``list`` does not overload operators, write ``loop([a, b],
        max_steps=3)`` instead of ``[a, b] * 3``, and parenthesize
        ``(src >> [a, b]) >> ...`` or ``safe([a, b]) >> ...``.
    """

    def __init__(self, graph: GraphSpec) -> None:
        flow_graph, plan = compile_wiring(graph)
        self._graph_spec: GraphSpec = graph
        self._flow_graph: FlowGraph = flow_graph
        self._plan: _ExecutionPlan = plan
        self._name: str = graph.name or "flow"
        self.__signature__: inspect.Signature = plan.signature

    @property
    def name(self) -> str:
        """Logical workflow name displayed in events and graphs."""
        return self._name

    @property
    def graph(self) -> FlowGraph:
        """Return the compiled deeply immutable :class:`FlowGraph` snapshot."""
        return self._flow_graph

    if TYPE_CHECKING:

        def __call__(self, **kwargs: Any) -> Flow[OutT]:
            """Bind entry parameters by keyword, returning a new :class:`Flow`."""
            ...

    else:

        def __call__(self, *args: Any, **kwargs: Any) -> Flow[OutT]:
            """Bind entry parameters by keyword, returning a new :class:`Flow`."""
            if args:
                raise _pos_args_error("Flow", self.name)
            if not kwargs:
                return self
            kinds = {k: p.kind for k, p in self.__signature__.parameters.items()}
            _validate_bind_kwargs(
                "flow", self.name, kinds, kwargs, already_bound_hint=True
            )
            sv = ScopeVertex(
                id=next_vertex_id("s"),
                body=_clone_graph(self._graph_spec),
                bound_inputs=dict(kwargs),
                name=self.name,
            )
            return Flow(_singleton_graph(sv, name=self.name))

    def to_mermaid(self) -> str:
        """Render the compiled immutable :class:`FlowGraph` as Mermaid text."""
        return render_mermaid(self.graph)

    def run(self, *args: Any, **kwargs: Any) -> OutT:
        """Execute this flow synchronously outside any running event loop.

        Raises:
            RuntimeError: If called inside an already-running asyncio event loop.
        """
        return cast("OutT", Engine().run(self, *args, **kwargs))

    async def arun(self, *args: Any, **kwargs: Any) -> OutT:
        """Execute this flow asynchronously via a default :class:`Engine`."""
        return cast("OutT", await Engine().arun(self, *args, **kwargs))

    def __repr__(self) -> str:
        return f"Flow(name={self.name!r})"

    def __reduce__(self) -> Any:
        raise TypeError("Streamlet Flow instances are not pickle-serializable.")


register_flow_type(Flow)


class Node(Generic[P, R], _Composable[R]):
    """Typed composable building block wrapping a single ``@node`` callable."""

    def __init__(self, spec: NodeSpec) -> None:
        self.spec = spec
        functools.update_wrapper(self, spec.fn, updated=())
        self.__signature__ = build_node_signature(spec, exclude_bound=True)

    @property
    def name(self) -> str:
        """Logical node name displayed in events and graphs."""
        return self.spec.name

    if TYPE_CHECKING:

        def __call__(self, **kwargs: Any) -> Node[Any, R]:
            """Bind parameters by keyword, returning a new :class:`Node`."""
            ...

    else:

        def __call__(self, *args: Any, **kwargs: Any) -> Node[Any, R]:
            """Bind parameters by keyword, returning a new :class:`Node`."""
            if args:
                raise _pos_args_error("Node", self.name)
            if not kwargs:
                return self
            kinds = {p.name: p.param_kind for p in self.spec.params}
            _validate_bind_kwargs("node", self.name, kinds, kwargs)
            merged = {**self.spec.bound_kwargs, **kwargs}
            return Node(replace(self.spec, bound_kwargs=merged, uid=next_node_uid()))

    def run(self, *args: Any, **kwargs: Any) -> R:
        """Execute this node synchronously outside any running event loop.

        Raises:
            RuntimeError: If called inside an already-running asyncio event loop.
        """
        return cast("R", Engine().run(self, *args, **kwargs))

    async def arun(self, *args: Any, **kwargs: Any) -> R:
        """Execute this node asynchronously via a default :class:`Engine`."""
        return cast("R", await Engine().arun(self, *args, **kwargs))

    def __repr__(self) -> str:
        return f"Node(name={self.name!r})"

    def __reduce__(self) -> Any:
        raise TypeError("Streamlet Node instances are not pickle-serializable.")


_StepInput: TypeAlias = Node[Any, Any] | Flow[Any] | Sequence[object]
_PipeTarget: TypeAlias = _StepInput | Mapping[Any, object]

_COERCE_HANDLERS: tuple[tuple[type[Any], Callable[[Any], GraphSpec]], ...] = (
    (
        Node,
        lambda item: _singleton_graph(
            TaskVertex(next_vertex_id(), item.spec), name=item.name
        ),
    ),
    (Flow, lambda item: _clone_graph(item._graph_spec)),
    (functools.partial, _reject_partial),
    (Mapping, _coerce_mapping),
)


@overload
def safe(step: Node[Any, R]) -> Flow[Result[R]]: ...
@overload
def safe(step: Flow[OutT]) -> Flow[Result[OutT]]: ...
@overload
def safe(step: Sequence[object]) -> Flow[Result[Any]]: ...


def safe(step: _StepInput) -> Flow[Result[Any]]:
    """Isolate step failures into a :class:`Result` value.

    ``WiringError``, ``MaxStepsError``, and non-``Exception`` ``BaseException``
    instances still propagate immediately.
    """
    body = _coerce_to_graph(step)
    name = body.name or "safe"
    return Flow(
        _singleton_graph(
            ScopeVertex(id=next_vertex_id("s"), body=body, try_mode=True, name=name),
            name=name,
        )
    )


def _normalize_until(
    until: object,
) -> Callable[[Any], Any] | NodeSpec | Flow[Any] | None:
    if isinstance(until, functools.partial):
        _reject_partial(until)
    if isinstance(until, Node):
        return until.spec
    if isinstance(until, Flow):
        return Flow(_clone_graph(until._graph_spec))
    if until is None or callable(until):
        return until
    raise TypeError(
        f"until must be a callable, Node, Flow, or None, got {type(until).__name__}"
    )


@overload
def loop(
    step: Node[Any, R],
    *,
    until: Callable[[Any], Any] | Node[Any, Any] | Flow[Any] | None = None,
    max_steps: int = 100,
) -> Flow[R]: ...
@overload
def loop(
    step: Flow[OutT],
    *,
    until: Callable[[Any], Any] | Node[Any, Any] | Flow[Any] | None = None,
    max_steps: int = 100,
) -> Flow[OutT]: ...
@overload
def loop(
    step: Sequence[object],
    *,
    until: Callable[[Any], Any] | Node[Any, Any] | Flow[Any] | None = None,
    max_steps: int = 100,
) -> Flow[Any]: ...


def loop(
    step: _StepInput,
    *,
    until: Callable[[Any], Any] | Node[Any, Any] | Flow[Any] | None = None,
    max_steps: int = 100,
) -> Flow[Any]:
    """Create a bounded do-while iterative :class:`Flow`.

    Evaluates ``until`` after each body execution. When ``max_steps`` is reached,
    returns the final output if ``until is None``, or raises
    :class:`MaxStepsError` if ``until`` remains falsy.
    """
    validated_steps = validate_positive_int("max_steps", max_steps)
    body = _coerce_to_graph(step)
    until_target = _normalize_until(until)
    name = f"loop({body.name or 'step'}*{validated_steps})"
    return Flow(
        _singleton_graph(
            LoopVertex(
                id=next_vertex_id("l"),
                body=body,
                max_steps=validated_steps,
                until=until_target,
            ),
            name=name,
        )
    )


class _NodeDecorator(Protocol):
    @overload
    def __call__(self, fn: Callable[P, Coroutine[Any, Any, Flow[R]]]) -> Node[P, R]: ...
    @overload
    def __call__(self, fn: Callable[P, Coroutine[Any, Any, R]]) -> Node[P, R]: ...
    @overload
    def __call__(self, fn: Callable[P, Flow[R]]) -> Node[P, R]: ...
    @overload
    def __call__(self, fn: Callable[P, R]) -> Node[P, R]: ...


@overload
def node(
    func: Callable[P, Coroutine[Any, Any, Flow[R]]],
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
) -> Node[P, R]: ...
@overload
def node(
    func: Callable[P, Coroutine[Any, Any, R]],
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
) -> Node[P, R]: ...
@overload
def node(
    func: Callable[P, Flow[R]],
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
) -> Node[P, R]: ...
@overload
def node(
    func: Callable[P, R],
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
) -> Node[P, R]: ...
@overload
def node(
    func: None = None,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
) -> _NodeDecorator: ...


def node(
    func: Callable[P, Any] | None = None,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
) -> Node[P, Any] | _NodeDecorator:
    """Decorate a Python callable into a composable Streamlet :class:`Node`."""
    validated_retry = _validate_retry(retry)
    validated_timeout = _validate_timeout(timeout)
    validated_tags = normalize_tags(tags)

    def decorator(fn: Callable[P, Any]) -> Node[P, Any]:
        if isinstance(fn, functools.partial):
            _reject_partial(fn)
        if not callable(fn):
            raise TypeError(f"@node expects a callable, got {type(fn).__name__}")
        if _is_generator_callable(fn):
            raise TypeError(
                f"@node does not support generator or async generator function {fn!r}"
            )
        spec = inspect_callable(
            fn,
            name=name,
            tags=validated_tags,
            retry=validated_retry,
            timeout=validated_timeout,
        )
        if "<locals>" in getattr(fn, "__qualname__", "") and _has_unresolved_port(
            fn, spec
        ):
            spec = inspect_callable(
                fn,
                name=name,
                tags=validated_tags,
                retry=validated_retry,
                timeout=validated_timeout,
                caller_locals=_capture_caller_locals(fn),
            )
        if _is_stream_annotation(spec.output.annotation):
            raise TypeError(
                f"@node does not support stream return annotation "
                f"{spec.output.annotation!r} on {spec.name!r}"
            )
        return Node(spec)

    return cast("_NodeDecorator", decorator) if func is None else decorator(func)
