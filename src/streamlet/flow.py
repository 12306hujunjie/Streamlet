"""Public DSL (`@node`, `Node`, `Flow`, `loop`) for Streamlet v2."""

from __future__ import annotations

import asyncio
import functools
import inspect
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any, Generic, ParamSpec, TypeAlias, TypeVar, overload

from .engine import Engine, LocalRunner, _isolate_value
from .exceptions import WiringError
from .ir import (
    BackEdgeTransition,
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
    build_node_signature,
    inspect_callable,
    merge_bound_call,
    next_vertex_id,
    normalize_tags,
)
from .wiring import WiringPlan, compile_wiring

__all__ = [
    "Flow",
    "Node",
    "Step",
    "loop",
    "node",
]

P = ParamSpec("P")
R = TypeVar("R")
OutT = TypeVar("OutT")


def _validate_timeout(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"timeout must be a number or None, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"timeout must be > 0, got {value}")
    return float(value)


def _validate_retry(value: Any) -> Any:
    from .retry import RetryConfig

    if value is None:
        return None
    if isinstance(value, RetryConfig):
        return value
    if isinstance(value, bool):
        raise TypeError("retry must be an int >= 1, RetryConfig, or None, got bool")
    if isinstance(value, int):
        if value < 1:
            raise ValueError(f"retry must be >= 1, got {value}")
        return RetryConfig(retry_count=value)
    raise TypeError(
        f"retry must be an int >= 1, RetryConfig, or None, got {type(value).__name__}"
    )


def _validate_repeat_times(times: Any) -> int:
    if isinstance(times, bool) or not isinstance(times, int):
        raise TypeError(f"repeat count must be an int, got {type(times).__name__}")
    if times < 1:
        raise ValueError(f"repeat count must be >= 1, got {times}")
    return times


def _capture_caller_locals(depth: int = 4) -> dict[str, Any]:
    """Capture caller frame locals so postponed local annotations resolve safely."""
    merged: dict[str, Any] = {}
    frame = inspect.currentframe()
    try:
        frames = []
        cur = frame.f_back if frame is not None else None
        for _ in range(depth):
            if cur is None:
                break
            frames.append(cur)
            cur = cur.f_back
        for f in reversed(frames):
            merged.update(f.f_locals)
    finally:
        del frame
    return merged


def _merge_engines(left: Engine | None, right: Engine | None) -> Engine | None:
    if left is None:
        return right
    if right is None or left is right:
        return left
    raise WiringError(
        "Cannot compose flows attached to different Engine instances; "
        "attach .with_engine(...) once on the composed flow"
    )


def _extract_engine(item: Any) -> Engine | None:
    if isinstance(item, Flow):
        return item.engine
    if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
        eng: Engine | None = None
        for elem in item:
            eng = _merge_engines(eng, _extract_engine(elem))
        return eng
    if isinstance(item, Mapping):
        eng = None
        for val in item.values():
            eng = _merge_engines(eng, _extract_engine(val))
        return eng
    return None


def _clone_graph(graph: GraphSpec) -> GraphSpec:
    """Deep-clone a GraphSpec with fresh vertex IDs so reused Flows never collide."""
    id_map: dict[str, str] = {}

    def _remap(vid: str) -> str:
        if vid not in id_map:
            prefix = (
                "p"
                if vid.startswith("p")
                else "m"
                if vid.startswith("m")
                else "l"
                if vid.startswith("l")
                else "s"
                if vid.startswith("s")
                else "v"
            )
            id_map[vid] = next_vertex_id(prefix)
        return id_map[vid]

    new_vertices: dict[str, Vertex] = {}
    for vid, v in graph.vertices.items():
        nvid = _remap(vid)
        if isinstance(v, TaskVertex):
            new_vertices[nvid] = TaskVertex(id=nvid, spec=v.spec)
        elif isinstance(v, ScopeVertex):
            new_vertices[nvid] = ScopeVertex(
                id=nvid,
                body=_clone_graph(v.body),
                try_mode=v.try_mode,
                bound_inputs=dict(v.bound_inputs),
                name=v.name,
            )
        elif isinstance(v, MapVertex):
            new_vertices[nvid] = MapVertex(
                id=nvid,
                body=_clone_graph(v.body),
                over=v.over,
                name=v.name,
            )
        elif isinstance(v, ParallelVertex):
            new_vertices[nvid] = ParallelVertex(
                id=nvid,
                branches=tuple(_clone_graph(b) for b in v.branches),
            )
        elif isinstance(v, LoopVertex):
            new_vertices[nvid] = LoopVertex(
                id=nvid,
                body=_clone_graph(v.body),
                max_steps=v.max_steps,
                until=v.until,
            )

    new_transitions: list[Transition] = []
    for t in graph.transitions:
        if isinstance(t, NextTransition):
            new_transitions.append(
                NextTransition(from_id=_remap(t.from_id), to_id=_remap(t.to_id))
            )
        elif isinstance(t, RouteTransition):
            new_transitions.append(
                RouteTransition(
                    from_id=_remap(t.from_id),
                    cases={k: _remap(tid) for k, tid in t.cases.items()},
                    default_id=(
                        _remap(t.default_id) if t.default_id is not None else None
                    ),
                    branch_vertex_ids={
                        k: tuple(_remap(bvid) for bvid in vids)
                        for k, vids in t.branch_vertex_ids.items()
                    },
                    default_vertex_ids=tuple(
                        _remap(bvid) for bvid in t.default_vertex_ids
                    ),
                )
            )
        elif isinstance(t, BackEdgeTransition):
            new_transitions.append(
                BackEdgeTransition(
                    from_id=_remap(t.from_id),
                    to_id=_remap(t.to_id),
                    when=t.when,
                    max_jumps=t.max_jumps,
                )
            )

    return GraphSpec(
        vertices=new_vertices,
        transitions=tuple(new_transitions),
        entry_id=_remap(graph.entry_id),
        output_vertex_ids=tuple(_remap(oid) for oid in graph.output_vertex_ids),
        name=graph.name,
    )


def _coerce_to_graph(item: Any) -> GraphSpec:
    if isinstance(item, Node):
        vid = next_vertex_id()
        return GraphSpec(
            vertices={vid: TaskVertex(id=vid, spec=item.spec)},
            transitions=(),
            entry_id=vid,
            output_vertex_ids=(vid,),
            name=item.name,
        )
    if isinstance(item, Flow):
        return _clone_graph(item.graph)
    if isinstance(item, Sequence) and not isinstance(item, str | bytes):
        if not item:
            raise WiringError("Parallel branch list cannot be empty")
        branches = tuple(_coerce_to_graph(branch) for branch in item)
        vid = next_vertex_id("p")
        pv = ParallelVertex(id=vid, branches=branches)
        return GraphSpec(
            vertices={vid: pv},
            transitions=(),
            entry_id=vid,
            output_vertex_ids=(vid,),
            name="parallel",
        )
    if isinstance(item, Mapping):
        raise WiringError(
            "Conditional dict {...} requires an upstream step before '>>'"
        )
    raise TypeError(f"Expected Node, Flow, or list of steps, got {type(item).__name__}")


def _pipe_graphs(left: GraphSpec, right: Any) -> GraphSpec:
    if isinstance(right, Mapping):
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
                default_id = bg.entry_id
                default_vertex_ids = vids
            else:
                cases[key] = bg.entry_id
                branch_vertex_ids[key] = vids

        for out_id in left.output_vertex_ids:
            merged_transitions.append(
                RouteTransition(
                    from_id=out_id,
                    cases=cases,
                    default_id=default_id,
                    branch_vertex_ids=branch_vertex_ids,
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

    rg = _coerce_to_graph(right)
    merged_vertices = {**left.vertices, **rg.vertices}
    merged_transitions = list(left.transitions) + list(rg.transitions)
    for out_id in left.output_vertex_ids:
        merged_transitions.append(NextTransition(from_id=out_id, to_id=rg.entry_id))
    return GraphSpec(
        vertices=merged_vertices,
        transitions=tuple(merged_transitions),
        entry_id=left.entry_id,
        output_vertex_ids=rg.output_vertex_ids,
        name=f"{left.name or 'flow'}>>{rg.name or 'step'}",
    )


class Flow(Generic[OutT]):
    """Compiled declarative workflow DAG supporting sync/async execution."""

    __streamlet_flow__ = True

    def __init__(
        self,
        graph: GraphSpec,
        *,
        engine: Engine | None = None,
        wiring: WiringPlan | None = None,
    ) -> None:
        self.graph = graph
        self.engine = engine
        self.wiring = wiring if wiring is not None else compile_wiring(graph)
        self.name = graph.name or "flow"
        self.__signature__ = self.wiring.signature

    @classmethod
    def from_graph(
        cls,
        graph: GraphSpec,
        *,
        engine: Engine | None = None,
    ) -> Flow[Any]:
        """Wrap an existing (possibly cyclic) GraphSpec as an executable Flow."""
        return cls(graph, engine=engine)

    def __rshift__(self, other: Any) -> Flow[Any]:
        new_graph = _pipe_graphs(_clone_graph(self.graph), other)
        merged_eng = _merge_engines(self.engine, _extract_engine(other))
        return Flow(new_graph, engine=merged_eng)

    def __rrshift__(self, other: Any) -> Flow[OutT]:
        left_graph = _coerce_to_graph(other)
        new_graph = _pipe_graphs(left_graph, self)
        merged_eng = _merge_engines(_extract_engine(other), self.engine)
        return Flow(new_graph, engine=merged_eng)

    def __mul__(self, times: int) -> Flow[OutT]:
        n = _validate_repeat_times(times)
        return loop(self, max_steps=n)

    def __rmul__(self, times: int) -> Flow[OutT]:
        return self.__mul__(times)

    def try_(self) -> Flow[Result[OutT]]:
        """Isolate errors raised by this flow into a `Result[OutT]`."""
        vid = next_vertex_id("s")
        sv = ScopeVertex(
            id=vid,
            body=_clone_graph(self.graph),
            try_mode=True,
            name=self.name,
        )
        return Flow(
            GraphSpec(
                vertices={vid: sv},
                transitions=(),
                entry_id=vid,
                output_vertex_ids=(vid,),
                name=self.name,
            ),
            engine=self.engine,
        )

    def bind(self, **kwargs: Any) -> Flow[OutT]:
        """Bind hoisted flow parameters, returning a new Flow."""
        valid_names = {p.name for p in self.wiring.hoisted_params}
        unknown = [k for k in kwargs if k not in valid_names]
        if unknown:
            raise WiringError(
                f"Cannot bind unknown parameter(s) {unknown!r} on flow {self.name!r}; "
                f"available parameters: {sorted(valid_names)}"
            )
        if not kwargs:
            return self
        vid = next_vertex_id("s")
        sv = ScopeVertex(
            id=vid,
            body=_clone_graph(self.graph),
            bound_inputs=dict(kwargs),
            name=self.name,
        )
        bound_flow: Flow[OutT] = Flow(
            GraphSpec(
                vertices={vid: sv},
                transitions=(),
                entry_id=vid,
                output_vertex_ids=(vid,),
                name=self.name,
            ),
            engine=self.engine,
        )
        if (
            self.wiring.deferred_error is not None
            and bound_flow.wiring.deferred_error is not None
            and not bound_flow.wiring.hoisted_params
        ):
            raise bound_flow.wiring.deferred_error
        return bound_flow

    def map(self, *, over: str | None = None) -> Flow[list[OutT]]:
        """Fan out this flow dynamically across each item of an upstream sequence."""
        vid = next_vertex_id("m")
        mv = MapVertex(
            id=vid,
            body=_clone_graph(self.graph),
            over=over,
            name=self.name,
        )
        return Flow(
            GraphSpec(
                vertices={vid: mv},
                transitions=(),
                entry_id=vid,
                output_vertex_ids=(vid,),
                name=self.name,
            ),
            engine=self.engine,
        )

    def with_engine(self, engine: Engine) -> Flow[OutT]:
        """Attach an Engine configuration to this Flow."""
        return Flow(self.graph, engine=engine, wiring=self.wiring)

    def to_mermaid(self) -> str:
        """Render the compiled workflow DAG as a Mermaid flowchart."""
        return self.graph.to_mermaid()

    def run(self, *args: Any, **kwargs: Any) -> OutT:
        """Execute this flow synchronously (outside any running event loop)."""
        eng = self.engine if self.engine is not None else Engine()
        return eng.run(self, *args, **kwargs)  # type: ignore[no-any-return]

    async def arun(self, *args: Any, **kwargs: Any) -> OutT:
        """Execute this flow asynchronously."""
        eng = self.engine if self.engine is not None else Engine()
        return await eng.arun(self, *args, **kwargs)  # type: ignore[no-any-return]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return self.run(*args, **kwargs)
        return self.arun(*args, **kwargs)

    def __repr__(self) -> str:
        return f"Flow(name={self.name!r})"

    def __reduce__(self) -> Any:
        raise TypeError("Streamlet Flow instances are not pickle-serializable.")


class Node(Generic[P, R]):
    """Typed composable building block wrapping a single `@node` function."""

    def __init__(self, spec: NodeSpec) -> None:
        self.spec = spec
        functools.update_wrapper(self, spec.fn, updated=())
        self.__signature__ = build_node_signature(spec, exclude_bound=True)

    @property
    def name(self) -> str:
        return self.spec.name

    def _to_flow(self) -> Flow[Any]:
        return Flow(_coerce_to_graph(self))

    def __rshift__(self, other: Any) -> Flow[Any]:
        return Flow(
            _pipe_graphs(_coerce_to_graph(self), other),
            engine=_extract_engine(other),
        )

    def __rrshift__(self, other: Any) -> Flow[Any]:
        return Flow(
            _pipe_graphs(_coerce_to_graph(other), self),
            engine=_extract_engine(other),
        )

    def __mul__(self, times: int) -> Flow[Any]:
        n = _validate_repeat_times(times)
        return loop(self, max_steps=n)

    def __rmul__(self, times: int) -> Flow[Any]:
        return self.__mul__(times)

    def try_(self) -> Node[P, Result[R]]:
        """Return a fault-isolated copy returning `Result[R]` instead of raising."""
        return Node(replace(self.spec, try_mode=True))

    def with_tags(self, tags: Iterable[str] | str | None) -> Node[P, R]:
        """Return an immutable copy with replaced normalized capability tags."""
        return Node(replace(self.spec, tags=normalize_tags(tags)))

    def bind(self, **kwargs: Any) -> Node[Any, R]:
        """Bind arguments to parameters on this node, returning a new Node."""
        has_var_kw = any(
            p.param_kind == inspect.Parameter.VAR_KEYWORD for p in self.spec.params
        )
        valid_names = {
            p.name
            for p in self.spec.params
            if p.param_kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        }
        if not has_var_kw:
            unknown = [k for k in kwargs if k not in valid_names]
            if unknown:
                raise WiringError(
                    f"Cannot bind unknown parameter(s) {unknown!r} on node "
                    f"{self.name!r}",
                    node_name=self.name,
                )
        merged = {**self.spec.bound_kwargs, **kwargs}
        return Node(replace(self.spec, bound_kwargs=merged))

    def map(self, *, over: str | None = None) -> Flow[list[Any]]:
        """Map this node concurrently over each item of an upstream sequence."""
        return self._to_flow().map(over=over)

    def with_engine(self, engine: Engine) -> Flow[Any]:
        """Wrap this node into a Flow configured with `engine`."""
        return self._to_flow().with_engine(engine)

    def to_mermaid(self) -> str:
        """Render this single-node graph in Mermaid syntax."""
        return self._to_flow().to_mermaid()

    def _merge_bound_call(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        return merge_bound_call(self.spec, args, kwargs, isolate=_isolate_value)

    def _run_sync_direct(self, *args: Any, **kwargs: Any) -> Any:
        call_args, call_kwargs = self._merge_bound_call(args, kwargs)
        runner = LocalRunner()
        try:
            val = runner.execute_sync(self.spec, call_args, call_kwargs)
        except Exception as exc:
            if self.spec.try_mode:
                return Result(ok=False, value=None, error=exc, node_name=self.name)
            raise
        if self.spec.try_mode:
            return Result(ok=True, value=val, error=None, node_name=self.name)
        return val

    def run(self, *args: P.args, **kwargs: P.kwargs) -> Any:
        """Execute this node synchronously outside a running event loop."""
        if self.spec.kind == "sync" and not self.spec.output.is_subflow:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return self._run_sync_direct(*args, **kwargs)
            raise RuntimeError(
                "Node.run() cannot be called from a running event loop; "
                "use 'await node.arun(...)' instead"
            )
        return self._to_flow().run(*args, **kwargs)

    async def arun(self, *args: P.args, **kwargs: P.kwargs) -> Any:
        """Execute this node asynchronously."""
        return await self._to_flow().arun(*args, **kwargs)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        if self.spec.kind == "sync" and not self.spec.output.is_subflow:
            return self._run_sync_direct(*args, **kwargs)  # type: ignore[no-any-return]
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return self._to_flow().run(*args, **kwargs)  # type: ignore[no-any-return]
        return self._to_flow().arun(*args, **kwargs)  # type: ignore[return-value]

    def __repr__(self) -> str:
        return f"Node(name={self.name!r})"

    def __reduce__(self) -> Any:
        raise TypeError("Streamlet Node instances are not pickle-serializable.")


Step: TypeAlias = Node[Any, Any] | Flow[Any] | Sequence["Step"] | Mapping[Any, "Step"]


def loop(
    step: Node[Any, Any] | Flow[Any] | Sequence[Any],
    *,
    max_steps: int,
    until: Callable[[Any], Any] | Node[Any, Any] | None = None,
) -> Flow[Any]:
    """Create a bounded iterative Flow executing `step` up to `max_steps` times."""
    if isinstance(max_steps, bool) or not isinstance(max_steps, int):
        raise TypeError(f"max_steps must be an int, got {type(max_steps).__name__}")
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")

    body = _coerce_to_graph(step)
    until_spec: Callable[[Any], Any] | NodeSpec | None
    if isinstance(until, Node):
        until_spec = until.spec
    elif until is None or callable(until):
        until_spec = until
    else:
        raise TypeError(
            f"until must be a callable, Node, or None, got {type(until).__name__}"
        )

    vid = next_vertex_id("l")
    lv = LoopVertex(
        id=vid,
        body=body,
        max_steps=max_steps,
        until=until_spec,
    )
    graph = GraphSpec(
        vertices={vid: lv},
        transitions=(),
        entry_id=vid,
        output_vertex_ids=(vid,),
        name=f"loop({body.name or 'step'}*{max_steps})",
    )
    return Flow(graph, engine=_extract_engine(step))


@overload
def node(func: Callable[P, R]) -> Node[P, R]: ...


@overload
def node(
    func: Callable[P, R],
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | Any | None = None,
    timeout: float | None = None,
) -> Node[P, R]: ...


@overload
def node(
    func: None = None,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | Any | None = None,
    timeout: float | None = None,
) -> Callable[[Callable[P, R]], Node[P, R]]: ...


def node(
    func: Callable[P, R] | None = None,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | Any | None = None,
    timeout: float | None = None,
) -> Node[P, R] | Callable[[Callable[P, R]], Node[P, R]]:
    """Decorate or wrap a Python function into a composable Streamlet `Node`."""
    validated_retry = _validate_retry(retry)
    validated_timeout = _validate_timeout(timeout)
    caller_locals = _capture_caller_locals()

    def decorator(fn: Callable[P, R]) -> Node[P, R]:
        if not callable(fn):
            raise TypeError(f"@node expects a callable, got {type(fn).__name__}")
        spec = inspect_callable(
            fn,
            name=name,
            tags=tags,
            retry=validated_retry,
            timeout=validated_timeout,
            caller_locals=caller_locals,
        )
        return Node(spec)

    if func is None:
        return decorator
    return decorator(func)
