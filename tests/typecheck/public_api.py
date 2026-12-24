"""Static mypy --strict contracts for Streamlet's 15 + 21 public exports."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Annotated, Any

from typing_extensions import assert_type

import streamlet
import streamlet.plugins
from streamlet import (
    Depends,
    Engine,
    Flow,
    MaxStepsError,
    Node,
    NodeTimeoutError,
    NodeValidationError,
    Result,
    RetryExhaustedError,
    RetryPolicy,
    StreamletError,
    WiringError,
    loop,
    node,
    safe,
)
from streamlet.plugins import (
    ArtifactRef,
    ArtifactStore,
    FlowGraph,
    GraphEdge,
    GraphNode,
    InMemoryStore,
    LocalWorker,
    LoggingPlugin,
    NextTaskCall,
    Observer,
    RetryMiddleware,
    StreamletPlugin,
    TaskContext,
    TaskEvent,
    TaskMiddleware,
    TaskSpec,
    TaskStatus,
    TimeoutMiddleware,
    ValidationMiddleware,
    Worker,
    render_mermaid,
)

# Verify modules are referenced and exports exist
assert_type(streamlet.__all__, list[str])
assert_type(streamlet.plugins.__all__, list[str])


def raw_sync(value: int, /) -> int:
    return value + 1


# All 4 @node overloads: async subflow, async, sync subflow, sync
@node
def identity_str(s: str) -> str:
    return s


@node
def identity_float(f: float) -> float:
    return f


@node
async def async_subflow_node(x: int, /) -> Flow[str]:
    return make_str(x=x) >> identity_str


@node
async def async_node(x: int, /) -> str:
    return str(x)


@node
def sync_subflow_node(x: int, /) -> Flow[float]:
    return make_float(x=x) >> identity_float


@node
def sync_node(x: int, /) -> int:
    return x + 1


@node
def named_node(x: int) -> int:
    return x + 1


@node
def make_str(x: int) -> str:
    return str(x)


@node
def make_float(x: int) -> float:
    return float(x)


@node
def consume_pair(a: int, b: str) -> tuple[int, str]:
    return (a, b)


@node()
def factory_bare(x: int, /) -> int:
    return x


@node(name="cfg", tags=("cpu", "fp16"), retry=2, timeout=1.5)
def factory_configured(x: int, /) -> int:
    return x


@node(tags="gpu", retry=RetryPolicy(max_attempts=2))
def factory_policy(x: int, /) -> int:
    return x


assert_type(async_subflow_node, Node[[int], str])
assert_type(async_node, Node[[int], str])
assert_type(sync_subflow_node, Node[[int], float])
assert_type(sync_node, Node[[int], int])
assert_type(factory_bare, Node[[int], int])
assert_type(factory_configured, Node[[int], int])
assert_type(factory_policy, Node[[int], int])
assert_type(node(raw_sync), Node[[int], int])
assert_type(node(raw_sync, name="direct", tags=["cpu"]), Node[[int], int])

bare_decorator = node()
configured_decorator = node(name="dec", tags={"cpu"})
assert_type(bare_decorator(raw_sync), Node[[int], int])
assert_type(configured_decorator(raw_sync), Node[[int], int])

# TYPE_CHECKING kwarg-only __call__ binding on Node and Flow
bound_node = named_node(x=1)
assert_type(bound_node, Node[Any, int])
assert_type(bound_node.run(), int)

# Composable DSL & heterogeneous [a, b] >> c (Sequence[object])
seq_flow = sync_node >> make_str
assert_type(seq_flow, Flow[str])
assert_type(seq_flow.graph, FlowGraph)
assert_type(seq_flow.to_mermaid(), str)
assert_type(seq_flow(x=3), Flow[str])
assert_type(seq_flow >> make_float, Flow[float])
assert_type(seq_flow >> seq_flow, Flow[str])

# Negative checks: positional args rejected by TYPE_CHECKING kwarg-only __call__
named_node(1)  # type: ignore[call-arg]
seq_flow(1)  # type: ignore[call-arg]

hetero_parallel = [sync_node, make_str] >> consume_pair
assert_type(hetero_parallel, Flow[tuple[int, str]])

mapped_flow = sync_node >> [make_str, ...]
assert_type(mapped_flow, Flow[Any])

routed_flow = sync_node >> {1: make_str, ...: make_float}
assert_type(routed_flow, Flow[Any])

fallback_flow = sync_node | factory_bare
assert_type(fallback_flow, Flow[int])
mixed_fallback_flow = sync_node | make_str
assert_type(mixed_fallback_flow, Flow[int | str])
seq_fallback_flow = sync_node | [make_str]
assert_type(seq_fallback_flow, Flow[Any])

repeated_flow = sync_node * 3
assert_type(repeated_flow, Flow[int])

r_repeated_flow = 3 * sync_node
assert_type(r_repeated_flow, Flow[int])

looped_flow = loop(sync_node, until=lambda v: v > 3, max_steps=5)
assert_type(looped_flow, Flow[int])
looped_flow_input = loop(seq_flow, max_steps=2)
assert_type(looped_flow_input, Flow[str])
looped_seq = loop([sync_node, make_str], max_steps=2)
assert_type(looped_seq, Flow[Any])

# safe() overloads
safe_node = safe(sync_node)
assert_type(safe_node, Flow[Result[int]])
typed_flow: Flow[str] = seq_flow
safe_flow = safe(typed_flow)
assert_type(safe_flow, Flow[Result[str]])
safe_seq = safe([sync_node, make_str])
assert_type(safe_seq, Flow[Result[Any]])

# Depends
dep_marker = Depends(sync_node)
assert_type(dep_marker, Depends)


@node
def uses_depends(val: Annotated[int, Depends(sync_node)]) -> int:
    return val


# Exceptions
def check_exceptions() -> None:
    base = StreamletError("base", node_name="n", context={"k": 1})
    wiring = WiringError("wire")
    val_err = NodeValidationError("val", phase="output", node_name="n")
    timeout_err = NodeTimeoutError("timeout", timeout_seconds=1.0)
    exhausted = RetryExhaustedError("retry", attempts=3, last_exception=ValueError())
    max_err = MaxStepsError("steps", steps=5, max_steps=4)
    assert_type(base, StreamletError)
    assert_type(wiring, WiringError)
    assert_type(val_err, NodeValidationError)
    assert_type(timeout_err, NodeTimeoutError)
    assert_type(exhausted, RetryExhaustedError)
    assert_type(max_err, MaxStepsError)


# Engine & SPI plugins
class MyPlugin:
    def init_engine(self, engine: Engine) -> None:
        engine.extensions["flag"] = True
        engine.add_worker(LocalWorker(tags={"gpu"}))
        engine.set_store(InMemoryStore())
        engine.add_middleware(ValidationMiddleware())
        engine.add_middleware(TimeoutMiddleware())
        engine.add_observer(LoggingPlugin())


class CustomWorker:
    @property
    def tags(self) -> frozenset[str]:
        return frozenset({"custom"})

    async def execute(
        self,
        task: TaskSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ctx: TaskContext,
    ) -> Any:
        del ctx
        return task.fn(*args, **kwargs)


class CustomStore:
    async def put(
        self,
        value: Any,
        *,
        run_id: str,
        key: str,
        type_hint: Any = Any,
    ) -> Any:
        del run_id, key, type_hint
        return value

    async def get(self, ref_or_value: Any, *, type_hint: Any = Any) -> Any:
        del type_hint
        return ref_or_value


class CustomMiddleware:
    async def __call__(
        self,
        call_next: NextTaskCall,
        task: TaskSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ctx: TaskContext,
    ) -> Any:
        return await call_next(task, args, kwargs, ctx)


class CustomObserver(Observer):
    def on_task_event(self, event: TaskEvent) -> None:
        del event


def check_plugins_spi() -> None:
    plugin: StreamletPlugin = MyPlugin()
    worker: Worker = CustomWorker()
    store: ArtifactStore = CustomStore()
    mw: TaskMiddleware = CustomMiddleware()
    obs: Observer = CustomObserver()
    eng = Engine(
        workers=[worker, LocalWorker(tags={"cpu"})],
        default_worker=LocalWorker(),
        store=store,
        middlewares=[mw, ValidationMiddleware()],
        observers=[obs, LoggingPlugin()],
        plugins=[plugin],
        use_defaults=False,
        strict_tags=True,
        max_steps=50,
    )
    eng.add_middleware(RetryMiddleware())
    assert_type(eng.workers, tuple[Worker, ...])
    assert_type(eng.default_worker, Worker)
    assert_type(eng.store, ArtifactStore)
    assert_type(eng.middlewares, tuple[TaskMiddleware, ...])
    assert_type(eng.observers, tuple[Observer, ...])
    assert_type(eng.plugins, tuple[StreamletPlugin, ...])
    assert_type(eng.extensions, dict[str, Any])
    assert_type(eng.strict_tags, bool)
    assert_type(eng.max_steps, int)

    g_node = GraphNode(id="v1", name="a", kind="task")
    g_edge = GraphEdge(source="v1", target="v2", kind="next")
    f_graph = FlowGraph(
        name="demo",
        entry_id="v1",
        output_ids=("v1",),
        nodes=(g_node,),
        edges=(g_edge,),
    )
    assert_type(render_mermaid(f_graph), str)

    ref = ArtifactRef(uri="mem://1", metadata={"k": "v"})
    assert_type(ref.uri, str)
    spec = TaskSpec(
        id="t1",
        name="fn",
        fn=raw_sync,
        kind="sync",
        signature=inspect.signature(raw_sync),
    )
    event = TaskEvent(
        run_id="r1",
        task_id="t1",
        node_name="fn",
        status=TaskStatus.COMPLETED,
    )
    ctx = TaskContext(run_id="r1", task_id="t1", store=InMemoryStore())
    assert_type(spec, TaskSpec)
    assert_type(event, TaskEvent)
    assert_type(ctx, TaskContext)

    nxt: NextTaskCall | None = None
    assert nxt is None

    fn_check: Callable[[FlowGraph], str] = render_mermaid
    assert_type(fn_check(f_graph), str)


async def check_async_api(flow: Flow[str], target_node: Node[[int], int]) -> str:
    res = await flow.arun("x")
    assert_type(res, str)
    n_res = await target_node.arun(1)
    assert_type(n_res, int)
    e_res = await Engine().arun(flow, "x")
    assert_type(e_res, Any)
    return res
