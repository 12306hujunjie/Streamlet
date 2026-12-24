"""Tests for Engine slots, SSA keys, routing, middlewares, observers, and Mermaid."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Optional

import pytest
from pydantic import BaseModel

from streamlet import (
    Engine,
    Flow,
    NodeTimeoutError,
    RetryPolicy,
    WiringError,
    loop,
    node,
)
from streamlet.plugins import (
    ArtifactRef,
    FlowGraph,
    GraphEdge,
    GraphNode,
    InMemoryStore,
    LocalWorker,
    LoggingPlugin,
    Observer,
    StreamletPlugin,
    TaskContext,
    TaskEvent,
    TaskSpec,
    TaskStatus,
    render_mermaid,
)
from tests.conftest import (
    EchoWorker,
    RecordingObserver,
    StrictKeyedStore,
    TrackingStore,
)


def test_engine_init_validation_and_properties() -> None:
    eng = Engine(strict_tags=True, max_steps=25)
    assert eng.workers == ()
    assert isinstance(eng.default_worker, LocalWorker)
    assert isinstance(eng.store, InMemoryStore)
    assert len(eng.middlewares) == 3
    assert eng.observers == ()
    assert eng.plugins == ()
    assert eng.extensions == {}
    assert eng.strict_tags is True
    assert eng.max_steps == 25

    with pytest.raises(ValueError, match="max_steps must be >= 1"):
        Engine(max_steps=0)
    with pytest.raises(TypeError, match="Worker"):
        Engine(default_worker=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ArtifactStore"):
        Engine(store=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Worker"):
        eng.add_worker(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TaskMiddleware"):
        eng.add_middleware(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Observer"):
        eng.add_observer(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="StreamletPlugin"):
        eng.register_plugin(object())  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="at least one non-empty tag"):
        eng.add_worker(LocalWorker())
    with pytest.raises(ValueError, match="at least one non-empty tag"):
        eng.add_worker(LocalWorker(), tags=[])


async def test_engine_run_guards() -> None:
    with pytest.raises(RuntimeError, match="arun"):
        Engine().run(node(lambda: 1))
    with pytest.raises(TypeError, match="expects a Flow or Node"):
        await Engine().arun("not_runnable")  # type: ignore[arg-type]


async def test_worker_routing_untagged_specificity_override_and_strict_tags() -> None:
    default_w = EchoWorker(label="default", prefix="default")
    broad_w = EchoWorker(
        worker_tags=frozenset({"gpu", "linux", "fp16"}), prefix="broad"
    )
    exact_w = EchoWorker(worker_tags=frozenset({"gpu", "fp16"}), prefix="exact")
    tie_w = EchoWorker(worker_tags=frozenset({"gpu", "cuda"}), prefix="tie")
    third_party_untagged = EchoWorker(worker_tags=frozenset(), prefix="override")

    eng = Engine(
        default_worker=default_w,
        workers=[broad_w, exact_w, tie_w],
        strict_tags=True,
    )
    # Explicit tags override mounts an untagged third-party worker
    eng.add_worker(third_party_untagged, tags={"io", "s3"})

    @node
    def untagged() -> str:
        return "u"

    @node(tags={"gpu", "fp16"})
    def gpu_fp16() -> str:
        return "gf"

    @node(tags="gpu")
    def gpu_only() -> str:
        return "g"

    @node(tags={"io", "s3"})
    def s3_task() -> str:
        return "s"

    @node(tags="tpu")
    def tpu_task() -> str:
        return "t"

    # Untagged task ALWAYS routes to default_worker (never to a tagged worker!)
    assert await eng.arun(untagged) == "default:u"
    # Exact match wins over superset (slack 0 < slack 1)
    assert await eng.arun(gpu_fp16) == "exact:gf"
    # Tie on slack=1 broken by registration order (`exact_w` before `tie_w`)
    assert await eng.arun(gpu_only) == "exact:g"
    assert await eng.arun(s3_task) == "override:s"

    # Unmatched tag raises WiringError under strict_tags=True
    with pytest.raises(WiringError, match="tpu"):
        await eng.arun(tpu_task)

    # Falls back to default_worker when strict_tags=False
    non_strict = Engine(default_worker=default_w, workers=[exact_w], strict_tags=False)
    assert await non_strict.arun(tpu_task) == "default:t"


async def test_ssa_store_keys_concurrent_reused_subflows_loops_and_gather() -> None:
    store = StrictKeyedStore(wrap_ref=True)
    eng = Engine(store=store)

    @node
    def inc_one(x: int = 0) -> int:
        return x + 1

    @node
    def make_sub(seed: int = 1) -> Flow[int]:
        return inc_one(x=seed) >> inc_one >> inc_one

    @node
    def pair_sum(a: int, b: int) -> tuple[int, int]:
        return (a, b)

    # Concurrent reused dynamic subflows produce strictly distinct SSA keys
    sub_flow = [make_sub(seed=0), make_sub(seed=10)] >> pair_sum
    sub_ref = await eng.arun(sub_flow)
    assert store.lookup_raw(sub_ref) == (3, 13)

    # Concurrent loops with Flow & Node predicates produce zero key collisions
    @node
    def done_at_2(x: int) -> bool:
        return x >= 2

    @node
    def done_at_4(x: int) -> bool:
        return x >= 4

    loop_a = loop(inc_one, until=done_at_2 >> node(lambda b: b), max_steps=5)
    loop_b = loop(inc_one, until=done_at_4, max_steps=5)
    loop_ref = await eng.arun([loop_a, loop_b] >> pair_sum)
    assert store.lookup_raw(loop_ref) == (2, 4)

    # Concurrent engine.arun() invocations isolate run_id SSA sequences
    r1, r2 = await asyncio.gather(eng.arun(sub_flow), eng.arun(sub_flow))
    assert store.lookup_raw(r1) == (3, 13)
    assert store.lookup_raw(r2) == (3, 13)


async def test_in_memory_store_rejects_ref_and_zero_copy_passthrough() -> None:
    mem = InMemoryStore()
    assert await mem.get("plain") == "plain"
    with pytest.raises(TypeError, match="InMemoryStore cannot resolve ArtifactRef"):
        await mem.get(ArtifactRef(uri="s3://missing"))

    # ArtifactRef passes zero-copy past ValidationMiddleware & store.put
    ref = ArtifactRef(uri="ext://blob/1", metadata={"size": 10})
    ref2 = ArtifactRef(uri="ext://blob/2", metadata={"size": 20})
    store = TrackingStore(wrap_ref=False)
    store.external[ref.uri] = {"raw": "payload-1"}
    store.external[ref2.uri] = {"raw": "payload-2"}

    @node
    def produce_ref() -> ArtifactRef:
        return ref

    @node
    def produce_ref2() -> ArtifactRef:
        return ref2

    @node
    def consume_ref(r: ArtifactRef) -> str:
        assert r is ref
        return r.uri

    @node
    def consume_list_refs(refs: list[ArtifactRef]) -> list[ArtifactRef]:
        assert refs == [ref, ref2]
        assert refs[0] is ref and refs[1] is ref2
        return refs

    @node
    def consume_seq_refs(refs: Sequence[ArtifactRef]) -> int:
        assert refs[0] is ref and refs[1] is ref2
        return len(refs)

    @node
    def consume_var_tuple_refs(refs: tuple[ArtifactRef, ...]) -> int:
        assert refs[0] is ref and refs[1] is ref2
        return len(refs)

    @node
    def consume_fixed_tuple_refs(
        refs: tuple[ArtifactRef, dict[str, str]],
    ) -> tuple[ArtifactRef, dict[str, str]]:
        assert refs[0] is ref
        assert refs[1] == {"raw": "payload-2"}
        return refs

    out = await Engine(store=store).arun(produce_ref >> consume_ref)
    assert out == "ext://blob/1"
    # Only consume_ref's string output is persisted; produce_ref skipped put & get
    assert [entry[2] for entry in store.puts] == ["ext://blob/1"]
    assert store.gets == []

    # Parallel aggregates typed with ArtifactRef keep zero-copy (0 store.get calls)
    agg_store = TrackingStore(wrap_ref=False)
    agg_store.external[ref.uri] = {"raw": "payload-1"}
    agg_store.external[ref2.uri] = {"raw": "payload-2"}
    eng_agg = Engine(store=agg_store)
    assert await eng_agg.arun([produce_ref, produce_ref2] >> consume_list_refs) == [
        ref,
        ref2,
    ]
    assert await eng_agg.arun([produce_ref, produce_ref2] >> consume_seq_refs) == 2
    assert (
        await eng_agg.arun([produce_ref, produce_ref2] >> consume_var_tuple_refs) == 2
    )
    assert agg_store.gets == []

    # Mixed fixed-length tuple keeps ArtifactRef slot zero-copy and derefs payload slot
    mixed = await eng_agg.arun([produce_ref, produce_ref2] >> consume_fixed_tuple_refs)
    assert mixed[0] is ref
    assert mixed[1] == {"raw": "payload-2"}
    assert len(agg_store.gets) == 1
    assert agg_store.gets[0][0] is ref2


async def test_middleware_fifo_order_use_defaults_false_and_task_context() -> None:
    order: list[str] = []
    seen_ctx: list[TaskContext] = []

    class _TraceMW:
        def __init__(self, label: str) -> None:
            self._label = label

        async def __call__(
            self,
            call_next: Any,
            task: TaskSpec,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            ctx: TaskContext,
        ) -> Any:
            order.append(f"enter:{self._label}")
            seen_ctx.append(ctx)
            if self._label == "m1" and ctx.emit is not None:
                await ctx.emit(
                    TaskEvent(
                        run_id=ctx.run_id,
                        task_id=ctx.task_id,
                        node_name=task.name,
                        status=TaskStatus.RUNNING,
                        attempt=ctx.attempt,
                    )
                )
            res = await call_next(task, args, kwargs, ctx)
            order.append(f"exit:{self._label}")
            return res

    worker_attempts = 0

    @node(retry=RetryPolicy(max_attempts=2, initial_delay=0.0))
    def compute(x: int) -> int:
        nonlocal worker_attempts
        worker_attempts += 1
        order.append(f"worker:{worker_attempts}")
        if worker_attempts == 1:
            raise ValueError("transient")
        return x + 1

    obs = RecordingObserver()
    eng = Engine(
        middlewares=[_TraceMW("m1"), _TraceMW("m2")],
        observers=[obs],
        use_defaults=True,
    )
    assert await eng.arun(compute, 4) == 5
    assert order == [
        "enter:m1",
        "enter:m2",
        "worker:1",
        "worker:2",
        "exit:m2",
        "exit:m1",
    ]
    assert TaskStatus.RETRYING in obs.statuses_for("compute")
    completed = [e for e in obs.events if e.status == TaskStatus.COMPLETED]
    assert completed[-1].attempt == 2
    assert seen_ctx[0].emit is not None
    assert seen_ctx[0].record_attempt is not None

    # use_defaults=False mounts ONLY custom middlewares (skips Validation/Timeout/Retry)
    raw_order: list[str] = []

    class _OnlyMW:
        async def __call__(
            self,
            call_next: Any,
            task: TaskSpec,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            ctx: TaskContext,
        ) -> Any:
            raw_order.append("custom_only")
            return await call_next(task, args, kwargs, ctx)

    eng_custom = Engine(use_defaults=False, middlewares=[_OnlyMW()])
    assert len(eng_custom.middlewares) == 1
    assert await eng_custom.arun(node(lambda x: f"raw:{x}"), "ok") == "raw:ok"
    assert raw_order == ["custom_only"]


async def test_observer_isolation_async_hooks_double_cancel_and_logging_plugin(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _NoOpObserver(Observer):
        pass

    assert isinstance(_NoOpObserver(), Observer)

    seen_async: list[str] = []

    class _AsyncObserver:
        async def on_flow_start(self, run_id: str, graph: FlowGraph) -> None:
            del run_id, graph
            seen_async.append("start")

        async def on_task_event(self, event: TaskEvent) -> None:
            if event.status == TaskStatus.COMPLETED:
                seen_async.append(f"done:{event.node_name}")

        async def on_flow_end(
            self, run_id: str, graph: FlowGraph, error: BaseException | None = None
        ) -> None:
            del run_id, graph
            seen_async.append(f"end:{type(error).__name__ if error else 'ok'}")

    class _BrokenObserver:
        def on_flow_start(self, run_id: str, graph: FlowGraph) -> None:
            del run_id, graph
            raise RuntimeError("start boom")

        def on_task_event(self, event: TaskEvent) -> None:
            del event
            raise RuntimeError("event boom")

        def on_flow_end(
            self, run_id: str, graph: FlowGraph, error: BaseException | None = None
        ) -> None:
            del run_id, graph, error
            raise RuntimeError("end boom")

    @node
    def ok_step() -> int:
        return 9

    @node
    def fail_step() -> int:
        raise ValueError("flow error")

    log_plugin = LoggingPlugin(logger_name="streamlet.test", level=logging.INFO)
    eng = Engine(
        observers=[_BrokenObserver(), _AsyncObserver(), _NoOpObserver()],
        plugins=[log_plugin],
    )

    with caplog.at_level(logging.INFO, logger="streamlet.test"):
        assert await eng.arun(ok_step) == 9
        with pytest.raises(ValueError, match="flow error"):
            await eng.arun(fail_step)

    assert "start" in seen_async
    assert "done:ok_step" in seen_async
    assert "end:ok" in seen_async
    assert "end:ValueError" in seen_async
    assert any("Flow started" in r.message for r in caplog.records)
    assert any("Flow completed" in r.message for r in caplog.records)
    assert any("Flow failed" in r.message for r in caplog.records)
    # LoggingPlugin keeps no mutable engine state reference
    assert not hasattr(log_plugin, "_engine")

    # Double-cancel safety: CancelledError in first on_flow_end still runs sibling hooks
    end_calls: list[str] = []

    class _CancelOnEnd:
        def on_flow_start(self, run_id: str, graph: FlowGraph) -> None:
            del run_id, graph

        def on_task_event(self, event: TaskEvent) -> None:
            del event

        def on_flow_end(
            self, run_id: str, graph: FlowGraph, error: BaseException | None = None
        ) -> None:
            del run_id, graph, error
            end_calls.append("first")
            raise asyncio.CancelledError("cancel during end")

    class _AfterCancelEnd:
        def on_flow_start(self, run_id: str, graph: FlowGraph) -> None:
            del run_id, graph

        def on_task_event(self, event: TaskEvent) -> None:
            del event

        def on_flow_end(
            self, run_id: str, graph: FlowGraph, error: BaseException | None = None
        ) -> None:
            del run_id, graph, error
            end_calls.append("second")

    cancel_eng = Engine(observers=[_CancelOnEnd(), _AfterCancelEnd()])
    with pytest.raises(asyncio.CancelledError, match="cancel during end"):
        await cancel_eng.arun(ok_step)
    assert end_calls == ["first", "second"]

    class _CancelOnStart:
        def on_flow_start(self, run_id: str, graph: FlowGraph) -> None:
            del run_id, graph
            raise asyncio.CancelledError("cancel at start")

        def on_task_event(self, event: TaskEvent) -> None:
            del event

        def on_flow_end(
            self, run_id: str, graph: FlowGraph, error: BaseException | None = None
        ) -> None:
            del run_id, graph, error

    with pytest.raises(asyncio.CancelledError, match="cancel at start"):
        await Engine(observers=[_CancelOnStart()]).arun(ok_step)


def test_streamlet_plugin_multi_engine_isolation_and_failure_guard() -> None:
    class _CounterPlugin:
        def init_engine(self, engine: Engine) -> None:
            engine.extensions["counter"] = engine.extensions.get("counter", 0) + 1
            engine.add_worker(EchoWorker(worker_tags=frozenset({"ext"})))

    class _FailingPlugin:
        def init_engine(self, engine: Engine) -> None:
            del engine
            raise RuntimeError("init failed")

    shared: StreamletPlugin = _CounterPlugin()
    e1 = Engine(plugins=[shared])
    e2 = Engine(plugins=[shared])
    assert e1.extensions["counter"] == 1
    assert e2.extensions["counter"] == 1
    assert len(e1.plugins) == 1
    assert len(e2.plugins) == 1

    with pytest.raises(RuntimeError, match="init failed"):
        e1.register_plugin(_FailingPlugin())
    assert len(e1.plugins) == 1


def test_render_mermaid_shapes_edges_escaping_dedup_and_malformed_parent() -> None:
    graph = FlowGraph(
        name="demo",
        entry_id="s1",
        output_ids=("n2",),
        nodes=(
            GraphNode(
                id="s1", name='outer "quoted"\nline|pipe', kind="scope", try_mode=True
            ),
            GraphNode(
                id="n1",
                name="sub",
                kind="subflow",
                tags=frozenset({"gpu"}),
                parent_id="s1",
            ),
            GraphNode(
                id="n2", name="leaf", kind="task", parent_id="n2"
            ),  # self-cycle parent
        ),
        edges=(
            GraphEdge(source="n1", target="n2", kind="next"),
            GraphEdge(source="n1", target="n2", kind="next"),  # duplicate deduped
            GraphEdge(source="n1", target="n2", kind="route", label=""),
            GraphEdge(source="n1", target="n2", kind="route", label='a|b"c'),
            GraphEdge(source="n1", target="n2", kind="default"),
            GraphEdge(source="n1", target="n2", kind="loop"),
            GraphEdge(source="n1", target="n2", kind="fallback"),
            GraphEdge(source="n1", target="n2", kind="depends"),
        ),
    )
    rendered = render_mermaid(graph)
    assert "flowchart TD" in rendered
    assert "subgraph s1[\"outer 'quoted' line#124;pipe [try]\"]" in rendered
    assert 'n1[["sub [@gpu]"]]' in rendered
    assert 'n2["leaf"]' in rendered
    assert rendered.count("n1 --> n2") == 1  # next + empty-label route deduped
    assert 'n1 -->|"a#124;b\'c"| n2' in rendered
    assert 'n1 -->|"default"| n2' in rendered
    assert 'n1 -.->|"loop"| n2' in rendered
    assert 'n1 -.->|"fallback"| n2' in rendered
    assert 'n1 -.->|"depends"| n2' in rendered


async def test_middleware_tag_rewrite_and_cache_short_circuit_under_strict_tags() -> (
    None
):
    gpu_worker = EchoWorker(worker_tags=frozenset({"gpu"}), prefix="gpu")
    default_worker = EchoWorker(worker_tags=frozenset(), prefix="default")

    class _RewriteTagMW:
        async def __call__(
            self,
            call_next: Any,
            task: TaskSpec,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            ctx: TaskContext,
        ) -> Any:
            return await call_next(
                replace(task, tags=frozenset({"gpu"})), args, kwargs, ctx
            )

    @node
    def compute(x: int) -> str:
        return f"val={x}"

    eng_rewrite = Engine(
        workers=[gpu_worker],
        default_worker=default_worker,
        middlewares=[_RewriteTagMW()],
        strict_tags=True,
    )
    assert await eng_rewrite.arun(compute, 7) == "gpu:val=7"
    assert len(gpu_worker.calls) == 1
    assert default_worker.calls == []

    # Cache short-circuit middleware skips call_next under strict_tags=True
    class _CacheMW:
        async def __call__(
            self,
            call_next: Any,
            task: TaskSpec,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            ctx: TaskContext,
        ) -> Any:
            del call_next, args, kwargs, ctx
            return f"cached:{task.name}"

    @node(tags="unmatched_gpu")
    def expensive() -> str:
        raise AssertionError("should have short-circuited")

    eng_cache = Engine(middlewares=[_CacheMW()], strict_tags=True)
    assert await eng_cache.arun(expensive) == "cached:expensive"


async def test_map_store_put_preserves_output_type_hint() -> None:
    store = StrictKeyedStore(wrap_ref=False)

    @node
    def emit_nums() -> list[int]:
        return [1, 2, 3]

    @node
    def double_num(x: int) -> int:
        return x * 2

    assert await Engine(store=store).arun(emit_nums >> [double_num, ...]) == [2, 4, 6]
    assert store.put_hints[-1] == list[int]


async def test_use_defaults_false_skips_node_retry_and_timeout() -> None:
    attempts = 0

    @node(retry=RetryPolicy(max_attempts=3, initial_delay=0.0))
    def fail_once() -> int:
        nonlocal attempts
        attempts += 1
        raise ValueError("no-retry")

    with pytest.raises(ValueError, match="no-retry"):
        await Engine(use_defaults=False).arun(fail_once)
    assert attempts == 1

    # Timeout skipped under use_defaults=False while active under use_defaults=True
    started = asyncio.Event()
    gate = asyncio.Event()

    @node(timeout=1e-9)
    async def gated_task() -> int:
        started.set()
        await gate.wait()
        return 42

    async def _yield_turns(turns: int = 4) -> None:
        ev_loop = asyncio.get_running_loop()
        for _ in range(turns):
            fut: asyncio.Future[None] = ev_loop.create_future()
            ev_loop.call_soon(fut.set_result, None)
            await fut

    t_default = asyncio.create_task(Engine(use_defaults=True).arun(gated_task))
    await started.wait()
    await _yield_turns()
    gate.set()
    with pytest.raises(NodeTimeoutError):
        await t_default

    started = asyncio.Event()
    gate = asyncio.Event()
    t_no_defaults = asyncio.create_task(Engine(use_defaults=False).arun(gated_task))
    await started.wait()
    await _yield_turns()
    gate.set()
    assert await t_no_defaults == 42


def test_aggregate_elem_hint_edge_cases() -> None:
    # Unparameterized list/tuple fall back cleanly to Any.
    ref = ArtifactRef(uri="ext://e/1")
    store = TrackingStore(wrap_ref=False)
    store.external[ref.uri] = "resolved"

    @node
    def emit_ref() -> ArtifactRef:
        return ref

    @node
    def bare_list(items: list) -> list[Any]:  # type: ignore[type-arg]
        return items

    @node
    def bare_tuple(items: tuple) -> tuple[Any, ...]:  # type: ignore[type-arg]
        return items

    eng = Engine(store=store)
    assert eng.run([emit_ref, emit_ref] >> bare_list) == ["resolved", "resolved"]
    assert eng.run([emit_ref, emit_ref] >> bare_tuple) == ("resolved", "resolved")
    assert len(store.gets) == 4


def test_artifact_ref_optional_union_and_parallel_to_map_zero_copy() -> None:
    r1 = ArtifactRef(uri="ext://1", metadata={"idx": 1})
    r2 = ArtifactRef(uri="ext://2", metadata={"idx": 2})
    st = TrackingStore(wrap_ref=False)
    st.external[r1.uri] = {"raw": "payload-1"}
    st.external[r2.uri] = {"raw": "payload-2"}

    @node
    def seed_ok() -> None:
        return None

    @node
    def p1() -> ArtifactRef:
        return r1

    @node
    def p2() -> ArtifactRef:
        return r2

    @node
    def take_pep604_opt_ref(r: ArtifactRef | None = None) -> str:
        assert r is r1
        return r.uri

    opt_ref = Optional.__getitem__(ArtifactRef)  # Genuine typing._UnionGenericAlias

    def _take_typing_opt_ref(r=None) -> str:  # type: ignore[no-untyped-def]
        assert r is r1
        return r.uri  # type: ignore[no-any-return]

    _take_typing_opt_ref.__annotations__["r"] = opt_ref
    take_typing_opt_ref = node(_take_typing_opt_ref)

    @node
    def take_list_pep604_opt_ref(rs: list[ArtifactRef | None]) -> list[str]:
        assert rs[0] is r1 and rs[1] is r2
        return [r.uri for r in rs if r is not None]

    def _take_list_typing_opt_ref(rs) -> list[str]:  # type: ignore[no-untyped-def]
        assert rs[0] is r1 and rs[1] is r2
        return [r.uri for r in rs]

    _take_list_typing_opt_ref.__annotations__["rs"] = list[opt_ref]  # type: ignore[valid-type]
    take_list_typing_opt_ref = node(_take_list_typing_opt_ref)

    @node
    def take_opt_list_ref(rs: list[ArtifactRef] | None) -> int:
        assert rs is not None and rs[0] is r1 and rs[1] is r2
        return len(rs)

    @node
    def take_opt_tuple_ref(rs: tuple[ArtifactRef, ...] | None) -> int:
        assert rs is not None and rs[0] is r1 and rs[1] is r2
        return len(rs)

    @node
    def take_ref_only(r: ArtifactRef) -> str:
        assert isinstance(r, ArtifactRef)
        return r.uri

    eng = Engine(store=st)
    assert eng.run(p1 >> take_pep604_opt_ref) == "ext://1"
    assert eng.run(p1 >> take_typing_opt_ref) == "ext://1"
    assert eng.run(take_pep604_opt_ref, r=r1) == "ext://1"
    assert eng.run(take_typing_opt_ref, r=r1) == "ext://1"
    assert eng.run((seed_ok >> [p1, p2]) >> take_list_pep604_opt_ref) == [
        "ext://1",
        "ext://2",
    ]
    assert eng.run((seed_ok >> [p1, p2]) >> take_list_typing_opt_ref) == [
        "ext://1",
        "ext://2",
    ]
    assert eng.run((seed_ok >> [p1, p2]) >> take_opt_list_ref) == 2
    assert eng.run((seed_ok >> [p1, p2]) >> take_opt_tuple_ref) == 2
    assert eng.run((seed_ok >> [p1, p2]) >> [take_ref_only, ...]) == [
        "ext://1",
        "ext://2",
    ]
    assert st.gets == []

    # Ambiguous unions still dereference external payloads
    @node
    def take_ref_or_dict(val: ArtifactRef | dict[str, str]) -> Any:
        return val

    @node
    def take_list_ref_or_dicts(val: list[ArtifactRef] | list[dict[str, Any]]) -> Any:
        return val

    assert eng.run(p1 >> take_ref_or_dict) == {"raw": "payload-1"}
    assert len(st.gets) == 1
    assert st.gets[0][0] is r1
    assert eng.run((seed_ok >> [p1, p2]) >> take_list_ref_or_dicts) == [
        {"raw": "payload-1"},
        {"raw": "payload-2"},
    ]
    assert len(st.gets) == 3

    # Parallel-to-map with dict -> BaseModel and untyped payloads remains intact
    class _Item(BaseModel):
        n: int

    @node
    def emit_d1() -> dict[str, int]:
        return {"n": 1}

    @node
    def emit_d2() -> dict[str, int]:
        return {"n": 2}

    @node
    def take_item(item: _Item) -> int:
        return item.n * 10

    @node
    def take_untyped(x):  # type: ignore[no-untyped-def]
        return x

    assert eng.run((seed_ok >> [emit_d1, emit_d2]) >> [take_item, ...]) == [10, 20]
    assert eng.run((seed_ok >> [emit_d1, emit_d2]) >> [take_untyped, ...]) == [
        {"n": 1},
        {"n": 2},
    ]
