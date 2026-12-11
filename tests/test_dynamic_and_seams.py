"""Tests for dynamic assembly (.map, loops, Flow[OutT]) and plugin/reserved seams."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from enum import Enum
from typing import Any

import pytest
from pydantic import BaseModel

from streamlet import (
    Artifact,
    ArtifactStore,
    Engine,
    ExecutionContext,
    Flow,
    FlowPlugin,
    GraphSpec,
    LocalRunner,
    MaxStepsExceededException,
    NodeSpec,
    PortSpec,
    RefArtifact,
    Result,
    RetryConfig,
    Runner,
    StreamArtifact,
    TaskEvent,
    TaskStatus,
    ValidationOutputException,
    ValueArtifact,
    WiringError,
    node,
)
from streamlet.ir import ParallelVertex
from tests.conftest import add_ten, double


class TaskInput(BaseModel):
    mode: str
    value: int


class Answer(BaseModel):
    summary: str
    score: int


class BonusPolicy(BaseModel):
    bonus: int


class SeedValue(BaseModel):
    value: int


async def test_map_zero_items_n_items_broadcast_isolation_and_try() -> None:
    @node
    def make_items(count: int) -> list[int]:
        return list(range(count))

    @node
    async def scale_item(item: int, factor: int, shared: dict[str, int]) -> int:
        shared["dirty"] = item
        await asyncio.sleep(0.01)
        return item * factor + shared["base"]

    @node
    def two_ints(a: int, b: int) -> int:
        return a + b

    # 0 items
    zero_flow = make_items >> scale_item.bind(factor=2, shared={"base": 1}).map(
        over="item"
    )
    assert await zero_flow.arun(0) == []

    # N items with multi-param outer hoisted/bound broadcast + isolated mutable dict
    n_flow = make_items >> scale_item.map(over="item")
    result = await n_flow.arun(count=4, factor=10, shared={"base": 5})
    assert result == [5, 15, 25, 35]

    # .try_().map() isolates individual item errors
    @node
    def inverse(x: int) -> float:
        return 10.0 / x

    safe_map = make_items >> inverse.try_().map()
    results = await safe_map.arun(3)
    assert len(results) == 3
    assert results[0].ok is False
    assert isinstance(results[0].error, ZeroDivisionError)
    assert results[1].unwrap() == 10.0
    assert results[2].unwrap() == 5.0

    # .map().try_() wraps whole list failure into Result
    whole_try_map = make_items >> inverse.map().try_()
    whole_res = await whole_try_map.arun(3)
    assert isinstance(whole_res, Result)
    assert whole_res.ok is False
    assert isinstance(whole_res.error, ZeroDivisionError)

    # Flow.map() maps multi-step subflow concurrently
    subflow_map = make_items >> (double >> add_ten).map()
    assert await subflow_map.arun(3) == [10, 12, 14]

    # Wiring errors on .map()
    @node
    def emit_int() -> int:
        return 5

    with pytest.raises(WiringError, match="requires an upstream Sequence"):
        _ = emit_int >> scale_item.map(over="item")

    with pytest.raises(WiringError, match="specify `over='param_name'`"):
        _ = make_items >> two_ints.map()

    with pytest.raises(WiringError, match="not found or already bound"):
        _ = make_items >> scale_item.map(over="nonexistent")


def test_programmatic_loop_assembly_and_runtime_dynamic_subflow() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    # Programmatic assembly
    steps = [inc, double, add_ten, inc]
    flow: Any = steps[0]
    for step in steps[1:]:
        flow = flow >> step
    assert flow(3) == 19  # ((3 + 1) * 2) + 10 + 1

    # Runtime dynamic sub-flow (`-> Flow[Answer]`) inheriting outer Domain scope
    @node
    def load_policy(bonus: int) -> BonusPolicy:
        return BonusPolicy(bonus=bonus)

    @node
    def fast_calc(seed: SeedValue, policy: BonusPolicy) -> Answer:
        return Answer(summary="fast", score=seed.value + policy.bonus)

    @node
    def deep_calc(seed: SeedValue, policy: BonusPolicy) -> Answer:
        return Answer(summary="deep", score=seed.value * 2 + policy.bonus)

    @node
    def plan(task: TaskInput) -> Flow[Answer]:
        @node
        def seed_fn() -> SeedValue:
            return SeedValue(value=task.value)

        if task.mode == "deep":
            return seed_fn >> deep_calc
        return seed_fn >> fast_calc

    @node
    def format_answer(answer: Answer) -> str:
        return f"{answer.summary}:{answer.score}"

    sub_flow = load_policy >> plan
    pipeline = sub_flow >> format_answer
    assert '[["plan"]]' in pipeline.to_mermaid()
    assert pipeline(bonus=5, task=TaskInput(mode="fast", value=10)) == "fast:15"
    assert pipeline(bonus=5, task=TaskInput(mode="deep", value=10)) == "deep:25"

    # Dynamic subflow missing required parameter raises WiringError
    @node
    def needs_missing(x: int) -> Answer:
        return Answer(summary="x", score=x)

    @node
    def plan_missing() -> Flow[Answer]:
        return needs_missing._to_flow()

    with pytest.raises(WiringError, match="Missing parameter 'x'"):
        (plan_missing >> format_answer)()

    # Dynamic subflow returning invalid output type raises ValidationOutputException
    @node
    def bad_plan() -> Flow[Answer]:
        return "not_a_flow"  # type: ignore[return-value]

    @node
    def wrong_typed_subflow() -> Flow[Answer]:
        return node(lambda: "wrong", name="wrong")._to_flow()

    with pytest.raises(ValidationOutputException, match="must return a Flow"):
        (bad_plan >> format_answer)()

    with pytest.raises(
        ValidationOutputException, match="Dynamic subflow output validation failed"
    ):
        (wrong_typed_subflow >> format_answer)()

    # Safe subflow .try_() via Engine isolates SubflowVertex failure
    safe_subflow = bad_plan._to_flow().try_()
    res = safe_subflow.run()
    assert isinstance(res, Result)
    assert res.ok is False
    assert isinstance(res.error, ValidationOutputException)

    # Dynamic subflow inherits named artifacts and parameter defaults
    @node
    def named_val() -> int:
        return 7

    @node
    def sub_use(named_val: int, opt: int = 3) -> Answer:
        return Answer(summary="named", score=named_val + opt)

    @node
    def plan_named() -> Flow[Answer]:
        return sub_use._to_flow()

    assert (named_val >> plan_named >> format_answer)() == "named:10"

    # Safe subflow .try_() success path
    ok_sub = (load_policy >> plan.try_()).run(
        bonus=3, task=TaskInput(mode="fast", value=7)
    )
    assert isinstance(ok_sub, Result)
    assert ok_sub.unwrap() == Answer(summary="fast", score=10)


class JsonRefArtifactStore:
    """JSON-serializing ArtifactStore returning RefArtifact(uri='mem://...')."""

    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    async def put(
        self,
        value: Any,
        port: PortSpec,
        *,
        run_id: str,
        key: str,
    ) -> Artifact[Any]:
        if isinstance(value, RefArtifact):
            return value
        if port.adapter is not None:
            raw = port.adapter.dump_json(value)
        else:
            raw = json.dumps(value).encode("utf-8")
        uri = f"mem://{run_id}/{key}"
        self.blobs[uri] = raw
        return RefArtifact(uri=uri, metadata={"bytes": len(raw)})

    async def get(self, artifact: Artifact[Any], port: PortSpec) -> Any:
        if not isinstance(artifact, RefArtifact):
            raise TypeError(f"Expected RefArtifact, got {type(artifact).__name__}")
        raw = self.blobs[artifact.uri]
        if port.adapter is not None:
            return port.adapter.validate_json(raw)
        return json.loads(raw.decode("utf-8"))


class GpuTagRunner:
    """Custom Runner handling multi-tag capability tasks via ArtifactStore."""

    def __init__(self, *, tags: frozenset[str] = frozenset({"gpu", "cuda12"})) -> None:
        self.tags = tags
        self.executed: list[tuple[str, str, frozenset[str]]] = []

    async def execute(
        self,
        spec: NodeSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        context: ExecutionContext,
    ) -> Artifact[Any]:
        self.executed.append((spec.name, context.vertex_id, spec.tags))
        result = spec.fn(*args, **kwargs)
        return await context.artifact_store.put(
            result,
            spec.output,
            run_id=context.run_id,
            key=f"{context.vertex_id}:gpu",
        )


async def test_plugin_seam_tagged_runner_and_serializing_artifact_store() -> None:
    store = JsonRefArtifactStore()
    gpu_runner = GpuTagRunner(tags=frozenset({"gpu", "cuda12", "linux"}))
    assert isinstance(store, ArtifactStore)
    assert isinstance(gpu_runner, Runner)

    @node
    def local_prep(text: str) -> TaskInput:
        return TaskInput(mode="gpu", value=len(text))

    @node(tags={"gpu", "cuda12"})
    def gpu_score(task: TaskInput) -> Answer:
        return Answer(summary=f"gpu:{task.mode}", score=task.value * 10)

    @node
    def local_side(task: TaskInput) -> str:
        return f"len={task.value}"

    @node
    def local_join(answer: Answer, local_side: str) -> str:
        return f"{answer.summary}|{answer.score}|{local_side}"

    workflow = local_prep >> [gpu_score, local_side] >> local_join
    engine = Engine(runners=[gpu_runner], artifact_store=store)
    output = await engine.arun(workflow, "hello")

    assert output == "gpu:gpu|50|len=5"
    assert len(gpu_runner.executed) == 1
    assert gpu_runner.executed[0][0] == "gpu_score"
    assert gpu_runner.executed[0][2] == frozenset({"gpu", "cuda12"})
    assert any(uri.endswith(":gpu") for uri in store.blobs)
    assert any("input:text" in uri for uri in store.blobs)

    # strict_tags=True rejects unregistered capabilities
    strict_engine = Engine(strict_tags=True)
    with pytest.raises(WiringError, match="No runner matches required tags"):
        await strict_engine.arun(gpu_score._to_flow(), TaskInput(mode="gpu", value=1))

    # strict_tags=False falls back to default_runner
    fallback = await Engine(strict_tags=False).arun(
        gpu_score._to_flow(), TaskInput(mode="gpu", value=2)
    )
    assert fallback == Answer(summary="gpu:gpu", score=20)


class LedgerPlugin:
    """FlowPlugin capturing lifecycle calls and task state transitions."""

    def __init__(self) -> None:
        self.starts: list[str] = []
        self.events: list[TaskEvent] = []
        self.ends: list[tuple[str, Exception | None]] = []

    def on_flow_start(self, graph: GraphSpec, run_id: str) -> None:
        del graph
        self.starts.append(run_id)

    def on_task_event(self, event: TaskEvent) -> None:
        self.events.append(event)

    def on_flow_end(
        self,
        graph: GraphSpec,
        run_id: str,
        error: Exception | None = None,
    ) -> None:
        del graph
        self.ends.append((run_id, error))


async def test_plugin_seam_flow_plugin_task_state_ledger() -> None:
    attempts = 0
    started = asyncio.Event()

    @node(retry=RetryConfig(retry_count=2, retry_delay=0.0))
    async def flaky_route(mode: str) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient")
        return mode

    @node
    async def branch_ok() -> str:
        return "taken"

    @node
    async def branch_skipped() -> str:
        return "untaken"

    # 1. Retry + conditional SKIPPED ledger
    ledger1 = LedgerPlugin()
    assert isinstance(ledger1, FlowPlugin)
    flow1 = flaky_route >> {"ok": branch_ok, ...: branch_skipped}
    res1 = await Engine(plugins=[ledger1]).arun(flow1, "ok")
    assert res1 == "taken"

    flaky_statuses = [
        (e.status, e.attempt) for e in ledger1.events if e.node_name == "flaky_route"
    ]
    assert flaky_statuses == [
        (TaskStatus.QUEUED, 1),
        (TaskStatus.RUNNING, 1),
        (TaskStatus.RETRYING, 2),
        (TaskStatus.COMPLETED, 1),
    ]
    skipped_names = [
        e.node_name for e in ledger1.events if e.status == TaskStatus.SKIPPED
    ]
    assert skipped_names == ["branch_skipped"]
    assert len(ledger1.starts) == 1
    assert ledger1.ends[0][1] is None

    # 2. Parallel failure + sibling CANCELLED ledger
    @node
    async def fail_fast() -> int:
        await started.wait()
        raise ValueError("parallel crash")

    @node
    async def slow_sibling() -> int:
        started.set()
        await asyncio.sleep(5.0)
        return 1

    ledger2 = LedgerPlugin()
    fail_flow = double >> [fail_fast, slow_sibling]
    with pytest.raises(ValueError, match="parallel crash"):
        await Engine(plugins=[ledger2]).arun(fail_flow, 1)

    statuses_by_node = {
        e.node_name: [ev.status for ev in ledger2.events if ev.node_name == e.node_name]
        for e in ledger2.events
    }
    assert TaskStatus.FAILED in statuses_by_node["fail_fast"]
    assert TaskStatus.CANCELLED in statuses_by_node["slow_sibling"]
    assert isinstance(ledger2.ends[0][1], ValueError)


def test_reserved_cyclic_back_edge_seam_and_max_steps() -> None:
    @node
    def step_a(x: int) -> int:
        return x + 1

    @node
    def step_b(val: int) -> int:
        return val * 2

    base = step_a >> step_b
    exit_id = base.graph.output_vertex_ids[0]
    entry_id = base.graph.entry_id

    cyclic = base.graph.with_back_edge(
        exit_id,
        entry_id,
        when=lambda val: val < 10,
        max_jumps=10,
    )
    assert "back max 10" in cyclic.to_mermaid()

    # iter 1: (0+1)*2 = 2 (<10 -> jump); iter 2: (2+1)*2 = 6 (<10 -> jump);
    # iter 3: (6+1)*2 = 14 (>=10 -> exit)
    assert Engine().run(cyclic, 0) == 14
    assert Flow.from_graph(cyclic)(0) == 14

    # Exceeding Engine.max_steps raises MaxStepsExceededException
    infinite_like = base.graph.with_back_edge(
        exit_id, entry_id, when=lambda _: True, max_jumps=100
    )
    with pytest.raises(MaxStepsExceededException) as step_err:
        Engine(max_steps=5).run(infinite_like, 0)
    assert step_err.value.max_steps == 5

    # Exceeding BackEdgeTransition.max_jumps raises MaxStepsExceededException
    tight_jumps = base.graph.with_back_edge(
        exit_id, entry_id, when=lambda _: True, max_jumps=2
    )
    with pytest.raises(MaxStepsExceededException) as jump_err:
        Engine(max_steps=100).run(tight_jumps, 0)
    assert jump_err.value.max_steps == 2

    with pytest.raises(WiringError, match="does not exist"):
        base.graph.with_back_edge("missing", entry_id)
    with pytest.raises(WiringError, match="does not exist"):
        base.graph.with_back_edge(exit_id, "missing")
    with pytest.raises(ValueError, match="max_jumps must be >= 1"):
        base.graph.with_back_edge(exit_id, entry_id, max_jumps=0)
    with pytest.raises(TypeError, match="max_jumps must be an int"):
        base.graph.with_back_edge(exit_id, entry_id, max_jumps=True)


class StreamRunner:
    """Custom ~15-line Runner plugin executing async_stream nodes."""

    def __init__(self) -> None:
        self._fallback = LocalRunner()

    async def execute(
        self,
        spec: NodeSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        context: ExecutionContext,
    ) -> Artifact[Any]:
        if spec.kind == "async_stream":
            return StreamArtifact(stream=spec.fn(*args, **kwargs))
        return await self._fallback.execute(spec, args, kwargs, context)


async def test_reserved_streaming_seam_with_custom_stream_runner() -> None:
    @node
    async def stream_tokens(prompt: str) -> AsyncIterator[str]:
        for word in prompt.split():
            yield word.upper()

    @node
    async def collect_tokens(tokens: AsyncIterator[str]) -> list[str]:
        return [tok async for tok in tokens]

    @node
    def sync_stream(n: int) -> Iterator[int]:
        yield from range(n)

    assert stream_tokens.spec.kind == "async_stream"
    assert stream_tokens.spec.output.is_stream is True
    assert sync_stream.spec.kind == "sync_stream"
    assert sync_stream.spec.output.is_stream is True

    # Default LocalRunner rejects streaming nodes with NotImplementedError
    with pytest.raises(NotImplementedError, match="does not execute streaming node"):
        await stream_tokens.arun("hello world")

    with pytest.raises(NotImplementedError, match="does not execute streaming node"):
        await sync_stream.arun(3)

    # Custom StreamRunner produces StreamArtifact consumed seamlessly by Engine
    engine = Engine(default_runner=StreamRunner())
    raw_stream = await engine.arun(stream_tokens._to_flow(), "hello streamlet")
    assert [chunk async for chunk in raw_stream] == ["HELLO", "STREAMLET"]

    # End-to-end streaming node piped into downstream async collector
    collected = await engine.arun(stream_tokens >> collect_tokens, "a b c")
    assert collected == ["A", "B", "C"]


async def test_map_positional_only_deferred_error_and_engine_guards() -> None:
    @node
    def pos_scale(item: int, /, factor: int) -> int:
        return item * factor

    @node
    def make_seq() -> list[int]:
        return [1, 2, 3]

    @node
    def emit_tag() -> str:
        return "tag"

    @node
    def two_ints(a: int, b: int) -> int:
        return a + b

    # Positional-only mapped parameter + bound broadcast parameter
    mapped = (make_seq >> pos_scale.map(over="item")).bind(factor=10)
    assert await mapped.arun() == [10, 20, 30]

    # MapVertex.try_() success path
    safe_map = make_seq >> pos_scale.bind(factor=2).map().try_()
    res = await safe_map.arun()
    assert isinstance(res, Result)
    assert res.unwrap() == [2, 4, 6]

    # Standalone ambiguous .map() defers error until execution
    deferred = two_ints.map()
    with pytest.raises(WiringError, match="specify `over='param_name'`"):
        await deferred.arun([1, 2], b=3)

    # Map with outer named producer broadcast
    @node
    def join_tag(item: int, emit_tag: str) -> str:
        return f"{emit_tag}:{item}"

    assert await (emit_tag >> make_seq >> join_tag.map(over="item")).arun() == [
        "tag:1",
        "tag:2",
        "tag:3",
    ]

    # InMemoryArtifactStore & Engine parameter validation
    from streamlet import InMemoryArtifactStore, ValueArtifact
    from streamlet.ir import build_port_spec

    store = InMemoryArtifactStore()
    port = build_port_spec("x", int)
    ref = RefArtifact(uri="mem://missing")
    assert await store.put(ref, port, run_id="r", key="k") is ref
    with pytest.raises(TypeError, match="cannot resolve RefArtifact"):
        await store.get(ref, port)
    assert await store.get(ValueArtifact(value=7), port) == 7

    with pytest.raises(ValueError, match="max_steps must be >= 1"):
        Engine(max_steps=0)
    with pytest.raises(TypeError, match="max_steps must be an int"):
        Engine(max_steps=True)


async def test_async_flow_plugin_with_sync_timeout_retry_and_skipped_parallel() -> None:
    events: list[TaskEvent] = []
    lifecycle: list[str] = []

    class AsyncPlugin:
        async def on_flow_start(self, graph: GraphSpec, run_id: str) -> None:
            del graph, run_id
            lifecycle.append("start")

        async def on_task_event(self, event: TaskEvent) -> None:
            events.append(event)

        async def on_flow_end(
            self,
            graph: GraphSpec,
            run_id: str,
            error: Exception | None = None,
        ) -> None:
            del graph, run_id, error
            lifecycle.append("end")

    calls = 0

    @node(retry=RetryConfig(retry_count=2, retry_delay=0.001), timeout=0.5)
    def flaky_sync_route(mode: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("retry me")
        return mode

    @node
    async def taken() -> str:
        return "done"

    @node
    async def skip_a() -> str:
        return "a"

    @node
    async def skip_b() -> str:
        return "b"

    flow = flaky_sync_route >> {"go": taken, ...: [skip_a, skip_b]}
    assert await Engine(plugins=[AsyncPlugin()]).arun(flow, "go") == "done"
    await asyncio.sleep(0.01)

    assert lifecycle == ["start", "end"]
    assert any(e.status == TaskStatus.RETRYING for e in events)
    skipped = {e.node_name for e in events if e.status == TaskStatus.SKIPPED}
    assert {"skip_a", "skip_b"}.issubset(skipped)


async def test_additional_seam_and_ir_coverage() -> None:
    # 1. Second positional-only parameter mapped with over=
    @node
    def scaled_item(scale: int, item: int, /) -> int:
        return scale * item

    @node
    def items_seq() -> list[int]:
        return [2, 3, 4]

    mapped_pos2 = (items_seq >> scaled_item.map(over="item")).bind(scale=5)
    assert "map:scaled_item" in mapped_pos2.to_mermaid()
    assert await mapped_pos2.arun() == [10, 15, 20]

    # 2. InMemoryArtifactStore stream port wrapping & retrieval
    from streamlet import InMemoryArtifactStore
    from streamlet.ir import build_port_spec

    store = InMemoryArtifactStore()
    stream_port = build_port_spec("toks", AsyncIterator[str])

    async def _gen() -> AsyncIterator[str]:
        yield "ok"

    art = await store.put(_gen(), stream_port, run_id="r", key="s")
    assert isinstance(art, StreamArtifact)
    got = await store.get(art, stream_port)
    assert [x async for x in got] == ["ok"]

    # 3. Single-vertex ParallelVertex try_() & BackEdge cloning
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def txt(x: int) -> str:
        return str(x)

    par_flow = [inc, txt] >> double
    assert "parallel" in par_flow.to_mermaid()

    pair = inc >> double
    cyclic = pair.graph.with_back_edge(
        pair.graph.output_vertex_ids[0],
        pair.graph.entry_id,
        when=lambda v: v < 5,
    )
    cloned_cyclic = Flow.from_graph(cyclic) >> txt
    assert "back max" in cloned_cyclic.to_mermaid()
    assert await cloned_cyclic.arun(0) == "6"


async def test_subflow_cancellation_and_async_or_node_back_edge_predicates() -> None:
    started = asyncio.Event()
    subflow_cancelled = asyncio.Event()

    @node
    async def slow_inner() -> int:
        started.set()
        try:
            await asyncio.sleep(5.0)
            return 1
        except asyncio.CancelledError:
            subflow_cancelled.set()
            raise

    @node
    async def slow_plan() -> Flow[int]:
        return slow_inner._to_flow()

    @node
    async def fast_crash() -> int:
        await started.wait()
        raise RuntimeError("abort parallel")

    events: list[TaskEvent] = []

    class EventCatcher:
        def on_flow_start(self, graph: GraphSpec, run_id: str) -> None:
            del graph, run_id

        def on_task_event(self, event: TaskEvent) -> None:
            events.append(event)

        def on_flow_end(
            self,
            graph: GraphSpec,
            run_id: str,
            error: Exception | None = None,
        ) -> None:
            del graph, run_id, error

    with pytest.raises(RuntimeError, match="abort parallel"):
        await Engine(plugins=[EventCatcher()]).arun(
            double >> [slow_plan, fast_crash], 1
        )
    assert subflow_cancelled.is_set()
    assert any(
        e.node_name == "slow_plan" and e.status == TaskStatus.CANCELLED for e in events
    )

    # BackEdgeTransition with async predicate and Node predicate
    @node
    def bump(x: int) -> int:
        return x + 1

    @node
    async def keep_going_node(v: int) -> bool:
        return v < 3

    async def keep_going_coro(v: int) -> bool:
        return v < 4

    g1 = bump._to_flow().graph
    c1 = g1.with_back_edge(g1.entry_id, g1.entry_id, when=keep_going_node)
    assert await Engine().arun(c1, 0) == 3

    c2 = g1.with_back_edge(g1.entry_id, g1.entry_id, when=keep_going_coro)
    assert await Engine().arun(c2, 0) == 4


async def test_multi_tag_worker_capability_matching_and_specificity() -> None:
    class TagWorker:
        def __init__(
            self, worker_name: str, tags: frozenset[str] | None = None
        ) -> None:
            self.worker_name = worker_name
            if tags is not None:
                self.tags = tags

        async def execute(
            self,
            spec: NodeSpec,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            context: ExecutionContext,
        ) -> Artifact[Any]:
            del context
            out = spec.fn(*args, **kwargs)
            return ValueArtifact(value=f"{self.worker_name}:{out}")

    @node(tags={"gpu", "cuda12"})
    def gpu_task(x: int) -> str:
        return str(x)

    @node(tags={"gpu", "cuda12", "h100"})
    def h100_task(x: int) -> str:
        return str(x)

    @node(tags={"gpu", "fp8"})
    def fp8_task(x: int) -> str:
        return str(x)

    @node(tags="gpu")
    def any_gpu_task(x: int) -> str:
        return str(x)

    @node
    def untagged_task(x: int) -> str:
        return f"default:{x}"

    # 1. Specificity tie-breaker: 4-tag worker registered BEFORE 2-tag worker,
    #    yet {"gpu", "cuda12"} selects the more specific 2-tag worker (0 extra tags),
    #    while {"gpu", "cuda12", "h100"} selects the 4-tag worker.
    w_broad = TagWorker("broad", frozenset({"gpu", "cuda12", "h100", "nvlink"}))
    w_exact = TagWorker("exact", frozenset({"gpu", "cuda12"}))
    events: list[TaskEvent] = []

    class TagEventRecorder:
        def on_flow_start(self, graph: GraphSpec, run_id: str) -> None:
            del graph, run_id

        def on_task_event(self, event: TaskEvent) -> None:
            events.append(event)

        def on_flow_end(
            self, graph: GraphSpec, run_id: str, error: Exception | None = None
        ) -> None:
            del graph, run_id, error

    engine = Engine(
        runners=[w_broad, w_exact],
        plugins=[TagEventRecorder()],
        strict_tags=False,
    )
    assert isinstance(engine.runners, tuple)
    assert [t for t, _ in engine.runners] == [
        frozenset({"gpu", "cuda12", "h100", "nvlink"}),
        frozenset({"gpu", "cuda12"}),
    ]

    assert await engine.arun(gpu_task._to_flow(), 1) == "exact:1"
    assert await engine.arun(h100_task._to_flow(), 2) == "broad:2"
    # Partial overlap {"gpu", "fp8"} does NOT match {"gpu", "cuda12"} -> default_runner
    assert await engine.arun(fp8_task._to_flow(), 3) == "3"
    assert await engine.arun(untagged_task._to_flow(), 4) == "default:4"
    assert any(
        e.node_name == "gpu_task"
        and e.status == TaskStatus.COMPLETED
        and e.tags == frozenset({"gpu", "cuda12"})
        for e in events
    )

    # strict_tags=True raises WiringError on partial overlap
    strict_eng = Engine(runners=[w_exact], strict_tags=True)
    with pytest.raises(WiringError, match="No runner matches required tags"):
        await strict_eng.arun(fp8_task._to_flow(), 3)

    # 2. Equal specificity breaks by registration order
    w_linux = TagWorker("linux")
    w_arm = TagWorker("arm")
    tie_eng = Engine(runners=[(["gpu", "linux"], w_linux), (["gpu", "arm64"], w_arm)])
    assert await tie_eng.arun(any_gpu_task._to_flow(), 9) == "linux:9"

    # 3. Mapping runners + register_runner API & validation errors
    w_cpu = TagWorker("cpu")
    w_io = TagWorker("io", frozenset({"io", "ssd"}))
    map_eng = Engine(runners={"cpu": w_cpu, ("net", "quic"): TagWorker("net")})
    map_eng.register_runner(w_io)
    assert len(map_eng.runners) == 3
    assert await map_eng.arun(any_gpu_task.with_tags("cpu")._to_flow(), 5) == "cpu:5"
    assert await map_eng.arun(any_gpu_task.with_tags("ssd")._to_flow(), 6) == "io:6"

    with pytest.raises(ValueError, match="cannot be empty"):
        map_eng.register_runner(TagWorker("no_tags"))
    with pytest.raises(ValueError, match="cannot be empty"):
        map_eng.register_runner(TagWorker("empty"), tags=[])
    with pytest.raises(TypeError, match="Runner protocol"):
        map_eng.register_runner("not_a_runner", tags="cpu")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Sequence or Mapping"):
        Engine(runners="bad")  # type: ignore[arg-type]


async def test_opus_review_regressions_s4_s5_t1_t2_t3() -> None:
    from streamlet import NodeTimeoutException, ValidationInputException

    # S4: Flow.map() executes on active Engine (gpu worker, strict_tags, plugins)
    class RecWorker:
        def __init__(self, tags: frozenset[str]) -> None:
            self.tags = tags
            self.calls: list[tuple[str, int, tuple[Any, ...], dict[str, Any]]] = []

        async def execute(
            self,
            spec: NodeSpec,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            context: ExecutionContext,
        ) -> Artifact[Any]:
            self.calls.append((spec.name, context.attempt, args, dict(kwargs)))
            res = await asyncio.to_thread(spec.fn, *args, **kwargs)
            return ValueArtifact(value=res)

    @node(tags="gpu")
    def gpu_inc(x: int) -> int:
        return x + 1

    @node
    def dbl(x: int) -> int:
        return x * 2

    @node
    def make_inputs() -> list[int]:
        return [1, 2, 3]

    events: list[TaskEvent] = []
    ended: list[BaseException | None] = []

    class AuditPlugin:
        def on_flow_start(self, graph: GraphSpec, run_id: str) -> None:
            del graph, run_id

        def on_task_event(self, event: TaskEvent) -> None:
            events.append(event)

        def on_flow_end(
            self,
            graph: GraphSpec,
            run_id: str,
            error: BaseException | None = None,
        ) -> None:
            del graph, run_id
            ended.append(error)

    worker = RecWorker(frozenset({"gpu"}))
    mapped_subflow = make_inputs >> (gpu_inc >> dbl).map()
    eng = Engine(runners=[worker], plugins=[AuditPlugin()], strict_tags=True)
    assert await eng.arun(mapped_subflow) == [4, 6, 8]
    assert len(worker.calls) == 3
    assert any(
        e.node_name == "gpu_inc" and e.tags == frozenset({"gpu"}) for e in events
    )
    assert ended == [None]

    # S4 strict_tags=True rejects unmapped tag inside Flow.map()
    with pytest.raises(WiringError, match="No runner matches required tags"):
        await Engine(strict_tags=True).arun(mapped_subflow)

    # S5: Engine enforces validation, retry + increasing attempt, output check, timeout
    attempt_log: list[int] = []

    @node(
        tags="gpu",
        retry=RetryConfig(retry_count=2, retry_delay=0.0),
        timeout=0.5,
    )
    def custom_flaky(x: int) -> int:
        attempt_log.append(len(attempt_log) + 1)
        if len(attempt_log) < 3:
            raise RuntimeError("transient on custom worker")
        return x * 10

    s5_worker = RecWorker(frozenset({"gpu"}))
    s5_events: list[TaskEvent] = []

    class S5Plugin(AuditPlugin):
        def on_task_event(self, event: TaskEvent) -> None:
            s5_events.append(event)

    s5_eng = Engine(runners=[s5_worker], plugins=[S5Plugin()], strict_tags=True)
    assert await s5_eng.arun(custom_flaky._to_flow(), "7") == 70  # type: ignore[arg-type]
    assert [c[1] for c in s5_worker.calls] == [1, 2, 3]
    assert [c[3] for c in s5_worker.calls] == [{"x": 7}, {"x": 7}, {"x": 7}]
    assert all(type(c[3]["x"]) is int for c in s5_worker.calls)
    assert [e.status for e in s5_events] == [
        TaskStatus.QUEUED,
        TaskStatus.RUNNING,
        TaskStatus.RETRYING,
        TaskStatus.RETRYING,
        TaskStatus.COMPLETED,
    ]

    with pytest.raises(ValidationInputException):
        await s5_eng.arun(custom_flaky._to_flow(), "bad_int")  # type: ignore[arg-type]

    @node(tags="gpu")
    def bad_out() -> int:
        return "not_an_int"  # type: ignore[return-value]

    with pytest.raises(ValidationOutputException):
        await s5_eng.arun(bad_out._to_flow())

    @node(tags="gpu", timeout=0.04)
    def slow_custom() -> int:
        import time

        time.sleep(0.3)
        return 1

    with pytest.raises(NodeTimeoutException):
        await s5_eng.arun(slow_custom._to_flow())

    # T1 (Engine sync timeout): stops retrying after NodeTimeoutException
    t1_attempts = 0
    t1_events: list[TaskEvent] = []

    class T1Plugin(AuditPlugin):
        def on_task_event(self, event: TaskEvent) -> None:
            t1_events.append(event)

    @node(retry=RetryConfig(retry_count=3, retry_delay=0.02), timeout=0.05)
    def sync_timeout_no_bg_retry() -> int:
        nonlocal t1_attempts
        t1_attempts += 1
        import time

        time.sleep(0.15)
        raise RuntimeError("never retry after timeout")

    with pytest.raises(NodeTimeoutException):
        await Engine(plugins=[T1Plugin()]).arun(sync_timeout_no_bg_retry._to_flow())

    await asyncio.sleep(0.18)
    assert t1_attempts == 1
    assert not any(e.status == TaskStatus.RETRYING for e in t1_events)

    # T2: .map() with multiple POSITIONAL_ONLY params (both item first & item middle)
    @node
    def pos_first(item: int, scale: int, /) -> int:
        return item * scale

    @node
    def pos_mid(a: int, item: int, b: int, /) -> int:
        return a + item * b

    assert await (make_inputs >> pos_first.map(over="item")).arun(scale=10) == [
        10,
        20,
        30,
    ]
    assert await (make_inputs >> pos_mid.map(over="item")).arun(a=100, b=2) == [
        102,
        104,
        106,
    ]
    # Also Flow.map() with multiple POSITIONAL_ONLY params
    assert await (make_inputs >> (pos_first >> dbl).map(over="item")).arun(scale=5) == [
        10,
        20,
        30,
    ]

    # T3: on_flow_end fires with CancelledError on task cancellation
    entered = asyncio.Event()
    t3_ended: list[BaseException | None] = []

    class CancelCatcher(AuditPlugin):
        def on_flow_end(
            self,
            graph: GraphSpec,
            run_id: str,
            error: BaseException | None = None,
        ) -> None:
            del graph, run_id
            t3_ended.append(error)

    @node
    async def wait_forever() -> int:
        entered.set()
        await asyncio.sleep(10.0)
        return 1

    task = asyncio.create_task(
        Engine(plugins=[CancelCatcher()]).arun(wait_forever._to_flow())
    )
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(t3_ended) == 1
    assert isinstance(t3_ended[0], asyncio.CancelledError)


async def test_r1_retrying_subflow_factory_and_predicate_nodes() -> None:
    from streamlet import loop

    # 1. Retrying dynamic subflow-factory node on LocalRunner AND custom tagged Runner
    local_attempts = 0

    @node
    def dbl(x: int) -> int:
        return x * 2

    @node(retry=RetryConfig(retry_count=2, retry_delay=0.0))
    def plan_local(x: int) -> Flow[int]:
        nonlocal local_attempts
        local_attempts += 1
        if local_attempts < 3:
            raise RuntimeError("transient local subflow plan failure")
        return dbl.bind(x=x + 1)._to_flow()

    local_events: list[TaskEvent] = []

    class R1Ledger:
        def on_flow_start(self, graph: GraphSpec, run_id: str) -> None:
            del graph, run_id

        def on_task_event(self, event: TaskEvent) -> None:
            local_events.append(event)

        def on_flow_end(
            self,
            graph: GraphSpec,
            run_id: str,
            error: BaseException | None = None,
        ) -> None:
            del graph, run_id, error

    res_local = await Engine(plugins=[R1Ledger()]).arun(plan_local._to_flow(), 2)
    assert res_local == 6
    assert local_attempts == 3
    assert [
        (e.status, e.attempt) for e in local_events if e.node_name == "plan_local"
    ] == [
        (TaskStatus.QUEUED, 1),
        (TaskStatus.RUNNING, 1),
        (TaskStatus.RETRYING, 2),
        (TaskStatus.RETRYING, 3),
        (TaskStatus.COMPLETED, 1),
    ]

    # Custom tagged Runner on retrying subflow-factory & retrying predicates
    runner_attempts: list[tuple[str, int]] = []

    class AttemptRecorderRunner:
        def __init__(self, tags: frozenset[str]) -> None:
            self.tags = tags

        async def execute(
            self,
            spec: NodeSpec,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            context: ExecutionContext,
        ) -> Artifact[Any]:
            runner_attempts.append((spec.name, context.attempt))
            return ValueArtifact(value=spec.fn(*args, **kwargs))

    tagged_plan_attempts = 0

    @node(tags="planner", retry=RetryConfig(retry_count=2, retry_delay=0.0))
    def plan_tagged(x: int) -> Flow[int]:
        nonlocal tagged_plan_attempts
        tagged_plan_attempts += 1
        if tagged_plan_attempts < 3:
            raise RuntimeError("transient tagged subflow plan failure")
        return dbl.bind(x=x + 1)._to_flow()

    tagged_events: list[TaskEvent] = []

    class TaggedLedger(R1Ledger):
        def on_task_event(self, event: TaskEvent) -> None:
            tagged_events.append(event)

    eng = Engine(
        runners=[AttemptRecorderRunner(frozenset({"planner"}))],
        plugins=[TaggedLedger()],
        strict_tags=True,
    )
    assert await eng.arun(plan_tagged._to_flow(), 2) == 6
    assert [(n, a) for n, a in runner_attempts if n == "plan_tagged"] == [
        ("plan_tagged", 1),
        ("plan_tagged", 2),
        ("plan_tagged", 3),
    ]
    assert [e.status for e in tagged_events if e.node_name == "plan_tagged"] == [
        TaskStatus.QUEUED,
        TaskStatus.RUNNING,
        TaskStatus.RETRYING,
        TaskStatus.RETRYING,
        TaskStatus.COMPLETED,
    ]

    # 2. Retrying @node predicates in loop(..., until=) and with_back_edge(..., when=)
    @node
    def inc(x: int) -> int:
        return x + 1

    until_attempts = 0

    @node(tags="planner", retry=RetryConfig(retry_count=2, retry_delay=0.0))
    def flaky_until(val: int) -> bool:
        nonlocal until_attempts
        until_attempts += 1
        if until_attempts == 1:
            raise RuntimeError("transient until predicate failure")
        return val >= 3

    runner_attempts.clear()
    tagged_events.clear()
    loop_flow = loop(inc, max_steps=5, until=flaky_until)
    assert await eng.arun(loop_flow, 1) == 3
    assert [(n, a) for n, a in runner_attempts if n == "flaky_until"] == [
        ("flaky_until", 1),
        ("flaky_until", 2),
        ("flaky_until", 1),
    ]
    assert any(
        e.node_name == "flaky_until" and e.status == TaskStatus.RETRYING
        for e in tagged_events
    )

    when_attempts = 0

    @node(retry=RetryConfig(retry_count=2, retry_delay=0.0))
    def flaky_when(val: int) -> bool:
        nonlocal when_attempts
        when_attempts += 1
        if when_attempts == 1:
            raise RuntimeError("transient when predicate failure")
        return val < 3

    base_g = inc._to_flow().graph
    cyclic_g = base_g.with_back_edge(base_g.entry_id, base_g.entry_id, when=flaky_when)
    assert await Engine().arun(cyclic_g, 0) == 3
    assert when_attempts == 4


async def test_step1_loop_route_skipped_events_and_loop_try_scope_isolation() -> None:
    from streamlet import loop

    events: list[TaskEvent] = []

    class SkipRecorder:
        def on_flow_start(self, graph: GraphSpec, run_id: str) -> None:
            del graph, run_id

        def on_task_event(self, event: TaskEvent) -> None:
            events.append(event)

        def on_flow_end(
            self,
            graph: GraphSpec,
            run_id: str,
            error: BaseException | None = None,
        ) -> None:
            del graph, run_id, error

    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def on_four() -> str:
        return "four"

    @node
    def on_other() -> str:
        return "other"

    eng = Engine(plugins=[SkipRecorder()])
    routed = loop(inc, max_steps=3) >> {4: on_four, ...: on_other}
    assert await eng.arun(routed, 1) == "four"
    assert any(
        e.node_name == "on_other" and e.status == TaskStatus.SKIPPED for e in events
    )

    events.clear()
    routed_mul = (inc * 3) >> {4: on_four, ...: on_other}
    assert await eng.arun(routed_mul, 5) == "other"
    assert any(
        e.node_name == "on_four" and e.status == TaskStatus.SKIPPED for e in events
    )

    # LoopVertex.try_() isolates partial iteration Domain mutations on failure
    class PartialNote(BaseModel):
        v: int

    class LoopState(BaseModel):
        n: int

    @node
    def seed_note() -> PartialNote:
        return PartialNote(v=0)

    seen_iters = 0

    @node
    def refine_note_then_boom(note: PartialNote) -> PartialNote:
        nonlocal seen_iters
        seen_iters += 1
        if seen_iters >= 2:
            raise ValueError("iter-2-boom")
        return PartialNote(v=99)

    @node
    def recover(res: Result[PartialNote], note: PartialNote) -> tuple[bool, int]:
        return res.ok, note.v

    isolated_flow = seed_note >> (refine_note_then_boom * 3).try_() >> recover
    ok_flag, preserved_v = await isolated_flow.arun()
    assert ok_flag is False
    assert preserved_v == 0

    # LoopVertex.try_() records Result[Domain] cleanly on both success and failure
    @node
    def inc_state(state: LoopState) -> LoopState:
        return LoopState(n=state.n + 1)

    @node
    def fail_state(state: LoopState) -> LoopState:
        del state
        raise RuntimeError("loop-domain-fail")

    @node
    def emit_marker() -> str:
        return "marked"

    @node
    def read_result_domain(res: Result[LoopState], marker: str) -> str:
        if res.ok:
            return f"{marker}:ok:{res.unwrap().n}"
        return f"{marker}:err:{res.error}"

    ok_loop_res = (
        loop(inc_state, max_steps=2).try_() >> emit_marker >> read_result_domain
    )
    assert await ok_loop_res.arun(LoopState(n=1)) == "marked:ok:3"

    err_loop_res = (
        loop(fail_state, max_steps=2).try_() >> emit_marker >> read_result_domain
    )
    assert await err_loop_res.arun(LoopState(n=1)) == "marked:err:loop-domain-fail"


def test_l1_back_edge_ambiguity_and_disambiguation() -> None:
    @node
    def inc_xk(x: int, k: int) -> int:
        return x + k

    base_ambig = inc_xk._to_flow().graph
    cyclic_ambig = base_ambig.with_back_edge(
        base_ambig.entry_id,
        base_ambig.entry_id,
        when=lambda v: v < 20,
    )
    with pytest.raises(WiringError, match="Ambiguous back-edge carry-over"):
        Engine().run(cyclic_ambig, x=1, k=10)

    # Disambiguating constant k allows clean back-edge carry-over on x
    base_bound = inc_xk.bind(k=10)._to_flow().graph
    cyclic_ok = base_bound.with_back_edge(
        base_bound.entry_id,
        base_bound.entry_id,
        when=lambda v: v < 20,
    )
    assert Engine().run(cyclic_ok, x=1) == 21


def test_falsey_store_runner_plugin_and_engine_preserved() -> None:
    class EmptyFalseyStore:
        def __init__(self) -> None:
            self.puts: list[str] = []
            self.gets = 0
            self._data: dict[str, Any] = {}

        def __len__(self) -> int:
            return 0

        async def put(
            self,
            value: Any,
            port: PortSpec,
            *,
            run_id: str,
            key: str,
        ) -> Artifact[Any]:
            del port
            if isinstance(value, RefArtifact):
                return value
            self.puts.append(key)
            uri = f"falsey://{run_id}/{key}"
            self._data[uri] = value
            return RefArtifact(uri=uri)

        async def get(self, artifact: Artifact[Any], port: PortSpec) -> Any:
            del port
            if not isinstance(artifact, RefArtifact):
                raise TypeError(f"Expected RefArtifact, got {type(artifact).__name__}")
            self.gets += 1
            return self._data[artifact.uri]

    class EmptyFalseyRunner:
        def __init__(self, tags: frozenset[str] | None = None) -> None:
            if tags is not None:
                self.tags = tags
            self.calls: list[str] = []

        def __len__(self) -> int:
            return 0

        async def execute(
            self,
            spec: NodeSpec,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            context: ExecutionContext,
        ) -> Artifact[Any]:
            self.calls.append(spec.name)
            res = spec.fn(*args, **kwargs)
            return await context.artifact_store.put(
                res,
                spec.output,
                run_id=context.run_id,
                key=f"{context.vertex_id}:{spec.name}",
            )

    class EmptyFalseyPlugin:
        def __init__(self) -> None:
            self.starts: list[str] = []
            self.events: list[TaskEvent] = []
            self.ends: list[tuple[str, BaseException | None]] = []

        def __len__(self) -> int:
            return 0

        def on_flow_start(self, graph: GraphSpec, run_id: str) -> None:
            del graph
            self.starts.append(run_id)

        def on_task_event(self, event: TaskEvent) -> None:
            self.events.append(event)

        def on_flow_end(
            self,
            graph: GraphSpec,
            run_id: str,
            error: BaseException | None = None,
        ) -> None:
            del graph
            self.ends.append((run_id, error))

    class FalseyEngine(Engine):
        def __bool__(self) -> bool:
            return False

    store = EmptyFalseyStore()
    default_runner = EmptyFalseyRunner()
    gpu_runner = EmptyFalseyRunner(tags=frozenset({"gpu"}))
    plugin = EmptyFalseyPlugin()
    assert not store and not default_runner and not gpu_runner and not plugin
    assert isinstance(store, ArtifactStore)
    assert isinstance(default_runner, Runner)
    assert isinstance(plugin, FlowPlugin)

    eng = FalseyEngine(
        default_runner=default_runner,
        runners=[gpu_runner],
        artifact_store=store,
        plugins=[plugin],
        strict_tags=True,
    )
    assert not eng
    assert eng.artifact_store is store
    assert eng.default_runner is default_runner
    assert eng.runners == ((frozenset({"gpu"}), gpu_runner),)
    assert eng.plugins == (plugin,)

    @node
    def inc(x: int) -> int:
        return x + 1

    @node(tags="gpu")
    def gpu_dbl(x: int) -> int:
        return x * 2

    flow = (inc >> gpu_dbl).with_engine(eng)
    assert flow.engine is eng
    assert (inc.with_engine(eng) >> gpu_dbl).engine is eng
    assert (inc >> gpu_dbl.with_engine(eng)).engine is eng

    assert flow.run(4) == 10
    assert asyncio.run(flow.arun(4)) == 10
    assert default_runner.calls == ["inc", "inc"]
    assert gpu_runner.calls == ["gpu_dbl", "gpu_dbl"]
    assert len(store.puts) == 6
    assert store.gets == 6
    assert len(plugin.starts) == 2
    assert plugin.ends == [(plugin.starts[0], None), (plugin.starts[1], None)]
    assert any(e.node_name == "gpu_dbl" for e in plugin.events)


async def test_arun_on_flow_end_captures_final_store_get_error() -> None:
    class FailingFinalGetStore:
        def __init__(self) -> None:
            self._data: dict[str, Any] = {}
            self.get_keys: list[str] = []

        async def put(
            self,
            value: Any,
            port: PortSpec,
            *,
            run_id: str,
            key: str,
        ) -> Artifact[Any]:
            del port
            if isinstance(value, RefArtifact):
                return value
            uri = f"finalfail://{run_id}/{key}"
            self._data[uri] = value
            return RefArtifact(uri=uri)

        async def get(self, artifact: Artifact[Any], port: PortSpec) -> Any:
            del port
            if not isinstance(artifact, RefArtifact):
                raise TypeError(f"Expected RefArtifact, got {type(artifact).__name__}")
            self.get_keys.append(artifact.uri)
            if artifact.uri.endswith(":final_step"):
                raise RuntimeError("final artifact read boom")
            return self._data[artifact.uri]

    @node
    def first_step(x: int) -> int:
        return x + 1

    @node
    def final_step(val: int) -> int:
        return val * 2

    class FinalGetLedger:
        def __init__(self) -> None:
            self.starts: list[str] = []
            self.ends: list[tuple[str, BaseException | None]] = []

        def on_flow_start(self, graph: GraphSpec, run_id: str) -> None:
            del graph
            self.starts.append(run_id)

        def on_task_event(self, event: TaskEvent) -> None:
            del event

        def on_flow_end(
            self,
            graph: GraphSpec,
            run_id: str,
            error: BaseException | None = None,
        ) -> None:
            del graph
            self.ends.append((run_id, error))

    ledger = FinalGetLedger()
    store = FailingFinalGetStore()
    eng = Engine(artifact_store=store, plugins=[ledger])

    with pytest.raises(RuntimeError, match="final artifact read boom"):
        await eng.arun(first_step >> final_step, 3)

    assert len(ledger.starts) == 1
    assert len(ledger.ends) == 1
    assert ledger.ends[0][0] == ledger.starts[0]
    assert isinstance(ledger.ends[0][1], RuntimeError)
    assert str(ledger.ends[0][1]) == "final artifact read boom"
    assert any(uri.endswith(":first_step") for uri in store.get_keys)
    assert any(uri.endswith(":final_step") for uri in store.get_keys)


async def test_node_map_on_dynamic_subflow_factory_with_gpu_and_json_store() -> None:
    @node
    def load_policy(bonus: int) -> BonusPolicy:
        return BonusPolicy(bonus=bonus)

    @node
    def make_tasks(include_boom: bool = False) -> list[TaskInput]:
        items = [
            TaskInput(mode="fast", value=3),
            TaskInput(mode="deep", value=5),
        ]
        if include_boom:
            items.append(TaskInput(mode="boom", value=7))
        return items

    @node(tags={"gpu", "cuda12"})
    def gpu_fast(seed: SeedValue, policy: BonusPolicy) -> Answer:
        return Answer(summary="gpu_fast", score=seed.value + policy.bonus)

    @node(tags={"gpu", "cuda12"})
    def gpu_deep(seed: SeedValue, policy: BonusPolicy) -> Answer:
        return Answer(summary="gpu_deep", score=seed.value * 2 + policy.bonus)

    @node
    def sub_factory(task: TaskInput) -> Flow[Answer]:
        if task.mode == "boom":
            raise ValueError("bad task mode")

        @node
        def seed_fn() -> SeedValue:
            return SeedValue(value=task.value)

        if task.mode == "deep":
            return seed_fn >> gpu_deep
        return seed_fn >> gpu_fast

    store = JsonRefArtifactStore()
    gpu_runner = GpuTagRunner(tags=frozenset({"gpu", "cuda12"}))
    eng = Engine(runners=[gpu_runner], artifact_store=store, strict_tags=True)

    mapped_flow = load_policy >> make_tasks >> sub_factory.map()
    answers = await eng.arun(mapped_flow, bonus=5)
    assert answers == [
        Answer(summary="gpu_fast", score=8),
        Answer(summary="gpu_deep", score=15),
    ]
    assert sorted(name for name, _, _ in gpu_runner.executed) == [
        "gpu_deep",
        "gpu_fast",
    ]

    gpu_runner.executed.clear()
    try_mapped_flow = load_policy >> make_tasks >> sub_factory.try_().map()
    ok_results = await eng.arun(try_mapped_flow, bonus=5)
    assert ok_results == [
        Result(
            ok=True,
            value=Answer(summary="gpu_fast", score=8),
            error=None,
            node_name="sub_factory",
        ),
        Result(
            ok=True,
            value=Answer(summary="gpu_deep", score=15),
            error=None,
            node_name="sub_factory",
        ),
    ]
    assert sorted(name for name, _, _ in gpu_runner.executed) == [
        "gpu_deep",
        "gpu_fast",
    ]

    # Mixed success/failure items on sub_factory.try_().map() on JsonRefArtifactStore
    gpu_runner.executed.clear()
    mixed_results = await eng.arun(try_mapped_flow, bonus=5, include_boom=True)
    assert len(mixed_results) == 3
    assert mixed_results[0].unwrap() == Answer(summary="gpu_fast", score=8)
    assert mixed_results[1].unwrap() == Answer(summary="gpu_deep", score=15)
    assert mixed_results[2].ok is False
    assert isinstance(mixed_results[2].error, ValueError)
    assert str(mixed_results[2].error) == "bad task mode"
    assert mixed_results[2].node_name == "sub_factory"
    assert sorted(name for name, _, _ in gpu_runner.executed) == [
        "gpu_deep",
        "gpu_fast",
    ]


async def test_json_ref_artifact_store_full_orthogonal_seams() -> None:
    class Mode(str, Enum):
        FAST = "fast"
        DEEP = "deep"

    class PlainMode(Enum):
        ALPHA = "alpha"
        BETA = "beta"

    store = JsonRefArtifactStore()
    eng = Engine(artifact_store=store)

    # 1. fn.try_().map() decoding mixed ok/error Result[Answer] via JsonRefArtifactStore
    @node
    def build_answer(x: int) -> Answer:
        if x < 0:
            raise ValueError(f"bad:{x}")
        return Answer(summary=f"item:{x}", score=x * 10)

    @node
    def format_results(items: list[Result[Answer]]) -> list[str]:
        return [
            f"{r.unwrap().summary}={r.unwrap().score}"
            if r.ok
            else f"err:{type(r.error).__name__}:{r.error}"
            for r in items
        ]

    mapped_res = await eng.arun(build_answer.try_().map() >> format_results, [1, -2])
    assert mapped_res == ["item:1=10", "err:ValueError:bad:-2"]

    raw_mapped_res = await eng.arun(build_answer.try_().map(), [3, -4])
    assert len(raw_mapped_res) == 2
    assert raw_mapped_res[0] == Result(
        ok=True,
        value=Answer(summary="item:3", score=30),
        error=None,
        node_name="build_answer",
    )
    assert raw_mapped_res[1].ok is False
    assert isinstance(raw_mapped_res[1].error, ValueError)
    assert str(raw_mapped_res[1].error) == "bad:-4"
    assert raw_mapped_res[1].node_name == "build_answer"

    # 2. Homogeneous parallel [score_a, score_b] returning list[Answer]
    @node
    def score_a(x: int) -> Answer:
        return Answer(summary="a", score=x + 1)

    @node
    def score_b(x: int) -> Answer:
        return Answer(summary="b", score=x * 2)

    @node
    def sum_answers(items: list[Answer]) -> int:
        assert all(isinstance(item, Answer) for item in items)
        return sum(item.score for item in items)

    assert await eng.arun([score_a, score_b] >> sum_answers, 4) == 13
    par_only_graph = GraphSpec(
        vertices={
            "p1": ParallelVertex(
                id="p1",
                branches=(score_a._to_flow().graph, score_b._to_flow().graph),
            )
        },
        transitions=(),
        entry_id="p1",
        output_vertex_ids=("p1",),
        name="par_answers",
    )
    assert await eng.arun(par_only_graph, 4) == [
        Answer(summary="a", score=5),
        Answer(summary="b", score=8),
    ]

    # 3. Enum route key >> {Mode.FAST: ...} and plain Enum
    @node
    def pick_mode(raw: str) -> Mode:
        return Mode(raw)

    @node
    def pick_plain_mode(raw: str) -> PlainMode:
        return PlainMode(raw)

    @node
    def fast_ans() -> Answer:
        return Answer(summary="fast", score=10)

    @node
    def deep_ans() -> Answer:
        return Answer(summary="deep", score=20)

    mode_flow = pick_mode >> {Mode.FAST: fast_ans, Mode.DEEP: deep_ans}
    assert await eng.arun(mode_flow, "fast") == Answer(summary="fast", score=10)
    assert await eng.arun(mode_flow, "deep") == Answer(summary="deep", score=20)

    plain_flow = pick_plain_mode >> {
        PlainMode.ALPHA: fast_ans,
        PlainMode.BETA: deep_ans,
    }
    assert await eng.arun(plain_flow, "beta") == Answer(summary="deep", score=20)

    # 4. with_back_edge with Answer BaseModel predicate (callable and @node)
    @node
    def bump_answer(ans: Answer) -> Answer:
        return Answer(summary=ans.summary, score=ans.score + 1)

    @node
    def below_target(ans: Answer, target: int) -> bool:
        assert isinstance(ans, Answer)
        return ans.score < target

    base_ans_graph = bump_answer._to_flow().graph
    cyc_fn = base_ans_graph.with_back_edge(
        base_ans_graph.entry_id,
        base_ans_graph.entry_id,
        when=lambda a: isinstance(a, Answer) and a.score < 3,
    )
    assert await eng.arun(cyc_fn, Answer(summary="loop", score=0)) == Answer(
        summary="loop", score=3
    )

    cyc_node = base_ans_graph.with_back_edge(
        base_ans_graph.entry_id,
        base_ans_graph.entry_id,
        when=below_target.bind(target=4),
    )
    assert await eng.arun(cyc_node, Answer(summary="node_loop", score=1)) == Answer(
        summary="node_loop", score=4
    )

    # 5. GraphSpec(..., try_mode=True) success & error paths on JsonRefArtifactStore
    @node
    def checked_answer(x: int) -> Answer:
        if x < 0:
            raise ValueError(f"negative:{x}")
        return Answer(summary="checked", score=x)

    base_chk = checked_answer._to_flow().graph
    try_graph = GraphSpec(
        vertices=base_chk.vertices,
        transitions=base_chk.transitions,
        entry_id=base_chk.entry_id,
        output_vertex_ids=base_chk.output_vertex_ids,
        name="checked_graph",
        try_mode=True,
    )
    ok_graph_res = await eng.arun(try_graph, 7)
    assert ok_graph_res == Result(
        ok=True,
        value=Answer(summary="checked", score=7),
        error=None,
        node_name="checked_graph",
    )

    err_graph_res = await eng.arun(try_graph, -2)
    assert isinstance(err_graph_res, Result)
    assert err_graph_res.ok is False
    assert isinstance(err_graph_res.error, ValueError)
    assert str(err_graph_res.error) == "negative:-2"
    assert err_graph_res.node_name == "checked_graph"


def test_back_edge_try_bind_parallel_target_and_cycle_scope() -> None:
    @node
    def step_a(x: int) -> int:
        if x < 0:
            raise ValueError(f"neg:{x}")
        return x + 1

    @node
    def step_b(v: int) -> int:
        return v * 2

    base_g = (step_a >> step_b).graph
    cyc_g = base_g.with_back_edge(
        base_g.output_vertex_ids[0],
        base_g.entry_id,
        when=lambda v: v < 10,
        max_jumps=5,
    )
    cyc_flow = Flow.from_graph(cyc_g)

    # 1. Flow.try_() and Flow.bind() on cyclic with_back_edge flows
    assert cyc_flow.try_().run(0).unwrap() == 14
    assert asyncio.run(cyc_flow.try_().arun(0)).unwrap() == 14
    failed_try = cyc_flow.try_().run(-5)
    assert failed_try.ok is False
    assert isinstance(failed_try.error, ValueError)

    assert cyc_flow.bind(x=0)() == 14
    assert asyncio.run(cyc_flow.bind(x=0).arun()) == 14

    @node
    def add_xk(x: int, k: int) -> int:
        return x + k

    ambig_g = add_xk._to_flow().graph
    ambig_cyc = Flow.from_graph(
        ambig_g.with_back_edge(
            ambig_g.entry_id, ambig_g.entry_id, when=lambda v: v < 15
        )
    )
    with pytest.raises(WiringError, match="Ambiguous back-edge carry-over"):
        ambig_cyc.bind(x=1, k=5)
    assert ambig_cyc.bind(k=5).bind(x=1)() == 16

    # 2. ParallelVertex as BackEdgeTransition target
    @node
    def p_left(x: int) -> int:
        return x + 1

    @node
    def p_right(x: int) -> int:
        return x * 2

    @node
    def p_comb(p_left: int, p_right: int) -> int:
        return p_left + p_right

    par_g = ([p_left, p_right] >> p_comb).graph
    par_cyc = par_g.with_back_edge(
        par_g.output_vertex_ids[0],
        par_g.entry_id,
        when=lambda v: v < 10,
        max_jumps=5,
    )
    assert Engine().run(par_cyc, 1) == 13
    assert Flow.from_graph(par_cyc).bind(x=1)() == 13

    # 3. Multi-vertex HoistedInputSource cycle (downstream branches see updated x)
    @node
    def route_parity(x: int) -> str:
        return "even" if x % 2 == 0 else "odd"

    @node
    def on_even(x: int) -> int:
        return x + 1

    @node
    def on_odd(x: int) -> int:
        return x + 2

    @node
    def passthrough(v: int) -> int:
        return v

    hoist_g = (route_parity >> {"even": on_even, "odd": on_odd} >> passthrough).graph
    hoist_cyc = hoist_g.with_back_edge(
        hoist_g.output_vertex_ids[0],
        hoist_g.entry_id,
        when=lambda v: v < 5,
        max_jumps=5,
    )
    assert Engine().run(hoist_cyc, 0) == 5
    assert Flow.from_graph(hoist_cyc).bind(x=0)() == 5

    # 4. Multi-vertex DomainSource cycle (downstream node sees updated Domain state)
    class CycleState(BaseModel):
        n: int

    @node
    def bump_state(state: CycleState) -> CycleState:
        return CycleState(n=state.n + 1)

    @node
    def side_tick() -> str:
        return "tick"

    @node
    def add_tick_len(state: CycleState, side_tick: str) -> CycleState:
        return CycleState(n=state.n + len(side_tick))

    dom_g = (bump_state >> side_tick >> add_tick_len).graph
    dom_cyc = dom_g.with_back_edge(
        dom_g.output_vertex_ids[0],
        dom_g.entry_id,
        when=lambda s: s.n < 10,
        max_jumps=5,
    )
    dom_flow = Flow.from_graph(dom_cyc)
    assert dom_flow.run(CycleState(n=0)) == CycleState(n=10)
    assert dom_flow.bind(state=CycleState(n=0))() == CycleState(n=10)
    assert dom_flow.try_().run(CycleState(n=0)).unwrap() == CycleState(n=10)


async def test_route_none_case_key_and_plugin_skipped_events() -> None:
    recorded: list[tuple[str, TaskStatus]] = []

    class RouteEventRecorder:
        def on_flow_start(self, graph: GraphSpec, run_id: str) -> None:
            del graph, run_id

        def on_task_event(self, event: TaskEvent) -> None:
            recorded.append((event.node_name, event.status))

        def on_flow_end(
            self,
            graph: GraphSpec,
            run_id: str,
            error: BaseException | None = None,
        ) -> None:
            del graph, run_id, error

    @node
    def emit_opt_key(use_none: bool) -> str | None:
        return None if use_none else "fallback"

    @node
    def on_none() -> str:
        return "matched_none"

    @node
    def on_def() -> str:
        return "matched_default"

    flow = emit_opt_key >> {None: on_none, ...: on_def}
    eng = Engine(plugins=[RouteEventRecorder()])

    assert await eng.arun(flow, True) == "matched_none"
    assert ("on_none", TaskStatus.COMPLETED) in recorded
    assert ("on_none", TaskStatus.SKIPPED) not in recorded
    assert ("on_def", TaskStatus.SKIPPED) in recorded

    recorded.clear()
    assert await eng.arun(flow, False) == "matched_default"
    assert ("on_def", TaskStatus.COMPLETED) in recorded
    assert ("on_def", TaskStatus.SKIPPED) not in recorded
    assert ("on_none", TaskStatus.SKIPPED) in recorded


def test_deferred_errors_hetero_parallel_try_store_and_engine_node_target() -> None:
    @node
    def two_ints(a: int, b: int) -> int:
        return a + b

    # [P2-1]: deferred_error rolled up from map_body_plans and checked in subflow
    nested_map = two_ints.map().map(over="a")
    with pytest.raises(WiringError, match="specify `over='param_name'`"):
        asyncio.run(nested_map.arun([[1, 2]], b=3))

    @node
    def subflow_with_deferred_err() -> Flow[list[int]]:
        return two_ints.map()

    with pytest.raises(WiringError, match="specify `over='param_name'`"):
        asyncio.run(subflow_with_deferred_err.arun())

    # [P2-3]: hetero ParallelVertex.try_() preserves trailing BaseModel on JSON store
    @node
    def inc_int(x: int) -> int:
        return x + 1

    @node
    def make_ans(x: int) -> Answer:
        return Answer(summary="trailing", score=x * 5)

    @node
    def format_ans_result(res: Result[Answer]) -> str:
        ans = res.unwrap()
        assert isinstance(ans, Answer)
        return f"{ans.summary}:{ans.score}"

    hetero_par_g = GraphSpec(
        vertices={
            "p1": ParallelVertex(
                id="p1",
                branches=(inc_int._to_flow().graph, make_ans._to_flow().graph),
            )
        },
        transitions=(),
        entry_id="p1",
        output_vertex_ids=("p1",),
        name="hetero_par",
    )
    store = JsonRefArtifactStore()
    json_eng = Engine(artifact_store=store)
    par_try_flow = Flow.from_graph(hetero_par_g).try_()

    raw_par_res = asyncio.run(json_eng.arun(par_try_flow, 3))
    assert isinstance(raw_par_res, Result)
    assert isinstance(raw_par_res.value, Answer)
    assert raw_par_res.unwrap() == Answer(summary="trailing", score=15)
    assert (
        asyncio.run(json_eng.arun(par_try_flow >> format_ans_result, 4))
        == "trailing:20"
    )

    # [P2-5]: Engine.run / Engine.arun accept Node directly and reject invalid targets
    @node(tags={"gpu", "cuda12"})
    def gpu_mul(x: int) -> Answer:
        return Answer(summary="direct_node", score=x * 10)

    gpu_runner = GpuTagRunner(tags=frozenset({"gpu", "cuda12"}))
    gpu_eng = Engine(runners=[gpu_runner], artifact_store=store, strict_tags=True)

    assert Engine().run(inc_int, 9) == 10
    assert asyncio.run(gpu_eng.arun(gpu_mul, 4)) == Answer(
        summary="direct_node", score=40
    )
    assert [name for name, _, _ in gpu_runner.executed] == ["gpu_mul"]

    with pytest.raises(TypeError, match="Engine expects a Flow, GraphSpec, or Node"):
        Engine().run(123)
    with pytest.raises(TypeError, match="Engine expects a Flow, GraphSpec, or Node"):
        asyncio.run(Engine().arun("not_a_target"))


def test_back_edge_prefix_target_bound_input_scope_and_non_entry_carry() -> None:
    import inspect

    # [WaveB-P1-1]: prefix-vertex back-edge target (v0 >> v1 >> v2 with v2 -> v1)
    @node
    def v0(x: int) -> int:
        return x + 10

    @node
    def v1(x: int) -> int:
        return x + 1

    @node
    def v2(y: int) -> int:
        return y * 2

    g1 = (v0 >> v1 >> v2).graph
    vids = list(g1.vertices)
    prefix_cyc = Flow.from_graph(
        g1.with_back_edge(vids[2], vids[1], when=lambda v: v < 50, max_jumps=10)
    )
    assert prefix_cyc.run(0) == 94
    assert prefix_cyc.bind(x=0).run() == 94
    assert prefix_cyc.try_().run(0).unwrap() == 94

    # [WaveB-P1-2]: bound_inputs scope isolation under >> piping
    @node
    def cyc_step(x: int) -> int:
        return (x + 1) * 2

    @node
    def add_x_named(cyc_step: int, x: int) -> int:
        return cyc_step + x

    @node
    def add_x_default(val: int, x: int = 0) -> int:
        return val + x

    g_single = cyc_step._to_flow().graph
    bound_cyc = Flow.from_graph(
        g_single.with_back_edge(
            g_single.entry_id, g_single.entry_id, when=lambda v: v < 10
        )
    ).bind(x=0)

    piped_named = bound_cyc >> add_x_named
    assert list(inspect.signature(piped_named).parameters) == ["x"]
    assert piped_named.run(x=100) == 114

    piped_def = bound_cyc >> add_x_default
    assert list(inspect.signature(piped_def).parameters) == ["x"]
    assert piped_def.run(x=100) == 114
    assert piped_def.run() == 14

    seen_seeds: list[int] = []

    @node
    def record_jump(x: int) -> int:
        seen_seeds.append(x)
        return x + 5

    rec_g = record_jump._to_flow().graph
    cyc_first = Flow.from_graph(
        rec_g.with_back_edge(rec_g.entry_id, rec_g.entry_id, when=lambda v: v < 8)
    ).bind(x=0)
    cyc_second = Flow.from_graph(
        rec_g.with_back_edge(rec_g.entry_id, rec_g.entry_id, when=lambda v: v < 18)
    ).bind(x=10)

    assert (cyc_first >> cyc_second).run() == 20
    assert seen_seeds == [0, 5, 10, 15]

    # [WaveB-P1-4]: BackEdgeTransition non-entry Domain carry fallback
    class StepCounter(BaseModel):
        s: int

    @node
    def emit_tag() -> str:
        return "t"

    @node
    def bump_non_entry(a: StepCounter, emit_tag: str) -> StepCounter:
        return StepCounter(s=a.s + len(emit_tag))

    non_entry_g = (emit_tag >> bump_non_entry).graph
    non_entry_cyc = Flow.from_graph(
        non_entry_g.with_back_edge(
            non_entry_g.output_vertex_ids[0],
            non_entry_g.entry_id,
            when=lambda a: a.s < 3,
            max_jumps=5,
        )
    )
    assert non_entry_cyc.run(StepCounter(s=0)) == StepCounter(s=3)
    assert non_entry_cyc.bind(a=StepCounter(s=0)).run() == StepCounter(s=3)
    assert non_entry_cyc.try_().run(StepCounter(s=0)).unwrap() == StepCounter(s=3)

    # #117 Section 3 on with_back_edge: route-join Domain refinement updates slot
    class ParityState(BaseModel):
        n: int

    @node
    def classify_parity(state: ParityState) -> str:
        return "even" if state.n % 2 == 0 else "odd"

    @node
    def on_even_state(state: ParityState) -> ParityState:
        return ParityState(n=state.n + 1)

    @node
    def on_odd_state(state: ParityState) -> ParityState:
        return ParityState(n=state.n + 2)

    @node
    def relay_parity(state: ParityState) -> ParityState:
        return state

    parity_g = (
        classify_parity >> {"even": on_even_state, "odd": on_odd_state} >> relay_parity
    ).graph
    parity_cyc = parity_g.with_back_edge(
        parity_g.output_vertex_ids[0],
        parity_g.entry_id,
        when=lambda s: s.n < 5,
        max_jumps=5,
    )
    assert Engine().run(parity_cyc, ParityState(n=0)) == ParityState(n=5)

    # [WaveB3-P1-1]: upstream-seeded Domain into non-entry loop & cyclic route
    @node
    def seed_counter() -> StepCounter:
        return StepCounter(s=0)

    assert (seed_counter >> ((emit_tag >> bump_non_entry) * 3)).run() == StepCounter(
        s=3
    )

    @node
    def seed_parity() -> ParityState:
        return ParityState(n=0)

    @node
    def noop_tag() -> str:
        return "go"

    seeded_parity_g = (
        seed_parity
        >> noop_tag
        >> classify_parity
        >> {"even": on_even_state, "odd": on_odd_state}
    ).graph
    seeded_vids = list(seeded_parity_g.vertices)
    seeded_parity_cyc = seeded_parity_g.with_back_edge(
        seeded_vids[3],
        seeded_vids[2],
        when=lambda s: s.n < 5,
        max_jumps=10,
    ).with_back_edge(
        seeded_vids[4],
        seeded_vids[2],
        when=lambda s: s.n < 5,
        max_jumps=10,
    )
    assert Engine().run(seeded_parity_cyc) == ParityState(n=5)

    # [WaveB3-P1-2]: standalone hoisted MapVertex with back-edge and .bind(...)
    @node
    def inc_one(x: int) -> int:
        return x + 1

    map_g = inc_one.map().graph
    map_cyc = Flow.from_graph(
        map_g.with_back_edge(
            map_g.output_vertex_ids[0],
            map_g.entry_id,
            when=lambda xs: sum(xs) < 10,
            max_jumps=5,
        )
    ).bind(x=[1, 2])
    assert map_cyc.run() == [5, 6]

    # [Final-P1-1]: piped LoopVertex under .try_(), .bind(), and back-edge
    @node
    def add_ten_pipe(x: int) -> int:
        return x + 10

    @node
    def step_pipe(x: int) -> int:
        return x + 1

    piped_loop = add_ten_pipe >> (step_pipe * 2)
    assert piped_loop.run(0) == 12
    assert piped_loop.try_().run(0).unwrap() == 12
    assert piped_loop.bind(x=0).run() == 12

    @node
    def boost_counter(a: StepCounter) -> StepCounter:
        return StepCounter(s=a.s + 10)

    @node
    def inc_counter(a: StepCounter) -> StepCounter:
        return StepCounter(s=a.s + 1)

    piped_domain_loop = boost_counter >> (inc_counter * 2)
    assert piped_domain_loop.run(StepCounter(s=0)) == StepCounter(s=12)
    assert piped_domain_loop.try_().run(StepCounter(s=0)).unwrap() == StepCounter(s=12)
    assert piped_domain_loop.bind(a=StepCounter(s=0)).run() == StepCounter(s=12)

    # [Final-P1-2]: parallel single-branch route-join Domain refinement
    @node
    def seed_odd_parity() -> ParityState:
        return ParityState(n=1)

    @node
    def side_ok() -> str:
        return "ok"

    @node
    def consume_parity(state: ParityState, side_ok: str) -> str:
        return f"{side_ok}:{state.n}"

    par_route_refine = (
        seed_odd_parity
        >> [classify_parity >> {"even": on_even_state, "odd": on_odd_state}, side_ok]
        >> consume_parity
    )
    assert par_route_refine.run() == "ok:3"
