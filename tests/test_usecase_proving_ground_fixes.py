"""Regression tests for Proving Ground fixes and ecosystem gaps (Topics 1-11)."""

from __future__ import annotations

import copy
import datetime as dt
import enum
import logging
import pickle
import threading
import time
from collections.abc import Mapping
from typing import Any

import anyio
import pytest
from pydantic import BaseModel

from streamlet import (
    ErrorRecord,
    FlowDefinitionError,
    InputValidationError,
    OutputValidationError,
    RetryPolicy,
    RoutingError,
    Runtime,
    StreamletError,
    current_context,
    each,
    node,
    parallel,
    route,
)
from streamlet.events import (
    FlowEvent,
    MemoryEventBus,
    NodeState,
    RunTracker,
)
from streamlet.exceptions import (
    NodeTimeoutError,
    RemoteNodeError,
    RetryExhaustedError,
)
from streamlet.executors import (
    NodeCall,
    run_node_callable,
    run_node_callable_sync,
)
from streamlet.plugins import CheckpointMiddleware, NextCall
from streamlet.runtime import default_middlewares
from streamlet.serializers import JsonSerializer
from streamlet.storage import MemoryStore
from tests.conftest import ExcGroup


class _Status(enum.Enum):
    READY = "ready"
    DONE = "done"


class _Payload(BaseModel):
    label: str
    status: _Status
    ts: dt.datetime
    coords: tuple[int, int]
    tags: frozenset[str]


class _Item(BaseModel):
    n: int


class _CustomBizError(RuntimeError):
    pass


class _CustomBaseAbort(BaseException):
    pass


class _JsonStateStore:
    """JSON-only StateStore simulating Redis/SQLite/disk serialization."""

    def __init__(self) -> None:
        self._ser = JsonSerializer(
            default=lambda o: (
                o.model_dump(mode="json") if isinstance(o, BaseModel) else str(o)
            )
        )
        self._data: dict[str, dict[str, bytes]] = {}

    async def get(self, namespace: str, key: str) -> tuple[bool, Any]:
        raw = self._data.get(namespace, {}).get(key)
        if raw is None:
            return (False, None)
        return (True, self._ser.loads(raw))

    async def set(self, namespace: str, key: str, value: Any) -> None:
        self._data.setdefault(namespace, {})[key] = self._ser.dumps(value)

    async def delete(self, namespace: str, key: str) -> None:
        bucket = self._data.get(namespace)
        if bucket is not None:
            bucket.pop(key, None)

    async def list_items(self, namespace: str) -> Mapping[str, Any]:
        bucket = self._data.get(namespace, {})
        return {k: self._ser.loads(v) for k, v in bucket.items()}

    async def clear_namespace(self, namespace: str) -> None:
        self._data.pop(namespace, None)


# --- Topic 1: EventSink Exception Isolation ---


async def test_event_sink_exception_isolation_single_and_composite(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingSink:
        def __init__(self, exc: BaseException) -> None:
            self._exc = exc

        async def emit(self, event: FlowEvent) -> None:
            raise self._exc

    @node
    def ok_node(x: int) -> int:
        return x + 1

    @node
    def bad_node(x: int) -> int:
        raise ValueError(f"biz:{x}")

    caplog.set_level(logging.WARNING, logger="streamlet.events")
    rt_single = Runtime(events=FailingSink(RuntimeError("sink down")))
    assert await rt_single.arun(ok_node, 10) == 11
    with pytest.raises(ValueError, match="biz:5"):
        await rt_single.arun(bad_node, 5)
    assert any("FailingSink failed emitting" in r.message for r in caplog.records)

    bus = MemoryEventBus()
    tracker = RunTracker()
    rt_multi = Runtime(events=[FailingSink(RuntimeError("boom")), bus, tracker])
    assert await rt_multi.arun_with(ok_node, args=(7,), run_id="r-iso") == 8
    kinds = [ev.kind for ev in bus.get_events("r-iso")]
    assert kinds == ["flow.started", "node.started", "node.succeeded", "flow.succeeded"]
    snap = await tracker.get_run("r-iso")
    assert snap is not None and snap.status == "succeeded" and snap.output == 8

    # BaseException must NOT be swallowed
    rt_base = Runtime(events=FailingSink(_CustomBaseAbort("fatal")))
    with pytest.raises(_CustomBaseAbort, match="fatal"):
        await rt_base.arun(ok_node, 1)


# --- Topic 2: MemoryEventBus Slow Consumer Terminal Guarantee ---


async def test_memory_event_bus_slow_consumer_terminal_and_rerun_reset() -> None:
    bus = MemoryEventBus(max_runs=1, max_buffer_size=2)
    slow_received: list[FlowEvent] = []
    fast_received: list[FlowEvent] = []
    wild_received: list[FlowEvent] = []
    release_slow = anyio.Event()
    ready = anyio.Event()
    ready_count = 0

    async def _mark_ready() -> None:
        nonlocal ready_count
        ready_count += 1
        if ready_count == 3:
            ready.set()

    async def _slow_sub() -> None:
        async with bus.subscribe("r1") as stream:
            await _mark_ready()
            await release_slow.wait()
            async for ev in stream:
                slow_received.append(ev)

    async def _fast_sub() -> None:
        async with bus.subscribe("r1") as stream:
            await _mark_ready()
            async for ev in stream:
                fast_received.append(ev)

    async def _wild_sub() -> None:
        async with bus.subscribe(None) as stream:
            await _mark_ready()
            async for ev in stream:
                wild_received.append(ev)
                if ev.run_id == "r2" and ev.kind == "flow.succeeded":
                    break

    async def _producer() -> None:
        await ready.wait()
        for kind in (
            "flow.started",
            "node.started",
            "node.succeeded",
            "flow.succeeded",
        ):
            await bus.emit(
                FlowEvent(kind=kind, run_id="r1", flow_name="f", timestamp=1.0)
            )  # type: ignore[arg-type]
        # Let active fast/wildcard subscribers drain r1 while slow consumer is paused
        await anyio.sleep(0.01)
        # Evict r1 from history (max_runs=1) BEFORE slow consumer drains!
        await bus.emit(
            FlowEvent(kind="flow.started", run_id="r2", flow_name="f", timestamp=2.0)
        )
        await bus.emit(
            FlowEvent(kind="flow.succeeded", run_id="r2", flow_name="f", timestamp=3.0)
        )
        release_slow.set()

    with anyio.fail_after(3.0):
        async with anyio.create_task_group() as tg:
            tg.start_soon(_slow_sub)
            tg.start_soon(_fast_sub)
            tg.start_soon(_wild_sub)
            tg.start_soon(_producer)

    assert slow_received[-1].kind == "flow.succeeded"
    assert sum(1 for ev in slow_received if ev.kind == "flow.succeeded") == 1
    assert sum(1 for ev in fast_received if ev.kind == "flow.succeeded") == 1
    assert any(
        ev.run_id == "r2" and ev.kind == "flow.succeeded" for ev in wild_received
    )

    # Same run_id rerun resets history bucket
    await bus.emit(
        FlowEvent(kind="flow.started", run_id="r-re", flow_name="f", timestamp=1.0)
    )
    await bus.emit(
        FlowEvent(kind="flow.failed", run_id="r-re", flow_name="f", timestamp=2.0)
    )
    await bus.emit(
        FlowEvent(kind="flow.started", run_id="r-re", flow_name="f", timestamp=3.0)
    )
    await bus.emit(
        FlowEvent(kind="flow.succeeded", run_id="r-re", flow_name="f", timestamp=4.0)
    )
    replay_kinds = [ev.kind for ev in bus.get_events("r-re")]
    assert replay_kinds == ["flow.started", "flow.succeeded"]


# --- Topic 3: Nested Shared-run_id Subflow Isolation ---


async def test_nested_shared_run_id_subflow_isolation_events_and_checkpoint() -> None:
    store = MemoryStore()
    bus = MemoryEventBus()
    tracker = RunTracker()
    cp = CheckpointMiddleware()
    rt = Runtime(
        store=store,
        middlewares=default_middlewares(before_retry=[cp]),
        events=[bus, tracker],
    )

    @node
    def sub_step(x: int) -> int:
        return x * 10

    @node
    def sub_fail(x: int) -> int:
        raise ValueError(f"sub-fail:{x}")

    sub_flow = sub_step >> sub_step

    @node
    async def parent_calls_twice(x: int) -> tuple[int, int, str]:
        rid = current_context().run_id
        a = await rt.arun_with(sub_flow, args=(x,), run_id=rid)
        b = await rt.arun_with(sub_flow, args=(x + 1,), run_id=rid)
        try:
            await rt.arun_with(sub_fail, args=(x,), run_id=rid)
        except ValueError:
            caught = "ok"
        else:
            caught = "miss"
        # Independent run_id must remain top-level
        indep = await rt.arun_with(sub_step, args=(2,), run_id="indep-run")
        return (a, b, f"{caught}:{indep}")

    @node
    def sync_parent(x: int) -> tuple[int, int]:
        rid = current_context().run_id
        with rt:
            r1 = sub_step.run_with(args=(x,), run_id=rid)
            r2 = sub_step.run_with(args=(x + 5,), run_id=rid)
        return (r1, r2)

    main_flow = parallel(parent_calls_twice, sync_parent)
    out = await rt.arun_with(main_flow, args=(1,), run_id="shared-1")
    assert out == ((100, 200, "ok:20"), (10, 60))

    # Live/late replay on MemoryEventBus does NOT terminate on nested flow.failed
    replayed: list[FlowEvent] = []
    async with bus.subscribe("shared-1", replay=True) as stream:
        async for ev in stream:
            replayed.append(ev)
    assert replayed[-1].kind == "flow.succeeded"
    assert replayed[-1].node_path is None
    nested_flow_evs = [ev for ev in replayed if ev.detail.get("nested")]
    assert any(ev.kind == "flow.failed" for ev in nested_flow_evs)
    assert all(
        ev.node_path is not None and "/sub" in ev.node_path for ev in nested_flow_evs
    )

    # Independent run_id stayed top-level
    indep_evs = bus.get_events("indep-run")
    assert indep_evs[0].node_path is None and not indep_evs[0].detail.get("nested")

    # RunTracker preserves outer flow status and records distinct sub0/sub1 paths
    snap = await tracker.get_run("shared-1")
    assert snap is not None and snap.status == "succeeded"
    assert any("/p0/@parent_calls_twice/sub0/" in p for p in snap.nodes)
    assert any("/p0/@parent_calls_twice/sub1/" in p for p in snap.nodes)
    assert any("/p1/@sync_parent/sub0/" in p for p in snap.nodes)
    assert any("/p1/@sync_parent/sub1/" in p for p in snap.nodes)


async def test_nested_shared_run_id_separate_run_tracker_instances() -> None:
    shared_store = MemoryStore()
    tracker_outer = RunTracker(shared_store)
    tracker_inner = RunTracker(shared_store)
    rt_inner = Runtime(store=shared_store, events=tracker_inner)

    @node
    def leaf(x: int) -> int:
        return x + 100

    @node
    async def outer_step(x: int) -> int:
        rid = current_context().run_id
        return await rt_inner.arun_with(leaf, args=(x,), run_id=rid)

    rt_outer = Runtime(store=shared_store, events=tracker_outer)
    assert await rt_outer.arun_with(outer_step, args=(5,), run_id="sep-trk") == 105
    snap1 = await tracker_outer.get_run("sep-trk")
    assert snap1 is not None and snap1.status == "succeeded"
    assert "/@outer_step/sub0/@leaf" in snap1.nodes

    # Rerun #2 with same run_id: tracker_inner picks up fresh outer execution_id
    assert await rt_outer.arun_with(outer_step, args=(9,), run_id="sep-trk") == 109
    snap2 = await tracker_outer.get_run("sep-trk")
    assert snap2 is not None and snap2.status == "succeeded" and snap2.output == 109
    assert snap2.nodes["/@outer_step/sub0/@leaf"].output == 109


# --- Topic 4: CheckpointMiddleware JSON Output Restoration ---


async def test_checkpoint_middleware_json_output_type_restoration() -> None:
    json_store = _JsonStateStore()
    calls = 0
    fail_second = True

    @node
    def produce() -> _Payload:
        nonlocal calls
        calls += 1
        return _Payload(
            label="ok",
            status=_Status.READY,
            ts=dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.timezone.utc),
            coords=(3, 4),
            tags=frozenset({"a", "b"}),
        )

    @node
    def consume(p: _Payload) -> str:
        if fail_second:
            raise RuntimeError("crash-once")
        assert isinstance(p, _Payload)
        assert p.status is _Status.READY and p.coords == (3, 4)
        assert isinstance(p.ts, dt.datetime) and p.tags == frozenset({"a", "b"})
        return f"{p.label}:{p.status.value}"

    cp = CheckpointMiddleware(json_store)
    tracker = RunTracker(json_store)
    rt = Runtime(
        store=json_store,
        middlewares=default_middlewares(before_retry=[cp]),
        events=tracker,
    )
    flow = produce >> route({_Status.READY: consume}, key=lambda p: p.status)
    with pytest.raises(RuntimeError, match="crash-once"):
        await rt.arun_with(flow, run_id="cp-json-1")
    assert calls == 1

    fail_second = False
    assert await rt.arun_with(flow, run_id="cp-json-1") == "ok:ready"
    assert calls == 1
    snap = await tracker.get_run("cp-json-1")
    assert snap is not None and snap.nodes["/s0/@produce"].cached is True

    # validate_output=False returns raw dict on JSON cache hit
    cp_raw = CheckpointMiddleware(json_store, validate_output=False)
    rt_raw = Runtime(
        store=json_store,
        middlewares=default_middlewares(before_retry=[cp_raw], validate=False),
    )
    assert isinstance(await rt_raw.arun_with(produce, run_id="cp-raw-1"), _Payload)
    raw_hit = await rt_raw.arun_with(produce, run_id="cp-raw-1")
    assert isinstance(raw_hit, dict) and raw_hit["label"] == "ok"

    # metadata={"validate": False} also skips output coercion on hit
    produce_no_val = produce.with_options(metadata={"validate": False})
    rt_no_val = Runtime(
        store=json_store,
        middlewares=default_middlewares(before_retry=[cp]),
    )
    assert isinstance(
        await rt_no_val.arun_with(produce_no_val, run_id="cp-noval-1"), _Payload
    )
    raw_meta_hit = await rt_no_val.arun_with(produce_no_val, run_id="cp-noval-1")
    assert isinstance(raw_meta_hit, dict) and raw_meta_hit["label"] == "ok"

    # Corrupted cached value raises OutputValidationError and does NOT mark cached
    cp_bad = CheckpointMiddleware(json_store, key_fn=lambda _: "fixed")
    await json_store.set("checkpoint:cp-bad", "fixed", {"label": "broken"})
    rt_bad = Runtime(
        store=json_store,
        middlewares=default_middlewares(before_retry=[cp_bad]),
        events=tracker,
    )
    with pytest.raises(OutputValidationError):
        await rt_bad.arun_with(produce, run_id="cp-bad")
    bad_snap = await tracker.get_run("cp-bad")
    assert bad_snap is not None and bad_snap.nodes["/@produce"].cached is False


# --- Topic 5: MemoryStore Active Run Pinning & Unpin Safety ---


async def test_memory_store_active_run_pinning_and_unpin_safety() -> None:
    store = MemoryStore(max_namespaces=6)
    tracker = RunTracker()
    rt = Runtime(store=store, events=tracker)
    slow_entered = anyio.Event()
    release_slow = anyio.Event()

    @node
    async def slow_step() -> str:
        await current_context().state.set("k", "alive")
        slow_entered.set()
        await release_slow.wait()
        return str(await current_context().state.get("k"))

    @node
    async def fast_step(i: int) -> int:
        await current_context().state.set("v", i)
        return i

    async def _run_slow(out: list[str]) -> None:
        out.append(await rt.arun_with(slow_step, run_id="slow-1"))

    results: list[str] = []
    async with anyio.create_task_group() as tg:
        tg.start_soon(_run_slow, results)
        await slow_entered.wait()
        for i in range(15):
            await rt.arun_with(fast_step, args=(i,), run_id=f"fast-{i}")
        # Mid-flight: both state:slow-1 and trace:slow-1 survived 30 writes!
        mid_snap = await tracker.get_run("slow-1")
        assert mid_snap is not None and mid_snap.status == "running"
        release_slow.set()

    assert results == ["alive"]
    assert len(store) <= 6

    # Refinement #1: failing set() on terminal event MUST still unpin namespace!
    class FailingTerminalPinnableStore(MemoryStore):
        def __init__(self) -> None:
            super().__init__(max_namespaces=2)
            self.unpins: list[str] = []
            self.fail_terminal = False

        def _unpin_namespace(self, namespace: str) -> None:
            self.unpins.append(namespace)
            super()._unpin_namespace(namespace)

        async def set(self, namespace: str, key: str, value: Any) -> None:
            if (
                self.fail_terminal
                and key == "$flow"
                and isinstance(value, Mapping)
                and value.get("status") == "succeeded"
            ):
                raise RuntimeError("disk full on terminal")
            await super().set(namespace, key, value)

    pstore = FailingTerminalPinnableStore()
    t2 = RunTracker(pstore)
    await t2.emit(FlowEvent("flow.started", "r-pin", "f", 1.0))
    pstore.fail_terminal = True
    with pytest.raises(RuntimeError, match="disk full on terminal"):
        await t2.emit(FlowEvent("flow.succeeded", "r-pin", "f", 2.0))
    assert "trace:r-pin" in pstore.unpins


# --- Topic 6: RunTracker Rerun Epoch Ghost Node Cleanup ---


async def test_run_tracker_rerun_epoch_ghost_node_cleanup_and_compat() -> None:
    store = MemoryStore()
    tracker = RunTracker(store)

    # Simulate crashed run leaving stale running node + old branch + old control
    await store.set(
        "trace:r-ghost",
        "$flow",
        {
            "run_id": "r-ghost",
            "flow_name": "f",
            "status": "running",
            "execution_id": "old",
        },
    )
    await store.set(
        "trace:r-ghost",
        "/s9/@ghost_step",
        {
            "run_id": "r-ghost",
            "node_path": "/s9/@ghost_step",
            "node_name": "ghost_step",
            "status": "running",
            "execution_id": "old",
        },
    )
    await store.set(
        "trace:r-ghost",
        "$control:/$route",
        {
            "kind": "route.decided",
            "node_path": "/$route",
            "timestamp": 1.0,
            "detail": {"key": "old"},
            "execution_id": "old",
        },
    )

    @node
    def fresh(x: int) -> int:
        return x * 2

    rt = Runtime(store=store, events=tracker)
    assert await rt.arun_with(fresh, args=(21,), run_id="r-ghost") == 42
    snap = await tracker.get_run("r-ghost")
    assert snap is not None and snap.status == "succeeded" and snap.output == 42
    assert set(snap.nodes.keys()) == {"/@fresh"}
    assert dict(snap.controls) == {}

    # Backward compatibility: legacy records without execution_id still assemble
    await store.set(
        "trace:r-legacy",
        "$flow",
        {"run_id": "r-legacy", "flow_name": "old", "status": "succeeded"},
    )
    await store.set(
        "trace:r-legacy",
        "/@leg",
        NodeState(
            run_id="r-legacy", node_path="/@leg", node_name="leg", status="succeeded"
        ).to_dict(),
    )
    leg = await tracker.get_run("r-legacy")
    assert leg is not None and "/@leg" in leg.nodes


# --- Topic 7: default_middlewares Order + after_validation ---


async def test_default_middlewares_timeout_and_after_validation() -> None:
    observed_remaining: list[float | None] = []

    class SlowRateLimiter:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            observed_remaining.append(call.remaining_timeout())
            await anyio.sleep(0.02)
            observed_remaining.append(call.remaining_timeout())
            await anyio.sleep(2.0)
            return await call_next(call)

    @node(timeout=0.06)
    async def fast_node(x: int) -> int:
        return x

    rt_to = Runtime(middlewares=default_middlewares(per_attempt=[SlowRateLimiter()]))
    t0 = time.monotonic()
    with pytest.raises(NodeTimeoutError):
        await rt_to.arun(fast_node, 1)
    assert time.monotonic() - t0 < 0.5
    assert observed_remaining[0] is not None and observed_remaining[1] is not None
    assert observed_remaining[1] < observed_remaining[0]

    # after_validation receives coerced BaseModel & outer validation restores BaseModel
    cache: dict[int, dict[str, Any]] = {}
    exec_count = 0

    class SemanticCacheMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            item = call.args[0]
            assert isinstance(item, _Item)
            if item.n in cache:
                call.mark_cached()
                return cache[item.n]
            res = await call_next(call)
            cache[item.n] = res.model_dump(mode="json")
            return res

    @node
    def double_item(item: _Item) -> _Item:
        nonlocal exec_count
        exec_count += 1
        return _Item(n=item.n * 2)

    rt_cache = Runtime(
        middlewares=default_middlewares(after_validation=[SemanticCacheMW()])
    )
    first = await rt_cache.arun(double_item, {"n": 5})
    second = await rt_cache.arun(double_item, {"n": 5})
    assert isinstance(first, _Item) and isinstance(second, _Item)
    assert first.n == 10 and second.n == 10 and exec_count == 1


# --- Topic 8: NodeCall.to_dict() Unimportable Node -> FlowDefinitionError ---


async def test_node_call_to_dict_unimportable_raises_flow_definition_error() -> None:
    calls = 0
    fb_called = False

    def _fb() -> int:
        nonlocal fb_called
        fb_called = True
        return -1

    class DictDispatchExecutor:
        tags = frozenset({"remote"})

        async def execute(self, call: NodeCall) -> Any:
            nonlocal calls
            calls += 1
            return call.to_dict()

    local_fn = node(
        lambda x: x + 1,
        name="local_lam",
        tags="remote",
        retry=RetryPolicy(max_attempts=3, delay=0.0),
        fallback=_fb,
    )
    rt = Runtime(executors=[DictDispatchExecutor()])
    with pytest.raises(FlowDefinitionError, match="spec.ref is None"):
        await rt.arun(local_fn, 1)
    assert calls == 1 and fb_called is False


# --- Topic 9: RemoteNodeError & ErrorRecord.to_exception() ---


async def test_remote_node_error_bridge_retry_fallback_and_serialization() -> None:
    orig = OutputValidationError("bad schema", node_name="n", node_path="/@n")
    rec = ErrorRecord.from_dict(ErrorRecord.from_exception(orig).to_dict())
    remote_exc = rec.to_exception()
    assert isinstance(remote_exc, RemoteNodeError) and remote_exc.record == rec
    assert pickle.loads(pickle.dumps(remote_exc)).record == rec
    assert copy.deepcopy(remote_exc).record == rec
    with pytest.raises(TypeError, match="ErrorRecord"):
        RemoteNodeError("not-a-record")  # type: ignore[arg-type]

    # RetryPolicy semantics on RemoteNodeError
    assert not RetryPolicy().should_retry(remote_exc)
    assert RetryPolicy(retry_on=(OutputValidationError,)).should_retry(remote_exc)
    biz_remote = ErrorRecord.from_exception(_CustomBizError("tmp")).to_exception()
    assert RetryPolicy(retry_on=(_CustomBizError,)).should_retry(biz_remote)
    assert not RetryPolicy(retry_on=(StreamletError,)).should_retry(biz_remote)
    assert RetryPolicy(retry_on=(RemoteNodeError,)).should_retry(biz_remote)
    assert not RetryPolicy().should_retry(
        RemoteNodeError(biz_remote.record, retryable=False)
    )

    # Never-retryable & ExceptionGroup recursion
    mixed_eg = ExcGroup("eg", [ValueError("ok"), InputValidationError("bad")])
    assert not RetryPolicy().should_retry(
        ErrorRecord.from_exception(mixed_eg).to_exception()
    )
    def_eg = ExcGroup("eg2", [ValueError("ok"), FlowDefinitionError("wiring")])
    def_remote = ErrorRecord.from_exception(def_eg).to_exception()
    assert not RetryPolicy().should_retry(def_remote)

    # End-to-end RetryMiddleware healing + FallbackMiddleware uncatchable penetration
    attempts = 0

    class RemoteSimExecutor:
        tags = frozenset({"remote"})

        async def execute(self, call: NodeCall) -> Any:
            nonlocal attempts
            attempts += 1
            if call.spec.name == "heal_me" and attempts == 1:
                raise ErrorRecord.from_dict(
                    ErrorRecord.from_exception(
                        OutputValidationError("bad out")
                    ).to_dict()
                ).to_exception()
            if call.spec.name == "def_err":
                raise def_remote
            return f"healed:{call.last_error.type_name if call.last_error else None}"

    @node(
        name="heal_me",
        tags="remote",
        retry=RetryPolicy(max_attempts=2, delay=0.0, retry_on=(OutputValidationError,)),
    )
    def heal_me() -> str:
        return "unused"

    @node(name="def_err", tags="remote", fallback=lambda: "swallowed")
    def def_err() -> str:
        return "unused"

    rt = Runtime(executors=[RemoteSimExecutor()])
    res = await rt.arun(heal_me)
    assert res == "healed:streamlet.exceptions.OutputValidationError" and attempts == 2
    with pytest.raises(RemoteNodeError):
        await rt.arun(def_err)


async def test_remote_node_error_exhausted_summary_and_timeout_retryable() -> None:
    to_rec = ErrorRecord.from_exception(NodeTimeoutError("slow", timeout=1.0))
    assert to_rec.to_exception().retryable is True
    assert RetryPolicy().should_retry(to_rec.to_exception())

    class AlwaysRemoteFail:
        tags = frozenset({"remote"})

        async def execute(self, call: NodeCall) -> Any:
            raise ErrorRecord.from_dict(
                ErrorRecord.from_exception(OutputValidationError("bad json")).to_dict()
            ).to_exception()

    @node(
        tags="remote",
        retry=RetryPolicy(max_attempts=2, delay=0.0, retry_on=(OutputValidationError,)),
    )
    def always_bad() -> str:
        return "x"

    with pytest.raises(RetryExhaustedError) as exc_info:
        await Runtime(executors=[AlwaysRemoteFail()]).arun(always_bad)
    assert exc_info.value.attempt_errors[0] == "#1 OutputValidationError: bad json"


# --- Topic 10: Worker run_node_callable Timeout & Cancel Bridge ---


async def test_worker_run_node_callable_timeout_and_cancel_bridge() -> None:
    @node
    async def hang_async() -> str:
        await anyio.sleep(5.0)
        return "never"

    @node
    def hang_sync() -> str:
        time.sleep(5.0)
        return "never"

    @node
    async def raise_biz() -> str:
        raise ValueError("direct-biz")

    # 1. enforce_timeout=True on async/sync sets cancel_event & raises timeout
    ev_async = threading.Event()
    with pytest.raises(NodeTimeoutError):
        await run_node_callable(
            NodeCall(
                "r", "f", "/@a", hang_async.spec, timeout=0.04, cancel_event=ev_async
            ),
            enforce_timeout=True,
        )
    assert ev_async.is_set() is True

    ev_sync = threading.Event()
    with pytest.raises(NodeTimeoutError):
        await run_node_callable(
            NodeCall(
                "r", "f", "/@s", hang_sync.spec, timeout=0.04, cancel_event=ev_sync
            ),
            enforce_timeout=True,
        )
    assert ev_sync.is_set() is True

    # 2. Background thread cancel_event.set() interrupts BOTH async and sync nodes
    for spec_obj in (hang_async.spec, hang_sync.spec):
        ev = threading.Event()
        timer = threading.Timer(0.03, ev.set)
        timer.start()
        try:
            t0 = time.monotonic()
            with pytest.raises(StreamletError, match="cancelled") as err:
                await run_node_callable(
                    NodeCall("r", "f", "/@c", spec_obj, cancel_event=ev),
                    enforce_timeout=True,
                )
            assert err.value.retryable is False and time.monotonic() - t0 < 0.5
        finally:
            timer.cancel()

    # 3. Business exception propagates directly (not ExceptionGroup)
    with pytest.raises(ValueError, match="direct-biz"):
        await run_node_callable(
            NodeCall("r", "f", "/@b", raise_biz.spec, cancel_event=threading.Event())
        )

    # 4. Outer anyio.fail_after takes precedence over inner enforce_timeout
    with pytest.raises(TimeoutError) as outer_to:
        with anyio.fail_after(0.03):
            await run_node_callable(
                NodeCall(
                    "r",
                    "f",
                    "/@o",
                    hang_async.spec,
                    timeout=5.0,
                    cancel_event=threading.Event(),
                ),
                enforce_timeout=True,
            )
    assert not isinstance(outer_to.value, NodeTimeoutError)


async def test_worker_run_node_callable_sync_and_preset_guards() -> None:
    @node
    async def hang_async() -> str:
        await anyio.sleep(5.0)
        return "never"

    @node
    def hang_sync() -> str:
        time.sleep(5.0)
        return "never"

    @node
    def check_rem() -> float | None:
        return current_context().node.remaining_timeout()

    preset = threading.Event()
    preset.set()
    with pytest.raises(StreamletError, match="cancelled"):
        await run_node_callable(
            NodeCall("r", "f", "/@p", hang_async.spec, cancel_event=preset)
        )
    with pytest.raises(StreamletError, match="cancelled"):
        run_node_callable_sync(
            NodeCall("r", "f", "/@p", hang_sync.spec, cancel_event=preset)
        )

    ev_async_exp = threading.Event()
    with pytest.raises(NodeTimeoutError):
        await run_node_callable(
            NodeCall(
                "r", "f", "/@e", hang_sync.spec, timeout=0.0, cancel_event=ev_async_exp
            ),
            enforce_timeout=True,
        )
    assert ev_async_exp.is_set() is True

    ev_sync_exp = threading.Event()
    with pytest.raises(NodeTimeoutError):
        run_node_callable_sync(
            NodeCall(
                "r", "f", "/@e", hang_sync.spec, timeout=0.0, cancel_event=ev_sync_exp
            ),
            enforce_timeout=True,
        )
    assert ev_sync_exp.is_set() is True

    rem_val = run_node_callable_sync(
        NodeCall("r", "f", "/@r", check_rem.spec, timeout=2.5), enforce_timeout=True
    )
    assert rem_val is not None and 0.0 < rem_val <= 2.5


# --- Topic 11: mark_cached, tags, parallel/each events, validation DEBUG log ---


async def test_mark_cached_tags_parallel_each_events_and_validation_debug_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class CustomCacheMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            if call.spec.name == "cached_step":
                call.mark_cached()
                return "from-custom-cache"
            return await call_next(call)

    @node(name="cached_step", tags=("gpu", "llm"))
    def cached_step(x: int) -> str:
        return f"live:{x}"

    @node(tags="cpu")
    def fail_tagged(x: int) -> int:
        raise ValueError(f"bad:{x}")

    @node
    def inc(x: int) -> int:
        return x + 1

    bus = MemoryEventBus()
    tracker = RunTracker()
    rt = Runtime(
        middlewares=default_middlewares(before_retry=[CustomCacheMW()]),
        events=[bus, tracker],
    )
    flow = parallel(cached_step, inc)
    assert await rt.arun_with(flow, args=(3,), run_id="obs-1") == (
        "from-custom-cache",
        4,
    )
    evs = bus.get_events("obs-1")
    kinds = [ev.kind for ev in evs]
    assert "parallel.started" in kinds and "parallel.finished" in kinds
    p_fin = next(ev for ev in evs if ev.kind == "parallel.finished")
    assert (
        dict(p_fin.detail) == {"branches": 2, "status": "succeeded"}
        and p_fin.duration_ms is not None
    )
    c_start = next(
        ev for ev in evs if ev.kind == "node.started" and ev.node_name == "cached_step"
    )
    c_succ = next(
        ev
        for ev in evs
        if ev.kind == "node.succeeded" and ev.node_name == "cached_step"
    )
    assert c_start.detail["tags"] == ["gpu", "llm"] and c_succ.detail["tags"] == [
        "gpu",
        "llm",
    ]
    assert c_succ.detail["cached"] is True
    snap = await tracker.get_run("obs-1")
    assert snap is not None and snap.nodes["/p0/@cached_step"].cached is True
    assert snap.controls["/$parallel"].kind == "parallel.finished"

    # Failed tagged node carries tags; empty & non-empty each emit each.finished
    with pytest.raises(ValueError, match="bad:1"):
        await rt.arun_with(fail_tagged, args=(1,), run_id="obs-fail")
    f_ev = next(ev for ev in bus.get_events("obs-fail") if ev.kind == "node.failed")
    assert f_ev.detail["tags"] == ["cpu"]

    assert await rt.arun_with(each(inc), args=([],), run_id="obs-each-0") == []
    e0 = [ev for ev in bus.get_events("obs-each-0") if ev.kind == "each.finished"]
    assert len(e0) == 1 and dict(e0[0].detail) == {"total": 0, "status": "succeeded"}

    assert await rt.arun_with(each(inc), args=([1, 2],), run_id="obs-each-2") == [2, 3]
    e2 = [ev for ev in bus.get_events("obs-each-2") if ev.kind == "each.finished"]
    assert len(e2) == 1 and dict(e2[0].detail) == {"total": 2, "status": "succeeded"}


async def test_parallel_each_cancel_events_and_validation_debug_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bus = MemoryEventBus()
    rt = Runtime(events=[bus])

    # Cancelled & failed parallel/each emit terminal status
    @node
    async def slow_branch(x: int) -> int:
        await anyio.sleep(5.0)
        return x

    @node
    def boom_branch(x: int) -> int:
        raise ValueError(f"boom:{x}")

    @node
    async def boom_first(x: int) -> int:
        if x == 1:
            raise ValueError("boom:1")
        await anyio.sleep(5.0)
        return x

    with pytest.raises(ValueError, match="boom:1"):
        await rt.arun_with(parallel(boom_branch, slow_branch), args=(1,), run_id="p-f")
    pf = [ev for ev in bus.get_events("p-f") if ev.kind == "parallel.finished"]
    assert len(pf) == 1 and pf[0].detail["status"] == "failed"

    with pytest.raises(ValueError, match="boom:1"):
        await rt.arun_with(each(boom_first), args=([1, 2],), run_id="e-f")
    ef = [ev for ev in bus.get_events("e-f") if ev.kind == "each.finished"]
    assert len(ef) == 1 and ef[0].detail["status"] == "failed"

    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.03):
            await rt.arun_with(
                parallel(slow_branch, slow_branch), args=(1,), run_id="obs-pc"
            )
    pc = [ev for ev in bus.get_events("obs-pc") if ev.kind == "parallel.finished"]
    assert len(pc) == 1 and pc[0].detail["status"] == "cancelled"

    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.03):
            await rt.arun_with(each(slow_branch), args=([1, 2],), run_id="obs-ec")
    ec = [ev for ev in bus.get_events("obs-ec") if ev.kind == "each.finished"]
    assert len(ec) == 1 and ec[0].detail["status"] == "cancelled"

    # Unresolvable PEP 563 local annotation logs DEBUG on streamlet.validation
    caplog.set_level(logging.DEBUG, logger="streamlet.validation")

    class _LocalHidden:
        pass

    @node
    def with_missing_hint(x: _LocalHidden) -> int:
        return int(str(x))

    assert await Runtime().arun(with_missing_hint, "42") == 42
    assert any("Skipping unresolvable annotation" in r.message for r in caplog.records)


def test_remote_node_error_mixed_eg_opt_in_and_explicit_retryable_override() -> None:
    # 1. Mixed ExceptionGroup([ValueError, OutputValidationError]) with opt-in
    eg_mixed = ExcGroup("mixed", [ValueError("v"), OutputValidationError("o")])
    p_mixed = RetryPolicy(retry_on=(ValueError, OutputValidationError))
    assert p_mixed.should_retry(eg_mixed) is True
    assert (
        p_mixed.should_retry(ErrorRecord.from_exception(eg_mixed).to_exception())
        is True
    )
    assert (
        RetryPolicy(retry_on=(ValueError,)).should_retry(
            ErrorRecord.from_exception(eg_mixed).to_exception()
        )
        is False
    )

    # 2. Dual StreamletError ExceptionGroup([OutputValidationError, RoutingError])
    eg_two = ExcGroup("two", [OutputValidationError("o"), RoutingError("r")])
    p_two = RetryPolicy(retry_on=(OutputValidationError, RoutingError))
    assert p_two.should_retry(eg_two) is True
    assert p_two.should_retry(ErrorRecord.from_exception(eg_two).to_exception()) is True

    # 3. Explicit retryable=True overrides StreamletError default non-retryable
    local_ov = OutputValidationError("o", retryable=True)
    remote_ov_true = RemoteNodeError(
        ErrorRecord.from_exception(local_ov), retryable=True
    )
    assert RetryPolicy().should_retry(local_ov) is True
    assert RetryPolicy().should_retry(remote_ov_true) is True
    assert (
        RetryPolicy().should_retry(ErrorRecord.from_exception(local_ov).to_exception())
        is False
    )

    # 4. Remote FlowDefinitionError is NEVER retryable even with explicit retryable=True
    def_rec = ErrorRecord.from_exception(FlowDefinitionError("wiring"))
    assert RetryPolicy().should_retry(RemoteNodeError(def_rec, retryable=True)) is False
    assert (
        RetryPolicy(retry_on=(FlowDefinitionError,)).should_retry(
            RemoteNodeError(def_rec, retryable=True)
        )
        is False
    )

    # 5. Explicit retryable=False downgrades ordinary ValueError to non-retryable
    val_rec = ErrorRecord.from_exception(ValueError("hard"))
    assert (
        RetryPolicy().should_retry(RemoteNodeError(val_rec, retryable=False)) is False
    )
    assert RetryPolicy().should_retry(val_rec.to_exception()) is True


async def test_fallback_shared_run_id_subflow_isolated_from_primary_checkpoint() -> (
    None
):
    store = MemoryStore()
    tracker = RunTracker(store)
    cp = CheckpointMiddleware(store)
    rt = Runtime(
        store=store,
        middlewares=default_middlewares(before_retry=[cp]),
        events=[tracker],
    )
    seen_fb_paths: list[str] = []

    @node
    def sub_work(tag: str) -> str:
        return f"{tag}:{current_context().node.path}"

    async def async_fb(err: ErrorRecord) -> str:
        ctx = current_context()
        seen_fb_paths.append(ctx.node.path)
        assert err.matches(RuntimeError)
        return await rt.arun_with(sub_work, args=("from_fb",), run_id=ctx.run_id)

    @node(fallback=async_fb)
    async def primary_fail() -> str:
        rid = current_context().run_id
        _ = await rt.arun_with(sub_work, args=("from_primary",), run_id=rid)
        raise RuntimeError("primary-boom")

    out = await rt.arun_with(primary_fail, run_id="fb-iso-1")
    assert seen_fb_paths == ["/@primary_fail"]
    assert out == "from_fb:/@primary_fail/$fallback/sub0/@sub_work"

    snap = await tracker.get_run("fb-iso-1")
    assert snap is not None and snap.status == "succeeded"
    assert snap.nodes["/@primary_fail/sub0/@sub_work"].output == (
        "from_primary:/@primary_fail/sub0/@sub_work"
    )
    assert snap.nodes["/@primary_fail/$fallback/sub0/@sub_work"].output == (
        "from_fb:/@primary_fail/$fallback/sub0/@sub_work"
    )

    # Sync fallback also isolates shared run_id subflow under /$fallback/sub0
    def sync_fb(err: ErrorRecord) -> str:
        ctx = current_context()
        assert ctx.node.path == "/@sync_primary_fail" and err.matches(RuntimeError)
        with rt:
            return sub_work.run_with(args=("sync_fb",), run_id=ctx.run_id)

    @node(fallback=sync_fb)
    def sync_primary_fail() -> str:
        rid = current_context().run_id
        with rt:
            _ = sub_work.run_with(args=("sync_primary",), run_id=rid)
        raise RuntimeError("sync-boom")

    out_sync = await rt.arun_with(sync_primary_fail, run_id="fb-iso-sync")
    assert out_sync == "sync_fb:/@sync_primary_fail/$fallback/sub0/@sub_work"
