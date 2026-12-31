"""Storage backend, RunState, events/ package, and CheckpointMiddleware tests."""

from __future__ import annotations

import concurrent.futures
import copy
import logging
import pickle
import tracemalloc
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import anyio
import pytest
from pydantic import BaseModel

from streamlet import (
    ErrorRecord,
    RetryPolicy,
    RoutingError,
    RunState,
    Runtime,
    current_context,
    each,
    loop,
    node,
    parallel,
    route,
)
from streamlet.events import (
    ControlState,
    EventSink,
    FlowEvent,
    LoggingEventSink,
    MemoryEventBus,
    NodeState,
    RunSnapshot,
    RunTracker,
)
from streamlet.exceptions import InputValidationError
from streamlet.plugins import CheckpointMiddleware
from streamlet.runners import LocalRunner
from streamlet.runtime import default_middlewares
from streamlet.serializers import CloudPickleSerializer, JsonSerializer, Serializer
from streamlet.serializers import dumps as ser_dumps
from streamlet.serializers import loads as ser_loads
from streamlet.storage import MemoryStore, StateStore


class _CustomDictStore:
    """Zero-inheritance custom StateStore implementation for protocol tests."""

    def __init__(self, *, fail_on_set: bool = False) -> None:
        self.data: dict[str, dict[str, Any]] = {}
        self.fail_on_set = fail_on_set

    async def get(self, namespace: str, key: str) -> tuple[bool, Any]:
        bucket = self.data.get(namespace)
        if bucket is None or key not in bucket:
            return (False, None)
        return (True, bucket[key])

    async def set(self, namespace: str, key: str, value: Any) -> None:
        if self.fail_on_set:
            raise RuntimeError("store write failed")
        self.data.setdefault(namespace, {})[key] = value

    async def delete(self, namespace: str, key: str) -> None:
        bucket = self.data.get(namespace)
        if bucket is not None:
            bucket.pop(key, None)

    async def list_items(self, namespace: str) -> Mapping[str, Any]:
        return MappingProxyType(dict(self.data.get(namespace, {})))

    async def clear_namespace(self, namespace: str) -> None:
        self.data.pop(namespace, None)


class _SimplePayload(BaseModel):
    label: str
    score: int


async def test_memory_store_crud_none_cache_lru_readonly_thread_safety_and_pickle() -> (
    None
):
    store = MemoryStore(max_namespaces=2)
    assert isinstance(store, StateStore) and len(store) == 0

    with pytest.raises(ValueError, match="max_namespaces"):
        MemoryStore(max_namespaces=0)
    with pytest.raises(TypeError, match="max_namespaces"):
        MemoryStore(max_namespaces=True)

    assert await store.get("ns1", "missing") == (False, None)
    await store.set("ns1", "none_key", None)
    assert await store.get("ns1", "none_key") == (True, None)
    await store.set("ns1", "val", 42)
    assert await store.get("ns1", "val") == (True, 42)

    snap = await store.list_items("ns1")
    assert snap == {"none_key": None, "val": 42}
    with pytest.raises(TypeError):
        snap["val"] = 99  # type: ignore[index]
    assert await store.list_items("absent") == {}

    await store.set("ns2", "a", 1)
    assert await store.get("ns1", "val") == (True, 42)
    await store.set("ns3", "b", 2)
    assert len(store) == 2 and await store.get("ns2", "a") == (False, None)

    await store.delete("ns1", "none_key")
    await store.delete("ns3", "b")
    await store.delete("missing_ns", "x")
    await store.clear_namespace("ns1")
    assert len(store) == 0

    big_store = MemoryStore(max_namespaces=64)

    def _worker(i: int) -> None:
        anyio.run(big_store.set, f"ns-{i % 8}", f"k-{i}", i)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_worker, range(40)))
    assert len(big_store) == 8
    for cloned in (pickle.loads(pickle.dumps(big_store)), copy.deepcopy(big_store)):
        assert len(cloned) == 8 and await cloned.get("ns-0", "k-0") == (True, 0)


async def test_run_state_async_sync_none_distinction_and_custom_store() -> None:
    with pytest.raises(TypeError, match="StateStore"):
        RunState("not-store", "r1")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="run_id"):
        RunState(MemoryStore(), "   ")

    custom_store = _CustomDictStore()
    rt = Runtime(store=custom_store)
    assert rt.store is custom_store

    @node
    def write_sync(x: int) -> int:
        st = current_context().state
        assert st.run_id == current_context().run_id
        assert st.namespace == f"state:{st.run_id}" and "RunState(" in repr(st)
        assert st.get_sync("missing", "FALLBACK") == "FALLBACK"
        st.set_sync("orig", x)
        st.set_sync("explicit_none", None)
        st.set_sync("temp", "gone")
        st.delete_sync("temp")
        assert st.get_sync("explicit_none", "FALLBACK") is None
        assert set(st.keys_sync()) == {"orig", "explicit_none"}
        return x * 2

    @node
    async def read_async(val: int) -> dict[str, Any]:
        st = current_context().state
        orig = await st.get("orig")
        none_val = await st.get("explicit_none", "FALLBACK")
        missing_val = await st.get("absent", "FALLBACK")
        keys_before = await st.keys()
        await st.set("final", val + orig)
        await st.delete("explicit_none")
        return {
            "orig": orig,
            "val": val,
            "none_val": none_val,
            "missing_val": missing_val,
            "keys_before": sorted(keys_before),
            "keys_after": sorted(await st.keys()),
        }

    out = await rt.arun_with(write_sync >> read_async, args=(7,), run_id="state-run-1")
    assert out == {
        "orig": 7,
        "val": 14,
        "none_val": None,
        "missing_val": "FALLBACK",
        "keys_before": ["explicit_none", "orig"],
        "keys_after": ["final", "orig"],
    }

    @node
    def clear_in_sync() -> list[str]:
        st = current_context().state
        st.set_sync("a", 1)
        st.clear_sync()
        return st.keys_sync()

    @node
    async def clear_in_async() -> list[str]:
        st = current_context().state
        await st.set("b", 2)
        await st.clear()
        return await st.keys()

    assert await rt.arun(clear_in_sync) == [] and await rt.arun(clear_in_async) == []


async def test_run_state_concurrency_nested_arun_and_error_guards() -> None:
    shared_store = MemoryStore()
    tracker = RunTracker(shared_store)
    checkpoint = CheckpointMiddleware(shared_store)
    rt = Runtime(
        store=shared_store,
        middlewares=default_middlewares(before_retry=[checkpoint]),
        events=[tracker],
    )

    @node
    async def seed_state(x: int) -> int:
        await current_context().state.set("seed", x)
        return x

    @node
    async def branch_a(x: int) -> int:
        await current_context().state.set("from_a", x * 10)
        return int(await current_context().state.get("seed")) + 1

    @node
    def branch_b(x: int) -> int:
        return int(current_context().state.get_sync("seed")) + x

    @node
    async def join_state(a: int, b: int) -> tuple[int, int, int]:
        return (a, b, int(await current_context().state.get("from_a")))

    assert await rt.arun_with(
        seed_state >> parallel(branch_a, branch_b) >> join_state,
        args=(5,),
        run_id="iso-1",
    ) == (6, 10, 50)
    snap = await tracker.get_run("iso-1")
    assert snap is not None and snap.status == "succeeded" and len(snap.nodes) == 4

    @node
    async def read_shared() -> Any:
        return await current_context().state.get("parent_key")

    @node
    async def nested_shared_and_isolated() -> tuple[Any, Any]:
        ctx = current_context()
        await ctx.state.set("parent_key", "outer-val")
        with rt:
            shared = await read_shared.arun_with(run_id=ctx.run_id)
            isolated = await read_shared.arun()
        return (shared, isolated)

    assert await rt.arun(nested_shared_and_isolated) == ("outer-val", None)

    @node
    async def bad_sync_in_async() -> Any:
        return current_context().state.get_sync("k")

    with pytest.raises(RuntimeError, match=r"Cannot call ctx\.state\.get_sync\(\)"):
        await rt.arun(bad_sync_in_async)

    standalone_state = RunState(MemoryStore(), "standalone")
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as plain_pool:
        plain_pool.submit(standalone_state.set_sync, "k", 1).result()
        assert plain_pool.submit(standalone_state.get_sync, "k").result() == 1
    with pytest.raises(TypeError, match="state key must be a str"):
        await standalone_state.get(123)  # type: ignore[arg-type]

    @node
    async def touch_state() -> Any:
        return await current_context().state.get("k")

    with pytest.raises(RuntimeError, match="no StateStore configured"):
        await LocalRunner().arun(touch_state)


async def test_memory_store_lru_bounded_growth() -> None:
    store = MemoryStore(max_namespaces=64)
    rt = Runtime(store=store)

    @node
    async def write_once(i: int) -> int:
        await current_context().state.set("i", i)
        return int(await current_context().state.get("i"))

    for i in range(500):
        assert await rt.arun(write_once, i) == i
    assert len(store) == 64


async def test_events_all_13_kinds_bus_live_sse_replay_and_snapshot(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bus = MemoryEventBus(max_runs=10, max_buffer_size=128)
    tracker = RunTracker()
    log_sink = LoggingEventSink("streamlet.events_13", level=logging.INFO)
    assert isinstance(bus, EventSink) and isinstance(tracker, EventSink)
    assert isinstance(log_sink, EventSink)
    rt = Runtime(events=[bus, tracker, log_sink])
    assert tracker.store is rt.store

    tries = 0

    @node(retry=RetryPolicy(max_attempts=3, delay=0.005))
    async def flaky_fetch(x: int) -> int:
        nonlocal tries
        tries += 1
        await anyio.sleep(0.005)
        if tries == 1:
            raise ConnectionError("blip")
        return x

    @node(fallback=lambda err: f"fb:{err.node_name}")
    def score_or_fb(x: int) -> str:
        raise ValueError(f"down:{x}")

    @node
    def wrap_items(s: str) -> list[str]:
        return [s, s]

    @node
    def upper(s: str) -> str:
        return s.upper()

    @node
    def join_list(items: list[str]) -> str:
        return ",".join(items)

    flow = (
        flaky_fetch
        >> route({"go": score_or_fb}, key=lambda _: "go")
        >> wrap_items
        >> each(upper)
        >> loop(join_list, until=lambda s: bool(s), max_steps=2)
    )
    live_kinds: list[str] = []

    async def _subscriber() -> None:
        async with bus.subscribe("run-13", replay=True) as stream:
            async for ev in stream:
                live_kinds.append(ev.kind)

    with caplog.at_level(logging.INFO, logger="streamlet.events_13"):
        async with anyio.create_task_group() as tg:
            tg.start_soon(_subscriber)
            await anyio.sleep(0.005)
            out = await rt.arun_with(flow, args=(7,), run_id="run-13")
    assert out == "FB:SCORE_OR_FB,FB:SCORE_OR_FB"
    for expected in (
        "flow.started",
        "node.started",
        "node.retrying",
        "route.decided",
        "node.fallback",
        "each.started",
        "loop.step",
        "node.succeeded",
        "flow.succeeded",
    ):
        assert expected in live_kinds
    assert "event=flow.succeeded" in caplog.text

    # Late subscriber gets full replay and auto-terminates on terminal event
    late_kinds: list[str] = []
    async with bus.subscribe("run-13", replay=True) as stream:
        async for ev in stream:
            late_kinds.append(ev.kind)
    assert late_kinds == live_kinds

    snap = await tracker.get_run("run-13")
    assert snap is not None and snap.status == "succeeded" and snap.output == out
    assert snap.nodes["/s0/@flaky_fetch"].attempt == 2
    assert snap.nodes["/s1/r0/@score_or_fb"].status == "succeeded"
    assert snap.nodes["/s1/r0/@score_or_fb"].fallback_used is True
    assert snap.controls["/s1/$route"].detail["branch"] == "r0"
    assert snap.controls["/s3/$each"].detail["total"] == 2
    assert snap.controls["/s4/$loop"].detail["done"] is True
    assert RunSnapshot.from_dict(snap.to_dict()).run_id == "run-13"


async def test_events_failures_cancellations_rebind_lru_and_zero_alloc_hot_path() -> (
    None
):
    bus = MemoryEventBus(max_runs=3)
    tracker = RunTracker()
    s1, s2 = MemoryStore(), MemoryStore()
    rt1 = Runtime(store=s1, events=[bus, tracker])
    rt2 = rt1.override(store=s2)

    @node
    def identity(x: Any) -> Any:
        return x

    @node
    async def slow_cancel() -> int:
        await anyio.sleep(5.0)
        return 1

    # Control-flow failures (RoutingError & Each) persisted in RunSnapshot
    with pytest.raises(RoutingError):
        await rt1.arun_with(
            identity >> route({"ok": identity}), args=("bad",), run_id="r-route"
        )
    snap_rt = await tracker.get_run("r-route", store=s1)
    assert snap_rt is not None and snap_rt.status == "failed"
    assert snap_rt.error is not None and snap_rt.error.matches(RoutingError)

    with pytest.raises(InputValidationError):
        await rt2.arun_with(each(identity), args=("not-list",), run_id="r-each")
    snap_each = await tracker.get_run("r-each", store=s2)
    assert snap_each is not None and snap_each.status == "failed"
    assert snap_each.error is not None and snap_each.error.matches(InputValidationError)
    assert await tracker.get_run("r-each", store=s1) is None

    # Multi-store ambiguity raises clear RuntimeError when store= omitted
    with pytest.raises(RuntimeError, match="2 distinct stores"):
        await tracker.get_run("r-route")

    # Cancellation emits shielded node.cancelled + flow.cancelled
    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.02):
            await rt1.arun_with(slow_cancel, run_id="r-can")
    snap_can = await tracker.get_run("r-can", store=s1)
    assert snap_can is not None and snap_can.status == "cancelled"
    assert snap_can.nodes["/@slow_cancel"].status == "cancelled"
    assert [e.kind for e in bus.get_events("r-can")] == [
        "flow.started",
        "node.started",
        "node.cancelled",
        "flow.cancelled",
    ]

    # Shielded cancel ignores buggy sink errors without masking cancellation
    class BrokenCancelSink:
        async def emit(self, event: FlowEvent) -> None:
            if event.kind.endswith(".cancelled"):
                raise RuntimeError("sink exploded on cancel")

    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.02):
            await Runtime(events=BrokenCancelSink()).arun(slow_cancel)

    # Bus LRU eviction & clear_run & hot-path 0-allocation when events=None
    for i in range(5):
        await rt1.arun_with(identity, args=(i,), run_id=f"lru-{i}")
    assert bus.get_events("lru-0") == () and len(bus.get_events("lru-4")) > 0
    bus.clear_run("lru-4")
    assert bus.get_events("lru-4") == ()

    rt_no_events = Runtime()
    tracemalloc.start()
    before = tracemalloc.take_snapshot()
    for i in range(50):
        assert await rt_no_events.arun(identity, i) == i
    after = tracemalloc.take_snapshot()
    tracemalloc.stop()
    assert not [
        d for d in after.compare_to(before, "filename") if "streamlet/events" in str(d)
    ]


async def test_checkpoint_no_fallback_cache_version_args_and_timeout_stability() -> (
    None
):
    with pytest.raises(TypeError, match="StateStore"):
        CheckpointMiddleware(store="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="namespace_prefix"):
        CheckpointMiddleware(namespace_prefix="")
    with pytest.raises(TypeError, match="key_fn"):
        CheckpointMiddleware(key_fn="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="version"):
        CheckpointMiddleware(version=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="include_args"):
        CheckpointMiddleware(include_args="yes")  # type: ignore[arg-type]

    cp = CheckpointMiddleware()
    tracker = RunTracker()
    rt = Runtime(
        middlewares=default_middlewares(before_retry=[cp]),
        events=[tracker],
    )
    assert cp.store is rt.store

    fail_primary = True
    primary_calls = 0

    @node(
        timeout=1.0,
        retry=RetryPolicy(max_attempts=2, delay=0.0),
        fallback=lambda err: f"degraded:{err.attempts}",
    )
    def api_step(x: int) -> str:
        nonlocal primary_calls
        primary_calls += 1
        if fail_primary:
            raise ConnectionError("down")
        return f"fresh:{x}"

    # Fallback result is NEVER cached by CheckpointMiddleware
    assert await rt.arun_with(api_step, args=(7,), run_id="cp-fb") == "degraded:2"
    assert primary_calls == 2
    fail_primary = False
    assert await rt.arun_with(api_step, args=(7,), run_id="cp-fb") == "fresh:7"
    assert primary_calls == 3

    # Increasing timeout/retry/tags does NOT invalidate checkpoint!
    tuned_api = api_step.with_options(timeout=30.0, retry=5, tags="fast")
    assert await rt.arun_with(tuned_api, args=(7,), run_id="cp-fb") == "fresh:7"
    assert primary_calls == 3
    snap = await tracker.get_run("cp-fb")
    assert snap is not None and snap.nodes["/@api_step"].cached is True

    # version= and include_args=True differentiate checkpoint keys
    calls_v = 0

    @node
    def compute(x: int) -> int:
        nonlocal calls_v
        calls_v += 1
        return x * 10

    st = MemoryStore()
    rt_v1 = Runtime(
        store=st,
        middlewares=default_middlewares(
            before_retry=[CheckpointMiddleware(version="v1", include_args=True)]
        ),
    )
    rt_v2 = Runtime(
        store=st,
        middlewares=default_middlewares(
            before_retry=[CheckpointMiddleware(version="v2", include_args=True)]
        ),
    )
    assert await rt_v1.arun_with(compute, args=(2,), run_id="r-va") == 20
    assert await rt_v1.arun_with(compute, args=(2,), run_id="r-va") == 20
    assert await rt_v1.arun_with(compute, args=(3,), run_id="r-va") == 30
    assert await rt_v2.arun_with(compute, args=(2,), run_id="r-va") == 20
    assert calls_v == 3


async def test_serializers_json_default_and_events_json_roundtrip() -> None:
    cp_ser = CloudPickleSerializer()
    assert isinstance(cp_ser, Serializer)
    assert cp_ser.loads(cp_ser.dumps(lambda x: x * 7))(6) == 42
    assert ser_loads(ser_dumps({"k": [1, 2, 3]})) == {"k": [1, 2, 3]}
    with pytest.raises(TypeError, match="bytes"):
        cp_ser.loads("not-bytes")  # type: ignore[arg-type]

    json_ser = JsonSerializer(
        default=lambda o: (
            o.model_dump(mode="json") if isinstance(o, BaseModel) else str(o)
        )
    )
    assert isinstance(json_ser, Serializer)
    raw = json_ser.dumps({"user": "张伟", "item": _SimplePayload(label="a", score=9)})
    assert json_ser.loads(raw) == {"user": "张伟", "item": {"label": "a", "score": 9}}
    assert b"\\u5f20" in JsonSerializer(ensure_ascii=True).dumps({"user": "张伟"})

    plain_js = JsonSerializer()
    with pytest.raises(ValueError):
        plain_js.dumps({"bad": float("nan")})
    with pytest.raises(TypeError):
        plain_js.dumps({"bad": {1, 2}})
    with pytest.raises(TypeError, match="bytes"):
        plain_js.loads("not-bytes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="encoding"):
        JsonSerializer(encoding="  ")
    with pytest.raises(LookupError):
        JsonSerializer(encoding="no-such-codec-xyz")

    bus = MemoryEventBus()
    tracker = RunTracker()

    @node
    def ok_payload(x: int) -> dict[str, Any]:
        return {"val": x, "nan": float("nan"), "pair": (1, 2)}

    rt = Runtime(events=[bus, tracker])
    await rt.arun_with(ok_payload, args=(5,), run_id="json-ok")
    for ev in bus.get_events("json-ok"):
        restored = FlowEvent.from_dict(plain_js.loads(plain_js.dumps(ev.to_dict())))
        assert restored.kind == ev.kind and restored.run_id == ev.run_id
    snap = await tracker.get_run("json-ok")
    assert snap is not None
    restored_snap = RunSnapshot.from_dict(
        plain_js.loads(plain_js.dumps(snap.to_dict()))
    )
    assert restored_snap.nodes["/@ok_payload"].output == {
        "val": 5,
        "nan": "nan",
        "pair": [1, 2],
    }


async def test_events_validation_guards_and_error_record_cycles() -> None:
    with pytest.raises(TypeError, match="StateStore"):
        RunTracker(store="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="namespace_prefix"):
        RunTracker(namespace_prefix="  ")
    with pytest.raises(TypeError, match="record_output"):
        RunTracker(record_output="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="logger_name"):
        LoggingEventSink(logger_name=" ")
    with pytest.raises(TypeError, match="level"):
        LoggingEventSink(level=True)
    with pytest.raises(RuntimeError, match="no StateStore bound"):
        await RunTracker().get_run("missing")
    with pytest.raises(RuntimeError, match="no StateStore bound"):
        await CheckpointMiddleware().clear_run("missing")

    # ErrorRecord.from_dict cycle detection (both dict & MappingProxyType) + DAG sharing
    self_cause: dict[str, Any] = {
        "type_name": "builtins.ValueError",
        "type_mro": ["builtins.ValueError"],
        "message": "loop",
    }
    self_cause["cause"] = self_cause
    with pytest.raises(ValueError):
        ErrorRecord.from_dict(self_cause)

    proxy_target: dict[str, Any] = {
        "type_name": "builtins.ValueError",
        "type_mro": ["builtins.ValueError"],
        "message": "proxy-loop",
    }
    mp = MappingProxyType(proxy_target)
    proxy_target["cause"] = mp
    with pytest.raises(ValueError):
        ErrorRecord.from_dict(mp)

    shared = {
        "type_name": "builtins.KeyError",
        "type_mro": ["builtins.KeyError"],
        "message": "k",
    }
    parsed = ErrorRecord.from_dict(
        {
            "type_name": "builtins.ExceptionGroup",
            "type_mro": ["builtins.ExceptionGroup"],
            "message": "dag",
            "sub_errors": [shared, shared],
        }
    )
    assert len(parsed.sub_errors) == 2 and parsed.sub_errors[0] == parsed.sub_errors[1]

    with pytest.raises(TypeError):
        ErrorRecord.from_dict("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ErrorRecord.from_dict({"type_name": 1, "type_mro": [], "message": "x"})
    with pytest.raises(TypeError):
        NodeState.from_dict("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        FlowEvent.from_dict("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ControlState.from_dict("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        RunSnapshot.from_dict("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        NodeState.from_dict(
            {
                "run_id": "r",
                "node_path": "/",
                "node_name": "n",
                "status": "suspended",
                "attempt": 1,
            }
        )


async def test_checkpoint_standalone_clear_key_fn_and_events_bus_extras() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    # Standalone CheckpointMiddleware directly on LocalRunner + clear_run + multi-store
    cp_standalone = CheckpointMiddleware(key_fn=lambda c: f"k:{c.args}")
    assert cp_standalone.store is None
    with pytest.raises(RuntimeError, match="has no StateStore"):
        await LocalRunner(middlewares=(cp_standalone,)).arun(inc, (1,))
    s1, s2 = MemoryStore(), MemoryStore()
    assert (
        await LocalRunner(middlewares=(cp_standalone,), store=s1).arun(
            inc, (5,), run_id="c1"
        )
        == 6
    )
    assert cp_standalone.store is s1
    await cp_standalone.clear_run("c1")
    assert (
        await LocalRunner(middlewares=(cp_standalone,), store=s2).arun(
            inc, (5,), run_id="c2"
        )
        == 6
    )
    assert cp_standalone.store is None
    with pytest.raises(RuntimeError, match="2 distinct stores"):
        await cp_standalone.clear_run("c2")
    await cp_standalone.clear_run("c2", store=s2)
    with pytest.raises(TypeError, match="StateStore"):
        await cp_standalone.clear_run("c2", store="bad")  # type: ignore[arg-type]

    # RunTracker direct emit, clear_run, record_output=False & global bus subscribe
    tr = RunTracker(s1, record_output=False)
    bus = MemoryEventBus()
    rt = Runtime(store=s1, events=[bus, tr])
    assert await rt.arun_with(inc, args=(9,), run_id="r-no-out") == 10
    snap = await tr.get_run("r-no-out")
    assert (
        snap is not None and snap.output is None and snap.nodes["/@inc"].output is None
    )
    await tr.clear_run("r-no-out")
    assert await tr.get_run("r-no-out") is None

    ev = FlowEvent(kind="flow.started", run_id="direct-1", flow_name="f", timestamp=1.0)
    await tr.emit(ev)
    assert (await tr.get_run("direct-1")) is not None

    seen_global: list[str] = []
    async with bus.subscribe(None, replay=True) as stream:
        async for item in stream:
            seen_global.append(item.kind)
            if item.kind == "flow.succeeded":
                break
    assert "flow.started" in seen_global and "flow.succeeded" in seen_global
