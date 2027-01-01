"""Storage backend, RunState, events, RunTracker, and CheckpointMiddleware tests."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import tracemalloc
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import anyio
import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from streamlet import (
    ErrorRecord,
    FlowDefinitionError,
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
from streamlet.events import EventSink, FlowEvent, NodeState, RunSnapshot, RunTracker
from streamlet.exceptions import InputValidationError
from streamlet.plugins import CheckpointMiddleware
from streamlet.storage import MemoryStore, StateStore


class _CustomDictStore:
    """Zero-inheritance custom StateStore implementation for protocol tests."""

    def __init__(self) -> None:
        self.data: dict[str, dict[str, Any]] = {}

    async def get(self, namespace: str, key: str) -> tuple[bool, Any]:
        bucket = self.data.get(namespace)
        if bucket is None or key not in bucket:
            return (False, None)
        return (True, bucket[key])

    async def set(self, namespace: str, key: str, value: Any) -> None:
        self.data.setdefault(namespace, {})[key] = value

    async def delete(self, namespace: str, key: str) -> None:
        bucket = self.data.get(namespace)
        if bucket is not None:
            bucket.pop(key, None)

    async def list_items(self, namespace: str) -> Mapping[str, Any]:
        return MappingProxyType(dict(self.data.get(namespace, {})))

    async def clear_namespace(self, namespace: str) -> None:
        self.data.pop(namespace, None)


class _JsonOnlyStore:
    """JSON-text-only StateStore simulating Redis/SQLite."""

    def __init__(self) -> None:
        self.data: dict[str, dict[str, str]] = {}

    async def get(self, namespace: str, key: str) -> tuple[bool, Any]:
        raw = self.data.get(namespace, {}).get(key)
        return (False, None) if raw is None else (True, json.loads(raw))

    async def set(self, namespace: str, key: str, value: Any) -> None:
        self.data.setdefault(namespace, {})[key] = json.dumps(value)

    async def delete(self, namespace: str, key: str) -> None:
        self.data.get(namespace, {}).pop(key, None)

    async def list_items(self, namespace: str) -> Mapping[str, Any]:
        items = self.data.get(namespace, {})
        return MappingProxyType({k: json.loads(v) for k, v in items.items()})

    async def clear_namespace(self, namespace: str) -> None:
        self.data.pop(namespace, None)


class _Score(BaseModel):
    value: int


class _Opaque:
    def __repr__(self) -> str:
        return "<Opaque>"


async def test_memory_store_crud_none_cache_optional_lru_and_thread_safety() -> None:
    store = MemoryStore(max_namespaces=2)
    assert isinstance(store, StateStore)
    assert not hasattr(store, "__len__")
    assert bool(store) is True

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

    # LRU eviction: touching ns1 keeps ns1 and evicts ns2 when ns3 arrives
    await store.set("ns2", "a", 1)
    assert await store.get("ns1", "val") == (True, 42)
    await store.set("ns3", "b", 2)
    assert await store.get("ns2", "a") == (False, None)
    assert await store.get("ns1", "val") == (True, 42)

    await store.delete("ns1", "none_key")
    await store.delete("ns3", "b")
    await store.delete("missing_ns", "x")
    await store.clear_namespace("ns1")
    assert await store.list_items("ns1") == {}

    # Default MemoryStore is unbounded and thread-safe
    unbounded = MemoryStore()

    def _worker(i: int) -> None:
        anyio.run(unbounded.set, f"ns-{i % 8}", f"k-{i}", i)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_worker, range(40)))
    assert await unbounded.get("ns-0", "k-0") == (True, 0)


async def test_run_state_async_sync_none_distinction_and_custom_store() -> None:
    custom_store = _CustomDictStore()
    rt = Runtime(store=custom_store)
    assert rt.store is custom_store

    @node
    def write_sync(x: int) -> int:
        st = current_context().state
        assert st.run_id == current_context().run_id
        assert st.store is custom_store and "RunState(" in repr(st)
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


async def test_run_state_concurrency_shared_child_and_bridge_guards() -> None:
    shared_store = MemoryStore()
    tracker = RunTracker(shared_store)
    checkpoint = CheckpointMiddleware(shared_store)
    rt = Runtime(store=shared_store, middlewares=[checkpoint], events=[tracker])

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
        shared = await rt.arun_with(read_shared, state=ctx.state)
        isolated = await rt.arun(read_shared)
        return (shared, isolated)

    assert await rt.arun(nested_shared_and_isolated) == ("outer-val", None)

    @node
    async def bad_sync_in_async() -> Any:
        return current_context().state.get_sync("k")

    with pytest.raises(RuntimeError, match="event loop thread"):
        await rt.arun(bad_sync_in_async)

    standalone = RunState(MemoryStore(), "standalone")
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as plain_pool:
        plain_pool.submit(standalone.set_sync, "k", 1).result()
        assert plain_pool.submit(standalone.get_sync, "k").result() == 1


async def test_events_all_10_kinds_and_run_tracker_snapshot() -> None:
    store = MemoryStore()
    tracker = RunTracker(store)
    captured: list[FlowEvent] = []

    class CaptureSink:
        async def emit(self, event: FlowEvent) -> None:
            captured.append(event)

    assert isinstance(tracker, EventSink) and isinstance(CaptureSink(), EventSink)
    rt = Runtime(store=store, events=[CaptureSink(), tracker])

    tries = 0

    @node(retry=RetryPolicy(max_attempts=3, delay=0.0))
    async def flaky_fetch(x: int) -> int:
        nonlocal tries
        tries += 1
        if tries == 1:
            raise ConnectionError("blip")
        return x

    @node(fallback=lambda err: f"fb:{err.node_name}")
    def score_or_fb(x: int) -> str:
        raise ValueError(f"down:{x}")

    @node
    def upper(s: str) -> str:
        return s.upper()

    flow = (
        flaky_fetch
        >> route({"go": score_or_fb}, key=lambda _: "go")
        >> loop(upper, until=lambda s: bool(s), max_steps=2)
    )
    out = await rt.arun_with(flow, args=(7,), run_id="run-10")
    assert out == "FB:SCORE_OR_FB"

    kinds = [ev.kind for ev in captured]
    for expected in (
        "flow.started",
        "node.started",
        "node.retrying",
        "node.fallback",
        "node.succeeded",
        "flow.succeeded",
    ):
        assert expected in kinds

    snap = await tracker.get_run("run-10")
    assert snap is not None and snap.status == "succeeded" and snap.output == out
    assert snap.nodes["/s0/@flaky_fetch"].attempt == 2
    assert snap.nodes["/s1/r0/@score_or_fb"].fallback_used is True

    # record_output=False suppresses output storage
    tr_no_out = RunTracker(store, record_output=False)
    await Runtime(store=store, events=[tr_no_out]).arun_with(
        upper, args=("hi",), run_id="r-no-out"
    )
    snap_no = await tr_no_out.get_run("r-no-out")
    assert snap_no is not None and snap_no.output is None
    assert snap_no.nodes["/@upper"].output is None
    await tr_no_out.clear_run("r-no-out")
    assert await tr_no_out.get_run("r-no-out") is None


async def test_events_failures_cancellations_and_zero_alloc_hot_path() -> None:
    store = MemoryStore()
    tracker = RunTracker(store)
    captured: list[FlowEvent] = []

    class CaptureSink:
        async def emit(self, event: FlowEvent) -> None:
            captured.append(event)

    rt = Runtime(store=store, events=[CaptureSink(), tracker])

    @node
    def identity(x: Any) -> Any:
        return x

    @node
    async def slow_cancel() -> int:
        await anyio.sleep(5.0)
        return 1

    with pytest.raises(RoutingError):
        await rt.arun_with(
            identity >> route({"ok": identity}), args=("bad",), run_id="r-route"
        )
    snap_rt = await tracker.get_run("r-route")
    assert snap_rt is not None and snap_rt.status == "failed"
    assert snap_rt.error is not None and snap_rt.error.type_name.endswith(
        "RoutingError"
    )

    with pytest.raises(InputValidationError):
        await rt.arun_with(each(identity), args=("not-list",), run_id="r-each")
    snap_each = await tracker.get_run("r-each")
    assert snap_each is not None and snap_each.status == "failed"

    captured.clear()
    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.02):
            await rt.arun_with(slow_cancel, run_id="r-can")
    snap_can = await tracker.get_run("r-can")
    assert snap_can is not None and snap_can.status == "cancelled"
    assert snap_can.nodes["/@slow_cancel"].status == "cancelled"
    assert [e.kind for e in captured] == [
        "flow.started",
        "node.started",
        "node.cancelled",
        "flow.cancelled",
    ]

    # Hot-path 0-allocation in events.py when events=()
    rt_no_events = Runtime()
    tracemalloc.start()
    before = tracemalloc.take_snapshot()
    for i in range(40):
        assert await rt_no_events.arun(identity, i) == i
    after = tracemalloc.take_snapshot()
    tracemalloc.stop()
    assert not [
        d for d in after.compare_to(before, "filename") if "streamlet/events" in str(d)
    ]


async def test_event_sink_exception_isolation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Migrated proving-ground test: buggy sink logs warning without breaking run."""

    class _CustomBaseAbort(BaseException):
        pass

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
    rt_single = Runtime(events=[FailingSink(RuntimeError("sink down"))])
    assert await rt_single.arun(ok_node, 10) == 11
    with pytest.raises(ValueError, match="biz:5"):
        await rt_single.arun(bad_node, 5)
    assert any("FailingSink failed on" in r.message for r in caplog.records)

    store = MemoryStore()
    tracker = RunTracker(store)
    rt_multi = Runtime(store=store, events=[FailingSink(RuntimeError("boom")), tracker])
    assert await rt_multi.arun_with(ok_node, args=(7,), run_id="r-iso") == 8
    snap = await tracker.get_run("r-iso")
    assert snap is not None and snap.status == "succeeded" and snap.output == 8

    # BaseException must NOT be swallowed
    rt_base = Runtime(events=[FailingSink(_CustomBaseAbort("fatal"))])
    with pytest.raises(_CustomBaseAbort, match="fatal"):
        await rt_base.arun(ok_node, 1)


async def test_type_adapter_json_roundtrip_and_json_only_store_p3() -> None:
    """Ported P3 + migrated rerun clean-namespace test over JSON-only store."""
    err = ErrorRecord.from_exception(
        ValueError("bad"), attempts=2, node_name="n", node_path="/@n"
    )
    node_st = NodeState(
        node_path="/@n", node_name="n", status="failed", attempt=2, error=err
    )
    snap_in = RunSnapshot(
        run_id="r1",
        flow_name="f",
        status="failed",
        error=err,
        nodes={
            "/@n": node_st,
            "/@m": NodeState("/@m", "m", "succeeded", output=_Score(value=3)),
            "/@o": NodeState("/@o", "o", "succeeded", output=_Opaque()),
        },
    )
    snap_adapter = TypeAdapter(RunSnapshot)
    wire = json.loads(
        json.dumps(snap_adapter.dump_python(snap_in, mode="json", fallback=repr))
    )
    snap_back = snap_adapter.validate_python(wire)
    assert isinstance(snap_back.nodes["/@n"], NodeState)
    assert snap_back.nodes["/@m"].output == {"value": 3}
    assert snap_back.nodes["/@o"].output == "<Opaque>"

    ev = FlowEvent(
        kind="node.failed",
        run_id="r1",
        flow_name="f",
        timestamp=1.5,
        node_path="/@n",
        node_name="n",
        detail={"started_at": 1.0},
        error=err,
    )
    ev_adapter = TypeAdapter(FlowEvent)
    ev_wire = ev_adapter.dump_python(ev, mode="json")
    assert ev_adapter.validate_python(ev_wire) == ev
    with pytest.raises(ValidationError):
        ev_adapter.validate_python({**ev_wire, "kind": "parallel.started"})

    # End-to-end RunTracker over JSON-only store + clean rerun (no ghost nodes)
    store = _JsonOnlyStore()
    tracker = RunTracker(store)
    rt = Runtime(store=store, events=[tracker])
    calls = 0

    @node(retry=RetryPolicy(max_attempts=2, delay=0.0))
    def score(x: int) -> _Score:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("first")
        return _Score(value=x)

    @node(fallback=lambda: "fb")
    def broken(s: _Score) -> str:
        raise RuntimeError("down")

    await rt.arun_with(score >> broken, args=(4,), run_id="job-1")
    snap = await tracker.get_run("job-1")
    assert snap is not None and snap.status == "succeeded" and snap.output == "fb"
    assert snap.nodes["/s0/@score"].attempt == 2
    assert snap.nodes["/s0/@score"].output == {"value": 4}
    assert snap.nodes["/s1/@broken"].fallback_used is True

    # Rerun same run_id with different flow clears stale ghost nodes
    await rt.arun_with(score, args=(5,), run_id="job-1")
    snap2 = await tracker.get_run("job-1")
    assert snap2 is not None and set(snap2.nodes) == {"/@score"}


async def test_checkpoint_middleware_explicit_store_key_fn_and_no_fallback_cache() -> (
    None
):
    store = MemoryStore()
    rt = Runtime(store=store, middlewares=[CheckpointMiddleware()])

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

    # Fallback result is NEVER cached
    assert await rt.arun_with(api_step, args=(7,), run_id="cp-fb") == "degraded:2"
    assert primary_calls == 2
    fail_primary = False
    assert await rt.arun_with(api_step, args=(7,), run_id="cp-fb") == "fresh:7"
    assert primary_calls == 3

    # Cache hit skips execution even after tuning timeout/retry/tags
    tuned_api = api_step.with_options(timeout=30.0, retry=5, tags="fast")
    assert await rt.arun_with(tuned_api, args=(7,), run_id="cp-fb") == "fresh:7"
    assert primary_calls == 3

    # Clearing via store.clear_namespace invalidates checkpoint
    await store.clear_namespace("checkpoint:cp-fb")
    assert await rt.arun_with(api_step, args=(7,), run_id="cp-fb") == "fresh:7"
    assert primary_calls == 4

    # Custom key_fn + explicit separate store (uses `is not None`, never truthiness)
    cp_store = MemoryStore()
    k_calls = 0

    @node
    def compute(x: int) -> int:
        nonlocal k_calls
        k_calls += 1
        return x * 10

    rt_key = Runtime(
        middlewares=[
            CheckpointMiddleware(cp_store, key_fn=lambda c: f"{c.node_path}:{c.args}")
        ]
    )
    assert await rt_key.arun_with(compute, args=(2,), run_id="r-k") == 20
    assert await rt_key.arun_with(compute, args=(2,), run_id="r-k") == 20
    assert await rt_key.arun_with(compute, args=(3,), run_id="r-k") == 30
    assert k_calls == 2
    assert await rt_key.store.list_items("checkpoint:r-k") == {}
    assert len(await cp_store.list_items("checkpoint:r-k")) == 2
    _ = FlowDefinitionError("unused")


async def test_error_record_output_excludes_exception_and_started_at_stable() -> None:
    store = _JsonOnlyStore()
    tracker = RunTracker(store)
    observed_starts: list[tuple[str, float | None]] = []

    class SnapshotObserver:
        async def emit(self, event: FlowEvent) -> None:
            await tracker.emit(event)
            if event.kind.startswith("node."):
                snap = await tracker.get_run(event.run_id)
                assert snap is not None
                ns = snap.nodes[event.node_path or ""]
                observed_starts.append((event.kind, ns.started_at))

    @node(
        retry=RetryPolicy(max_attempts=2, delay=0.015),
        fallback=lambda err: err,
    )
    async def fail_to_record(x: int) -> Any:
        await anyio.sleep(0.01)
        raise ValueError(f"bad:{x}")

    rt = Runtime(store=store, events=[SnapshotObserver()])
    out = await rt.arun_with(fail_to_record, args=(1,), run_id="r-er-out")
    assert isinstance(out, ErrorRecord) and out.exception is not None

    # L3: started_at stays identical across started/retrying/fallback/succeeded
    assert [k for k, _ in observed_starts] == [
        "node.started",
        "node.retrying",
        "node.fallback",
        "node.succeeded",
    ]
    starts = {ts for _, ts in observed_starts}
    assert len(starts) == 1 and next(iter(starts)) is not None

    # L2: ErrorRecord returned as Any output never serializes 'exception'
    raw_trace = json.dumps(store.data["trace:r-er-out"])
    assert '"exception"' not in raw_trace
    ev_out = FlowEvent(
        kind="node.succeeded",
        run_id="r-er-out",
        flow_name="f",
        timestamp=1.0,
        node_path="/@fail_to_record",
        node_name="fail_to_record",
        detail={"output": [out]},
    )
    ev_wire = TypeAdapter(FlowEvent).dump_python(ev_out, mode="json", fallback=repr)
    assert '"exception"' not in json.dumps(ev_wire)


async def test_hanging_event_sink_does_not_starve_run_tracker_on_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-sink cancel budget ensures a hung sink never starves RunTracker."""
    real_move_on_after = anyio.move_on_after
    seen_delays: list[float | None] = []

    def _fast_move_on_after(
        delay: float | None, shield: bool = False
    ) -> anyio.CancelScope:
        seen_delays.append(delay)
        capped = 0.05 if delay is not None and delay > 0.05 else delay
        return real_move_on_after(capped, shield=shield)

    monkeypatch.setattr(anyio, "move_on_after", _fast_move_on_after)

    class HangingSink:
        async def emit(self, event: FlowEvent) -> None:
            if event.kind.endswith(".cancelled"):
                await anyio.sleep(10.0)

    @node
    async def slow_step() -> int:
        await anyio.sleep(10.0)
        return 1

    store = MemoryStore()
    tracker = RunTracker(store)
    rt = Runtime(store=store, events=[HangingSink(), tracker])

    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.02):
            await rt.arun_with(slow_step, run_id="r-hang-cancel")

    snap = await tracker.get_run("r-hang-cancel")
    assert snap is not None
    assert snap.status == "cancelled"
    assert snap.nodes["/@slow_step"].status == "cancelled"
    assert len(seen_delays) == 4
    assert all(d is not None and d > 0.05 for d in seen_delays)
