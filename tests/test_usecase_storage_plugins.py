"""Storage backend, RunState (ctx.state), and stateful middleware tests."""

from __future__ import annotations

import concurrent.futures
import copy
import gc
import pickle
import weakref
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import anyio
import pytest

from streamlet import (
    ErrorRecord,
    Flow,
    RetryPolicy,
    RunState,
    Runtime,
    current_context,
    each,
    node,
    parallel,
)
from streamlet.exceptions import FlowControlSignal, RetryExhaustedError
from streamlet.plugins import (
    CheckpointMiddleware,
    Middleware,
    NodeCall,
    NodeState,
    RunTrackerMiddleware,
)
from streamlet.runners import LocalRunner
from streamlet.runtime import default_middlewares
from streamlet.serializers import (
    CloudPickleSerializer,
    JsonSerializer,
    Serializer,
)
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


async def test_memory_store_crud_none_cache_lru_readonly_thread_safety_and_pickle() -> (
    None
):
    store = MemoryStore(max_namespaces=2)
    assert isinstance(store, StateStore)
    assert len(store) == 0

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
    assert len(store) == 2
    assert await store.get("ns1", "val") == (True, 42)
    await store.set("ns3", "b", 2)
    assert len(store) == 2
    assert await store.get("ns2", "a") == (False, None)
    assert await store.get("ns1", "val") == (True, 42)
    assert await store.get("ns3", "b") == (True, 2)

    await store.delete("ns1", "none_key")
    assert len(store) == 2
    assert await store.get("ns1", "none_key") == (False, None)
    await store.delete("ns3", "b")
    assert len(store) == 1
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
        assert len(cloned) == 8
        assert await cloned.get("ns-0", "k-0") == (True, 0)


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
        assert st.namespace == f"state:{st.run_id}"
        assert "RunState(" in repr(st)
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
        keys_after = await st.keys()
        return {
            "orig": orig,
            "val": val,
            "none_val": none_val,
            "missing_val": missing_val,
            "keys_before": sorted(keys_before),
            "keys_after": sorted(keys_after),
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
    assert "state:state-run-1" in custom_store.data
    assert custom_store.data["state:state-run-1"] == {"orig": 7, "final": 21}

    # clear() and clear_sync() wipe the run namespace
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

    assert await rt.arun(clear_in_sync) == []
    assert await rt.arun(clear_in_async) == []


async def test_run_state_concurrency_subflow_isolation_and_error_guards() -> None:
    shared_store = MemoryStore()
    tracker = RunTrackerMiddleware(shared_store)
    checkpoint = CheckpointMiddleware(shared_store)
    rt = Runtime(
        store=shared_store,
        middlewares=default_middlewares(before_retry=[tracker, checkpoint]),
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
        from_a = await current_context().state.get("from_a")
        return (a, b, int(from_a))

    # Parallel + tracker + checkpoint share one store without namespace collision
    assert await rt.arun_with(
        seed_state >> parallel(branch_a, branch_b) >> join_state,
        args=(5,),
        run_id="iso-1",
    ) == (6, 10, 50)
    assert len(await tracker.get_run("iso-1")) == 4

    # Returned dynamic Flow shares parent run_id & ctx.state
    @node
    async def read_shared() -> Any:
        return await current_context().state.get("parent_key")

    @node
    async def return_subflow() -> Flow[Any]:
        await current_context().state.set("parent_key", "shared-val")
        return read_shared

    assert await rt.arun(return_subflow) == "shared-val"

    # Calling await subflow.arun(...) opens a fresh run_id with isolated ctx.state
    @node
    async def nested_arun_caller() -> tuple[Any, Any]:
        ctx = current_context()
        await ctx.state.set("parent_key", "outer-only")
        inner_seen = await rt.arun(read_shared)
        return (await ctx.state.get("parent_key"), inner_seen)

    assert await rt.arun(nested_arun_caller) == ("outer-only", None)

    # Calling *_sync inside an async node raises clear RuntimeError
    @node
    async def bad_sync_in_async() -> Any:
        return current_context().state.get_sync("k")

    with pytest.raises(
        RuntimeError,
        match=r"Cannot call ctx\.state\.get_sync\(\) from an async event-loop thread",
    ):
        await rt.arun(bad_sync_in_async)

    # Standalone sync thread (e.g. remote worker) falls back via anyio.run
    standalone_state = RunState(MemoryStore(), "standalone")
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as plain_pool:
        plain_pool.submit(standalone_state.set_sync, "k", 1).result()
        assert plain_pool.submit(standalone_state.get_sync, "k").result() == 1

    with pytest.raises(TypeError, match="state key must be a str"):
        await standalone_state.get(123)  # type: ignore[arg-type]

    # Direct LocalRunner() without store raises clear RuntimeError on ctx.state access
    @node
    async def touch_state() -> Any:
        return await current_context().state.get("k")

    with pytest.raises(RuntimeError, match="no StateStore configured"):
        await LocalRunner().arun(touch_state.compile())


async def test_memory_store_lru_5000_runs_bounded_growth() -> None:
    store = MemoryStore(max_namespaces=64)
    rt = Runtime(store=store)

    @node
    async def write_once(i: int) -> int:
        await current_context().state.set("i", i)
        return int(await current_context().state.get("i"))

    compiled = write_once.compile()
    for i in range(5000):
        assert await rt.arun(compiled, i) == i
    assert len(store) == 64


async def test_run_tracker_middleware_lifecycle_errors_suspend_and_cancel() -> None:
    with pytest.raises(TypeError, match="StateStore"):
        RunTrackerMiddleware(store="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="namespace_prefix"):
        RunTrackerMiddleware(namespace_prefix="  ")
    with pytest.raises(TypeError, match="record_output"):
        RunTrackerMiddleware(record_output="yes")  # type: ignore[arg-type]

    tracker = RunTrackerMiddleware()
    assert isinstance(tracker, Middleware)
    assert tracker.store is None

    @node
    def add_one(x: int) -> int:
        return x + 1

    @node
    def fail_node(x: int) -> int:
        raise ValueError(f"bad:{x}")

    @node
    async def slow_node(x: int) -> int:
        await anyio.sleep(0.5)
        return x

    @node
    def trigger_suspend() -> int:
        raise FlowControlSignal("pause")

    rt = Runtime(middlewares=default_middlewares(before_retry=[tracker]))

    assert await rt.arun_with(add_one >> add_one, args=(5,), run_id="r-ok") == 7
    assert tracker.store is rt.store
    ok_states = await tracker.get_run("r-ok")
    assert set(ok_states) == {"/s0/@add_one", "/s1/@add_one"}
    s0 = ok_states["/s0/@add_one"]
    assert isinstance(s0, NodeState)
    assert s0.status == "succeeded" and s0.output == 6 and s0.error is None
    assert s0.duration_ms is not None and s0.duration_ms >= 0.0
    await tracker.clear_run("r-ok")
    assert await tracker.get_run("r-ok") == {}

    with pytest.raises(ValueError, match="bad:9"):
        await rt.arun_with(add_one >> fail_node, args=(8,), run_id="r-fail")
    fail_state = (await tracker.get_run("r-fail"))["/s1/@fail_node"]
    assert fail_state.status == "failed" and fail_state.error is not None
    assert fail_state.error.node_name == "fail_node"
    assert fail_state.error.node_path == "/s1/@fail_node"
    assert fail_state.error.exception is None

    with pytest.raises(FlowControlSignal):
        await rt.arun_with(trigger_suspend, run_id="r-susp")
    susp_state = (await tracker.get_run("r-susp"))["/@trigger_suspend"]
    assert susp_state.status == "suspended"

    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.02):
            await rt.arun_with(slow_node, args=(1,), run_id="r-can")
    can_state = (await tracker.get_run("r-can"))["/@slow_node"]
    assert can_state.status == "cancelled" and can_state.duration_ms is not None


async def test_run_tracker_no_output_custom_store_and_cancel_guard() -> None:
    custom_store = _CustomDictStore()
    assert isinstance(custom_store, StateStore)
    tracker = RunTrackerMiddleware(custom_store, record_output=False)

    @node
    def emit_secret(x: int) -> str:
        return f"secret-{x}"

    rt = Runtime(middlewares=default_middlewares(before_retry=[tracker]))
    assert await rt.arun_with(emit_secret, args=(7,), run_id="r-sec") == "secret-7"
    await custom_store.set("trace:r-sec", "extra", "ignore-me")
    states = await tracker.get_run("r-sec")
    assert list(states) == ["/@emit_secret"]
    assert states["/@emit_secret"].output is None

    flaky_store = _CustomDictStore()
    flaky_tracker = RunTrackerMiddleware(flaky_store)

    @node
    async def wait_and_flip() -> int:
        flaky_store.fail_on_set = True
        await anyio.sleep(0.5)
        return 1

    rt_flaky = Runtime(middlewares=default_middlewares(before_retry=[flaky_tracker]))
    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.02):
            await rt_flaky.arun_with(wait_and_flip, run_id="r-flaky")


async def test_checkpoint_middleware_resume_none_invalidation_and_shared_store() -> (
    None
):
    with pytest.raises(TypeError, match="StateStore"):
        CheckpointMiddleware(store="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="namespace_prefix"):
        CheckpointMiddleware(namespace_prefix="")
    with pytest.raises(TypeError, match="key_fn"):
        CheckpointMiddleware(key_fn="bad")  # type: ignore[arg-type]

    shared_store = MemoryStore()
    checkpoint = CheckpointMiddleware(shared_store)
    tracker = RunTrackerMiddleware(shared_store)
    assert isinstance(checkpoint, Middleware)
    assert checkpoint.store is shared_store

    counts = {f"n{i}": 0 for i in range(1, 11)}
    fail_second = True

    def _make_step(idx: int) -> Any:
        @node(name=f"n{idx}")
        def step_fn(x: int) -> int:
            counts[f"n{idx}"] += 1
            if idx == 2 and fail_second:
                raise RuntimeError("step2 boom")
            return x + 1

        return step_fn

    chain = _make_step(1)
    for idx in range(2, 11):
        chain = chain >> _make_step(idx)

    rt = Runtime(middlewares=default_middlewares(before_retry=[tracker, checkpoint]))

    with pytest.raises(RuntimeError, match="step2 boom"):
        await rt.arun_with(chain, args=(0,), run_id="job-10")
    assert counts["n1"] == 1 and counts["n2"] == 1 and counts["n3"] == 0

    fail_second = False
    assert await rt.arun_with(chain, args=(0,), run_id="job-10") == 10
    assert counts["n1"] == 1 and counts["n2"] == 2
    assert all(counts[f"n{i}"] == 1 for i in range(3, 11))
    traced = await tracker.get_run("job-10")
    assert len(traced) == 10 and traced["/s9/@n10"].status == "succeeded"

    shorter = _make_step(1) >> _make_step(2)
    assert await rt.arun_with(shorter, args=(0,), run_id="job-10") == 2
    assert counts["n1"] == 2


async def test_checkpoint_none_value_custom_key_clear_and_default_opt_in() -> None:
    cp = CheckpointMiddleware()
    assert cp.store is None
    none_calls = 0

    @node
    def return_none() -> None:
        nonlocal none_calls
        none_calls += 1

    rt = Runtime(middlewares=default_middlewares(before_retry=[cp]))
    assert await rt.arun_with(return_none, run_id="r-none") is None
    assert cp.store is rt.store
    assert await rt.arun_with(return_none, run_id="r-none") is None
    assert none_calls == 1
    await cp.clear_run("r-none")
    assert await rt.arun_with(return_none, run_id="r-none") is None
    assert none_calls == 2

    def _custom_key(call: NodeCall) -> str:
        return f"custom:{call.spec.name}:{call.args}"

    custom_cp = CheckpointMiddleware(key_fn=_custom_key)
    keyed_calls = 0

    @node
    def double(x: int) -> int:
        nonlocal keyed_calls
        keyed_calls += 1
        return x * 2

    rt_keyed = Runtime(middlewares=default_middlewares(before_retry=[custom_cp]))
    assert await rt_keyed.arun_with(double, args=(3,), run_id="r-k") == 6
    assert await rt_keyed.arun_with(double, args=(3,), run_id="r-k") == 6
    assert await rt_keyed.arun_with(double, args=(4,), run_id="r-k") == 8
    assert keyed_calls == 2

    default_stack = default_middlewares()
    assert not any(
        isinstance(mw, (RunTrackerMiddleware, CheckpointMiddleware))
        for mw in default_stack
    )
    plain_calls = 0

    @node
    def count_plain(x: int) -> int:
        nonlocal plain_calls
        plain_calls += 1
        return x + plain_calls

    default_rt = Runtime()
    assert await default_rt.arun_with(count_plain, args=(10,), run_id="same-id") == 11
    assert await default_rt.arun_with(count_plain, args=(10,), run_id="same-id") == 12
    assert plain_calls == 2


async def test_serializers_cloudpickle_json_protocol_and_store_composition() -> None:
    cp_ser = CloudPickleSerializer()
    assert isinstance(cp_ser, Serializer)
    factor = 7
    fn_roundtrip = cp_ser.loads(cp_ser.dumps(lambda x: x * factor))
    assert fn_roundtrip(6) == 42
    assert ser_loads(ser_dumps({"k": [1, 2, 3]})) == {"k": [1, 2, 3]}
    with pytest.raises(TypeError, match="bytes"):
        cp_ser.loads("not-bytes")  # type: ignore[arg-type]

    json_ser = JsonSerializer()
    assert isinstance(json_ser, Serializer)
    payload = {"user": "张伟", "scores": [1, 2.5, True, None]}
    raw = json_ser.dumps(payload)
    assert isinstance(raw, bytes) and "张伟".encode() in raw
    assert json_ser.loads(raw) == payload

    ascii_ser = JsonSerializer(ensure_ascii=True)
    assert b"\\u5f20" in ascii_ser.dumps({"user": "张伟"})

    with pytest.raises(ValueError):
        json_ser.dumps({"bad": float("nan")})
    nan_ser = JsonSerializer(allow_nan=True)
    assert nan_ser.loads(nan_ser.dumps({"ok": float("inf")})) == {"ok": float("inf")}

    with pytest.raises(TypeError):
        json_ser.dumps({"bad": {1, 2}})
    with pytest.raises(TypeError, match="bytes"):
        json_ser.loads("not-bytes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ensure_ascii"):
        JsonSerializer(ensure_ascii="no")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="encoding"):
        JsonSerializer(encoding="  ")
    with pytest.raises(LookupError):
        JsonSerializer(encoding="no-such-codec-xyz")

    class _PrefixJsonSerializer:
        def dumps(self, value: Any) -> bytes:
            return b"J:" + json_ser.dumps(value)

        def loads(self, data: bytes) -> Any:
            assert data.startswith(b"J:")
            return json_ser.loads(data[2:])

    custom_ser = _PrefixJsonSerializer()
    assert isinstance(custom_ser, Serializer)

    class _EncodedStore:
        def __init__(self, inner: StateStore, serializer: Serializer) -> None:
            self._inner = inner
            self._ser = serializer

        async def get(self, namespace: str, key: str) -> tuple[bool, Any]:
            found, blob = await self._inner.get(namespace, key)
            return (True, self._ser.loads(blob)) if found else (False, None)

        async def set(self, namespace: str, key: str, value: Any) -> None:
            await self._inner.set(namespace, key, self._ser.dumps(value))

        async def delete(self, namespace: str, key: str) -> None:
            await self._inner.delete(namespace, key)

        async def list_items(self, namespace: str) -> Mapping[str, Any]:
            items = await self._inner.list_items(namespace)
            return MappingProxyType({k: self._ser.loads(v) for k, v in items.items()})

        async def clear_namespace(self, namespace: str) -> None:
            await self._inner.clear_namespace(namespace)

    enc_store = _EncodedStore(MemoryStore(), custom_ser)
    cp = CheckpointMiddleware(enc_store)
    calls = 0

    @node
    def compute(x: int) -> dict[str, int]:
        nonlocal calls
        calls += 1
        return {"ans": x * 3}

    rt = Runtime(middlewares=default_middlewares(before_retry=[cp]))
    assert await rt.arun_with(compute, args=(4,), run_id="ser-1") == {"ans": 12}
    assert await rt.arun_with(compute, args=(4,), run_id="ser-1") == {"ans": 12}
    assert calls == 1
    assert await rt.arun(each(compute), [1, 2]) == [{"ans": 3}, {"ans": 6}]


async def test_runtime_serializer_json_tracker_roundtrip_and_error_dict() -> None:
    default_rt = Runtime()
    assert isinstance(default_rt.serializer, CloudPickleSerializer)
    json_ser = JsonSerializer()
    json_rt = Runtime(serializer=json_ser)
    assert json_rt.serializer is json_ser
    assert isinstance(
        json_rt.override(serializer=None).serializer, CloudPickleSerializer
    )
    assert default_rt.override(serializer=json_ser).serializer is json_ser

    with pytest.raises(TypeError, match="Serializer"):
        Runtime(serializer="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Serializer"):
        LocalRunner(serializer="bad")  # type: ignore[arg-type]

    class _JsonBackedStore:
        def __init__(self) -> None:
            self._data: dict[str, dict[str, bytes]] = {}
            self._ser = JsonSerializer()

        async def get(self, namespace: str, key: str) -> tuple[bool, Any]:
            bucket = self._data.get(namespace)
            if bucket is None or key not in bucket:
                return (False, None)
            return (True, self._ser.loads(bucket[key]))

        async def set(self, namespace: str, key: str, value: Any) -> None:
            self._data.setdefault(namespace, {})[key] = self._ser.dumps(value)

        async def delete(self, namespace: str, key: str) -> None:
            if namespace in self._data:
                self._data[namespace].pop(key, None)

        async def list_items(self, namespace: str) -> Mapping[str, Any]:
            bucket = self._data.get(namespace, {})
            return MappingProxyType({k: self._ser.loads(v) for k, v in bucket.items()})

        async def clear_namespace(self, namespace: str) -> None:
            self._data.pop(namespace, None)

    store = _JsonBackedStore()
    tracker = RunTrackerMiddleware()

    @node
    def ok_payload(x: int) -> dict[str, Any]:
        return {"val": x, "nan": float("nan"), "pair": (1, 2)}

    @node
    def boom_node() -> int:
        try:
            raise KeyError("inner")
        except KeyError as exc:
            raise ValueError("outer") from exc

    rt = Runtime(
        store=store,
        serializer=json_ser,
        middlewares=default_middlewares(before_retry=[tracker]),
    )
    await rt.arun_with(ok_payload, args=(5,), run_id="json-ok")
    ok_state = (await tracker.get_run("json-ok"))["/@ok_payload"]
    assert ok_state.output == {"val": 5, "nan": "nan", "pair": [1, 2]}
    assert NodeState.from_dict(ok_state.to_dict()) == ok_state

    with pytest.raises(ValueError, match="outer"):
        await rt.arun_with(boom_node, run_id="json-fail")
    fail_state = (await tracker.get_run("json-fail"))["/@boom_node"]
    assert fail_state.error is not None and fail_state.error.cause is not None
    assert fail_state.error.matches(ValueError)
    assert fail_state.error.cause.matches(KeyError)
    err_dict = fail_state.error.to_dict()
    assert ErrorRecord.from_dict(err_dict) == fail_state.error


async def test_shared_store_multi_runtime_and_tracker_retry_attempt_accuracy() -> None:
    tracker = RunTrackerMiddleware()
    cp = CheckpointMiddleware()
    with pytest.raises(RuntimeError, match="no StateStore bound"):
        await tracker.get_run("missing")
    with pytest.raises(RuntimeError, match="no StateStore bound"):
        await cp.clear_run("missing")

    # Standalone LocalRunner without store raises RuntimeError for store=None
    @node
    def tiny(x: int) -> int:
        return x + 1

    with pytest.raises(RuntimeError, match="RunTrackerMiddleware has no StateStore"):
        await LocalRunner(middlewares=(tracker,)).arun(tiny.compile(), (1,))
    with pytest.raises(RuntimeError, match="CheckpointMiddleware has no StateStore"):
        await LocalRunner(middlewares=(cp,)).arun(tiny.compile(), (1,))

    # Multi-runtime explicit store= query & clear
    rt1 = Runtime(middlewares=default_middlewares(before_retry=[tracker, cp]))
    rt2 = Runtime(middlewares=default_middlewares(before_retry=[tracker, cp]))
    assert await rt1.arun_with(tiny, args=(10,), run_id="shared-id") == 11
    assert await rt2.arun_with(tiny, args=(20,), run_id="shared-id") == 21
    assert (await tracker.get_run("shared-id", store=rt1.store))["/@tiny"].output == 11
    assert (await tracker.get_run("shared-id", store=rt2.store))["/@tiny"].output == 21
    await tracker.clear_run("shared-id", store=rt1.store)
    await cp.clear_run("shared-id", store=rt1.store)
    assert await tracker.get_run("shared-id", store=rt1.store) == {}

    # Retry attempt accuracy under before_retry: success, exhaustion, & fallback
    tries = 0

    @node(retry=RetryPolicy(max_attempts=3, delay_seconds=0.0))
    def flaky_ok() -> str:
        nonlocal tries
        tries += 1
        if tries < 3:
            raise ValueError(f"try-{tries}")
        return "ok"

    @node(retry=RetryPolicy(max_attempts=3, delay_seconds=0.0))
    def always_fail() -> str:
        raise ValueError("nope")

    rt_retry = Runtime(middlewares=default_middlewares(before_retry=[tracker]))
    assert await rt_retry.arun_with(flaky_ok, run_id="r-retry-ok") == "ok"
    s_ok = (await tracker.get_run("r-retry-ok"))["/@flaky_ok"]
    assert s_ok.status == "succeeded" and s_ok.attempt == 3

    with pytest.raises(RetryExhaustedError):
        await rt_retry.arun_with(always_fail, run_id="r-retry-fail")
    s_fail = (await tracker.get_run("r-retry-fail"))["/@always_fail"]
    assert s_fail.status == "failed" and s_fail.attempt == 3
    assert s_fail.error is not None and s_fail.error.attempts == 3

    fb_res = await rt_retry.arun_with(
        always_fail.with_fallback(lambda err: f"fb:{err.attempts}"),
        run_id="r-retry-fb",
    )
    assert fb_res == "fb:3"
    s_fb = (await tracker.get_run("r-retry-fb"))["/@always_fail"]
    assert s_fb.status == "succeeded" and s_fb.attempt == 3


async def test_error_record_and_node_state_dict_validation_and_compat() -> None:
    raw_store = MemoryStore()
    legacy_state = NodeState(
        run_id="r1",
        node_path="/@n",
        node_name="n",
        status="succeeded",
        attempt=1,
        output=9,
    )
    await raw_store.set("trace:r1", "/@n", legacy_state)
    await raw_store.set("trace:r1", "/@bad", {"status": "invalid"})
    tracker = RunTrackerMiddleware(raw_store)
    loaded = await tracker.get_run("r1")
    assert loaded == {"/@n": legacy_state}

    cyclic: list[Any] = []
    cyclic.append(cyclic)
    st_cyclic = NodeState(
        run_id="r1",
        node_path="/@c",
        node_name="c",
        status="succeeded",
        attempt=1,
        output=cyclic,
    )
    assert st_cyclic.to_dict()["output"] == ["<cyclic>"]

    with pytest.raises(TypeError):
        ErrorRecord.from_dict("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ErrorRecord.from_dict({"type_name": 1, "type_mro": [], "message": "x"})
    with pytest.raises(TypeError):
        ErrorRecord.from_dict({"type_name": "E", "type_mro": "bad", "message": "x"})
    with pytest.raises(ValueError):
        ErrorRecord.from_dict(
            {"type_name": "E", "type_mro": [], "message": "x", "attempts": 0}
        )
    with pytest.raises(TypeError):
        NodeState.from_dict("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        NodeState.from_dict(
            {
                "run_id": "r",
                "node_path": "/",
                "node_name": "n",
                "status": "bad",
                "attempt": 1,
            }
        )
    with pytest.raises(TypeError, match="StateStore"):
        await tracker.get_run("r1", store="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="StateStore"):
        await CheckpointMiddleware().clear_run("r1", store="bad")  # type: ignore[arg-type]


async def test_nested_arun_does_not_pollute_outer_attempt_tracking() -> None:
    inner_rt = Runtime()
    tracker = RunTrackerMiddleware()
    outer_rt = Runtime(middlewares=default_middlewares(before_retry=[tracker]))
    inner_tries = 0

    @node(retry=RetryPolicy(max_attempts=3, delay_seconds=0.0))
    async def inner_flaky() -> int:
        nonlocal inner_tries
        inner_tries += 1
        if inner_tries < 3:
            raise ValueError(f"inner-{inner_tries}")
        return 42

    @node
    async def outer_ok() -> int:
        return await inner_rt.arun(inner_flaky)

    @node(fallback=lambda err: err)
    async def outer_fail_after_nested() -> int:
        nonlocal inner_tries
        inner_tries = 0
        val = await inner_rt.arun(inner_flaky)
        raise RuntimeError(f"outer-fail:{val}")

    assert await outer_rt.arun_with(outer_ok, run_id="nest-ok") == 42
    assert inner_tries == 3
    ok_state = (await tracker.get_run("nest-ok"))["/@outer_ok"]
    assert ok_state.status == "succeeded" and ok_state.attempt == 1

    fb_err = await outer_rt.arun_with(outer_fail_after_nested, run_id="nest-fb")
    assert isinstance(fb_err, ErrorRecord)
    assert fb_err.attempts == 1
    assert fb_err.message == "outer-fail:42"
    fb_state = (await tracker.get_run("nest-fb"))["/@outer_fail_after_nested"]
    assert fb_state.status == "succeeded" and fb_state.attempt == 1


async def test_checkpoint_skips_dynamic_subflow_ast_on_json_and_memory_stores() -> None:
    class _JsonStore:
        def __init__(self) -> None:
            self._data: dict[str, dict[str, bytes]] = {}
            self._ser = JsonSerializer()

        async def get(self, namespace: str, key: str) -> tuple[bool, Any]:
            bucket = self._data.get(namespace)
            if bucket is None or key not in bucket:
                return (False, None)
            return (True, self._ser.loads(bucket[key]))

        async def set(self, namespace: str, key: str, value: Any) -> None:
            self._data.setdefault(namespace, {})[key] = self._ser.dumps(value)

        async def delete(self, namespace: str, key: str) -> None:
            if namespace in self._data:
                self._data[namespace].pop(key, None)

        async def list_items(self, namespace: str) -> Mapping[str, Any]:
            bucket = self._data.get(namespace, {})
            return MappingProxyType({k: self._ser.loads(v) for k, v in bucket.items()})

        async def clear_namespace(self, namespace: str) -> None:
            self._data.pop(namespace, None)

    leaf_calls = 0

    @node
    def leaf_step() -> int:
        nonlocal leaf_calls
        leaf_calls += 1
        return 99

    @node
    def make_subflow() -> Flow[int]:
        return leaf_step

    json_store = _JsonStore()
    cp = CheckpointMiddleware()
    rt_json = Runtime(
        store=json_store,
        serializer=JsonSerializer(),
        middlewares=default_middlewares(before_retry=[cp]),
    )
    assert await rt_json.arun_with(make_subflow, run_id="sub-json") == 99
    assert await rt_json.arun_with(make_subflow, run_id="sub-json") == 99
    assert leaf_calls == 1
    cp_items = await json_store.list_items("checkpoint:sub-json")
    assert all("/@make_subflow:" not in key for key in cp_items)
    assert any("/@make_subflow/$sub/@leaf_step:" in key for key in cp_items)

    mem_store = MemoryStore()
    rt_mem = Runtime(
        store=mem_store,
        middlewares=default_middlewares(before_retry=[CheckpointMiddleware()]),
    )

    async def _run_self_capturing_subflow() -> weakref.ref[Flow[Any]]:
        holder: list[Flow[Any]] = []

        @node
        def inner_leaf() -> int:
            return len(holder)

        subflow = inner_leaf >> node(lambda x: x + 1, name="bump")
        holder.append(subflow)

        @node
        def factory() -> Flow[int]:
            return subflow

        assert await rt_mem.arun_with(factory, run_id="sub-gc") == 2
        return weakref.ref(subflow)

    sub_ref = await _run_self_capturing_subflow()
    mem_items = await mem_store.list_items("checkpoint:sub-gc")
    assert all(not isinstance(val, Flow) for val in mem_items.values())
    gc.collect()
    assert sub_ref() is None


def test_error_record_from_dict_cycle_detection_and_dag_sharing() -> None:
    self_cause: dict[str, Any] = {
        "type_name": "builtins.ValueError",
        "type_mro": ["builtins.ValueError", "builtins.Exception"],
        "message": "loop",
    }
    self_cause["cause"] = self_cause
    with pytest.raises(ValueError, match="Cyclic ErrorRecord mapping"):
        ErrorRecord.from_dict(self_cause)

    node_a: dict[str, Any] = {
        "type_name": "builtins.RuntimeError",
        "type_mro": ["builtins.RuntimeError"],
        "message": "a",
    }
    node_b: dict[str, Any] = {
        "type_name": "builtins.ValueError",
        "type_mro": ["builtins.ValueError"],
        "message": "b",
        "cause": node_a,
    }
    node_a["cause"] = node_b
    with pytest.raises(ValueError, match="Cyclic ErrorRecord mapping"):
        ErrorRecord.from_dict(node_a)

    self_sub: dict[str, Any] = {
        "type_name": "builtins.ExceptionGroup",
        "type_mro": ["builtins.ExceptionGroup"],
        "message": "grp",
    }
    self_sub["sub_errors"] = [self_sub]
    with pytest.raises(ValueError, match="Cyclic ErrorRecord mapping"):
        ErrorRecord.from_dict(self_sub)

    shared_leaf = {
        "type_name": "builtins.KeyError",
        "type_mro": ["builtins.KeyError"],
        "message": "k",
    }
    dag = {
        "type_name": "builtins.ExceptionGroup",
        "type_mro": ["builtins.ExceptionGroup"],
        "message": "dag",
        "sub_errors": [shared_leaf, shared_leaf],
    }
    parsed = ErrorRecord.from_dict(dag)
    assert len(parsed.sub_errors) == 2
    assert parsed.sub_errors[0] == parsed.sub_errors[1]
