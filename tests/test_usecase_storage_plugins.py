"""Storage backend and opt-in stateful middleware (tracker & checkpoint) tests."""

from __future__ import annotations

import concurrent.futures
import copy
import pickle
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import anyio
import pytest

from streamlet import Runtime, node
from streamlet.exceptions import FlowControlSignal
from streamlet.plugins import (
    CheckpointMiddleware,
    Middleware,
    NodeCall,
    NodeState,
    RunTrackerMiddleware,
)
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

    # Miss vs cached None vs normal value
    assert await store.get("ns1", "missing") == (False, None)
    await store.set("ns1", "none_key", None)
    assert await store.get("ns1", "none_key") == (True, None)
    await store.set("ns1", "val", 42)
    assert await store.get("ns1", "val") == (True, 42)

    # list_items returns read-only snapshot isolated from internal bucket
    snap = await store.list_items("ns1")
    assert snap == {"none_key": None, "val": 42}
    with pytest.raises(TypeError):
        snap["val"] = 99  # type: ignore[index]
    assert await store.list_items("absent") == {}

    # LRU eviction keeps recently accessed namespace
    await store.set("ns2", "a", 1)
    assert len(store) == 2
    assert await store.get("ns1", "val") == (True, 42)  # bumps ns1
    await store.set("ns3", "b", 2)
    assert len(store) == 2
    assert await store.get("ns2", "a") == (False, None)
    assert await store.get("ns1", "val") == (True, 42)
    assert await store.get("ns3", "b") == (True, 2)

    # delete removes key (keeping non-empty bucket) and cleans empty bucket
    await store.delete("ns1", "none_key")
    assert len(store) == 2
    assert await store.get("ns1", "none_key") == (False, None)
    await store.delete("ns3", "b")
    assert len(store) == 1
    await store.delete("missing_ns", "x")
    await store.clear_namespace("ns1")
    assert len(store) == 0

    # Thread-safe concurrent writes + pickle/deepcopy round-trip
    big_store = MemoryStore(max_namespaces=64)

    def _worker(i: int) -> None:
        anyio.run(big_store.set, f"ns-{i % 8}", f"k-{i}", i)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_worker, range(40)))
    assert len(big_store) == 8
    for cloned in (pickle.loads(pickle.dumps(big_store)), copy.deepcopy(big_store)):
        assert len(cloned) == 8
        assert await cloned.get("ns-0", "k-0") == (True, 0)


async def test_run_tracker_middleware_lifecycle_errors_suspend_and_cancel() -> None:
    with pytest.raises(TypeError, match="StateStore"):
        RunTrackerMiddleware(store="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="namespace_prefix"):
        RunTrackerMiddleware(namespace_prefix="  ")
    with pytest.raises(TypeError, match="record_output"):
        RunTrackerMiddleware(record_output="yes")  # type: ignore[arg-type]

    tracker = RunTrackerMiddleware()
    assert isinstance(tracker, Middleware)
    assert isinstance(tracker.store, MemoryStore)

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

    # 1. Success path records output and duration_ms
    assert await rt.arun_with(add_one >> add_one, args=(5,), run_id="r-ok") == 7
    ok_states = await tracker.get_run("r-ok")
    assert set(ok_states) == {"/s0/@add_one", "/s1/@add_one"}
    s0 = ok_states["/s0/@add_one"]
    assert isinstance(s0, NodeState)
    assert s0.status == "succeeded" and s0.output == 6 and s0.error is None
    assert s0.duration_ms is not None and s0.duration_ms >= 0.0
    await tracker.clear_run("r-ok")
    assert await tracker.get_run("r-ok") == {}

    # 2. Failure path records failed + ErrorRecord with node_name & node_path
    with pytest.raises(ValueError, match="bad:9"):
        await rt.arun_with(add_one >> fail_node, args=(8,), run_id="r-fail")
    fail_state = (await tracker.get_run("r-fail"))["/s1/@fail_node"]
    assert fail_state.status == "failed" and fail_state.error is not None
    assert fail_state.error.node_name == "fail_node"
    assert fail_state.error.node_path == "/s1/@fail_node"

    # 3. FlowControlSignal records suspended
    with pytest.raises(FlowControlSignal):
        await rt.arun_with(trigger_suspend, run_id="r-susp")
    susp_state = (await tracker.get_run("r-susp"))["/@trigger_suspend"]
    assert susp_state.status == "suspended"

    # 4. External cancellation records cancelled under shielded scope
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
    # Non-NodeState entries in store are filtered out by get_run
    await custom_store.set("trace:r-sec", "extra", "ignore-me")
    states = await tracker.get_run("r-sec")
    assert list(states) == ["/@emit_secret"]
    assert states["/@emit_secret"].output is None

    # Failing store during cancellation must never mask TimeoutError/cancel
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
        @node(id=f"cp.n{idx}", name=f"n{idx}")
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

    # First run fails at step 2; step 1 is checkpointed, step 2 is NOT cached
    with pytest.raises(RuntimeError, match="step2 boom"):
        await rt.arun_with(chain, args=(0,), run_id="job-10")
    assert counts["n1"] == 1 and counts["n2"] == 1 and counts["n3"] == 0

    # Resume with same run_id: step 1 skips via checkpoint, steps 2..10 complete
    fail_second = False
    assert await rt.arun_with(chain, args=(0,), run_id="job-10") == 10
    assert counts["n1"] == 1 and counts["n2"] == 2
    assert all(counts[f"n{i}"] == 1 for i in range(3, 11))
    # Shared store keeps trace:job-10 and checkpoint:job-10 isolated without collision
    traced = await tracker.get_run("job-10")
    assert len(traced) == 10 and traced["/s9/@n10"].status == "succeeded"

    # Modifying topology changes structure_hash -> invalidates checkpoint
    shorter = _make_step(1) >> _make_step(2)
    assert await rt.arun_with(shorter, args=(0,), run_id="job-10") == 2
    assert counts["n1"] == 2


async def test_checkpoint_none_value_custom_key_clear_and_default_opt_in() -> None:
    cp = CheckpointMiddleware()
    assert isinstance(cp.store, MemoryStore)
    none_calls = 0

    @node
    def return_none() -> None:
        nonlocal none_calls
        none_calls += 1

    rt = Runtime(middlewares=default_middlewares(before_retry=[cp]))
    assert await rt.arun_with(return_none, run_id="r-none") is None
    assert await rt.arun_with(return_none, run_id="r-none") is None
    assert none_calls == 1
    await cp.clear_run("r-none")
    assert await rt.arun_with(return_none, run_id="r-none") is None
    assert none_calls == 2

    # Custom key_fn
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

    # Default Runtime() does NOT enable tracker or checkpoint middleware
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
    # 1. CloudPickleSerializer handles closures, lambdas, and @node specs
    cp_ser = CloudPickleSerializer()
    assert isinstance(cp_ser, Serializer)
    factor = 7
    fn_roundtrip = cp_ser.loads(cp_ser.dumps(lambda x: x * factor))
    assert fn_roundtrip(6) == 42
    assert ser_loads(ser_dumps({"k": [1, 2, 3]})) == {"k": [1, 2, 3]}
    with pytest.raises(TypeError, match="bytes"):
        cp_ser.loads("not-bytes")  # type: ignore[arg-type]

    # 2. JsonSerializer: UTF-8, nested structures, NaN guard, validation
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

    # 3. Zero-inheritance custom Serializer + StateStore composition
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
