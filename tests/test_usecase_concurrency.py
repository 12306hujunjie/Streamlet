"""User usecase tests: concurrency, batching, async isolation, and Runtime lifecycle."""

from __future__ import annotations

import asyncio
import copy
import pickle
from typing import Any

import anyio
import anyio.lowlevel
import pytest

from streamlet import (
    ErrorRecord,
    FlowDefinitionError,
    RetryPolicy,
    Runtime,
    StreamletError,
    current_context,
    each,
    node,
    parallel,
)
from streamlet.exceptions import (
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
    RetryExhaustedError,
)
from streamlet.executors import LocalExecutor
from streamlet.plugins import (
    FallbackMiddleware,
    NextCall,
    NodeCall,
    PydanticValidationMiddleware,
    RetryMiddleware,
    TimeoutMiddleware,
)
from streamlet.runners import LocalRunner
from streamlet.runtime import current_runtime, default_middlewares
from streamlet.serializers import dumps, loads
from streamlet.storage import MemoryStore
from tests.conftest import BaseExcGroup, ExcGroup, TaggedFuncExecutor


async def test_par_zero_deepcopy_and_fail_fast_cancellation() -> None:
    shared = {"token": object()}
    seen_ids: list[int] = []
    started = asyncio.Event()
    cancelled = False

    @node
    async def branch_a(payload: dict[str, Any]) -> int:
        seen_ids.append(id(payload["token"]))
        return 1

    @node
    async def branch_b(payload: dict[str, Any]) -> int:
        seen_ids.append(id(payload["token"]))
        return 2

    res = await parallel(branch_a, branch_b).arun(shared)
    assert res == (1, 2)
    assert len(seen_ids) == 2 and seen_ids[0] == seen_ids[1] == id(shared["token"])

    @node
    async def slow_branch(x: int) -> int:
        nonlocal cancelled
        started.set()
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            cancelled = True
            raise
        return x

    @node
    async def fail_branch(x: int) -> int:
        await started.wait()
        raise ValueError("fast fail")

    with pytest.raises(ValueError, match="fast fail"):
        await parallel(slow_branch, fail_branch).arun(1)
    assert cancelled is True


async def test_each_and_runtime_concurrency_caps_are_deterministic() -> None:
    active = 0
    peak = 0
    at_cap = anyio.Event()
    release = anyio.Event()

    @node
    async def work(x: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 2:
            at_cap.set()
            release.set()
        await release.wait()
        await anyio.lowlevel.checkpoint()
        active -= 1
        return x * 10

    assert await each(work, concurrency=2).arun([1, 2, 3, 4]) == [10, 20, 30, 40]
    assert at_cap.is_set() and peak == 2

    rt = Runtime(concurrency=2)
    par_active = 0
    par_peak = 0
    par_release = anyio.Event()

    def _make_par_worker(val: int) -> Any:
        @node(name=f"par_w_{val}")
        async def _w() -> int:
            nonlocal par_active, par_peak
            par_active += 1
            par_peak = max(par_peak, par_active)
            if par_active == 2:
                par_release.set()
            await par_release.wait()
            await anyio.lowlevel.checkpoint()
            par_active -= 1
            return val

        return _w

    assert await rt.arun(
        parallel(
            _make_par_worker(1),
            _make_par_worker(2),
            _make_par_worker(3),
            _make_par_worker(4),
        )
    ) == (1, 2, 3, 4)
    assert par_peak == 2

    map_active = 0
    map_peak = 0
    map_release = anyio.Event()

    @node
    async def map_worker(x: int) -> int:
        nonlocal map_active, map_peak
        map_active += 1
        map_peak = max(map_peak, map_active)
        if map_active == 2:
            map_release.set()
        await map_release.wait()
        await anyio.lowlevel.checkpoint()
        map_active -= 1
        return x * 10

    @node
    def source() -> list[int]:
        return [1, 2, 3, 4]

    assert await rt.arun(source >> each(map_worker)) == [10, 20, 30, 40]
    assert map_peak == 2


async def test_parallel_exception_group_partial_fallback_and_single_cause() -> None:
    @node
    async def fail_val_a() -> int:
        raise ValueError("branch-a")

    @node
    async def fail_val_b() -> int:
        raise ValueError("branch-b")

    @node
    async def ok_branch() -> int:
        return 1

    @node
    async def fail_with_cause() -> int:
        try:
            raise KeyError("root-cause")
        except KeyError as root:
            raise ValueError("outer-err") from root

    with pytest.raises(BaseException) as raw_grp:
        await parallel(fail_val_a, fail_val_b).arun()
    assert len(getattr(raw_grp.value, "exceptions", ())) == 2
    rec = ErrorRecord.from_exception(raw_grp.value)
    assert "ValueError: branch-a" in rec.message
    assert "ValueError: branch-b" in rec.message
    assert rec.cause is None
    assert len(rec.sub_errors) == 2 and rec.matches(ValueError)

    res_partial = await parallel(
        ok_branch,
        fail_val_a.with_fallback(lambda: None),
        fail_val_b.with_fallback(lambda err: err),
    ).arun()
    assert res_partial[0] == 1
    assert res_partial[1] is None
    assert isinstance(res_partial[2], ErrorRecord)
    assert res_partial[2].matches(ValueError)
    assert res_partial[2].node_path == "/p2/@fail_val_b"

    with pytest.raises(ValueError, match="outer-err") as single_err:
        await parallel(ok_branch, fail_with_cause).arun()
    assert isinstance(single_err.value.__cause__, KeyError)
    assert single_err.value.__suppress_context__ is True


async def test_parallel_wiring_errors_fatal_base_and_unexpected_cancel() -> None:
    class _CustomBase(BaseException):
        pass

    @node(fallback=lambda err: f"fb:{err.message}")
    async def fail_wiring() -> int:
        raise FlowDefinitionError("hard-wire")

    @node(fallback=lambda err: f"fb:{err.message}")
    async def fail_base() -> int:
        raise _CustomBase("raw-base")

    @node
    async def fail_val() -> int:
        raise ValueError("branch-a")

    with pytest.raises(FlowDefinitionError, match="hard-wire"):
        await fail_wiring.arun()
    with pytest.raises(FlowDefinitionError, match="hard-wire"):
        await parallel(fail_val, fail_wiring).arun()
    with pytest.raises(FlowDefinitionError, match="hard-wire"):
        await parallel(fail_wiring, fail_val).arun()
    with pytest.raises(_CustomBase, match="raw-base"):
        await fail_base.arun()
    with pytest.raises(BaseExcGroup) as base_exc:
        await parallel(fail_val, fail_base).arun()
    assert not isinstance(base_exc.value, Exception)

    user_attempts = 0

    @node(retry=RetryPolicy(max_attempts=3, delay=0.0), fallback=lambda: -1)
    async def user_group_wiring() -> int:
        nonlocal user_attempts
        user_attempts += 1
        raise ExcGroup("user-tg", [ValueError("v"), FlowDefinitionError("nested-wire")])

    with pytest.raises(ExcGroup) as caught_eg:
        await user_group_wiring.arun()
    assert any(isinstance(e, FlowDefinitionError) for e in caught_eg.value.exceptions)
    assert user_attempts == 1

    sibling_cancelled = False
    sibling_started = asyncio.Event()

    @node
    async def raise_cancel_branch() -> int:
        await sibling_started.wait()
        raise asyncio.CancelledError("branch-cancel")

    @node
    async def slow_ok_branch() -> int:
        nonlocal sibling_cancelled
        sibling_started.set()
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            sibling_cancelled = True
            raise
        return 42

    with pytest.raises(
        StreamletError, match="Parallel branch cancelled unexpectedly"
    ) as par_cancel_err:
        await Runtime().arun(parallel(raise_cancel_branch, slow_ok_branch))
    assert par_cancel_err.value.retryable is False
    assert sibling_cancelled is True


async def test_parallel_timeout_retry_chaos_no_silent_none() -> None:
    def _make_jittery(val: int) -> Any:
        @node(
            name=f"jittery_{val}",
            timeout=0.003,
            retry=RetryPolicy(max_attempts=3, delay=0.001),
        )
        async def _jittery() -> int:
            delay = 0.0045 if (val % 3 == 0) else 0.001
            await anyio.sleep(delay)
            return val + 100

        return _jittery

    rt = Runtime(concurrency=2)
    flow = parallel(
        _make_jittery(1), _make_jittery(2), _make_jittery(3), _make_jittery(4)
    )
    successes = 0
    timeouts = 0
    for _ in range(180):
        try:
            res = await rt.arun(flow)
        except Exception as exc:
            assert ErrorRecord.from_exception(exc).matches(
                RetryExhaustedError, NodeTimeoutError
            )
            timeouts += 1
        else:
            successes += 1
            assert isinstance(res, tuple) and len(res) == 4
            assert all(isinstance(item, int) for item in res)
    assert successes + timeouts == 180


async def test_bounded_runtime_concurrent_reentry_zero_deadlock_and_loop_guard() -> (
    None
):
    @node
    def inc(x: int) -> int:
        return x + 1

    with pytest.raises(FlowDefinitionError, match="running event loop"):
        Runtime().run(inc, 1)
    with pytest.raises(LookupError):
        current_context()

    rt = Runtime(concurrency=2)

    @node
    async def sub_mul(x: int, factor: int) -> int:
        await anyio.sleep(0.005)
        return x * factor

    @node
    async def sub_tag(val: int) -> str:
        tag = await current_context().state.get("tag", "isolated")
        return f"{tag}:{val}"

    subflow = sub_mul >> sub_tag

    @node
    async def call_isolated(x: int) -> str:
        with rt:
            return await subflow.arun(x, 10)

    @node
    async def call_shared(x: int) -> str:
        ctx = current_context()
        await ctx.state.set("tag", f"shared-{ctx.run_id}")
        with rt:
            return await subflow.arun_with(args=(x, 100), run_id=ctx.run_id)

    with anyio.fail_after(2.0):
        res_iso = await rt.arun(each(call_isolated, concurrency=4), [1, 2, 3, 4, 5, 6])
    assert res_iso == [f"isolated:{i * 10}" for i in range(1, 7)]

    with anyio.fail_after(2.0):
        res_shared = await rt.arun_with(
            parallel(call_shared, call_shared),
            args=(3,),
            run_id="job-42",
        )
    assert res_shared == ("shared-job-42:300", "shared-job-42:300")


async def test_runtime_immutability_lifo_context_and_serialization() -> None:
    custom_store = MemoryStore(max_namespaces=32)
    rt1 = Runtime(concurrency=2, store=custom_store)
    assert rt1.store is custom_store
    rt2 = rt1.override(strict_tags=True)
    assert isinstance(rt1.runner, LocalRunner) and isinstance(rt2.runner, LocalRunner)
    assert rt1.runner.concurrency == 2 and rt2.runner.strict_tags is True
    assert rt2.store is custom_store
    assert rt1.override(store=None).store is not custom_store
    assert isinstance(rt1.override(store=None).store, MemoryStore)
    assert rt1.override() is rt1
    assert isinstance(rt1.override(concurrency=None).runner, LocalRunner)
    assert rt1.override(concurrency=None).runner.concurrency is None

    with pytest.raises(AttributeError):
        rt1._runner = LocalRunner()  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del rt1._runner  # type: ignore[misc]

    rt_a = Runtime()
    rt_b = Runtime()
    with pytest.raises(RuntimeError, match="without matching __enter__"):
        rt_a.__exit__(None, None, None)

    rt_a.__enter__()
    rt_b.__enter__()
    try:
        assert current_runtime() is rt_b
        with pytest.raises(RuntimeError, match="LIFO order"):
            rt_a.__exit__(None, None, None)
    finally:
        rt_b.__exit__(None, None, None)
        rt_a.__exit__(None, None, None)

    @node
    def add_ten(x: int) -> int:
        return x + 10

    rt_ser = Runtime(concurrency=4, strict_tags=True)
    for clone in (
        copy.copy,
        copy.deepcopy,
        lambda o: pickle.loads(pickle.dumps(o)),
        lambda o: loads(dumps(o)),
    ):
        restored = clone(rt_ser)
        assert isinstance(restored, Runtime) and isinstance(
            restored.runner, LocalRunner
        )
        assert restored.runner.concurrency == 4 and restored.runner.strict_tags is True
        assert await restored.arun(add_ten, 5) == 15


def test_runtime_override_and_default_middlewares_composition() -> None:
    rt1 = Runtime(concurrency=2)
    assert isinstance(rt1.runner, LocalRunner)
    assert [type(m) for m in rt1.runner.middlewares] == [
        FallbackMiddleware,
        RetryMiddleware,
        TimeoutMiddleware,
        PydanticValidationMiddleware,
    ]
    custom_exec = TaggedFuncExecutor({"gpu"})
    default_exec = LocalExecutor()

    class MetricsMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(call)

    metrics = MetricsMW()
    attempt_mw = MetricsMW()
    derived = (
        rt1.override(default_executor=default_exec)
        .override(default_executor=None)
        .override(executors=[custom_exec])
        .override(
            middlewares=default_middlewares(
                before_retry=[metrics], per_attempt=[attempt_mw]
            )
        )
    )
    assert isinstance(derived.runner, LocalRunner)
    assert isinstance(derived.runner.default_executor, LocalExecutor)
    assert derived.runner.default_executor is not default_exec
    assert derived.runner.executors == (custom_exec,)
    assert [type(m) for m in derived.runner.middlewares] == [
        FallbackMiddleware,
        MetricsMW,
        RetryMiddleware,
        TimeoutMiddleware,
        MetricsMW,
        PydanticValidationMiddleware,
    ]
    no_val = derived.override(validate=False)
    assert isinstance(no_val.runner, LocalRunner)
    assert [type(m) for m in no_val.runner.middlewares] == [
        FallbackMiddleware,
        MetricsMW,
        RetryMiddleware,
        TimeoutMiddleware,
        MetricsMW,
    ]
    re_val = no_val.override(validate=True)
    assert isinstance(re_val.runner, LocalRunner)
    assert [type(m) for m in re_val.runner.middlewares] == [
        FallbackMiddleware,
        MetricsMW,
        RetryMiddleware,
        TimeoutMiddleware,
        MetricsMW,
        PydanticValidationMiddleware,
    ]

    new_runner = LocalRunner()
    assert Runtime.from_runner(new_runner).runner is new_runner


async def test_runtime_and_local_runner_argument_validation() -> None:
    @node
    def add_one(x: int) -> int:
        return x + 1

    class BadTagExecutor:
        tags = ["gpu"]

        async def execute(self, call: NodeCall) -> Any:
            return call

    rt1 = Runtime()
    with pytest.raises(TypeError, match="runner must implement FlowRunner"):
        Runtime.from_runner("not-a-runner")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="StateStore"):
        Runtime(store="not-a-store")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="StateStore"):
        LocalRunner(store="not-a-store")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="EventSink"):
        LocalRunner(event_sink="not-a-sink")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 1 tag"):
        Runtime(executors=[LocalExecutor()])
    with pytest.raises(TypeError, match="frozenset"):
        Runtime(executors=[BadTagExecutor()])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="concurrency"):
        LocalRunner(concurrency=0)
    with pytest.raises(FlowDefinitionError, match="Expected Flow"):
        await rt1.arun(123)  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError, match="Cannot specify both middlewares"):
        Runtime(middlewares=(), validate=False)
    with pytest.raises(FlowDefinitionError, match="Cannot specify both middlewares"):
        rt1.override(middlewares=(), validate=False)
    with pytest.raises(TypeError, match="events must be"):
        Runtime(events="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="EventSink"):
        Runtime(events=["bad"])  # type: ignore[list-item]

    for bad_map in ([1, 2], [], 123):
        with pytest.raises(TypeError, match="Expected a Mapping"):
            await rt1.arun_with(add_one, args=(1,), metadata=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            await rt1.arun_with(add_one, kwargs=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            await LocalRunner().arun(add_one, kwargs=bad_map)  # type: ignore[arg-type]

    for bad_bool in ("false", 1, 0):
        with pytest.raises(TypeError, match="validate must be a bool"):
            Runtime(validate=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="strict_tags must be a bool"):
            Runtime(strict_tags=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="strict_tags must be a bool"):
            rt1.override(strict_tags=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="strict_tags must be a bool"):
            LocalRunner(strict_tags=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="validate must be a bool"):
            default_middlewares(validate=bad_bool)  # type: ignore[arg-type]

    rt_ctx = Runtime()

    def _sync_with_ctx() -> int:
        with rt_ctx:
            assert current_runtime() is rt_ctx
            return add_one.run(5)

    assert await anyio.to_thread.run_sync(_sync_with_ctx) == 6


async def test_each_bounded_worker_pool_order_concurrency_and_state_sharing() -> None:
    active = 0
    max_active = 0

    @node
    async def process_item(x: int) -> int:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        try:
            await anyio.sleep(0.001 if x % 5 == 0 else 0.0)
            return x * 3 + 1
        finally:
            active -= 1

    rt = Runtime()
    items = list(range(300))
    out = await rt.arun(each(process_item, concurrency=8), items)
    assert out == [x * 3 + 1 for x in items]
    assert 1 <= max_active <= 8

    assert await rt.arun(each(process_item, concurrency=4), [42]) == [127]
    seq_order: list[int] = []

    @node
    async def record_seq(x: int) -> int:
        seq_order.append(x)
        await anyio.sleep(0.001 if x == 0 else 0.0)
        return x * 2

    assert await rt.arun(each(record_seq, concurrency=1), [0, 1, 2, 3]) == [0, 2, 4, 6]
    assert seq_order == [0, 1, 2, 3]

    @node
    async def save_item(x: int) -> int:
        await current_context().state.set(f"item:{x}", x + 100)
        return x

    @node
    async def read_item(x: int) -> tuple[int, int]:
        await anyio.sleep(0.001 * (3 - x % 4))
        saved = await current_context().state.get(f"item:{x}")
        return (int(saved), x)

    assert await rt.arun(each(save_item >> read_item, concurrency=4), [1, 2, 3, 4]) == [
        (101, 1),
        (102, 2),
        (103, 3),
        (104, 4),
    ]


async def test_each_worker_pool_fail_fast_group_and_atomic_generator() -> None:
    started: list[int] = []
    cancelled_items: list[int] = []
    gate = anyio.Event()

    @node
    async def fail_fast_item(x: int) -> int:
        started.append(x)
        if x == 0:
            await gate.wait()
            raise ValueError("boom-0")
        if x == 1:
            gate.set()
        try:
            await anyio.sleep(5.0)
        except anyio.get_cancelled_exc_class():
            cancelled_items.append(x)
            raise
        return x

    rt = Runtime()
    with pytest.raises(ValueError, match="boom-0"):
        await rt.arun(each(fail_fast_item, concurrency=3), list(range(50)))
    assert len(started) <= 4
    assert cancelled_items

    ready = anyio.Event()
    arrived = 0

    @node
    async def dual_boom(x: int) -> int:
        nonlocal arrived
        arrived += 1
        if arrived == 2:
            ready.set()
        await ready.wait()
        raise KeyError(f"bad-{x}")

    with pytest.raises(ExcGroup) as eg_info:
        await rt.arun(each(dual_boom, concurrency=2), [10, 20])
    assert sorted(str(e) for e in eg_info.value.exceptions) == ["'bad-10'", "'bad-20'"]

    side_effects: list[int] = []

    @node
    def touch(x: int) -> int:
        side_effects.append(x)
        return x

    def broken_gen() -> Any:
        yield 0
        yield 1
        raise RuntimeError("generator exploded")

    with pytest.raises(RuntimeError, match="generator exploded"):
        await rt.arun(each(touch, concurrency=4), broken_gen())
    assert side_effects == []

    with pytest.raises(InputValidationError) as str_err:
        await rt.arun(each(touch), "abc")
    assert str_err.value.node_path == "/"

    with pytest.raises(InputValidationError) as int_err:
        await rt.arun(each(touch), 123)
    assert int_err.value.node_path == "/"


async def test_each_concurrency_bounded_by_min_of_node_and_runtime() -> None:
    active = 0
    peak = 0

    @node
    async def work(x: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await anyio.sleep(0.01)
        active -= 1
        return x

    rt_cap2 = Runtime(concurrency=2)
    assert await rt_cap2.arun(each(work, concurrency=8), list(range(8))) == list(
        range(8)
    )
    assert peak == 2


async def test_override_validate_with_outer_timeout_keeps_fallback_and_retry() -> None:
    rt = Runtime(
        middlewares=default_middlewares(outer=[TimeoutMiddleware()], validate=False)
    ).override(validate=True)
    assert isinstance(rt.runner, LocalRunner)
    assert [type(m) for m in rt.runner.middlewares] == [
        TimeoutMiddleware,
        FallbackMiddleware,
        RetryMiddleware,
        TimeoutMiddleware,
        PydanticValidationMiddleware,
    ]

    @node(fallback=lambda err: f"caught:{err.matches(InputValidationError)}")
    def strict_in(x: int) -> int:
        return x

    assert await rt.arun(strict_in, "not-an-int") == "caught:True"

    tries = 0

    @node(
        retry=RetryPolicy(max_attempts=2, delay=0.0, retry_on=(OutputValidationError,))
    )
    def heal_out(x: int) -> int:
        nonlocal tries
        tries += 1
        if tries == 1:
            return "bad-int"  # type: ignore[return-value]
        return x * 10

    assert await rt.arun(heal_out, "4") == 40
    assert tries == 2
