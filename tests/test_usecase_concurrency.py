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
    CAUGHT_ERROR,
    ErrorRecord,
    FlowDefinitionError,
    RetryPolicy,
    Runtime,
    StreamletError,
    alias,
    current_context,
    each,
    node,
    parallel,
    safe,
)
from streamlet.exceptions import (
    FlowControlSignal,
    FlowTimeoutError,
    InputValidationError,
    NodeTimeoutError,
    RetryExhaustedError,
)
from streamlet.executors import LocalExecutor
from streamlet.plugins import (
    NextCall,
    NodeCall,
    PydanticValidationMiddleware,
    RetryMiddleware,
    TimeoutMiddleware,
    dumps,
    loads,
)
from streamlet.runners import LocalRunner
from streamlet.runtime import current_runtime, default_middlewares
from streamlet.spec import EMPTY_MAPPING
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

    @node
    async def par_worker(x: int) -> int:
        nonlocal par_active, par_peak
        par_active += 1
        par_peak = max(par_peak, par_active)
        if par_active == 2:
            par_release.set()
        await par_release.wait()
        await anyio.lowlevel.checkpoint()
        par_active -= 1
        return x

    assert await rt.arun(
        parallel(par_worker(1), par_worker(2), par_worker(3), par_worker(4))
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

    assert await rt.arun(source >> [map_worker, ...]) == [10, 20, 30, 40]
    assert map_peak == 2


async def test_parallel_exception_group_merging_and_single_branch_cause() -> None:
    @node
    async def fail_val_a() -> int:
        raise ValueError("branch-a")

    @node
    async def fail_val_b() -> int:
        raise ValueError("branch-b")

    @node
    async def fail_key() -> int:
        raise KeyError("branch-k")

    @node
    async def ok_branch() -> int:
        return 1

    @node
    async def fail_with_cause() -> int:
        try:
            raise KeyError("root-cause")
        except KeyError as root:
            raise ValueError("outer-err") from root

    @node
    def fallback(err: ErrorRecord) -> str:
        return f"caught:{err.message}"

    @node
    def fallback_any(err: ErrorRecord) -> str:
        return f"any:{err.message}"

    with pytest.raises(BaseException) as raw_grp:
        await parallel(fail_val_a, fail_val_b).arun()
    assert len(getattr(raw_grp.value, "exceptions", ())) == 2

    caught_same = await (
        parallel(fail_val_a, fail_val_b)
        | {
            ValueError: fallback(err=CAUGHT_ERROR),
            Exception: fallback_any(err=CAUGHT_ERROR),
        }
    ).arun()
    assert caught_same.startswith("caught:")
    assert "ValueError: branch-a" in caught_same
    assert "ValueError: branch-b" in caught_same

    with pytest.raises(Exception, match="TaskGroup"):
        await (
            parallel(fail_val_a, fail_key) | {ValueError: fallback(err=CAUGHT_ERROR)}
        ).arun()
    caught_mixed = await (
        parallel(fail_val_a, fail_key)
        | {(ValueError, KeyError): fallback(err=CAUGHT_ERROR)}
    ).arun()
    assert "ValueError: branch-a" in caught_mixed and "KeyError:" in caught_mixed

    safe_res = await safe(parallel(fail_val_a, fail_val_b)).arun()
    assert not safe_res.ok and safe_res.error is not None
    assert "ValueError: branch-a" in safe_res.error.message
    assert "ValueError: branch-b" in safe_res.error.message
    assert safe_res.error.cause is not None and safe_res.error.cause.matches(ValueError)

    nested_res = await safe(parallel(parallel(fail_val_a, fail_val_b), fail_key)).arun()
    assert not nested_res.ok and nested_res.error is not None
    assert "ValueError: branch-a" in nested_res.error.message
    assert "ValueError: branch-b" in nested_res.error.message
    assert "KeyError:" in nested_res.error.message

    with pytest.raises(ValueError, match="outer-err") as single_err:
        await parallel(ok_branch, fail_with_cause).arun()
    assert isinstance(single_err.value.__cause__, KeyError)
    assert single_err.value.__suppress_context__ is True

    safe_single = await safe(parallel(ok_branch, fail_with_cause)).arun()
    assert not safe_single.ok and safe_single.error is not None
    assert safe_single.error.cause is not None
    assert safe_single.error.cause.matches(KeyError)


async def test_parallel_wiring_and_flow_timeout_penetrate_safe_and_catch() -> None:
    @node
    async def fail_val() -> int:
        raise ValueError("branch-a")

    @node
    async def fail_wiring() -> int:
        raise FlowDefinitionError("hard-wire")

    @node
    async def fail_flow_timeout() -> int:
        raise FlowTimeoutError("hard-timeout")

    @node
    def make_pair() -> list[str]:
        return ["wire", "val"]

    @node
    def make_timeout_pair() -> list[str]:
        return ["timeout", "val"]

    @node
    async def map_dispatch(kind: str) -> int:
        if kind == "wire":
            raise FlowDefinitionError("map-wire")
        if kind == "timeout":
            raise FlowTimeoutError("map-timeout")
        raise ValueError("map-val")

    @node
    def fallback(err: ErrorRecord) -> str:
        return f"caught:{err.message}"

    for bad_par, expected_cls in (
        (parallel(fail_val, fail_wiring), FlowDefinitionError),
        (parallel(fail_wiring, fail_val), FlowDefinitionError),
        (parallel(fail_val, fail_flow_timeout), FlowTimeoutError),
        (parallel(fail_flow_timeout, fail_val), FlowTimeoutError),
    ):
        with pytest.raises(expected_cls):
            await safe(bad_par).arun()
        with pytest.raises(expected_cls):
            await (bad_par | fallback(err=CAUGHT_ERROR)).arun()
        with pytest.raises(expected_cls):
            await (bad_par | {Exception: fallback(err=CAUGHT_ERROR)}).arun()

    with pytest.raises(FlowDefinitionError, match="map-wire"):
        await safe(make_pair >> [map_dispatch, ...]).arun()
    with pytest.raises(FlowDefinitionError, match="map-wire"):
        await ((make_pair >> [map_dispatch, ...]) | fallback(err=CAUGHT_ERROR)).arun()
    with pytest.raises(FlowTimeoutError, match="map-timeout"):
        await safe(make_timeout_pair >> [map_dispatch, ...]).arun()
    with pytest.raises(FlowTimeoutError, match="map-timeout"):
        await (
            (make_timeout_pair >> [map_dispatch, ...]) | fallback(err=CAUGHT_ERROR)
        ).arun()


async def test_parallel_fatal_base_exception_user_group_and_branch_cancel() -> None:
    class _CustomBase(BaseException):
        pass

    @node
    async def fail_val() -> int:
        raise ValueError("branch-a")

    @node
    async def fail_base() -> int:
        raise _CustomBase("raw-base")

    @node
    def fallback(err: ErrorRecord) -> str:
        return f"caught:{err.message}"

    with pytest.raises(BaseExcGroup) as base_exc:
        await safe(parallel(fail_val, fail_base)).arun()
    assert not isinstance(base_exc.value, Exception)

    ready = 0
    both = anyio.Event()

    async def _sync_raise(exc: BaseException) -> int:
        nonlocal ready
        ready += 1
        if ready == 2:
            both.set()
        await both.wait()
        raise exc

    @node
    async def raise_sig() -> int:
        return await _sync_raise(FlowControlSignal("pause"))

    @node
    async def raise_fatal() -> int:
        return await _sync_raise(_CustomBase("fatal"))

    with pytest.raises(BaseExcGroup) as fatal_grp:
        await parallel(raise_sig, raise_fatal).arun()
    assert not isinstance(fatal_grp.value, FlowControlSignal)

    user_attempts = 0

    @node(retry=RetryPolicy(max_attempts=3, delay_seconds=0.0))
    async def user_group_wiring() -> int:
        nonlocal user_attempts
        user_attempts += 1
        raise ExcGroup("user-tg", [ValueError("v"), FlowDefinitionError("nested-wire")])

    with pytest.raises(ExcGroup) as caught_eg:
        await safe(user_group_wiring).arun()
    assert any(isinstance(e, FlowDefinitionError) for e in caught_eg.value.exceptions)
    assert user_attempts == 1
    with pytest.raises(ExcGroup):
        await (user_group_wiring | fallback(err=CAUGHT_ERROR)).arun()

    # CancelledError in branch cancels sibling and raises non-retryable StreamletError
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


async def test_control_signal_penetrates_par_retry_catch_and_safe() -> None:
    @node(retry=3)
    def suspend_node(x: int) -> int:
        raise FlowControlSignal(f"node-suspend:{x}")

    with pytest.raises(FlowControlSignal, match="node-suspend:9"):
        await Runtime().arun(suspend_node, 9)

    raised: list[str] = []
    ready_count = 0
    both_ready = anyio.Event()

    async def _sync_raise(tag: str, exc: BaseException) -> int:
        nonlocal ready_count
        ready_count += 1
        if ready_count == 2:
            both_ready.set()
        await both_ready.wait()
        raised.append(tag)
        raise exc

    @node
    async def wait_sig() -> int:
        return await _sync_raise("sig", FlowControlSignal("w-sig"))

    @node
    async def fail_same_tick() -> int:
        return await _sync_raise("val", ValueError("sibling-boom"))

    @node
    def fallback() -> str:
        return "recovered"

    with pytest.raises(FlowControlSignal, match="w-sig"):
        await Runtime().arun(safe(parallel(wait_sig, fail_same_tick)))
    assert set(raised) == {"sig", "val"}

    raised.clear()
    ready_count = 0
    both_ready = anyio.Event()
    with pytest.raises(FlowControlSignal, match="w-sig"):
        await Runtime().arun(parallel(wait_sig, fail_same_tick) | fallback)
    assert set(raised) == {"sig", "val"}


async def test_parallel_timeout_retry_chaos_no_silent_none() -> None:
    @node(
        timeout=0.003,
        retry=RetryPolicy(max_attempts=3, delay_seconds=0.001),
    )
    async def jittery(val: int) -> int:
        delay = 0.0045 if (val % 3 == 0) else 0.001
        await anyio.sleep(delay)
        return val + 100

    rt = Runtime(concurrency=2)
    flow = parallel(jittery(1), jittery(2), jittery(3), jittery(4)).compile()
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


async def test_bounded_runtime_reentry_and_running_loop_guards() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    with pytest.raises(FlowDefinitionError, match="running event loop"):
        Runtime().run(inc, 1)
    with pytest.raises(LookupError):
        current_context()

    bounded = Runtime(concurrency=2)

    @node
    def sync_reenter(x: int) -> int:
        return bounded.run(inc, x)

    @node
    async def async_reenter(x: int) -> int:
        return await bounded.arun(inc, x)

    with pytest.raises(FlowDefinitionError, match="Cannot re-enter bounded Runtime"):
        await bounded.arun(async_reenter, 1)
    with pytest.raises(FlowDefinitionError, match="Cannot re-enter bounded Runtime"):
        await bounded.arun(safe(sync_reenter), 1)


async def test_runtime_immutability_lifo_context_and_serialization() -> None:
    @node
    def read_res(x: int) -> int:
        return x + current_context().resource("k")

    rt1 = Runtime(resources={"k": 1}, concurrency=2)
    rt2 = rt1.override(resources={"k": 10}, strict_tags=True)
    assert rt1.resources["k"] == 1 and rt2.resources["k"] == 10
    assert rt1.concurrency == 2 and rt2.strict_tags is True
    assert rt1.default_executor is not None
    assert rt1.extensions == EMPTY_MAPPING and rt1.executors == ()
    assert rt1.override() is rt1
    assert rt1.override(concurrency=None).concurrency is None
    assert rt1.override(resources=None).resources == EMPTY_MAPPING
    assert rt1.override(extensions=None).extensions == EMPTY_MAPPING

    with pytest.raises(AttributeError):
        rt1.foo = 1  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        del rt1.runner  # type: ignore[misc]

    rt_a = Runtime(resources={"r": "a"})
    rt_b = Runtime(resources={"r": "b"})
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

    rt_ser = Runtime(concurrency=4, strict_tags=True, resources={"k": 10})
    for clone in (
        copy.copy,
        copy.deepcopy,
        lambda o: pickle.loads(pickle.dumps(o)),
        lambda o: loads(dumps(o)),
    ):
        restored = clone(rt_ser)
        assert isinstance(restored, Runtime)
        assert restored.concurrency == 4 and restored.strict_tags is True
        assert await restored.arun(read_res, 5) == 15


def test_runtime_with_derivation_and_validation_middleware_toggling() -> None:
    rt1 = Runtime(resources={"k": 1}, concurrency=2)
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
    assert isinstance(derived.default_executor, LocalExecutor)
    assert derived.default_executor is not default_exec
    assert derived.executors == (custom_exec,)
    assert [type(m) for m in derived.middlewares] == [
        MetricsMW,
        RetryMiddleware,
        MetricsMW,
        PydanticValidationMiddleware,
        TimeoutMiddleware,
    ]
    no_val = derived.override(validate=False)
    assert [type(m) for m in no_val.middlewares] == [
        MetricsMW,
        RetryMiddleware,
        MetricsMW,
        TimeoutMiddleware,
    ]
    re_val = no_val.override(validate=True)
    assert [type(m) for m in re_val.middlewares] == [
        MetricsMW,
        RetryMiddleware,
        MetricsMW,
        PydanticValidationMiddleware,
        TimeoutMiddleware,
    ]
    assert re_val.override(validate=True).middlewares == re_val.middlewares
    assert [
        type(m)
        for m in Runtime(middlewares=[metrics, TimeoutMiddleware()])
        .override(validate=True)
        .middlewares
    ] == [MetricsMW, PydanticValidationMiddleware, TimeoutMiddleware]
    assert [
        type(m)
        for m in Runtime(middlewares=[metrics]).override(validate=True).middlewares
    ] == [MetricsMW, PydanticValidationMiddleware]
    assert Runtime(middlewares=()).override(validate=False).middlewares == ()

    new_runner = LocalRunner()
    assert rt1.override(runner=new_runner).runner is new_runner


async def test_runtime_and_local_runner_argument_validation() -> None:
    @node
    def add_one(x: int) -> int:
        return x + 1

    class BadTagExecutor:
        tags = ["gpu"]

        async def execute(self, call: NodeCall) -> Any:
            return call

    rt1 = Runtime()
    with pytest.raises(TypeError):
        Runtime(runner="not-a-runner")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 1 tag"):
        Runtime(executors=[LocalExecutor()])
    with pytest.raises(TypeError, match="frozenset"):
        Runtime(executors=[BadTagExecutor()])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Extension kind"):
        LocalRunner(extensions={" ": lambda ctx: None})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="concurrency"):
        LocalRunner(concurrency=0)
    with pytest.raises(FlowDefinitionError, match="Expected Flow"):
        await rt1.arun(123)  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError, match="Cannot specify both middlewares"):
        rt1.override(middlewares=(), validate=False)
    with pytest.raises(FlowDefinitionError, match="Cannot specify both middlewares"):
        Runtime(middlewares=(), validate=False)
    with pytest.raises(FlowDefinitionError, match="Cannot combine custom FlowRunner"):
        Runtime(runner=LocalRunner(), validate=True)
    with pytest.raises(FlowDefinitionError, match="Cannot combine runner"):
        rt1.override(runner=LocalRunner(), strict_tags=True)
    with pytest.raises(TypeError, match="runner must implement FlowRunner"):
        rt1.override(runner=None)  # type: ignore[call-overload]
    with pytest.raises(FlowDefinitionError, match="Cannot combine runner"):
        rt1.override(runner=None, concurrency=2)  # type: ignore[call-overload]

    for bad_map in ([1, 2], [], 123):
        with pytest.raises(TypeError, match="Expected a Mapping"):
            Runtime(extensions=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            Runtime(resources=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            LocalRunner(extensions=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            await rt1.arun_with(add_one, args=(1,), metadata=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            await rt1.arun_with(add_one, kwargs=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            await LocalRunner().arun(add_one.compile(), kwargs=bad_map)  # type: ignore[arg-type]

    for bad_bool in ("false", 1, 0):
        with pytest.raises(TypeError, match="validate must be a bool"):
            Runtime(validate=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="strict_tags must be a bool"):
            Runtime(strict_tags=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="validate must be a bool"):
            rt1.override(validate=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="strict_tags must be a bool"):
            rt1.override(strict_tags=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="strict_tags must be a bool"):
            LocalRunner(strict_tags=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="validate must be a bool"):
            default_middlewares(validate=bad_bool)  # type: ignore[arg-type]

    # Context manager sync usage
    rt_ctx = Runtime(resources={"k": 10})

    @node
    def read_k(x: int) -> int:
        return x + current_context().resource("k")

    def _sync_with_ctx() -> int:
        with rt_ctx:
            assert current_runtime() is rt_ctx
            return read_k.run(5)

    assert await anyio.to_thread.run_sync(_sync_with_ctx) == 15


async def test_each_bounded_worker_pool_order_concurrency_and_isolation() -> None:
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

    # Single-item fast path and strict sequential concurrency=1
    assert await rt.arun(each(process_item, concurrency=4), [42]) == [127]
    seq_order: list[int] = []

    @node
    async def record_seq(x: int) -> int:
        seq_order.append(x)
        await anyio.sleep(0.001 if x == 0 else 0.0)
        return x * 2

    assert await rt.arun(each(record_seq, concurrency=1), [0, 1, 2, 3]) == [0, 2, 4, 6]
    assert seq_order == [0, 1, 2, 3]

    # Saved outputs via alias().output stay isolated per iteration
    @node
    def seed(x: int) -> int:
        return x + 100

    @node
    async def combine(val: int, orig: int) -> tuple[int, int]:
        await anyio.sleep(0.001 * (3 - orig % 4))
        return (orig, val)

    s = alias("s", seed)
    per_item = s >> combine(orig=s.output)
    assert await rt.arun(each(per_item, concurrency=4), [1, 2, 3, 4]) == [
        (101, 101),
        (102, 102),
        (103, 103),
        (104, 104),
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

    # Simultaneous worker failures collect into ExceptionGroup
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

    # Counter-example: lazy generator failing mid-stream triggers 0 item side effects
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

    # Invalid input to each() attributes InputValidationError to each()'s node_path
    res_str = await rt.arun(safe(each(touch)), "abc")
    err_str = res_str.unwrap_error()
    assert err_str.matches(InputValidationError)
    assert err_str.node_path == "/safe"

    res_non_iter = await rt.arun(safe(each(touch)), 123)
    assert res_non_iter.unwrap_error().node_path == "/safe"
