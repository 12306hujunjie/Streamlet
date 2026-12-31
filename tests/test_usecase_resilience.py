"""User usecase tests: errors, retries, timeouts, and native Event cancellation."""

from __future__ import annotations

import asyncio
import functools
import gc
import logging
import math
import pickle
import sys
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import anyio
import anyio.lowlevel
import pytest
from pydantic import BaseModel

from streamlet import (
    ErrorRecord,
    FlowDefinitionError,
    RetryPolicy,
    Runtime,
    StreamletError,
    current_context,
    each,
    loop,
    node,
    parallel,
)
from streamlet.events import LoggingEventSink
from streamlet.exceptions import (
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
    RetryExhaustedError,
    RoutingError,
)
from streamlet.plugins import (
    FallbackMiddleware,
    NextCall,
    NodeCall,
    NodeContext,
    TimeoutMiddleware,
)
from streamlet.runtime import default_middlewares
from streamlet.serializers import dumps, loads
from tests.conftest import ExcGroup


def test_exception_hierarchy_and_retryable_defaults() -> None:
    assert StreamletError("e").retryable is False
    assert StreamletError("e", retryable=True).retryable is True
    assert FlowDefinitionError("w").retryable is False
    assert InputValidationError("i").retryable is False
    assert OutputValidationError("o").retryable is False
    assert RoutingError("rt").retryable is False
    assert RoutingError("rt", node_path="/s1/$route").node_path == "/s1/$route"
    assert isinstance(RoutingError("rt"), StreamletError)
    assert NodeTimeoutError("t", timeout=1.5).retryable is True
    assert isinstance(NodeTimeoutError("t"), TimeoutError)
    assert RetryExhaustedError("r").retryable is False


def test_error_record_cause_chain_cycle_guard_and_sub_errors() -> None:
    root = KeyError("missing")
    wrapper = RuntimeError("outer")
    wrapper.__cause__ = root
    rec = ErrorRecord.from_exception(wrapper)
    assert rec.matches(RuntimeError, Exception)
    assert not rec.matches()
    assert not rec.matches(ValueError)
    assert rec.cause is not None and rec.cause.matches(KeyError, LookupError)

    with pytest.raises(TypeError, match="BaseException subclasses"):
        rec.matches("ValueError")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="BaseException subclasses"):
        rec.matches(ValueError, int)  # type: ignore[arg-type]

    def _raise_implicit_ctx() -> None:
        raise RuntimeError("ctx")

    try:
        try:
            raise ValueError("inner")
        except ValueError:
            _raise_implicit_ctx()
    except RuntimeError as err:
        assert err.__cause__ is None and err.__context__ is not None
        rec_ctx = ErrorRecord.from_exception(err)
        assert rec_ctx.cause is not None and rec_ctx.cause.matches(ValueError)

    try:
        try:
            raise ValueError("suppressed")
        except ValueError:
            raise RuntimeError("clean") from None
    except RuntimeError as err:
        assert ErrorRecord.from_exception(err).cause is None

    rerr = RetryExhaustedError("x", attempts=2, last_exception=ValueError("v"))
    rerr.__cause__ = None
    rec_r = ErrorRecord.from_exception(rerr)
    assert rec_r.cause is not None and rec_r.cause.matches(ValueError)

    e1 = ValueError("a")
    e2 = ValueError("b")
    e1.__cause__ = e2
    e2.__cause__ = e1
    rec_cyc = ErrorRecord.from_exception(e1)
    assert rec_cyc.cause is not None and rec_cyc.cause.cause is None

    class CyclicGroup(Exception):
        def __init__(self) -> None:
            super().__init__("cyclic")
            self.exceptions: tuple[BaseException, ...] = ()

    g1 = CyclicGroup()
    g2 = CyclicGroup()
    g1.exceptions = (g2, ValueError("leaf"))
    g2.exceptions = (g1,)
    rec_cyc_grp = ErrorRecord.from_exception(g1)
    assert len(rec_cyc_grp.sub_errors) == 1
    assert rec_cyc_grp.sub_errors[0].matches(ValueError)

    eg_blocked = ExcGroup("eg", [ValueError("ok"), InputValidationError("bad-in")])
    rec_blocked = ErrorRecord.from_exception(eg_blocked)
    assert len(rec_blocked.sub_errors) == 2
    assert not rec_blocked.matches(ValueError)
    assert rec_blocked.matches(ValueError, InputValidationError)

    eg_same = ExcGroup("eg", [ValueError("v1"), ExcGroup("sub", [ValueError("v2")])])
    rec_same = ErrorRecord.from_exception(eg_same)
    assert len(rec_same.sub_errors) == 2
    assert rec_same.matches(ValueError) and rec_same.cause is None

    try:
        try:
            raise RuntimeError("root")
        except RuntimeError as r:
            raise ExcGroup("eg-cause", [ValueError("v1")]) from r
    except ExcGroup as eg_caused:
        rec_caused = ErrorRecord.from_exception(eg_caused)
        assert rec_caused.cause is not None and rec_caused.cause.matches(RuntimeError)

    rec_rt = ErrorRecord.from_exception(
        RoutingError("no branch", node_path="/s1/$route")
    )
    assert rec_rt.node_path == "/s1/$route"
    assert rec_rt.matches(RoutingError, StreamletError)


def test_node_fallback_validation_and_arity_variants() -> None:
    def bad_two(a: Any, b: Any) -> Any:
        return (a, b)

    def bad_kw(*, flag: bool) -> bool:
        return flag

    def bad_gen() -> Any:
        yield 1

    async def bad_agen() -> Any:
        yield 1

    @node
    def ok_node(x: int) -> int:
        return x

    for invalid_fb in (
        123,
        bad_two,
        bad_kw,
        bad_gen,
        bad_agen,
        staticmethod(bad_gen),
        staticmethod(bad_agen),
        staticmethod(123),
        ok_node,
    ):
        with pytest.raises(FlowDefinitionError):
            ok_node.with_fallback(invalid_fb)  # type: ignore[call-overload]
        with pytest.raises(FlowDefinitionError):
            node(ok_node.fn, fallback=invalid_fb)

    @node
    def always_fail(x: int) -> int:
        raise ValueError(f"bad:{x}")

    def fb_zero() -> int:
        return -1

    def fb_opt(err: ErrorRecord | None = None) -> str:
        return f"opt:{err.message if err else 'none'}"

    def fb_varargs(*args: Any) -> str:
        return f"var:{args[0].node_name}:{args[0].attempts}"

    def fb_opt_kw(*, tag: str = "def") -> str:
        return f"kw:{tag}"

    async def fb_async_zero() -> str:
        await anyio.lowlevel.checkpoint()
        return "async-zero"

    async def fb_async_err(err: ErrorRecord) -> str:
        await anyio.lowlevel.checkpoint()
        return f"async:{err.node_name}:{err.message}"

    rt = Runtime()
    assert rt.run(always_fail.with_fallback(fb_zero), 1) == -1
    assert rt.run(always_fail.with_fallback(fb_opt), 2) == "opt:bad:2"
    assert rt.run(always_fail.with_fallback(fb_varargs), 3) == "var:always_fail:1"
    assert rt.run(always_fail.with_fallback(fb_opt_kw), 4) == "kw:def"
    assert rt.run(always_fail.with_fallback(fb_async_zero), 5) == "async-zero"
    assert (
        rt.run(always_fail.with_fallback(fb_async_err), 6) == "async:always_fail:bad:6"
    )
    assert (
        rt.run(always_fail.with_fallback(staticmethod(fb_async_err)), 6)
        == "async:always_fail:bad:6"
    )
    assert rt.run(always_fail.with_fallback(staticmethod(fb_zero)), 6) == -1
    assert rt.run(ok_node.with_fallback(fb_zero), 9) == 9
    with pytest.raises(ValueError, match="bad:7"):
        rt.run(always_fail.with_fallback(fb_zero).with_fallback(None), 7)


async def test_node_fallback_retry_timeout_validation_and_partial_failure() -> None:
    @node(
        retry=RetryPolicy(max_attempts=3, delay=0.0),
        fallback=lambda err: (
            err.attempts,
            err.matches(RetryExhaustedError),
            err.cause.matches(ValueError) if err.cause else False,
            isinstance(err.exception, RetryExhaustedError),
            err.node_name,
            err.node_path,
        ),
    )
    def flaky_fail(x: int) -> int:
        raise ValueError(f"boom:{x}")

    rt = Runtime()
    assert await rt.arun(flaky_fail, 5) == (
        3,
        True,
        True,
        True,
        "flaky_fail",
        "/@flaky_fail",
    )

    @node(
        retry=RetryPolicy(max_attempts=4, delay=0.0, retry_on=(RuntimeError,)),
        fallback=lambda err: (err.attempts, err.matches(ValueError)),
    )
    def second_attempt_non_retryable() -> int:
        if current_context().node.attempt == 1:
            raise RuntimeError("transient")
        raise ValueError("fatal")

    assert await rt.arun(second_attempt_non_retryable) == (2, True)

    @node(fallback=lambda err: (err.matches(InputValidationError), None))
    def strict_in(x: int) -> int:
        return x

    @node(fallback=lambda err: err)
    def strict_out(x: int) -> int:
        return f"bad:{x}"  # type: ignore[return-value]

    assert await rt.arun(strict_in, "not-an-int") == (True, None)
    out_fb = await rt.arun(strict_out, 1)
    assert isinstance(out_fb, ErrorRecord) and out_fb.matches(OutputValidationError)

    def check_timeout_sync_fb(err: ErrorRecord) -> tuple[bool, float | None]:
        return err.matches(NodeTimeoutError), current_context().node.remaining_timeout()

    async def check_timeout_async_fb(err: ErrorRecord) -> tuple[bool, float | None]:
        await anyio.lowlevel.checkpoint()
        return err.matches(NodeTimeoutError), current_context().node.remaining_timeout()

    @node(timeout=0.03, fallback=check_timeout_sync_fb)
    async def slow_fb() -> int:
        await anyio.sleep(1.0)
        return 1

    assert await rt.arun(slow_fb) == (True, None)
    assert await rt.arun(slow_fb.with_fallback(check_timeout_async_fb)) == (True, None)

    @node(timeout=2.0, fallback=check_timeout_sync_fb)
    def instant_fail_timed() -> int:
        raise ValueError("instant")

    rt_outer_to = Runtime(middlewares=[TimeoutMiddleware(), FallbackMiddleware()])
    matched_sync, rem_sync = await rt_outer_to.arun(instant_fail_timed)
    assert matched_sync is False and rem_sync is not None and 0.0 < rem_sync <= 2.0
    matched_async, rem_async = await rt_outer_to.arun(
        instant_fail_timed.with_fallback(check_timeout_async_fb)
    )
    assert matched_async is False and rem_async is not None and 0.0 < rem_async <= 2.0

    @node
    def parse_pos(x: int) -> int:
        if x < 0:
            raise ValueError(f"neg:{x}")
        return x * 10

    assert await rt.arun(each(parse_pos.with_fallback(lambda: None)), [1, -2, 3]) == [
        10,
        None,
        30,
    ]
    res_err = await rt.arun(each(parse_pos.with_fallback(lambda err: err)), [1, -2])
    assert res_err[0] == 10 and isinstance(res_err[1], ErrorRecord)
    assert res_err[1].node_path == "/e1/@parse_pos"


async def test_node_fallback_non_blocking_state_propagation_and_cancel_safety() -> None:
    loop_thread_id = threading.get_ident()
    fb_thread_ids: list[int] = []

    def sync_fb(err: ErrorRecord) -> str:
        fb_thread_ids.append(threading.get_ident())
        ctx = current_context()
        ctx.state.set_sync("fb_seen", err.message)
        return f"sync:{ctx.state.get_sync('fb_seen')}"

    @node(fallback=sync_fb)
    async def fail_for_sync_fb() -> int:
        raise ValueError("from-main")

    rt = Runtime()
    assert await rt.arun(fail_for_sync_fb) == "sync:from-main"
    assert fb_thread_ids and fb_thread_ids[0] != loop_thread_id

    def broken_fb(err: ErrorRecord) -> int:
        raise RuntimeError(f"fb-crashed:{err.message}")

    @node(fallback=broken_fb)
    def fail_then_fb_crash() -> int:
        raise ValueError("orig")

    with pytest.raises(RuntimeError, match="fb-crashed:orig"):
        await rt.arun(fail_then_fb_crash)

    def bad_sync_fb() -> Any:
        async def _c() -> int:
            return 1

        return _c()

    @node(fallback=bad_sync_fb)
    def fail_for_awaitable_fb() -> int:
        raise ValueError("x")

    with pytest.raises(FlowDefinitionError, match="returned awaitable"):
        await rt.arun(fail_for_awaitable_fb)

    fb_called = False

    def spy_fb() -> str:
        nonlocal fb_called
        fb_called = True
        return "swallowed"

    @node(fallback=spy_fb)
    async def slow_cancellable() -> str:
        await anyio.sleep(5.0)
        return "done"

    @node(fallback=spy_fb)
    def raise_wiring() -> int:
        raise FlowDefinitionError("hard wire")

    with anyio.move_on_after(0.02) as outer:
        await rt.arun(slow_cancellable)
    assert outer.cancelled_caught is True
    with pytest.raises(FlowDefinitionError, match="hard wire"):
        await rt.arun(raise_wiring)
    assert fb_called is False


async def test_fallback_nested_staticmethod_and_partial_rejection() -> None:
    class AsyncCallableObj:
        async def __call__(self, err: ErrorRecord) -> str:
            await anyio.lowlevel.checkpoint()
            return f"obj:{err.node_name}:{err.message}"

    class GenCallableObj:
        def __call__(self, _err: ErrorRecord) -> Any:
            yield 1

    async def async_plain(err: ErrorRecord) -> str:
        await anyio.lowlevel.checkpoint()
        return f"nested:{err.message}"

    def gen_fn(_err: ErrorRecord) -> Any:
        yield 1

    @node
    def boom() -> int:
        raise ValueError("oops")

    rt = Runtime()
    assert await rt.arun(boom.with_fallback(AsyncCallableObj())) == "obj:boom:oops"
    assert (
        await rt.arun(
            boom.with_fallback(staticmethod(staticmethod(async_plain)))  # type: ignore[call-overload]
        )
        == "nested:oops"
    )
    with pytest.raises(FlowDefinitionError, match="functools.partial"):
        boom.with_fallback(functools.partial(async_plain))  # type: ignore[call-overload]
    for bad_wrapped in (GenCallableObj(), staticmethod(staticmethod(gen_fn))):
        with pytest.raises(FlowDefinitionError, match="generator"):
            boom.with_fallback(bad_wrapped)  # type: ignore[call-overload]


def test_retry_policy_validation_should_retry_and_delay() -> None:
    p = RetryPolicy(
        max_attempts=3,
        delay=0.1,
        backoff_factor=2.0,
        max_delay=0.5,
        jitter=0.2,
    )
    assert p.should_retry(ValueError("x")) is True
    assert p.should_retry(FlowDefinitionError("w")) is False
    assert p.should_retry(InputValidationError("i")) is False
    assert p.should_retry(OutputValidationError("o")) is False
    assert p.should_retry(RoutingError("rt")) is False
    assert p.should_retry(KeyboardInterrupt()) is False

    class NonRetryErr(Exception):
        retryable = False

    class NonRetryGroup(ExcGroup):
        retryable = False

    assert p.should_retry(NonRetryErr("x")) is False
    assert p.should_retry(ExcGroup("eg", [OutputValidationError("o")])) is False
    assert (
        p.should_retry(ExcGroup("eg", [ValueError("ok"), NonRetryErr("no")])) is False
    )
    assert p.should_retry(NonRetryGroup("ng", [ValueError("v")])) is False
    assert p.should_retry(ExcGroup("eg", [ValueError("ok")])) is True

    p_out = RetryPolicy(retry_on=(OutputValidationError,))
    assert p_out.should_retry(OutputValidationError("o")) is True
    assert p_out.should_retry(StreamletError("s")) is False
    assert p_out.should_retry(ExcGroup("eg", [OutputValidationError("o")])) is True

    p_route = RetryPolicy(retry_on=(RoutingError,))
    assert p_route.should_retry(RoutingError("r")) is True
    assert (
        RetryPolicy(retry_on=(StreamletError,)).should_retry(RoutingError("r")) is False
    )

    p_val = RetryPolicy(retry_on=(ValueError,))
    assert (
        p_val.should_retry(ExcGroup("eg", [ValueError("v1"), ValueError("v2")])) is True
    )
    assert (
        p_val.should_retry(ExcGroup("eg", [ValueError("v1"), TypeError("t")])) is False
    )

    p_all = RetryPolicy(retry_on=(RetryExhaustedError, Exception))
    for hard_err in (
        FlowDefinitionError("w"),
        InputValidationError("i"),
        RetryExhaustedError("r"),
    ):
        assert p_all.should_retry(ExcGroup("eg", [ValueError("ok"), hard_err])) is False

    assert 0.0 <= p.compute_delay(1) <= 0.5
    assert (
        RetryPolicy(delay=1.0, backoff_factor=1e300, max_delay=5.0).compute_delay(5)
        == 5.0
    )

    rp_neg_zero = RetryPolicy(delay=-0.0, max_delay=-0.0, jitter=-0.0)
    assert math.copysign(1.0, rp_neg_zero.delay) == 1.0
    assert rp_neg_zero.compute_delay(1) == 0.0
    for bad_attempt in (0, -1, True, 1.5, "1"):
        with pytest.raises((TypeError, ValueError)):
            rp_neg_zero.compute_delay(bad_attempt)  # type: ignore[arg-type]

    for bad_kwargs in (
        {"max_attempts": 0},
        {"max_attempts": True},
        {"delay": -0.1},
        {"delay": float("nan")},
        {"delay": 10**400},
        {"max_total": 0.0},
        {"backoff_factor": 0.5},
        {"jitter": 1.5},
        {"retry_on": ()},
        {"retry_on": (KeyboardInterrupt,)},
    ):
        with pytest.raises((TypeError, ValueError)):
            RetryPolicy(**bad_kwargs)  # type: ignore[arg-type]


async def test_retry_budgets_backoff_and_single_attempt_passthrough() -> None:
    @node(timeout=0.03, retry=RetryPolicy(max_attempts=2, delay=0.0))
    async def slow_async() -> int:
        await asyncio.sleep(1.0)
        return 1

    with pytest.raises(RetryExhaustedError) as exc_info:
        await Runtime().arun(slow_async)
    assert isinstance(exc_info.value.__cause__, NodeTimeoutError)

    @node(retry=RetryPolicy(max_attempts=5, delay=0.05, max_total=0.02))
    def slow_backoff() -> int:
        raise RuntimeError("boom")

    with pytest.raises(RetryExhaustedError, match="max_total"):
        await Runtime().arun(slow_backoff)

    @node(retry=RetryPolicy(max_attempts=1, delay=0.0))
    def single_attempt_fail() -> int:
        raise ValueError("direct-err")

    with pytest.raises(ValueError, match="direct-err"):
        await Runtime().arun(single_attempt_fail)

    backoff_tries = 0

    @node(retry=RetryPolicy(max_attempts=2, delay=0.01))
    def recover_after_backoff() -> int:
        nonlocal backoff_tries
        backoff_tries += 1
        if backoff_tries == 1:
            raise RuntimeError("retry-sleep")
        return 99

    assert await Runtime().arun(recover_after_backoff) == 99
    assert backoff_tries == 2


async def test_timeout_attribution_business_timeout_and_swallowed_cancel() -> None:
    seen_timeouts: list[float | None] = []
    attempts = 0

    class CapTimeoutMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, timeout=0.2))

    class InspectMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            seen_timeouts.append(call.timeout)
            return await call_next(call)

    @node(timeout=10.0, retry=RetryPolicy(max_attempts=3, delay=0.0))
    def fail_twice() -> int:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("retry")
        return 77

    rt_cap = Runtime(
        middlewares=default_middlewares(
            before_retry=[CapTimeoutMW()], per_attempt=[InspectMW()]
        )
    )
    assert await rt_cap.arun(fail_twice) == 77
    assert len(seen_timeouts) == 3 and all(
        t is not None and t <= 0.2 for t in seen_timeouts
    )

    @node(timeout=0.02)
    async def short_node() -> int:
        await anyio.sleep(1.0)
        return 1

    with pytest.raises(NodeTimeoutError) as nt_exc:
        await Runtime().arun(short_node)
    assert nt_exc.value.timeout == 0.02 and nt_exc.value.node_name == "short_node"

    @node(timeout=2.0)
    async def biz_timeout() -> int:
        raise TimeoutError("upstream socket")

    with pytest.raises(TimeoutError, match="upstream socket") as biz_exc:
        await Runtime().arun(biz_timeout)
    assert not isinstance(biz_exc.value, NodeTimeoutError)

    @node(timeout=0.03)
    async def swallow_cancel_node() -> str:
        try:
            await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            return "swallowed"
        return "done"

    with pytest.raises(NodeTimeoutError):
        await Runtime().arun(swallow_cancel_node)


async def test_native_cancel_event_five_invariants_attempt_sync_and_finally() -> None:
    # 1. Attempt 1 timeout isolated; Attempt 2 gets fresh unset event & succeeds
    external_cancel = threading.Event()
    attempts = 0
    seen_initial: list[bool] = []
    attempt1_ctxs: list[Any] = []

    class InjectCancelMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, cancel_event=external_cancel))

    @node(timeout=0.03, retry=RetryPolicy(max_attempts=2, delay=0.0))
    async def timeout_then_succeed() -> str:
        nonlocal attempts
        attempts += 1
        ctx = current_context()
        seen_initial.append(ctx.node.is_cancelled())
        if attempts == 1:
            attempt1_ctxs.append(ctx)
            await anyio.sleep(0.5)
        return "healed"

    rt = Runtime(middlewares=default_middlewares(before_retry=[InjectCancelMW()]))
    assert await rt.arun(timeout_then_succeed) == "healed"
    assert attempts == 2 and seen_initial == [False, False]
    assert attempt1_ctxs[0].node.is_cancelled() is True
    assert external_cancel.is_set() is False

    # Pre-cancelled external event fails fast
    external_cancel.set()
    with pytest.raises(StreamletError, match="cancelled") as cancel_err:
        await rt.arun(timeout_then_succeed)
    assert cancel_err.value.retryable is False and attempts == 2

    # 2. Blocking sync worker observes is_cancelled() == True immediately on timeout
    cancelled_seen = threading.Event()

    @node(timeout=0.04)
    def blocking_sync() -> int:
        ctx = current_context()
        for _ in range(200):
            if ctx.node.is_cancelled():
                cancelled_seen.set()
                return -1
            time.sleep(0.005)
        return 0

    with pytest.raises(NodeTimeoutError):
        await Runtime().arun(blocking_sync)
    assert cancelled_seen.wait(timeout=1.0)

    # 3. Async finally: sees True immediately (even inside shield & worker);
    # normal/business-error completion freezes is_cancelled() == False
    finally_states: list[tuple[bool, bool, bool]] = []
    saved_async_ctx: list[Any] = []
    fb_called = False

    def spy_fb() -> str:
        nonlocal fb_called
        fb_called = True
        return "swallowed"

    @node(fallback=spy_fb)
    async def slow_with_finally() -> str:
        ctx = current_context()
        saved_async_ctx.append(ctx)
        try:
            await anyio.sleep(5.0)
            return "never"
        finally:
            before = ctx.node.is_cancelled()
            with anyio.CancelScope(shield=True):
                await anyio.lowlevel.checkpoint()
                in_shield = ctx.node.is_cancelled()
                in_worker = await anyio.to_thread.run_sync(ctx.node.is_cancelled)
            finally_states.append((before, in_shield, in_worker))

    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.03):
            await Runtime().arun(slow_with_finally)
    assert finally_states == [(True, True, True)]
    assert saved_async_ctx[0].node.is_cancelled() is True
    assert fb_called is False


async def test_native_cancel_event_parallel_fail_fast_and_shielded_cleanup() -> None:
    # 4. parallel(fast_ok, slow_sync, slow_async, fast_fail)
    sync_started = threading.Event()
    async_started = asyncio.Event()
    sync_cancelled = threading.Event()
    fast_ok_ctx: list[Any] = []
    boom_ctx: list[Any] = []
    sync_ctx: list[Any] = []
    async_ctx: list[Any] = []

    @node
    async def fast_ok() -> int:
        fast_ok_ctx.append(current_context())
        return 10

    @node
    def slow_sync() -> int:
        ctx = current_context()
        sync_ctx.append(ctx)
        sync_started.set()
        for _ in range(200):
            if ctx.node.is_cancelled():
                sync_cancelled.set()
                return -1
            time.sleep(0.005)
        return 0

    @node
    async def slow_async() -> int:
        ctx = current_context()
        async_ctx.append(ctx)
        async_started.set()
        await asyncio.sleep(5.0)
        return 0

    @node(timeout=2.0)
    async def fast_fail() -> int:
        boom_ctx.append(current_context())
        await async_started.wait()
        await anyio.to_thread.run_sync(sync_started.wait)
        raise RuntimeError("sibling-boom")

    rt = Runtime()
    with pytest.raises(RuntimeError, match="sibling-boom"):
        await rt.arun(parallel(fast_ok, parallel(slow_sync, slow_async), fast_fail))
    assert sync_cancelled.wait(timeout=1.0)
    assert fast_ok_ctx[0].node.is_cancelled() is False
    assert boom_ctx[0].node.is_cancelled() is False
    assert sync_ctx[0].node.is_cancelled() is True
    assert async_ctx[0].node.is_cancelled() is True

    # 5. Shielded cleanup flow sees is_cancelled() == False; outer stays True;
    # unshielded nested subflow inherits outer cancellation
    cleanup_seen: list[bool] = []
    outer_states: list[tuple[bool, bool]] = []

    @node(timeout=1.0)
    async def cleanup_node() -> str:
        cleanup_seen.append(current_context().node.is_cancelled())
        await anyio.sleep(0.005)
        return "cleaned"

    @node(timeout=0.02)
    async def outer_with_cleanup() -> str:
        ctx = current_context()
        try:
            await anyio.sleep(5.0)
            return "never"
        finally:
            before = ctx.node.is_cancelled()
            with anyio.CancelScope(shield=True):
                assert await rt.arun(cleanup_node) == "cleaned"
            after = ctx.node.is_cancelled()
            outer_states.append((before, after))

    with pytest.raises(NodeTimeoutError):
        await rt.arun(outer_with_cleanup)
    assert cleanup_seen == [False] and outer_states == [(True, True)]


async def test_outer_cancel_beats_node_timeout_across_scopes() -> None:
    rt = Runtime()
    entered = anyio.Event()
    in_cleanup = anyio.Event()
    release_cleanup = anyio.Event()

    @node(name="shielded_cleanup", timeout=0.03)
    async def shielded_cleanup() -> str:
        entered.set()
        try:
            await anyio.sleep(5.0)
        finally:
            with anyio.CancelScope(shield=True):
                in_cleanup.set()
                await release_cleanup.wait()
        return "done"

    async def _trigger_in_cleanup(trigger: Callable[[], None]) -> None:
        await in_cleanup.wait()
        trigger()
        await asyncio.sleep(0.01)
        release_cleanup.set()

    outer_scope = anyio.CancelScope()
    trigger_task = asyncio.create_task(
        _trigger_in_cleanup(
            lambda: setattr(outer_scope, "deadline", anyio.current_time())
        )
    )
    with pytest.raises(TimeoutError) as anyio_err:
        with anyio.fail_after(5.0) as active_scope:
            outer_scope = active_scope
            await rt.arun(shielded_cleanup)
    await trigger_task
    assert entered.is_set() and outer_scope.cancelled_caught is True
    assert not isinstance(anyio_err.value, NodeTimeoutError)


async def test_broken_str_isolation_and_sync_async_exception_context_parity(
    caplog: pytest.LogCaptureFixture,
) -> None:
    @node
    def boom() -> int:
        raise ValueError("clean-err")

    sync_exc_holder: list[BaseException] = []

    def _run_in_fresh_thread() -> None:
        try:
            Runtime().run(boom)
        except ValueError as exc:
            sync_exc_holder.append(exc)

    t = threading.Thread(target=_run_in_fresh_thread)
    t.start()
    t.join()
    assert len(sync_exc_holder) == 1 and sync_exc_holder[0].__context__ is None

    with pytest.raises(ValueError, match="clean-err") as async_exc:
        await Runtime().arun(boom)
    assert async_exc.value.__context__ is None

    class BrokenStrError(Exception):
        def __str__(self) -> str:
            raise RuntimeError("str exploded")

    @node(retry=RetryPolicy(max_attempts=2, delay=0.0))
    def raise_broken() -> int:
        raise BrokenStrError()

    log_sink = LoggingEventSink(logger_name="streamlet.broken_str", level=logging.INFO)
    rt_log = Runtime(events=[log_sink])
    with (
        caplog.at_level(logging.INFO, logger="streamlet.broken_str"),
        pytest.raises(RetryExhaustedError),
    ):
        await rt_log.arun(raise_broken)
    assert "event=node.failed" in caplog.text

    res_err = await rt_log.arun(raise_broken.with_fallback(lambda err: err))
    assert isinstance(res_err, ErrorRecord)
    assert "__str__ raised RuntimeError" in res_err.message


class _HttpStatusError(RuntimeError):
    def __init__(self, status: int, detail: str = "") -> None:
        self.status = status
        super().__init__(f"HTTP {status}: {detail}")


class _UnhashablePredicate:
    __hash__ = None  # type: ignore[assignment]

    def __call__(self, exc: BaseException) -> bool:
        return isinstance(exc, _HttpStatusError) and exc.status in (429, 503)


class _ReportModel(BaseModel):
    title: str
    score: int


@dataclass(frozen=True)
class _FrozenDomainError(Exception):
    code: str

    def __str__(self) -> str:
        return f"frozen:{self.code}"


def test_retry_policy_retry_if_filtering_hashability_and_cloudpickle() -> None:
    with pytest.raises(FlowDefinitionError, match="retry_if must be callable"):
        RetryPolicy(retry_if="not-callable")  # type: ignore[arg-type]

    pred = _UnhashablePredicate()
    policy = RetryPolicy(max_attempts=3, delay=0.0, retry_if=pred)
    assert isinstance(hash(policy), int)

    calls: list[int] = []

    @node(retry=policy)
    def fetch_status(statuses: list[int]) -> str:
        status = statuses[len(calls)]
        calls.append(status)
        if status >= 400:
            raise _HttpStatusError(status, "api failure")
        return f"ok:{status}"

    rt = Runtime()
    assert rt.run(fetch_status, [429, 503, 200]) == "ok:200"
    assert calls == [429, 503, 200]

    calls.clear()
    with pytest.raises(_HttpStatusError) as non_retry:
        rt.run(fetch_status, [400, 200])
    assert non_retry.value.status == 400 and calls == [400]

    always = RetryPolicy(retry_if=lambda _e: True)
    for blocked in (
        InputValidationError("i"),
        FlowDefinitionError("d"),
        asyncio.CancelledError(),
        OutputValidationError("o"),
    ):
        assert always.should_retry(blocked) is False

    selective_out = RetryPolicy(
        retry_on=(OutputValidationError,),
        retry_if=lambda e: "score" in str(e),
    )
    assert selective_out.should_retry(OutputValidationError("bad score")) is True
    assert selective_out.should_retry(OutputValidationError("bad title")) is False

    eg_ok = ExcGroup("eg", [_HttpStatusError(429), _HttpStatusError(503)])
    eg_mixed = ExcGroup("eg", [_HttpStatusError(429), _HttpStatusError(400)])
    assert policy.should_retry(eg_ok) is True
    assert policy.should_retry(eg_mixed) is False

    @node(
        retry=RetryPolicy(
            max_attempts=2,
            delay=0.0,
            retry_if=lambda e: isinstance(e, ValueError) and "retry" in str(e),
        )
    )
    def pickled_retry(flag: str) -> str:
        if current_context().node.attempt == 1:
            raise ValueError(flag)
        return "recovered"

    restored = loads(dumps(pickled_retry))
    assert rt.run(restored, "retry-me") == "recovered"
    with pytest.raises(ValueError, match="stop-now"):
        rt.run(restored, "stop-now")


def test_last_error_self_healing_isolation_and_context_pickle() -> None:
    seen_errors: list[ErrorRecord | None] = []
    downstream_last: list[ErrorRecord | None] = []

    @node(
        retry=RetryPolicy(
            max_attempts=3,
            delay=0.0,
            retry_on=(OutputValidationError,),
        )
    )
    def extract_report(title: str) -> _ReportModel:
        err = current_context().node.last_error
        seen_errors.append(err)
        if err is None:
            return {"title": title}  # type: ignore[return-value]
        assert "score" in err.message and err.node_name == "extract_report"
        return {"title": title, "score": 98}  # type: ignore[return-value]

    @node
    def after_heal(report: _ReportModel) -> int:
        downstream_last.append(current_context().node.last_error)
        return report.score

    rt = Runtime()
    assert rt.run(extract_report >> after_heal, "Q4") == 98
    assert seen_errors[0] is None and seen_errors[1] is not None
    assert seen_errors[1].matches(OutputValidationError)
    assert downstream_last == [None]

    sample_err = ErrorRecord.from_exception(ValueError("bad"))
    ctx = NodeContext(path="s0/@n", attempt=2, last_error=sample_err)
    for roundtripped in (pickle.loads(pickle.dumps(ctx)), loads(dumps(ctx))):
        assert roundtripped == ctx and roundtripped.last_error == sample_err


async def test_retry_exhausted_attempt_errors_truncation_and_notes() -> None:
    rt = Runtime()

    @node(
        timeout=0.02,
        retry=RetryPolicy(
            max_attempts=3,
            delay=0.0,
            retry_on=(Exception, OutputValidationError),
        ),
    )
    async def hetero_fail() -> _ReportModel:
        attempt = current_context().node.attempt
        if attempt == 1:
            raise ConnectionError("net-down")
        if attempt == 2:
            await anyio.sleep(0.2)
        return {"title": "only-title"}  # type: ignore[return-value]

    with pytest.raises(RetryExhaustedError) as hetero_info:
        await rt.arun(hetero_fail)
    err = hetero_info.value
    assert err.attempts == 3 and err.node_path == "/@hetero_fail"
    assert len(err.attempt_errors) == 3
    assert "#1 ConnectionError: net-down" in err.attempt_errors[0]
    assert "#2 NodeTimeoutError:" in err.attempt_errors[1]
    assert "#3 OutputValidationError:" in err.attempt_errors[2]

    @node(retry=RetryPolicy(max_attempts=12, delay=0.0))
    def fail_twelve() -> int:
        raise RuntimeError(f"fail-{current_context().node.attempt}")

    with pytest.raises(RetryExhaustedError) as twelve_info:
        await rt.arun(fail_twelve)
    assert len(twelve_info.value.attempt_errors) == 12
    if sys.version_info >= (3, 11):
        notes12 = "\n".join(getattr(twelve_info.value, "__notes__", ()))
        assert "... (2 more attempt(s) omitted)" in notes12

    @node(
        retry=RetryPolicy(max_attempts=5, delay=0.05, max_total=0.02),
    )
    def budget_exhaust() -> int:
        raise RuntimeError("transient-outage")

    with pytest.raises(RetryExhaustedError) as budget_info:
        await rt.arun(budget_exhaust)
    assert "after 1 attempt(s): RuntimeError: transient-outage" in str(
        budget_info.value
    )


@dataclass(frozen=True, slots=True)
class _FrozenSlottedDomainError(Exception):
    code: str

    def __str__(self) -> str:
        return f"frozen-slotted:{self.code}"


class _WeakrefableDomainError(Exception):
    pass


async def test_non_mutating_error_attribution_frozen_exceptions_and_zero_gc_leak() -> (
    None
):
    rt = Runtime()

    @node(fallback=lambda err: err)
    def raise_frozen(x: int) -> int:
        raise _FrozenDomainError(f"E{x}")

    @node(timeout=10.0)
    async def fail_slotted_timed(code: str) -> str:
        raise _FrozenSlottedDomainError(code)

    res_frozen = await rt.arun(raise_frozen, 7)
    assert isinstance(res_frozen, ErrorRecord)
    assert res_frozen.node_name == "raise_frozen"
    assert res_frozen.node_path == "/@raise_frozen"

    fb_slotted = await rt.arun(fail_slotted_timed.with_fallback(lambda err: err), "S1")
    assert isinstance(fb_slotted, ErrorRecord)
    assert fb_slotted.matches(_FrozenSlottedDomainError)

    loop_errors: list[ErrorRecord] = []

    @node(fallback=lambda err: err)
    def fail_loop(x: int) -> int:
        raise ValueError(f"iter-{x}")

    @node
    def record_loop(err: ErrorRecord) -> int:
        loop_errors.append(err)
        return len(loop_errors)

    assert await rt.arun(loop(fail_loop >> record_loop, max_steps=5), 0) == 5
    assert [(e.node_name, e.node_path) for e in loop_errors] == [
        ("fail_loop", f"/i{k}/s0/@fail_loop") for k in range(5)
    ]

    exc_refs: list[weakref.ref[BaseException]] = []

    @node(fallback=lambda err: err.message)
    def raise_weakrefable(i: int) -> str:
        err = _WeakrefableDomainError(f"ephemeral-{i}")
        exc_refs.append(weakref.ref(err))
        raise err

    assert await rt.arun(each(raise_weakrefable, concurrency=1), [1, 2, 3]) == [
        "ephemeral-1",
        "ephemeral-2",
        "ephemeral-3",
    ]
    gc.collect()
    assert all(ref() is None for ref in exc_refs)


def test_retry_notes_and_non_exception_tuple_attribute() -> None:
    @node(retry=RetryPolicy(max_attempts=3, delay=0.0, retry_on=(RuntimeError,)))
    def non_retryable_on_second() -> int:
        if current_context().node.attempt == 1:
            raise RuntimeError("transient-1")
        raise ValueError("fatal-2")

    rt = Runtime()
    with pytest.raises(ValueError, match="fatal-2") as val_err:
        rt.run(non_retryable_on_second)
    if sys.version_info >= (3, 11):
        notes = "\n".join(getattr(val_err.value, "__notes__", ()))
        assert "attempt=2" in notes and "attempt=1" not in notes

    class _CodedTupleError(Exception):
        def __init__(self, message: str, codes: tuple[str, ...]) -> None:
            super().__init__(message)
            self.exceptions = codes

    sample = _CodedTupleError("sample", ("code-1", "code-2"))
    rec = ErrorRecord.from_exception(sample)
    assert rec.matches(_CodedTupleError) and rec.sub_errors == ()
    assert RetryPolicy().should_retry(sample) is True
    assert RetryPolicy(retry_on=(_CodedTupleError,)).should_retry(sample) is True
    assert RetryPolicy(retry_on=(KeyError,)).should_retry(sample) is False


async def test_timeout_middleware_rejects_preset_cancel_event() -> None:
    preset_cancel = threading.Event()
    calls = 0

    class InjectCancel:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, cancel_event=preset_cancel))

    @node(timeout=1.0)
    async def guarded_node(x: int) -> int:
        nonlocal calls
        calls += 1
        return x * 2

    stacks = (
        Runtime(middlewares=default_middlewares(per_attempt=[InjectCancel()])),
        Runtime(middlewares=[InjectCancel(), TimeoutMiddleware()]),
    )

    preset_cancel.set()
    for rt in stacks:
        with pytest.raises(StreamletError, match="cancelled") as err:
            await rt.arun(guarded_node, 21)
        assert err.value.retryable is False
        assert err.value.node_name == "guarded_node"
    assert calls == 0

    preset_cancel.clear()
    for rt in stacks:
        assert await rt.arun(guarded_node, 21) == 42
    assert calls == 2


async def test_retry_max_total_narrows_attempt_timeout_and_outer_fallback_budget() -> (
    None
):
    rt = Runtime()
    attempt_budgets: list[tuple[int, float | None]] = []

    @node(
        timeout=10.0,
        retry=RetryPolicy(max_attempts=5, delay=0.0, max_total=0.12),
    )
    async def slow_then_hang() -> str:
        ctx = current_context()
        attempt_budgets.append((ctx.node.attempt, ctx.node.remaining_timeout()))
        if ctx.node.attempt == 1:
            await anyio.sleep(0.08)
            raise ConnectionError("fail after 80ms")
        await anyio.sleep(5.0)
        return "never"

    t0 = time.monotonic()
    with pytest.raises(RetryExhaustedError) as exc_info:
        await rt.arun(slow_then_hang)
    assert (time.monotonic() - t0) < 0.45
    assert isinstance(exc_info.value.last_exception, NodeTimeoutError)
    assert len(attempt_budgets) == 2
    assert attempt_budgets[1][1] is not None and attempt_budgets[1][1] < 0.08

    @node(retry=RetryPolicy(max_attempts=3, delay=0.0, max_total=0.06))
    async def hang_only_total() -> str:
        await anyio.sleep(5.0)
        return "never"

    t1 = time.monotonic()
    with pytest.raises(RetryExhaustedError):
        await rt.arun(hang_only_total)
    assert (time.monotonic() - t1) < 0.35

    def fb_read_rem(err: ErrorRecord) -> float | None:
        del err
        return current_context().node.remaining_timeout()

    @node(timeout=2.0, fallback=fb_read_rem)
    def instant_fail() -> float | None:
        raise ValueError("fail")

    rt_outer = Runtime(middlewares=default_middlewares(outer=[TimeoutMiddleware()]))
    rem_in_fb = await rt_outer.arun(instant_fail)
    assert rem_in_fb is not None and 0.0 < rem_in_fb <= 2.0


async def test_node_context_args_in_fallback_and_call_tracker_isolation() -> None:
    def claude_fb(err: ErrorRecord) -> str:
        nc = current_context().node
        return (
            f"fb[{nc.name}]:arg={nc.args[0]}:temp={nc.kwargs.get('temperature')}:"
            f"err={err.type_name.split('.')[-1]}"
        )

    @node(name="gpt4", fallback=claude_fb)
    async def call_gpt4(prompt: int, *, temperature: float = 0.7) -> str:
        await anyio.sleep(0.005 if prompt == 1 else 0.001)
        raise ConnectionError(f"down:{prompt}:{temperature}")

    rt = Runtime()
    assert (
        await rt.arun(call_gpt4, "not-int", temperature=0.2)
        == "fb[gpt4]:arg=not-int:temp=0.2:err=InputValidationError"
    )
    out_a, out_b = await rt.arun(
        parallel(
            call_gpt4.with_name("gpt4_a"),
            call_gpt4.with_name("gpt4_b"),
        ),
        1,
        temperature=0.9,
    )
    assert out_a == "fb[gpt4_a]:arg=1:temp=0.9:err=ConnectionError"
    assert out_b == "fb[gpt4_b]:arg=1:temp=0.9:err=ConnectionError"

    observed_attempts: list[tuple[str, int]] = []

    async def observe_latest(call: NodeCall, call_next: NextCall) -> Any:
        try:
            res = await call_next(call)
            observed_attempts.append((call.spec.name, call.latest_attempt))
            return res
        except Exception:
            observed_attempts.append((call.spec.name, call.latest_attempt))
            raise

    rt_obs = Runtime(middlewares=default_middlewares(before_retry=[observe_latest]))
    inner_tries = 0
    outer_tries = 0

    @node(retry=RetryPolicy(max_attempts=5, delay=0.0))
    async def inner_flaky() -> str:
        nonlocal inner_tries
        inner_tries += 1
        if inner_tries < 4:
            raise RuntimeError("inner")
        return "inner-ok"

    @node(retry=RetryPolicy(max_attempts=3, delay=0.0))
    async def outer_flaky() -> str:
        nonlocal outer_tries
        outer_tries += 1
        if outer_tries == 1:
            raise RuntimeError("outer")
        return await rt_obs.arun(inner_flaky)

    assert await rt_obs.arun(outer_flaky) == "inner-ok"
    assert observed_attempts == [("inner_flaky", 4), ("outer_flaky", 2)]


async def test_fallback_context_attempt_matches_error_record_attempts() -> None:
    def sync_fb(err: ErrorRecord) -> tuple[int, int]:
        return current_context().node.attempt, err.attempts

    async def async_fb(err: ErrorRecord) -> tuple[int, int]:
        await anyio.lowlevel.checkpoint()
        return current_context().node.attempt, err.attempts

    @node(retry=RetryPolicy(max_attempts=3, delay=0.0))
    def always_fail() -> int:
        raise RuntimeError("boom")

    rt = Runtime()
    assert await rt.arun(always_fail.with_fallback(sync_fb)) == (3, 3)
    assert await rt.arun(always_fail.with_fallback(async_fb)) == (3, 3)
