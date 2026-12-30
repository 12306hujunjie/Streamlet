"""User usecase tests: error handling, retries, timeouts, and cancellation."""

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
    Flow,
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
from streamlet.exceptions import (
    FlowControlSignal,
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
    RetryExhaustedError,
    RoutingError,
    UnexpectedAwaitableError,
)
from streamlet.plugins import (
    FallbackMiddleware,
    LoggingMiddleware,
    NextCall,
    NodeCall,
    NodeContext,
    TimeoutMiddleware,
    dumps,
    loads,
)
from streamlet.runtime import default_middlewares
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
    assert NodeTimeoutError("t", timeout_seconds=1.5).retryable is True
    assert isinstance(NodeTimeoutError("t"), TimeoutError)
    assert RetryExhaustedError("r").retryable is False
    assert UnexpectedAwaitableError("s").retryable is False
    assert isinstance(UnexpectedAwaitableError("s"), TypeError)
    assert issubclass(FlowControlSignal, BaseException)
    assert not issubclass(FlowControlSignal, Exception)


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
    assert rec_blocked.retryable is False
    assert len(rec_blocked.sub_errors) == 2
    assert not rec_blocked.matches(ValueError)
    assert rec_blocked.matches(ValueError, InputValidationError)

    eg_same = ExcGroup("eg", [ValueError("v1"), ExcGroup("sub", [ValueError("v2")])])
    rec_same = ErrorRecord.from_exception(eg_same)
    assert rec_same.retryable is True
    assert len(rec_same.sub_errors) == 2
    assert rec_same.matches(ValueError)
    assert rec_same.cause is not None

    rec_sig = ErrorRecord.from_exception(
        FlowControlSignal("wait", node_path="/x[hitl:a]")
    )
    assert rec_sig.retryable is False and rec_sig.node_path == "/x[hitl:a]"

    rec_rt = ErrorRecord.from_exception(
        RoutingError("no branch", node_path="/s1/$route")
    )
    assert rec_rt.retryable is False and rec_rt.node_path == "/s1/$route"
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
        retry=RetryPolicy(max_attempts=3, delay_seconds=0.0),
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

    # Non-retryable failure on attempt 2 reports actual attempts == 2
    @node(
        retry=RetryPolicy(max_attempts=4, delay_seconds=0.0, retry_on=(RuntimeError,)),
        fallback=lambda err: (err.attempts, err.matches(ValueError)),
    )
    def second_attempt_non_retryable() -> int:
        if current_context().node.attempt == 1:
            raise RuntimeError("transient")
        raise ValueError("fatal")

    assert await rt.arun(second_attempt_non_retryable) == (2, True)

    # Input & output validation failures trigger fallback, and fallback returning
    # None or ErrorRecord is NOT rejected by main node's return-type validator
    @node(fallback=lambda err: (err.matches(InputValidationError), None))
    def strict_in(x: int) -> int:
        return x

    @node(fallback=lambda err: err)
    def strict_out(x: int) -> int:
        return f"bad:{x}"  # type: ignore[return-value]

    assert await rt.arun(strict_in, "not-an-int") == (True, None)
    out_fb = await rt.arun(strict_out, 1)
    assert isinstance(out_fb, ErrorRecord) and out_fb.matches(OutputValidationError)

    # Timeout triggers fallback, and fallback sees remaining_timeout() is None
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

    # Outer TimeoutMiddleware + inner FallbackMiddleware preserves outer deadline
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

    # each() partial failure with fallback returning None or ErrorRecord
    @node
    def parse_pos(x: int) -> int:
        if x < 0:
            raise ValueError(f"neg:{x}")
        return x * 10

    res_none = await rt.arun(each(parse_pos.with_fallback(lambda: None)), [1, -2, 3])
    assert res_none == [10, None, 30]
    res_err = await rt.arun(each(parse_pos.with_fallback(lambda err: err)), [1, -2])
    assert res_err[0] == 10 and isinstance(res_err[1], ErrorRecord)
    assert res_err[1].node_path == "/e1/@parse_pos"


async def test_node_fallback_non_blocking_state_propagation_and_cancel_safety() -> None:
    # Sync fallback runs off event loop thread and can access ctx.state sync bridge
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

    # Fallback raising its own exception propagates cleanly
    def broken_fb(err: ErrorRecord) -> int:
        raise RuntimeError(f"fb-crashed:{err.message}")

    @node(fallback=broken_fb)
    def fail_then_fb_crash() -> int:
        raise ValueError("orig")

    with pytest.raises(RuntimeError, match="fb-crashed:orig"):
        await rt.arun(fail_then_fb_crash)

    # Sync fallback returning awaitable raises UnexpectedAwaitableError
    def bad_sync_fb() -> Any:
        async def _c() -> int:
            return 1

        return _c()

    @node(fallback=bad_sync_fb)
    def fail_for_awaitable_fb() -> int:
        raise ValueError("x")

    with pytest.raises(UnexpectedAwaitableError):
        await rt.arun(fail_for_awaitable_fb)

    # Cancellation, FlowControlSignal, and FlowDefinitionError NEVER trigger fallback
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

    @node(fallback=spy_fb)
    def raise_signal() -> int:
        raise FlowControlSignal("suspend")

    with anyio.move_on_after(0.02) as outer:
        await rt.arun(slow_cancellable)
    assert outer.cancelled_caught is True
    with pytest.raises(FlowDefinitionError, match="hard wire"):
        await rt.arun(raise_wiring)
    with pytest.raises(FlowControlSignal, match="suspend"):
        await rt.arun(raise_signal)
    assert fb_called is False


async def test_fallback_nested_staticmethod_and_partial_wrappers() -> None:
    class AsyncCallableObj:
        async def __call__(self, prefix: str, err: ErrorRecord) -> str:
            await anyio.lowlevel.checkpoint()
            return f"{prefix}:{err.node_name}:{err.message}"

    class GenCallableObj:
        def __call__(self, _err: ErrorRecord) -> Any:
            yield 1

    async def async_prefix(prefix: str, err: ErrorRecord) -> str:
        await anyio.lowlevel.checkpoint()
        return f"{prefix}:{err.node_name}:{err.message}"

    async def async_plain(err: ErrorRecord) -> str:
        await anyio.lowlevel.checkpoint()
        return f"nested:{err.message}"

    def gen_fn(_err: ErrorRecord) -> Any:
        yield 1

    @node
    def boom() -> int:
        raise ValueError("oops")

    rt = Runtime()
    assert (
        await rt.arun(
            boom.with_fallback(functools.partial(AsyncCallableObj(), "obj"))  # type: ignore[call-overload]
        )
        == "obj:boom:oops"
    )
    assert (
        await rt.arun(
            boom.with_fallback(functools.partial(staticmethod(async_prefix), "sm"))  # type: ignore[call-overload]
        )
        == "sm:boom:oops"
    )
    assert (
        await rt.arun(
            boom.with_fallback(staticmethod(staticmethod(async_plain)))  # type: ignore[call-overload]
        )
        == "nested:oops"
    )
    for bad_wrapped in (
        functools.partial(GenCallableObj()),
        functools.partial(staticmethod(gen_fn)),
        staticmethod(staticmethod(gen_fn)),
    ):
        with pytest.raises(FlowDefinitionError, match="generator"):
            boom.with_fallback(bad_wrapped)  # type: ignore[call-overload]


def test_retry_policy_validation_should_retry_and_delay() -> None:
    p = RetryPolicy(
        max_attempts=3,
        delay_seconds=0.1,
        backoff_factor=2.0,
        max_delay_seconds=0.5,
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
    assert (
        p.should_retry(ExcGroup("outer", [NonRetryGroup("mid", [ValueError("v")])]))
        is False
    )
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
    assert p_all.should_retry(RetryExhaustedError("exhausted")) is False
    for hard_err in (
        FlowDefinitionError("w"),
        InputValidationError("i"),
        RetryExhaustedError("r"),
        UnexpectedAwaitableError("s"),
    ):
        assert p_all.should_retry(ExcGroup("eg", [ValueError("ok"), hard_err])) is False

    assert 0.0 <= p.compute_delay(1) <= 0.5
    assert 0.0 <= p.compute_delay(10000) <= 0.5
    assert (
        RetryPolicy(
            delay_seconds=1.0, backoff_factor=1e300, max_delay_seconds=5.0
        ).compute_delay(5)
        == 5.0
    )

    rp_neg_zero = RetryPolicy(delay_seconds=-0.0, max_delay_seconds=-0.0, jitter=-0.0)
    assert math.copysign(1.0, rp_neg_zero.delay_seconds) == 1.0
    assert math.copysign(1.0, rp_neg_zero.max_delay_seconds) == 1.0
    assert math.copysign(1.0, rp_neg_zero.jitter) == 1.0
    assert rp_neg_zero.compute_delay(1) == 0.0
    for bad_attempt in (0, -1, True, 1.5, "1"):
        with pytest.raises((TypeError, ValueError)):
            rp_neg_zero.compute_delay(bad_attempt)  # type: ignore[arg-type]

    for bad_kwargs in (
        {"max_attempts": 0},
        {"max_attempts": True},
        {"max_attempts": "2"},
        {"delay_seconds": -0.1},
        {"delay_seconds": float("nan")},
        {"delay_seconds": float("inf")},
        {"delay_seconds": 10**400},
        {"delay_seconds": False},
        {"max_total_seconds": 0.0},
        {"backoff_factor": 0.5},
        {"jitter": 1.5},
        {"retry_on": ()},
        {"retry_on": (KeyboardInterrupt,)},
    ):
        with pytest.raises((TypeError, ValueError)):
            RetryPolicy(**bad_kwargs)  # type: ignore[arg-type]


async def test_retry_budgets_backoff_and_single_attempt_passthrough() -> None:
    @node(timeout=0.03, retry=RetryPolicy(max_attempts=2, delay_seconds=0.0))
    async def slow_async() -> int:
        await asyncio.sleep(1.0)
        return 1

    with pytest.raises(RetryExhaustedError) as exc_info:
        await Runtime().arun(slow_async)
    assert isinstance(exc_info.value.__cause__, NodeTimeoutError)

    @node(retry=RetryPolicy(max_attempts=5, delay_seconds=0.05, max_total_seconds=0.02))
    def slow_backoff() -> int:
        raise RuntimeError("boom")

    with pytest.raises(RetryExhaustedError, match="max_total_seconds"):
        await Runtime().arun(slow_backoff)

    @node(retry=RetryPolicy(max_attempts=1, delay_seconds=0.0))
    def single_attempt_fail() -> int:
        raise ValueError("direct-err")

    with pytest.raises(ValueError, match="direct-err"):
        await Runtime().arun(single_attempt_fail)

    backoff_tries = 0

    @node(retry=RetryPolicy(max_attempts=2, delay_seconds=0.01))
    def recover_after_backoff() -> int:
        nonlocal backoff_tries
        backoff_tries += 1
        if backoff_tries == 1:
            raise RuntimeError("retry-sleep")
        return 99

    assert await Runtime().arun(recover_after_backoff) == 99
    assert backoff_tries == 2


async def test_timeout_attribution_node_and_middleware_override() -> None:
    seen_timeouts: list[float | None] = []
    attempts = 0

    class CapTimeoutMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, timeout_seconds=0.2))

    class InspectMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            seen_timeouts.append(call.timeout_seconds)
            return await call_next(call)

    @node(timeout=10.0, retry=RetryPolicy(max_attempts=3, delay_seconds=0.0))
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
    assert len(seen_timeouts) == 3
    assert all(t is not None and t <= 0.2 for t in seen_timeouts)

    @node(timeout=0.02)
    async def short_node() -> int:
        await anyio.sleep(1.0)
        return 1

    with pytest.raises(NodeTimeoutError) as nt_exc:
        await Runtime().arun(short_node)
    assert nt_exc.value.timeout_seconds == 0.02
    assert nt_exc.value.node_name == "short_node"

    class ShortInjectMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, timeout_seconds=0.02))

    @node
    async def unconfigured_slow() -> str:
        await anyio.sleep(1.0)
        return "done"

    rt_inject = Runtime(middlewares=default_middlewares(before_retry=[ShortInjectMW()]))
    injected_fb = await rt_inject.arun(unconfigured_slow.with_fallback(lambda err: err))
    assert isinstance(injected_fb, ErrorRecord)
    assert injected_fb.matches(NodeTimeoutError)
    assert injected_fb.node_name == "unconfigured_slow"


async def test_business_timeout_and_swallowed_cancel() -> None:
    @node(timeout=2.0)
    async def biz_timeout() -> int:
        raise TimeoutError("upstream socket")

    with pytest.raises(TimeoutError, match="upstream socket") as biz_exc:
        await Runtime().arun(biz_timeout)
    assert not isinstance(biz_exc.value, NodeTimeoutError)

    # Inner node swallowing CancelledError still raises NodeTimeoutError
    @node(timeout=0.03)
    async def swallow_cancel_node() -> str:
        try:
            await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            return "swallowed"
        return "done"

    with pytest.raises(NodeTimeoutError):
        await Runtime().arun(swallow_cancel_node)


async def test_outer_cancel_with_shielded_cleanup_penetrates_timeouts() -> None:
    cleanup_completed = 0
    retry_attempts = 0

    @node(timeout=0.01)
    async def shielded_node() -> str:
        nonlocal cleanup_completed
        try:
            await anyio.sleep(1.0)
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.sleep(0.04)
                cleanup_completed += 1
        return "unreachable"

    @node(timeout=0.01, retry=RetryPolicy(max_attempts=3, delay_seconds=0.0))
    async def shielded_retry_node() -> str:
        nonlocal retry_attempts
        retry_attempts += 1
        try:
            await anyio.sleep(1.0)
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.sleep(0.04)
        return "unreachable"

    rt = Runtime()
    with anyio.move_on_after(0.02) as outer_node:
        await rt.arun(shielded_node)
    assert outer_node.cancelled_caught is True

    fb_res: Any = "unset"
    with anyio.move_on_after(0.02) as outer_fb:
        fb_res = await rt.arun(shielded_node.with_fallback(lambda: "swallowed"))
    assert outer_fb.cancelled_caught is True
    assert fb_res == "unset"

    with anyio.move_on_after(0.02) as outer_retry:
        await rt.arun(shielded_retry_node)
    assert outer_retry.cancelled_caught is True
    assert retry_attempts == 1
    assert cleanup_completed == 2


async def test_cancellation_symmetry_across_scopes_and_shielded_cleanup() -> None:
    move_states: list[tuple[bool, bool, bool]] = []
    move_ctxs: list[Any] = []

    @node
    async def slow_async() -> str:
        ctx = current_context()
        move_ctxs.append(ctx)
        try:
            await anyio.sleep(5.0)
        except anyio.get_cancelled_exc_class():
            before = ctx.node.is_cancelled()
            with anyio.CancelScope(shield=True):
                await anyio.lowlevel.checkpoint()
                in_shield = ctx.node.is_cancelled()
                in_worker = await anyio.to_thread.run_sync(ctx.node.is_cancelled)
            move_states.append((before, in_shield, in_worker))
            raise
        return "done"

    with anyio.move_on_after(0.02):
        await Runtime().arun(slow_async)
    assert move_states == [(True, True, True)]
    assert move_ctxs[-1].node.is_cancelled() is True

    # Cleanup flow inside CancelScope(shield=True) after outer cancel runs cleanly
    cleanup_seen: list[bool] = []

    @node(timeout=1.0)
    async def cleanup_node() -> str:
        cleanup_seen.append(current_context().node.is_cancelled())
        return "cleaned"

    @node
    async def outer_with_shielded_cleanup() -> str:
        try:
            await anyio.sleep(5.0)
        finally:
            with anyio.CancelScope(shield=True):
                res = await Runtime().arun(cleanup_node)
                assert res == "cleaned"
        return "unreachable"

    with anyio.move_on_after(0.02):
        await Runtime().arun(outer_with_shielded_cleanup)
    assert cleanup_seen == [False]


async def test_cancel_event_isolation_and_sync_node_cancel() -> None:
    external_cancel = threading.Event()
    attempts = 0
    seen_cancelled: list[bool] = []

    class InjectCancelMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, cancel_event=external_cancel))

    @node(timeout=0.03, retry=RetryPolicy(max_attempts=2, delay_seconds=0.0))
    async def timeout_then_succeed() -> str:
        nonlocal attempts
        attempts += 1
        seen_cancelled.append(current_context().node.is_cancelled())
        if attempts == 1:
            await asyncio.sleep(0.5)
        return "healed"

    rt = Runtime(middlewares=default_middlewares(before_retry=[InjectCancelMW()]))
    assert await rt.arun(timeout_then_succeed) == "healed"
    assert attempts == 2 and seen_cancelled == [False, False]
    assert external_cancel.is_set() is False

    external_cancel.set()
    with pytest.raises(StreamletError, match="cancelled") as cancel_err:
        await rt.arun(timeout_then_succeed)
    assert cancel_err.value.node_name == "timeout_then_succeed"
    assert cancel_err.value.retryable is False
    assert attempts == 2

    # Pre-cancelled external event also fails fast without RetryMiddleware
    @node
    def quick() -> int:
        return 1

    with pytest.raises(StreamletError, match="cancelled") as no_mw_err:
        await Runtime(middlewares=[InjectCancelMW()]).arun(quick)
    assert no_mw_err.value.node_name == "quick"
    assert no_mw_err.value.retryable is False

    # Normal completion & non-cancel business error freeze is_cancelled() == False
    post_err_cancel = threading.Event()
    err_ctx_holder: list[Any] = []

    class InjectPostErrMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, cancel_event=post_err_cancel))

    @node(timeout=2.0)
    async def biz_err_node() -> int:
        err_ctx_holder.append(current_context())
        raise ValueError("plain-biz-err")

    with pytest.raises(ValueError, match="plain-biz-err"):
        await Runtime(
            middlewares=default_middlewares(before_retry=[InjectPostErrMW()])
        ).arun(biz_err_node)
    post_err_cancel.set()
    assert err_ctx_holder[0].node.is_cancelled() is False

    # Blocking sync node sees NodeTimeoutError cancel
    cancelled_seen = threading.Event()

    @node(timeout=0.05)
    def blocking_sync() -> int:
        ctx = current_context()
        for _ in range(100):
            if ctx.node.is_cancelled():
                cancelled_seen.set()
                return -1
            time.sleep(0.01)
        return 0

    with pytest.raises(NodeTimeoutError):
        await Runtime().arun(blocking_sync)
    assert cancelled_seen.wait(timeout=1.0)


async def test_siblings_is_cancelled_on_par_fail_fast_and_outer_cancel() -> None:
    saved_ctxs: list[Any] = []

    @node(timeout=2.0)
    async def async_ok() -> int:
        saved_ctxs.append(current_context())
        return 1

    @node(timeout=2.0)
    def sync_ok() -> int:
        saved_ctxs.append(current_context())
        return 2

    assert await Runtime().arun(parallel(async_ok, sync_ok)) == (1, 2)
    assert all(ctx.node.is_cancelled() is False for ctx in saved_ctxs)

    sync_started = threading.Event()
    async_started = asyncio.Event()
    sync_cancelled = threading.Event()
    in_except_cancelled: list[bool] = []
    sync_ctx_holder: list[Any] = []
    async_ctx_holder: list[Any] = []
    boom_ctx_holder: list[Any] = []
    fast_ok_ctx_holder: list[Any] = []

    @node
    async def fast_ok_sibling() -> int:
        fast_ok_ctx_holder.append(current_context())
        return 10

    @node
    def slow_sync_branch() -> int:
        ctx = current_context()
        sync_ctx_holder.append(ctx)
        sync_started.set()
        for _ in range(200):
            if ctx.node.is_cancelled():
                sync_cancelled.set()
                return -1
            time.sleep(0.01)
        return 0

    @node
    async def slow_async_branch() -> int:
        ctx = current_context()
        async_ctx_holder.append(ctx)
        async_started.set()
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            in_except_cancelled.append(ctx.node.is_cancelled())
            raise
        return 0

    @node(timeout=2.0)
    async def boom_branch() -> int:
        boom_ctx_holder.append(current_context())
        await async_started.wait()
        await anyio.to_thread.run_sync(sync_started.wait)
        raise RuntimeError("business-boom")

    with pytest.raises(RuntimeError, match="business-boom"):
        await Runtime().arun(
            parallel(
                fast_ok_sibling,
                parallel(slow_sync_branch, slow_async_branch),
                boom_branch,
            )
        )
    assert sync_cancelled.wait(timeout=1.0)
    assert in_except_cancelled == [True]
    assert fast_ok_ctx_holder[0].node.is_cancelled() is False
    assert boom_ctx_holder[0].node.is_cancelled() is False
    assert sync_ctx_holder[0].node.is_cancelled() is True
    assert async_ctx_holder[0].node.is_cancelled() is True

    ft_in_except: list[bool] = []
    ft_ctx_holder: list[Any] = []

    @node
    async def slow_no_timeout() -> int:
        ctx = current_context()
        ft_ctx_holder.append(ctx)
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            ft_in_except.append(ctx.node.is_cancelled())
            raise
        return 0

    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.03):
            await Runtime().arun(slow_no_timeout)
    assert ft_in_except == [True]
    assert ft_ctx_holder[0].node.is_cancelled() is True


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
    assert len(sync_exc_holder) == 1
    assert sync_exc_holder[0].__context__ is None

    with pytest.raises(ValueError, match="clean-err") as async_exc:
        await Runtime().arun(boom)
    assert async_exc.value.__context__ is None

    class BrokenStrError(Exception):
        def __str__(self) -> str:
            raise RuntimeError("str exploded")

    @node(retry=RetryPolicy(max_attempts=2, delay_seconds=0.0))
    def raise_broken() -> int:
        raise BrokenStrError()

    log_mw = LoggingMiddleware(logger_name="streamlet.broken_str", level=logging.INFO)
    rt_log = Runtime(middlewares=default_middlewares(before_retry=[log_mw]))
    with (
        caplog.at_level(logging.INFO, logger="streamlet.broken_str"),
        pytest.raises(RetryExhaustedError),
    ):
        await rt_log.arun(raise_broken)
    assert "Node failed:" in caplog.text

    res_err = await rt_log.arun(raise_broken.with_fallback(lambda err: err))
    assert isinstance(res_err, ErrorRecord)
    assert "BrokenStrError" in res_err.message
    assert "__str__ raised RuntimeError" in res_err.message
    caught_msg = await rt_log.arun(raise_broken.with_fallback(lambda err: err.message))
    assert "__str__ raised RuntimeError" in caught_msg


async def test_shielded_cleanup_flow_succeeds_under_timeout_and_par_cancel() -> None:
    rt = Runtime()
    cleanup_records: list[tuple[str, bool]] = []

    @node
    async def cleanup_a(tag: str) -> str:
        cleanup_records.append((f"{tag}:a", current_context().node.is_cancelled()))
        await anyio.sleep(0.005)
        return f"cleaned:{tag}"

    @node
    def cleanup_b(msg: str) -> str:
        cleanup_records.append((msg, current_context().node.is_cancelled()))
        return f"{msg}:done"

    cleanup_flow = cleanup_a >> cleanup_b
    node_to_results: list[tuple[str, bool, bool]] = []

    @node(timeout=0.02)
    async def timed_with_cleanup() -> str:
        ctx = current_context()
        try:
            await anyio.sleep(5.0)
            return "never"
        finally:
            before = ctx.node.is_cancelled()
            with anyio.CancelScope(shield=True):
                res = await rt.arun(cleanup_flow, "node_timeout")
            after = ctx.node.is_cancelled()
            node_to_results.append((res, before, after))

    with pytest.raises(NodeTimeoutError):
        await rt.arun(timed_with_cleanup)
    assert node_to_results == [("cleaned:node_timeout:done", True, True)]

    par_started = asyncio.Event()
    par_results: list[tuple[str, bool]] = []

    @node
    async def slow_sibling() -> str:
        ctx = current_context()
        par_started.set()
        try:
            await anyio.sleep(5.0)
            return "never"
        finally:
            with anyio.CancelScope(shield=True):
                res = await rt.arun(cleanup_flow, "par_fail_fast")
            par_results.append((res, ctx.node.is_cancelled()))

    @node
    async def fast_boom() -> str:
        await par_started.wait()
        raise RuntimeError("sibling-failed")

    with pytest.raises(RuntimeError, match="sibling-failed"):
        await rt.arun(parallel(slow_sibling, fast_boom))
    assert par_results == [("cleaned:par_fail_fast:done", True)]
    assert cleanup_records == [
        ("node_timeout:a", False),
        ("cleaned:node_timeout", False),
        ("par_fail_fast:a", False),
        ("cleaned:par_fail_fast", False),
    ]


async def test_unshielded_nested_arun_and_dynamic_subflow_inherit_cancellation() -> (
    None
):
    rt = Runtime()
    unshielded_ran = False

    @node
    async def unshielded_inner() -> str:
        nonlocal unshielded_ran
        await anyio.sleep(0.01)
        unshielded_ran = True
        return "should-not-complete"

    @node(timeout=0.02)
    async def timed_unshielded() -> str:
        try:
            await anyio.sleep(5.0)
            return "never"
        finally:
            await rt.arun(unshielded_inner)

    with pytest.raises(NodeTimeoutError):
        await rt.arun(timed_unshielded)
    assert unshielded_ran is False

    sub_cancelled: list[bool] = []

    @node
    async def slow_sub_leaf() -> str:
        ctx = current_context()
        try:
            await anyio.sleep(5.0)
            return "never"
        finally:
            sub_cancelled.append(ctx.node.is_cancelled())

    @node
    async def spawn_sub() -> Any:
        return slow_sub_leaf

    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.06):
            await rt.arun(spawn_sub)
    assert sub_cancelled == [True]


async def test_external_cancel_beats_node_timeout_across_scopes() -> None:
    rt = Runtime()
    entered = anyio.Event()
    in_cleanup = anyio.Event()
    release_cleanup: anyio.Event | None = None

    @node(name="shielded_cleanup", timeout=0.05)
    async def shielded_cleanup() -> str:
        entered.set()
        try:
            await anyio.sleep(5.0)
        finally:
            with anyio.CancelScope(shield=True):
                in_cleanup.set()
                if release_cleanup is not None:
                    await release_cleanup.wait()
                else:
                    await anyio.sleep(0.18)
        return "done"

    def _reset(*, manual_release: bool) -> anyio.Event | None:
        nonlocal entered, in_cleanup, release_cleanup
        entered = anyio.Event()
        in_cleanup = anyio.Event()
        release_cleanup = anyio.Event() if manual_release else None
        return release_cleanup

    async def _trigger_in_cleanup(
        rel: anyio.Event, trigger: Callable[[], None]
    ) -> None:
        await in_cleanup.wait()
        trigger()
        await asyncio.sleep(0.01)
        rel.set()

    # Across Python 3.10-3.14: overlapping anyio.fail_after beats inner NodeTimeoutError
    rel = _reset(manual_release=True)
    assert rel is not None
    outer_scope = anyio.CancelScope()
    trigger_task = asyncio.create_task(
        _trigger_in_cleanup(
            rel, lambda: setattr(outer_scope, "deadline", anyio.current_time())
        )
    )
    with pytest.raises(TimeoutError) as anyio_err:
        with anyio.fail_after(5.0) as active_scope:
            outer_scope = active_scope
            await rt.arun(shielded_cleanup)
    await trigger_task
    assert entered.is_set() and outer_scope.cancelled_caught is True
    assert not isinstance(anyio_err.value, NodeTimeoutError)

    # Python 3.11+ adds Task.cancelling()/uncancel() for bare asyncio cancel
    if sys.version_info >= (3, 11):
        _reset(manual_release=False)
        with pytest.raises(asyncio.TimeoutError) as overlap_wf:
            await asyncio.wait_for(rt.arun(shielded_cleanup), timeout=0.10)
        assert entered.is_set() and not isinstance(overlap_wf.value, NodeTimeoutError)

        rel = _reset(manual_release=True)
        assert rel is not None
        timeout_cm = asyncio.timeout(5.0)
        trigger_task = asyncio.create_task(
            _trigger_in_cleanup(
                rel, lambda: timeout_cm.reschedule(asyncio.get_running_loop().time())
            )
        )
        with pytest.raises(TimeoutError) as ato_err:
            async with timeout_cm:
                await rt.arun(shielded_cleanup)
        await trigger_task
        assert entered.is_set() and not isinstance(ato_err.value, NodeTimeoutError)

        rel = _reset(manual_release=True)
        assert rel is not None
        task = asyncio.create_task(rt.arun(shielded_cleanup))
        await in_cleanup.wait()
        task.cancel()
        await asyncio.sleep(0.01)
        rel.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert entered.is_set()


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

    # Unhashable callable predicate remains hashable on policy and Flow/Node
    pred = _UnhashablePredicate()
    policy = RetryPolicy(max_attempts=3, delay_seconds=0.0, retry_if=pred)
    assert isinstance(hash(policy), int)

    calls: list[int] = []

    @node(retry=policy)
    def fetch_status(statuses: list[int]) -> str:
        status = statuses[len(calls)]
        calls.append(status)
        if status >= 400:
            raise _HttpStatusError(status, "api failure")
        return f"ok:{status}"

    assert len({fetch_status, fetch_status}) == 1
    rt = Runtime()
    assert rt.run(fetch_status, [429, 503, 200]) == "ok:200"
    assert calls == [429, 503, 200]

    calls.clear()
    with pytest.raises(_HttpStatusError) as non_retry:
        rt.run(fetch_status, [400, 200])
    assert non_retry.value.status == 400 and calls == [400]

    # Always-true retry_if NEVER overrides unretryable errors or OutputValidationError
    always = RetryPolicy(retry_if=lambda _e: True)
    for blocked in (
        InputValidationError("i"),
        FlowDefinitionError("d"),
        FlowControlSignal("pause"),
        asyncio.CancelledError(),
        OutputValidationError("o"),
    ):
        assert always.should_retry(blocked) is False

    # Explicit OutputValidationError in retry_on collaborates with retry_if
    selective_out = RetryPolicy(
        retry_on=(OutputValidationError,),
        retry_if=lambda e: "score" in str(e),
    )
    assert selective_out.should_retry(OutputValidationError("bad score")) is True
    assert selective_out.should_retry(OutputValidationError("bad title")) is False

    # ExceptionGroup requires ALL leaves to match retry_on AND retry_if
    eg_ok = ExcGroup("eg", [_HttpStatusError(429), _HttpStatusError(503)])
    eg_mixed = ExcGroup("eg", [_HttpStatusError(429), _HttpStatusError(400)])
    eg_wrong = ExcGroup("eg", [ValueError("v")])
    assert policy.should_retry(eg_ok) is True
    assert policy.should_retry(eg_mixed) is False
    assert RetryPolicy(retry_on=(_HttpStatusError,)).should_retry(eg_wrong) is False
    assert RetryPolicy(retry_on=(_HttpStatusError,)).should_retry(eg_ok) is True
    assert (
        RetryPolicy(retry_on=(_HttpStatusError,)).should_retry(ValueError("v")) is False
    )

    # cloudpickle preserves lambda retry_if
    @node(
        retry=RetryPolicy(
            max_attempts=2,
            delay_seconds=0.0,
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
    subflow_last: list[ErrorRecord | None] = []

    @node(
        retry=RetryPolicy(
            max_attempts=3,
            delay_seconds=0.0,
            retry_on=(OutputValidationError,),
        )
    )
    def extract_report(title: str) -> _ReportModel:
        err = current_context().node.last_error
        seen_errors.append(err)
        if err is None:
            return {"title": title}  # type: ignore[return-value]
        assert "score" in err.message
        assert err.node_name == "extract_report"
        assert err.node_path is not None and "@extract_report" in err.node_path
        return {"title": title, "score": 98}  # type: ignore[return-value]

    @node
    def child_check() -> int:
        subflow_last.append(current_context().node.last_error)
        return int(current_context().state.get_sync("score", 0))

    @node
    def after_heal(report: _ReportModel) -> Flow[int]:
        downstream_last.append(current_context().node.last_error)
        current_context().state.set_sync("score", report.score)
        return child_check

    rt = Runtime()
    assert rt.run(extract_report >> after_heal, "Q4") == 98
    assert seen_errors[0] is None and seen_errors[1] is not None
    assert seen_errors[1].matches(OutputValidationError)
    assert downstream_last == [None]
    assert subflow_last == [None]

    # NodeContext preserves last_error across pickle and cloudpickle
    sample_err = ErrorRecord.from_exception(ValueError("bad"))
    ctx = NodeContext(path="s0/@n", attempt=2, last_error=sample_err)
    for roundtripped in (pickle.loads(pickle.dumps(ctx)), loads(dumps(ctx))):
        assert roundtripped == ctx
        assert roundtripped.last_error == sample_err


async def test_retry_exhausted_attempt_errors_truncation_and_setstate() -> None:
    rt = Runtime()

    # 3 heterogeneous failures: ConnectionError -> NodeTimeout -> OutputValidation
    @node(
        timeout=0.02,
        retry=RetryPolicy(
            max_attempts=3,
            delay_seconds=0.0,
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
    assert err.attempts == 3
    assert err.node_path == "/@hetero_fail"
    assert len(err.attempt_errors) == 3
    assert "#1 ConnectionError: net-down" in err.attempt_errors[0]
    assert "#2 NodeTimeoutError:" in err.attempt_errors[1]
    assert "#3 OutputValidationError:" in err.attempt_errors[2]
    if sys.version_info >= (3, 11):
        notes = "\n".join(getattr(err, "__notes__", ()))
        assert "Attempt history:" in notes and "#1 ConnectionError" in notes

    # >10 retries truncates Attempt history note with omitted count
    @node(retry=RetryPolicy(max_attempts=12, delay_seconds=0.0))
    def fail_twelve() -> int:
        raise RuntimeError(f"fail-{current_context().node.attempt}")

    with pytest.raises(RetryExhaustedError) as twelve_info:
        await rt.arun(fail_twelve)
    assert len(twelve_info.value.attempt_errors) == 12
    if sys.version_info >= (3, 11):
        notes12 = "\n".join(getattr(twelve_info.value, "__notes__", ()))
        assert "... (2 more attempt(s) omitted)" in notes12

    # max_total_seconds message includes attempt count and last error summary
    @node(
        retry=RetryPolicy(max_attempts=5, delay_seconds=0.05, max_total_seconds=0.02),
    )
    def budget_exhaust() -> int:
        raise RuntimeError("transient-outage")

    with pytest.raises(RetryExhaustedError) as budget_info:
        await rt.arun(budget_exhaust)
    assert "after 1 attempt(s): RuntimeError: transient-outage" in str(
        budget_info.value
    )
    assert len(budget_info.value.attempt_errors) == 1
    assert budget_info.value.node_path == "/@budget_exhaust"

    # Backward-compatible __setstate__ with legacy state dict missing new attributes
    cause = ValueError("legacy-cause")
    restored_with_cause = RetryExhaustedError.__new__(RetryExhaustedError)
    restored_with_cause.__setstate__(
        {"attempts": 2, "last_exception": cause, "node_name": "old", "context": {}}
    )
    assert restored_with_cause.attempt_errors == ()
    assert restored_with_cause.node_path is None
    assert restored_with_cause.__cause__ is cause

    restored_no_cause = RetryExhaustedError.__new__(RetryExhaustedError)
    restored_no_cause.__setstate__(
        {"attempts": 1, "last_exception": None, "node_name": "old", "context": {}}
    )
    assert restored_no_cause.attempt_errors == ()
    assert restored_no_cause.__cause__ is None


async def test_non_mutating_error_attribution_across_combinators() -> None:
    rt = Runtime()

    @node
    def step_a(x: int) -> int:
        return x + 1

    @node(fallback=lambda err: err)
    def step_b(x: int) -> int:
        if x < 0:
            raise KeyError("missing-key")
        raise ValueError("bad-val")

    @node
    def step_c(x: Any) -> Any:
        return x

    seq_err = await rt.arun(step_a >> step_b >> step_c, 1)
    assert isinstance(seq_err, ErrorRecord)
    assert seq_err.node_name == "step_b" and seq_err.node_path == "/s1/@step_b"
    assert seq_err.matches(ValueError)

    captured: list[ErrorRecord] = []

    def capture_err(err: ErrorRecord) -> str:
        captured.append(err)
        return f"{err.node_name}:{err.node_path}"

    assert await rt.arun(step_b.with_fallback(capture_err), -1) == "step_b:/@step_b"
    assert captured[0].matches(KeyError)

    res_each_fb = await rt.arun(each(step_b, concurrency=2), [-1, 2])
    assert isinstance(res_each_fb[0], ErrorRecord)
    assert isinstance(res_each_fb[1], ErrorRecord)
    assert res_each_fb[0].node_path == "/e0/@step_b"
    assert res_each_fb[1].node_path == "/e1/@step_b"


async def test_frozen_exception_singleton_notes_and_timeout_node_paths() -> None:
    rt = Runtime()

    @node(fallback=lambda err: err)
    def raise_frozen(x: int) -> int:
        raise _FrozenDomainError(f"E{x}")

    res_frozen = await rt.arun(raise_frozen, 7)
    assert isinstance(res_frozen, ErrorRecord)
    assert res_frozen.node_name == "raise_frozen"
    assert res_frozen.node_path == "/@raise_frozen"
    res_each_frozen = await rt.arun(each(raise_frozen, concurrency=2), [1, 2])
    assert isinstance(res_each_frozen[0], ErrorRecord)
    assert res_each_frozen[0].node_name == "raise_frozen"
    with pytest.raises(_FrozenDomainError, match="frozen:E9"):
        await rt.arun(raise_frozen.with_fallback(None), 9)

    singleton_exc = ValueError("shared-singleton")

    @node
    def raise_singleton() -> int:
        raise singleton_exc

    for _ in range(3):
        with pytest.raises(ValueError, match="shared-singleton"):
            await rt.arun(raise_singleton)
    if sys.version_info >= (3, 11):
        streamlet_notes = [
            n
            for n in getattr(singleton_exc, "__notes__", ())
            if isinstance(n, str) and n.startswith("[streamlet]")
        ]
        assert len(streamlet_notes) == 1

    @node
    def step_a(x: int) -> int:
        return x + 1

    @node(timeout=0.01)
    async def slow_node() -> int:
        await anyio.sleep(0.5)
        return 1

    with pytest.raises(NodeTimeoutError) as nt_err:
        await rt.arun(step_a >> slow_node, 1)
    assert nt_err.value.node_path == "/s1/@slow_node"


@dataclass(frozen=True, slots=True)
class _FrozenSlottedDomainError(Exception):
    code: str

    def __str__(self) -> str:
        return f"frozen-slotted:{self.code}"


class _WeakrefableDomainError(Exception):
    pass


def test_fallback_error_attribution_survives_each_loop_singleton_and_zero_gc_leak() -> (
    None
):
    @node(fallback=lambda err: err)
    def node_a(x: int) -> int:
        raise ValueError(f"a-{x}")

    @node(fallback=lambda err: err)
    def node_b(_prev: Any) -> int:
        raise ValueError("b")

    err_b = (each(node_a, concurrency=1) >> node_b).run(list(range(50)))
    assert isinstance(err_b, ErrorRecord)
    assert err_b.node_name == "node_b"
    assert err_b.node_path == "/s1/@node_b"
    assert err_b.message == "b"

    @node(fallback=lambda err: err)
    def fail_item(x: int) -> int:
        raise ValueError(f"item-{x}")

    each_results = each(fail_item, concurrency=1).run(list(range(200)))
    assert len(each_results) == 200
    for idx, item_err in enumerate(each_results):
        assert isinstance(item_err, ErrorRecord)
        assert item_err.node_name == "fail_item"
        assert item_err.node_path == f"/e{idx}/@fail_item"

    loop_errors: list[ErrorRecord] = []

    @node(fallback=lambda err: err)
    def fail_loop(x: int) -> int:
        raise ValueError(f"iter-{x}")

    @node
    def record_loop(err: ErrorRecord) -> int:
        loop_errors.append(err)
        return len(loop_errors)

    assert loop(fail_loop >> record_loop, max_steps=5).run(0) == 5
    assert [(e.node_name, e.node_path) for e in loop_errors] == [
        ("fail_loop", f"/i{k}/s0/@fail_loop") for k in range(5)
    ]

    @node(fallback=lambda err: err)
    def fail_frozen_slotted(x: int) -> int:
        raise _FrozenSlottedDomainError(f"FS{x}")

    slotted_results = each(fail_frozen_slotted, concurrency=1).run(list(range(10)))
    assert [
        (r.node_name, r.node_path)
        for r in slotted_results
        if isinstance(r, ErrorRecord)
    ] == [("fail_frozen_slotted", f"/e{i}/@fail_frozen_slotted") for i in range(10)]

    # 0 GC leak: weakrefable exception raised inside fallback-handled node is reclaimed
    exc_refs: list[weakref.ref[BaseException]] = []

    @node(fallback=lambda err: err.message)
    def raise_weakrefable(i: int) -> str:
        err = _WeakrefableDomainError(f"ephemeral-{i}")
        exc_refs.append(weakref.ref(err))
        raise err

    assert each(raise_weakrefable, concurrency=1).run([1, 2, 3]) == [
        "ephemeral-1",
        "ephemeral-2",
        "ephemeral-3",
    ]
    gc.collect()
    assert all(ref() is None for ref in exc_refs)


def test_retry_middleware_notes_real_attempt_on_second_attempt_escape() -> None:
    @node(
        retry=RetryPolicy(
            max_attempts=3,
            delay_seconds=0.0,
            retry_on=(RuntimeError,),
        )
    )
    def non_retryable_on_second() -> int:
        if current_context().node.attempt == 1:
            raise RuntimeError("transient-1")
        raise ValueError("fatal-2")

    def buggy_predicate(exc: BaseException) -> bool:
        if "boom-2" in str(exc):
            raise TypeError("predicate-bug")
        return True

    @node(
        retry=RetryPolicy(
            max_attempts=3,
            delay_seconds=0.0,
            retry_if=buggy_predicate,
        )
    )
    def predicate_crashes_on_second() -> int:
        attempt = current_context().node.attempt
        raise RuntimeError(f"boom-{attempt}")

    rt = Runtime()
    with pytest.raises(ValueError, match="fatal-2") as val_err:
        rt.run(non_retryable_on_second)
    with pytest.raises(TypeError, match="predicate-bug") as pred_err:
        rt.run(predicate_crashes_on_second)

    if sys.version_info >= (3, 11):
        val_notes = "\n".join(getattr(val_err.value, "__notes__", ()))
        pred_notes = "\n".join(getattr(pred_err.value, "__notes__", ()))
        assert "attempt=2" in val_notes and "attempt=1" not in val_notes
        assert "attempt=2" in pred_notes and "attempt=1" not in pred_notes


async def test_frozen_dataclass_exceptions_survive_node_timeouts() -> None:
    rt = Runtime()

    @node(timeout=10.0)
    async def fail_frozen_timed(code: str) -> str:
        raise _FrozenDomainError(code)

    @node(timeout=10.0)
    async def fail_slotted_timed(code: str) -> str:
        raise _FrozenSlottedDomainError(code)

    def recover(err: ErrorRecord) -> str:
        return f"recovered:{err.type_name.split('.')[-1]}"

    for step, err_cls in (
        (fail_frozen_timed, _FrozenDomainError),
        (fail_slotted_timed, _FrozenSlottedDomainError),
    ):
        with pytest.raises(err_cls) as node_to_err:
            await rt.arun(step, "N1")
        assert node_to_err.value.code == "N1"

        fb_err = await rt.arun(step.with_fallback(lambda err: err), "S1")
        assert isinstance(fb_err, ErrorRecord) and fb_err.matches(err_cls)

        caught = await rt.arun(step.with_fallback(recover), "C1")
        assert caught == f"recovered:{err_cls.__name__}"


def test_custom_exception_with_non_exception_exceptions_tuple_is_not_group() -> None:
    class _CodedTupleError(Exception):
        def __init__(self, message: str, codes: tuple[str, ...]) -> None:
            super().__init__(message)
            self.exceptions = codes

    @node
    def fail_coded(x: str) -> str:
        raise _CodedTupleError(f"bad:{x}", ("code-1", "code-2"))

    def recover_coded(err: ErrorRecord) -> str:
        return f"ok:{err.matches(_CodedTupleError)}:{len(err.sub_errors)}"

    sample = _CodedTupleError("sample", ("code-1",))
    rec = ErrorRecord.from_exception(sample)
    assert rec.matches(_CodedTupleError)
    assert rec.sub_errors == ()
    assert RetryPolicy().should_retry(sample) is True
    assert RetryPolicy(retry_on=(_CodedTupleError,)).should_retry(sample) is True
    assert RetryPolicy(retry_on=(KeyError,)).should_retry(sample) is False

    rt = Runtime()
    fb_err = rt.run(fail_coded.with_fallback(lambda err: err), "v1")
    assert isinstance(fb_err, ErrorRecord)
    assert fb_err.matches(_CodedTupleError) and fb_err.sub_errors == ()
    assert fb_err.node_name == "fail_coded"

    assert rt.run(fail_coded.with_fallback(recover_coded), "v2") == "ok:True:0"
