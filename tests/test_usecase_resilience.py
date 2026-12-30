"""User usecase tests: error handling, retries, timeouts, and cancellation."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import math
import pickle
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import anyio
import anyio.lowlevel
import pytest
from pydantic import BaseModel

from streamlet import (
    CAUGHT_ERROR,
    ErrorRecord,
    Flow,
    FlowDefinitionError,
    Result,
    RetryPolicy,
    Runtime,
    StreamletError,
    current_context,
    each,
    loop,
    node,
    parallel,
    safe,
)
from streamlet.exceptions import (
    FlowControlSignal,
    FlowTimeoutError,
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
    RetryExhaustedError,
    RoutingError,
    UnexpectedAwaitableError,
)
from streamlet.flow import custom_step
from streamlet.plugins import (
    ExtensionContext,
    NextCall,
    NodeCall,
    NodeContext,
    dumps,
    loads,
)
from streamlet.runner import (
    LoggingMiddleware,
    RetryMiddleware,
    TimeoutMiddleware,
    default_middlewares,
)
from tests.conftest import ExcGroup


def test_exception_hierarchy_and_retryable_defaults() -> None:
    assert StreamletError("e").retryable is False
    assert StreamletError("e", retryable=True).retryable is True
    assert FlowDefinitionError("w").retryable is False
    assert InputValidationError("i").retryable is False
    assert OutputValidationError("o").retryable is False
    assert RoutingError("rt").retryable is False
    assert RoutingError("rt", step_path="/s1/$route").step_path == "/s1/$route"
    assert isinstance(RoutingError("rt"), StreamletError)
    assert NodeTimeoutError("t", timeout_seconds=1.5).retryable is True
    assert isinstance(NodeTimeoutError("t"), TimeoutError)
    assert FlowTimeoutError("ft", timeout_seconds=5.0).retryable is False
    assert isinstance(FlowTimeoutError("ft"), TimeoutError)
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
        FlowControlSignal("wait", step_path="/x[hitl:a]")
    )
    assert rec_sig.retryable is False and rec_sig.step_path == "/x[hitl:a]"

    rec_rt = ErrorRecord.from_exception(
        RoutingError("no branch", step_path="/s1/$route")
    )
    assert rec_rt.retryable is False and rec_rt.step_path == "/s1/$route"
    assert rec_rt.matches(RoutingError, StreamletError)


def test_result_invariants_and_structured_unwrap() -> None:
    ok = Result.success(42)
    assert ok.ok and ok.unwrap() == 42

    err = ErrorRecord.from_exception(ValueError("bad"))
    fail = Result.failure(err)
    assert not fail.ok
    with pytest.raises(StreamletError, match="ValueError: bad"):
        fail.unwrap()

    err_empty = ErrorRecord("builtins.ValueError", ("builtins.Exception",), "")
    with pytest.raises(StreamletError, match="builtins.ValueError"):
        Result.failure(err_empty).unwrap()

    in_err = InputValidationError("bad input", node_name="parse_step")
    rec_in = ErrorRecord.from_exception(in_err)
    assert rec_in.retryable is False and rec_in.node_name == "parse_step"
    with pytest.raises(StreamletError) as unwrapped:
        Result.failure(rec_in).unwrap()
    assert unwrapped.value.node_name == "parse_step"
    assert unwrapped.value.retryable is False
    assert unwrapped.value.context == {"error": rec_in}

    with pytest.raises(TypeError, match="ok must be a bool"):
        Result(ok="false", value=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Result error must be ErrorRecord or None"):
        Result(ok=False, error="not-a-record")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot carry an error"):
        Result(ok=True, value=1, error=err)
    with pytest.raises(ValueError, match="must carry an ErrorRecord"):
        Result(ok=False, value=None, error=None)
    with pytest.raises(ValueError, match="cannot carry a value"):
        Result(ok=False, value=1, error=err)


def test_catch_tuple_keys_retry_cause_matching_and_safe_isolation() -> None:
    @node
    def ok_node(x: int) -> int:
        return x

    @node
    def fail_val(x: int) -> int:
        raise ValueError(f"bad:{x}")

    @node
    def fail_key(x: int) -> int:
        raise KeyError(f"miss:{x}")

    @node
    def fb_step(x: int) -> int:
        return x * 10

    @node
    def use_ref(val: int, prev: int, err: ErrorRecord) -> str:
        return f"{val}+{prev}:{err.matches(ValueError, KeyError)}"

    handler_flow = fb_step >> use_ref(prev=fb_step.output, err=CAUGHT_ERROR)
    rt = Runtime()
    assert rt.run(ok_node | {(ValueError, KeyError): handler_flow}, 2) == 2
    assert rt.run(fail_val | {(ValueError, KeyError): handler_flow}, 2) == "20+20:True"
    assert rt.run(fail_key | {(ValueError, KeyError): handler_flow}, 3) == "30+30:True"

    with pytest.raises(ValueError, match="bad:1"):
        rt.run(fail_val | {KeyError: fb_step}, 1)

    @node(retry=RetryPolicy(max_attempts=2, delay_seconds=0.0))
    def flaky_val(x: int) -> int:
        raise ValueError("exhaust-me")

    @node
    def on_val(x: int, err: ErrorRecord) -> str:
        assert err.matches(RetryExhaustedError)
        assert err.cause is not None and err.cause.matches(ValueError)
        return f"caught:{x}"

    @node
    def on_any(x: int) -> str:
        return f"any:{x}"

    @node
    def on_retry(x: int) -> str:
        return f"retry:{x}"

    assert (
        rt.run(flaky_val | {ValueError: on_val(err=CAUGHT_ERROR), Exception: on_any}, 5)
        == "caught:5"
    )
    assert (
        rt.run(
            flaky_val
            | {RetryExhaustedError: on_retry, ValueError: on_val(err=CAUGHT_ERROR)},
            5,
        )
        == "retry:5"
    )

    res_fail: Result[int] = rt.run(safe(fail_val), 9)
    assert (
        not res_fail.ok
        and res_fail.error is not None
        and res_fail.error.matches(ValueError)
    )


def test_passthrough_errors_and_routing_map_isolation() -> None:
    @node
    def llm_classify(text: str) -> str:
        return text

    @node
    def ok_vip() -> str:
        return "vip-ok"

    @node
    def fb_route(text: str, err: ErrorRecord) -> str:
        return f"fallback:{text}:{err.matches(RoutingError)}:{err.step_path}"

    @node
    def bad_src(val: Any) -> Any:
        return val

    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def fb_map(val: Any, err: ErrorRecord) -> str:
        return f"map-err:{type(val).__name__}:{err.matches(InputValidationError)}"

    @node
    def raise_wiring() -> int:
        raise FlowDefinitionError("hard wire")

    rt = Runtime()
    route_flow = llm_classify >> {"vip": ok_vip}
    safe_route = rt.run(safe(route_flow), "unknown")
    assert not safe_route.ok and safe_route.error is not None
    assert safe_route.error.matches(RoutingError)
    assert safe_route.error.step_path == "/safe/s1/$route"
    assert (
        rt.run(route_flow | {RoutingError: fb_route(err=CAUGHT_ERROR)}, "unknown")
        == "fallback:unknown:True:/try/s1/$route"
    )

    map_flow = bad_src >> [inc, ...]
    for invalid in (None, 42, "str", b"bytes", bytearray(b"b"), {"k": 1}):
        safe_map = rt.run(safe(map_flow), invalid)
        assert not safe_map.ok and safe_map.error is not None
        assert safe_map.error.matches(InputValidationError)
        assert (
            rt.run(map_flow | {InputValidationError: fb_map(err=CAUGHT_ERROR)}, invalid)
            == f"map-err:{type(invalid).__name__}:True"
        )

    with pytest.raises(FlowDefinitionError, match="hard wire"):
        rt.run(safe(raise_wiring))
    with pytest.raises(FlowDefinitionError, match="hard wire"):
        rt.run(raise_wiring | ok_vip)
    with pytest.raises(FlowDefinitionError, match="ExtensionHandler"):
        rt.run(safe(custom_step("unregistered", "x")))

    class SubDefinitionError(FlowDefinitionError):
        pass

    for bad_exc in (FlowDefinitionError, FlowTimeoutError, SubDefinitionError):
        with pytest.raises(FlowDefinitionError, match="uncatchable"):
            _ = inc | {bad_exc: inc}
        with pytest.raises(FlowDefinitionError, match="uncatchable"):
            _ = inc | {(ValueError, bad_exc): inc}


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
        FlowTimeoutError("ft"),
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

    @node(retry=RetryPolicy(max_attempts=5, delay_seconds=1.0))
    def long_backoff() -> int:
        raise RuntimeError("boom")

    with pytest.raises(FlowTimeoutError) as ft_backoff:
        await Runtime().arun_with(long_backoff, flow_timeout=0.05)
    assert ft_backoff.value.timeout_seconds == 0.05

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

    @node(timeout=0.01, retry=RetryPolicy(max_attempts=20, delay_seconds=0.0))
    async def retry_past_flow_deadline() -> int:
        await asyncio.sleep(0.03)
        return 1

    with pytest.raises(FlowTimeoutError) as ft_reclamp:
        await Runtime().arun_with(retry_past_flow_deadline, flow_timeout=0.05)
    assert ft_reclamp.value.timeout_seconds == 0.05


async def test_timeout_attribution_node_vs_flow_and_middleware_override() -> None:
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
    assert await rt_cap.arun_with(fail_twice, flow_timeout=5.0) == 77
    assert len(seen_timeouts) == 3
    assert all(t is not None and t <= 0.2 for t in seen_timeouts)

    @node(timeout=0.02)
    async def short_node() -> int:
        await anyio.sleep(1.0)
        return 1

    with pytest.raises(NodeTimeoutError) as nt_exc:
        await Runtime().arun_with(short_node, flow_timeout=5.0)
    assert nt_exc.value.timeout_seconds == 0.02
    assert nt_exc.value.node_name == "short_node"

    flow_attempts = 0

    @node(timeout=1.0, retry=RetryPolicy(max_attempts=3, delay_seconds=0.0))
    async def long_retryable() -> str:
        nonlocal flow_attempts
        flow_attempts += 1
        await anyio.sleep(1.0)
        return "never"

    with pytest.raises(FlowTimeoutError) as ft_exc:
        await Runtime().arun_with(safe(long_retryable), flow_timeout=0.03)
    assert ft_exc.value.timeout_seconds == 0.03
    assert flow_attempts == 1

    class ShortInjectMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, timeout_seconds=0.02))

    @node
    async def unconfigured_slow() -> str:
        await anyio.sleep(1.0)
        return "done"

    rt_inject = Runtime(middlewares=default_middlewares(before_retry=[ShortInjectMW()]))
    injected_safe = await rt_inject.arun_with(safe(unconfigured_slow), flow_timeout=5.0)
    assert not injected_safe.ok and injected_safe.error is not None
    assert injected_safe.error.matches(NodeTimeoutError)
    assert not injected_safe.error.matches(FlowTimeoutError)
    assert injected_safe.error.node_name == "unconfigured_slow"


async def test_business_timeout_swallowed_cancel_and_pre_expired_flow_budget() -> None:
    @node(timeout=2.0)
    async def biz_timeout() -> int:
        raise TimeoutError("upstream socket")

    with pytest.raises(TimeoutError, match="upstream socket") as biz_exc:
        await Runtime().arun_with(biz_timeout, flow_timeout=5.0)
    assert not isinstance(biz_exc.value, (NodeTimeoutError, FlowTimeoutError))

    # Non-yielding step overruns flow_timeout; next step detects expired budget
    @node
    async def overrun_budget() -> int:
        deadline = time.monotonic() + 0.035
        while time.monotonic() < deadline:
            pass
        return 1

    @node
    async def step_b(x: int) -> int:
        return x + 1

    with pytest.raises(FlowTimeoutError, match=r"^Flow .* exceeded") as pre_expired:
        await Runtime().arun_with(overrun_budget >> step_b, flow_timeout=0.015)
    assert pre_expired.value.node_name == "step_b"
    assert pre_expired.value.timeout_seconds == 0.015

    # Inner node swallowing CancelledError still raises Node/FlowTimeoutError
    @node(timeout=0.03)
    async def swallow_cancel_node() -> str:
        try:
            await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            return "swallowed"
        return "done"

    @node
    async def swallow_cancel_flow() -> str:
        try:
            await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            return "swallowed"
        return "done"

    with pytest.raises(NodeTimeoutError):
        await Runtime().arun(swallow_cancel_node)
    with pytest.raises(FlowTimeoutError):
        await Runtime().arun_with(swallow_cancel_flow, flow_timeout=0.03)
    with pytest.raises(FlowTimeoutError):
        await Runtime(middlewares=()).arun_with(swallow_cancel_flow, flow_timeout=0.03)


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

    with anyio.move_on_after(0.02) as outer_flow:
        await rt.arun_with(shielded_node, flow_timeout=0.015)
    assert outer_flow.cancelled_caught is True

    safe_res: Any = "unset"
    with anyio.move_on_after(0.02) as outer_safe:
        safe_res = await rt.arun(safe(shielded_node))
    assert outer_safe.cancelled_caught is True
    assert safe_res == "unset"

    with anyio.move_on_after(0.02) as outer_retry:
        await rt.arun(shielded_retry_node)
    assert outer_retry.cancelled_caught is True
    assert retry_attempts == 1
    assert cleanup_completed == 3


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


async def test_cancel_event_isolation_par_fail_fast_and_flow_timeout_sync_node() -> (
    None
):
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

    # Blocking sync node sees flow_timeout cancel even with middlewares=()
    cancelled_seen = threading.Event()

    @node
    def blocking_sync() -> int:
        ctx = current_context()
        for _ in range(100):
            if ctx.node.is_cancelled():
                cancelled_seen.set()
                return -1
            time.sleep(0.01)
        return 0

    with pytest.raises(FlowTimeoutError):
        await Runtime(middlewares=()).arun_with(blocking_sync, flow_timeout=0.05)
    assert cancelled_seen.wait(timeout=1.0)


async def test_siblings_is_cancelled_on_par_fail_fast_and_flow_timeout() -> None:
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

    with pytest.raises(FlowTimeoutError):
        await Runtime().arun_with(slow_no_timeout, flow_timeout=0.03)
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

    @node
    def recover(err: Any) -> str:
        return err.message

    log_mw = LoggingMiddleware(logger_name="streamlet.broken_str", level=logging.INFO)
    rt_log = Runtime(middlewares=default_middlewares(before_retry=[log_mw]))
    with caplog.at_level(logging.INFO, logger="streamlet.broken_str"):
        res_safe = await rt_log.arun(safe(raise_broken))
    assert not res_safe.ok and res_safe.error is not None
    assert "BrokenStrError" in res_safe.error.message
    assert "__str__ raised RuntimeError" in res_safe.error.message
    assert "Node failed:" in caplog.text

    caught_msg = await rt_log.arun(raise_broken | recover(err=CAUGHT_ERROR))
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

    flow_to_results: list[tuple[str, bool]] = []

    @node
    async def flow_timed_with_cleanup() -> str:
        ctx = current_context()
        try:
            await anyio.sleep(5.0)
            return "never"
        finally:
            with anyio.CancelScope(shield=True):
                res = await rt.arun(cleanup_flow, "flow_timeout")
            flow_to_results.append((res, ctx.node.is_cancelled()))

    with pytest.raises(FlowTimeoutError):
        await rt.arun_with(flow_timed_with_cleanup, flow_timeout=0.02)
    assert flow_to_results == [("cleaned:flow_timeout:done", True)]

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
        ("flow_timeout:a", False),
        ("cleaned:flow_timeout", False),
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

    with pytest.raises(FlowTimeoutError):
        await rt.arun_with(spawn_sub, flow_timeout=0.06)
    assert sub_cancelled == [True]


async def test_flow_timeout_during_retry_backoff_preserves_node_name() -> None:
    @node(
        name="retrying_node",
        retry=RetryPolicy(max_attempts=5, delay_seconds=0.05),
    )
    async def overrun_then_fail() -> int:
        deadline = time.monotonic() + 0.03
        while time.monotonic() < deadline:
            pass
        raise RuntimeError("transient-overrun")

    with pytest.raises(FlowTimeoutError) as ft_overrun:
        await Runtime().arun_with(overrun_then_fail, flow_timeout=0.015)
    assert ft_overrun.value.node_name == "retrying_node"
    assert "during retry backoff" in str(ft_overrun.value)
    assert isinstance(ft_overrun.value.__cause__, RuntimeError)
    assert not isinstance(ft_overrun.value.__cause__, FlowTimeoutError)

    @node(
        name="retrying_node",
        retry=RetryPolicy(max_attempts=5, delay_seconds=1.0),
    )
    def fast_fail_long_backoff() -> int:
        raise ValueError("transient-fast")

    with pytest.raises(FlowTimeoutError) as ft_fast:
        await Runtime().arun_with(fast_fail_long_backoff, flow_timeout=0.05)
    assert ft_fast.value.node_name == "retrying_node"
    assert "during retry backoff" in str(ft_fast.value)
    assert isinstance(ft_fast.value.__cause__, ValueError)
    assert not isinstance(ft_fast.value.__cause__, FlowTimeoutError)

    rt_outer_timeout = Runtime(middlewares=[TimeoutMiddleware(), RetryMiddleware()])
    with pytest.raises(FlowTimeoutError) as ft_tm:
        await rt_outer_timeout.arun_with(overrun_then_fail, flow_timeout=0.015)
    assert ft_tm.value.node_name == "retrying_node"
    assert "during retry backoff" in str(ft_tm.value)
    assert not isinstance(ft_tm.value.__cause__, FlowTimeoutError)


async def test_flow_timeout_attribution_across_combinators_and_pre_expired_mw() -> None:
    @node(name="slow_single")
    async def slow_single() -> str:
        await anyio.sleep(5.0)
        return "never"

    rt = Runtime()
    for _ in range(5):
        with pytest.raises(FlowTimeoutError) as single_err:
            await rt.arun_with(slow_single, flow_timeout=0.02)
        assert single_err.value.node_name == "slow_single"
        assert single_err.value.timeout_seconds == 0.02

    with pytest.raises(FlowTimeoutError) as bare_err:
        await Runtime(middlewares=()).arun_with(slow_single, flow_timeout=0.02)
    assert bare_err.value.node_name == "slow_single"

    # Pre-expired flow budget at TimeoutMiddleware latches cancel and preserves node
    attempt_cancelled: list[bool] = []

    class SlowAttemptMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            deadline = time.monotonic() + 0.03
            while time.monotonic() < deadline:
                pass
            try:
                return await call_next(call)
            finally:
                attempt_cancelled.append(call.is_cancelled())

    rt_pre = Runtime(middlewares=default_middlewares(per_attempt=[SlowAttemptMW()]))
    with pytest.raises(FlowTimeoutError) as pre_err:
        await rt_pre.arun_with(slow_single, flow_timeout=0.015)
    assert pre_err.value.node_name == "slow_single"
    assert attempt_cancelled == [True]

    # Catch, Safe, Loop, and dynamic subflow preserve exact executing node_name
    fallback_ran = False

    @node
    def fallback() -> str:
        nonlocal fallback_ran
        fallback_ran = True
        return "fallback"

    @node
    def fast_step(x: int) -> int:
        return x + 1

    @node(name="slow_loop_leaf")
    async def slow_loop_leaf(x: int) -> int:
        await anyio.sleep(5.0)
        return x

    @node(name="slow_sub_leaf")
    async def slow_sub_leaf() -> str:
        await anyio.sleep(5.0)
        return "never"

    @node
    def spawn_sub() -> Any:
        return slow_sub_leaf

    with pytest.raises(FlowTimeoutError) as catch_err:
        await rt.arun_with(slow_single | fallback, flow_timeout=0.02)
    assert catch_err.value.node_name == "slow_single"
    assert fallback_ran is False

    with pytest.raises(FlowTimeoutError) as safe_err:
        await rt.arun_with(safe(slow_single), flow_timeout=0.02)
    assert safe_err.value.node_name == "slow_single"

    with pytest.raises(FlowTimeoutError) as loop_err:
        await rt.arun_with(
            loop(fast_step >> slow_loop_leaf, max_steps=5),
            args=(1,),
            flow_timeout=0.02,
        )
    assert loop_err.value.node_name == "slow_loop_leaf"

    with pytest.raises(FlowTimeoutError) as sub_err:
        await rt.arun_with(spawn_sub, flow_timeout=0.02)
    assert sub_err.value.node_name == "slow_sub_leaf"


async def test_flow_timeout_in_par_map_race_unwraps_cleanly() -> None:
    @node(name="slow_p1")
    async def slow_p1() -> int:
        await anyio.sleep(5.0)
        return 1

    @node(name="slow_p2")
    async def slow_p2() -> int:
        await anyio.sleep(5.0)
        return 2

    @node
    def items_seed() -> list[int]:
        return [1, 2, 3]

    @node(name="slow_map_item")
    async def slow_map_item(x: int) -> int:
        await anyio.sleep(5.0)
        return x

    async def race_handler(ctx: Any) -> Any:
        winner: Any = None

        async def _run(idx: int) -> None:
            nonlocal winner
            winner = await ctx.eval_child(idx)
            tg.cancel_scope.cancel()

        async with anyio.create_task_group() as tg:
            for idx in range(len(ctx.step.children)):
                tg.start_soon(_run, idx)
        return winner

    rt = Runtime(extensions={"race": race_handler})

    with pytest.raises(FlowTimeoutError) as par_err:
        await rt.arun_with(parallel(slow_p1, slow_p2), flow_timeout=0.02)
    assert par_err.value.node_name in {"slow_p1", "slow_p2"}

    with pytest.raises(FlowTimeoutError) as map_err:
        await rt.arun_with(items_seed >> each(slow_map_item), flow_timeout=0.02)
    assert map_err.value.node_name == "slow_map_item"

    with pytest.raises(FlowTimeoutError) as race_err:
        await rt.arun_with(
            custom_step("race", "r", children=[slow_p1, slow_p2]), flow_timeout=0.02
        )
    assert race_err.value.node_name in {"slow_p1", "slow_p2"}

    # Child raising FlowTimeoutError inside TaskGroup still unwraps cleanly
    class PreExpireMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            deadline = time.monotonic() + 0.025
            while time.monotonic() < deadline:
                pass
            return await call_next(call)

    rt_race_pre = Runtime(
        extensions={"race": race_handler},
        middlewares=default_middlewares(per_attempt=[PreExpireMW()]),
    )
    with pytest.raises(FlowTimeoutError) as race_pre_err:
        await rt_race_pre.arun_with(
            custom_step("race", "rp", children=[slow_p1, slow_p2]), flow_timeout=0.015
        )
    assert race_pre_err.value.node_name in {"slow_p1", "slow_p2"}


async def test_external_cancel_beats_flow_timeout_across_scopes() -> None:
    rt = Runtime()
    entered = anyio.Event()
    in_cleanup = anyio.Event()
    release_cleanup: anyio.Event | None = None

    @node(name="shielded_cleanup")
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

    # Across Python 3.10-3.14: normal wait_for and overlapping anyio.fail_after win
    _reset(manual_release=False)
    with pytest.raises(asyncio.TimeoutError) as wf_err:
        await asyncio.wait_for(
            rt.arun_with(shielded_cleanup, flow_timeout=1.0), timeout=0.05
        )
    assert entered.is_set() and not isinstance(wf_err.value, FlowTimeoutError)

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
            await rt.arun_with(shielded_cleanup, flow_timeout=0.05)
    await trigger_task
    assert entered.is_set() and outer_scope.cancelled_caught is True
    assert not isinstance(anyio_err.value, FlowTimeoutError)

    # Python 3.11+ adds Task.cancelling()/uncancel(), letting AnyIO distinguish
    # bare asyncio cancel arriving during shield=True after flow_timeout fired.
    if sys.version_info >= (3, 11):
        _reset(manual_release=False)
        with pytest.raises(asyncio.TimeoutError) as overlap_wf:
            await asyncio.wait_for(
                rt.arun_with(shielded_cleanup, flow_timeout=0.06), timeout=0.10
            )
        assert entered.is_set() and not isinstance(overlap_wf.value, FlowTimeoutError)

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
                await rt.arun_with(shielded_cleanup, flow_timeout=0.05)
        await trigger_task
        assert entered.is_set() and not isinstance(ato_err.value, FlowTimeoutError)

        rel = _reset(manual_release=True)
        assert rel is not None
        task = asyncio.create_task(rt.arun_with(shielded_cleanup, flow_timeout=0.05))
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
        FlowTimeoutError("t"),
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
        assert err.step_path is not None and "@extract_report" in err.step_path
        return {"title": title, "score": 98}  # type: ignore[return-value]

    @node
    def child_check(score: int) -> int:
        subflow_last.append(current_context().node.last_error)
        return score

    @node
    def after_heal(report: _ReportModel) -> Flow[int]:
        downstream_last.append(current_context().node.last_error)
        return child_check(report.score)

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
    assert err.step_path == "/@hetero_fail"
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
    assert budget_info.value.step_path == "/@budget_exhaust"

    # Backward-compatible __setstate__ with legacy state dict missing new attributes
    cause = ValueError("legacy-cause")
    restored_with_cause = RetryExhaustedError.__new__(RetryExhaustedError)
    restored_with_cause.__setstate__(
        {"attempts": 2, "last_exception": cause, "node_name": "old", "context": {}}
    )
    assert restored_with_cause.attempt_errors == ()
    assert restored_with_cause.step_path is None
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

    @node
    def step_b(x: int) -> int:
        if x < 0:
            raise KeyError("missing-key")
        raise ValueError("bad-val")

    @node
    def step_c(x: int) -> int:
        return x

    # safe(a >> b >> c)
    res_seq = await rt.arun(safe(step_a >> step_b >> step_c), 1)
    assert not res_seq.ok
    seq_err = res_seq.unwrap_error()
    assert seq_err.node_name == "step_b" and seq_err.step_path == "/safe/s1/@step_b"

    # a | fallback
    captured: list[ErrorRecord] = []

    @node
    def capture_err(err: ErrorRecord) -> str:
        captured.append(err)
        return f"{err.node_name}:{err.step_path}"

    assert (
        await rt.arun(step_b | {KeyError: capture_err(err=CAUGHT_ERROR)}, -1)
        == "step_b:/try/@step_b"
    )
    assert captured[0].matches(KeyError)

    # each(safe(fn)) and safe(each(fn)) with ExceptionGroup sub_errors
    res_each_safe = await rt.arun(each(safe(step_b), concurrency=2), [-1, 2])
    assert res_each_safe[0].unwrap_error().step_path == "/m0/safe/@step_b"
    assert res_each_safe[1].unwrap_error().step_path == "/m1/safe/@step_b"

    ready = anyio.Event()
    arrived = 0

    @node
    async def group_fail(x: int) -> int:
        nonlocal arrived
        arrived += 1
        if arrived == 2:
            ready.set()
        await ready.wait()
        raise ValueError(f"v-{x}")

    res_eg = await rt.arun(safe(each(group_fail, concurrency=2)), [1, 2])
    eg_err = res_eg.unwrap_error()
    assert len(eg_err.sub_errors) == 2
    assert {se.step_path for se in eg_err.sub_errors} == {
        "/safe/m0/@group_fail",
        "/safe/m1/@group_fail",
    }


async def test_frozen_exception_singleton_notes_and_timeout_step_paths() -> None:
    rt = Runtime()

    # Counter-example: frozen dataclass exception must not raise FrozenInstanceError
    @node
    def raise_frozen(x: int) -> int:
        raise _FrozenDomainError(f"E{x}")

    res_frozen = await rt.arun(safe(raise_frozen), 7)
    assert res_frozen.unwrap_error().node_name == "raise_frozen"
    assert res_frozen.unwrap_error().step_path == "/safe/@raise_frozen"
    res_each_frozen = await rt.arun(each(safe(raise_frozen), concurrency=2), [1, 2])
    assert res_each_frozen[0].unwrap_error().node_name == "raise_frozen"
    with pytest.raises(_FrozenDomainError, match="frozen:E9"):
        await rt.arun(raise_frozen, 9)

    # Singleton re-raised exception does not duplicate [streamlet] notes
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

    # NodeTimeoutError & FlowTimeoutError carry step_path and node_name in message
    @node
    def step_a(x: int) -> int:
        return x + 1

    @node(timeout=0.01)
    async def slow_node() -> int:
        await anyio.sleep(0.5)
        return 1

    with pytest.raises(NodeTimeoutError) as nt_err:
        await rt.arun(step_a >> slow_node, 1)
    assert nt_err.value.step_path == "/s1/@slow_node"

    @node
    async def slow_flow_node() -> int:
        await anyio.sleep(0.5)
        return 1

    with pytest.raises(FlowTimeoutError) as ft_err:
        await rt.arun_with(slow_flow_node, flow_timeout=0.02)
    assert ft_err.value.node_name == "slow_flow_node"
    assert ft_err.value.step_path == "/@slow_flow_node"
    assert "while running 'slow_flow_node'" in str(ft_err.value)


@dataclass(frozen=True, slots=True)
class _FrozenSlottedDomainError(Exception):
    code: str

    def __str__(self) -> str:
        return f"frozen-slotted:{self.code}"


class _WeakrefableDomainError(Exception):
    pass


def test_error_origins_survive_address_reuse_across_each_loop_and_sequence() -> None:
    @node
    def node_a(x: int) -> int:
        raise ValueError(f"a-{x}")

    @node
    def node_b(_prev: Any) -> int:
        raise ValueError("b")

    res_b = (each(safe(node_a), concurrency=1) >> safe(node_b)).run(list(range(50)))
    err_b = res_b.unwrap_error()
    assert err_b.node_name == "node_b"
    assert err_b.step_path == "/s1/safe/@node_b"
    assert err_b.message == "b"

    @node
    def fail_item(x: int) -> int:
        raise ValueError(f"item-{x}")

    each_results = each(safe(fail_item), concurrency=1).run(list(range(200)))
    assert len(each_results) == 200
    for idx, item_res in enumerate(each_results):
        item_err = item_res.unwrap_error()
        assert item_err.node_name == "fail_item"
        assert item_err.step_path == f"/m{idx}/safe/@fail_item"

    loop_errors: list[ErrorRecord] = []

    @node
    def fail_loop(x: int) -> int:
        raise ValueError(f"iter-{x}")

    @node
    def record_loop(res: Result[int]) -> int:
        loop_errors.append(res.unwrap_error())
        return len(loop_errors)

    assert loop(safe(fail_loop) >> record_loop, max_steps=5).run(0) == 5
    assert [(e.node_name, e.step_path) for e in loop_errors] == [
        ("fail_loop", f"/i{k}/s0/safe/@fail_loop") for k in range(5)
    ]

    @node
    def fail_frozen_slotted(x: int) -> int:
        raise _FrozenSlottedDomainError(f"FS{x}")

    slotted_results = each(safe(fail_frozen_slotted), concurrency=1).run(
        list(range(10))
    )
    assert [
        (r.unwrap_error().node_name, r.unwrap_error().step_path)
        for r in slotted_results
    ] == [
        ("fail_frozen_slotted", f"/m{i}/safe/@fail_frozen_slotted") for i in range(10)
    ]


def test_error_origins_cleanup_for_singleton_reuse_catch_and_custom_swallow() -> None:
    shared_val = ValueError("shared-value-error")
    recorded_a: list[ErrorRecord] = []

    @node
    def raise_shared_a() -> int:
        raise shared_val

    @node
    def raise_shared_b(prev: Result[int]) -> int:
        recorded_a.append(prev.unwrap_error())
        raise shared_val

    res_second = (safe(raise_shared_a) >> safe(raise_shared_b)).run()
    assert len(recorded_a) == 1
    assert recorded_a[0].node_name == "raise_shared_a"
    assert recorded_a[0].step_path == "/s0/safe/@raise_shared_a"
    err_second = res_second.unwrap_error()
    assert err_second.node_name == "raise_shared_b"
    assert err_second.step_path == "/s1/safe/@raise_shared_b"

    # Matched catch clears origin so fallback reusing the same weakrefable singleton
    # gets attributed to the fallback node; unmatched catch keeps original origin.
    shared_custom = _WeakrefableDomainError("shared-custom")

    @node
    def catch_try_shared() -> int:
        raise shared_custom

    @node
    def catch_fb_shared() -> int:
        raise shared_custom

    res_catch_reuse = safe(
        catch_try_shared | {_WeakrefableDomainError: catch_fb_shared}
    ).run()
    err_fb = res_catch_reuse.unwrap_error()
    assert err_fb.node_name == "catch_fb_shared"
    assert err_fb.step_path == "/safe/fb0/@catch_fb_shared"

    @node
    def unmatched_inner() -> int:
        raise ValueError("pass-through")

    @node
    def unused_fb() -> int:
        return 0

    res_unmatched = safe(unmatched_inner | {KeyError: unused_fb}).run()
    err_unmatched = res_unmatched.unwrap_error()
    assert err_unmatched.node_name == "unmatched_inner"
    assert err_unmatched.step_path == "/safe/try/@unmatched_inner"

    # Swallowing a weakrefable exception inside a CustomStep exercises GC cleanup
    @node
    def raise_weakrefable(x: int) -> int:
        raise _WeakrefableDomainError(f"w-{x}")

    async def swallow_handler(ctx: ExtensionContext) -> str:
        with contextlib.suppress(_WeakrefableDomainError):
            await ctx.eval_child(0)
        gc.collect()
        return "swallowed"

    swallow_step = custom_step(
        "swallow",
        "drop",
        children=(raise_weakrefable,),
        child_pipe="inherit",
        pipe_out="single",
    )
    rt = Runtime(extensions={"swallow": swallow_handler})
    assert rt.run(each(swallow_step, concurrency=1), [1, 2, 3]) == [
        "swallowed",
        "swallowed",
        "swallowed",
    ]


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


async def test_frozen_dataclass_exceptions_survive_node_and_flow_timeouts() -> None:
    rt = Runtime()

    @node(timeout=10.0)
    async def fail_frozen_timed(code: str) -> str:
        raise _FrozenDomainError(code)

    @node(timeout=10.0)
    async def fail_slotted_timed(code: str) -> str:
        raise _FrozenSlottedDomainError(code)

    @node
    async def fail_frozen_plain(code: str) -> str:
        raise _FrozenDomainError(code)

    @node
    async def fail_slotted_plain(code: str) -> str:
        raise _FrozenSlottedDomainError(code)

    @node
    def recover(code: str, err: ErrorRecord) -> str:
        return f"recovered:{code}:{err.type_name.split('.')[-1]}"

    for step, err_cls in (
        (fail_frozen_timed, _FrozenDomainError),
        (fail_slotted_timed, _FrozenSlottedDomainError),
    ):
        with pytest.raises(err_cls) as node_to_err:
            await rt.arun(step, "N1")
        assert node_to_err.value.code == "N1"

        with pytest.raises(err_cls) as both_to_err:
            await rt.arun_with(step, args=("B1",), flow_timeout=10.0)
        assert both_to_err.value.code == "B1"

        safe_res = await rt.arun_with(safe(step), args=("S1",), flow_timeout=10.0)
        assert safe_res.unwrap_error().matches(err_cls)

        caught = await rt.arun_with(
            step | {err_cls: recover(err=CAUGHT_ERROR)},
            args=("C1",),
            flow_timeout=10.0,
        )
        assert caught == f"recovered:C1:{err_cls.__name__}"

    for step, err_cls in (
        (fail_frozen_plain, _FrozenDomainError),
        (fail_slotted_plain, _FrozenSlottedDomainError),
    ):
        with pytest.raises(err_cls) as flow_to_err:
            await rt.arun_with(step, args=("F1",), flow_timeout=10.0)
        assert flow_to_err.value.code == "F1"


def test_custom_exception_with_non_exception_exceptions_tuple_is_not_group() -> None:
    class _CodedTupleError(Exception):
        def __init__(self, message: str, codes: tuple[str, ...]) -> None:
            super().__init__(message)
            self.exceptions = codes

    @node
    def fail_coded(x: str) -> str:
        raise _CodedTupleError(f"bad:{x}", ("code-1", "code-2"))

    @node
    def recover_coded(x: str, err: ErrorRecord) -> str:
        return f"ok:{x}:{err.matches(_CodedTupleError)}:{len(err.sub_errors)}"

    sample = _CodedTupleError("sample", ("code-1",))
    rec = ErrorRecord.from_exception(sample)
    assert rec.matches(_CodedTupleError)
    assert rec.sub_errors == ()
    assert RetryPolicy().should_retry(sample) is True
    assert RetryPolicy(retry_on=(_CodedTupleError,)).should_retry(sample) is True
    assert RetryPolicy(retry_on=(KeyError,)).should_retry(sample) is False

    rt = Runtime()
    safe_res = rt.run(safe(fail_coded), "v1")
    safe_err = safe_res.unwrap_error()
    assert safe_err.matches(_CodedTupleError) and safe_err.sub_errors == ()
    assert safe_err.node_name == "fail_coded"

    assert (
        rt.run(
            fail_coded | {_CodedTupleError: recover_coded(err=CAUGHT_ERROR)},
            "v2",
        )
        == "ok:v2:True:0"
    )
