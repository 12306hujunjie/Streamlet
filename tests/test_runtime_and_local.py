"""Tests for Runtime, LocalRunner, explicit middlewares, timeouts, retries, Mermaid."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import time
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import anyio
import pytest

from streamlet import (
    RetryPolicy,
    Runtime,
    StreamletError,
    WiringError,
    current_flow,
    loop,
    named,
    node,
    par,
    safe,
)
from streamlet.compiler import CompiledFlow
from streamlet.dsl import ext
from streamlet.exceptions import (
    FlowControlSignal,
    FlowTimeoutError,
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
    RetryExhaustedError,
)
from streamlet.ir import EMPTY_MAP
from streamlet.local import (
    LocalExecutor,
    LocalRunner,
    LoggingMiddleware,
    RetryMiddleware,
    TimeoutMiddleware,
    default_middlewares,
)
from streamlet.mermaid import MermaidCompiler, render_mermaid
from streamlet.runtime import current_runtime
from streamlet.spi import (
    NextCall,
    NodeCall,
    run_node_callable,
    run_node_callable_sync,
)
from streamlet.validation import PydanticValidationMiddleware
from tests.conftest import TaggedFuncExecutor


def test_runtime_immutability_with_context_and_reentry_guard() -> None:
    @node
    def read_res(x: int) -> int:
        return x + current_flow().resource("k")

    rt1 = Runtime(resources={"k": 1}, concurrency=2)
    rt2 = rt1.with_(resources={"k": 10}, strict_tags=True)
    assert rt1.resources["k"] == 1 and rt2.resources["k"] == 10
    assert rt1.concurrency == 2 and rt2.strict_tags is True
    assert rt1.default_executor is not None
    assert rt1.extensions == EMPTY_MAP and rt1.executors == ()
    assert rt1.with_() is rt1
    assert rt1.with_(concurrency=None).concurrency is None
    assert rt1.with_(resources=None).resources == EMPTY_MAP
    assert rt1.with_(extensions=None).extensions == EMPTY_MAP

    with pytest.raises(AttributeError):
        rt1.foo = 1  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        del rt1._runner  # type: ignore[attr-defined]

    with rt2:
        assert current_runtime() is rt2
        assert read_res.run(5) == 15

    # Bounded runtime re-entry guard
    @node
    def reenter(x: int) -> int:
        return rt1.run(read_res, x)

    with pytest.raises(WiringError, match="Cannot re-enter bounded Runtime"):
        rt1.run(reenter, 1)

    # Validation errors on Runtime & LocalRunner
    with pytest.raises(TypeError):
        Runtime(runner="not-a-runner")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 1 tag"):
        Runtime(executors=[LocalExecutor()])
    with pytest.raises(ValueError, match="Extension kind"):
        LocalRunner(extensions={" ": lambda ctx: None})  # type: ignore[dict-item]
    with pytest.raises(WiringError, match="Expected Flow"):
        rt1.run(123)  # type: ignore[arg-type]
    with pytest.raises(WiringError, match="Cannot specify both middlewares"):
        rt1.with_(middlewares=(), validate=False)
    with pytest.raises(WiringError, match="Cannot specify both middlewares"):
        Runtime(middlewares=(), validate=False)
    with pytest.raises(WiringError, match="Cannot combine custom FlowRunner"):
        Runtime(runner=LocalRunner(), validate=True)
    with pytest.raises(WiringError, match="Cannot combine runner"):
        rt1.with_(runner=LocalRunner(), strict_tags=True)
    with pytest.raises(LookupError):
        current_flow()

    # M-11 & M-15: Full Runtime.with_() derivation matrix
    custom_exec = TaggedFuncExecutor({"gpu"})
    default_exec = LocalExecutor()

    class MetricsMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(call)

    metrics = MetricsMW()
    derived = (
        rt1.with_(default_executor=default_exec)
        .with_(default_executor=None)
        .with_(executors=[custom_exec])
        .with_(middlewares=default_middlewares(outer=[metrics]))
    )
    assert isinstance(derived.default_executor, LocalExecutor)
    assert derived.default_executor is not default_exec
    assert derived.executors == (custom_exec,)
    assert [type(m) for m in derived.middlewares] == [
        MetricsMW,
        RetryMiddleware,
        PydanticValidationMiddleware,
        TimeoutMiddleware,
    ]
    # with_(validate=False/True) preserves custom outer & attempt middlewares and order
    attempt_mw = MetricsMW()
    with_attempt = rt1.with_(
        middlewares=default_middlewares(outer=[metrics], attempt=[attempt_mw])
    )
    assert [type(m) for m in with_attempt.middlewares] == [
        MetricsMW,
        RetryMiddleware,
        MetricsMW,
        PydanticValidationMiddleware,
        TimeoutMiddleware,
    ]
    assert with_attempt.middlewares[0] is metrics
    assert with_attempt.middlewares[2] is attempt_mw
    no_val_custom = with_attempt.with_(validate=False)
    assert [type(m) for m in no_val_custom.middlewares] == [
        MetricsMW,
        RetryMiddleware,
        MetricsMW,
        TimeoutMiddleware,
    ]
    re_val_custom = no_val_custom.with_(validate=True)
    assert [type(m) for m in re_val_custom.middlewares] == [
        MetricsMW,
        RetryMiddleware,
        MetricsMW,
        PydanticValidationMiddleware,
        TimeoutMiddleware,
    ]
    assert re_val_custom.middlewares[0] is metrics
    assert re_val_custom.middlewares[2] is attempt_mw
    assert re_val_custom.with_(validate=True).middlewares == re_val_custom.middlewares
    # Insert before TimeoutMiddleware if no RetryMiddleware, else append
    only_to = Runtime(middlewares=[metrics, TimeoutMiddleware()]).with_(validate=True)
    assert [type(m) for m in only_to.middlewares] == [
        MetricsMW,
        PydanticValidationMiddleware,
        TimeoutMiddleware,
    ]
    only_m = Runtime(middlewares=[metrics]).with_(validate=True)
    assert [type(m) for m in only_m.middlewares] == [
        MetricsMW,
        PydanticValidationMiddleware,
    ]
    new_runner = LocalRunner()
    assert rt1.with_(runner=new_runner).runner is new_runner
    with pytest.raises(TypeError, match="runner must implement FlowRunner"):
        rt1.with_(runner=None)  # type: ignore[call-overload]
    with pytest.raises(WiringError, match="Cannot combine runner"):
        rt1.with_(runner=None, concurrency=2)  # type: ignore[call-overload]

    # L-4: Executor returning list for tags raises TypeError at construction time
    class BadTagExecutor:
        tags = ["gpu"]

        async def execute(self, call: NodeCall) -> Any:
            return call

    with pytest.raises(TypeError, match="frozenset"):
        Runtime(executors=[BadTagExecutor()])  # type: ignore[list-item]


async def test_runtime_sync_inside_running_loop_raises_wiring_error() -> None:
    @node
    def ok() -> int:
        return 1

    with pytest.raises(WiringError, match="running event loop"):
        Runtime().run(ok)


def test_executor_tag_routing_and_strict_tags() -> None:
    wide = TaggedFuncExecutor({"gpu", "cuda12", "h100"}, label="wide")
    exact = TaggedFuncExecutor({"gpu", "cuda12"}, label="exact")

    @node(tags={"gpu", "cuda12"})
    def gpu_step(x: int) -> int:
        return x + 1

    @node(tags={"tpu"})
    def tpu_step(x: int) -> int:
        return x + 2

    @node
    def plain_step(x: int) -> int:
        return x + 3

    rt = Runtime(executors=[wide, exact], strict_tags=True)
    assert rt.run(plain_step >> gpu_step, 1) == 5
    assert len(exact.calls) == 1 and len(wide.calls) == 0

    with pytest.raises(WiringError, match="No executor matches"):
        rt.run(tpu_step, 1)

    # Non-strict falls back to default_executor
    assert rt.with_(strict_tags=False).run(tpu_step, 1) == 3


def test_default_middlewares_order_and_explicit_takeover(
    caplog: pytest.LogCaptureFixture,
) -> None:
    defaults = default_middlewares()
    assert [type(m) for m in defaults] == [
        RetryMiddleware,
        PydanticValidationMiddleware,
        TimeoutMiddleware,
    ]
    no_val = default_middlewares(validate=False)
    assert [type(m) for m in no_val] == [RetryMiddleware, TimeoutMiddleware]

    trace: list[str] = []

    class TraceMW:
        def __init__(self, label: str) -> None:
            self.label = label

        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            trace.append(f"in:{self.label}:{call.attempt}")
            res = await call_next(call)
            trace.append(f"out:{self.label}:{call.attempt}")
            return res

    calls = 0

    @node(retry=RetryPolicy(max_attempts=2, backoff_s=0.0))
    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("once")
        return "ok"

    rt = Runtime(
        middlewares=default_middlewares(
            outer=[TraceMW("outer")],
            attempt=[TraceMW("attempt")],
        )
    )
    assert rt.run(flaky) == "ok"
    assert trace == [
        "in:outer:1",
        "in:attempt:1",
        "in:attempt:2",
        "out:attempt:2",
        "out:outer:1",
    ]

    # Empty middlewares disables retry, validation, and timeout
    calls = 0
    with pytest.raises(RuntimeError, match="once"):
        Runtime(middlewares=()).run(flaky)

    # Attempt-level middleware & LoggingMiddleware observe Input/OutputValidationError
    attempt_events: list[str] = []

    class AttemptObserverMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            try:
                res = await call_next(call)
            except Exception as exc:
                attempt_events.append(f"err:{call.attempt}:{type(exc).__name__}")
                raise
            attempt_events.append(f"ok:{call.attempt}")
            return res

    out_tries = 0

    @node(
        retry=RetryPolicy(
            max_attempts=3, backoff_s=0.0, retry_on=(OutputValidationError,)
        )
    )
    def heal_output(x: int) -> int:
        nonlocal out_tries
        out_tries += 1
        if out_tries == 1:
            return "bad-int"  # type: ignore[return-value]
        return x * 2

    log_mw = LoggingMiddleware(logger_name="streamlet.attempt_val", level=logging.INFO)
    obs_rt = Runtime(
        middlewares=default_middlewares(attempt=[log_mw, AttemptObserverMW()])
    )
    with caplog.at_level(logging.INFO, logger="streamlet.attempt_val"):
        assert obs_rt.run(heal_output, "5") == 10
    assert attempt_events == ["err:1:OutputValidationError", "ok:2"]
    assert "attempt=1" in caplog.text and "OutputValidationError" in caplog.text
    assert "Node finished:" in caplog.text and "attempt=2" in caplog.text

    caplog.clear()
    attempt_events.clear()
    with (
        caplog.at_level(logging.INFO, logger="streamlet.attempt_val"),
        pytest.raises(InputValidationError),
    ):
        obs_rt.run(heal_output, "not-an-int")
    assert attempt_events == ["err:1:InputValidationError"]
    assert "InputValidationError" in caplog.text


async def test_retry_reclamp_preserves_outer_timeout_and_business_timeout_error() -> (
    None
):
    seen_timeouts: list[float | None] = []
    attempts = 0

    class CapTimeoutMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, timeout_s=0.2))

    class InspectMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            seen_timeouts.append(call.timeout_s)
            return await call_next(call)

    @node(timeout=10.0, retry=RetryPolicy(max_attempts=3, backoff_s=0.0))
    def fail_twice() -> int:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("retry")
        return 77

    rt = Runtime(
        middlewares=default_middlewares(
            outer=[CapTimeoutMW()],
            attempt=[InspectMW()],
        )
    )
    assert await rt.aexecute(fail_twice, flow_timeout=5.0) == 77
    assert len(seen_timeouts) == 3
    assert all(t is not None and t <= 0.2 for t in seen_timeouts)

    # Business TimeoutError inside node is NOT misclassified as Node/FlowTimeoutError
    @node(timeout=2.0)
    async def biz_timeout() -> int:
        raise TimeoutError("upstream socket")

    with pytest.raises(TimeoutError, match="upstream socket") as exc_info:
        await Runtime().aexecute(biz_timeout, flow_timeout=5.0)
    assert not isinstance(exc_info.value, (NodeTimeoutError, FlowTimeoutError))


async def test_timeout_and_retry_budgets_exhaustion() -> None:
    @node(timeout=0.03, retry=RetryPolicy(max_attempts=2, backoff_s=0.0))
    async def slow_async() -> int:
        await asyncio.sleep(1.0)
        return 1

    with pytest.raises(RetryExhaustedError) as exc_info:
        await Runtime().arun(slow_async)
    assert isinstance(exc_info.value.__cause__, NodeTimeoutError)

    @node(retry=RetryPolicy(max_attempts=5, backoff_s=0.05, max_duration=0.02))
    def slow_backoff() -> int:
        raise RuntimeError("boom")

    with pytest.raises(RetryExhaustedError, match="max_duration"):
        await Runtime().arun(slow_backoff)

    @node(retry=RetryPolicy(max_attempts=5, backoff_s=1.0))
    def long_backoff() -> int:
        raise RuntimeError("boom")

    with pytest.raises(FlowTimeoutError) as ft_backoff:
        await Runtime().aexecute(long_backoff, flow_timeout=0.05)
    assert ft_backoff.value.timeout_seconds == 0.05

    # M-15: RetryPolicy(max_attempts=1) re-raises original exception directly
    @node(retry=RetryPolicy(max_attempts=1, backoff_s=0.0))
    def single_attempt_fail() -> int:
        raise ValueError("direct-err")

    with pytest.raises(ValueError, match="direct-err"):
        await Runtime().arun(single_attempt_fail)

    # M-15: RetryMiddleware non-zero backoff sleep path
    backoff_tries = 0

    @node(retry=RetryPolicy(max_attempts=2, backoff_s=0.01))
    def recover_after_backoff() -> int:
        nonlocal backoff_tries
        backoff_tries += 1
        if backoff_tries == 1:
            raise RuntimeError("retry-sleep")
        return 99

    assert await Runtime().arun(recover_after_backoff) == 99
    assert backoff_tries == 2

    # L-6: Consistent FlowTimeoutError.timeout_seconds across all raise points
    @node(timeout=1.0)
    async def exceed_flow_in_node() -> int:
        await asyncio.sleep(1.0)
        return 1

    with pytest.raises(FlowTimeoutError) as ft_node:
        await Runtime().aexecute(exceed_flow_in_node, flow_timeout=0.04)
    assert ft_node.value.timeout_seconds == 0.04

    @node(timeout=0.01, retry=RetryPolicy(max_attempts=20, backoff_s=0.0))
    async def retry_past_flow_deadline() -> int:
        await asyncio.sleep(0.03)
        return 1

    with pytest.raises(FlowTimeoutError) as ft_reclamp:
        await Runtime().aexecute(retry_past_flow_deadline, flow_timeout=0.05)
    assert ft_reclamp.value.timeout_seconds == 0.05


async def test_cancel_event_isolation_and_async_is_cancelled_symmetry() -> None:
    # H-6: External call.cancel_event is NEVER mutated by attempt timeout
    external_cancel = threading.Event()
    attempts = 0
    seen_cancelled: list[bool] = []

    class InjectCancelMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, cancel_event=external_cancel))

    @node(timeout=0.03, retry=RetryPolicy(max_attempts=2, backoff_s=0.0))
    async def timeout_then_succeed() -> str:
        nonlocal attempts
        attempts += 1
        ctx = current_flow()
        seen_cancelled.append(ctx.node.is_cancelled())
        if attempts == 1:
            await asyncio.sleep(0.5)
        return "healed"

    rt = Runtime(middlewares=default_middlewares(outer=[InjectCancelMW()]))
    assert await rt.arun(timeout_then_succeed) == "healed"
    assert attempts == 2
    assert seen_cancelled == [False, False]
    assert external_cancel.is_set() is False

    # External cancel_event.set() fails fast without retrying and without mutating it
    attempts_before = attempts
    external_cancel.set()
    with pytest.raises(StreamletError, match="cancelled") as cancel_err:
        await rt.arun(timeout_then_succeed)
    assert cancel_err.value.node_name == "timeout_then_succeed"
    assert cancel_err.value.retryable is False
    assert attempts == attempts_before

    # L-5: Normal completion leaves ctx.node.is_cancelled() == False
    saved_ctxs: list[Any] = []

    @node(timeout=2.0)
    async def async_ok() -> int:
        saved_ctxs.append(current_flow())
        return 1

    @node(timeout=2.0)
    def sync_ok() -> int:
        saved_ctxs.append(current_flow())
        return 2

    assert await Runtime().arun(par(async_ok, sync_ok)) == (1, 2)
    assert all(ctx.node.is_cancelled() is False for ctx in saved_ctxs)

    # L-5: Async node without timeout sees is_cancelled() == True on Par fail-fast
    started = asyncio.Event()
    in_except_cancelled: list[bool] = []
    par_ctx_holder: list[Any] = []
    fast_ok_ctx_holder: list[Any] = []

    @node
    async def fast_ok_sibling() -> int:
        fast_ok_ctx_holder.append(current_flow())
        return 10

    @node
    async def slow_async_sibling() -> int:
        ctx = current_flow()
        par_ctx_holder.append(ctx)
        started.set()
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            in_except_cancelled.append(ctx.node.is_cancelled())
            raise
        return 0

    @node
    async def boom_sibling() -> int:
        await started.wait()
        raise ValueError("fail-fast")

    with pytest.raises(ValueError, match="fail-fast"):
        await Runtime().arun(par(fast_ok_sibling, slow_async_sibling, boom_sibling))
    assert in_except_cancelled == [True]
    assert par_ctx_holder[0].node.is_cancelled() is True
    assert fast_ok_ctx_holder[0].node.is_cancelled() is False

    # L-5: Async node without timeout sees is_cancelled() == True on flow_timeout
    ft_in_except: list[bool] = []
    ft_ctx_holder: list[Any] = []

    @node
    async def slow_no_timeout() -> int:
        ctx = current_flow()
        ft_ctx_holder.append(ctx)
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            ft_in_except.append(ctx.node.is_cancelled())
            raise
        return 0

    with pytest.raises(FlowTimeoutError):
        await Runtime().aexecute(slow_no_timeout, flow_timeout=0.03)
    assert ft_in_except == [True]
    assert ft_ctx_holder[0].node.is_cancelled() is True

    # Non-cancellation exit freezes is_cancelled() == False even after fail-fast
    sync_started = threading.Event()
    async_started = asyncio.Event()
    sync_cancelled = threading.Event()
    sync_ctx_holder: list[Any] = []
    async_ctx_holder: list[Any] = []
    boom_ctx_holder: list[Any] = []

    @node
    def slow_sync_branch() -> int:
        ctx = current_flow()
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
        ctx = current_flow()
        async_ctx_holder.append(ctx)
        async_started.set()
        await asyncio.sleep(5.0)
        return 0

    @node(timeout=2.0)
    async def boom_branch() -> int:
        ctx = current_flow()
        boom_ctx_holder.append(ctx)
        await async_started.wait()
        await anyio.to_thread.run_sync(sync_started.wait)
        raise RuntimeError("business-boom")

    with pytest.raises(RuntimeError, match="business-boom"):
        await Runtime().arun(par(par(slow_sync_branch, slow_async_branch), boom_branch))
    assert sync_cancelled.wait(timeout=1.0)
    assert boom_ctx_holder[0].node.is_cancelled() is False
    assert sync_ctx_holder[0].node.is_cancelled() is True
    assert async_ctx_holder[0].node.is_cancelled() is True

    # TimeoutMiddleware non-cancellation exception also freezes is_cancelled() == False
    post_err_cancel = threading.Event()
    err_ctx_holder: list[Any] = []

    class InjectPostErrCancelMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, cancel_event=post_err_cancel))

    @node(timeout=2.0)
    async def biz_err_node() -> int:
        err_ctx_holder.append(current_flow())
        raise ValueError("plain-biz-err")

    rt_post = Runtime(middlewares=default_middlewares(outer=[InjectPostErrCancelMW()]))
    with pytest.raises(ValueError, match="plain-biz-err"):
        await rt_post.arun(biz_err_node)
    post_err_cancel.set()
    assert err_ctx_holder[0].node.is_cancelled() is False


async def test_flow_timeout_sets_cancel_event_without_middlewares() -> None:
    cancelled_seen = threading.Event()

    @node
    def blocking_sync() -> int:
        ctx = current_flow()
        for _ in range(100):
            if ctx.node.is_cancelled():
                cancelled_seen.set()
                return -1
            time.sleep(0.01)
        return 0

    with pytest.raises(FlowTimeoutError):
        await Runtime(middlewares=()).aexecute(blocking_sync, flow_timeout=0.05)
    assert cancelled_seen.wait(timeout=1.0)


async def test_logging_middleware_otel_context_and_flow_runner_wrapper(
    caplog: pytest.LogCaptureFixture,
) -> None:
    span_var: contextvars.ContextVar[str] = contextvars.ContextVar("span", default="")
    seen_spans: list[str] = []
    flow_events: list[str] = []

    class SpanMiddleware:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            token = span_var.set(f"span:{call.step_path}")
            try:
                return await call_next(call)
            finally:
                span_var.reset(token)

    class TracingFlowRunner:
        def __init__(self, inner: LocalRunner) -> None:
            self._inner = inner

        async def arun(
            self,
            compiled: CompiledFlow,
            args: tuple[Any, ...] = (),
            kwargs: Mapping[str, Any] = EMPTY_MAP,
            **opts: Any,
        ) -> Any:
            flow_events.append(f"start:{compiled.topology_digest[:8]}")
            try:
                result = await self._inner.arun(compiled, args, kwargs, **opts)
            except BaseException as exc:
                flow_events.append(f"end:{type(exc).__name__}")
                raise
            flow_events.append("end:ok")
            return result

    @node
    def ok_step(x: int) -> int:
        seen_spans.append(span_var.get())
        return x + 1

    @node
    def fail_step(x: int) -> int:
        raise RuntimeError("node-err")

    @node
    def suspend_step(x: int) -> int:
        raise FlowControlSignal("pause")

    log_mw = LoggingMiddleware(logger_name="streamlet.test", level=logging.INFO)
    inner = LocalRunner(
        middlewares=default_middlewares(outer=[log_mw, SpanMiddleware()])
    )
    rt = Runtime(runner=TracingFlowRunner(inner))

    with caplog.at_level(logging.INFO, logger="streamlet.test"):
        assert await rt.arun(ok_step, 5) == 6
        with pytest.raises(RuntimeError, match="node-err"):
            await rt.arun(fail_step, 1)
        with pytest.raises(FlowControlSignal, match="pause"):
            await rt.arun(suspend_step, 1)

    assert seen_spans == ["span:/@ok_step"]
    assert flow_events[0].startswith("start:") and flow_events[1] == "end:ok"
    assert "end:RuntimeError" in flow_events and "end:FlowControlSignal" in flow_events
    assert "Node started:" in caplog.text
    assert "Node finished:" in caplog.text
    assert "Node failed:" in caplog.text
    assert "Node suspended:" in caplog.text

    # LoggingMiddleware logs "Node cancelled:" when Par fail-fast cancels a sibling
    started = asyncio.Event()

    @node
    async def slow_sibling() -> int:
        started.set()
        await asyncio.sleep(5.0)
        return 1

    @node
    async def fast_fail() -> int:
        await started.wait()
        raise ValueError("sibling-boom")

    caplog.clear()
    with (
        caplog.at_level(logging.INFO, logger="streamlet.test"),
        pytest.raises(ValueError, match="sibling-boom"),
    ):
        await rt.arun(par(slow_sibling, fast_fail))
    assert "Node cancelled:" in caplog.text
    assert "node=slow_sibling" in caplog.text

    # run_node_callable / run_node_callable_sync direct contracts
    @node
    async def async_step(x: int) -> int:
        rem = current_flow().node.remaining_timeout()
        assert rem is not None and rem > 0.0
        return x + 1

    call_async = NodeCall("r", "f", "/@a", async_step.spec, args=(2,), timeout_s=5.0)
    assert await run_node_callable(call_async) == 3
    with pytest.raises(TypeError, match="cannot run via sync helper"):
        run_node_callable_sync(call_async)


def test_mermaid_compiler_all_11_ast_nodes_and_direction_validation() -> None:
    @node(tags="gpu", void=True)
    def leaf_a() -> None:
        return None

    @node
    def leaf_b(x: int = 1) -> int:
        return x

    @node
    def route_k(x: int) -> int:
        return x

    flow = (
        named("grp", route_k(1))
        >> par(leaf_b, safe(leaf_b))
        >> {
            1: loop(leaf_b, max_steps=2),
            ...: (leaf_b | {(ValueError, KeyError): leaf_a, ...: leaf_b}),
        }
    )
    mmd = MermaidCompiler(direction="TD").compile(flow.compile())
    assert mmd.startswith("flowchart TD")
    assert "@gpu void" in mmd
    assert "ValueError, KeyError" in mmd
    assert "loop (max=2)" in mmd

    e_leaf = ext("hitl", "approve")
    e_wrap = ext("hitl", "group", children=[leaf_b])
    e_multi = ext("hitl", "multi", children=[leaf_a, leaf_b])
    assert 'ext1[["hitl: approve"]]' in render_mermaid(e_leaf.expr)
    assert 'subgraph ext1["hitl: group"]' in render_mermaid(e_wrap.expr)
    multi_mmd = render_mermaid((route_k >> e_multi).expr)
    assert 'ext_in3(("hitl: multi"))' in multi_mmd
    assert '|"c0"|' in multi_mmd and '|"c1"|' in multi_mmd

    with pytest.raises(WiringError, match="Unsupported Mermaid direction"):
        render_mermaid(leaf_b.expr, direction="INVALID")
    with pytest.raises(WiringError, match="Unsupported Mermaid direction"):
        MermaidCompiler(direction="BAD")
    with pytest.raises(ValueError, match="concurrency"):
        LocalRunner(concurrency=0)

    # L-1 & M-15: Escape <, >, ", Flow.to_mermaid(), render_mermaid(Flow) & bad target
    lam_node = node(lambda x: x)
    lam_mmd = lam_node.to_mermaid(direction="TB")
    assert lam_mmd.startswith("flowchart TB")
    assert "#lt;lambda#gt;" in lam_mmd
    assert "<lambda>" not in lam_mmd

    quote_route = route_k >> {'"': leaf_b, "'": leaf_a}
    route_mmd = render_mermaid(quote_route)
    assert "#quot;" in route_mmd
    assert "&#39;" not in route_mmd and "'\"'" not in route_mmd

    with pytest.raises(WiringError, match="Expected Flow/CompiledFlow/Expr"):
        render_mermaid(123)  # type: ignore[arg-type]

    # A-17: Escape all Unicode splitlines() separators and %% comments
    from streamlet.mermaid import _escape_label

    @node(name="bad\u2028\u2029\x85\x0b\x0c\x1c\x1d\x1e%%comment")
    def exotic_name() -> int:
        return 1

    exotic_mmd = render_mermaid(exotic_name)
    assert "%%" not in exotic_mmd
    assert "#37;#37;" in exotic_mmd
    for sep in ("\u2028", "\u2029", "\x85", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e"):
        assert sep not in exotic_mmd

    all_unicode = "a" + "".join(chr(cp) for cp in range(0x110000)) + "b"
    assert len(_escape_label(all_unicode).splitlines()) == 1


async def test_a01_cancel_event_wait_custom_executor_swallow_and_jitter() -> None:
    from streamlet.local import (
        _AttemptCancelEvent,
        _build_timeout_error,
        toggle_validation_middleware,
    )

    # 1. _AttemptCancelEvent.wait(): immediate set, direct set, parent set, timeout
    ev_plain = _AttemptCancelEvent()
    assert ev_plain.wait(timeout=0.005) is False
    ev_plain.set()
    assert ev_plain.wait(timeout=0.0) is True

    parent_ev = threading.Event()
    ev_parent = _AttemptCancelEvent(parent=parent_ev)
    assert ev_parent.wait(timeout=0.01) is False

    def _set_later() -> None:
        time.sleep(0.015)
        parent_ev.set()

    setter = threading.Thread(target=_set_later)
    setter.start()
    try:
        assert ev_parent.wait(timeout=0.5) is True
    finally:
        setter.join()

    # 2. Custom third-party Executor gets identical cancel_event.wait() semantics
    thread_woke = threading.Event()
    external_cancel = threading.Event()

    class BlockingCustomExecutor:
        tags = frozenset({"custom"})

        async def execute(self, call: NodeCall) -> Any:
            def _block() -> str:
                assert call.cancel_event is not None
                if call.cancel_event.wait(timeout=2.0):
                    thread_woke.set()
                    return "cancelled-in-thread"
                return "timed-out-in-thread"

            return await anyio.to_thread.run_sync(_block, abandon_on_cancel=True)

    class InjectExtCancelMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, cancel_event=external_cancel))

    @node(tags="custom", timeout=0.03)
    def custom_blocking() -> str:
        return "unused"

    rt_custom = Runtime(
        executors=[BlockingCustomExecutor()],
        middlewares=default_middlewares(outer=[InjectExtCancelMW()]),
    )
    with pytest.raises(NodeTimeoutError):
        await rt_custom.arun(custom_blocking)
    assert thread_woke.wait(timeout=1.0)
    assert external_cancel.is_set() is False

    # 3. Inner node swallowing CancelledError still raises Node/FlowTimeoutError
    @node(timeout=0.03)
    async def swallow_cancel_node() -> str:
        try:
            await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            return "swallowed"
        return "done"

    with pytest.raises(NodeTimeoutError):
        await Runtime().arun(swallow_cancel_node)

    @node
    async def swallow_cancel_flow() -> str:
        try:
            await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            return "swallowed"
        return "done"

    with pytest.raises(FlowTimeoutError):
        await Runtime().aexecute(swallow_cancel_flow, flow_timeout=0.03)

    # 4. BS-01: flow_timeout clamping vs node timeout micro-jitter attribution
    @node
    def no_timeout_node() -> int:
        return 1

    @node(timeout=10.0)
    def long_timeout_node() -> int:
        return 1

    @node(timeout=0.02)
    def short_timeout_node() -> int:
        return 1

    now = time.monotonic()
    # Clamped no-timeout node waking early: deadline_mono >= flow_deadline_mono
    jitter_call = NodeCall(
        run_id="r",
        flow_name="f",
        step_path="/@no_timeout_node",
        spec=no_timeout_node.spec,
        timeout_s=0.05,
        deadline_mono=now + 0.0501,
        flow_deadline_mono=now + 0.05,
        flow_timeout_s=0.05,
    )
    jitter_err = _build_timeout_error(jitter_call, 0.05)
    assert isinstance(jitter_err, FlowTimeoutError)
    assert jitter_err.node_name == "no_timeout_node"

    # Middleware-injected shorter timeout_s on no-timeout node -> NodeTimeoutError
    injected_call = NodeCall(
        run_id="r",
        flow_name="f",
        step_path="/@no_timeout_node",
        spec=no_timeout_node.spec,
        timeout_s=0.02,
        deadline_mono=now + 0.02,
        flow_deadline_mono=now + 10.0,
        flow_timeout_s=10.0,
    )
    injected_err = _build_timeout_error(injected_call, 0.02)
    assert isinstance(injected_err, NodeTimeoutError)
    assert injected_err.timeout_seconds == 0.02
    assert injected_err.node_name == "no_timeout_node"

    # Node timeout=10.0 clamped by flow_timeout=0.02 waking 0.1ms early -> FlowTimeout
    clamped_flow_deadline = now + 0.0001
    clamped_call = NodeCall(
        run_id="r",
        flow_name="f",
        step_path="/@long_timeout_node",
        spec=long_timeout_node.spec,
        timeout_s=0.02,
        deadline_mono=clamped_flow_deadline + 0.00001,
        flow_deadline_mono=clamped_flow_deadline,
        flow_timeout_s=0.02,
    )
    clamped_err = _build_timeout_error(clamped_call, 0.02)
    assert isinstance(clamped_err, FlowTimeoutError)
    assert clamped_err.timeout_seconds == 0.02

    # Node timeout=0.02 shorter than flow_timeout=10.0 -> NodeTimeoutError
    node_own_call = NodeCall(
        run_id="r",
        flow_name="f",
        step_path="/@short_timeout_node",
        spec=short_timeout_node.spec,
        timeout_s=0.02,
        deadline_mono=now + 0.02,
        flow_deadline_mono=now + 10.0,
        flow_timeout_s=10.0,
    )
    node_own_err = _build_timeout_error(node_own_call, 0.02)
    assert isinstance(node_own_err, NodeTimeoutError)
    assert node_own_err.timeout_seconds == 0.02

    # 5. Par branch raising CancelledError never returns (None, ok)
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
        await Runtime().arun(par(raise_cancel_branch, slow_ok_branch))
    assert par_cancel_err.value.retryable is False
    assert sibling_cancelled is True

    # 6. LocalRunner.arun accepts kwargs=None and metadata=None (A-18(6)) & Node.arun
    @node
    def id_node(x: int) -> int:
        return x

    assert await id_node.arun(9) == 9
    assert (
        await LocalRunner().arun(
            id_node.compile(), args=(7,), kwargs=None, metadata=None
        )
        == 7
    )
    assert toggle_validation_middleware((), False) == ()


async def test_parallel_timeout_retry_chaos_no_silent_none() -> None:
    from streamlet.ir import flatten_exception_group

    @node(
        timeout=0.003,
        retry=RetryPolicy(max_attempts=3, backoff_s=0.001),
    )
    async def jittery(val: int) -> int:
        delay = 0.0045 if (val % 3 == 0) else 0.001
        await anyio.sleep(delay)
        return val + 100

    rt = Runtime(concurrency=2)
    flow = par(jittery(1), jittery(2), jittery(3), jittery(4)).compile()
    successes = 0
    timeouts = 0
    for _ in range(180):
        try:
            res = await rt.arun(flow)
        except Exception as exc:
            leaves = flatten_exception_group(exc)
            assert leaves and all(
                isinstance(leaf, (RetryExhaustedError, NodeTimeoutError))
                for leaf in leaves
            )
            timeouts += 1
        else:
            successes += 1
            assert isinstance(res, tuple) and len(res) == 4
            assert all(isinstance(item, int) for item in res)
    assert successes + timeouts == 180


async def test_sync_run_context_parity_broken_str_and_lifo_guards(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A-02: Runtime.run() has zero NoEventLoopError __context__ pollution vs arun()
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

    # A-03: Broken __str__() isolated across ErrorRecord, Safe, Catch, Retry, Log
    class BrokenStrError(Exception):
        def __str__(self) -> str:
            raise RuntimeError("str exploded")

    @node(retry=RetryPolicy(max_attempts=2, backoff_s=0.0))
    def raise_broken() -> int:
        raise BrokenStrError()

    @node
    def recover(err: Any) -> str:
        return err.message

    log_mw = LoggingMiddleware(logger_name="streamlet.broken_str", level=logging.INFO)
    rt_log = Runtime(middlewares=default_middlewares(outer=[log_mw]))
    with caplog.at_level(logging.INFO, logger="streamlet.broken_str"):
        res_safe = await rt_log.arun(safe(raise_broken))
    assert not res_safe.ok and res_safe.error is not None
    assert "BrokenStrError" in res_safe.error.message
    assert "__str__ raised RuntimeError" in res_safe.error.message
    assert "Node failed:" in caplog.text

    from streamlet import Error

    caught_msg = await rt_log.arun(raise_broken | recover(err=Error))
    assert "__str__ raised RuntimeError" in caught_msg

    # A-13: Runtime.__exit__() empty-stack and LIFO order checks
    rt_a = Runtime(resources={"r": "a"})
    rt_b = Runtime(resources={"r": "b"})
    with pytest.raises(RuntimeError, match="without matching __enter__"):
        rt_a.__exit__(None, None, None)

    rt_a.__enter__()
    rt_b.__enter__()
    try:
        with pytest.raises(RuntimeError, match="LIFO order"):
            rt_a.__exit__(None, None, None)
    finally:
        rt_b.__exit__(None, None, None)
        rt_a.__exit__(None, None, None)


async def test_anyio_structured_cancel_penetration_and_timeout_attribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from streamlet.local import _AttemptCancelEvent, _clamp_timeout, _run_parallel
    from streamlet.spi import NodeContext, dumps, loads

    # 1. Outer CancelScope + shielded cleanup penetrates node timeout, flow_timeout,
    #    safe(), and RetryPolicy without ever degrading into TimeoutError / Result.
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

    @node(timeout=0.01, retry=RetryPolicy(max_attempts=3, backoff_s=0.0))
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
        await rt.aexecute(shielded_node, flow_timeout=0.015)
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

    # 2. Without outer cancel, flow_timeout < node(timeout) penetrates Retry & safe()
    flow_attempts = 0

    @node(timeout=1.0, retry=RetryPolicy(max_attempts=3, backoff_s=0.0))
    async def long_retryable() -> str:
        nonlocal flow_attempts
        flow_attempts += 1
        await anyio.sleep(1.0)
        return "never"

    with pytest.raises(FlowTimeoutError) as ft_exc:
        await rt.aexecute(safe(long_retryable), flow_timeout=0.03)
    assert ft_exc.value.timeout_seconds == 0.03
    assert flow_attempts == 1

    # 3. Malicious custom Executor swallowing Cancelled still respects timeouts &
    #    outer cancellation priority
    class SwallowingExecutor:
        tags = frozenset({"swallow"})

        def __init__(self, hold_s: float = 0.0) -> None:
            self._hold_s = hold_s

        async def execute(self, call: NodeCall) -> Any:
            try:
                await anyio.sleep(1.0)
            except anyio.get_cancelled_exc_class():
                if self._hold_s > 0.0:
                    with anyio.CancelScope(shield=True):
                        await anyio.sleep(self._hold_s)
                return "swallowed"
            return "ok"

    @node(tags="swallow", timeout=0.01)
    async def swallow_timed() -> str:
        return "unused"

    @node(tags="swallow")
    async def swallow_plain() -> str:
        return "unused"

    rt_swallow = Runtime(executors=[SwallowingExecutor()])
    with pytest.raises(NodeTimeoutError):
        await rt_swallow.arun(swallow_timed)
    with pytest.raises(FlowTimeoutError):
        await rt_swallow.aexecute(swallow_plain, flow_timeout=0.01)

    rt_swallow_hold = Runtime(executors=[SwallowingExecutor(hold_s=0.04)])
    with anyio.move_on_after(0.02) as outer_swallow:
        await rt_swallow_hold.arun(swallow_timed)
    assert outer_swallow.cancelled_caught is True

    with anyio.move_on_after(0.02) as outer_swallow_flow:
        await rt_swallow_hold.aexecute(swallow_plain, flow_timeout=0.01)
    assert outer_swallow_flow.cancelled_caught is True

    # 4. Middleware-injected short call.timeout_s on node without spec.timeout_s
    #    under long flow_timeout attributes NodeTimeoutError (capturable by safe())
    class ShortInjectMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, timeout_s=0.02))

    @node
    async def unconfigured_slow() -> str:
        await anyio.sleep(1.0)
        return "done"

    rt_inject = Runtime(middlewares=default_middlewares(outer=[ShortInjectMW()]))
    injected_safe = await rt_inject.aexecute(safe(unconfigured_slow), flow_timeout=5.0)
    assert not injected_safe.ok and injected_safe.error is not None
    assert injected_safe.error.matches(NodeTimeoutError)
    assert not injected_safe.error.matches(FlowTimeoutError)
    assert injected_safe.error.node_name == "unconfigured_slow"

    # 5. _clamp_timeout expired before node carries node_name & unified message
    with pytest.raises(FlowTimeoutError, match=r"^Flow 'r1' exceeded") as clamp_exc:
        _clamp_timeout(1.0, time.monotonic() - 0.1, 0.5, "r1", "/@step_b", "step_b")
    assert clamp_exc.value.node_name == "step_b"
    assert clamp_exc.value.timeout_seconds == 0.5

    # 6. Simulate Trio's non-instantiable Cancelled class on external cancel_event
    class _TrioLikeCancelled(asyncio.CancelledError):
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise TypeError("Cannot instantiate Trio Cancelled directly")

    monkeypatch.setattr(anyio, "get_cancelled_exc_class", lambda: _TrioLikeCancelled)
    pre_cancelled = threading.Event()
    pre_cancelled.set()

    class InjectPreCancelMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, cancel_event=pre_cancelled))

    @node
    def quick() -> int:
        return 1

    rt_trio_sim = Runtime(middlewares=default_middlewares(outer=[InjectPreCancelMW()]))
    with pytest.raises(StreamletError, match="cancelled") as trio_err:
        await rt_trio_sim.arun(quick)
    assert trio_err.value.node_name == "quick"
    assert trio_err.value.retryable is False

    # Also verify _execute_with_cancel and _run_parallel under Trio-like Cancelled
    rt_no_mw = Runtime(middlewares=[InjectPreCancelMW()])
    with pytest.raises(StreamletError, match="cancelled") as exec_err:
        await rt_no_mw.arun(quick)
    assert exec_err.value.node_name == "quick"
    assert exec_err.value.retryable is False

    async def _raise_trio_cancel() -> int:
        raise _TrioLikeCancelled.__new__(_TrioLikeCancelled)

    async def _noop() -> int:
        await anyio.sleep(0.5)
        return 1

    with pytest.raises(
        StreamletError, match="Parallel branch cancelled unexpectedly"
    ) as par_trio_err:
        await _run_parallel([_raise_trio_cancel, _noop], concurrency=None)
    assert par_trio_err.value.retryable is False
    monkeypatch.undo()

    # 7. High-value uncovered branches: _AttemptCancelEvent.wait(timeout=None),
    #    run_node_callable sync path, deserialized NodeContext defaults
    parent_ev = threading.Event()
    ev_unbounded = _AttemptCancelEvent(parent=parent_ev)

    def _wake_later() -> None:
        time.sleep(0.015)
        parent_ev.set()

    t = threading.Thread(target=_wake_later)
    t.start()
    try:
        assert ev_unbounded.wait(timeout=None) is True
    finally:
        t.join()

    @node
    def sync_ctx_node(x: int) -> tuple[int, float | None, bool]:
        ctx = current_flow()
        return x + 1, ctx.node.remaining_timeout(), ctx.node.is_cancelled()

    sync_call = NodeCall("r", "f", "/@sync_ctx_node", sync_ctx_node.spec, args=(4,))
    assert await run_node_callable(sync_call) == (5, None, False)

    restored_node_ctx: NodeContext = loads(dumps(NodeContext("/@x", 2)))
    assert restored_node_ctx.remaining_timeout() is None
    assert restored_node_ctx.is_cancelled() is False


def test_zero_cancelled_exc_instantiation_in_source() -> None:
    import ast
    from pathlib import Path

    src_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet"
    for py_file in src_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for ast_node in ast.walk(tree):
            if (
                isinstance(ast_node, ast.Call)
                and isinstance(ast_node.func, ast.Call)
                and isinstance(ast_node.func.func, ast.Attribute)
                and ast_node.func.func.attr == "get_cancelled_exc_class"
            ):
                raise AssertionError(
                    f"Forbidden get_cancelled_exc_class() instantiation in {py_file}"
                )


async def test_runtime_local_mermaid_validation_serialization_and_normalization() -> (
    None
):
    import copy
    import pickle

    from streamlet.local import toggle_validation_middleware
    from streamlet.spi import dumps, loads

    @node
    def add_one(x: int) -> int:
        return x + 1

    # 1. Runtime.__reduce__ supports copy, deepcopy, pickle, and cloudpickle
    rt = Runtime(concurrency=4, strict_tags=True, resources={"k": 10})
    for clone in (
        copy.copy,
        copy.deepcopy,
        lambda o: pickle.loads(pickle.dumps(o)),
        lambda o: loads(dumps(o)),
    ):
        restored = clone(rt)
        assert isinstance(restored, Runtime)
        assert restored.concurrency == 4
        assert restored.strict_tags is True
        assert dict(restored.resources) == {"k": 10}
        assert await restored.arun(add_one, 5) == 6

    # 2. Non-Mapping rejected across extensions, resources, metadata, kwargs
    for bad_map in ([1, 2], [], 123):
        with pytest.raises(TypeError, match="Expected a Mapping"):
            Runtime(extensions=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            Runtime(resources=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            LocalRunner(extensions=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            await Runtime().aexecute(add_one, args=(1,), metadata=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            await Runtime().aexecute(add_one, kwargs=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            await LocalRunner().arun(add_one.compile(), kwargs=bad_map)  # type: ignore[arg-type]

    # 3. Strict bool validation across Runtime / LocalRunner / middlewares
    for bad_bool in ("false", 1, 0):
        with pytest.raises(TypeError, match="validate must be a bool"):
            Runtime(validate=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="strict_tags must be a bool"):
            Runtime(strict_tags=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="validate must be a bool"):
            Runtime().with_(validate=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="strict_tags must be a bool"):
            Runtime().with_(strict_tags=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="strict_tags must be a bool"):
            LocalRunner(strict_tags=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="validate must be a bool"):
            default_middlewares(validate=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="validate must be a bool"):
            toggle_validation_middleware((), bad_bool)  # type: ignore[arg-type]

    # 4. flow_timeout int normalized to float in Runtime.aexecute & LocalRunner.arun
    seen_timeouts: list[Any] = []

    class CaptureTimeoutMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            seen_timeouts.append(call.flow_timeout_s)
            return await call_next(call)

    rt_cap = Runtime(middlewares=default_middlewares(outer=[CaptureTimeoutMW()]))
    assert await rt_cap.aexecute(add_one, args=(1,), flow_timeout=5) == 2
    assert isinstance(seen_timeouts[-1], float) and seen_timeouts[-1] == 5.0

    local_cap = LocalRunner(middlewares=default_middlewares(outer=[CaptureTimeoutMW()]))
    assert await local_cap.arun(add_one.compile(), args=(2,), flow_timeout=3) == 3
    assert isinstance(seen_timeouts[-1], float) and seen_timeouts[-1] == 3.0

    # 5. mermaid._validate_direction rejects unhashable/non-str with WiringError
    for bad_dir in ([], {}, 123, None):
        with pytest.raises(WiringError, match="Unsupported Mermaid direction"):
            render_mermaid(add_one, direction=bad_dir)  # type: ignore[arg-type]
        with pytest.raises(WiringError, match="Unsupported Mermaid direction"):
            MermaidCompiler(direction=bad_dir)  # type: ignore[arg-type]


async def test_unified_cancellation_across_scopes_race_and_asyncio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import math
    import sys

    import anyio.lowlevel

    from streamlet.dsl import ext
    from streamlet.local import _AttemptCancelEvent, _is_current_task_cancelled
    from streamlet.spi import ExtensionContext

    # 1. Async @node sees is_cancelled() == True in except & CancelScope(shield=True)
    #    & worker thread under anyio.move_on_after
    move_states: list[tuple[bool, bool, bool]] = []
    move_ctxs: list[Any] = []

    @node
    async def slow_async() -> str:
        ctx = current_flow()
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

    # 2. Third-party Race ExtensionHandler cancelling losing async @node and ExtExpr
    race_node_states: list[tuple[bool, bool]] = []
    race_ext_states: list[tuple[bool, bool]] = []
    winner_ctx_holder: list[Any] = []
    loser_ready = anyio.Event()
    ext_loser_ready = anyio.Event()

    async def race_handler(ctx: ExtensionContext) -> Any:
        winner: list[Any] = []
        async with anyio.create_task_group() as tg:

            async def _run(idx: int) -> None:
                val = await ctx.eval_child(idx)
                winner.append(val)
                tg.cancel_scope.cancel()

            for i in range(len(ctx.expr.children)):
                tg.start_soon(_run, i)
        return winner[0]

    async def slow_ext_loser(ctx: ExtensionContext) -> Any:
        ext_loser_ready.set()
        try:
            await anyio.sleep(5.0)
        except anyio.get_cancelled_exc_class():
            before = ctx.is_cancelled()
            with anyio.CancelScope(shield=True):
                await anyio.lowlevel.checkpoint()
                in_shield = ctx.is_cancelled()
            race_ext_states.append((before, in_shield))
            raise
        return "slow-ext"

    @node
    async def fast_winner() -> str:
        winner_ctx_holder.append(current_flow())
        await loser_ready.wait()
        await ext_loser_ready.wait()
        return "won"

    @node
    async def slow_loser() -> str:
        ctx = current_flow()
        loser_ready.set()
        try:
            await anyio.sleep(5.0)
        except anyio.get_cancelled_exc_class():
            before = ctx.node.is_cancelled()
            with anyio.CancelScope(shield=True):
                await anyio.lowlevel.checkpoint()
                in_shield = ctx.node.is_cancelled()
            race_node_states.append((before, in_shield))
            raise
        return "lost"

    rt_race = Runtime(extensions={"race": race_handler, "slow_ext": slow_ext_loser})
    race_flow = ext(
        "race",
        "r",
        children=[fast_winner, slow_loser, ext("slow_ext", "se")],
    )
    assert await rt_race.arun(race_flow) == "won"
    assert race_node_states == [(True, True)]
    assert race_ext_states == [(True, True)]
    assert winner_ctx_holder[0].node.is_cancelled() is False

    # 3. asyncio.wait_for, asyncio.timeout, and task.cancel() on Python 3.11+
    if sys.version_info >= (3, 11):
        move_states.clear()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(Runtime().arun(slow_async), timeout=0.02)
        assert move_states == [(True, True, True)]

        move_states.clear()
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.02):
                await Runtime().arun(slow_async)
        assert move_states == [(True, True, True)]

        move_states.clear()
        task = asyncio.create_task(Runtime().arun(slow_async))
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert move_states == [(True, True, True)]

    # 4. Non-async context, missing asyncio module, and deadline _AttemptCancelEvent
    assert await anyio.to_thread.run_sync(_is_current_task_cancelled) is False

    monkeypatch.setattr(anyio, "current_effective_deadline", lambda: math.inf)
    monkeypatch.delitem(sys.modules, "asyncio", raising=False)
    assert _is_current_task_cancelled() is False
    monkeypatch.undo()

    class _NoLoopAsyncio:
        @staticmethod
        def current_task() -> Any:
            raise RuntimeError("no running event loop")

    monkeypatch.setattr(anyio, "current_effective_deadline", lambda: math.inf)
    monkeypatch.setitem(sys.modules, "asyncio", _NoLoopAsyncio())  # type: ignore[arg-type]
    assert _is_current_task_cancelled() is False
    monkeypatch.undo()

    expired = _AttemptCancelEvent(deadline_mono=time.monotonic() - 1.0)
    assert expired.is_set() is True
    assert expired.wait(timeout=0.0) is True

    soon = _AttemptCancelEvent(deadline_mono=time.monotonic() + 0.03)
    assert soon.wait(timeout=0.5) is True

    # 5. Cleanup flow inside CancelScope(shield=True) after outer cancellation
    #    must not false-positive in _check_not_cancelled despite task.cancelling() > 0;
    #    and leaked backported Task.cancelling() on Python < 3.11 must be ignored.
    cleanup_seen: list[bool] = []

    @node(timeout=1.0)
    async def cleanup_node() -> str:
        cleanup_seen.append(current_flow().node.is_cancelled())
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

    class _LeakedBackportTask:
        @staticmethod
        def cancelling() -> int:
            return 3

    class _FakeAsyncioWithLeakedTask:
        @staticmethod
        def current_task() -> Any:
            return _LeakedBackportTask()

    monkeypatch.setattr(anyio, "current_effective_deadline", lambda: math.inf)
    monkeypatch.setitem(sys.modules, "asyncio", _FakeAsyncioWithLeakedTask())  # type: ignore[arg-type]
    monkeypatch.setattr(sys, "version_info", (3, 10, 22, "final", 0))
    assert _is_current_task_cancelled() is False
    monkeypatch.undo()
