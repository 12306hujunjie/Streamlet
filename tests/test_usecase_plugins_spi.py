"""Plugin & SPI usecase tests: Executors, Middlewares, and FlowRunners."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import inspect
import logging
import multiprocessing
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import anyio
import anyio.lowlevel
import pytest
from pydantic import BaseModel

from streamlet import (
    Flow,
    FlowDefinitionError,
    Node,
    RetryPolicy,
    Runtime,
    current_context,
    node,
    parallel,
)
from streamlet.compiler import CompiledFlow
from streamlet.exceptions import (
    FlowControlSignal,
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
)
from streamlet.executors import (
    LocalExecutor,
    NodeCall,
    NodeExecutor,
    resolve_node_ref,
    run_node_callable,
    run_node_callable_sync,
)
from streamlet.plugins import (
    FallbackMiddleware,
    LoggingMiddleware,
    NextCall,
    PydanticValidationMiddleware,
    RetryMiddleware,
    TimeoutMiddleware,
)
from streamlet.runners import LocalRunner
from streamlet.runtime import default_middlewares
from streamlet.serializers import dumps
from streamlet.spec import EMPTY_MAPPING
from streamlet.storage import MemoryStore
from tests import _worker_fixtures as wf
from tests.conftest import ItemModel, TaggedFuncExecutor


def test_custom_executor_tag_routing_strict_tags_and_spawn_pool() -> None:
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
    with pytest.raises(FlowDefinitionError, match="No executor matches"):
        rt.run(tpu_step, 1)
    assert rt.override(strict_tags=False).run(tpu_step, 1) == 3

    # Real spawn-pool custom Executor with middleware and non-serializable resources
    dispatched: list[str] = []
    seen_paths: list[str] = []

    class ProcessPoolTagExecutor:
        def __init__(
            self,
            tags: set[str],
            label: str,
            pool: concurrent.futures.ProcessPoolExecutor,
        ) -> None:
            self._tags = frozenset(tags)
            self._label = label
            self._pool = pool

        @property
        def tags(self) -> frozenset[str]:
            return self._tags

        async def execute(self, call: NodeCall) -> Any:
            dispatched.append(f"{self._label}:{call.spec.name}")
            payload = dumps(call)
            fut = self._pool.submit(wf.worker_run_serialized_call, payload)
            return await anyio.to_thread.run_sync(lambda: fut.result(timeout=20))

    class AuditMiddleware:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            seen_paths.append(call.node_path)
            return await call_next(call)

    @node(tags="worker")
    def build_item(x: int) -> ItemModel:
        return ItemModel(id=f"i-{x}", value=x + 1)

    @node(tags={"worker", "heavy"})
    def scale_item(item: ItemModel) -> int:
        return item.value * 2

    @node
    def local_finish(total: int) -> int:
        return total + 3

    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        basic_exec = ProcessPoolTagExecutor({"worker"}, "basic", pool)
        heavy_exec = ProcessPoolTagExecutor({"worker", "heavy"}, "heavy", pool)
        rt_pool = Runtime(
            executors=[basic_exec, heavy_exec],
            middlewares=default_middlewares(before_retry=[AuditMiddleware()]),
            resources={"local_lock": threading.Lock()},
            strict_tags=True,
        )
        assert rt_pool.run(build_item >> scale_item >> local_finish, 9) == 23
        assert dispatched == ["basic:build_item", "heavy:scale_item"]
        assert seen_paths == ["/s0/@build_item", "/s1/@scale_item", "/s2/@local_finish"]


async def test_middleware_onion_order_and_empty_stack_takeover(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert [type(m) for m in default_middlewares()] == [
        FallbackMiddleware,
        RetryMiddleware,
        PydanticValidationMiddleware,
        TimeoutMiddleware,
    ]
    assert [type(m) for m in default_middlewares(validate=False)] == [
        FallbackMiddleware,
        RetryMiddleware,
        TimeoutMiddleware,
    ]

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

    @node(retry=RetryPolicy(max_attempts=2, delay_seconds=0.0))
    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("once")
        return "ok"

    rt = Runtime(
        middlewares=default_middlewares(
            before_retry=[TraceMW("outer")], per_attempt=[TraceMW("attempt")]
        )
    )
    assert await rt.arun(flaky) == "ok"
    assert trace == [
        "in:outer:1",
        "in:attempt:1",
        "in:attempt:2",
        "out:attempt:2",
        "out:outer:1",
    ]

    calls = 0
    with pytest.raises(RuntimeError, match="once"):
        await Runtime(middlewares=()).arun(flaky)

    # Attempt-level middleware & LoggingMiddleware observe validation & lifecycle events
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
            max_attempts=3, delay_seconds=0.0, retry_on=(OutputValidationError,)
        )
    )
    def heal_output(x: int) -> int:
        nonlocal out_tries
        out_tries += 1
        if out_tries == 1:
            return "bad-int"  # type: ignore[return-value]
        return x * 2

    log_mw = LoggingMiddleware(logger_name="streamlet.plugins_test", level=logging.INFO)
    obs_rt = Runtime(
        middlewares=default_middlewares(per_attempt=[log_mw, AttemptObserverMW()])
    )
    with caplog.at_level(logging.INFO, logger="streamlet.plugins_test"):
        assert await obs_rt.arun(heal_output, "5") == 10
    assert attempt_events == ["err:1:OutputValidationError", "ok:2"]
    assert "OutputValidationError" in caplog.text and "Node finished:" in caplog.text

    caplog.clear()
    attempt_events.clear()
    with (
        caplog.at_level(logging.INFO, logger="streamlet.plugins_test"),
        pytest.raises(InputValidationError),
    ):
        await obs_rt.arun(heal_output, "not-an-int")
    assert attempt_events == ["err:1:InputValidationError"]


async def test_logging_middleware_lifecycle_contextvars_and_callable_helpers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    span_var: contextvars.ContextVar[str] = contextvars.ContextVar("span", default="")
    seen_spans: list[str] = []
    seen_remaining_timeouts: list[Any] = []
    log_mw = LoggingMiddleware(logger_name="streamlet.plugins_life", level=logging.INFO)

    class SpanAndTimeoutMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            seen_remaining_timeouts.append(call.remaining_timeout())
            token = span_var.set(f"span:{call.node_path}")
            try:
                return await call_next(call)
            finally:
                span_var.reset(token)

    @node(timeout=5.0)
    def ok_step(x: int) -> int:
        seen_spans.append(span_var.get())
        return x + 1

    @node
    def fail_step(x: int) -> int:
        raise RuntimeError("node-err")

    @node
    def suspend_step(x: int) -> int:
        raise FlowControlSignal("pause")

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

    rt_log = Runtime(
        middlewares=default_middlewares(before_retry=[log_mw, SpanAndTimeoutMW()])
    )
    with caplog.at_level(logging.INFO, logger="streamlet.plugins_life"):
        assert await rt_log.arun(ok_step, 5) == 6
        with pytest.raises(RuntimeError, match="node-err"):
            await rt_log.arun(fail_step, 1)
        with pytest.raises(FlowControlSignal, match="pause"):
            await rt_log.arun(suspend_step, 1)
        with pytest.raises(ValueError, match="sibling-boom"):
            await rt_log.arun(parallel(slow_sibling, fast_fail))

    assert seen_spans == ["span:/@ok_step"]
    assert isinstance(seen_remaining_timeouts[0], float)
    assert 0.0 < seen_remaining_timeouts[0] <= 5.0
    for marker in (
        "Node started:",
        "Node finished:",
        "Node failed:",
        "Node suspended:",
        "Node cancelled:",
    ):
        assert marker in caplog.text

    # run_node_callable & run_node_callable_sync contracts
    @node
    async def async_step(x: int) -> int:
        rem = current_context().node.remaining_timeout()
        assert rem is not None and rem > 0.0
        return x + 1

    @node
    def sync_ctx_node(x: int) -> tuple[int, float | None, bool]:
        ctx = current_context()
        return x + 1, ctx.node.remaining_timeout(), ctx.node.is_cancelled()

    call_async = NodeCall("r", "f", "/@a", async_step.spec, args=(2,), timeout=5.0)
    assert await run_node_callable(call_async) == 3
    with pytest.raises(TypeError, match=r"cannot run via run_node_callable_sync\(\)"):
        run_node_callable_sync(call_async)

    sync_call = NodeCall("r", "f", "/@sync_ctx_node", sync_ctx_node.spec, args=(4,))
    assert await run_node_callable(sync_call) == (5, None, False)


async def test_custom_executor_cancel_event_wait_and_parent_chaining() -> None:
    # 1. Custom Executor receives cancel_event with .wait(timeout=...) & parent chaining
    thread_woke = threading.Event()
    external_cancel = threading.Event()

    class BlockingCustomExecutor:
        tags = frozenset({"custom"})

        def __init__(self, *, unbounded_wait: bool = False) -> None:
            self._unbounded_wait = unbounded_wait

        async def execute(self, call: NodeCall) -> Any:
            def _block() -> str:
                assert call.cancel_event is not None
                assert call.cancel_event.wait(timeout=0.005) is False
                waited = (
                    call.cancel_event.wait(timeout=None)
                    if self._unbounded_wait
                    else call.cancel_event.wait(timeout=2.0)
                )
                if waited:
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
        middlewares=default_middlewares(before_retry=[InjectExtCancelMW()]),
    )
    with pytest.raises(NodeTimeoutError):
        await rt_custom.arun(custom_blocking)
    assert thread_woke.wait(timeout=1.0)
    assert external_cancel.is_set() is False

    # Parent event set from another thread wakes cancel_event.wait(timeout=None)
    thread_woke.clear()
    parent_ev = threading.Event()

    class InjectParentMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, cancel_event=parent_ev))

    @node(tags="custom", timeout=5.0)
    def parent_wait_node() -> str:
        return "unused"

    def _set_parent_later() -> None:
        time.sleep(0.025)
        parent_ev.set()

    setter = threading.Thread(target=_set_parent_later)
    setter.start()
    try:
        rt_parent = Runtime(
            executors=[BlockingCustomExecutor(unbounded_wait=True)],
            middlewares=default_middlewares(before_retry=[InjectParentMW()]),
        )
        assert await rt_parent.arun(parent_wait_node) == "cancelled-in-thread"
        assert thread_woke.is_set()
    finally:
        setter.join()


async def test_swallowing_custom_executor_respects_timeouts_and_outer_cancel() -> None:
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

    rt_swallow = Runtime(executors=[SwallowingExecutor()])
    with pytest.raises(NodeTimeoutError):
        await rt_swallow.arun(swallow_timed)

    rt_swallow_hold = Runtime(executors=[SwallowingExecutor(hold_s=0.04)])
    with anyio.move_on_after(0.02) as outer_swallow:
        await rt_swallow_hold.arun(swallow_timed)
    assert outer_swallow.cancelled_caught is True


def test_dynamic_subflow_digest_continuity() -> None:
    recorded: list[tuple[str, str]] = []

    class RecordCallMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            recorded.append((call.node_path, call.structure_hash))
            return await call_next(call)

    @node
    def leaf() -> int:
        x = int(current_context().state.get_sync("x", 0))
        return x * 2

    @node
    def prefix_a(x: int) -> int:
        return x + 1

    @node
    def prefix_b(x: int) -> int:
        return x + 10

    @node
    def plan(x: int) -> Flow[int]:
        current_context().state.set_sync("x", x)
        return leaf

    sub_static_digest = leaf.compile().structure_hash
    flow_a = (prefix_a >> plan).compile()
    flow_b = (prefix_b >> plan).compile()
    rt_sub = Runtime(middlewares=default_middlewares(before_retry=[RecordCallMW()]))

    assert rt_sub.run(flow_a, 3) == 8
    run_a_records = list(recorded)
    recorded.clear()
    assert rt_sub.run(flow_a, 3) == 8
    run_a_repeat = list(recorded)
    recorded.clear()
    assert rt_sub.run(flow_b, 3) == 26
    run_b_records = list(recorded)

    assert run_a_records == run_a_repeat
    assert run_a_records[1] == ("/s1/@plan", flow_a.structure_hash)
    assert run_a_records[2][0] == "/s1/@plan/$sub/@leaf"
    assert run_a_records[2][1] != flow_a.structure_hash
    assert run_a_records[2][1] != sub_static_digest
    assert run_a_records[2][1] != run_b_records[2][1]
    assert leaf.compile().structure_hash == sub_static_digest


async def test_tier1_flow_runner_composition_tracing_and_isolation_guards() -> None:
    seen_wrapper_opts: list[tuple[str | None, str | None]] = []
    seen_node_ctx: list[tuple[str, str]] = []
    flow_events: list[str] = []

    class TracingFlowRunner:
        def __init__(self, inner: LocalRunner) -> None:
            self._inner = inner
            self.runs = 0

        async def arun(
            self,
            compiled: CompiledFlow,
            args: tuple[Any, ...] = (),
            kwargs: Mapping[str, Any] = EMPTY_MAPPING,
            **opts: Any,
        ) -> Any:
            self.runs += 1
            seen_wrapper_opts.append((opts.get("run_id"), opts.get("flow_name")))
            flow_events.append(f"start:{compiled.structure_hash[:8]}")
            try:
                res = await self._inner.arun(compiled, args, kwargs, **opts)
            except BaseException as exc:
                flow_events.append(f"end:{type(exc).__name__}")
                raise
            flow_events.append("end:ok")
            return res

    @node
    def add_offset(x: int) -> int:
        ctx = current_context()
        seen_node_ctx.append((ctx.run_id, ctx.name))
        return x + ctx.resource("offset")

    @node
    def inc(x: int) -> int:
        ctx = current_context()
        seen_node_ctx.append((ctx.run_id, ctx.name))
        return x + 1

    @node
    def suspend_step() -> int:
        raise FlowControlSignal("pause")

    inner_lr = LocalRunner(
        resources={"offset": 100}, concurrency=2, middlewares=default_middlewares()
    )
    wrapped = TracingFlowRunner(inner_lr)
    rt = Runtime(runner=wrapped)
    assert rt.default_executor is None and rt.middlewares == ()
    assert rt.store is None
    assert rt.resources == EMPTY_MAPPING
    assert rt.executors == () and rt.concurrency is None and rt.strict_tags is False

    assert await rt.arun(add_offset, "5") == 105
    assert wrapped.runs == 1
    assert flow_events[0].startswith("start:") and flow_events[1] == "end:ok"
    wrap_run_id, wrap_flow_name = seen_wrapper_opts[-1]
    assert isinstance(wrap_run_id, str) and len(wrap_run_id) > 0
    assert wrap_flow_name == "add_offset"
    assert seen_node_ctx[-1] == (wrap_run_id, wrap_flow_name)

    assert await rt.arun(add_offset.with_name("custom_name"), 1) == 101
    assert seen_wrapper_opts[-1][1] == "custom_name"
    assert seen_node_ctx[-1] == seen_wrapper_opts[-1]

    assert await rt.arun(add_offset >> inc, 1) == 102
    assert seen_wrapper_opts[-1][1] == "flow"
    assert seen_node_ctx[-1] == seen_wrapper_opts[-1]

    with pytest.raises(FlowControlSignal, match="pause"):
        await rt.arun(suspend_step)
    assert "end:FlowControlSignal" in flow_events

    # Direct LocalRunner.arun accepts kwargs=None and metadata=None
    direct_runner = LocalRunner(resources={"offset": 10})
    assert (
        await direct_runner.arun(
            add_offset.compile(), args=(5,), kwargs=None, metadata=None
        )
        == 15
    )
    assert len(seen_node_ctx[-1][0]) > 0 and seen_node_ctx[-1][1] == "add_offset"

    @node
    async def async_reenter(x: int) -> int:
        return await rt.arun(add_offset, x)

    with pytest.raises(FlowDefinitionError, match="Cannot re-enter bounded Runtime"):
        await rt.arun(async_reenter, 1)
    with pytest.raises(FlowDefinitionError, match="Cannot combine custom FlowRunner"):
        Runtime(runner=wrapped, resources={"offset": 1})
    with pytest.raises(
        FlowDefinitionError, match="Cannot override LocalRunner options"
    ):
        rt.override(resources={"offset": 2})


async def test_node_call_remaining_timeout_inside_timeout_middleware() -> None:
    seen_inside: list[tuple[float | None, bool]] = []

    class ProbeInsideTimeoutMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            seen_inside.append((call.remaining_timeout(), call.is_cancelled()))
            return await call_next(call)

    @node(timeout=2.0)
    async def fast(x: int) -> int:
        return x + 1

    rt = Runtime(middlewares=[TimeoutMiddleware(), ProbeInsideTimeoutMW()])
    assert await rt.arun(fast, 4) == 5
    rem, cancelled = seen_inside[0]
    assert rem is not None and 0.0 < rem <= 2.0
    assert cancelled is False


class _CancelProbeMW:
    def __init__(
        self,
        layer: str,
        outer_seen: list[tuple[str, bool, bool]],
        attempt_seen: list[tuple[str, int, bool, bool]],
    ) -> None:
        self._layer = layer
        self._outer_seen = outer_seen
        self._attempt_seen = attempt_seen

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        try:
            return await call_next(call)
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.lowlevel.checkpoint()
                shielded = call.is_cancelled()
            direct = call.is_cancelled()
            if self._layer == "outer":
                self._outer_seen.append((call.spec.name, direct, shielded))
            else:
                self._attempt_seen.append(
                    (call.spec.name, call.attempt, direct, shielded)
                )


@pytest.mark.parametrize("timeout_seconds", [None, 5.0])
async def test_middlewares_observe_cancellation_across_scopes(
    timeout_seconds: float | None,
) -> None:
    outer_seen: list[tuple[str, bool, bool]] = []
    attempt_seen: list[tuple[str, int, bool, bool]] = []
    rt = Runtime(
        middlewares=default_middlewares(
            before_retry=[_CancelProbeMW("outer", outer_seen, attempt_seen)],
            per_attempt=[_CancelProbeMW("attempt", outer_seen, attempt_seen)],
        ),
    )

    @node(timeout=timeout_seconds, name="slow_target")
    async def slow_target() -> str:
        await anyio.sleep(5.0)
        return "never"

    started = asyncio.Event()

    @node(timeout=timeout_seconds, name="par_slow")
    async def par_slow() -> str:
        started.set()
        await anyio.sleep(5.0)
        return "never"

    @node
    async def par_fail() -> str:
        await started.wait()
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await rt.arun(parallel(par_slow, par_fail))
    assert ("par_slow", True, True) in outer_seen
    assert ("par_slow", 1, True, True) in attempt_seen

    outer_seen.clear()
    attempt_seen.clear()
    with anyio.move_on_after(0.02) as outer_scope:
        await rt.arun(slow_target)
    assert outer_scope.cancelled_caught is True
    assert outer_seen == [("slow_target", True, False)]
    assert attempt_seen == [("slow_target", 1, True, True)]


async def test_middlewares_observe_retry_isolation_and_live_timeout_budgets() -> None:
    outer_seen: list[tuple[str, bool, bool]] = []
    attempt_seen: list[tuple[str, int, bool, bool]] = []
    outer_budgets: list[tuple[float | None, float | None]] = []
    attempt_budgets: list[tuple[int, float | None, bool]] = []
    retry_attempts = 0

    class BudgetOuterMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            first = call.remaining_timeout()
            await anyio.sleep(0.02)
            second = call.remaining_timeout()
            outer_budgets.append((first, second))
            return await call_next(call)

    class BudgetAttemptMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            attempt_budgets.append(
                (call.attempt, call.remaining_timeout(), call.is_cancelled())
            )
            return await call_next(call)

    @node(timeout=0.03, retry=RetryPolicy(max_attempts=2, delay_seconds=0.01))
    async def timeout_then_recover() -> str:
        nonlocal retry_attempts
        retry_attempts += 1
        if retry_attempts == 1:
            await anyio.sleep(1.0)
        return "recovered"

    rt_budget = Runtime(
        middlewares=default_middlewares(
            before_retry=[
                _CancelProbeMW("outer", outer_seen, attempt_seen),
                BudgetOuterMW(),
            ],
            per_attempt=[
                _CancelProbeMW("attempt", outer_seen, attempt_seen),
                BudgetAttemptMW(),
            ],
        )
    )
    assert await rt_budget.arun(timeout_then_recover) == "recovered"
    assert retry_attempts == 2
    assert outer_seen == [("timeout_then_recover", False, False)]
    assert attempt_seen == [
        ("timeout_then_recover", 1, True, True),
        ("timeout_then_recover", 2, False, False),
    ]
    assert attempt_budgets[0][2] is False and attempt_budgets[1][2] is False
    assert outer_budgets[0][0] is not None and outer_budgets[0][1] is not None
    assert 0.0 < outer_budgets[0][1] <= outer_budgets[0][0] <= 0.03


async def test_outer_middleware_external_cancel_event_is_never_mutated() -> None:
    external_ev = threading.Event()

    class InjectExternalMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, cancel_event=external_ev))

    @node(timeout=5.0)
    async def slow_timed() -> str:
        await anyio.sleep(5.0)
        return "never"

    @node
    async def slow_untimed() -> str:
        await anyio.sleep(5.0)
        return "never"

    @node
    async def quick_ok() -> str:
        return "ok"

    rt_ext = Runtime(middlewares=default_middlewares(before_retry=[InjectExternalMW()]))
    with anyio.move_on_after(0.02) as ext_scope:
        await rt_ext.arun(slow_timed)
    assert ext_scope.cancelled_caught is True
    assert external_ev.is_set() is False

    rt_ext_bare = Runtime(middlewares=[InjectExternalMW()])
    assert await rt_ext_bare.arun(quick_ok) == "ok"
    with anyio.move_on_after(0.02) as bare_scope:
        await rt_ext_bare.arun(slow_untimed)
    assert bare_scope.cancelled_caught is True
    assert external_ev.is_set() is False

    rt_ext_tm = Runtime(middlewares=[InjectExternalMW(), TimeoutMiddleware()])
    with anyio.move_on_after(0.02) as tm_scope:
        await rt_ext_tm.arun(slow_timed)
    assert tm_scope.cancelled_caught is True
    assert external_ev.is_set() is False


@pytest.mark.parametrize("timeout_seconds", [1.0, None])
async def test_outer_middleware_local_timeout_retry_does_not_pollute_cancel_event(
    timeout_seconds: float | None,
) -> None:
    class OuterFailAfterRetryMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            try:
                with anyio.fail_after(0.02):
                    return await call_next(call)
            except TimeoutError:
                return await call_next(call)

    attempts = 0
    first_cancelled: list[tuple[bool, bool]] = []
    second_cancelled: list[bool] = []

    @node(timeout=timeout_seconds, name="retry_target")
    async def target() -> str:
        nonlocal attempts
        attempts += 1
        ctx = current_context()
        if attempts == 1:
            try:
                await anyio.sleep(5.0)
            except anyio.get_cancelled_exc_class():
                direct = ctx.node.is_cancelled()
                with anyio.CancelScope(shield=True):
                    await anyio.lowlevel.checkpoint()
                    shielded = ctx.node.is_cancelled()
                first_cancelled.append((direct, shielded))
                raise
            return "never"
        second_cancelled.append(ctx.node.is_cancelled())
        return "ok"

    rt = Runtime(
        middlewares=default_middlewares(before_retry=[OuterFailAfterRetryMW()])
    )
    assert await rt.arun(target) == "ok"
    assert attempts == 2
    assert first_cancelled == [(True, True)]
    assert second_cancelled == [False]


@pytest.mark.parametrize("timeout_seconds", [1.0, None])
async def test_outer_middleware_hedging_cancel_does_not_pollute_healthy_sibling(
    timeout_seconds: float | None,
) -> None:
    slow_started = anyio.Event()
    slow_done = anyio.Event()
    healthy_started = anyio.Event()
    slow_cancelled: list[bool] = []
    healthy_cancelled: list[bool] = []
    launch_idx = 0

    class OuterHedgeMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            results: dict[str, Any] = {}
            slow_scope: list[anyio.CancelScope] = []

            async def _run_slow() -> None:
                with anyio.CancelScope() as scope:
                    slow_scope.append(scope)
                    await call_next(call)
                slow_done.set()

            async def _run_healthy() -> None:
                await slow_started.wait()
                results["healthy"] = await call_next(call)

            async def _cancel_slow() -> None:
                await slow_started.wait()
                await healthy_started.wait()
                slow_scope[0].cancel()

            async with anyio.create_task_group() as tg:
                tg.start_soon(_run_slow)
                tg.start_soon(_run_healthy)
                tg.start_soon(_cancel_slow)
            return results["healthy"]

    @node(timeout=timeout_seconds, name="hedge_target")
    async def target() -> str:
        nonlocal launch_idx
        launch_idx += 1
        branch_id = launch_idx
        ctx = current_context()
        if branch_id == 1:
            slow_started.set()
            try:
                await anyio.sleep(5.0)
            except anyio.get_cancelled_exc_class():
                slow_cancelled.append(ctx.node.is_cancelled())
                raise
            return "slow"
        healthy_started.set()
        await slow_done.wait()
        healthy_cancelled.append(ctx.node.is_cancelled())
        return "healthy"

    rt = Runtime(middlewares=default_middlewares(before_retry=[OuterHedgeMW()]))
    assert await rt.arun(target) == "healthy"
    assert slow_cancelled == [True]
    assert healthy_cancelled == [False]


async def test_node_timeout_latches_attempt_cancel_without_polluting_outer() -> None:
    external_ev = threading.Event()
    outer_seen: list[tuple[str, bool, bool]] = []
    attempt_seen: list[tuple[str, int, bool, bool]] = []
    attempt_starts: list[tuple[int, bool]] = []
    calls = 0

    class InjectExternalMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, cancel_event=external_ev))

    class StartProbeMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            attempt_starts.append((call.attempt, call.is_cancelled()))
            return await call_next(call)

    @node(timeout=0.02, retry=RetryPolicy(max_attempts=2, delay_seconds=0.0))
    async def silent_timeout_node() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            await anyio.sleep(1.0)
        return "ok"

    rt = Runtime(
        middlewares=default_middlewares(
            before_retry=[
                _CancelProbeMW("outer", outer_seen, attempt_seen),
                InjectExternalMW(),
            ],
            per_attempt=[
                _CancelProbeMW("attempt", outer_seen, attempt_seen),
                StartProbeMW(),
            ],
        )
    )
    assert await rt.arun(silent_timeout_node) == "ok"
    assert calls == 2
    assert attempt_starts == [(1, False), (2, False)]
    assert attempt_seen == [
        ("silent_timeout_node", 1, True, True),
        ("silent_timeout_node", 2, False, False),
    ]
    assert outer_seen == [("silent_timeout_node", False, False)]
    assert external_ev.is_set() is False

    # Without RetryMiddleware, TimeoutMiddleware never mutates shared node cancel event
    shared_outer: list[tuple[str, bool, bool]] = []
    rt_no_retry = Runtime(
        middlewares=[
            _CancelProbeMW("outer", shared_outer, []),
            TimeoutMiddleware(),
        ]
    )

    @node(timeout=0.02, name="single_timed")
    async def single_timed() -> str:
        await anyio.sleep(1.0)
        return "never"

    with pytest.raises(NodeTimeoutError):
        await rt_no_retry.arun(single_timed)
    assert shared_outer == [("single_timed", False, False)]


async def test_timeout_budget_monotonic_upper_bound_and_nested_clamping() -> None:
    class OverrideTimeoutMW:
        def __init__(
            self,
            new_timeout: float | None,
            observed: list[float | None] | None = None,
        ) -> None:
            self._new_timeout = new_timeout
            self._observed = observed

        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            updated = replace(call, timeout=self._new_timeout)
            if self._observed is not None:
                self._observed.append(updated.remaining_timeout())
            return await call_next(updated)

    # 1. Inside TimeoutMiddleware, shorter timeout tightens remaining_timeout()
    short_mw_obs: list[float | None] = []
    short_node_obs: list[float | None] = []

    @node(timeout=5.0)
    async def read_budget() -> str:
        short_node_obs.append(current_context().node.remaining_timeout())
        return "ok"

    rt_shorten = Runtime(
        middlewares=[TimeoutMiddleware(), OverrideTimeoutMW(0.05, short_mw_obs)]
    )
    assert await rt_shorten.arun(read_budget) == "ok"
    assert short_mw_obs[0] is not None and 0.0 < short_mw_obs[0] <= 0.05
    assert short_node_obs[0] is not None and 0.0 < short_node_obs[0] <= 0.05

    # 2. Nested TimeoutMiddleware cannot enlarge outer deadline
    enlarge_obs: list[float | None] = []

    @node(timeout=0.03)
    async def slow_nested() -> str:
        enlarge_obs.append(current_context().node.remaining_timeout())
        await anyio.sleep(1.0)
        return "never"

    rt_nested_enlarge = Runtime(
        middlewares=[
            TimeoutMiddleware(),
            OverrideTimeoutMW(5.0, enlarge_obs),
            TimeoutMiddleware(),
        ]
    )
    start = time.monotonic()
    with pytest.raises(NodeTimeoutError) as nested_err:
        await rt_nested_enlarge.arun(slow_nested)
    elapsed = time.monotonic() - start
    assert nested_err.value.node_name == "slow_nested"
    assert elapsed < 0.5
    assert all(rem is not None and 0.0 <= rem <= 0.035 for rem in enlarge_obs)

    # 3. Nested TimeoutMiddleware CAN tighten outer deadline
    rt_nested_shrink = Runtime(
        middlewares=[
            TimeoutMiddleware(),
            OverrideTimeoutMW(0.02),
            TimeoutMiddleware(),
        ]
    )

    @node(timeout=5.0)
    async def slow_shrunk() -> str:
        await anyio.sleep(1.0)
        return "never"

    with pytest.raises(NodeTimeoutError) as shrunk_err:
        await rt_nested_shrink.arun(slow_shrunk)
    assert shrunk_err.value.node_name == "slow_shrunk"
    assert shrunk_err.value.timeout == 0.02

    # 4. Pre-TimeoutMiddleware may enlarge timeout
    @node(timeout=0.01)
    async def medium_work() -> str:
        await anyio.sleep(0.04)
        return "done"

    rt_pre_enlarge = Runtime(
        middlewares=default_middlewares(before_retry=[OverrideTimeoutMW(0.5)])
    )
    assert await rt_pre_enlarge.arun(medium_work) == "done"


class _MockExecutor:
    def __init__(
        self,
        inner: NodeExecutor,
        mocks: Mapping[Node[Any, Any] | str, Callable[..., Any]],
    ) -> None:
        self._inner = inner
        self._local = LocalExecutor()
        self._mocks = {
            (k.spec.name if isinstance(k, Node) else k): fn for k, fn in mocks.items()
        }

    @property
    def tags(self) -> frozenset[str]:
        return self._inner.tags

    async def execute(self, call: NodeCall) -> Any:
        mock_fn = self._mocks.get(call.node_path) or self._mocks.get(call.spec.name)
        if mock_fn is None:
            return await self._inner.execute(call)
        mock_spec = replace(
            call.spec, fn=mock_fn, is_async=inspect.iscoroutinefunction(mock_fn)
        )
        return await self._local.execute(replace(call, spec=mock_spec))


def _with_mocks(
    rt: Runtime,
    mocks: Mapping[Node[Any, Any] | str, Callable[..., Any]],
) -> Runtime:
    if not isinstance(rt.runner, LocalRunner):
        raise TypeError("with_mocks requires a LocalRunner-backed Runtime")
    return rt.override(
        default_executor=_MockExecutor(rt.runner.default_executor, mocks),
        executors=[_MockExecutor(ex, mocks) for ex in rt.runner.executors],
    )


class _AnswerModel(BaseModel):
    answer: str
    score: int


async def test_mock_executor_recipe_preserves_validation_retry_timeout_and_tags() -> (
    None
):
    real_sdk_calls: list[str] = []

    @node(
        tags="gpu",
        timeout=0.05,
        retry=RetryPolicy(
            max_attempts=3, delay_seconds=0.0, retry_on=(ConnectionError,)
        ),
    )
    def call_llm(prompt: str) -> _AnswerModel:
        real_sdk_calls.append(prompt)
        raise AssertionError("real SDK should never be invoked")

    @node
    def format_answer(ans: _AnswerModel) -> str:
        return f"{ans.answer}:{ans.score}"

    gpu_exec = TaggedFuncExecutor({"gpu"}, label="real-gpu")
    prod_rt = Runtime(executors=[gpu_exec], resources={"env": "test"})
    pipeline = call_llm >> format_answer

    # 1. Transient failure triggers RetryPolicy + current_context() works inside mock
    attempts: list[int] = []

    def flaky_mock(prompt: str) -> dict[str, Any]:
        ctx = current_context()
        attempts.append(ctx.node.attempt)
        if ctx.node.attempt == 1:
            raise ConnectionError("blip")
        return {"answer": f"{ctx.resource('env')}:{prompt}", "score": 99}

    rt_ok = _with_mocks(prod_rt, {call_llm: flaky_mock})
    assert await rt_ok.arun(pipeline, "hi") == "test:hi:99"
    assert attempts == [1, 2]
    assert real_sdk_calls == [] and gpu_exec.calls == []

    # 2. Invalid mock return still triggers OutputValidationError
    rt_bad = _with_mocks(prod_rt, {call_llm.name: lambda _p: {"answer": "x"}})
    with pytest.raises(OutputValidationError) as out_err:
        await rt_bad.arun(pipeline, "hi")
    assert out_err.value.node_name == "call_llm"

    # 3. Slow mock still triggers NodeTimeoutError
    async def slow_mock(_p: str) -> dict[str, Any]:
        await anyio.sleep(0.5)
        return {"answer": "late", "score": 1}

    rt_slow = _with_mocks(prod_rt, {"/s0/@call_llm": slow_mock})
    with pytest.raises(NodeTimeoutError) as to_err:
        await rt_slow.arun(pipeline, "hi")
    assert to_err.value.node_name == "call_llm"
    assert real_sdk_calls == [] and gpu_exec.calls == []


async def test_wildcard_tag_routing_priority_and_untagged_default() -> None:
    any_tagged = TaggedFuncExecutor({"*"}, label="any")
    remote_any = TaggedFuncExecutor({"remote", "*"}, label="remote-any")
    remote_gpu_any = TaggedFuncExecutor({"remote", "gpu", "*"}, label="remote-gpu-any")
    exact_remote = TaggedFuncExecutor({"remote", "cpu"}, label="exact-remote-cpu")
    default_exec = TaggedFuncExecutor(set(), label="default")

    @node
    def untagged(x: int) -> int:
        return x + 1

    @node(tags={"remote", "cpu"})
    def exact_node(x: int) -> int:
        return x + 1

    @node(tags={"remote", "gpu", "region:us"})
    def deep_wild(x: int) -> int:
        return x + 1

    @node(tags={"remote", "region:eu"})
    def mid_wild(x: int) -> int:
        return x + 1

    @node(tags={"other"})
    def catch_all(x: int) -> int:
        return x + 1

    rt = Runtime(
        default_executor=default_exec,
        executors=[any_tagged, remote_any, remote_gpu_any, exact_remote],
        strict_tags=True,
    )
    assert (
        await rt.arun(untagged >> exact_node >> deep_wild >> mid_wild >> catch_all, 0)
        == 5
    )
    assert [c.spec.name for c in default_exec.calls] == ["untagged"]
    assert [c.spec.name for c in exact_remote.calls] == ["exact_node"]
    assert [c.spec.name for c in remote_gpu_any.calls] == ["deep_wild"]
    assert [c.spec.name for c in remote_any.calls] == ["mid_wild"]
    assert [c.spec.name for c in any_tagged.calls] == ["catch_all"]


async def test_remote_worker_run_node_callable_and_sync_state_bridge() -> None:
    from streamlet import RunState

    store = MemoryStore()
    state = RunState(store, "remote-r1")

    @node
    def sync_worker_node(x: int) -> int:
        ctx = current_context()
        ctx.state.set_sync("v", x * 3)
        return int(ctx.state.get_sync("v")) + 1

    @node
    async def async_worker_node(x: int) -> int:
        ctx = current_context()
        await ctx.state.set("a", x * 4)
        return int(await ctx.state.get("a"))

    @node
    async def bad_sync_on_loop() -> Any:
        return current_context().state.get_sync("v")

    sync_call = NodeCall(
        "remote-r1",
        "f",
        "/@sync_worker_node",
        sync_worker_node.spec,
        args=(5,),
        state=state,
    )
    async_call = NodeCall(
        "remote-r1",
        "f",
        "/@async_worker_node",
        async_worker_node.spec,
        args=(5,),
        state=state,
    )
    bad_call = NodeCall(
        "remote-r1", "f", "/@bad_sync_on_loop", bad_sync_on_loop.spec, state=state
    )

    # 1. Async remote worker calling run_node_callable() on sync & async nodes
    assert await run_node_callable(sync_call) == 16
    assert await run_node_callable(async_call) == 20

    # 2. Standalone sync worker thread calling run_node_callable_sync + *_sync()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(run_node_callable_sync, sync_call).result() == 16

    # 3. Async event-loop thread calling ctx.state.*_sync() raises RuntimeError
    with pytest.raises(RuntimeError, match="event-loop thread"):
        await run_node_callable(bad_call)

    # 4. resolve_node_ref exported from streamlet.executors
    assert (
        resolve_node_ref("tests._worker_fixtures", "double_value") is wf.double_value.fn
    )
