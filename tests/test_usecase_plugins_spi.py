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
    RunState,
    Runtime,
    current_context,
    node,
    parallel,
)
from streamlet.events import LoggingEventSink
from streamlet.exceptions import (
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
from streamlet.nodes import structure_hash
from streamlet.plugins import (
    FallbackMiddleware,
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

    def _trace_mw(label: str) -> Any:
        async def _mw(call: NodeCall, call_next: NextCall) -> Any:
            trace.append(f"in:{label}:{call.attempt}")
            res = await call_next(call)
            trace.append(f"out:{label}:{call.attempt}")
            return res

        return _mw

    calls = 0

    @node(retry=RetryPolicy(max_attempts=2, delay=0.0))
    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("once")
        return "ok"

    rt = Runtime(
        middlewares=default_middlewares(
            outer=[_trace_mw("outermost")],
            before_retry=[_trace_mw("before_retry")],
            per_attempt=[_trace_mw("attempt")],
        )
    )
    assert await rt.arun(flaky) == "ok"
    assert trace == [
        "in:outermost:1",
        "in:before_retry:1",
        "in:attempt:1",
        "in:attempt:2",
        "out:attempt:2",
        "out:before_retry:1",
        "out:outermost:1",
    ]
    calls = 0
    with pytest.raises(RuntimeError, match="once"):
        await Runtime(middlewares=()).arun(flaky)

    attempt_events: list[str] = []

    async def observe_attempt(call: NodeCall, call_next: NextCall) -> Any:
        try:
            res = await call_next(call)
        except Exception as exc:
            attempt_events.append(f"err:{call.attempt}:{type(exc).__name__}")
            raise
        attempt_events.append(f"ok:{call.attempt}")
        return res

    out_tries = 0

    @node(
        retry=RetryPolicy(max_attempts=3, delay=0.0, retry_on=(OutputValidationError,))
    )
    def heal_output(x: int) -> int:
        nonlocal out_tries
        out_tries += 1
        return "bad-int" if out_tries == 1 else x * 2  # type: ignore[return-value]

    obs_rt = Runtime(
        middlewares=default_middlewares(per_attempt=[observe_attempt]),
        events=[LoggingEventSink(logger_name="streamlet.plugins_test")],
    )
    with caplog.at_level(logging.INFO, logger="streamlet.plugins_test"):
        assert await obs_rt.arun(heal_output, "5") == 10
    assert attempt_events == ["err:1:OutputValidationError", "ok:2"]
    assert (
        "OutputValidationError" in caplog.text and "event=node.succeeded" in caplog.text
    )
    attempt_events.clear()
    with pytest.raises(InputValidationError):
        await obs_rt.arun(heal_output, "not-an-int")
    assert attempt_events == ["err:1:InputValidationError"]


async def test_logging_middleware_lifecycle_contextvars_and_callable_helpers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    span_var: contextvars.ContextVar[str] = contextvars.ContextVar("span", default="")
    seen_spans: list[str] = []
    seen_remaining_timeouts: list[Any] = []
    log_sink = LoggingEventSink(
        logger_name="streamlet.plugins_life", level=logging.INFO
    )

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
        middlewares=default_middlewares(before_retry=[SpanAndTimeoutMW()]),
        events=[log_sink],
    )
    with caplog.at_level(logging.INFO, logger="streamlet.plugins_life"):
        assert await rt_log.arun(ok_step, 5) == 6
        with pytest.raises(RuntimeError, match="node-err"):
            await rt_log.arun(fail_step, 1)
        with pytest.raises(ValueError, match="sibling-boom"):
            await rt_log.arun(parallel(slow_sibling, fast_fail))

    assert seen_spans == ["span:/@ok_step"]
    assert isinstance(seen_remaining_timeouts[0], float)
    assert 0.0 < seen_remaining_timeouts[0] <= 5.0
    for marker in (
        "event=node.started",
        "event=node.succeeded",
        "event=node.failed",
        "event=node.cancelled",
    ):
        assert marker in caplog.text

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


async def test_custom_executor_native_cancel_event_wait_and_swallowing_executor() -> (
    None
):
    thread_woke = threading.Event()
    external_cancel = threading.Event()

    class BlockingCustomExecutor:
        tags = frozenset({"custom"})

        async def execute(self, call: NodeCall) -> Any:
            def _block() -> str:
                assert call.cancel_event is not None
                assert call.cancel_event.wait(timeout=0.005) is False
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
        middlewares=default_middlewares(before_retry=[InjectExtCancelMW()]),
    )
    with pytest.raises(NodeTimeoutError):
        await rt_custom.arun(custom_blocking)
    assert thread_woke.wait(timeout=1.0)
    assert external_cancel.is_set() is False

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

    with pytest.raises(NodeTimeoutError):
        await Runtime(executors=[SwallowingExecutor()]).arun(swallow_timed)
    with anyio.move_on_after(0.02) as outer_swallow:
        await Runtime(executors=[SwallowingExecutor(hold_s=0.04)]).arun(swallow_timed)
    assert outer_swallow.cancelled_caught is True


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
            flow: Flow[Any],
            args: tuple[Any, ...] = (),
            kwargs: Mapping[str, Any] = EMPTY_MAPPING,
            **opts: Any,
        ) -> Any:
            self.runs += 1
            seen_wrapper_opts.append((opts.get("run_id"), opts.get("flow_name")))
            flow_events.append(f"start:{structure_hash(flow)[:8]}")
            try:
                res = await self._inner.arun(flow, args, kwargs, **opts)
            except BaseException as exc:
                flow_events.append(f"end:{type(exc).__name__}")
                raise
            flow_events.append("end:ok")
            return res

    offset = 100

    @node
    def add_offset(x: int) -> int:
        ctx = current_context()
        seen_node_ctx.append((ctx.run_id, ctx.name))
        return x + offset

    @node
    def inc(x: int) -> int:
        ctx = current_context()
        seen_node_ctx.append((ctx.run_id, ctx.name))
        return x + 1

    inner_lr = LocalRunner(concurrency=2, middlewares=default_middlewares())
    wrapped = TracingFlowRunner(inner_lr)
    rt = Runtime.from_runner(wrapped)
    assert rt.store is None

    assert await rt.arun(add_offset, "5") == 105
    assert wrapped.runs == 1
    assert flow_events[0].startswith("start:") and flow_events[1] == "end:ok"
    wrap_run_id, wrap_flow_name = seen_wrapper_opts[-1]
    assert isinstance(wrap_run_id, str) and len(wrap_run_id) > 0
    assert wrap_flow_name == "add_offset"
    assert seen_node_ctx[-1] == (wrap_run_id, wrap_flow_name)

    assert await rt.arun(add_offset.with_name("custom_name"), 1) == 101
    assert seen_wrapper_opts[-1][1] == "custom_name"
    assert await rt.arun(add_offset >> inc, 1) == 102
    assert seen_wrapper_opts[-1][1] == "flow"

    direct_runner = LocalRunner()
    assert (
        await direct_runner.arun(add_offset, args=(5,), kwargs=None, metadata=None)
        == 105
    )

    with pytest.raises(
        FlowDefinitionError, match="Cannot override LocalRunner options"
    ):
        rt.override(concurrency=2)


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
    assert nested_err.value.node_name == "slow_nested"
    assert (time.monotonic() - start) < 0.5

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
    assert shrunk_err.value.timeout == 0.02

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
        is_async = inspect.iscoroutinefunction(mock_fn) or (
            not inspect.isroutine(mock_fn)
            and not isinstance(mock_fn, type)
            and inspect.iscoroutinefunction(type(mock_fn).__call__)
        )
        mock_spec = replace(call.spec, fn=mock_fn, is_async=is_async)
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
        retry=RetryPolicy(max_attempts=3, delay=0.0, retry_on=(ConnectionError,)),
    )
    def call_llm(prompt: str) -> _AnswerModel:
        real_sdk_calls.append(prompt)
        raise AssertionError("real SDK should never be invoked")

    @node
    def format_answer(ans: _AnswerModel) -> str:
        return f"{ans.answer}:{ans.score}"

    gpu_exec = TaggedFuncExecutor({"gpu"}, label="real-gpu")
    prod_rt = Runtime(executors=[gpu_exec])
    pipeline = call_llm >> format_answer

    attempts: list[int] = []

    def flaky_mock(prompt: str) -> dict[str, Any]:
        ctx = current_context()
        attempts.append(ctx.node.attempt)
        if ctx.node.attempt == 1:
            raise ConnectionError("blip")
        return {"answer": f"test:{prompt}", "score": 99}

    rt_ok = _with_mocks(prod_rt, {call_llm: flaky_mock})
    assert await rt_ok.arun(pipeline, "hi") == "test:hi:99"
    assert attempts == [1, 2]
    assert real_sdk_calls == [] and gpu_exec.calls == []

    rt_bad = _with_mocks(prod_rt, {call_llm.name: lambda _p: {"answer": "x"}})
    with pytest.raises(OutputValidationError) as out_err:
        await rt_bad.arun(pipeline, "hi")
    assert out_err.value.node_name == "call_llm"

    async def slow_mock(_p: str) -> dict[str, Any]:
        await anyio.sleep(0.5)
        return {"answer": "late", "score": 1}

    rt_slow = _with_mocks(prod_rt, {"/s0/@call_llm": slow_mock})
    with pytest.raises(NodeTimeoutError) as to_err:
        await rt_slow.arun(pipeline, "hi")
    assert to_err.value.node_name == "call_llm"

    class AsyncCallableMock:
        async def __call__(self, prompt: str) -> dict[str, Any]:
            await anyio.lowlevel.checkpoint()
            return {"answer": f"obj:{prompt}", "score": 7}

    rt_async_obj = _with_mocks(prod_rt, {call_llm: AsyncCallableMock()})
    assert await rt_async_obj.arun(pipeline, "hi") == "obj:hi:7"


async def test_wildcard_tag_routing_and_remote_worker_primitives() -> None:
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

    store = MemoryStore()
    state = RunState(store, "remote-r1")

    @node
    def sync_worker_node(x: int) -> int:
        ctx = current_context()
        ctx.state.set_sync("v", x * 3)
        return int(ctx.state.get_sync("v")) + 1

    sync_call = NodeCall(
        "remote-r1",
        "f",
        "/@sync_worker_node",
        sync_worker_node.spec,
        args=(5,),
        state=state,
    )
    assert await run_node_callable(sync_call) == 16
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(run_node_callable_sync, sync_call).result() == 16
    assert (
        resolve_node_ref("tests._worker_fixtures", "double_value") is wf.double_value.fn
    )
