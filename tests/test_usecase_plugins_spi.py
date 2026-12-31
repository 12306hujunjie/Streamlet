"""Plugin & SPI usecase tests: NodeExecutor, Middleware, and fixed kernel pipeline."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import anyio
import anyio.lowlevel
import pytest
from pydantic import BaseModel

from streamlet import (
    ErrorRecord,
    FlowDefinitionError,
    Node,
    RetryPolicy,
    Runtime,
    current_context,
    node,
    parallel,
)
from streamlet.context import NodeCall, RunState
from streamlet.events import FlowEvent
from streamlet.exceptions import (
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
    RetryExhaustedError,
)
from streamlet.executors import LocalExecutor, NodeExecutor, run_node_callable
from streamlet.plugins import CheckpointMiddleware, NextCall
from streamlet.storage import MemoryStore
from tests.conftest import TaggedFuncExecutor


def test_custom_executor_first_match_tag_routing_and_strict_tags() -> None:
    first_wide = TaggedFuncExecutor({"gpu", "cuda12", "h100"}, label="wide")
    second_exact = TaggedFuncExecutor({"gpu", "cuda12"}, label="exact")

    @node(tags={"gpu", "cuda12"})
    def gpu_step(x: int) -> int:
        return x + 1

    @node(tags={"tpu"})
    def tpu_step(x: int) -> int:
        return x + 2

    @node
    def plain_step(x: int) -> int:
        return x + 3

    # First matching executor in Runtime(executors=...) wins
    rt = Runtime(executors=[first_wide, second_exact], strict_tags=True)
    assert rt.run(plain_step >> gpu_step, 1) == 5
    assert len(first_wide.calls) == 1 and len(second_exact.calls) == 0

    with pytest.raises(FlowDefinitionError, match="No executor covers tags"):
        rt.run(tpu_step, 1)
    assert rt.override(strict_tags=False).run(tpu_step, 1) == 3

    # strict_tags error penetrates fallback and is never retried
    fb_called = False

    @node(tags={"tpu"}, retry=3, fallback=lambda: "fb")
    def strict_tpu(x: int) -> int:
        nonlocal fb_called
        fb_called = True
        return x

    with pytest.raises(FlowDefinitionError, match="No executor covers tags"):
        rt.run(strict_tpu, 1)
    assert fb_called is False


async def test_middleware_onion_order_inside_fallback_outside_retry() -> None:
    trace: list[str] = []

    def _trace_mw(label: str) -> Any:
        async def _mw(call: NodeCall, call_next: NextCall) -> Any:
            trace.append(f"in:{label}:{call.attempt}")
            try:
                res = await call_next(call)
            except Exception as exc:
                trace.append(f"err:{label}:{type(exc).__name__}")
                raise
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

    rt = Runtime(middlewares=[_trace_mw("outer"), _trace_mw("inner")])
    assert await rt.arun(flaky) == "ok"
    assert calls == 2
    assert trace == [
        "in:outer:1",
        "in:inner:1",
        "out:inner:1",
        "out:outer:1",
    ]

    # On failure with fallback, user middlewares see the error; fallback is outside
    trace.clear()

    @node(fallback=lambda err: f"fb:{err.message}")
    def always_bad() -> str:
        raise ValueError("boom")

    assert await rt.arun(always_bad) == "fb:boom"
    assert trace == [
        "in:outer:1",
        "in:inner:1",
        "err:inner:ValueError",
        "err:outer:ValueError",
    ]


async def test_middleware_contextvars_events_and_run_node_callable() -> None:
    span_var: contextvars.ContextVar[str] = contextvars.ContextVar("span", default="")
    seen_spans: list[str] = []
    seen_events: list[FlowEvent] = []

    class CaptureSink:
        async def emit(self, event: FlowEvent) -> None:
            seen_events.append(event)

    class SpanMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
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

    rt = Runtime(middlewares=[SpanMW()], events=[CaptureSink()])
    assert await rt.arun(ok_step, 5) == 6
    with pytest.raises(RuntimeError, match="node-err"):
        await rt.arun(fail_step, 1)
    with pytest.raises(ValueError, match="sibling-boom"):
        await rt.arun(parallel(slow_sibling, fast_fail))

    assert seen_spans == ["span:/@ok_step"]
    kinds = {ev.kind for ev in seen_events}
    assert {"node.started", "node.succeeded", "node.failed", "node.cancelled"} <= kinds

    @node
    async def async_step(x: int) -> int:
        rem = current_context().remaining_timeout()
        assert rem is not None and rem > 0.0
        return x + 1

    @node
    def sync_ctx_node(x: int) -> tuple[int, float | None, bool]:
        ctx = current_context()
        return x + 1, ctx.remaining_timeout(), ctx.is_cancelled()

    state = RunState(MemoryStore(), "r")
    with anyio.fail_after(5.0):
        call_async = NodeCall("r", "f", "/@a", async_step.spec, state, args=(2,))
        assert await run_node_callable(call_async) == 3
    sync_call = NodeCall("r", "f", "/@s", sync_ctx_node.spec, state, args=(4,))
    assert await run_node_callable(sync_call) == (5, None, False)


async def test_custom_executor_anyio_deadline_and_swallowing_executor() -> None:
    seen_deadlines: list[float] = []

    class DeadlineAwareExecutor:
        tags = frozenset({"remote"})

        async def execute(self, call: NodeCall) -> Any:
            seen_deadlines.append(anyio.current_effective_deadline())
            return await run_node_callable(call)

    @node(tags="remote", timeout=0.5)
    async def fast_remote(x: int) -> int:
        return x * 2

    assert await Runtime(executors=[DeadlineAwareExecutor()]).arun(fast_remote, 3) == 6
    assert seen_deadlines and seen_deadlines[0] < float("inf")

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


async def test_fixed_pipeline_matrix_p2_interactions() -> None:
    """Ported P2 matrix: Fallback -> user MW -> Retry -> Timeout -> Validation."""
    events: list[FlowEvent] = []

    class Sink:
        async def emit(self, ev: FlowEvent) -> None:
            events.append(ev)

    store = MemoryStore()
    rt = Runtime(
        store=store,
        middlewares=[CheckpointMiddleware()],
        events=[Sink()],
    )
    calls: list[int] = []

    @node(fallback=lambda: "degraded")
    async def always_fails() -> str:
        calls.append(1)
        raise ValueError("down")

    # Checkpoint never caches fallback values
    assert await rt.arun_with(always_fails, run_id="p2-fb") == "degraded"
    assert await rt.arun_with(always_fails, run_id="p2-fb") == "degraded"
    assert len(calls) == 2 and not await store.list_items("checkpoint:p2-fb")

    # InputValidationError never retried, triggers fallback with attempts=1
    fb_errs: list[ErrorRecord] = []

    @node(
        retry=RetryPolicy(max_attempts=3, delay=0.0),
        fallback=lambda e: fb_errs.append(e) or -1,
    )
    def typed(x: int) -> int:
        return x

    assert await rt.arun(typed, "bad") == -1
    assert fb_errs[-1].attempts == 1
    assert isinstance(fb_errs[-1].exception, InputValidationError)

    # Timeout retried -> RetryExhaustedError -> fallback + full event sequence
    events.clear()
    to_errs: list[ErrorRecord] = []

    @node(
        timeout=0.02,
        retry=RetryPolicy(max_attempts=2, delay=0.0),
        fallback=lambda e: to_errs.append(e) or "late",
    )
    async def slow() -> str:
        await anyio.sleep(1.0)
        return "never"

    assert await rt.arun(slow) == "late"
    assert isinstance(to_errs[-1].exception, RetryExhaustedError)
    assert to_errs[-1].attempts == 2
    node_kinds = [(e.kind, e.attempt) for e in events if e.kind.startswith("node.")]
    assert node_kinds == [
        ("node.started", 1),
        ("node.retrying", 1),
        ("node.fallback", 2),
        ("node.succeeded", 2),
    ]
    assert events[-2].detail.get("fallback_used") is True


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
    return rt.override(
        default_executor=_MockExecutor(rt.default_executor, mocks),
        executors=[_MockExecutor(ex, mocks) for ex in rt.executors],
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
        attempts.append(ctx.attempt)
        if ctx.attempt == 1:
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


async def test_native_deadline_narrowing_in_user_middleware() -> None:
    observed: list[float | None] = []

    class ShortenDeadlineMW:
        def __init__(self, cap: float) -> None:
            self._cap = cap

        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            with anyio.fail_after(self._cap):
                return await call_next(call)

    @node(timeout=5.0)
    async def read_rem() -> str:
        observed.append(current_context().remaining_timeout())
        return "ok"

    assert await Runtime(middlewares=[ShortenDeadlineMW(0.08)]).arun(read_rem) == "ok"
    assert observed[0] is not None and 0.0 < observed[0] <= 0.08

    @node(timeout=5.0)
    async def slow_under_cap() -> str:
        await anyio.sleep(1.0)
        return "never"

    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        await Runtime(middlewares=[ShortenDeadlineMW(0.03)]).arun(slow_under_cap)
    assert time.monotonic() - t0 < 0.3
