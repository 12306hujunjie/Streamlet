"""Tests for Runtime, built-in plugins, tag routing, timeouts, retries, and Mermaid."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import replace
from typing import Any

import pytest

from streamlet import (
    RetryPolicy,
    Runtime,
    WiringError,
    current_flow,
    loop,
    named,
    node,
    par,
    safe,
)
from streamlet.dsl import ext
from streamlet.exceptions import FlowTimeoutError, NodeTimeoutError, RetryExhaustedError
from streamlet.mermaid import MermaidCompiler, render_mermaid
from streamlet.plugins import (
    InterpreterRunner,
    LocalExecutor,
    LoggingPlugin,
    RetryMiddleware,
    TimeoutMiddleware,
)
from streamlet.runner import _await_with_timeout_py310
from streamlet.runtime import current_runtime
from streamlet.spi import (
    Event,
    FlowFinished,
    FlowStarted,
    FlowStatus,
    NextCall,
    NodeCall,
    NodeFinished,
    NodeRetrying,
    NodeStatus,
    RuntimeBuilder,
    run_node_callable,
    run_node_callable_sync,
)
from tests.conftest import RecordingObserver, TaggedFuncExecutor


def test_runtime_immutability_with_context_and_reentry_guard() -> None:
    @node
    def read_res(x: int) -> int:
        return x + current_flow().resource("k")

    rt1 = Runtime(resources={"k": 1}, concurrency=2)
    rt2 = rt1.with_(resources={"k": 10}, strict_tags=True)
    assert rt1.resources["k"] == 1 and rt2.resources["k"] == 10
    assert rt1.concurrency == 2 and rt2.strict_tags is True
    assert rt1.default_executor is not None
    assert rt1.plugins == () and rt1.extensions == {} and rt1.executors == ()

    with pytest.raises(AttributeError):
        rt1.foo = 1  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        del rt1._cfg  # type: ignore[attr-defined]

    with rt2:
        assert current_runtime() is rt2
        assert read_res.run(5) == 15

    # Bounded runtime re-entry guard
    @node
    def reenter(x: int) -> int:
        return rt1.run(read_res, x)

    with pytest.raises(WiringError, match="Cannot re-enter bounded Runtime"):
        rt1.run(reenter, 1)

    # Validation errors on Runtime
    with pytest.raises(TypeError):
        Runtime(runner="not-a-runner")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 1 tag"):
        Runtime(executors=[LocalExecutor()])
    with pytest.raises(WiringError, match="Expected Flow"):
        rt1.run(123)  # type: ignore[arg-type]
    with pytest.raises(LookupError):
        current_flow()


async def test_runtime_sync_inside_running_loop_raises() -> None:
    @node
    def ok() -> int:
        return 1

    with pytest.raises(RuntimeError, match="running event loop"):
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


def test_middleware_stages_and_duplicate_guards() -> None:
    trace: list[str] = []

    class TraceMW:
        def __init__(self, label: str) -> None:
            self.label = label

        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            trace.append(f"in:{self.label}:{call.attempt}")
            res = await call_next(call)
            trace.append(f"out:{self.label}:{call.attempt}")
            return res

    class StagePlugin:
        def configure(self, builder: RuntimeBuilder) -> None:
            builder.add_middleware(TraceMW("outer_p"), stage="outer")
            builder.add_middleware(TraceMW("attempt_p"), stage="attempt")
            builder.add_resource("r", 1)

    calls = 0

    @node(retry=RetryPolicy(max_attempts=2, backoff_s=0.0))
    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("once")
        return "ok"

    rt = Runtime(middlewares=[TraceMW("outer_u")], plugins=[StagePlugin()])
    assert rt.run(flaky) == "ok"
    assert trace == [
        "in:outer_u:1",
        "in:outer_p:1",
        "in:attempt_p:1",
        "in:attempt_p:2",
        "out:attempt_p:2",
        "out:outer_p:1",
        "out:outer_u:1",
    ]

    # Duplicate default middleware guards (RetryMiddleware & TimeoutMiddleware)
    with pytest.raises(ValueError, match="RetryMiddleware"):
        Runtime(middlewares=[RetryMiddleware()], use_defaults=True)
    with pytest.raises(ValueError, match="TimeoutMiddleware"):
        Runtime(middlewares=[TimeoutMiddleware()], use_defaults=True)

    # Invalid stage rejected
    class BadStagePlugin:
        def configure(self, builder: RuntimeBuilder) -> None:
            builder.add_middleware(TraceMW("x"), stage="bad")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Invalid middleware stage"):
        Runtime(plugins=[BadStagePlugin()])


async def test_retry_reclamp_preserves_outer_timeout_and_attempt_count(
    recorder: RecordingObserver,
) -> None:
    seen_timeouts: list[float | None] = []
    attempts = 0

    class CapTimeoutMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, timeout_s=0.2))

    class InspectPlugin:
        def configure(self, builder: RuntimeBuilder) -> None:
            async def _inspect(call: NodeCall, call_next: NextCall) -> Any:
                seen_timeouts.append(call.timeout_s)
                return await call_next(call)

            builder.add_middleware(_inspect, stage="attempt")

    @node(timeout=10.0, retry=RetryPolicy(max_attempts=3, backoff_s=0.0))
    def fail_twice() -> int:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("retry")
        return 77

    rt = Runtime(
        middlewares=[CapTimeoutMW()],
        plugins=[InspectPlugin()],
        observers=[recorder],
    )
    assert await rt.aexecute(fail_twice, flow_timeout=5.0) == 77
    assert len(seen_timeouts) == 3
    assert all(t is not None and t <= 0.2 for t in seen_timeouts)

    finished = [e for e in recorder.events if isinstance(e, NodeFinished)]
    retrying = [e for e in recorder.events if isinstance(e, NodeRetrying)]
    assert len(retrying) == 2
    assert finished[-1].attempt == 3 and finished[-1].status is NodeStatus.COMPLETED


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

    with pytest.raises(FlowTimeoutError):
        await Runtime().aexecute(long_backoff, flow_timeout=0.05)


async def test_flow_timeout_sets_cancel_event_without_defaults() -> None:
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
        await Runtime(use_defaults=False).aexecute(blocking_sync, flow_timeout=0.05)
    assert cancelled_seen.wait(timeout=1.0)


async def test_py310_timeout_helper_success_and_expiry() -> None:
    async def _fast() -> int:
        return 42

    async def _slow() -> int:
        await asyncio.sleep(1.0)
        return 0

    assert (
        await _await_with_timeout_py310(_fast(), 1.0, lambda: TimeoutError("x")) == 42
    )
    with pytest.raises(NodeTimeoutError):
        await _await_with_timeout_py310(_slow(), 0.02, lambda: NodeTimeoutError("to"))


def test_runtime_with_explicit_none_clears_plugin_slots_and_exposes_resolver() -> None:
    class DummyRunner:
        async def arun(self, compiled: Any, *args: Any, **kwargs: Any) -> Any:
            return "plugin-runner"

    class DummyResolver:
        async def resolve(self, value: Any) -> Any:
            return value

    plugin_exec = LocalExecutor()
    plugin_resolver = DummyResolver()

    class InjectAllPlugin:
        def configure(self, builder: RuntimeBuilder) -> None:
            builder.set_default_executor(plugin_exec)
            builder.set_resolver(plugin_resolver)

    class InjectRunnerPlugin:
        def configure(self, builder: RuntimeBuilder) -> None:
            builder.set_runner(DummyRunner())

    @node
    def identity(x: int) -> int:
        return x

    rt_tier2 = Runtime(plugins=[InjectAllPlugin()])
    assert rt_tier2.default_executor is plugin_exec
    assert rt_tier2.resolver is plugin_resolver

    cleared_tier2 = rt_tier2.with_(default_executor=None, resolver=None)
    assert cleared_tier2.default_executor is not plugin_exec
    assert isinstance(cleared_tier2.default_executor, LocalExecutor)
    assert cleared_tier2.resolver is None

    rt_runner = Runtime(plugins=[InjectRunnerPlugin()])
    assert rt_runner.run(identity, 7) == "plugin-runner"
    assert rt_runner.resolver is None

    cleared_runner = rt_runner.with_(runner=None)
    assert isinstance(cleared_runner.runner, InterpreterRunner)
    assert cleared_runner.run(identity, 7) == 7


async def test_observer_isolation_logging_plugin_and_run_helpers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    events: list[Event] = []

    async def async_obs(ev: Event) -> None:
        events.append(ev)

    def broken_obs(_ev: Event) -> None:
        raise RuntimeError("observer bug")

    @node
    def step(x: int) -> int:
        return x + 1

    rt = Runtime(
        observers=[broken_obs, async_obs],
        plugins=[LoggingPlugin(logger_name="streamlet.test", level=logging.INFO)],
    )
    with (
        caplog.at_level(logging.INFO, logger="streamlet.test"),
        pytest.warns(RuntimeWarning, match="observer bug"),
    ):
        assert await rt.arun(step, 5) == 6
    assert any(isinstance(e, FlowStarted) for e in events)
    assert any(
        isinstance(e, FlowFinished) and e.status is FlowStatus.COMPLETED for e in events
    )
    assert "Flow started:" in caplog.text and "Node finished:" in caplog.text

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
        InterpreterRunner(default_executor=LocalExecutor(), concurrency=0)
