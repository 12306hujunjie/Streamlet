"""Plugin & SPI usecase tests: Executors, Middlewares, Extensions, and FlowRunners."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import copy
import gc
import inspect
import logging
import multiprocessing
import pickle
import sys
import threading
import time
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import anyio
import anyio.lowlevel
import pytest
from pydantic import BaseModel

import streamlet
from streamlet import (
    ErrorRecord,
    Flow,
    FlowDefinitionError,
    Node,
    RetryPolicy,
    Runtime,
    alias,
    current_context,
    each,
    loop,
    node,
    parallel,
    plugins,
    safe,
)
from streamlet.compiler import CompiledFlow, to_static_path
from streamlet.exceptions import (
    FlowControlSignal,
    FlowTimeoutError,
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
    RetryExhaustedError,
    RoutingError,
)
from streamlet.flow import custom_step
from streamlet.plugins import (
    ExtensionContext,
    NextCall,
    NodeCall,
    NodeExecutor,
    dumps,
    loads,
    run_node_callable,
    run_node_callable_sync,
)
from streamlet.runner import (
    LocalExecutor,
    LocalRunner,
    LoggingMiddleware,
    RetryMiddleware,
    TimeoutMiddleware,
    default_middlewares,
)
from streamlet.steps import EMPTY_MAPPING, format_step_path, parse_step_path
from streamlet.validation import PydanticValidationMiddleware
from tests import _worker_fixtures as wf
from tests.conftest import ItemModel, TaggedFuncExecutor


async def _race_handler(ctx: ExtensionContext) -> Any:
    winner: list[Any] = []

    async def _run_child(idx: int, tg: anyio.abc.TaskGroup) -> None:
        res = await ctx.eval_child(idx)
        if not winner:
            winner.append(res)
            tg.cancel_scope.cancel()

    async with anyio.create_task_group() as tg:
        for idx in range(len(ctx.step.children)):
            tg.start_soon(_run_child, idx, tg)
    return winner[0]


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
            seen_paths.append(call.step_path)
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
        RetryMiddleware,
        PydanticValidationMiddleware,
        TimeoutMiddleware,
    ]
    assert [type(m) for m in default_middlewares(validate=False)] == [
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
    seen_flow_timeouts: list[Any] = []
    log_mw = LoggingMiddleware(logger_name="streamlet.plugins_life", level=logging.INFO)

    class SpanAndTimeoutMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            seen_flow_timeouts.append(call.remaining_timeout())
            token = span_var.set(f"span:{call.step_path}")
            try:
                return await call_next(call)
            finally:
                span_var.reset(token)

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
        assert await rt_log.arun_with(ok_step, args=(5,), flow_timeout=5) == 6
        with pytest.raises(RuntimeError, match="node-err"):
            await rt_log.arun(fail_step, 1)
        with pytest.raises(FlowControlSignal, match="pause"):
            await rt_log.arun(suspend_step, 1)
        with pytest.raises(ValueError, match="sibling-boom"):
            await rt_log.arun(parallel(slow_sibling, fast_fail))

    assert seen_spans == ["span:/@ok_step"]
    assert isinstance(seen_flow_timeouts[0], float)
    assert 0.0 < seen_flow_timeouts[0] <= 5.0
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

    call_async = NodeCall(
        "r", "f", "/@a", async_step.spec, args=(2,), timeout_seconds=5.0
    )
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

    @node(tags="swallow")
    async def swallow_plain() -> str:
        return "unused"

    rt_swallow = Runtime(executors=[SwallowingExecutor()])
    with pytest.raises(NodeTimeoutError):
        await rt_swallow.arun(swallow_timed)
    with pytest.raises(FlowTimeoutError):
        await rt_swallow.arun_with(swallow_plain, flow_timeout=0.01)

    rt_swallow_hold = Runtime(executors=[SwallowingExecutor(hold_s=0.04)])
    with anyio.move_on_after(0.02) as outer_swallow:
        await rt_swallow_hold.arun(swallow_timed)
    assert outer_swallow.cancelled_caught is True

    with anyio.move_on_after(0.02) as outer_swallow_flow:
        await rt_swallow_hold.arun_with(swallow_plain, flow_timeout=0.01)
    assert outer_swallow_flow.cancelled_caught is True


async def test_extension_hitl_control_signal_digests_and_no_pipe_singleton() -> None:
    assert "NO_PIPE" in plugins.__all__
    assert "NO_PIPE" not in streamlet.__all__
    assert repr(plugins.NO_PIPE) == "NO_PIPE"
    for clone in (
        copy.copy,
        copy.deepcopy,
        lambda o: pickle.loads(pickle.dumps(o)),
        lambda o: loads(dumps(o)),
    ):
        assert clone(plugins.NO_PIPE) is plugins.NO_PIPE

    seen_ext: dict[str, Any] = {}
    seen_call_digests: list[str] = []

    async def wait_handler(ctx: ExtensionContext) -> Any:
        seen_ext["digest"] = ctx.structure_hash
        seen_ext["remaining"] = ctx.remaining_timeout()
        assert not hasattr(ctx, "flow_deadline_mono")
        raise FlowControlSignal(f"wait:{ctx.step.name}", step_path=ctx.step_path)

    class CaptureDigestMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            seen_call_digests.append(call.structure_hash)
            return await call_next(call)

    @node
    def prep(x: int) -> int:
        return x + 1

    @node
    def fb(x: int) -> int:
        return -1

    wait_a = custom_step("hitl", "a")
    rt = Runtime(
        extensions={"hitl": wait_handler},
        middlewares=default_middlewares(before_retry=[CaptureDigestMW()]),
    )
    compiled = (prep >> safe(wait_a)).compile()
    with pytest.raises(FlowControlSignal, match="wait:a"):
        await rt.arun_with(compiled, args=(1,), flow_timeout=5.0)
    assert seen_ext["digest"] == compiled.structure_hash
    assert seen_ext["remaining"] is not None and 0.0 < seen_ext["remaining"] <= 5.0
    assert seen_call_digests[-1] == compiled.structure_hash

    with pytest.raises(FlowControlSignal, match="wait:a"):
        await rt.arun((prep >> wait_a) | fb, 1)
    with pytest.raises(FlowDefinitionError, match="ExtensionHandler"):
        await Runtime().arun(custom_step("missing_kind", "x"))


async def test_extension_child_pipe_modes_entry_kwargs_and_out_refs() -> None:
    async def inject_handler(ctx: ExtensionContext) -> Any:
        if "override" in ctx.step.config:
            return await ctx.eval_child(0, ctx.step.config["override"])
        return await ctx.eval_child(0, plugins.NO_PIPE)

    @node
    def triple(x: int) -> int:
        return x * 3

    @node
    def scaled(x: int, *, factor: int = 1) -> int:
        return x * factor

    @node
    def optional_arg(x: int = 5) -> int:
        return x

    @node
    def seed(x: int) -> int:
        return x

    @node
    def double(x: int) -> int:
        return x * 2

    @node(discard_output=True)
    def void_step() -> None:
        return None

    @node
    def pair_with_ref(x: int, ref: int) -> tuple[int, int]:
        return x, ref

    rt = Runtime(extensions={"inj": inject_handler})
    assert (
        await rt.arun(
            custom_step("inj", "i1", config={"override": 14}, children=[triple])
        )
        == 42
    )
    assert await rt.arun(custom_step("inj", "i2", children=[triple]), 7) == 21
    assert (
        await rt.arun(
            custom_step("inj", "e_kw", config={"override": 7}, children=[scaled]),
            999,
            factor=6,
        )
        == 42
    )
    assert (
        await rt.arun(custom_step("inj", "e_no", children=[scaled]), 5, factor=3) == 15
    )
    assert (
        await rt.arun(
            custom_step(
                "inj",
                "i3",
                config={"override": 10},
                children=[triple],
                child_pipe="single",
            )
        )
        == 30
    )
    assert (
        await rt.arun(
            seed
            >> loop(
                custom_step(
                    "inj", "loop_single", children=[double], child_pipe="single"
                ),
                max_steps=3,
            ),
            2,
        )
        == 16
    )
    assert (
        await rt.arun(
            custom_step("inj", "ok_empty", children=[optional_arg], child_pipe="empty")
        )
        == 5
    )

    e_ref = custom_step("inj", "ref_ext", children=[double])
    assert await rt.arun(
        seed >> e_ref >> double >> pair_with_ref(ref=e_ref.output), 3
    ) == (12, 6)


async def test_extension_child_pipe_mode_rejections() -> None:
    async def inject_handler(ctx: ExtensionContext) -> Any:
        if "override" in ctx.step.config:
            return await ctx.eval_child(0, ctx.step.config["override"])
        return await ctx.eval_child(0, plugins.NO_PIPE)

    @node
    def optional_arg(x: int = 5) -> int:
        return x

    @node
    def double(x: int) -> int:
        return x * 2

    @node(discard_output=True)
    def void_step() -> None:
        return None

    rt = Runtime(extensions={"inj": inject_handler})
    with pytest.raises(FlowDefinitionError, match="child_pipe='empty'"):
        await rt.arun(
            custom_step(
                "inj",
                "bad_empty",
                config={"override": 10},
                children=[optional_arg],
                child_pipe="empty",
            )
        )
    with pytest.raises(FlowDefinitionError, match="child_pipe='single'"):
        await rt.arun(
            custom_step("inj", "entry_single", children=[double], child_pipe="single"),
            2,
        )
    with pytest.raises(FlowDefinitionError, match="child_pipe='single'"):
        await rt.arun(
            void_step
            >> custom_step("inj", "after_void", children=[double], child_pipe="single")
        )


async def test_extension_void_child_isolation_and_inherit_paths() -> None:
    @node(discard_output=True)
    def void_child(x: int) -> str:
        return f"ignored:{x}"

    @node
    def accept_any(val: Any) -> Any:
        return val

    @node
    def add_two(a: int, b: int) -> int:
        return a + b

    @node
    def seed(x: int) -> int:
        return x

    @node
    def inc(x: int) -> int:
        return x + 1

    async def chain_two(ctx: ExtensionContext) -> Any:
        first = await ctx.eval_child(0)
        assert first is None
        return await ctx.eval_child(1, first)

    async def pass_through(ctx: ExtensionContext) -> Any:
        return await ctx.eval_child(0)

    async def loop_override(ctx: ExtensionContext) -> Any:
        base = ctx.pipe if ctx.has_pipe else 10
        return await ctx.eval_child(0, base + 5)

    rt = Runtime(
        extensions={
            "chain2": chain_two,
            "pass": pass_through,
            "loop_ovr": loop_override,
        }
    )

    assert (
        await rt.arun(
            seed >> custom_step("chain2", "c", children=[void_child, accept_any]), 99
        )
        is None
    )
    assert (
        await rt.arun(
            loop(
                custom_step("loop_ovr", "l", children=[inc], child_pipe="inherit"),
                max_steps=3,
            )
        )
        == 28
    )
    assert (
        await rt.arun(
            parallel(seed, inc)
            >> custom_step("pass", "p_ok", children=[add_two], child_pipe="inherit"),
            3,
        )
        == 7
    )


async def test_extension_inherit_override_and_child_index_guards() -> None:
    @node
    def add_two(a: int, b: int) -> int:
        return a + b

    @node
    def opt_node(x: int = 7) -> int:
        return x

    @node
    def seed(x: int) -> int:
        return x

    @node
    def inc(x: int) -> int:
        return x + 1

    @node(discard_output=True)
    def void_producer() -> None:
        return None

    async def override_handler(ctx: ExtensionContext) -> Any:
        return await ctx.eval_child(0, ctx.step.config["override"])

    async def bad_index(ctx: ExtensionContext) -> Any:
        return await ctx.eval_child(ctx.step.config["idx"])

    rt = Runtime(extensions={"ovr": override_handler, "bad_idx": bad_index})
    with pytest.raises(FlowDefinitionError, match="child_pipe='single'"):
        await rt.arun(
            void_producer
            >> custom_step(
                "ovr",
                "v_ovr",
                config={"override": 123},
                children=[opt_node],
                child_pipe="inherit",
            )
        )
    with pytest.raises(FlowDefinitionError, match="child_pipe='single'"):
        await rt.arun(
            parallel(seed, inc)
            >> custom_step(
                "ovr",
                "p_bad",
                config={"override": 123},
                children=[add_two],
                child_pipe="inherit",
            ),
            3,
        )

    for bad_idx in (-1, 1, True, False, "0"):
        with pytest.raises(IndexError):
            await rt.arun(
                seed
                >> custom_step(
                    "bad_idx", "bi", config={"idx": bad_idx}, children=[inc]
                ),
                1,
            )


async def test_extension_repeated_eval_child_paths_and_active_error() -> None:
    @node
    def seed(x: int) -> int:
        return x

    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def combine_refs(cur: int, inner_ref: int, outer_ref: int) -> int:
        return cur + inner_ref + outer_ref

    @node
    def boom(x: int) -> int:
        raise ValueError(f"bad:{x}")

    ext_paths: list[str] = []
    seen_errors: list[ErrorRecord | None] = []

    class RecordPathMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            ext_paths.append(call.step_path)
            return await call_next(call)

    async def poll_handler(ctx: ExtensionContext) -> Any:
        val = ctx.pipe
        for _ in range(3):
            val = await ctx.eval_child(0, val)
        return val

    async def inspect_err(ctx: ExtensionContext) -> Any:
        seen_errors.append(ctx.active_error)
        return ctx.active_error.type_name if ctx.active_error is not None else "none"

    rt = Runtime(
        extensions={"poll": poll_handler, "err_ext": inspect_err},
        middlewares=default_middlewares(before_retry=[RecordPathMW()]),
    )
    child_flow = inc >> combine_refs(inner_ref=inc.output, outer_ref=seed.output)
    assert (
        await rt.arun(seed >> custom_step("poll", "retry3", children=[child_flow]), 1)
        == 29
    )
    assert ext_paths == [
        "/s0/@seed",
        "/s1/x[poll:retry3]/c0/s0/@inc",
        "/s1/x[poll:retry3]/c0/s1/@combine_refs",
        "/s1/x[poll:retry3]/c0#2/s0/@inc",
        "/s1/x[poll:retry3]/c0#2/s1/@combine_refs",
        "/s1/x[poll:retry3]/c0#3/s0/@inc",
        "/s1/x[poll:retry3]/c0#3/s1/@combine_refs",
    ]
    for path in ext_paths:
        assert format_step_path(parse_step_path(path)) == path
    assert to_static_path(parse_step_path("/s1/x[poll:retry3]/c0#2/s0/@inc")) == (
        "s1",
        "x[poll:retry3]",
        "c0",
        "s0",
        "@inc",
    )

    assert await rt.arun(custom_step("err_ext", "outside")) == "none"
    assert seen_errors[-1] is None
    assert await rt.arun(boom | {ValueError: custom_step("err_ext", "inside")}, 7) == (
        "builtins.ValueError"
    )
    assert seen_errors[-1] is not None and seen_errors[-1].matches(ValueError)


async def test_extension_remaining_timeout_and_cancellation_symmetry() -> None:
    observed: dict[str, Any] = {}

    async def inspect_timeout(ctx: ExtensionContext) -> Any:
        observed["rem"] = ctx.remaining_timeout()
        observed["cancelled"] = ctx.is_cancelled()
        return "ok"

    async def overrun_deadline_ext(ctx: ExtensionContext) -> Any:
        deadline = time.monotonic() + 0.03
        while time.monotonic() < deadline:
            pass
        observed["expired_cancelled"] = ctx.is_cancelled()
        return "done"

    rt_obs = Runtime(
        extensions={"obs": inspect_timeout, "overrun": overrun_deadline_ext}
    )
    assert await rt_obs.arun(custom_step("obs", "unbounded")) == "ok"
    assert observed["rem"] is None and observed["cancelled"] is False
    assert (
        await rt_obs.arun_with(custom_step("obs", "bounded"), flow_timeout=5.0) == "ok"
    )
    assert observed["rem"] is not None and 0.0 < observed["rem"] <= 5.0
    assert observed["cancelled"] is False

    assert (
        await rt_obs.arun_with(custom_step("overrun", "ov"), flow_timeout=0.01)
        == "done"
    )
    assert observed["expired_cancelled"] is True

    # Flow timeout, CancelScope, task_group, and worker thread cancellation symmetry
    ext_shield_states: list[tuple[bool, bool]] = []

    async def shield_ext(ctx: ExtensionContext) -> Any:
        try:
            await anyio.sleep(5.0)
        except anyio.get_cancelled_exc_class():
            before = ctx.is_cancelled()
            with anyio.CancelScope(shield=True):
                await anyio.lowlevel.checkpoint()
                in_shield = ctx.is_cancelled()
            ext_shield_states.append((before, in_shield))
            raise
        return "never"

    rt_shield = Runtime(extensions={"sh": shield_ext})
    with pytest.raises(FlowTimeoutError):
        await rt_shield.arun_with(custom_step("sh", "ft"), flow_timeout=0.03)
    assert ext_shield_states[-1] == (True, True)

    ext_shield_states.clear()
    with anyio.move_on_after(0.02):
        await rt_shield.arun(custom_step("sh", "m"))
    assert ext_shield_states == [(True, True)]


async def test_extension_nested_scope_cancellation_and_race_combinator() -> None:
    inner_cancelled: list[bool] = []
    captured_ctx: list[ExtensionContext] = []

    async def outer_cancel(ctx: ExtensionContext) -> Any:
        with anyio.CancelScope() as scope:
            scope.cancel()
            return await ctx.eval_child(0)
        return "cancelled-outer"

    async def tg_cancel(ctx: ExtensionContext) -> Any:
        async with anyio.create_task_group() as tg:
            tg.cancel_scope.cancel()
            await ctx.eval_child(0)
        return "tg-done"

    async def inner_probe(ctx: ExtensionContext) -> Any:
        captured_ctx.append(ctx)
        inner_cancelled.append(ctx.is_cancelled())
        return "inner"

    async def uncancelled_probe(ctx: ExtensionContext) -> Any:
        captured_ctx.append(ctx)
        assert await anyio.to_thread.run_sync(ctx.is_cancelled) is False
        return "ok"

    rt_nested = Runtime(
        extensions={
            "outer_cancel": outer_cancel,
            "tg_cancel": tg_cancel,
            "inner_probe": inner_probe,
            "unc": uncancelled_probe,
        }
    )
    assert (
        await rt_nested.arun(
            custom_step("outer_cancel", "o", children=[custom_step("inner_probe", "i")])
        )
        == "inner"
    )
    assert (
        await rt_nested.arun(
            custom_step("tg_cancel", "t", children=[custom_step("inner_probe", "i")])
        )
        == "tg-done"
    )
    assert inner_cancelled == [True, True]
    assert await anyio.to_thread.run_sync(captured_ctx[0].is_cancelled) is True
    assert await rt_nested.arun(custom_step("unc", "u")) == "ok"
    assert await anyio.to_thread.run_sync(captured_ctx[-1].is_cancelled) is False


async def test_extension_race_combinator_cancels_losers() -> None:
    race_node_states: list[tuple[bool, bool]] = []
    race_ext_states: list[tuple[bool, bool]] = []
    winner_ctx_holder: list[Any] = []
    loser_ready = anyio.Event()
    ext_loser_ready = anyio.Event()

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
        winner_ctx_holder.append(current_context())
        await loser_ready.wait()
        await ext_loser_ready.wait()
        return "won"

    @node
    async def slow_loser() -> str:
        ctx = current_context()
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

    rt_race = Runtime(extensions={"race": _race_handler, "slow_ext": slow_ext_loser})
    assert (
        await rt_race.arun(
            custom_step(
                "race",
                "r",
                children=[fast_winner, slow_loser, custom_step("slow_ext", "se")],
            )
        )
        == "won"
    )
    assert race_node_states == [(True, True)]
    assert race_ext_states == [(True, True)]
    assert winner_ctx_holder[0].node.is_cancelled() is False


def test_dynamic_subflow_digest_continuity() -> None:
    recorded: list[tuple[str, str]] = []

    class RecordCallMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            recorded.append((call.step_path, call.structure_hash))
            return await call_next(call)

    @node
    def leaf(x: int) -> int:
        return x * 2

    @node
    def prefix_a(x: int) -> int:
        return x + 1

    @node
    def prefix_b(x: int) -> int:
        return x + 10

    @node
    def plan(x: int) -> Flow[int]:
        return leaf(x)

    sub_static_digest = leaf(0).compile().structure_hash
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
    assert leaf(0).compile().structure_hash == sub_static_digest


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

    wrapped = TracingFlowRunner(LocalRunner(resources={"offset": 100}, concurrency=2))
    rt = Runtime(runner=wrapped)
    assert rt.default_executor is None
    assert rt.middlewares == ()
    assert rt.resources == EMPTY_MAPPING
    assert rt.extensions == EMPTY_MAPPING
    assert rt.executors == ()
    assert rt.concurrency is None
    assert rt.strict_tags is False

    assert await rt.arun(add_offset, "5") == 105
    assert wrapped.runs == 1
    assert flow_events[0].startswith("start:") and flow_events[1] == "end:ok"
    wrap_run_id, wrap_flow_name = seen_wrapper_opts[-1]
    assert isinstance(wrap_run_id, str) and len(wrap_run_id) > 0
    assert wrap_flow_name == "add_offset"
    assert seen_node_ctx[-1] == (wrap_run_id, wrap_flow_name)

    assert await rt.arun(alias("custom_alias", add_offset), 1) == 101
    assert seen_wrapper_opts[-1][1] == "custom_alias"
    assert seen_node_ctx[-1] == seen_wrapper_opts[-1]

    assert await rt.arun(add_offset >> inc, 1) == 102
    assert seen_wrapper_opts[-1][1] == "flow"
    assert seen_node_ctx[-1] == seen_wrapper_opts[-1]

    with pytest.raises(FlowControlSignal, match="pause"):
        await rt.arun(suspend_step)
    assert "end:FlowControlSignal" in flow_events

    # Direct LocalRunner.arun accepts kwargs=None, metadata=None, and int flow_timeout
    direct_runner = LocalRunner(resources={"offset": 10})
    assert (
        await direct_runner.arun(
            add_offset.compile(), args=(5,), kwargs=None, metadata=None, flow_timeout=3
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
    assert await rt.arun_with(fast, args=(4,), flow_timeout=5.0) == 5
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
        extensions={"race": _race_handler},
    )

    @node(timeout=timeout_seconds, name="slow_target")
    async def slow_target() -> str:
        await anyio.sleep(5.0)
        return "never"

    with pytest.raises(FlowTimeoutError):
        await rt.arun_with(slow_target, flow_timeout=0.05)
    assert outer_seen == [("slow_target", True, True)]
    assert attempt_seen == [("slow_target", 1, True, True)]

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

    outer_seen.clear()
    attempt_seen.clear()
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

    racer_started = asyncio.Event()

    @node(timeout=timeout_seconds, name="race_loser")
    async def race_loser() -> str:
        racer_started.set()
        await anyio.sleep(5.0)
        return "loser"

    @node
    async def race_winner() -> str:
        await racer_started.wait()
        return "won"

    outer_seen.clear()
    attempt_seen.clear()
    assert (
        await rt.arun(custom_step("race", "first", children=(race_loser, race_winner)))
        == "won"
    )
    assert ("race_loser", True, False) in outer_seen
    assert ("race_loser", 1, True, True) in attempt_seen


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
    assert (
        await rt_budget.arun_with(timeout_then_recover, flow_timeout=0.5) == "recovered"
    )
    assert retry_attempts == 2
    assert outer_seen == [("timeout_then_recover", False, False)]
    assert attempt_seen == [
        ("timeout_then_recover", 1, True, True),
        ("timeout_then_recover", 2, False, False),
    ]
    assert attempt_budgets[0][2] is False and attempt_budgets[1][2] is False
    assert outer_budgets[0][0] is not None and outer_budgets[0][1] is not None
    assert 0.0 < outer_budgets[0][1] <= outer_budgets[0][0] <= 0.03

    outer_budgets.clear()
    attempt_budgets.clear()
    flaky_calls = 0

    @node(retry=RetryPolicy(max_attempts=2, delay_seconds=0.02))
    async def flaky_untimed() -> str:
        nonlocal flaky_calls
        flaky_calls += 1
        if flaky_calls == 1:
            raise ValueError("retry-me")
        return "ok"

    assert await rt_budget.arun_with(flaky_untimed, flow_timeout=0.5) == "ok"
    b1, b2 = outer_budgets[0]
    assert b1 is not None and b2 is not None and 0.0 < b2 < b1 <= 0.5
    a1, a2 = attempt_budgets[0][1], attempt_budgets[1][1]
    assert a1 is not None and a2 is not None and 0.0 < a2 < a1 <= 0.5

    class BusyOverrunOuterMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            deadline = time.monotonic() + 0.03
            while time.monotonic() < deadline:
                pass
            return await call_next(call)

    @node
    async def never_runs() -> str:
        return "never"

    rt_overrun = Runtime(
        middlewares=default_middlewares(before_retry=[BusyOverrunOuterMW()])
    )
    with pytest.raises(FlowTimeoutError):
        await rt_overrun.arun_with(never_runs, flow_timeout=0.01)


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
            updated = replace(call, timeout_seconds=self._new_timeout)
            if self._observed is not None:
                self._observed.append(updated.remaining_timeout())
            return await call_next(updated)

    # 1. Inside TimeoutMiddleware, shorter timeout_seconds tightens remaining_timeout()
    short_mw_obs: list[float | None] = []
    short_node_obs: list[float | None] = []

    @node(timeout=5.0)
    async def read_budget() -> str:
        short_node_obs.append(current_context().node.remaining_timeout())
        return "ok"

    rt_shorten = Runtime(
        middlewares=[TimeoutMiddleware(), OverrideTimeoutMW(0.05, short_mw_obs)]
    )
    assert await rt_shorten.arun_with(read_budget, flow_timeout=10.0) == "ok"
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
        await rt_nested_enlarge.arun_with(slow_nested, flow_timeout=5.0)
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
        await rt_nested_shrink.arun_with(slow_shrunk, flow_timeout=5.0)
    assert shrunk_err.value.node_name == "slow_shrunk"
    assert shrunk_err.value.timeout_seconds == 0.02

    # 4. Pre-TimeoutMiddleware may enlarge timeout_seconds, still capped by flow_timeout
    @node(timeout=0.01)
    async def medium_work() -> str:
        await anyio.sleep(0.04)
        return "done"

    rt_pre_enlarge = Runtime(
        middlewares=default_middlewares(before_retry=[OverrideTimeoutMW(0.5)])
    )
    assert await rt_pre_enlarge.arun_with(medium_work, flow_timeout=5.0) == "done"
    with pytest.raises(FlowTimeoutError) as flow_capped:
        await rt_pre_enlarge.arun_with(medium_work, flow_timeout=0.02)
    assert flow_capped.value.node_name == "medium_work"


class _MockExecutor:
    def __init__(
        self,
        inner: NodeExecutor,
        mocks: Mapping[Node[Any, Any] | str, Callable[..., Any]],
    ) -> None:
        self._inner = inner
        self._local = LocalExecutor()
        self._mocks = {
            (k.spec.id if isinstance(k, Node) else k): fn for k, fn in mocks.items()
        }

    @property
    def tags(self) -> frozenset[str]:
        return self._inner.tags

    async def execute(self, call: NodeCall) -> Any:
        mock_fn = self._mocks.get(call.step_path) or self._mocks.get(call.spec.id)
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
    rt_bad = _with_mocks(prod_rt, {call_llm.spec.id: lambda _p: {"answer": "x"}})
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


def test_route_by_plugin_recipe_forwards_upstream_object_directly() -> None:
    def route_by(
        branches: Mapping[Any, Flow[Any]],
        *,
        key: Callable[[Any], Any],
        default: Flow[Any] | None = None,
    ) -> Flow[Any]:
        keys = tuple(branches)
        children: list[Flow[Any]] = list(branches.values())
        if default is not None:
            children.append(default)
        return custom_step(
            "route_by",
            "route_by",
            children=children,
            config={"keys": keys, "has_default": default is not None, "key_fn": key},
            pipe_out="single",
            child_pipe="single",
        )

    async def route_by_handler(ctx: ExtensionContext) -> Any:
        route_key = ctx.step.config["key_fn"](ctx.pipe)
        keys: tuple[Any, ...] = ctx.step.config["keys"]
        for idx, candidate in enumerate(keys):
            if candidate == route_key and type(candidate) is type(route_key):
                return await ctx.eval_child(idx)
        if ctx.step.config["has_default"]:
            return await ctx.eval_child(len(keys))
        raise RoutingError(
            f"No route_by branch matched key {route_key!r}",
            step_path=ctx.step_path,
        )

    @node
    def load_user(uid: str) -> dict[str, str]:
        return {"id": uid, "tier": "vip" if uid.startswith("v") else "std"}

    @node
    def vip_flow(user: dict[str, str]) -> str:
        return f"vip:{user['id']}"

    @node
    def std_flow(user: dict[str, str]) -> str:
        return f"std:{user['id']}"

    rt = Runtime(extensions={"route_by": route_by_handler})
    flow = load_user >> route_by(
        {"vip": vip_flow}, key=lambda u: u["tier"], default=std_flow
    )
    assert rt.run(flow, "v-1") == "vip:v-1"
    assert rt.run(flow, "u-2") == "std:u-2"

    strict_flow = load_user >> route_by({"vip": vip_flow}, key=lambda u: u["tier"])
    with pytest.raises(RoutingError, match="matched key 'std'"):
        rt.run(strict_flow, "u-2")


async def test_extension_handler_direct_error_and_timeout_step_path_attribution() -> (
    None
):
    async def fail_handler(ctx: ExtensionContext) -> Any:
        del ctx
        raise ValueError("gate-boom")

    async def wrap_handler(ctx: ExtensionContext) -> Any:
        return await ctx.eval_child(0)

    async def slow_handler(ctx: ExtensionContext) -> Any:
        del ctx
        await anyio.sleep(5.0)
        return "never"

    @node
    def child_fail() -> int:
        raise ValueError("child-boom")

    rt = Runtime(
        extensions={
            "fail": fail_handler,
            "wrap": wrap_handler,
            "slow": slow_handler,
        }
    )
    direct_step = custom_step("fail", "my_gate")
    res_direct = await rt.arun(safe(direct_step))
    err_direct = res_direct.unwrap_error()
    assert err_direct.node_name is None
    assert err_direct.step_path == "/safe/x[fail:my_gate]"

    with pytest.raises(ValueError, match="gate-boom") as uncaught_direct:
        await rt.arun(direct_step)
    if sys.version_info >= (3, 11):
        notes = "\n".join(getattr(uncaught_direct.value, "__notes__", ()))
        assert "[streamlet] path='/x[fail:my_gate]'" in notes

    wrapped_step = custom_step("wrap", "my_gate", children=[child_fail])
    res_child = await rt.arun(safe(wrapped_step))
    err_child = res_child.unwrap_error()
    assert err_child.node_name == "child_fail"
    assert err_child.step_path == "/safe/x[wrap:my_gate]/c0/@child_fail"

    with pytest.raises(ValueError, match="child-boom") as uncaught_child:
        await rt.arun(wrapped_step)
    if sys.version_info >= (3, 11):
        child_notes = "\n".join(getattr(uncaught_child.value, "__notes__", ()))
        assert "node='child_fail'" in child_notes
        assert "/x[wrap:my_gate]/c0/@child_fail" in child_notes

    slow_step = custom_step("slow", "wait")
    with pytest.raises(FlowTimeoutError) as ft_ext:
        await rt.arun_with(safe(slow_step), flow_timeout=0.02)
    assert ft_ext.value.node_name is None
    assert ft_ext.value.step_path == "/safe/x[slow:wait]"


async def test_extension_swallow_clears_singleton_origin_and_preserves_chains() -> None:
    shared_err = ValueError("shared-singleton")

    @node
    def first_fail() -> int:
        raise shared_err

    @node
    def second_fail(_prev: Any) -> int:
        raise shared_err

    def _raise_implicit_context() -> None:
        raise RuntimeError("wrapped-context")

    async def swallow_handler(ctx: ExtensionContext) -> str:
        with contextlib.suppress(Exception):
            await ctx.eval_child(0)
        return "swallowed"

    async def swallow_and_raise_new(ctx: ExtensionContext) -> str:
        try:
            await ctx.eval_child(0)
        except Exception:
            raise RuntimeError("replacement") from None
        return "unreachable"

    async def wrap_with_cause(ctx: ExtensionContext) -> str:
        try:
            await ctx.eval_child(0)
        except Exception as exc:
            raise RuntimeError("wrapped-cause") from exc
        return "unreachable"

    async def wrap_with_context(ctx: ExtensionContext) -> str:
        try:
            await ctx.eval_child(0)
        except Exception:
            _raise_implicit_context()
        return "unreachable"

    rt = Runtime(
        extensions={
            "swallow": swallow_handler,
            "replace": swallow_and_raise_new,
            "wrap_cause": wrap_with_cause,
            "wrap_ctx": wrap_with_context,
        }
    )

    swallow_first = custom_step("swallow", "s1", children=[first_fail])
    res_second = await rt.arun(swallow_first >> safe(second_fail))
    err_second = res_second.unwrap_error()
    assert err_second.node_name == "second_fail"
    assert err_second.step_path == "/s1/safe/@second_fail"

    replace_first = custom_step("replace", "r1", children=[first_fail])
    res_after_replace = await rt.arun(safe(replace_first) >> safe(second_fail))
    err_after_replace = res_after_replace.unwrap_error()
    assert err_after_replace.node_name == "second_fail"
    assert err_after_replace.step_path == "/s1/safe/@second_fail"

    cause_step = custom_step("wrap_cause", "wc", children=[first_fail])
    err_cause = (await rt.arun(safe(cause_step))).unwrap_error()
    assert err_cause.step_path == "/safe/x[wrap_cause:wc]"
    assert err_cause.cause is not None and err_cause.cause.node_name == "first_fail"

    ctx_step = custom_step("wrap_ctx", "wx", children=[first_fail])
    err_ctx = (await rt.arun(safe(ctx_step))).unwrap_error()
    assert err_ctx.cause is not None and err_ctx.cause.node_name == "first_fail"


async def test_extension_swallow_releases_builtin_exception_refs_mid_run() -> None:
    class _Payload:
        pass

    payload_refs: list[weakref.ref[_Payload]] = []

    @node
    def fail_builtin(_item: int) -> int:
        payload = _Payload()
        payload_refs.append(weakref.ref(payload))
        raise ValueError(payload)

    @node
    def count_retained(_items: list[str]) -> int:
        gc.collect()
        return sum(1 for ref in payload_refs if ref() is not None)

    async def swallow_handler(ctx: ExtensionContext) -> str:
        with contextlib.suppress(Exception):
            await ctx.eval_child(0)
        return "swallowed"

    swallow_item = custom_step(
        "swallow",
        "drop_builtin",
        children=[fail_builtin],
        child_pipe="inherit",
        pipe_out="single",
    )
    rt = Runtime(extensions={"swallow": swallow_handler})
    retained = await rt.arun(
        each(swallow_item, concurrency=1) >> count_retained, list(range(20))
    )
    assert len(payload_refs) == 20
    assert retained == 0


async def test_extension_swallow_preserves_unwrapped_retry_and_group_origins() -> None:
    @node(retry=RetryPolicy(max_attempts=2, delay_seconds=0.0))
    def retry_fail() -> int:
        raise KeyError("retry-leaf")

    both_entered = anyio.Event()
    entered = 0

    @node
    async def leaf_fail(x: int) -> int:
        nonlocal entered
        entered += 1
        if entered == 2:
            both_entered.set()
        try:
            await both_entered.wait()
        finally:
            raise ValueError(f"g-{x}")

    async def unwrap_retry_handler(ctx: ExtensionContext) -> Any:
        try:
            return await ctx.eval_child(0)
        except RetryExhaustedError as exc:
            assert exc.last_exception is not None
            raise exc.last_exception from None

    async def passthrough_group_handler(ctx: ExtensionContext) -> Any:
        return await ctx.eval_child(0)

    rt = Runtime(
        extensions={
            "unwrap_retry": unwrap_retry_handler,
            "pass_group": passthrough_group_handler,
        }
    )

    res_retry = await rt.arun(
        safe(custom_step("unwrap_retry", "ur", children=[retry_fail]))
    )
    err_retry = res_retry.unwrap_error()
    assert err_retry.matches(KeyError)
    assert err_retry.node_name == "retry_fail"

    res_retry_pass = await rt.arun(
        safe(custom_step("pass_group", "pr", children=[retry_fail]))
    )
    err_retry_pass = res_retry_pass.unwrap_error()
    assert err_retry_pass.matches(RetryExhaustedError)
    assert err_retry_pass.node_name == "retry_fail"
    assert err_retry_pass.cause is not None
    assert err_retry_pass.cause.node_name == "retry_fail"

    res_group = await rt.arun(
        safe(
            custom_step(
                "pass_group",
                "pg",
                children=[each(leaf_fail, concurrency=2)],
                child_pipe="inherit",
            )
        ),
        [1, 2],
    )
    err_group = res_group.unwrap_error()
    assert len(err_group.sub_errors) == 2
    assert all(sub.node_name == "leaf_fail" for sub in err_group.sub_errors)


async def test_wrapped_exception_chain_clears_singleton_origin_on_safe_and_catch() -> (
    None
):
    @dataclass(frozen=True, slots=True)
    class _FrozenBoom(Exception):
        code: int

    async def wrap_cause(ctx: ExtensionContext) -> Any:
        try:
            return await ctx.eval_child(0)
        except Exception as exc:
            raise RuntimeError("wrapped-cause") from exc

    def _raise_implicit_ctx() -> None:
        raise RuntimeError("wrapped-ctx")

    async def wrap_ctx(ctx: ExtensionContext) -> Any:
        try:
            return await ctx.eval_child(0)
        except Exception:
            _raise_implicit_ctx()
        return None

    rt = Runtime(extensions={"wrap_cause": wrap_cause, "wrap_ctx": wrap_ctx})

    @node
    def fallback() -> str:
        return "recovered"

    for shared_exc in (ValueError("singleton"), _FrozenBoom(42)):

        @node
        def node_a(exc: Exception = shared_exc) -> int:
            raise exc

        @node
        def node_b(_prev: Any, exc: Exception = shared_exc) -> int:
            raise exc

        for kind in ("wrap_cause", "wrap_ctx"):
            wrapped_a = custom_step(kind, "wa", children=[node_a])

            err_safe = (await rt.arun(safe(wrapped_a) >> safe(node_b))).unwrap_error()
            assert err_safe.node_name == "node_b"
            assert err_safe.step_path == "/s1/safe/@node_b"

            err_catch = (
                await rt.arun((wrapped_a | {RuntimeError: fallback}) >> safe(node_b))
            ).unwrap_error()
            assert err_catch.node_name == "node_b"
            assert err_catch.step_path == "/s1/safe/@node_b"


async def test_wrapped_ephemeral_exceptions_release_refs_in_concurrent_each() -> None:
    class _Payload:
        pass

    @dataclass(frozen=True, slots=True)
    class _FrozenPayloadError(Exception):
        payload: _Payload

    payload_refs: list[weakref.ref[_Payload]] = []

    @node
    def raise_ephemeral(item: int) -> int:
        payload = _Payload()
        payload_refs.append(weakref.ref(payload))
        if item % 2 == 0:
            raise ValueError(payload)
        raise _FrozenPayloadError(payload)

    @node
    async def count_retained(_items: list[Any]) -> int:
        deadline = time.monotonic() + 1.0
        while True:
            gc.collect()
            retained = sum(1 for ref in payload_refs if ref() is not None)
            if retained == 0 or time.monotonic() >= deadline:
                return retained
            await anyio.sleep(0.01)

    async def wrap_cause(ctx: ExtensionContext) -> Any:
        try:
            return await ctx.eval_child(0)
        except Exception as exc:
            raise RuntimeError("wrapped-ephemeral") from exc

    wrapped = custom_step(
        "wrap_cause",
        "we",
        children=[raise_ephemeral],
        child_pipe="inherit",
        pipe_out="single",
    )
    rt = Runtime(extensions={"wrap_cause": wrap_cause})
    retained = await rt.arun(
        each(safe(wrapped), concurrency=8) >> count_retained,
        list(range(32)),
    )
    assert len(payload_refs) == 32
    assert retained == 0


async def test_extension_reused_singleton_origin_overwritten_by_later_leaf() -> None:
    @dataclass(frozen=True, slots=True)
    class _FrozenBoom(Exception):
        code: int

    async def fallback_ext(ctx: ExtensionContext) -> Any:
        try:
            return await ctx.eval_child(0)
        except Exception:
            return await ctx.eval_child(1)

    async def retry_child_ext(ctx: ExtensionContext) -> Any:
        try:
            return await ctx.eval_child(0)
        except Exception:
            return await ctx.eval_child(0)

    rt = Runtime(extensions={"fallback": fallback_ext, "retry2": retry_child_ext})

    for shared_exc in (ValueError("singleton"), _FrozenBoom(99)):

        @node
        def child_a(exc: Exception = shared_exc) -> int:
            raise exc

        @node
        def child_b(exc: Exception = shared_exc) -> int:
            raise exc

        fb_step = custom_step("fallback", "fb", children=[child_a, child_b])
        fb_err = (await rt.arun(safe(fb_step))).unwrap_error()
        assert fb_err.node_name == "child_b"
        assert fb_err.step_path == "/safe/x[fallback:fb]/c1/@child_b"

        retry_step = custom_step("retry2", "r2", children=[child_a])
        retry_err = (await rt.arun(safe(retry_step))).unwrap_error()
        assert retry_err.node_name == "child_a"
        assert retry_err.step_path == "/safe/x[retry2:r2]/c0#2/@child_a"
