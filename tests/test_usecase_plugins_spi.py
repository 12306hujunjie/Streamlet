"""Plugin & SPI usecase tests: Executors, Middlewares, Extensions, IR, and guards."""

from __future__ import annotations

import ast
import asyncio
import concurrent.futures
import contextvars
import copy
import inspect
import logging
import multiprocessing
import pickle
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import Enum, Flag, IntEnum
from pathlib import Path
from typing import Any

import anyio
import anyio.lowlevel
import pytest
from immutables import Map as FrozenMap

import streamlet
import streamlet.ir as ir_mod
import streamlet.local as local_mod
from streamlet import (
    Error,
    ErrorRecord,
    Flow,
    RetryPolicy,
    Runtime,
    WiringError,
    current_flow,
    loop,
    named,
    node,
    par,
    safe,
    spi,
)
from streamlet.compiler import CompiledFlow, compile_flow, to_static_path
from streamlet.dsl import ext
from streamlet.exceptions import (
    FlowControlSignal,
    FlowTimeoutError,
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
)
from streamlet.ir import (
    EMPTY_MAP,
    Bind,
    Catch,
    ExtExpr,
    Loop,
    Map,
    Named,
    NodeExpr,
    NodeSpec,
    OutputRef,
    Par,
    Route,
    Safe,
    Seq,
    extract_subflow_expr,
    format_step_path,
    parse_step_path,
    topology_digest,
    walk_expr,
)
from streamlet.local import (
    LocalRunner,
    LoggingMiddleware,
    RetryMiddleware,
    TimeoutMiddleware,
    default_middlewares,
)
from streamlet.mermaid import render_mermaid
from streamlet.spi import (
    ExtensionContext,
    FlowContext,
    NextCall,
    NodeCall,
    NodeContext,
    dumps,
    loads,
    run_node_callable,
    run_node_callable_sync,
)
from streamlet.validation import PydanticValidationMiddleware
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
    with pytest.raises(WiringError, match="No executor matches"):
        rt.run(tpu_step, 1)
    assert rt.with_(strict_tags=False).run(tpu_step, 1) == 3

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
            middlewares=default_middlewares(outer=[AuditMiddleware()]),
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

    @node(retry=RetryPolicy(max_attempts=2, backoff_s=0.0))
    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("once")
        return "ok"

    rt = Runtime(
        middlewares=default_middlewares(
            outer=[TraceMW("outer")], attempt=[TraceMW("attempt")]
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
            max_attempts=3, backoff_s=0.0, retry_on=(OutputValidationError,)
        )
    )
    def heal_output(x: int) -> int:
        nonlocal out_tries
        out_tries += 1
        if out_tries == 1:
            return "bad-int"  # type: ignore[return-value]
        return x * 2

    log_mw = LoggingMiddleware(logger_name="streamlet.spi_test", level=logging.INFO)
    obs_rt = Runtime(
        middlewares=default_middlewares(attempt=[log_mw, AttemptObserverMW()])
    )
    with caplog.at_level(logging.INFO, logger="streamlet.spi_test"):
        assert await obs_rt.arun(heal_output, "5") == 10
    assert attempt_events == ["err:1:OutputValidationError", "ok:2"]
    assert "OutputValidationError" in caplog.text and "Node finished:" in caplog.text

    caplog.clear()
    attempt_events.clear()
    with (
        caplog.at_level(logging.INFO, logger="streamlet.spi_test"),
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
    log_mw = LoggingMiddleware(logger_name="streamlet.spi_life", level=logging.INFO)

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
        middlewares=default_middlewares(outer=[log_mw, SpanAndTimeoutMW()])
    )
    with caplog.at_level(logging.INFO, logger="streamlet.spi_life"):
        assert await rt_log.aexecute(ok_step, args=(5,), flow_timeout=5) == 6
        with pytest.raises(RuntimeError, match="node-err"):
            await rt_log.arun(fail_step, 1)
        with pytest.raises(FlowControlSignal, match="pause"):
            await rt_log.arun(suspend_step, 1)
        with pytest.raises(ValueError, match="sibling-boom"):
            await rt_log.arun(par(slow_sibling, fast_fail))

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
        rem = current_flow().node.remaining_timeout()
        assert rem is not None and rem > 0.0
        return x + 1

    @node
    def sync_ctx_node(x: int) -> tuple[int, float | None, bool]:
        ctx = current_flow()
        return x + 1, ctx.node.remaining_timeout(), ctx.node.is_cancelled()

    call_async = NodeCall("r", "f", "/@a", async_step.spec, args=(2,), timeout_s=5.0)
    assert await run_node_callable(call_async) == 3
    with pytest.raises(TypeError, match="cannot run via sync helper"):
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
        middlewares=default_middlewares(outer=[InjectExtCancelMW()]),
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
            middlewares=default_middlewares(outer=[InjectParentMW()]),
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
        await rt_swallow.aexecute(swallow_plain, flow_timeout=0.01)

    rt_swallow_hold = Runtime(executors=[SwallowingExecutor(hold_s=0.04)])
    with anyio.move_on_after(0.02) as outer_swallow:
        await rt_swallow_hold.arun(swallow_timed)
    assert outer_swallow.cancelled_caught is True

    with anyio.move_on_after(0.02) as outer_swallow_flow:
        await rt_swallow_hold.aexecute(swallow_plain, flow_timeout=0.01)
    assert outer_swallow_flow.cancelled_caught is True


async def test_extension_hitl_control_signal_digests_and_no_pipe_singleton() -> None:
    assert "NO_PIPE" in spi.__all__
    assert "NO_PIPE" not in streamlet.__all__
    assert repr(spi.NO_PIPE) == "NO_PIPE"
    for clone in (
        copy.copy,
        copy.deepcopy,
        lambda o: pickle.loads(pickle.dumps(o)),
        lambda o: loads(dumps(o)),
    ):
        assert clone(spi.NO_PIPE) is spi.NO_PIPE

    seen_ext: dict[str, Any] = {}
    seen_call_digests: list[str] = []

    async def wait_handler(ctx: ExtensionContext) -> Any:
        seen_ext["digest"] = ctx.topology_digest
        seen_ext["remaining"] = ctx.remaining_timeout()
        assert not hasattr(ctx, "flow_deadline_mono")
        raise FlowControlSignal(f"wait:{ctx.expr.name}", step_path=ctx.step_path)

    class CaptureDigestMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            seen_call_digests.append(call.topology_digest)
            return await call_next(call)

    @node
    def prep(x: int) -> int:
        return x + 1

    @node
    def fb(x: int) -> int:
        return -1

    wait_a = ext("hitl", "a")
    rt = Runtime(
        extensions={"hitl": wait_handler},
        middlewares=default_middlewares(outer=[CaptureDigestMW()]),
    )
    compiled = (prep >> safe(wait_a)).compile()
    with pytest.raises(FlowControlSignal, match="wait:a"):
        await rt.aexecute(compiled, args=(1,), flow_timeout=5.0)
    assert seen_ext["digest"] == compiled.topology_digest
    assert seen_ext["remaining"] is not None and 0.0 < seen_ext["remaining"] <= 5.0
    assert seen_call_digests[-1] == compiled.topology_digest

    with pytest.raises(FlowControlSignal, match="wait:a"):
        await rt.arun((prep >> wait_a) | fb, 1)
    with pytest.raises(WiringError, match="ExtensionHandler"):
        await Runtime().arun(ext("missing_kind", "x"))


async def test_extension_child_pipe_modes_entry_kwargs_and_out_refs() -> None:
    async def inject_handler(ctx: ExtensionContext) -> Any:
        if "override" in ctx.expr.config:
            return await ctx.eval_child(0, ctx.expr.config["override"])
        return await ctx.eval_child(0, spi.NO_PIPE)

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

    @node(void=True)
    def void_step() -> None:
        return None

    @node
    def pair_with_ref(x: int, ref: int) -> tuple[int, int]:
        return x, ref

    rt = Runtime(extensions={"inj": inject_handler})
    assert (
        await rt.arun(ext("inj", "i1", config={"override": 14}, children=[triple]))
        == 42
    )
    assert await rt.arun(ext("inj", "i2", children=[triple]), 7) == 21
    assert (
        await rt.arun(
            ext("inj", "e_kw", config={"override": 7}, children=[scaled]),
            999,
            factor=6,
        )
        == 42
    )
    assert await rt.arun(ext("inj", "e_no", children=[scaled]), 5, factor=3) == 15
    assert (
        await rt.arun(
            ext(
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
                ext("inj", "loop_single", children=[double], child_pipe="single"),
                max_steps=3,
            ),
            2,
        )
        == 16
    )
    assert (
        await rt.arun(
            ext("inj", "ok_empty", children=[optional_arg], child_pipe="empty")
        )
        == 5
    )

    e_ref = ext("inj", "ref_ext", children=[double])
    assert await rt.arun(
        seed >> e_ref >> double >> pair_with_ref(ref=e_ref.out), 3
    ) == (12, 6)


async def test_extension_child_pipe_mode_rejections() -> None:
    async def inject_handler(ctx: ExtensionContext) -> Any:
        if "override" in ctx.expr.config:
            return await ctx.eval_child(0, ctx.expr.config["override"])
        return await ctx.eval_child(0, spi.NO_PIPE)

    @node
    def optional_arg(x: int = 5) -> int:
        return x

    @node
    def double(x: int) -> int:
        return x * 2

    @node(void=True)
    def void_step() -> None:
        return None

    rt = Runtime(extensions={"inj": inject_handler})
    with pytest.raises(WiringError, match="child_pipe='empty'"):
        await rt.arun(
            ext(
                "inj",
                "bad_empty",
                config={"override": 10},
                children=[optional_arg],
                child_pipe="empty",
            )
        )
    with pytest.raises(WiringError, match="child_pipe='single'"):
        await rt.arun(
            ext("inj", "entry_single", children=[double], child_pipe="single"), 2
        )
    with pytest.raises(WiringError, match="child_pipe='single'"):
        await rt.arun(
            void_step
            >> ext("inj", "after_void", children=[double], child_pipe="single")
        )


async def test_extension_void_child_isolation_and_inherit_paths() -> None:
    @node(void=True)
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
        await rt.arun(seed >> ext("chain2", "c", children=[void_child, accept_any]), 99)
        is None
    )
    assert (
        await rt.arun(
            loop(
                ext("loop_ovr", "l", children=[inc], child_pipe="inherit"), max_steps=3
            )
        )
        == 28
    )
    assert (
        await rt.arun(
            par(seed, inc)
            >> ext("pass", "p_ok", children=[add_two], child_pipe="inherit"),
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

    @node(void=True)
    def void_producer() -> None:
        return None

    async def override_handler(ctx: ExtensionContext) -> Any:
        return await ctx.eval_child(0, ctx.expr.config["override"])

    async def bad_index(ctx: ExtensionContext) -> Any:
        return await ctx.eval_child(ctx.expr.config["idx"])

    rt = Runtime(extensions={"ovr": override_handler, "bad_idx": bad_index})
    with pytest.raises(WiringError, match="child_pipe='single'"):
        await rt.arun(
            void_producer
            >> ext(
                "ovr",
                "v_ovr",
                config={"override": 123},
                children=[opt_node],
                child_pipe="inherit",
            )
        )
    with pytest.raises(WiringError, match="child_pipe='single'"):
        await rt.arun(
            par(seed, inc)
            >> ext(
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
                seed >> ext("bad_idx", "bi", config={"idx": bad_idx}, children=[inc]),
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
        middlewares=default_middlewares(outer=[RecordPathMW()]),
    )
    child_flow = inc >> combine_refs(inner_ref=inc.out, outer_ref=seed.out)
    assert await rt.arun(seed >> ext("poll", "retry3", children=[child_flow]), 1) == 29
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

    assert await rt.arun(ext("err_ext", "outside")) == "none"
    assert seen_errors[-1] is None
    assert await rt.arun(boom | {ValueError: ext("err_ext", "inside")}, 7) == (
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
    assert await rt_obs.arun(ext("obs", "unbounded")) == "ok"
    assert observed["rem"] is None and observed["cancelled"] is False
    assert await rt_obs.aexecute(ext("obs", "bounded"), flow_timeout=5.0) == "ok"
    assert observed["rem"] is not None and 0.0 < observed["rem"] <= 5.0
    assert observed["cancelled"] is False

    assert await rt_obs.aexecute(ext("overrun", "ov"), flow_timeout=0.01) == "done"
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
        await rt_shield.aexecute(ext("sh", "ft"), flow_timeout=0.03)
    assert ext_shield_states[-1] == (True, True)

    ext_shield_states.clear()
    with anyio.move_on_after(0.02):
        await rt_shield.arun(ext("sh", "m"))
    assert ext_shield_states == [(True, True)]

    if sys.version_info >= (3, 11):
        ext_shield_states.clear()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(rt_shield.arun(ext("sh", "w")), timeout=0.02)
        assert ext_shield_states == [(True, True)]

        ext_shield_states.clear()
        task = asyncio.create_task(rt_shield.arun(ext("sh", "t")))
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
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
            ext("outer_cancel", "o", children=[ext("inner_probe", "i")])
        )
        == "inner"
    )
    assert (
        await rt_nested.arun(ext("tg_cancel", "t", children=[ext("inner_probe", "i")]))
        == "tg-done"
    )
    assert inner_cancelled == [True, True]
    assert await anyio.to_thread.run_sync(captured_ctx[0].is_cancelled) is True
    assert await rt_nested.arun(ext("unc", "u")) == "ok"
    assert await anyio.to_thread.run_sync(captured_ctx[-1].is_cancelled) is False


async def test_extension_race_combinator_cancels_losers() -> None:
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
    assert (
        await rt_race.arun(
            ext("race", "r", children=[fast_winner, slow_loser, ext("slow_ext", "se")])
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
            recorded.append((call.step_path, call.topology_digest))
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

    sub_static_digest = leaf(0).compile().topology_digest
    flow_a = (prefix_a >> plan).compile()
    flow_b = (prefix_b >> plan).compile()
    rt_sub = Runtime(middlewares=default_middlewares(outer=[RecordCallMW()]))

    assert rt_sub.run(flow_a, 3) == 8
    run_a_records = list(recorded)
    recorded.clear()
    assert rt_sub.run(flow_a, 3) == 8
    run_a_repeat = list(recorded)
    recorded.clear()
    assert rt_sub.run(flow_b, 3) == 26
    run_b_records = list(recorded)

    assert run_a_records == run_a_repeat
    assert run_a_records[1] == ("/s1/@plan", flow_a.topology_digest)
    assert run_a_records[2][0] == "/s1/@plan/$sub/@leaf"
    assert run_a_records[2][1] != flow_a.topology_digest
    assert run_a_records[2][1] != sub_static_digest
    assert run_a_records[2][1] != run_b_records[2][1]
    assert leaf(0).compile().topology_digest == sub_static_digest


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
            kwargs: Mapping[str, Any] = EMPTY_MAP,
            **opts: Any,
        ) -> Any:
            self.runs += 1
            seen_wrapper_opts.append((opts.get("run_id"), opts.get("flow_name")))
            flow_events.append(f"start:{compiled.topology_digest[:8]}")
            try:
                res = await self._inner.arun(compiled, args, kwargs, **opts)
            except BaseException as exc:
                flow_events.append(f"end:{type(exc).__name__}")
                raise
            flow_events.append("end:ok")
            return res

    @node
    def add_offset(x: int) -> int:
        ctx = current_flow()
        seen_node_ctx.append((ctx.run_id, ctx.name))
        return x + ctx.resource("offset")

    @node
    def inc(x: int) -> int:
        ctx = current_flow()
        seen_node_ctx.append((ctx.run_id, ctx.name))
        return x + 1

    @node
    def suspend_step() -> int:
        raise FlowControlSignal("pause")

    wrapped = TracingFlowRunner(LocalRunner(resources={"offset": 100}, concurrency=2))
    rt = Runtime(runner=wrapped)
    assert rt.default_executor is None
    assert rt.middlewares == ()
    assert rt.resources == EMPTY_MAP
    assert rt.extensions == EMPTY_MAP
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

    assert await rt.arun(named("custom_alias", add_offset), 1) == 101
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

    with pytest.raises(WiringError, match="Cannot re-enter bounded Runtime"):
        await rt.arun(async_reenter, 1)
    with pytest.raises(WiringError, match="Cannot combine custom FlowRunner"):
        Runtime(runner=wrapped, resources={"offset": 1})
    with pytest.raises(WiringError, match="Cannot override LocalRunner options"):
        rt.with_(resources={"offset": 2})


def test_public_ir_deep_freezing_tuple_normalization_and_walk() -> None:
    assert repr(Error) == "Error"
    assert pickle.loads(pickle.dumps(Error)) is Error

    raw_meta: dict[str, Any] = {
        "items": [1, 2],
        "nested": {"k": [3]},
        "s": {4},
        "buf": bytearray(b"hi"),
    }
    spec = NodeSpec(
        id="m.test", name="m", fn=wf.double_value.fn, is_async=False, meta=raw_meta
    )
    ext_expr = ExtExpr(kind="k", name="n", config=raw_meta)
    raw_meta["items"].append(99)
    raw_meta["nested"]["k"].append(99)
    raw_meta["s"].add(99)
    assert spec.meta["items"] == (1, 2)
    assert spec.meta["nested"]["k"] == (3,)
    assert spec.meta["s"] == frozenset({4})
    assert spec.meta["buf"] == b"hi"
    assert ext_expr.config["items"] == (1, 2)
    assert hash(spec) == hash(copy.deepcopy(spec))
    assert hash(ext_expr) == hash(copy.deepcopy(ext_expr))

    # Nested mutable mapping inside FrozenMap is frozen recursively
    nested_fm = FrozenMap({"a": FrozenMap({"b": {"c": 1}, "items": [1, 2]})})
    fc = FlowContext("r", "f", NodeContext("/@n"), metadata=nested_fm)
    assert isinstance(fc.metadata["a"]["b"], FrozenMap)
    assert isinstance(fc.metadata["a"]["items"], list)

    # Bind.kwargs keeps caller types & list inputs normalize to immutable tuples
    lock = threading.Lock()
    ne = NodeExpr(spec)
    assert extract_subflow_expr(ne) is ne
    assert extract_subflow_expr(123) is None
    bound = Bind(ne, args=([1, 2],), kwargs={"items": [3, 4], "lock": lock})
    assert isinstance(bound.kwargs, FrozenMap) and isinstance(
        bound.kwargs["items"], list
    )
    assert bound.kwargs["lock"] is lock and isinstance(hash(bound), int)

    par_list = [ne, ne]
    p = Par(branches=par_list)  # type: ignore[arg-type]
    par_list.clear()
    assert isinstance(p.branches, tuple) and len(p.branches) == 2

    route_list = [[1, ne], [2, ne]]
    r = Route(branches=route_list)  # type: ignore[arg-type]
    route_list.clear()
    assert r.branches == ((1, ne), (2, ne))

    ext_list = [ne]
    e = ExtExpr(kind="k", name="n", children=ext_list)  # type: ignore[arg-type]
    ext_list.clear()
    assert len(e.children) == 1

    call = NodeCall("r", "f", "/@m", spec, args=[1, 2])  # type: ignore[arg-type]
    assert call.args == (1, 2) and isinstance(call.args, tuple)

    async def _dummy_eval(index: int, pipe_override: Any = spi.NO_PIPE) -> Any:
        return index

    ext_ctx = ExtensionContext(
        expr=ExtExpr("k", "n"),
        step_path="/x[k:n]",
        run_id="r",
        flow_name="f",
        pipe=None,
        has_pipe=False,
        entry_args=[3, 4],  # type: ignore[arg-type]
        entry_kwargs={},
        metadata={},
        resources={},
        eval_child=_dummy_eval,
    )
    assert ext_ctx.entry_args == (3, 4) and isinstance(ext_ctx.entry_args, tuple)

    full_expr = Seq(
        (
            Named("n", Bind(ne, args=(1,), kwargs={"k": Error})),
            Par((ne, ne)),
            Map(body=ne, concurrency=2),
            Route(branches=((1, ne),), default=ne),
            Catch(primary=ne, handlers=(((ValueError,), ne),), default=ne),
            Safe(ne),
            Loop(body=ne, max_steps=2),
            ExtExpr("k", "e", children=(ne,)),
        )
    )
    assert len(list(walk_expr(full_expr))) >= 15


def test_public_ir_and_spi_construction_boundary_guards() -> None:
    spec = NodeSpec(id="m.ok", name="m", fn=lambda x: x, is_async=False)
    ne = NodeExpr(spec)
    with pytest.raises(WiringError):
        NodeSpec(id=" ", name="a", fn=lambda: 1, is_async=False)
    with pytest.raises(WiringError):
        NodeSpec(id=123, name="a", fn=lambda: 1, is_async=False)  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        NodeSpec(id="a", name=" ", fn=lambda: 1, is_async=False)
    with pytest.raises(WiringError, match="must be callable") as ns_exc:
        NodeSpec(id="bad.fn", name="bad_node", fn=None, is_async=False)  # type: ignore[arg-type]
    assert ns_exc.value.node_name == "bad_node"
    with pytest.raises(TypeError, match="each tag must be a str"):
        NodeSpec(
            id="t1", name="t1", fn=lambda: 1, is_async=False, tags=frozenset({123})
        )  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tag cannot be empty"):
        NodeSpec(id="t2", name="t2", fn=lambda: 1, is_async=False, tags=frozenset({""}))
    with pytest.raises(TypeError):
        NodeSpec(id="t3", name="t3", fn=lambda: 1, is_async=False, tags=b"gpu")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="NodeSpec retry must be RetryPolicy or None"):
        NodeSpec(id="r1", name="r1", fn=lambda: 1, is_async=False, retry=3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="is_async must be a bool"):
        NodeSpec(id="b1", name="b1", fn=lambda: 1, is_async="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="void must be a bool"):
        NodeSpec(id="b2", name="b2", fn=lambda: 1, is_async=False, void="false")  # type: ignore[arg-type]

    for bad_map in ([1, 2], [], 123, "abc"):
        with pytest.raises(TypeError, match="Expected a Mapping"):
            NodeSpec(id="m", name="m", fn=lambda: 1, is_async=False, meta=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            ext("k", "n", config=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            FlowContext("r", "f", NodeContext("/@n"), metadata=bad_map)  # type: ignore[arg-type]

    with pytest.raises(WiringError):
        Seq(steps=())
    with pytest.raises(WiringError):
        Par(branches=())
    with pytest.raises(WiringError):
        Route(branches=(), default=None)
    with pytest.raises(WiringError):
        Catch(primary=ne, handlers=(), default=None)
    with pytest.raises(WiringError):
        Catch(primary=ne, handlers=(((BaseException,), ne),))  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        Loop(body=ne, max_steps=0)
    with pytest.raises(WiringError):
        Loop(body=ne, max_steps=2, until=123)  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        Named(alias=" ", expr=ne)
    with pytest.raises(WiringError):
        Named(alias=123, expr=ne)  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        ExtExpr(kind=" ", name="x")
    with pytest.raises(WiringError):
        ExtExpr(kind=123, name="x")  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        ExtExpr(kind="k", name=" ")
    with pytest.raises(WiringError):
        ExtExpr(kind="k", name="n", pipe_out="bad")  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        ExtExpr(kind="k", name="n", child_pipe="bad")  # type: ignore[arg-type]
    with pytest.raises(WiringError, match=r"wrap with named\('alias', flow\)"):
        OutputRef(Seq((ne, ne)))
    with pytest.raises(WiringError) as comp_exc:
        compile_flow(NodeExpr(NodeSpec("b.int", "int", int, False)))
    assert comp_exc.value.node_name == "int"


def test_step_path_bijection_and_static_path_normalization() -> None:
    assert format_step_path(()) == "/"
    assert parse_step_path("/") == ()

    @node(name="my step/v1 100%")
    def escaped_step() -> str:
        return current_flow().node.path

    @node
    def seed() -> int:
        return 1

    rendered = Runtime().run(seed >> escaped_step)
    assert rendered == "/s1/@my%20step%2Fv1%20100%25"
    parsed = parse_step_path(rendered)
    assert parsed == ("s1", "@my%20step%2Fv1%20100%25")
    assert format_step_path(parsed) == rendered
    assert to_static_path(
        ("m²", "i٣", "c0#²", "c²#1", "c0#bad", "cx#2", "m12", "i3", "c0#2")
    ) == (
        "m²",
        "i٣",
        "c0#²",
        "c²#1",
        "c0#bad",
        "cx#2",
        "m*",
        "i*",
        "c0",
    )
    with pytest.raises(WiringError):
        format_step_path(("bad/seg",))
    with pytest.raises(WiringError):
        format_step_path(["s0"])  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        format_step_path((123,))  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        parse_step_path("no-leading-slash")
    with pytest.raises(WiringError):
        parse_step_path("/a//b")
    with pytest.raises(WiringError):
        parse_step_path(123)  # type: ignore[arg-type]


def test_public_route_nan_guards_and_rich_key_rendering() -> None:
    @dataclass(frozen=True)
    class Box:
        val: Any
        note: str = field(default="x", compare=False)

    @dataclass(frozen=True)
    class TagKey:
        tags: frozenset[str]
        meta: FrozenMap[str, int]

    class Color(Enum):
        RED = "red"

    class Code(IntEnum):
        OK = 200

    class Perm(Flag):
        R = 1
        W = 2

    @node
    def identity(k: Any) -> Any:
        return k

    @node
    def leaf(label: str = "ok") -> str:
        return label

    cyc_nan: list[Any] = [float("nan")]
    cyc_nan.append(cyc_nan)
    for bad_key in (
        float("nan"),
        (1, float("nan")),
        (1, ("deep", (float("nan"),))),
        Decimal("NaN"),
        Decimal("sNaN"),
        (1, Decimal("NaN")),
        complex(float("nan"), 0.0),
        complex(0.0, float("nan")),
        (1, complex(0.0, float("nan"))),
        frozenset({float("nan")}),
        {float("nan")},
        [1, float("nan")],
        FrozenMap({"x": float("nan")}),
        FrozenMap({float("nan"): 1}),
        {"x": [float("nan")]},
        Box(float("nan")),
        cyc_nan,
    ):
        with pytest.raises(WiringError, match="NaN"):
            Route(branches=((bad_key, leaf.expr),))

    # Rich key types render and digest cleanly without 0x addresses or RecursionError
    def sample_fn() -> int:
        return 1

    class Holder:
        def method(self) -> int:
            return 2

    cyc_ok: list[Any] = [1]
    cyc_ok.append(cyc_ok)
    dc_key = TagKey(tags=frozenset({"b", "a"}), meta=FrozenMap({"y": 2, "x": 1}))
    rich_route = Route(
        branches=(
            (Decimal("1.5"), leaf.expr),
            (complex(1.0, 2.0), leaf.expr),
            (float("inf"), leaf.expr),
            (None, leaf.expr),
            (b"\x01\x02", leaf.expr),
            ((), leaf.expr),
            ((1,), leaf.expr),
            ([], leaf.expr),
            (frozenset(), leaf.expr),
            (set(), leaf.expr),
            ({1, 2}, leaf.expr),
            ({"b": 2, "a": 1}, leaf.expr),
            (Color.RED, leaf.expr),
            (Code.OK, leaf.expr),
            (Perm.R | Perm.W, leaf.expr),
            (dc_key, leaf.expr),
            (sample_fn, leaf.expr),
            (Holder().method, leaf.expr),
            (Holder, leaf.expr),
            (cyc_ok, leaf.expr),
        )
    )
    assert topology_digest(rich_route) == topology_digest(rich_route)
    rich_mmd = render_mermaid(rich_route)
    assert "Color.RED" in rich_mmd and "sample_fn" in rich_mmd
    assert "#lt;cycle#gt;" in rich_mmd and "0x" not in rich_mmd
    assert "frozenset()" in rich_mmd and "set()" in rich_mmd
    assert "TagKey(tags=frozenset({'a', 'b'}), meta=Map({'x': 1, 'y': 2}))" in rich_mmd


def test_public_route_compound_bool_int_equality_and_cyclic_dispatch() -> None:
    @dataclass(frozen=True)
    class Box:
        val: Any
        note: str = field(default="x", compare=False)

    @dataclass(frozen=True)
    class OtherBox:
        val: Any

    @dataclass
    class MutBox:
        val: Any
        nxt: Any = None

    @node
    def identity(k: Any) -> Any:
        return k

    @node
    def leaf(label: str = "ok") -> str:
        return label

    assert Route(branches=((True, leaf.expr),)) != Route(branches=((1, leaf.expr),))
    assert (Route(branches=((True, leaf.expr),)) == "not-a-route") is False
    assert Route(branches=(((True, "a"), leaf.expr),)) != Route(
        branches=(((1, "a"), leaf.expr),)
    )
    assert Route(branches=((frozenset({True}), leaf.expr),)) != Route(
        branches=((frozenset({1}), leaf.expr),)
    )
    assert Route(branches=((frozenset({1}), leaf.expr),)) != Route(
        branches=((frozenset({1, 2}), leaf.expr),)
    )
    assert Route(branches=((FrozenMap({"a": True}), leaf.expr),)) != Route(
        branches=((FrozenMap({"a": 1}), leaf.expr),)
    )
    assert Route(branches=((FrozenMap({"a": 1}), leaf.expr),)) != Route(
        branches=((FrozenMap({"a": 1, "b": 2}), leaf.expr),)
    )
    assert Route(branches=(([True, 1], leaf.expr),)) != Route(
        branches=(([1, 1], leaf.expr),)
    )
    assert Route(branches=(([True, 1], leaf.expr),)) != Route(
        branches=(((True, 1), leaf.expr),)
    )
    assert Route(branches=((Box(True, note="a"), leaf.expr),)) == Route(
        branches=((Box(True, note="b"), leaf.expr),)
    )
    assert Route(branches=((Box(True), leaf.expr),)) != Route(
        branches=((Box(1), leaf.expr),)
    )
    assert Route(branches=((Box(True), leaf.expr),)) != Route(
        branches=((OtherBox(True), leaf.expr),)
    )

    rt = Runtime()
    r_set_ir = Flow(
        Seq(
            (
                identity.expr,
                Route(
                    branches=(
                        (frozenset({True}), leaf("bool-set").expr),
                        (frozenset({1}), leaf("int-set").expr),
                    )
                ),
            )
        )
    )
    assert rt.run(r_set_ir, frozenset({True})) == "bool-set"
    assert rt.run(r_set_ir, frozenset({1})) == "int-set"
    assert rt.run(r_set_ir, {True}) == "bool-set"

    r_map_ir = Flow(
        Seq(
            (
                identity.expr,
                Route(
                    branches=(
                        (FrozenMap({"a": True}), leaf("bool-map").expr),
                        (FrozenMap({"a": 1}), leaf("int-map").expr),
                    )
                ),
            )
        )
    )
    assert rt.run(r_map_ir, FrozenMap({"a": True})) == "bool-map"
    assert rt.run(r_map_ir, FrozenMap({"a": 1})) == "int-map"
    assert rt.run(r_map_ir, {"a": True}) == "bool-map"


def test_public_route_cyclic_key_dispatch_without_recursion_error() -> None:
    @dataclass
    class MutBox:
        val: Any
        nxt: Any = None

    @node
    def identity(k: Any) -> Any:
        return k

    @node
    def leaf(label: str = "ok") -> str:
        return label

    rt = Runtime()
    # Cyclic list, dict, and dataclass route keys match without RecursionError
    c_true: list[Any] = [True]
    c_true.append(c_true)
    c_true2: list[Any] = [True]
    c_true2.append(c_true2)
    c_one: list[Any] = [1]
    c_one.append(c_one)
    r_cyc_list = Flow(
        Seq(
            (
                identity.expr,
                Route(
                    branches=(
                        (c_true, leaf("cyc-bool").expr),
                        (c_one, leaf("cyc-int").expr),
                    )
                ),
            )
        )
    )
    assert rt.run(r_cyc_list, c_true2) == "cyc-bool"
    assert rt.run(r_cyc_list, c_one) == "cyc-int"

    d_true: dict[str, Any] = {"v": True}
    d_true["self"] = d_true
    d_one: dict[str, Any] = {"v": 1}
    d_one["self"] = d_one
    r_cyc_dict = Flow(
        Seq(
            (
                identity.expr,
                Route(
                    branches=(
                        (d_true, leaf("d-bool").expr),
                        (d_one, leaf("d-int").expr),
                    )
                ),
            )
        )
    )
    assert rt.run(r_cyc_dict, d_true) == "d-bool"
    assert rt.run(r_cyc_dict, d_one) == "d-int"

    m_true = MutBox(val=True)
    m_true.nxt = m_true
    m_one = MutBox(val=1)
    m_one.nxt = m_one
    r_cyc_dc = Flow(
        Seq(
            (
                identity.expr,
                Route(
                    branches=(
                        (m_true, leaf("m-bool").expr),
                        (m_one, leaf("m-int").expr),
                    )
                ),
            )
        )
    )
    assert rt.run(r_cyc_dc, m_true) == "m-bool"
    assert rt.run(r_cyc_dc, m_one) == "m-int"


def test_top_level_exports_exact_19() -> None:
    expected = {
        "Error",
        "ErrorRecord",
        "Flow",
        "Node",
        "OutputValidationError",
        "Result",
        "RetryPolicy",
        "RoutingError",
        "Runtime",
        "StreamletError",
        "WiringError",
        "current_flow",
        "each",
        "loop",
        "named",
        "node",
        "par",
        "route",
        "safe",
    }
    assert len(streamlet.__all__) == 19
    assert set(streamlet.__all__) == expected
    assert streamlet.__all__ == sorted(
        streamlet.__all__, key=lambda s: (s.islower(), s)
    )
    for name in expected:
        assert hasattr(streamlet, name)


def test_public_api_purity_node_call_helpers_and_flow_guard() -> None:
    expected_ir_all = {
        "EMPTY_MAP",
        "Bind",
        "Catch",
        "Error",
        "ErrorSentinel",
        "Expr",
        "ExtExpr",
        "Loop",
        "Map",
        "Named",
        "NodeExpr",
        "NodeSpec",
        "OutputRef",
        "Par",
        "RetryPolicy",
        "Route",
        "Safe",
        "Seq",
        "StepPath",
        "default_flow_name",
        "extract_subflow_expr",
        "format_step_path",
        "freeze_mapping",
        "iter_children_with_segments",
        "parse_step_path",
        "topology_digest",
        "walk_expr",
    }
    assert set(ir_mod.__all__) == expected_ir_all
    assert len(ir_mod.__all__) == 27

    expected_local_all = {
        "LocalExecutor",
        "LocalRunner",
        "LoggingMiddleware",
        "RetryMiddleware",
        "TimeoutMiddleware",
        "default_middlewares",
    }
    assert set(local_mod.__all__) == expected_local_all
    assert not hasattr(local_mod, "toggle_validation_middleware")

    assert "ChildEvaluator" in spi.__all__
    assert "_seen" not in inspect.signature(ErrorRecord.from_exception).parameters
    assert list(inspect.signature(Runtime.__init__).parameters)[2:] == [
        "concurrency",
        "resources",
        "validate",
        "middlewares",
        "executors",
        "default_executor",
        "strict_tags",
        "extensions",
    ]

    with pytest.raises(WiringError, match="Flow expects an IR Expr"):
        Flow("bad")  # type: ignore[arg-type]

    @node
    def identity(x: int) -> int:
        return x

    plain_call = NodeCall("r", "f", "/@id", identity.spec, args=(1,))
    assert plain_call.remaining_timeout() is None
    assert plain_call.is_cancelled() is False

    ev = threading.Event()
    timed_call = NodeCall(
        "r", "f", "/@id", identity.spec, args=(1,), timeout_s=3.5, cancel_event=ev
    )
    assert timed_call.remaining_timeout() == 3.5
    assert timed_call.is_cancelled() is False
    ev.set()
    assert timed_call.is_cancelled() is True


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
    assert await rt.aexecute(fast, args=(4,), flow_timeout=5.0) == 5
    rem, cancelled = seen_inside[0]
    assert rem is not None and 0.0 < rem <= 2.0
    assert cancelled is False


async def test_middlewares_observe_cancellation_retry_isolation_and_budgets() -> None:
    outer_seen: list[tuple[str, bool, bool]] = []
    attempt_seen: list[tuple[str, int, bool, bool]] = []

    class ProbeMW:
        def __init__(self, layer: str) -> None:
            self._layer = layer

        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            try:
                return await call_next(call)
            finally:
                with anyio.CancelScope(shield=True):
                    await anyio.lowlevel.checkpoint()
                    shielded = call.is_cancelled()
                direct = call.is_cancelled()
                if self._layer == "outer":
                    outer_seen.append((call.spec.name, direct, shielded))
                else:
                    attempt_seen.append(
                        (call.spec.name, call.attempt, direct, shielded)
                    )

    async def race_handler(ctx: ExtensionContext) -> Any:
        winner: list[Any] = []

        async def _run_child(idx: int, tg: anyio.abc.TaskGroup) -> None:
            res = await ctx.eval_child(idx)
            if not winner:
                winner.append(res)
                tg.cancel_scope.cancel()

        async with anyio.create_task_group() as tg:
            for idx in range(len(ctx.expr.children)):
                tg.start_soon(_run_child, idx, tg)
        return winner[0]

    rt = Runtime(
        middlewares=default_middlewares(
            outer=[ProbeMW("outer")],
            attempt=[ProbeMW("attempt")],
        ),
        extensions={"race": race_handler},
    )

    @node
    async def slow_untimed() -> str:
        await anyio.sleep(5.0)
        return "never"

    @node(timeout=5.0)
    async def slow_timed() -> str:
        await anyio.sleep(5.0)
        return "never"

    # 1. flow_timeout (both untimed and timed nodes)
    for target in (slow_untimed, slow_timed):
        outer_seen.clear()
        attempt_seen.clear()
        with pytest.raises(FlowTimeoutError):
            await rt.aexecute(target, flow_timeout=0.02)
        assert outer_seen == [(target.name, True, True)]
        assert attempt_seen == [(target.name, 1, True, True)]

    def _make_par_pair(timeout_s: float | None, label: str) -> tuple[Any, Any]:
        started = asyncio.Event()

        @node(timeout=timeout_s, name=f"par_{label}")
        async def par_slow() -> str:
            started.set()
            await anyio.sleep(5.0)
            return "never"

        @node
        async def par_fail() -> str:
            await started.wait()
            raise RuntimeError("boom")

        return par_slow, par_fail

    # 2. Par fail-fast (both untimed and timed nodes)
    for target in (slow_untimed, slow_timed):
        outer_seen.clear()
        attempt_seen.clear()
        par_slow, par_fail = _make_par_pair(target.spec.timeout_s, target.name)
        with pytest.raises(RuntimeError, match="boom"):
            await rt.arun(par(par_slow, par_fail))
        assert (par_slow.name, True, True) in outer_seen
        assert (par_slow.name, 1, True, True) in attempt_seen

    # 3. External anyio.move_on_after (both untimed and timed nodes)
    for target in (slow_untimed, slow_timed):
        outer_seen.clear()
        attempt_seen.clear()
        with anyio.move_on_after(0.02) as outer_scope:
            await rt.arun(target)
        assert outer_scope.cancelled_caught is True
        assert outer_seen == [(target.name, True, True)]
        assert attempt_seen == [(target.name, 1, True, True)]

    def _make_race_pair(timeout_s: float | None, label: str) -> tuple[Any, Any]:
        racer_started = asyncio.Event()

        @node(timeout=timeout_s, name=f"race_{label}")
        async def race_loser() -> str:
            racer_started.set()
            await anyio.sleep(5.0)
            return "loser"

        @node
        async def race_winner() -> str:
            await racer_started.wait()
            return "won"

        return race_loser, race_winner

    # 4. Race extension cancellation (both untimed and timed nodes)
    for target in (slow_untimed, slow_timed):
        outer_seen.clear()
        attempt_seen.clear()
        race_loser, race_winner = _make_race_pair(target.spec.timeout_s, target.name)
        race_flow = ext("race", "first", children=(race_loser, race_winner))
        assert await rt.arun(race_flow) == "won"
        assert (race_loser.name, True, True) in outer_seen
        assert (race_loser.name, 1, True, True) in attempt_seen

    # 5. asyncio.wait_for cancellation (both untimed and timed nodes)
    for target in (slow_untimed, slow_timed):
        outer_seen.clear()
        attempt_seen.clear()
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(rt.arun(target), timeout=0.02)
        assert outer_seen == [(target.name, True, True)]
        assert attempt_seen == [(target.name, 1, True, True)]

    # 6. Retry isolation + live remaining_timeout() countdown under flow_timeout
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

    @node(timeout=0.03, retry=RetryPolicy(max_attempts=2, backoff_s=0.01))
    async def timeout_then_recover() -> str:
        nonlocal retry_attempts
        retry_attempts += 1
        if retry_attempts == 1:
            await anyio.sleep(1.0)
        return "recovered"

    outer_seen.clear()
    attempt_seen.clear()
    rt_budget = Runtime(
        middlewares=default_middlewares(
            outer=[ProbeMW("outer"), BudgetOuterMW()],
            attempt=[ProbeMW("attempt"), BudgetAttemptMW()],
        )
    )
    assert (
        await rt_budget.aexecute(timeout_then_recover, flow_timeout=0.5) == "recovered"
    )
    assert retry_attempts == 2
    # Attempt 1 timeout did NOT pollute outer node cancel_event or Attempt 2
    assert outer_seen == [("timeout_then_recover", False, False)]
    assert attempt_seen == [
        ("timeout_then_recover", 1, False, False),
        ("timeout_then_recover", 2, False, False),
    ]
    assert attempt_budgets[0][2] is False and attempt_budgets[1][2] is False
    # remaining_timeout() reflects live flow_timeout budget in outer & attempt layers
    assert outer_budgets[0][0] is not None and outer_budgets[0][1] is not None
    assert 0.0 < outer_budgets[0][1] <= outer_budgets[0][0] <= 0.03

    # Also verify pure flow_timeout countdown when node has no per-node timeout
    outer_budgets.clear()
    attempt_budgets.clear()
    flaky_calls = 0

    @node(retry=RetryPolicy(max_attempts=2, backoff_s=0.02))
    async def flaky_untimed() -> str:
        nonlocal flaky_calls
        flaky_calls += 1
        if flaky_calls == 1:
            raise ValueError("retry-me")
        return "ok"

    assert await rt_budget.aexecute(flaky_untimed, flow_timeout=0.5) == "ok"
    b1, b2 = outer_budgets[0]
    assert b1 is not None and b2 is not None and 0.0 < b2 < b1 <= 0.5
    a1, a2 = attempt_budgets[0][1], attempt_budgets[1][1]
    assert a1 is not None and a2 is not None and 0.0 < a2 < a1 <= 0.5

    # 7. User outer middleware replacing call.cancel_event preserves external Event
    external_ev = threading.Event()

    class InjectExternalMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            return await call_next(replace(call, cancel_event=external_ev))

    rt_ext = Runtime(middlewares=default_middlewares(outer=[InjectExternalMW()]))
    with anyio.move_on_after(0.02) as ext_scope:
        await rt_ext.arun(slow_timed)
    assert ext_scope.cancelled_caught is True
    assert external_ev.is_set() is False

    # Also without TimeoutMiddleware: _execute_with_cancel wraps external_ev cleanly
    rt_ext_bare = Runtime(middlewares=[InjectExternalMW()])

    @node
    async def quick_ok() -> str:
        return "ok"

    assert await rt_ext_bare.arun(quick_ok) == "ok"
    with anyio.move_on_after(0.02) as bare_scope:
        await rt_ext_bare.arun(slow_untimed)
    assert bare_scope.cancelled_caught is True
    assert external_ev.is_set() is False


def test_architecture_invariants_dag_layers_and_runtime_hygiene() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet"
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert py_files
    mod_names = {"streamlet" if p.stem == "__init__" else p.stem for p in py_files}

    graph: dict[str, set[str]] = {}
    for py_file in py_files:
        mod = "streamlet" if py_file.stem == "__init__" else py_file.stem
        tree = ast.parse(py_file.read_text(encoding="utf-8"))

        # 1. Zero top-level asyncio imports in src/streamlet/
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    assert alias.name != "asyncio" and not alias.name.startswith(
                        "asyncio."
                    ), f"Forbidden top-level asyncio import in {py_file}"
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                assert stmt.module != "asyncio" and not stmt.module.startswith(
                    "asyncio."
                ), f"Forbidden top-level asyncio import in {py_file}"

        # 2. Zero direct instantiation of get_cancelled_exc_class()(...) in src/
        deps: set[str] = set()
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
            if isinstance(ast_node, ast.Import):
                for alias in ast_node.names:
                    if alias.name == "streamlet":
                        deps.add("streamlet")
                    elif alias.name.startswith("streamlet."):
                        deps.add(alias.name.split(".")[1])
            elif isinstance(ast_node, ast.ImportFrom) and ast_node.module:
                if ast_node.module == "streamlet":
                    for alias in ast_node.names:
                        if alias.name in mod_names:
                            deps.add(alias.name)
                elif ast_node.module.startswith("streamlet."):
                    deps.add(ast_node.module.split(".")[1])
        graph[mod] = deps

    # 3. Strict acyclic module dependency graph (including TYPE_CHECKING imports)
    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node_mod: str, trail: list[str]) -> None:
        visiting.add(node_mod)
        for dep in sorted(graph.get(node_mod, ())):
            if dep in visiting:
                cycle = " -> ".join([*trail, dep])
                raise AssertionError(f"Module import cycle detected: {cycle}")
            if dep not in visited:
                _dfs(dep, [*trail, dep])
        visiting.remove(node_mod)
        visited.add(node_mod)

    for mod in sorted(graph):
        if mod not in visited:
            _dfs(mod, [mod])

    # 4. Layer boundary invariants: lower modules never depend on public facades
    facades = {"dsl", "runtime", "streamlet"}
    assert graph.get("exceptions", set()) == set(), (
        f"exceptions must not depend on internal modules: {graph.get('exceptions')}"
    )
    assert graph.get("_route_key", set()) == set(), (
        f"_route_key must not depend on internal modules: {graph.get('_route_key')}"
    )
    assert graph.get("_primitives", set()) <= {"exceptions"}, (
        f"_primitives may only depend on exceptions: {graph.get('_primitives')}"
    )
    assert "local" not in graph.get("_middlewares", set()), (
        f"_middlewares must not depend on local: {graph.get('_middlewares')}"
    )
    assert not (graph.get("runtime", set()) & {"dsl", "streamlet"})
    assert "streamlet" not in graph.get("dsl", set())
    for mod, deps in graph.items():
        if mod not in facades:
            illegal = deps & facades
            assert not illegal, (
                f"Lower module {mod!r} must not depend on high-level facade {illegal}"
            )
