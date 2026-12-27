"""Tests for @node, DSL combinators, control flow, void, nested Loop, and Catch."""

from __future__ import annotations

import asyncio
import functools
from typing import Any

import anyio
import anyio.lowlevel
import pytest

from streamlet import (
    Error,
    ErrorRecord,
    Flow,
    Result,
    RetryPolicy,
    Runtime,
    WiringError,
    each,
    loop,
    named,
    node,
    par,
    route,
    safe,
)
from streamlet.dsl import ext
from streamlet.exceptions import (
    FlowControlSignal,
    FlowTimeoutError,
    InputValidationError,
    RetryExhaustedError,
    RoutingError,
    SyncAwaitableError,
)
from streamlet.ir import Map
from streamlet.local import _unwrap_task_group_error
from streamlet.mermaid import render_mermaid
from tests.conftest import BaseExcGroup, ExcGroup


def test_node_decorator_forms_and_rejections() -> None:
    @node
    def sync_fn(x: int) -> int:
        return x + 1

    @node(
        id="custom.async",
        name="async_step",
        tags=["io"],
        retry=2,
        timeout=5.0,
        meta={"v": 1},
    )
    async def async_fn(x: int) -> int:
        await asyncio.sleep(0)
        return x * 2

    class AsyncCallable:
        async def __call__(self, x: int) -> int:
            await asyncio.sleep(0)
            return x + 10

    async_obj = node(AsyncCallable())
    assert async_obj.spec.is_async is True
    assert sync_fn.id.endswith(".sync_fn") and sync_fn.name == "sync_fn"
    assert async_fn.id == "custom.async" and async_fn.name == "async_step"
    assert (sync_fn >> async_fn >> async_obj).run(3) == 18
    assert sync_fn == sync_fn and (sync_fn == 123) is False
    assert "Node(" in repr(sync_fn) and "Flow(" in repr(sync_fn >> async_fn)

    with pytest.raises(WiringError, match="functools.partial"):
        node(functools.partial(sync_fn.fn, 1))
    with pytest.raises(WiringError, match="expects a callable"):
        node(123)  # type: ignore[call-overload]

    def gen(x: int) -> Any:
        yield x

    async def agen(x: int) -> Any:
        yield x

    class SyncGenCallable:
        def __call__(self, x: int) -> Any:
            yield x

    class AsyncGenCallable:
        async def __call__(self, x: int) -> Any:
            yield x

    with pytest.raises(WiringError, match="generator"):
        node(gen)
    with pytest.raises(WiringError, match="generator"):
        node(agen)
    with pytest.raises(WiringError, match="generator"):
        node(SyncGenCallable())
    with pytest.raises(WiringError, match="generator"):
        node(AsyncGenCallable())

    # Reject wrapping existing Node or Flow
    with pytest.raises(WiringError, match="cannot wrap an existing Flow or Node"):
        node(sync_fn)
    with pytest.raises(WiringError, match="cannot wrap an existing Flow or Node"):
        node(sync_fn >> async_fn)

    # staticmethod unwrapping (sync, async, and generator rejection)
    sm_sync = node(staticmethod(sync_fn.fn))
    assert sm_sync.spec.is_async is False and sm_sync.run(4) == 5
    sm_async = node(staticmethod(async_fn.fn))
    assert sm_async.spec.is_async is True and sm_async.run(4) == 8
    with pytest.raises(WiringError, match="generator"):
        node(staticmethod(gen))

    # Sync node returning coroutine raises SyncAwaitableError
    @node
    def bad_sync() -> Any:
        async def _c() -> int:
            return 1

        return _c()

    with pytest.raises(SyncAwaitableError):
        bad_sync.run()


def test_dsl_coercion_errors_and_operators() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def add(a: int, b: int) -> int:
        return a + b

    assert ([inc, inc] >> add).run(2) == 6
    assert (2 * inc).run(1) == 3
    assert (inc * 2).run(1) == 3
    assert ([inc, inc] | add).run(2) == (3, 3)

    with pytest.raises(WiringError):
        _ = inc >> []
    with pytest.raises(WiringError):
        _ = inc >> [..., ...]
    with pytest.raises(WiringError):
        _ = inc >> [inc, inc, ...]
    with pytest.raises(WiringError):
        _ = inc >> 123  # type: ignore[operator]
    with pytest.raises(WiringError):
        _ = inc | {(): inc}
    with pytest.raises(WiringError):
        _ = inc * 0
    with pytest.raises(WiringError):
        par()


async def test_par_concurrency_zero_deepcopy_and_fail_fast() -> None:
    shared = {"token": object()}
    seen_ids: list[int] = []
    started = asyncio.Event()
    cancelled = False

    @node
    async def branch_a(payload: dict[str, Any]) -> int:
        seen_ids.append(id(payload["token"]))
        return 1

    @node
    async def branch_b(payload: dict[str, Any]) -> int:
        seen_ids.append(id(payload["token"]))
        return 2

    res = await par(branch_a, branch_b).arun(shared)
    assert res == (1, 2)
    assert len(seen_ids) == 2 and seen_ids[0] == seen_ids[1] == id(shared["token"])

    @node
    async def slow_branch(x: int) -> int:
        nonlocal cancelled
        started.set()
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            cancelled = True
            raise
        return x

    @node
    async def fail_branch(x: int) -> int:
        await started.wait()
        raise ValueError("fast fail")

    with pytest.raises(ValueError, match="fast fail"):
        await par(slow_branch, fail_branch).arun(1)
    assert cancelled is True


def test_route_bool_int_none_and_default() -> None:
    @node
    def identity(x: Any) -> Any:
        return x

    @node
    def on_one() -> str:
        return "one"

    @node
    def on_true() -> str:
        return "true"

    @node
    def on_none() -> str:
        return "none"

    @node
    def on_default() -> str:
        return "default"

    from streamlet.ir import Route

    flow_int = identity >> {1: on_one, None: on_none, ...: on_default}
    flow_bool = identity >> {True: on_true, ...: on_default}
    flow_tuple_bool = identity >> {(True, "a"): on_true, ...: on_default}
    flow_tuple_int = identity >> {(1, "a"): on_one, ...: on_default}
    flow_tuple_both = identity >> Flow(
        Route(
            branches=(((True, "a"), on_true.expr), ((1, "a"), on_one.expr)),
            default=on_default.expr,
        )
    )
    rt = Runtime()
    assert rt.run(flow_int, 1) == "one"
    assert rt.run(flow_int, True) == "default"
    assert rt.run(flow_int, None) == "none"
    assert rt.run(flow_bool, True) == "true"
    assert rt.run(flow_bool, 1) == "default"
    assert rt.run(flow_tuple_bool, (True, "a")) == "true"
    assert rt.run(flow_tuple_bool, (1, "a")) == "default"
    assert rt.run(flow_tuple_int, (1, "a")) == "one"
    assert rt.run(flow_tuple_int, (True, "a")) == "default"
    assert rt.run(flow_tuple_both, (True, "a")) == "true"
    assert rt.run(flow_tuple_both, (1, "a")) == "one"
    assert rt.run(flow_tuple_both, (False, "a")) == "default"

    # Unmatched route without default raises RoutingError with step_path
    with pytest.raises(RoutingError, match="no branch matching") as route_err:
        (identity >> {"a": on_one}).run("z")
    assert route_err.value.step_path == "/s1/$route"


async def test_map_concurrency_empty_and_type_rejection() -> None:
    active = 0
    peak = 0
    at_cap = anyio.Event()
    release = anyio.Event()

    @node
    async def work(x: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 2:
            at_cap.set()
            release.set()
        await release.wait()
        active -= 1
        return x * 2

    @node
    def make_items(items: Any) -> Any:
        return items

    flow = make_items >> Flow(Map(body=work.expr, concurrency=2))
    assert await flow.arun([1, 2, 3, 4, 5]) == [2, 4, 6, 8, 10]
    assert at_cap.is_set() and peak == 2
    assert await flow.arun([]) == []

    for invalid in (None, "abc", b"bytes", bytearray(b"x"), {"a": 1}, 42):
        with pytest.raises(InputValidationError, match="iterable"):
            await flow.arun(invalid)

    # Entry Map with wrong entry arity
    with pytest.raises(WiringError, match="expects exactly 1 positional"):
        await Flow(Map(body=work.expr)).arun(1, 2)


async def test_runtime_concurrency_cap_par_and_map_deterministic() -> None:
    rt = Runtime(concurrency=2)

    # 1. Deterministic Runtime(concurrency=2) cap on Par
    par_active = 0
    par_peak = 0
    par_release = anyio.Event()

    @node
    async def par_worker(x: int) -> int:
        nonlocal par_active, par_peak
        par_active += 1
        par_peak = max(par_peak, par_active)
        if par_active == 2:
            par_release.set()
        await par_release.wait()
        await anyio.lowlevel.checkpoint()
        par_active -= 1
        return x

    res_par = await rt.arun(
        par(par_worker(1), par_worker(2), par_worker(3), par_worker(4))
    )
    assert res_par == (1, 2, 3, 4)
    assert par_peak == 2

    # 2. Deterministic Runtime(concurrency=2) cap on Map
    map_active = 0
    map_peak = 0
    map_release = anyio.Event()

    @node
    async def map_worker(x: int) -> int:
        nonlocal map_active, map_peak
        map_active += 1
        map_peak = max(map_peak, map_active)
        if map_active == 2:
            map_release.set()
        await map_release.wait()
        await anyio.lowlevel.checkpoint()
        map_active -= 1
        return x * 10

    @node
    def source() -> list[int]:
        return [1, 2, 3, 4]

    res_map = await rt.arun(source >> [map_worker, ...])
    assert res_map == [10, 20, 30, 40]
    assert map_peak == 2


async def test_loop_fixed_until_void_and_nested_loop_regression() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    async def async_until(v: int) -> bool:
        await asyncio.sleep(0)
        return v >= 4

    assert await loop(inc, until=async_until, max_steps=10).arun(1) == 4
    assert await loop(inc, until=lambda v: v > 100, max_steps=3).arun(0) == 3

    # Nested Loop with outer (Par -> UNPACK_PAR) vs inner (single -> SINGLE) repeat
    @node
    def sum_or_inc(*vals: int) -> int:
        return sum(vals) + 1 if len(vals) == 1 else sum(vals)

    @node
    def split_a(x: int) -> int:
        return x + 1

    @node
    def split_b(x: int) -> int:
        return x + 2

    nested = loop(loop(sum_or_inc, max_steps=2) >> [split_a, split_b], max_steps=2)
    assert await nested.arun(1) == (11, 12)

    # Loop with void body
    runs = 0

    @node(void=True)
    def tick() -> None:
        nonlocal runs
        runs += 1

    assert await loop(tick, until=lambda _v: False, max_steps=3).arun() is None
    assert runs == 3

    # Void loop early exit via until vs max_steps exit both keep has_pipe=False
    probed: list[tuple[bool, Any]] = []

    async def probe(ctx: Any) -> str:
        probed.append((ctx.has_pipe, ctx.pipe))
        return "probed"

    rt = Runtime(extensions={"probe": probe})
    assert (
        await rt.arun(
            loop(tick, until=lambda _v: True, max_steps=3) >> ext("probe", "early")
        )
        == "probed"
    )
    assert probed[-1] == (False, None)
    assert (
        await rt.arun(
            loop(tick, until=lambda _v: False, max_steps=2) >> ext("probe", "full")
        )
        == "probed"
    )
    assert probed[-1] == (False, None)


def test_catch_tuple_no_dup_error_sentinel_retry_cause_and_safe() -> None:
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

    # Tuple key keeps a single handler AST with unambiguous .out
    handler_flow = fb_step >> use_ref(prev=fb_step.out, err=Error)
    rt = Runtime()
    assert rt.run(ok_node | {(ValueError, KeyError): handler_flow}, 2) == 2
    assert rt.run(fail_val | {(ValueError, KeyError): handler_flow}, 2) == "20+20:True"
    assert rt.run(fail_key | {(ValueError, KeyError): handler_flow}, 3) == "30+30:True"
    mmd = render_mermaid((ok_node | {(ValueError, KeyError): fb_step}).expr)
    assert "ValueError, KeyError" in mmd and mmd.count("fb_step") == 1

    # Unmatched exception re-raises
    with pytest.raises(ValueError, match="bad:1"):
        rt.run(fail_val | {KeyError: fb_step}, 1)

    # Catch matches RetryExhaustedError by its underlying cause
    @node(retry=RetryPolicy(max_attempts=2, backoff_s=0.0))
    def flaky_val(x: int) -> int:
        raise ValueError("exhaust-me")

    @node
    def on_val(x: int, err: ErrorRecord) -> str:
        assert err.matches(RetryExhaustedError)
        assert err.cause is not None and err.cause.matches(ValueError)
        return f"caught:{x}"

    assert rt.run(flaky_val | {ValueError: on_val(err=Error)}, 5) == "caught:5"

    # Single-pass declaration order: {ValueError: on_val, Exception: on_any}
    # must hit on_val for RetryExhaustedError(cause=ValueError), while
    # {RetryExhaustedError: on_retry, ValueError: on_val} still hits on_retry.
    @node
    def on_any(x: int) -> str:
        return f"any:{x}"

    @node
    def on_retry(x: int) -> str:
        return f"retry:{x}"

    assert (
        rt.run(
            flaky_val | {ValueError: on_val(err=Error), Exception: on_any},
            5,
        )
        == "caught:5"
    )
    assert (
        rt.run(
            flaky_val | {RetryExhaustedError: on_retry, ValueError: on_val(err=Error)},
            5,
        )
        == "retry:5"
    )

    # safe() captures Exception, passes through WiringError
    res_fail: Result[int] = rt.run(safe(fail_val), 9)
    assert (
        not res_fail.ok
        and res_fail.error is not None
        and res_fail.error.matches(ValueError)
    )

    @node
    def raise_wiring() -> int:
        raise WiringError("hard wire")

    with pytest.raises(WiringError, match="hard wire"):
        rt.run(safe(raise_wiring))
    with pytest.raises(WiringError, match="hard wire"):
        rt.run(raise_wiring | fb_step)


def test_void_and_ext_pipe_empty_and_mixed_branches() -> None:
    @node(void=True)
    def do_void() -> str:
        return "ignored"

    @node
    def make_real() -> str:
        return "real"

    @node
    def consumer(val: str = "DEFAULT") -> str:
        return val

    @node
    def pick(k: str) -> str:
        return k

    @node
    def fail() -> str:
        raise RuntimeError("boom")

    probed: list[tuple[bool, Any]] = []

    async def probe(ctx: Any) -> str:
        probed.append((ctx.has_pipe, ctx.pipe))
        return "ok"

    async def empty_ext(_ctx: Any) -> str:
        return "ignored"

    rt = Runtime(extensions={"probe": probe, "empty": empty_ext})
    assert rt.run(do_void) is None
    assert rt.run(do_void >> ext("probe", "p1")) == "ok"
    assert probed[-1] == (False, None)
    assert rt.run(ext("empty", "e1", pipe_out="empty") >> ext("probe", "p2")) == "ok"
    assert probed[-1] == (False, None)
    assert rt.run(pick >> {"v": do_void, "r": make_real} >> consumer, "v") == "DEFAULT"
    assert rt.run(pick >> {"v": do_void, "r": make_real} >> consumer, "r") == "real"
    assert rt.run((fail | do_void) >> consumer) == "DEFAULT"
    assert rt.run(safe(do_void)).unwrap() is None


def test_dynamic_subflow_and_recursion_depth_limit() -> None:
    @node
    def leaf(x: int) -> int:
        return x * 3

    @node
    def router(x: int) -> Flow[int]:
        return leaf(x + 1)

    assert router.run(4) == 15

    @node
    def infinite_subflow(depth: int) -> Flow[int]:
        return infinite_subflow(depth + 1)

    with pytest.raises(RecursionError, match="exceeded depth"):
        infinite_subflow.run(0)


async def test_parallel_exception_group_passthrough_catch_and_error_record() -> None:
    @node
    async def fail_val_a() -> int:
        raise ValueError("branch-a")

    @node
    async def fail_val_b() -> int:
        raise ValueError("branch-b")

    @node
    async def fail_key() -> int:
        raise KeyError("branch-k")

    @node
    async def fail_wiring() -> int:
        raise WiringError("hard-wire")

    @node
    async def fail_flow_timeout() -> int:
        raise FlowTimeoutError("hard-timeout")

    @node
    def make_pair() -> list[str]:
        return ["wire", "val"]

    @node
    def make_timeout_pair() -> list[str]:
        return ["timeout", "val"]

    @node
    async def map_dispatch(kind: str) -> int:
        if kind == "wire":
            raise WiringError("map-wire")
        if kind == "timeout":
            raise FlowTimeoutError("map-timeout")
        raise ValueError("map-val")

    @node
    def fallback(err: ErrorRecord) -> str:
        return f"caught:{err.message}"

    # Verify Par genuinely forms a 2-exception group when both branches fail together
    with pytest.raises(BaseException) as raw_grp:
        await par(fail_val_a, fail_val_b).arun()
    assert len(getattr(raw_grp.value, "exceptions", ())) == 2

    # High-1: WiringError & FlowTimeoutError in Par/Map NEVER swallowed by Catch or Safe
    for bad_par, expected_cls in (
        (par(fail_val_a, fail_wiring), WiringError),
        (par(fail_wiring, fail_val_a), WiringError),
        (par(fail_val_a, fail_flow_timeout), FlowTimeoutError),
        (par(fail_flow_timeout, fail_val_a), FlowTimeoutError),
    ):
        with pytest.raises(expected_cls):
            await safe(bad_par).arun()
        with pytest.raises(expected_cls):
            await (bad_par | fallback(err=Error)).arun()
        with pytest.raises(expected_cls):
            await (bad_par | {Exception: fallback(err=Error)}).arun()

    with pytest.raises(WiringError, match="map-wire"):
        await safe(make_pair >> [map_dispatch, ...]).arun()
    with pytest.raises(WiringError, match="map-wire"):
        await ((make_pair >> [map_dispatch, ...]) | fallback(err=Error)).arun()
    with pytest.raises(FlowTimeoutError, match="map-timeout"):
        await safe(make_timeout_pair >> [map_dispatch, ...]).arun()
    with pytest.raises(FlowTimeoutError, match="map-timeout"):
        await ((make_timeout_pair >> [map_dispatch, ...]) | fallback(err=Error)).arun()

    # Non-Exception BaseException inside BaseExceptionGroup stays BaseException
    class _CustomBase(BaseException):
        pass

    @node
    async def fail_base() -> int:
        raise _CustomBase("raw-base")

    with pytest.raises(BaseException) as base_exc:
        await safe(par(fail_val_a, fail_base)).arun()
    assert not isinstance(base_exc.value, Exception)
    assert _unwrap_task_group_error(base_exc.value) is base_exc.value

    # Medium-1: Same-type multi-branch ExceptionGroup matches Catch({ValueError: ...})
    # even when a broader Exception handler is declared later.
    @node
    def fallback_any(err: ErrorRecord) -> str:
        return f"any:{err.message}"

    caught_same = await (
        par(fail_val_a, fail_val_b)
        | {ValueError: fallback(err=Error), Exception: fallback_any(err=Error)}
    ).arun()
    assert caught_same.startswith("caught:")
    assert "ValueError: branch-a" in caught_same
    assert "ValueError: branch-b" in caught_same

    # Mixed ExceptionGroup does not match {ValueError}, matches {(ValueError, KeyError)}
    with pytest.raises(Exception, match="TaskGroup"):
        await (par(fail_val_a, fail_key) | {ValueError: fallback(err=Error)}).arun()
    caught_mixed = await (
        par(fail_val_a, fail_key) | {(ValueError, KeyError): fallback(err=Error)}
    ).arun()
    assert "ValueError: branch-a" in caught_mixed and "KeyError:" in caught_mixed

    # Medium-1: safe(par(...)) ErrorRecord retains sub-exception summary and cause
    safe_res = await safe(par(fail_val_a, fail_val_b)).arun()
    assert not safe_res.ok and safe_res.error is not None
    assert "ValueError: branch-a" in safe_res.error.message
    assert "ValueError: branch-b" in safe_res.error.message
    assert safe_res.error.cause is not None
    assert safe_res.error.cause.matches(ValueError)

    # H-1: Single-branch unwrap in Par preserves __cause__ and __suppress_context__
    @node
    async def ok_branch() -> int:
        return 1

    @node
    async def fail_with_cause() -> int:
        try:
            raise KeyError("root-cause")
        except KeyError as root:
            raise ValueError("outer-err") from root

    with pytest.raises(ValueError, match="outer-err") as single_err:
        await par(ok_branch, fail_with_cause).arun()
    assert isinstance(single_err.value.__cause__, KeyError)
    assert single_err.value.__suppress_context__ is True

    safe_single = await safe(par(ok_branch, fail_with_cause)).arun()
    assert not safe_single.ok and safe_single.error is not None
    assert safe_single.error.cause is not None
    assert safe_single.error.cause.matches(KeyError)

    # M-6: Fatal BaseException takes precedence over FlowControlSignal in group
    mixed_fatal = BaseExcGroup(
        "mixed", [FlowControlSignal("pause"), KeyboardInterrupt("ctrl-c")]
    )
    assert _unwrap_task_group_error(mixed_fatal) is mixed_fatal

    # M-7: Nested ExceptionGroup formats all leaf exception types and messages
    nested_res = await safe(par(par(fail_val_a, fail_val_b), fail_key)).arun()
    assert not nested_res.ok and nested_res.error is not None
    assert "ValueError: branch-a" in nested_res.error.message
    assert "ValueError: branch-b" in nested_res.error.message
    assert "KeyError:" in nested_res.error.message

    # L-8: User ExceptionGroup with passthrough error penetrates Catch/Safe/Retry
    user_attempts = 0

    @node(retry=RetryPolicy(max_attempts=3, backoff_s=0.0))
    async def user_group_wiring() -> int:
        nonlocal user_attempts
        user_attempts += 1
        raise ExcGroup("user-tg", [ValueError("v"), WiringError("nested-wire")])

    with pytest.raises(ExcGroup) as caught_eg:
        await safe(user_group_wiring).arun()
    assert any(isinstance(e, WiringError) for e in caught_eg.value.exceptions)
    assert user_attempts == 1

    with pytest.raises(ExcGroup):
        await (user_group_wiring | fallback(err=Error)).arun()


def test_bind_out_discard_mode_and_duplicate_entry_kwarg() -> None:
    @node
    def add(a: int, b: int) -> int:
        return a + b

    @node
    def zero() -> str:
        return "discarded-ok"

    @node
    def combine(val: str, prev: int) -> str:
        return f"{val}:{prev}"

    bound = add(b=5)
    # Bind.out + PipeMode.DISCARD at runtime
    assert (bound >> zero >> combine(prev=bound.out)).run(3) == "discarded-ok:8"

    # Entry duplicate kwarg raises WiringError
    with pytest.raises(WiringError, match="Duplicate entry keyword"):
        add(a=1).run(a=2, b=3)


def test_routing_error_and_map_input_validation_isolated_while_wiring_passthrough() -> (
    None
):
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

    rt = Runtime()

    # Route miss is isolated by safe() and Catch({RoutingError: ...})
    route_flow = llm_classify >> {"vip": ok_vip}
    safe_route = rt.run(safe(route_flow), "unknown")
    assert not safe_route.ok and safe_route.error is not None
    assert safe_route.error.matches(RoutingError)
    assert safe_route.error.step_path == "/safe/s1/$route"

    caught_route = rt.run(
        route_flow | {RoutingError: fb_route(err=Error)},
        "unknown",
    )
    assert caught_route == "fallback:unknown:True:/try/s1/$route"

    # Map runtime non-iterable raises InputValidationError; isolated by safe()/Catch
    map_flow = bad_src >> [inc, ...]
    for invalid in (None, 42, "str", b"bytes", bytearray(b"b"), {"k": 1}):
        safe_map = rt.run(safe(map_flow), invalid)
        assert not safe_map.ok and safe_map.error is not None
        assert safe_map.error.matches(InputValidationError)
        caught_map = rt.run(
            map_flow | {InputValidationError: fb_map(err=Error)},
            invalid,
        )
        assert caught_map == f"map-err:{type(invalid).__name__}:True"

    # WiringError (missing ExtensionHandler, bounded Runtime re-entry) penetrates safe()
    with pytest.raises(WiringError, match="ExtensionHandler"):
        rt.run(safe(ext("unregistered", "x")))

    bounded_rt = Runtime(concurrency=2)

    @node
    def reenter_node(x: int) -> int:
        return bounded_rt.run(inc, x)

    with pytest.raises(WiringError, match="Cannot re-enter bounded Runtime"):
        bounded_rt.run(safe(reenter_node), 1)


async def test_each_concurrency_peak_and_async_combinators() -> None:
    active = 0
    peak = 0
    at_cap = anyio.Event()
    release = anyio.Event()

    @node
    async def work(x: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 2:
            at_cap.set()
            release.set()
        await release.wait()
        await anyio.lowlevel.checkpoint()
        active -= 1
        return x * 10

    @node
    def emit(label: str) -> str:
        return label

    bounded_each = each(work, concurrency=2)
    assert await bounded_each.arun([1, 2, 3, 4]) == [10, 20, 30, 40]
    assert at_cap.is_set() and peak == 2
    assert await bounded_each.arun([]) == []

    r_default = route({"a": emit("A"), "b": emit("B")}, default=emit("DEF"))
    assert await r_default.arun("a") == "A"
    assert await r_default.arun("z") == "DEF"


def test_each_and_route_first_class_combinators() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def sum_list(xs: list[int]) -> int:
        return sum(xs)

    @node
    def fallback_zero(_val: Any) -> int:
        return 0

    # 1. each(): .run(), >>, |, safe(), named(), loop(), to_mermaid(), compile()
    mapped = named("mapped", each(inc, concurrency=2))
    assert (mapped >> sum_list).run([1, 2, 3]) == 9
    assert loop(each(inc), max_steps=2).run([1, 2]) == [3, 4]
    assert each([inc, inc]).run([1, 2]) == [(2, 2), (3, 3)]
    assert (each(inc) | fallback_zero).run("not-a-list") == 0
    safe_bad = safe(each(inc)).run("not-a-list")
    assert not safe_bad.ok and safe_bad.error is not None
    assert safe_bad.error.matches(InputValidationError)
    assert "map [...]" in each(inc).to_mermaid()
    assert each(inc, concurrency=2).compile()

    # Reject invalid concurrency values with WiringError
    with pytest.raises(WiringError, match="concurrency"):
        each(inc, concurrency=0)
    with pytest.raises(WiringError, match="concurrency"):
        each(inc, concurrency=True)

    # 2. route(): explicit default=, ..., bool/int distinction, composition, errors
    @node
    def emit(label: str) -> str:
        return label

    @node
    def pick(x: Any) -> Any:
        return x

    @node
    def on_route_err(key: Any, err: ErrorRecord) -> str:
        return f"missed:{key}:{err.matches(RoutingError)}"

    r_default = route({"a": emit("A"), "b": emit("B")}, default=emit("DEF"))
    assert r_default.run("a") == "A"
    assert r_default.run("z") == "DEF"
    assert (pick >> r_default).run("b") == "B"

    # Supports '...' default when default= is omitted, and empty branches with default=
    r_ellipsis = route({1: emit("one"), ...: emit("other")})
    assert r_ellipsis.run(1) == "one"
    assert r_ellipsis.run(True) == "other"  # bool != int
    assert route({}, default=emit("only-def")).run("anything") == "only-def"

    # Composition with safe(), Catch, named(), loop(), to_mermaid(), compile()
    strict_route = named("router", route({"vip": emit("VIP")}))
    assert strict_route.run("vip") == "VIP"
    assert loop(route({"go": emit("go")}), max_steps=2).run("go") == "go"
    with pytest.raises(RoutingError, match="no branch matching"):
        strict_route.run("guest")
    safe_miss = safe(strict_route).run("guest")
    assert not safe_miss.ok and safe_miss.error is not None
    assert safe_miss.error.matches(RoutingError)
    assert (strict_route | {RoutingError: on_route_err(err=Error)}).run(
        "guest"
    ) == "missed:guest:True"
    assert "route" in strict_route.to_mermaid()
    assert strict_route.compile()

    # Reject conflicting '...' + default=, empty route without default, non-mapping
    with pytest.raises(
        WiringError,
        match=r"Cannot specify both '\.\.\.' branch and default= in route\(\)",
    ):
        route({"a": emit("A"), ...: emit("E")}, default=emit("D"))
    with pytest.raises(WiringError, match="at least one branch or a default"):
        route({})
    with pytest.raises(WiringError, match="expects a Mapping"):
        route(123)  # type: ignore[arg-type]


def test_entry_catch_par_loop_discard_zero_free_param_handlers() -> None:
    from streamlet.compiler import PipeMode

    @node
    def fail_entry(x: int) -> int:
        raise ValueError(f"boom:{x}")

    @node
    def fail_kw(err: int) -> int:
        raise ValueError(f"boom-kw:{err}")

    @node
    def fb_zero() -> str:
        return "zero-fallback"

    @node
    def fb_backup() -> str:
        return "backup-fallback"

    @node
    def fb_err_only(err: ErrorRecord) -> str:
        return f"err:{err.message}"

    @node
    def fb_err_kwonly(*, err: ErrorRecord) -> str:
        return f"kwonly:{err.message}"

    @node
    def fb_err_posonly(err: ErrorRecord, /) -> str:
        return f"posonly:{err.message}"

    @node
    def fb_with_varargs(*args: Any) -> tuple[Any, ...]:
        return args

    @node
    def fb_with_varkw(**kwargs: Any) -> dict[str, Any]:
        return kwargs

    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def fmt(text: str) -> str:
        return f"[{text}]"

    # Entry Catch with zero-arg and fully-bound Error handlers
    assert (fail_entry | fb_zero).run(5) == "zero-fallback"
    assert (fail_entry | fb_err_only(err=Error)).run(5) == "err:boom:5"
    assert (fail_entry | fb_err_only(err=Error)).run(x=5) == "err:boom:5"
    assert (fail_kw | fb_err_only(err=Error)).run(err=5) == "err:boom-kw:5"
    assert (fail_entry | fb_err_kwonly(err=Error)).run(5) == "kwonly:boom:5"
    assert (fail_entry | fb_err_posonly(Error)).run(5) == "posonly:boom:5"

    # Chained entry Catch: fb_zero must succeed instead of failing into fb_backup
    assert (fail_entry | fb_zero | fb_backup).run(5) == "zero-fallback"

    # Catch handlers with *args / **kwargs still receive entry args/kwargs
    assert (fail_entry | fb_with_varargs).run(5) == (5,)
    assert (fail_entry | fb_with_varkw).run(x=5) == {"x": 5}

    # Loop iter 0 and iter 1+ behave identically with entry Catch + zero-arg handler
    loop_flow = loop(fail_entry | fb_zero, max_steps=3)
    assert loop_flow.run(1) == "zero-fallback"

    # Entry Par with zero-arg branch and chained zero-arg >> fmt branch
    par_flow = par(inc, fb_zero)
    assert PipeMode.DISCARD in par_flow.compile().pipe_modes.values()
    assert par_flow.run(5) == (6, "zero-fallback")
    assert par(inc, fb_zero >> fmt).run(5) == (6, "[zero-fallback]")

    # Direct single-node entry and safe() still strictly reject extra entry arguments
    with pytest.raises(InputValidationError, match="Binding failed"):
        fb_zero.run(5)
    safe_bad = safe(fb_zero).run(5)
    assert not safe_bad.ok and safe_bad.error is not None
    assert safe_bad.error.matches(InputValidationError)
