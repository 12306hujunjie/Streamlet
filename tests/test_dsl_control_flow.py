"""Tests for @node, DSL combinators, control flow, void, nested Loop, and Catch."""

from __future__ import annotations

import asyncio
import functools
from typing import Any

import pytest

from streamlet import (
    Error,
    ErrorRecord,
    Flow,
    Result,
    RetryPolicy,
    Runtime,
    WiringError,
    loop,
    node,
    par,
    safe,
)
from streamlet.dsl import ext
from streamlet.exceptions import (
    FlowTimeoutError,
    RetryExhaustedError,
    SyncAwaitableError,
)
from streamlet.ir import Map
from streamlet.local import _unwrap_task_group_error
from streamlet.mermaid import render_mermaid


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

    flow_int = identity >> {1: on_one, None: on_none, ...: on_default}
    flow_bool = identity >> {True: on_true, ...: on_default}
    rt = Runtime()
    assert rt.run(flow_int, 1) == "one"
    assert rt.run(flow_int, True) == "default"
    assert rt.run(flow_int, None) == "none"
    assert rt.run(flow_bool, True) == "true"
    assert rt.run(flow_bool, 1) == "default"

    # Unmatched route without default raises WiringError
    with pytest.raises(WiringError, match="no branch matching"):
        (identity >> {"a": on_one}).run("z")


async def test_map_concurrency_empty_and_type_rejection() -> None:
    active = 0
    peak = 0

    @node
    async def work(x: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        active -= 1
        return x * 2

    @node
    def make_items(items: Any) -> Any:
        return items

    flow = make_items >> Flow(Map(body=work.expr, concurrency=2))
    assert await flow.arun([1, 2, 3, 4, 5]) == [2, 4, 6, 8, 10]
    assert peak <= 2
    assert await flow.arun([]) == []

    for invalid in ("abc", b"bytes", {"a": 1}, 42):
        with pytest.raises(WiringError, match="iterable"):
            await flow.arun(invalid)

    # Entry Map with wrong entry arity
    with pytest.raises(WiringError, match="expects exactly 1 positional"):
        await Flow(Map(body=work.expr)).arun(1, 2)


async def test_loop_fixed_until_void_and_nested_loop_regression() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    async def async_until(v: int) -> bool:
        await asyncio.sleep(0)
        return v >= 4

    assert await loop(inc, until=async_until, max_steps=10).arun(1) == 4
    assert await loop(inc, until=lambda v: v > 100, max_steps=3).arun(0) == 3

    # Nested Loop with outer (Par) vs inner (single) repeat shapes
    @node
    def add_two(a: int, b: int = 1) -> int:
        return a + b

    @node
    def split_a(x: int) -> int:
        return x + 1

    @node
    def split_b(x: int) -> int:
        return x + 2

    nested = loop(loop(add_two, max_steps=2) >> [split_a, split_b], max_steps=2)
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
