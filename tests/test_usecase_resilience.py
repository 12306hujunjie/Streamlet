"""User usecase tests: errors, retries, timeouts, and native AnyIO deadlines."""

from __future__ import annotations

import asyncio
import functools
import gc
import math
import pickle
import sys
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

import anyio
import anyio.lowlevel
import pytest
from pydantic import BaseModel, TypeAdapter

from streamlet import (
    ErrorRecord,
    FlowDefinitionError,
    RetryPolicy,
    Runtime,
    StreamletError,
    current_context,
    each,
    loop,
    node,
    parallel,
    route,
)
from streamlet.events import FlowEvent, RunTracker
from streamlet.exceptions import (
    InputValidationError,
    LoopExhaustedError,
    NodeTimeoutError,
    OutputValidationError,
    RetryExhaustedError,
    RoutingError,
)
from streamlet.storage import MemoryStore


def test_exception_hierarchy_retryable_defaults_and_pickle() -> None:
    assert StreamletError("e").retryable is False
    assert StreamletError("e", retryable=True).retryable is True
    assert FlowDefinitionError("w").retryable is False
    assert InputValidationError("i").retryable is False
    assert OutputValidationError("o").retryable is False
    assert RoutingError("rt").retryable is False
    assert RoutingError("rt", node_path="/s1/$route").node_path == "/s1/$route"
    assert isinstance(RoutingError("rt"), StreamletError)
    assert NodeTimeoutError("t", timeout=1.5).retryable is True
    assert isinstance(NodeTimeoutError("t"), TimeoutError)
    assert RetryExhaustedError("r").retryable is False
    assert LoopExhaustedError("l", max_steps=3, last_value=7).max_steps == 3

    for exc in (
        StreamletError("base", node_name="n1", retryable=True),
        FlowDefinitionError("wire", node_name="n2"),
        NodeTimeoutError("nt", timeout=2.5, node_name="n3"),
        RetryExhaustedError("ex", attempts=3, last_exception=ValueError("root")),
        LoopExhaustedError("lp", max_steps=5, last_value=42, node_path="/$loop"),
    ):
        restored = pickle.loads(pickle.dumps(exc))
        assert type(restored) is type(exc) and str(restored) == str(exc)


def test_error_record_6_fields_and_type_adapter_roundtrip() -> None:
    raw_exc = ValueError("bad input")
    rec = ErrorRecord.from_exception(
        raw_exc, attempts=2, node_name="parse", node_path="/s0/@parse"
    )
    assert rec.type_name == "builtins.ValueError"
    assert rec.message == "bad input"
    assert rec.node_name == "parse"
    assert rec.node_path == "/s0/@parse"
    assert rec.attempts == 2
    assert rec.exception is raw_exc

    adapter = TypeAdapter(ErrorRecord)
    wire = adapter.dump_python(rec, mode="json")
    assert "exception" not in wire
    assert wire == rec.to_dict()
    back = adapter.validate_python(wire)
    assert back == rec and back.exception is None

    # Exception's own node_name/node_path win over defaults
    rt_err = RoutingError("no branch", node_path="/s1/$route")
    rec_rt = ErrorRecord.from_exception(rt_err, node_path="/fallback")
    assert rec_rt.node_path == "/s1/$route"

    # RetryExhaustedError.attempts is used when attempts= is omitted
    rex = RetryExhaustedError("exhausted", attempts=4, last_exception=raw_exc)
    assert ErrorRecord.from_exception(rex).attempts == 4


def test_node_fallback_validation_and_arity_variants() -> None:
    def bad_two(a: Any, b: Any) -> Any:
        return (a, b)

    def bad_kw(*, flag: bool) -> bool:
        return flag

    def bad_gen() -> Any:
        yield 1

    async def bad_agen() -> Any:
        yield 1

    @node
    def ok_node(x: int) -> int:
        return x

    for invalid_fb in (
        123,
        bad_two,
        bad_kw,
        bad_gen,
        bad_agen,
        staticmethod(bad_gen),
        staticmethod(bad_agen),
        staticmethod(123),
        ok_node,
    ):
        with pytest.raises(FlowDefinitionError):
            ok_node.with_fallback(invalid_fb)  # type: ignore[call-overload]
        with pytest.raises(FlowDefinitionError):
            node(ok_node.fn, fallback=invalid_fb)

    @node
    def always_fail(x: int) -> int:
        raise ValueError(f"bad:{x}")

    def fb_zero() -> int:
        return -1

    def fb_opt(err: ErrorRecord | None = None) -> str:
        return f"opt:{err.message if err else 'none'}"

    def fb_varargs(*args: Any) -> str:
        return f"var:{args[0].node_name}:{args[0].attempts}"

    def fb_opt_kw(*, tag: str = "def") -> str:
        return f"kw:{tag}"

    async def fb_async_zero() -> str:
        await anyio.lowlevel.checkpoint()
        return "async-zero"

    async def fb_async_err(err: ErrorRecord) -> str:
        await anyio.lowlevel.checkpoint()
        return f"async:{err.node_name}:{err.message}"

    rt = Runtime()
    assert rt.run(always_fail.with_fallback(fb_zero), 1) == -1
    assert rt.run(always_fail.with_fallback(fb_opt), 2) == "opt:bad:2"
    assert rt.run(always_fail.with_fallback(fb_varargs), 3) == "var:always_fail:1"
    assert rt.run(always_fail.with_fallback(fb_opt_kw), 4) == "kw:def"
    assert rt.run(always_fail.with_fallback(fb_async_zero), 5) == "async-zero"
    assert (
        rt.run(always_fail.with_fallback(fb_async_err), 6) == "async:always_fail:bad:6"
    )
    assert (
        rt.run(always_fail.with_fallback(staticmethod(fb_async_err)), 6)
        == "async:always_fail:bad:6"
    )
    assert rt.run(always_fail.with_fallback(staticmethod(fb_zero)), 6) == -1
    assert rt.run(ok_node.with_fallback(fb_zero), 9) == 9
    with pytest.raises(ValueError, match="bad:7"):
        rt.run(always_fail.with_fallback(fb_zero).with_fallback(None), 7)


async def test_node_fallback_retry_timeout_validation_and_partial_failure() -> None:
    @node(
        retry=RetryPolicy(max_attempts=3, delay=0.0),
        fallback=lambda err: (
            err.attempts,
            isinstance(err.exception, RetryExhaustedError),
            isinstance(getattr(err.exception, "last_exception", None), ValueError),
            err.node_name,
            err.node_path,
        ),
    )
    def flaky_fail(x: int) -> int:
        raise ValueError(f"boom:{x}")

    rt = Runtime()
    assert await rt.arun(flaky_fail, 5) == (
        3,
        True,
        True,
        "flaky_fail",
        "/@flaky_fail",
    )

    @node(
        retry=RetryPolicy(max_attempts=4, delay=0.0, retry_on=(RuntimeError,)),
        fallback=lambda err: (err.attempts, isinstance(err.exception, ValueError)),
    )
    def second_attempt_non_retryable() -> int:
        if current_context().attempt == 1:
            raise RuntimeError("transient")
        raise ValueError("fatal")

    assert await rt.arun(second_attempt_non_retryable) == (2, True)

    @node(fallback=lambda err: (isinstance(err.exception, InputValidationError), None))
    def strict_in(x: int) -> int:
        return x

    @node(fallback=lambda err: err)
    def strict_out(x: int) -> int:
        return f"bad:{x}"  # type: ignore[return-value]

    assert await rt.arun(strict_in, "not-an-int") == (True, None)
    out_fb = await rt.arun(strict_out, 1)
    assert isinstance(out_fb, ErrorRecord)
    assert isinstance(out_fb.exception, OutputValidationError)

    def check_timeout_sync_fb(err: ErrorRecord) -> tuple[bool, float | None]:
        return (
            isinstance(err.exception, NodeTimeoutError),
            current_context().remaining_timeout(),
        )

    @node(timeout=0.03, fallback=check_timeout_sync_fb)
    async def slow_fb() -> int:
        await anyio.sleep(1.0)
        return 1

    assert await rt.arun(slow_fb) == (True, None)

    @node
    def parse_pos(x: int) -> int:
        if x < 0:
            raise ValueError(f"neg:{x}")
        return x * 10

    assert await rt.arun(each(parse_pos.with_fallback(lambda: None)), [1, -2, 3]) == [
        10,
        None,
        30,
    ]
    res_err = await rt.arun(each(parse_pos.with_fallback(lambda err: err)), [1, -2])
    assert res_err[0] == 10 and isinstance(res_err[1], ErrorRecord)
    assert res_err[1].node_path == "/e1/@parse_pos"


async def test_node_fallback_non_blocking_state_propagation_and_cancel_safety() -> None:
    loop_thread_id = threading.get_ident()
    fb_thread_ids: list[int] = []

    def sync_fb(err: ErrorRecord) -> str:
        fb_thread_ids.append(threading.get_ident())
        ctx = current_context()
        ctx.state.set_sync("fb_seen", err.message)
        return f"sync:{ctx.state.get_sync('fb_seen')}"

    @node(fallback=sync_fb)
    async def fail_for_sync_fb() -> int:
        raise ValueError("from-main")

    rt = Runtime()
    assert await rt.arun(fail_for_sync_fb) == "sync:from-main"
    assert fb_thread_ids and fb_thread_ids[0] != loop_thread_id

    def broken_fb(err: ErrorRecord) -> int:
        raise RuntimeError(f"fb-crashed:{err.message}")

    @node(fallback=broken_fb)
    def fail_then_fb_crash() -> int:
        raise ValueError("orig")

    with pytest.raises(RuntimeError, match="fb-crashed:orig"):
        await rt.arun(fail_then_fb_crash)

    def bad_sync_fb() -> Any:
        async def _c() -> int:
            return 1

        return _c()

    @node(fallback=bad_sync_fb)
    def fail_for_awaitable_fb() -> int:
        raise ValueError("x")

    with pytest.raises(FlowDefinitionError, match="returned a coroutine"):
        await rt.arun(fail_for_awaitable_fb)

    fb_called = False

    def spy_fb() -> str:
        nonlocal fb_called
        fb_called = True
        return "swallowed"

    @node(fallback=spy_fb)
    async def slow_cancellable() -> str:
        await anyio.sleep(5.0)
        return "done"

    @node(fallback=spy_fb)
    def raise_wiring() -> int:
        raise FlowDefinitionError("hard wire")

    with anyio.move_on_after(0.02) as outer:
        await rt.arun(slow_cancellable)
    assert outer.cancelled_caught is True
    with pytest.raises(FlowDefinitionError, match="hard wire"):
        await rt.arun(raise_wiring)
    assert fb_called is False


async def test_fallback_nested_staticmethod_partial_and_generators() -> None:
    class AsyncCallableObj:
        async def __call__(self, err: ErrorRecord) -> str:
            await anyio.lowlevel.checkpoint()
            return f"obj:{err.node_name}:{err.message}"

    class GenCallableObj:
        def __call__(self, _err: ErrorRecord) -> Any:
            yield 1

    async def async_plain(err: ErrorRecord, *, tag: str = "def") -> str:
        await anyio.lowlevel.checkpoint()
        return f"{tag}:{err.message}"

    def gen_fn(_err: ErrorRecord) -> Any:
        yield 1

    @node
    def boom() -> int:
        raise ValueError("oops")

    rt = Runtime()
    assert await rt.arun(boom.with_fallback(AsyncCallableObj())) == "obj:boom:oops"
    assert (
        await rt.arun(
            boom.with_fallback(staticmethod(staticmethod(async_plain)))  # type: ignore[call-overload]
        )
        == "def:oops"
    )
    # functools.partial is natively supported for fallbacks too
    assert (
        await rt.arun(
            boom.with_fallback(functools.partial(async_plain, tag="part"))  # type: ignore[call-overload]
        )
        == "part:oops"
    )
    for bad_wrapped in (GenCallableObj(), staticmethod(staticmethod(gen_fn))):
        with pytest.raises(FlowDefinitionError, match="plain \\(async\\) callable"):
            boom.with_fallback(bad_wrapped)  # type: ignore[call-overload]


def test_retry_policy_validation_should_retry_and_delay() -> None:
    p = RetryPolicy(
        max_attempts=3,
        delay=0.1,
        backoff_factor=2.0,
        max_delay=0.5,
        jitter=0.2,
    )
    assert p.should_retry(ValueError("x")) is True
    assert p.should_retry(FlowDefinitionError("w")) is False
    assert p.should_retry(InputValidationError("i")) is False
    assert p.should_retry(OutputValidationError("o")) is False
    assert p.should_retry(RoutingError("rt")) is False
    assert p.should_retry(RetryExhaustedError("r")) is False
    assert p.should_retry(KeyboardInterrupt()) is False

    class NonRetryErr(Exception):
        retryable = False

    assert p.should_retry(NonRetryErr("x")) is False
    assert RetryPolicy(retry_on=(NonRetryErr,)).should_retry(NonRetryErr("x")) is True

    p_out = RetryPolicy(retry_on=(OutputValidationError,))
    assert p_out.should_retry(OutputValidationError("o")) is True
    assert p_out.should_retry(StreamletError("s")) is False
    assert (
        RetryPolicy(retry_on=(StreamletError,)).should_retry(RoutingError("r")) is False
    )
    assert RetryPolicy(retry_on=(RoutingError,)).should_retry(RoutingError("r")) is True

    assert 0.0 <= p.compute_delay(1) <= 0.5
    assert (
        RetryPolicy(delay=1.0, backoff_factor=1e300, max_delay=5.0).compute_delay(5)
        == 5.0
    )

    rp_zero = RetryPolicy(delay=-0.0, max_delay=-0.0, jitter=-0.0)
    assert math.copysign(1.0, rp_zero.compute_delay(1)) == 1.0
    for bad_attempt in (0, -1, True, 1.5, "1"):
        with pytest.raises((TypeError, ValueError)):
            rp_zero.compute_delay(bad_attempt)  # type: ignore[arg-type]

    for bad_kwargs in (
        {"max_attempts": 0},
        {"max_attempts": True},
        {"delay": -0.1},
        {"delay": float("nan")},
        {"delay": 10**400},
        {"max_total": 0.0},
        {"backoff_factor": 0.5},
        {"jitter": 1.5},
        {"retry_on": ()},
        {"retry_on": (KeyboardInterrupt,)},
    ):
        with pytest.raises((TypeError, ValueError)):
            RetryPolicy(**bad_kwargs)  # type: ignore[arg-type]


async def test_retry_budgets_backoff_and_single_attempt_passthrough() -> None:
    @node(timeout=0.03, retry=RetryPolicy(max_attempts=2, delay=0.0))
    async def slow_async() -> int:
        await asyncio.sleep(1.0)
        return 1

    with pytest.raises(RetryExhaustedError) as exc_info:
        await Runtime().arun(slow_async)
    assert isinstance(exc_info.value.__cause__, NodeTimeoutError)

    @node(retry=RetryPolicy(max_attempts=5, delay=0.05, max_total=0.02))
    def slow_backoff() -> int:
        raise RuntimeError("boom")

    with pytest.raises(RetryExhaustedError, match="max_total"):
        await Runtime().arun(slow_backoff)

    @node(retry=RetryPolicy(max_attempts=1, delay=0.0))
    def single_attempt_fail() -> int:
        raise ValueError("direct-err")

    with pytest.raises(ValueError, match="direct-err"):
        await Runtime().arun(single_attempt_fail)

    backoff_tries = 0

    @node(retry=RetryPolicy(max_attempts=2, delay=0.01))
    def recover_after_backoff() -> int:
        nonlocal backoff_tries
        backoff_tries += 1
        if backoff_tries == 1:
            raise RuntimeError("retry-sleep")
        return 99

    assert await Runtime().arun(recover_after_backoff) == 99
    assert backoff_tries == 2


async def test_timeout_attribution_business_timeout_and_swallowed_cancel() -> None:
    @node(timeout=0.02)
    async def short_node() -> int:
        await anyio.sleep(1.0)
        return 1

    with pytest.raises(NodeTimeoutError) as nt_exc:
        await Runtime().arun(short_node)
    assert nt_exc.value.timeout == 0.02 and nt_exc.value.node_name == "short_node"

    @node(timeout=2.0)
    async def biz_timeout() -> int:
        raise TimeoutError("upstream socket")

    with pytest.raises(TimeoutError, match="upstream socket") as biz_exc:
        await Runtime().arun(biz_timeout)
    assert not isinstance(biz_exc.value, NodeTimeoutError)

    @node(timeout=0.03)
    async def swallow_cancel_node() -> str:
        try:
            await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            return "swallowed"
        return "done"

    with pytest.raises(NodeTimeoutError):
        await Runtime().arun(swallow_cancel_node)


async def test_native_anyio_deadlines_p1_matrix() -> None:
    """Ported P1 matrix: max_total, fallback budget, sync thread precision, race."""
    # 1a: max_total narrows attempt budget and remaining_timeout decreases
    seen_rems: list[float | None] = []

    @node(timeout=0.5, retry=RetryPolicy(max_attempts=3, delay=0.0, max_total=0.2))
    async def flaky() -> int:
        seen_rems.append(current_context().remaining_timeout())
        await anyio.sleep(0.04)
        raise ValueError("boom")

    with pytest.raises(RetryExhaustedError) as ex:
        await Runtime().arun(flaky)
    rems = [r for r in seen_rems if r is not None]
    assert len(rems) == 3 and ex.value.attempts == 3
    assert rems[0] <= 0.2 and rems[0] > rems[1] > rems[2]

    # 1b: fallback ignores expired node timeout, honors caller fail_after
    fb_rems: list[float | None] = []

    async def fb() -> str:
        fb_rems.append(current_context().remaining_timeout())
        return "fallback"

    @node(timeout=0.03, fallback=fb)
    async def slow() -> str:
        await anyio.sleep(5.0)
        return "primary"

    assert await Runtime().arun(slow) == "fallback" and fb_rems[-1] is None
    with anyio.fail_after(0.25):
        assert await Runtime().arun(slow) == "fallback"
    assert fb_rems[-1] is not None and 0.1 < fb_rems[-1] < 0.24

    # 1c: sync worker thread remaining_timeout precision + is_cancelled()
    sync_rem: list[float | None] = []

    @node(timeout=0.25)
    def sync_timed() -> int:
        time.sleep(0.08)
        sync_rem.append(current_context().remaining_timeout())
        return 1

    await Runtime().arun(sync_timed)
    assert sync_rem[0] is not None and abs(sync_rem[0] - 0.17) < 0.04

    # 1d: unbounded remaining_timeout is None everywhere (async, sync, route key)
    unbounded: dict[str, float | None] = {}

    @node
    async def a_node(x: int) -> int:
        unbounded["async"] = current_context().remaining_timeout()
        return x

    @node
    def s_node(x: int) -> int:
        unbounded["sync"] = current_context().remaining_timeout()
        return x

    def r_key(v: int) -> str:
        unbounded["route"] = current_context().remaining_timeout()
        return "go"

    await Runtime().arun(a_node >> s_node >> route({"go": a_node}, key=r_key), 1)
    assert unbounded == {"async": None, "sync": None, "route": None}

    # 1e: same-deadline race: outer caller cancellation always wins
    fb_hit = 0

    @node(timeout=0.02, fallback=lambda: 0)
    async def tied() -> int:
        await anyio.sleep(5.0)
        return 1

    for _ in range(15):
        with pytest.raises(TimeoutError) as err_i:
            with anyio.fail_after(0.02):
                await Runtime().arun(tied)
        assert not isinstance(err_i.value, NodeTimeoutError)
    assert fb_hit == 0


async def test_sync_cancel_flag_and_parallel_fail_fast_cancel() -> None:
    cancelled_seen = threading.Event()

    @node(timeout=0.04)
    def blocking_sync() -> int:
        ctx = current_context()
        for _ in range(200):
            if ctx.is_cancelled():
                cancelled_seen.set()
                return -1
            time.sleep(0.005)
        return 0

    with pytest.raises(NodeTimeoutError):
        await Runtime().arun(blocking_sync)
    assert cancelled_seen.wait(timeout=1.0)

    # Parallel sibling failure cancels blocking sync sibling
    sync_started = threading.Event()
    sync_cancelled = threading.Event()

    @node
    def slow_sync() -> int:
        ctx = current_context()
        sync_started.set()
        for _ in range(200):
            if ctx.is_cancelled():
                sync_cancelled.set()
                return -1
            time.sleep(0.005)
        return 0

    @node
    async def fast_fail() -> int:
        await anyio.to_thread.run_sync(sync_started.wait)
        raise RuntimeError("sibling-boom")

    with pytest.raises(RuntimeError, match="sibling-boom"):
        await Runtime().arun(parallel(slow_sync, fast_fail))
    assert sync_cancelled.wait(timeout=1.0)


async def test_outer_cancel_beats_node_timeout_across_scopes() -> None:
    rt = Runtime()
    entered = anyio.Event()
    in_cleanup = anyio.Event()
    release_cleanup = anyio.Event()

    @node(name="shielded_cleanup", timeout=0.03)
    async def shielded_cleanup() -> str:
        entered.set()
        try:
            await anyio.sleep(5.0)
        finally:
            with anyio.CancelScope(shield=True):
                in_cleanup.set()
                await release_cleanup.wait()
        return "done"

    async def _trigger_in_cleanup(trigger: Callable[[], None]) -> None:
        await in_cleanup.wait()
        trigger()
        await asyncio.sleep(0.01)
        release_cleanup.set()

    outer_scope = anyio.CancelScope()
    trigger_task = asyncio.create_task(
        _trigger_in_cleanup(
            lambda: setattr(outer_scope, "deadline", anyio.current_time())
        )
    )
    with pytest.raises(TimeoutError) as anyio_err:
        with anyio.fail_after(5.0) as active_scope:
            outer_scope = active_scope
            await rt.arun(shielded_cleanup)
    await trigger_task
    assert entered.is_set() and outer_scope.cancelled_caught is True
    assert not isinstance(anyio_err.value, NodeTimeoutError)


async def test_broken_str_isolation_and_sync_async_exception_context_parity() -> None:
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
    assert len(sync_exc_holder) == 1 and sync_exc_holder[0].__context__ is None

    with pytest.raises(ValueError, match="clean-err") as async_exc:
        await Runtime().arun(boom)
    assert async_exc.value.__context__ is None

    class BrokenStrError(Exception):
        def __str__(self) -> str:
            raise RuntimeError("str exploded")

    @node(retry=RetryPolicy(max_attempts=2, delay=0.0))
    def raise_broken() -> int:
        raise BrokenStrError()

    seen: list[FlowEvent] = []

    class Sink:
        async def emit(self, ev: FlowEvent) -> None:
            seen.append(ev)

    rt = Runtime(events=[Sink()])
    with pytest.raises(RetryExhaustedError):
        await rt.arun(raise_broken)
    assert any(ev.kind == "node.failed" for ev in seen)

    res_err = await rt.arun(raise_broken.with_fallback(lambda err: err))
    assert isinstance(res_err, ErrorRecord)
    assert "__str__ raised RuntimeError" in res_err.message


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


def test_retry_policy_retry_if_filtering_and_hashability() -> None:
    with pytest.raises(FlowDefinitionError, match="retry_if must be callable"):
        RetryPolicy(retry_if="not-callable")  # type: ignore[arg-type]

    pred = _UnhashablePredicate()
    policy = RetryPolicy(max_attempts=3, delay=0.0, retry_if=pred)
    assert isinstance(hash(policy), int)

    calls: list[int] = []

    @node(retry=policy)
    def fetch_status(statuses: list[int]) -> str:
        status = statuses[len(calls)]
        calls.append(status)
        if status >= 400:
            raise _HttpStatusError(status, "api failure")
        return f"ok:{status}"

    rt = Runtime()
    assert rt.run(fetch_status, [429, 503, 200]) == "ok:200"
    assert calls == [429, 503, 200]

    calls.clear()
    with pytest.raises(_HttpStatusError) as non_retry:
        rt.run(fetch_status, [400, 200])
    assert non_retry.value.status == 400 and calls == [400]

    always = RetryPolicy(retry_if=lambda _e: True)
    for blocked in (
        InputValidationError("i"),
        FlowDefinitionError("d"),
        asyncio.CancelledError(),
        OutputValidationError("o"),
    ):
        assert always.should_retry(blocked) is False

    selective_out = RetryPolicy(
        retry_on=(OutputValidationError,),
        retry_if=lambda e: "score" in str(e),
    )
    assert selective_out.should_retry(OutputValidationError("bad score")) is True
    assert selective_out.should_retry(OutputValidationError("bad title")) is False


def test_last_error_self_healing_isolation() -> None:
    seen_errors: list[ErrorRecord | None] = []
    downstream_last: list[ErrorRecord | None] = []

    @node(
        retry=RetryPolicy(
            max_attempts=3,
            delay=0.0,
            retry_on=(OutputValidationError,),
        )
    )
    def extract_report(title: str) -> _ReportModel:
        err = current_context().last_error
        seen_errors.append(err)
        if err is None:
            return {"title": title}  # type: ignore[return-value]
        assert "score" in err.message and err.node_name == "extract_report"
        return {"title": title, "score": 98}  # type: ignore[return-value]

    @node
    def after_heal(report: _ReportModel) -> int:
        downstream_last.append(current_context().last_error)
        return report.score

    rt = Runtime()
    assert rt.run(extract_report >> after_heal, "Q4") == 98
    assert seen_errors[0] is None and seen_errors[1] is not None
    assert isinstance(seen_errors[1].exception, OutputValidationError)
    assert downstream_last == [None]


async def test_retry_exhausted_attempt_errors_truncation_and_notes() -> None:
    rt = Runtime()

    @node(
        timeout=0.02,
        retry=RetryPolicy(
            max_attempts=3,
            delay=0.0,
            retry_on=(Exception, OutputValidationError),
        ),
    )
    async def hetero_fail() -> _ReportModel:
        attempt = current_context().attempt
        if attempt == 1:
            raise ConnectionError("net-down")
        if attempt == 2:
            await anyio.sleep(0.2)
        return {"title": "only-title"}  # type: ignore[return-value]

    with pytest.raises(RetryExhaustedError) as hetero_info:
        await rt.arun(hetero_fail)
    err = hetero_info.value
    assert err.attempts == 3 and err.node_path == "/@hetero_fail"
    assert len(err.attempt_errors) == 3
    assert "#1 builtins.ConnectionError: net-down" in err.attempt_errors[0]
    assert "#2 streamlet.exceptions.NodeTimeoutError:" in err.attempt_errors[1]
    assert "#3 streamlet.exceptions.OutputValidationError:" in err.attempt_errors[2]

    @node(retry=RetryPolicy(max_attempts=12, delay=0.0))
    def fail_twelve() -> int:
        raise RuntimeError(f"fail-{current_context().attempt}")

    with pytest.raises(RetryExhaustedError) as twelve_info:
        await rt.arun(fail_twelve)
    assert len(twelve_info.value.attempt_errors) == 12
    if sys.version_info >= (3, 11):
        notes12 = "\n".join(getattr(twelve_info.value, "__notes__", ()))
        assert "... (2 more attempt(s) omitted)" in notes12

    @node(retry=RetryPolicy(max_attempts=5, delay=0.05, max_total=0.02))
    def budget_exhaust() -> int:
        raise RuntimeError("transient-outage")

    with pytest.raises(RetryExhaustedError, match="exceeded max_total"):
        await rt.arun(budget_exhaust)


@dataclass(frozen=True, slots=True)
class _FrozenSlottedDomainError(Exception):
    code: str

    def __str__(self) -> str:
        return f"frozen-slotted:{self.code}"


class _WeakrefableDomainError(Exception):
    pass


async def test_non_mutating_error_attribution_frozen_exceptions_and_zero_gc_leak() -> (
    None
):
    rt = Runtime()

    @node(fallback=lambda err: err)
    def raise_frozen(x: int) -> int:
        raise _FrozenDomainError(f"E{x}")

    @node(timeout=10.0)
    async def fail_slotted_timed(code: str) -> str:
        raise _FrozenSlottedDomainError(code)

    res_frozen = await rt.arun(raise_frozen, 7)
    assert isinstance(res_frozen, ErrorRecord)
    assert res_frozen.node_name == "raise_frozen"
    assert res_frozen.node_path == "/@raise_frozen"

    fb_slotted = await rt.arun(fail_slotted_timed.with_fallback(lambda err: err), "S1")
    assert isinstance(fb_slotted, ErrorRecord)
    assert isinstance(fb_slotted.exception, _FrozenSlottedDomainError)

    loop_errors: list[ErrorRecord] = []

    @node(fallback=lambda err: err)
    def fail_loop(x: int) -> int:
        raise ValueError(f"iter-{x}")

    @node
    def record_loop(err: ErrorRecord) -> int:
        loop_errors.append(err)
        return len(loop_errors)

    assert await rt.arun(loop(fail_loop >> record_loop, max_steps=5), 0) == 5
    assert [(e.node_name, e.node_path) for e in loop_errors] == [
        ("fail_loop", f"/i{k}/s0/@fail_loop") for k in range(5)
    ]

    exc_refs: list[weakref.ref[BaseException]] = []

    @node(fallback=lambda err: err.message)
    def raise_weakrefable(i: int) -> str:
        err = _WeakrefableDomainError(f"ephemeral-{i}")
        exc_refs.append(weakref.ref(err))
        raise err

    assert await rt.arun(each(raise_weakrefable, concurrency=1), [1, 2, 3]) == [
        "ephemeral-1",
        "ephemeral-2",
        "ephemeral-3",
    ]
    gc.collect()
    assert all(ref() is None for ref in exc_refs)


def test_retry_notes_and_non_exception_tuple_attribute() -> None:
    @node(retry=RetryPolicy(max_attempts=3, delay=0.0, retry_on=(RuntimeError,)))
    def non_retryable_on_second() -> int:
        if current_context().attempt == 1:
            raise RuntimeError("transient-1")
        raise ValueError("fatal-2")

    rt = Runtime()
    with pytest.raises(ValueError, match="fatal-2") as val_err:
        rt.run(non_retryable_on_second)
    if sys.version_info >= (3, 11):
        notes = "\n".join(getattr(val_err.value, "__notes__", ()))
        assert "attempt=2" in notes and "attempt=1" not in notes

    class _CodedTupleError(Exception):
        def __init__(self, message: str, codes: tuple[str, ...]) -> None:
            super().__init__(message)
            self.exceptions = codes

    sample = _CodedTupleError("sample", ("code-1", "code-2"))
    rec = ErrorRecord.from_exception(sample)
    assert isinstance(rec.exception, _CodedTupleError)
    assert RetryPolicy().should_retry(sample) is True
    assert RetryPolicy(retry_on=(_CodedTupleError,)).should_retry(sample) is True
    assert RetryPolicy(retry_on=(KeyError,)).should_retry(sample) is False


async def test_retry_max_total_cuts_hanging_attempt_and_outer_fallback_budget() -> None:
    rt = Runtime()
    attempt_budgets: list[tuple[int, float | None]] = []

    @node(
        timeout=10.0,
        retry=RetryPolicy(max_attempts=5, delay=0.0, max_total=0.12),
    )
    async def slow_then_hang() -> str:
        ctx = current_context()
        attempt_budgets.append((ctx.attempt, ctx.remaining_timeout()))
        if ctx.attempt == 1:
            await anyio.sleep(0.06)
            raise ConnectionError("fail after 60ms")
        await anyio.sleep(5.0)
        return "never"

    t0 = time.monotonic()
    with pytest.raises(RetryExhaustedError) as exc_info:
        await rt.arun(slow_then_hang)
    assert (time.monotonic() - t0) < 0.45
    assert isinstance(exc_info.value.last_exception, NodeTimeoutError)
    assert len(attempt_budgets) == 2
    assert attempt_budgets[1][1] is not None and attempt_budgets[1][1] < 0.08

    @node(retry=RetryPolicy(max_attempts=3, delay=0.0, max_total=0.05))
    async def hang_only_total() -> str:
        await anyio.sleep(5.0)
        return "never"

    t1 = time.monotonic()
    with pytest.raises(RetryExhaustedError):
        await rt.arun(hang_only_total)
    assert (time.monotonic() - t1) < 0.35


async def test_flat_context_args_in_fallback_and_attempt_parity() -> None:
    def claude_fb(err: ErrorRecord) -> str:
        ctx = current_context()
        return (
            f"fb[{ctx.node_name}]:arg={ctx.args[0]}:temp={ctx.kwargs.get('temperature')}:"
            f"err={err.type_name.split('.')[-1]}"
        )

    @node(name="gpt4", fallback=claude_fb)
    async def call_gpt4(prompt: int, *, temperature: float = 0.7) -> str:
        await anyio.sleep(0.005 if prompt == 1 else 0.001)
        raise ConnectionError(f"down:{prompt}:{temperature}")

    rt = Runtime()
    assert (
        await rt.arun(call_gpt4, "not-int", temperature=0.2)
        == "fb[gpt4]:arg=not-int:temp=0.2:err=InputValidationError"
    )
    out_a, out_b = await rt.arun(
        parallel(
            call_gpt4.with_options(name="gpt4_a"),
            call_gpt4.with_options(name="gpt4_b"),
        ),
        1,
        temperature=0.9,
    )
    assert out_a == "fb[gpt4_a]:arg=1:temp=0.9:err=ConnectionError"
    assert out_b == "fb[gpt4_b]:arg=1:temp=0.9:err=ConnectionError"

    def sync_fb(err: ErrorRecord) -> tuple[int, int]:
        return current_context().attempt, err.attempts

    async def async_fb(err: ErrorRecord) -> tuple[int, int]:
        await anyio.lowlevel.checkpoint()
        return current_context().attempt, err.attempts

    @node(retry=RetryPolicy(max_attempts=3, delay=0.0))
    def always_fail() -> int:
        raise RuntimeError("boom")

    assert await rt.arun(always_fail.with_fallback(sync_fb)) == (3, 3)
    assert await rt.arun(always_fail.with_fallback(async_fb)) == (3, 3)


async def test_max_total_catches_swallowed_cancellation_and_no_dup_history() -> None:
    rt = Runtime()

    @node(retry=RetryPolicy(max_attempts=3, delay=0.0, max_total=0.04))
    async def swallow_no_timeout() -> int:
        try:
            await anyio.sleep(5.0)
        except anyio.get_cancelled_exc_class():
            return 99
        return 1

    with pytest.raises(RetryExhaustedError) as e1:
        await rt.arun(swallow_no_timeout)
    assert isinstance(e1.value.last_exception, NodeTimeoutError)
    assert e1.value.attempts == 1

    @node(timeout=0.5, retry=RetryPolicy(max_attempts=3, delay=0.0, max_total=0.04))
    async def swallow_total_lt_timeout() -> int:
        try:
            await anyio.sleep(5.0)
        except anyio.get_cancelled_exc_class():
            return 99
        return 1

    with pytest.raises(RetryExhaustedError) as e2:
        await rt.arun(swallow_total_lt_timeout)
    assert isinstance(e2.value.last_exception, NodeTimeoutError)
    assert e2.value.attempts == 1

    @node(retry=RetryPolicy(max_attempts=3, delay=0.0, max_total=0.05))
    async def fail_then_swallow() -> int:
        if current_context().attempt == 1:
            raise ValueError("first-fail")
        try:
            await anyio.sleep(5.0)
        except anyio.get_cancelled_exc_class():
            return 777
        return 2

    with pytest.raises(RetryExhaustedError) as e3:
        await rt.arun(fail_then_swallow)
    assert e3.value.attempts == 2
    assert isinstance(e3.value.last_exception, NodeTimeoutError)
    assert len(e3.value.attempt_errors) == 2

    # M2: max_total expiring during slow node.retrying emit must not duplicate #1
    class SlowRetryingSink:
        async def emit(self, event: FlowEvent) -> None:
            if event.kind == "node.retrying":
                await anyio.sleep(0.08)

    @node(retry=RetryPolicy(max_attempts=3, delay=0.01, max_total=0.04))
    async def fail_fast() -> int:
        raise ValueError("boom")

    with pytest.raises(RetryExhaustedError) as e4:
        await Runtime(events=[SlowRetryingSink()]).arun(fail_fast)
    assert e4.value.attempts == 1
    assert len(e4.value.attempt_errors) == 1
    assert e4.value.attempt_errors[0].startswith("#1 builtins.ValueError: boom")

    @node(retry=RetryPolicy(max_attempts=2, delay=0.0, max_total=1.0))
    async def succeeds_within_total() -> int:
        return 42

    assert await rt.arun(succeeds_within_total) == 42


async def test_third_party_exception_non_str_node_attrs_preserve_pipeline() -> None:
    """H1: non-str node_name/node_path or bool attempts never raise ValidationError."""

    class _WeirdThirdPartyError(RuntimeError):
        def __init__(self, msg: str) -> None:
            super().__init__(msg)
            self.node_path = PurePosixPath("/tmp/x")
            self.node_name = 42
            self.attempts = True

    @node
    def weird_fail() -> int:
        raise _WeirdThirdPartyError("third-party")

    # 1. Default run propagates original exception intact
    with pytest.raises(_WeirdThirdPartyError, match="third-party"):
        await Runtime().arun(weird_fail)

    # 2. Retry exhausts normally with RetryExhaustedError wrapping original exception
    with pytest.raises(RetryExhaustedError) as retry_exc:
        await Runtime().arun(
            weird_fail.with_options(retry=RetryPolicy(max_attempts=2, delay=0.0))
        )
    assert isinstance(retry_exc.value.last_exception, _WeirdThirdPartyError)
    assert retry_exc.value.attempts == 2

    # 3. Fallback runs normally and receives valid ErrorRecord attributed to node
    fb_rec = await Runtime().arun(weird_fail.with_fallback(lambda err: err))
    assert isinstance(fb_rec, ErrorRecord)
    assert fb_rec.node_name == "weird_fail" and fb_rec.node_path == "/@weird_fail"
    assert fb_rec.attempts == 1
    assert isinstance(fb_rec.exception, _WeirdThirdPartyError)

    # 4. RunTracker records node.failed + flow.failed cleanly (never stuck in running)
    store = MemoryStore()
    tracker = RunTracker(store)
    events: list[str] = []

    class Capture:
        async def emit(self, ev: FlowEvent) -> None:
            events.append(ev.kind)

    rt = Runtime(store=store, events=[tracker, Capture()])
    with pytest.raises(_WeirdThirdPartyError, match="third-party"):
        await rt.arun_with(weird_fail, run_id="weird-1")
    assert events == ["flow.started", "node.started", "node.failed", "flow.failed"]
    snap = await tracker.get_run("weird-1")
    assert snap is not None and snap.status == "failed"
    assert snap.nodes["/@weird_fail"].status == "failed"
    assert snap.nodes["/@weird_fail"].error is not None
    assert snap.nodes["/@weird_fail"].error.node_name == "weird_fail"

    # Direct from_exception with bogus bool/str attempts and non-str defaults
    direct = ErrorRecord.from_exception(
        _WeirdThirdPartyError("raw"),
        attempts=True,
        node_name=99,  # type: ignore[arg-type]
        node_path=PurePosixPath("/y"),  # type: ignore[arg-type]
    )
    assert (
        direct.attempts == 1 and direct.node_name is None and direct.node_path is None
    )
    assert direct.to_dict() == TypeAdapter(ErrorRecord).dump_python(direct, mode="json")
