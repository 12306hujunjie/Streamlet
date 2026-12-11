"""Comprehensive unit tests for @node, Node, validation, retry, and timeout."""

from __future__ import annotations

import asyncio
import contextvars
import gc
import inspect
import pickle
import threading
import time
import warnings
from dataclasses import dataclass
from typing import Any

import pytest
from pydantic import BaseModel

from streamlet import (
    Engine,
    Node,
    NodeRetryExhaustedException,
    NodeTimeoutException,
    Result,
    RetryConfig,
    UserBusinessException,
    ValidationInputException,
    ValidationOutputException,
    WiringError,
    node,
)


def test_node_decorator_forms_and_validation() -> None:
    @node
    def bare(x: int) -> int:
        return x + 1

    @node()
    def empty_factory(x: int) -> int:
        return x + 2

    @node(name="custom", tags="gpu", retry=2, timeout=5.0)
    def configured(x: int) -> int:
        return x + 3

    def plain(x: int) -> int:
        return x + 4

    wrapped = node(plain, name="wrapped_plain")

    assert isinstance(bare, Node)
    assert bare.name == "bare"
    assert bare.spec.tags == frozenset()
    assert empty_factory.name == "empty_factory"
    assert configured.name == "custom"
    # str shorthand produces frozenset({'gpu'}), NOT character split
    assert configured.spec.tags == frozenset({"gpu"})
    assert configured.spec.retry == RetryConfig(retry_count=2)
    assert configured.spec.timeout == 5.0
    assert wrapped(10) == 14
    assert "custom" in repr(configured)

    with pytest.raises(TypeError, match="expects a callable"):
        node("not_callable")  # type: ignore[arg-type]


def test_multi_tag_node_with_tags_and_validation() -> None:
    @node(tags={"gpu", "cuda12"})
    def set_tagged(x: int) -> int:
        return x

    @node(tags=["gpu", "cuda12"])
    def list_tagged(x: int) -> int:
        return x

    @node(tags="gpu")
    def str_tagged(x: int) -> int:
        return x

    assert set_tagged.spec.tags == frozenset({"gpu", "cuda12"})
    assert list_tagged.spec.tags == frozenset({"gpu", "cuda12"})
    assert str_tagged.spec.tags == frozenset({"gpu"})

    retagged = str_tagged.with_tags(["cpu", "avx2"])
    assert str_tagged.spec.tags == frozenset({"gpu"})
    assert retagged.spec.tags == frozenset({"cpu", "avx2"})
    assert retagged.with_tags("fp16").spec.tags == frozenset({"fp16"})
    assert retagged.with_tags(None).spec.tags == frozenset()

    for bad_empty in ("", "   ", ["gpu", ""], ["gpu", "  "]):
        with pytest.raises(ValueError, match="empty or whitespace-only"):

            @node(tags=bad_empty)
            def _bad_empty(x: int) -> int:
                return x

        with pytest.raises(ValueError, match="empty or whitespace-only"):
            str_tagged.with_tags(bad_empty)

    for bad_type in (b"gpu", bytearray(b"gpu"), 123, ["gpu", 123]):
        with pytest.raises(TypeError):

            @node(tags=bad_type)  # type: ignore[arg-type]
            def _bad_type(x: int) -> int:
                return x

        with pytest.raises(TypeError):
            str_tagged.with_tags(bad_type)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_retry", [0, -1, -5])
def test_node_rejects_non_positive_retry(bad_retry: int) -> None:
    with pytest.raises(ValueError, match="retry must be >= 1"):

        @node(retry=bad_retry)
        def fn(x: int) -> int:
            return x


@pytest.mark.parametrize("bad_retry", [True, False, 1.5, "3"])
def test_node_rejects_invalid_retry_type(bad_retry: Any) -> None:
    with pytest.raises(TypeError, match="retry must be"):

        @node(retry=bad_retry)
        def fn(x: int) -> int:
            return x


@pytest.mark.parametrize("bad_timeout", [0, 0.0, -1.0])
def test_node_rejects_non_positive_timeout(bad_timeout: float) -> None:
    with pytest.raises(ValueError, match="timeout must be > 0"):

        @node(timeout=bad_timeout)
        def fn(x: int) -> int:
            return x


@pytest.mark.parametrize("bad_timeout", [True, False, "1.0"])
def test_node_rejects_invalid_timeout_type(bad_timeout: Any) -> None:
    with pytest.raises(TypeError, match="timeout must be"):

        @node(timeout=bad_timeout)
        def fn(x: int) -> int:
            return x


def test_sync_and_async_standalone_execution() -> None:
    @node
    def add(a: int, b: int = 1) -> int:
        return a + b

    @node
    async def async_mul(a: int, b: int = 2) -> int:
        await asyncio.sleep(0.001)
        return a * b

    assert add(3, 4) == 7
    assert add.run(3) == 4
    assert asyncio.run(add.arun(5, b=6)) == 11

    # Outside an event loop, async node __call__ and .run() execute via asyncio.run
    assert async_mul(4, 3) == 12
    assert async_mul.run(4) == 8


async def test_async_adaptive_call_and_run_guard_inside_loop() -> None:
    @node
    def sync_fn(x: int) -> int:
        return x + 1

    @node
    async def async_fn(x: int) -> int:
        await asyncio.sleep(0.001)
        return x * 2

    # Sync node __call__ remains direct; .run() rejects running inside event loop
    assert sync_fn(5) == 6
    with pytest.raises(RuntimeError, match="await node.arun"):
        sync_fn.run(5)

    # Async node __call__ returns a coroutine when called inside an active event loop
    coro = async_fn(7)
    assert inspect.iscoroutine(coro)
    assert await coro == 14
    assert await async_fn.arun(9) == 18

    with pytest.raises(
        RuntimeError, match="cannot be called from a running event loop"
    ):
        async_fn.run(7)


def test_pydantic_input_and_output_validation_without_retry() -> None:
    calls = 0

    @node(retry=RetryConfig(retry_count=2, retry_delay=0.0))
    def strict_double(x: int) -> int:
        nonlocal calls
        calls += 1
        if x < 0:
            return "not_an_int"  # type: ignore[return-value]
        return x * 2

    # Valid coercion passes
    assert strict_double("21") == 42  # type: ignore[arg-type]
    assert calls == 1

    # Invalid input fails immediately without invoking fn or retrying
    with pytest.raises(ValidationInputException) as in_err:
        strict_double("not_a_number")  # type: ignore[arg-type]
    assert in_err.value.node_name == "strict_double"
    assert in_err.value.validation_error is not None
    assert calls == 1

    # Invalid output fails without retrying (ValidationOutputException.retryable=False)
    with pytest.raises(ValidationOutputException) as out_err:
        strict_double(-1)
    assert out_err.value.node_name == "strict_double"
    assert out_err.value.validation_error is not None
    assert calls == 2


def test_postponed_annotations_with_local_types() -> None:
    @dataclass
    class LocalRequest:
        amount: int

    class LocalResponse(BaseModel):
        total: int

    @node
    def sync_local(req: LocalRequest) -> LocalResponse:
        return LocalResponse(total=req.amount + 5)

    @node(name="async_local")
    async def async_local(req: LocalRequest) -> LocalResponse:
        return LocalResponse(total=req.amount * 3)

    assert sync_local.spec.params[0].annotation is LocalRequest
    assert sync_local.spec.params[0].is_domain is True
    assert sync_local.spec.output.annotation is LocalResponse
    assert sync_local.spec.output.is_domain is True
    assert sync_local(LocalRequest(amount=10)) == LocalResponse(total=15)

    assert async_local.spec.params[0].annotation is LocalRequest
    assert async_local.spec.output.annotation is LocalResponse
    assert asyncio.run(async_local.arun(LocalRequest(amount=4))) == LocalResponse(
        total=12
    )


def test_retry_shorthand_and_config_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RetryConfig, "get_delay", lambda self, attempt: 0.0)
    calls = 0

    @node(retry=3)
    def flaky(x: int) -> int:
        nonlocal calls
        calls += 1
        if calls < 4:
            raise UserBusinessException("transient")
        return x + 1

    assert flaky(10) == 11
    assert calls == 4

    calls = 0

    @node(retry=3)
    def always_bad() -> int:
        nonlocal calls
        calls += 1
        raise RuntimeError("broken")

    with pytest.raises(NodeRetryExhaustedException) as exc_info:
        always_bad()
    assert calls == 4
    assert exc_info.value.retry_count == 3
    assert isinstance(exc_info.value.last_exception, RuntimeError)


async def test_async_timeout_preserves_user_timeout_error() -> None:
    @node(timeout=0.05)
    async def too_slow() -> str:
        await asyncio.sleep(0.5)
        return "done"

    @node(timeout=0.5)
    async def user_timeout() -> str:
        await asyncio.sleep(0.001)
        raise TimeoutError("upstream socket read timeout")

    with pytest.raises(NodeTimeoutException) as exc_info:
        await too_slow.arun()
    assert exc_info.value.node_name == "too_slow"
    assert exc_info.value.timeout_seconds == 0.05

    with pytest.raises(TimeoutError, match="upstream socket read timeout") as user_err:
        await user_timeout.arun()
    assert not isinstance(user_err.value, NodeTimeoutException)


def test_sync_timeout_daemon_non_hanging_contextvar_and_user_error() -> None:
    ctx_var: contextvars.ContextVar[str] = contextvars.ContextVar(
        "trace_id", default="unset"
    )
    observed: list[tuple[str, bool]] = []

    @node(timeout=0.5)
    def read_and_mutate_ctx() -> str:
        observed.append((ctx_var.get(), threading.current_thread().daemon))
        ctx_var.set("mutated-in-worker")
        return observed[-1][0]

    token = ctx_var.set("req-123")
    try:
        assert read_and_mutate_ctx() == "req-123"
        assert observed == [("req-123", True)]
        # Worker mutation must not write back to caller ContextVar
        assert ctx_var.get() == "req-123"
    finally:
        ctx_var.reset(token)

    @node(timeout=0.05)
    def hung_sync() -> str:
        time.sleep(2.0)
        return "never"

    start = time.monotonic()
    with pytest.raises(NodeTimeoutException) as exc_info:
        hung_sync()
    elapsed = time.monotonic() - start
    assert elapsed < 0.5
    assert exc_info.value.node_name == "hung_sync"
    assert exc_info.value.timeout_seconds == 0.05

    @node(timeout=0.5)
    def sync_user_timeout() -> str:
        raise TimeoutError("user explicit timeout")

    with pytest.raises(TimeoutError, match="user explicit timeout") as user_err:
        sync_user_timeout()
    assert not isinstance(user_err.value, NodeTimeoutException)


async def test_sync_timeout_via_engine_preserves_contextvar_and_exits_fast() -> None:
    ctx_var: contextvars.ContextVar[str] = contextvars.ContextVar(
        "tenant", default="none"
    )

    @node(timeout=0.5)
    def read_tenant() -> str:
        val = ctx_var.get()
        ctx_var.set("worker-local")
        return val

    @node(timeout=0.05)
    def slow_sync() -> str:
        time.sleep(2.0)
        return "late"

    token = ctx_var.set("acme")
    try:
        assert await Engine().arun(read_tenant._to_flow()) == "acme"
        assert ctx_var.get() == "acme"
    finally:
        ctx_var.reset(token)

    start = time.monotonic()
    with pytest.raises(NodeTimeoutException):
        await Engine().arun(slow_sync._to_flow())
    assert time.monotonic() - start < 0.5


def test_sync_awaitable_fails_fast_without_retrying_and_closes_coro() -> None:
    calls = 0

    async def _helper() -> int:
        return 42

    @node(retry=RetryConfig(retry_count=3, retry_delay=0.0))
    def bad_sync() -> Any:
        nonlocal calls
        calls += 1
        return _helper()

    @node
    def passthrough(x: Any) -> Any:
        return x

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)

        with pytest.raises(TypeError, match="returned an awaitable"):
            bad_sync()
        assert calls == 1

        # Also check inside Engine execution path
        calls = 0
        with pytest.raises(TypeError, match="returned an awaitable"):
            (bad_sync >> passthrough).run()
        assert calls == 1

        gc.collect()

    unawaited = [
        w
        for w in caught
        if issubclass(w.category, RuntimeWarning) and "never awaited" in str(w.message)
    ]
    assert unawaited == []


def test_node_bind_and_try_and_pickle_guard() -> None:
    @node
    def compute(a: int, /, b: int, factor: int = 2, **meta: int) -> int:
        return (a + b) * factor + sum(meta.values())

    bound = compute.bind(b=3, factor=10)
    # Original node remains unmodified
    assert list(inspect.signature(compute).parameters) == [
        "a",
        "b",
        "factor",
        "meta",
    ]
    assert list(inspect.signature(bound).parameters) == ["a", "meta"]
    assert bound(2, bonus=4) == (2 + 3) * 10 + 4

    with pytest.raises(WiringError, match="unknown parameter"):
        may_fail_target = compute.bind(b=1)
        _ = may_fail_target
        node(lambda a: a, name="fixed_sig").bind(nonexistent=1)

    @node
    def sum_varargs(*nums: int, **weights: int) -> int:
        return sum(nums) + sum(weights.values())

    assert sum_varargs(1, 2, bonus=3) == 6
    with pytest.raises(ValidationInputException):
        sum_varargs("bad")  # type: ignore[arg-type]
    with pytest.raises(ValidationInputException):
        sum_varargs(1, bonus="bad")  # type: ignore[arg-type]

    @node
    def may_fail(flag: bool) -> int:
        if not flag:
            raise ValueError("bad flag")
        return 99

    safe = may_fail.try_()
    ok_res = safe(True)
    assert isinstance(ok_res, Result)
    assert ok_res.ok is True
    assert ok_res.unwrap() == 99

    err_res = safe(False)
    assert err_res.ok is False
    assert isinstance(err_res.error, ValueError)
    assert err_res.node_name == "may_fail"
    with pytest.raises(ValueError, match="bad flag"):
        err_res.unwrap()

    assert "may_fail" in may_fail.to_mermaid()
    assert may_fail.with_engine(Engine()).run(True) == 99

    with pytest.raises(TypeError, match="not pickle-serializable"):
        pickle.dumps(may_fail)


async def test_sync_node_retry_and_timeout_inside_engine() -> None:
    calls_no_timeout = 0

    @node(retry=RetryConfig(retry_count=2, retry_delay=0.0))
    def flaky_sync_no_timeout(x: int) -> int:
        nonlocal calls_no_timeout
        calls_no_timeout += 1
        if calls_no_timeout == 1:
            raise RuntimeError("transient")
        return x + 1

    calls_with_timeout = 0

    @node(retry=RetryConfig(retry_count=2, retry_delay=0.0), timeout=0.5)
    def flaky_sync_timeout(x: int) -> int:
        nonlocal calls_with_timeout
        calls_with_timeout += 1
        if calls_with_timeout == 1:
            raise RuntimeError("transient timeout path")
        return x * 2

    res = await (flaky_sync_no_timeout >> flaky_sync_timeout).arun(4)
    assert res == 10
    assert calls_no_timeout == 2
    assert calls_with_timeout == 2

    @node(retry=RetryConfig(retry_count=1, retry_delay=0.0), timeout=0.5)
    def always_fail_timeout(x: int) -> int:
        raise ValueError(f"boom {x}")

    with pytest.raises(NodeRetryExhaustedException):
        await always_fail_timeout.arun(1)

    @node(retry=RetryConfig(retry_count=1, retry_delay=0.0))
    def always_fail_no_timeout(x: int) -> int:
        raise ValueError(f"boom {x}")

    with pytest.raises(NodeRetryExhaustedException):
        await always_fail_no_timeout.arun(1)


def test_retry_func_name_helpers_and_local_runner_guards() -> None:
    import functools

    from streamlet import LocalRunner
    from streamlet.retry import get_func_name

    def base_fn(a: int, b: int) -> int:
        return a + b

    partial_fn = functools.partial(base_fn, 1)
    assert get_func_name(partial_fn) == "base_fn"

    class NamedCallable:
        name = "custom_callable"

        def __call__(self, x: int) -> int:
            return x

    class AnonCallable:
        def __call__(self, x: int) -> int:
            return x

    assert get_func_name(NamedCallable()) == "custom_callable"
    assert get_func_name(AnonCallable(), fallback_name="fb") == "fb"
    assert get_func_name(AnonCallable()) == "unknown_function"

    @node
    async def async_only(x: int) -> int:
        return x

    with pytest.raises(TypeError, match="only supports sync nodes"):
        LocalRunner().execute_sync(async_only.spec, (1,), {})


async def test_parallel_copy_fallback_and_unresolved_forward_ref_graceful() -> None:
    @dataclass
    class UnpicklableBox:
        value: int
        lock: threading.Lock

    @node
    def make_box() -> UnpicklableBox:
        return UnpicklableBox(value=7, lock=threading.Lock())

    @node
    def read_a(box: UnpicklableBox) -> int:
        return box.value

    @node
    def read_b(box: UnpicklableBox) -> int:
        return box.value + 1

    @node
    def add_pair(items: list[int]) -> int:
        return sum(items)

    assert await (make_box >> [read_a, read_b] >> add_pair).arun() == 15

    # Partially unresolved forward annotation falls back cleanly without crashing
    @node
    def partial_forward(x: int, ghost: NonExistentForwardType) -> int:  # type: ignore[name-defined] # noqa: F821
        del ghost
        return x * 2

    assert partial_forward(5, "anything") == 10


def test_node_bind_before_varargs_and_direct_sync_subflow_execution() -> None:
    from streamlet import Flow

    # Fix #4: binding POSITIONAL_OR_KEYWORD or POSITIONAL_ONLY before *extra
    @node
    def compute_varpos(
        a: int, /, b: int, factor: int = 2, *extra: int, **meta: int
    ) -> int:
        return (a + b) * factor + sum(extra) + sum(meta.values())

    bound_b = compute_varpos.bind(b=3, factor=10)
    assert bound_b(2, 1, 5, bonus=4) == (2 + 3) * 10 + 1 + 5 + 4

    bound_a = compute_varpos.bind(a=2, b=3)
    assert bound_a(10, 1, 2) == (2 + 3) * 10 + 1 + 2

    # Fix #6: direct sync_subflow(x) and sync_subflow.run(x) execute the returned Flow
    @node
    def add_one(x: int) -> int:
        return x + 1

    @node
    def mul_ten(x: int) -> int:
        return x * 10

    @node
    def sync_subflow(start: int) -> Flow[int]:
        return add_one.bind(x=start) >> mul_ten

    assert sync_subflow(4) == 50
    assert sync_subflow.run(4) == 50
    assert asyncio.run(sync_subflow.arun(4)) == 50

    @node
    def bad_sync_subflow(start: int) -> Flow[int]:
        del start
        return "not_a_flow"  # type: ignore[return-value]

    safe_res = bad_sync_subflow.try_()(1)
    assert isinstance(safe_res, Result)
    assert safe_res.ok is False
    assert isinstance(safe_res.error, ValidationOutputException)


def test_timed_out_sync_node_stops_retrying_direct() -> None:
    # T1 (direct sync path): timed-out sync node must not keep retrying in background
    attempts = 0
    done_gate = threading.Event()

    @node(retry=RetryConfig(retry_count=3, retry_delay=0.02), timeout=0.05)
    def slow_sync_retry() -> int:
        nonlocal attempts
        attempts += 1
        done_gate.wait(0.15)
        raise RuntimeError("should not retry")

    with pytest.raises(NodeTimeoutException):
        slow_sync_retry()

    time.sleep(0.16)
    assert attempts == 1
