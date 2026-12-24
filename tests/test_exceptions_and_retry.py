"""Tests for exceptions, RetryPolicy, Retry/Timeout middlewares, and LocalWorker."""

from __future__ import annotations

import asyncio
import contextvars
import copy
import gc
import inspect
import pickle
import sys
import threading
import warnings
from dataclasses import FrozenInstanceError
from typing import Any
from unittest.mock import patch

import pytest
from tenacity import RetryError

import streamlet
import streamlet.plugins
from streamlet import (
    Engine,
    MaxStepsError,
    Node,
    NodeTimeoutError,
    NodeValidationError,
    RetryExhaustedError,
    RetryPolicy,
    StreamletError,
    WiringError,
    node,
)
from streamlet.plugins import (
    InMemoryStore,
    LocalWorker,
    RetryMiddleware,
    TaskContext,
    TaskEvent,
    TaskSpec,
    TaskStatus,
    TimeoutMiddleware,
    Worker,
)
from tests.conftest import RecordingObserver, TrackingStore

EXPECTED_TOP_EXPORTS = {
    "Depends",
    "Engine",
    "Flow",
    "MaxStepsError",
    "Node",
    "NodeTimeoutError",
    "NodeValidationError",
    "Result",
    "RetryExhaustedError",
    "RetryPolicy",
    "StreamletError",
    "WiringError",
    "loop",
    "node",
    "safe",
}

EXPECTED_PLUGIN_EXPORTS = {
    "ArtifactRef",
    "ArtifactStore",
    "FlowGraph",
    "GraphEdge",
    "GraphNode",
    "InMemoryStore",
    "LocalWorker",
    "LoggingPlugin",
    "NextTaskCall",
    "Observer",
    "RetryMiddleware",
    "StreamletPlugin",
    "TaskContext",
    "TaskEvent",
    "TaskMiddleware",
    "TaskSpec",
    "TaskStatus",
    "TimeoutMiddleware",
    "ValidationMiddleware",
    "Worker",
    "render_mermaid",
}


def test_public_exports_exact_counts_and_no_node_to_flow() -> None:
    assert set(streamlet.__all__) == EXPECTED_TOP_EXPORTS
    assert len(streamlet.__all__) == 15
    for name in streamlet.__all__:
        assert hasattr(streamlet, name)

    assert set(streamlet.plugins.__all__) == EXPECTED_PLUGIN_EXPORTS
    assert len(streamlet.plugins.__all__) == 21
    for name in streamlet.plugins.__all__:
        assert hasattr(streamlet.plugins, name)

    assert not hasattr(Node, "_to_flow")


def test_exception_hierarchy_and_pickle_deepcopy_roundtrips() -> None:
    assert issubclass(NodeTimeoutError, StreamletError)
    assert issubclass(NodeTimeoutError, TimeoutError)
    for cls in (
        WiringError,
        NodeValidationError,
        NodeTimeoutError,
        RetryExhaustedError,
        MaxStepsError,
    ):
        assert issubclass(cls, StreamletError)

    root = ValueError("underlying")
    cases: list[StreamletError] = [
        StreamletError("base", node_name="n0", context={"k": 1}),
        WiringError("wire", node_name="n1", context={"edge": "a->b"}),
        NodeValidationError(
            "bad in",
            phase="input",
            validation_error="raw_err",
            node_name="n2",
            context={"field": "x"},
        ),
        NodeValidationError("bad out", phase="output", node_name="n2b"),
        NodeTimeoutError(
            "too slow", node_name="n3", timeout_seconds=2.5, context={"s": 1}
        ),
        RetryExhaustedError(
            "exhausted",
            node_name="n4",
            attempts=3,
            last_exception=root,
            context={"a": 3},
        ),
        MaxStepsError("limit", node_name="n5", steps=6, max_steps=5, context={"l": 1}),
    ]

    for err in cases:
        assert err.retryable is False
        assert type(err).retryable is False
        for clone in (pickle.loads(pickle.dumps(err)), copy.deepcopy(err)):
            assert type(clone) is type(err)
            assert str(clone) == str(err)
            assert clone.node_name == err.node_name
            assert clone.context == err.context
            assert clone.retryable is False
            if isinstance(err, NodeValidationError):
                assert isinstance(clone, NodeValidationError)
                assert clone.phase == err.phase
                assert clone.validation_error == err.validation_error
            if isinstance(err, NodeTimeoutError):
                assert isinstance(clone, NodeTimeoutError)
                assert clone.timeout_seconds == err.timeout_seconds
            if isinstance(err, RetryExhaustedError):
                assert isinstance(clone, RetryExhaustedError)
                assert clone.attempts == err.attempts
                assert type(clone.last_exception) is type(err.last_exception)
                assert str(clone.last_exception) == str(err.last_exception)
            if isinstance(err, MaxStepsError):
                assert isinstance(clone, MaxStepsError)
                assert clone.steps == err.steps
                assert clone.max_steps == err.max_steps

    # Shallow copy protects caller mapping from mutating exception context
    source_ctx = {"a": 1}
    base = StreamletError("m", context=source_ctx)
    source_ctx["a"] = 99
    assert base.context == {"a": 1}

    with pytest.raises(ValueError, match="phase must be 'input' or 'output'"):
        NodeValidationError("bad", phase="other")  # type: ignore[arg-type]


def test_retry_policy_defaults_immutability_and_validation() -> None:
    policy = RetryPolicy()
    assert policy.max_attempts == 3
    assert policy.initial_delay == 0.5
    assert policy.backoff == 2.0
    assert policy.max_delay == 60.0
    assert policy.jitter == 0.0
    assert policy.retry_on == (Exception,)

    with pytest.raises(FrozenInstanceError):
        policy.max_attempts = 5  # type: ignore[misc]

    for bad_int in (0, -1):
        with pytest.raises(ValueError, match="max_attempts must be >= 1"):
            RetryPolicy(max_attempts=bad_int)
    for bad_type in (True, False, 1.5, "3"):
        with pytest.raises(TypeError, match="max_attempts must be an int"):
            RetryPolicy(max_attempts=bad_type)  # type: ignore[arg-type]

    for field_name in ("initial_delay", "max_delay", "jitter"):
        with pytest.raises(ValueError, match=f"{field_name} must be >= 0"):
            RetryPolicy(**{field_name: -0.1})
        for non_finite in (float("nan"), float("inf"), float("-inf"), 10**400):
            with pytest.raises(ValueError, match=f"{field_name} must be finite"):
                RetryPolicy(**{field_name: non_finite})
        for bad_num in (True, False, "1.0"):
            with pytest.raises(TypeError, match=f"{field_name} must be a real number"):
                RetryPolicy(**{field_name: bad_num})  # type: ignore[arg-type]

    for bad_backoff in (0.0, -2.0):
        with pytest.raises(ValueError, match="backoff must be > 0"):
            RetryPolicy(backoff=bad_backoff)
    with pytest.raises(ValueError, match="backoff must be >= 1.0"):
        RetryPolicy(backoff=0.5)
    with pytest.raises(ValueError, match="backoff must be finite"):
        RetryPolicy(backoff=float("nan"))

    with pytest.raises(TypeError, match="must be a tuple"):
        RetryPolicy(retry_on=[ValueError])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty tuple"):
        RetryPolicy(retry_on=())
    for bad_exc in ((BaseException,), (True,), ("ValueError",)):
        with pytest.raises(TypeError, match="Exception subclasses"):
            RetryPolicy(retry_on=bad_exc)  # type: ignore[arg-type]


def test_retry_policy_should_retry_and_wait_bounds() -> None:
    policy = RetryPolicy(max_attempts=4, retry_on=(ValueError,))
    assert policy.should_retry(ValueError("ok")) is True
    assert policy.should_retry(RuntimeError("wrong")) is False
    assert policy.should_retry(asyncio.CancelledError()) is False
    assert policy.should_retry(KeyboardInterrupt()) is False
    assert policy.should_retry(WiringError("no retry")) is False

    non_retryable = ValueError("fatal")
    non_retryable.retryable = False  # type: ignore[attr-defined]
    assert policy.should_retry(non_retryable) is False

    # Build wait helper checks via minimal RetryCallState stub
    class _State:
        def __init__(self, attempt_number: int) -> None:
            self.attempt_number = attempt_number

    # initial_delay=0.0 must not hit Tenacity wait_exponential(0.0) OverflowError
    zero_wait = RetryPolicy(initial_delay=0.0, max_delay=10.0).build_wait()
    assert zero_wait(_State(1025)) == 0.0  # type: ignore[arg-type]
    assert zero_wait(_State(10000)) == 0.0  # type: ignore[arg-type]

    zero_max = RetryPolicy(initial_delay=2.0, max_delay=0.0, jitter=5.0).build_wait()
    assert zero_max(_State(5)) == 0.0  # type: ignore[arg-type]

    zero_init_jitter = RetryPolicy(
        initial_delay=0.0, max_delay=0.25, jitter=5.0
    ).build_wait()
    assert type(zero_init_jitter) is not type(zero_wait)
    assert all(0.0 <= zero_init_jitter(_State(5)) <= 0.25 for _ in range(30))  # type: ignore[arg-type]

    zero_init_uncapped = RetryPolicy(
        initial_delay=0.0, max_delay=60.0, jitter=1.0
    ).build_wait()
    uncapped_draws = [zero_init_uncapped(_State(5)) for _ in range(30)]  # type: ignore[arg-type]
    assert all(0.0 <= d <= 1.0 for d in uncapped_draws)
    assert len(set(uncapped_draws)) > 1
    assert any(d > 0.0 for d in uncapped_draws)

    fixed_wait = RetryPolicy(initial_delay=1.5, backoff=1.0, max_delay=1.0).build_wait()
    assert fixed_wait(_State(3)) == 1.0  # type: ignore[arg-type]

    exp_wait = RetryPolicy(initial_delay=0.5, backoff=2.0, max_delay=1.5).build_wait()
    assert exp_wait(_State(1)) == 0.5  # type: ignore[arg-type]
    assert exp_wait(_State(2)) == 1.0  # type: ignore[arg-type]
    assert exp_wait(_State(4)) == 1.5  # type: ignore[arg-type]

    jitter_wait = RetryPolicy(
        initial_delay=0.5, backoff=2.0, max_delay=60.0, jitter=1.0
    ).build_wait()
    jitter_draws = [jitter_wait(_State(3)) for _ in range(30)]  # type: ignore[arg-type]
    assert all(2.0 <= d <= 3.0 for d in jitter_draws)
    assert len(set(jitter_draws)) > 1

    jitter_capped = RetryPolicy(
        initial_delay=0.5, backoff=2.0, max_delay=1.0, jitter=3.0
    ).build_wait()
    assert all(0.5 <= jitter_capped(_State(1)) <= 1.0 for _ in range(30))  # type: ignore[arg-type]
    assert jitter_capped(_State(5)) == 1.0  # type: ignore[arg-type]

    predicate = policy.build_retry()
    assert predicate is not None


async def test_retry_middleware_attempts_exhaustion_and_store_outside_onion() -> None:
    calls = 0

    @node(retry=RetryPolicy(max_attempts=3, initial_delay=0.0))
    async def flaky_then_ok(x: int) -> int:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ValueError(f"attempt {calls}")
        return x * 2

    obs = RecordingObserver()
    store = TrackingStore(fail_put_times=1, fail_put_exc=OSError("disk full"))
    eng = Engine(observers=[obs], store=store)

    # First run fails inside store.put AFTER worker succeeds -> worker must NOT retry
    worker_calls = 0

    @node(retry=RetryPolicy(max_attempts=3, initial_delay=0.0))
    async def once_ok(x: int) -> int:
        nonlocal worker_calls
        worker_calls += 1
        return x + 1

    with pytest.raises(OSError, match="disk full"):
        await eng.arun(once_ok, 1)
    assert worker_calls == 1
    assert obs.statuses_for("once_ok") == [
        TaskStatus.QUEUED,
        TaskStatus.RUNNING,
        TaskStatus.FAILED,
    ]
    assert obs.events[-1].attempt == 1

    # Second run succeeds on attempt 3 -> terminal event carries attempt == 3
    obs2 = RecordingObserver()
    eng2 = Engine(observers=[obs2])
    assert await eng2.arun(flaky_then_ok, 5) == 10
    assert calls == 3
    retrying = [e for e in obs2.events if e.status == TaskStatus.RETRYING]
    assert [e.attempt for e in retrying] == [2, 3]
    completed = [e for e in obs2.events if e.status == TaskStatus.COMPLETED]
    assert completed[-1].attempt == 3

    # max_attempts=1 re-raises original exception without RetryExhaustedError
    @node(retry=RetryPolicy(max_attempts=1, initial_delay=0.0))
    def single_fail() -> int:
        raise ValueError("direct")

    with pytest.raises(ValueError, match="direct"):
        await eng2.arun(single_fail)

    # max_attempts>1 wraps into RetryExhaustedError with last_exception
    @node(retry=RetryPolicy(max_attempts=2, initial_delay=0.0))
    def always_fail() -> int:
        raise KeyError("missing")

    with pytest.raises(RetryExhaustedError) as exc_info:
        await eng2.arun(always_fail)
    assert exc_info.value.attempts == 2
    assert isinstance(exc_info.value.last_exception, KeyError)


async def test_retry_middleware_does_not_hijack_user_retry_error_or_cancel() -> None:
    calls = 0

    @node(retry=RetryPolicy(max_attempts=3, initial_delay=0.0, retry_on=(ValueError,)))
    async def raises_tenacity_retry_error() -> int:
        nonlocal calls
        calls += 1
        raise RetryError(last_attempt=None)  # type: ignore[arg-type]

    with pytest.raises(RetryError):
        await Engine().arun(raises_tenacity_retry_error)
    assert calls == 1

    # Pre-set cancel_event stops execution before attempt 1 even when retry is None
    mw = RetryMiddleware()
    pre_cancelled = threading.Event()
    pre_cancelled.set()
    invoked = False

    async def _next(
        _t: TaskSpec, _a: tuple[Any, ...], _k: dict[str, Any], _c: TaskContext
    ) -> Any:
        nonlocal invoked
        invoked = True
        return 1

    spec = TaskSpec(
        id="t1",
        name="n",
        fn=lambda: 1,
        kind="sync",
        signature=inspect.signature(lambda: 1),
        retry=None,
    )
    ctx = TaskContext(
        run_id="r", task_id="t1", store=InMemoryStore(), cancel_event=pre_cancelled
    )
    with pytest.raises(asyncio.CancelledError):
        await mw(_next, spec, (), {}, ctx)
    assert invoked is False

    # cancel_event set during attempt 1 prevents phantom RETRYING events
    cancel_ev = threading.Event()
    emitted: list[TaskEvent] = []

    async def _emit(ev: TaskEvent) -> None:
        emitted.append(ev)

    async def _fail_and_cancel(
        _t: TaskSpec, _a: tuple[Any, ...], _k: dict[str, Any], _c: TaskContext
    ) -> Any:
        cancel_ev.set()
        raise ValueError("transient")

    retry_spec = TaskSpec(
        id="t2",
        name="n2",
        fn=lambda: 1,
        kind="sync",
        signature=inspect.signature(lambda: 1),
        retry=RetryPolicy(max_attempts=3, initial_delay=0.0),
    )
    retry_ctx = TaskContext(
        run_id="r",
        task_id="t2",
        store=InMemoryStore(),
        cancel_event=cancel_ev,
        emit=_emit,
    )
    # After attempt 1 fails with cancel_ev set, _should_retry returns False, so Tenacity
    # re-raises the original ValueError immediately with zero phantom RETRYING events.
    with pytest.raises(ValueError, match="transient"):
        await mw(_fail_and_cancel, retry_spec, (), {}, retry_ctx)
    assert [e for e in emitted if e.status == TaskStatus.RETRYING] == []

    # retry with ctx.emit=None still retries and succeeds cleanly
    no_emit_calls = 0

    async def _flaky_no_emit(
        _t: TaskSpec, _a: tuple[Any, ...], _k: dict[str, Any], _c: TaskContext
    ) -> Any:
        nonlocal no_emit_calls
        no_emit_calls += 1
        if no_emit_calls == 1:
            raise ValueError("once")
        return "ok"

    no_emit_ctx = TaskContext(run_id="r", task_id="t3", store=InMemoryStore())
    assert await mw(_flaky_no_emit, retry_spec, (), {}, no_emit_ctx) == "ok"
    assert no_emit_calls == 2

    # Reject duplicate RetryMiddleware when use_defaults=True
    with pytest.raises(ValueError, match="already mounted"):
        Engine(middlewares=[RetryMiddleware()])
    eng = Engine()
    with pytest.raises(ValueError, match="already mounted"):
        eng.add_middleware(RetryMiddleware())

    # Allowed when use_defaults=False
    custom_eng = Engine(use_defaults=False, middlewares=[RetryMiddleware()])
    assert len(custom_eng.middlewares) == 1


async def test_timeout_middleware_contextvar_cancel_isolation_and_user_error() -> None:
    ctx_var: contextvars.ContextVar[str] = contextvars.ContextVar(
        "trace", default="none"
    )
    observed: list[tuple[str, bool]] = []

    @node(timeout=2.0)
    def read_ctx() -> str:
        observed.append((ctx_var.get(), threading.current_thread().daemon))
        ctx_var.set("worker-local")
        return observed[-1][0]

    token = ctx_var.set("req-1")
    try:
        assert await Engine().arun(read_ctx) == "req-1"
        assert observed == [("req-1", True)]
        assert ctx_var.get() == "req-1"
    finally:
        ctx_var.reset(token)

    @node(timeout=2.0)
    async def user_timeout() -> str:
        raise TimeoutError("socket read timeout")

    with pytest.raises(TimeoutError, match="socket read timeout") as user_err:
        await Engine().arun(user_timeout)
    assert not isinstance(user_err.value, NodeTimeoutError)

    # Inner NodeTimeoutError must NOT poison caller's cancel_event
    outer_cancel = threading.Event()
    mw = TimeoutMiddleware()
    spec = TaskSpec(
        id="t",
        name="outer",
        fn=lambda: 1,
        kind="sync",
        signature=inspect.signature(lambda: 1),
        timeout=5.0,
    )
    ctx = TaskContext(
        run_id="r", task_id="t", store=InMemoryStore(), cancel_event=outer_cancel
    )

    async def _raise_inner(
        _t: TaskSpec, _a: tuple[Any, ...], _k: dict[str, Any], _c: TaskContext
    ) -> Any:
        raise NodeTimeoutError(
            "inner timed out", node_name="inner", timeout_seconds=0.1
        )

    with pytest.raises(NodeTimeoutError, match="inner timed out"):
        await mw(_raise_inner, spec, (), {}, ctx)
    assert not outer_cancel.is_set()

    # Non-finite timeout rejected directly at TimeoutMiddleware SPI
    nan_spec = TaskSpec(
        id="t_nan",
        name="nan",
        fn=lambda: 1,
        kind="sync",
        signature=inspect.signature(lambda: 1),
        timeout=float("nan"),
    )
    with pytest.raises(ValueError, match="timeout must be finite"):
        await mw(_raise_inner, nan_spec, (), {}, ctx)

    # Cooperative sync timeout stops retrying and exits via cancel_event
    attempts = 0
    release = threading.Event()

    class _CancelAwareWorker:
        @property
        def tags(self) -> frozenset[str]:
            return frozenset()

        async def execute(
            self,
            task: TaskSpec,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            task_ctx: TaskContext,
        ) -> Any:
            nonlocal attempts
            del task, args, kwargs
            attempts += 1
            assert task_ctx.cancel_event is not None
            ev = task_ctx.cancel_event

            def _wait_for_cancel() -> None:
                try:
                    ev.wait(5.0)
                finally:
                    release.set()

            await asyncio.to_thread(_wait_for_cancel)
            raise RuntimeError("cancelled attempt")

    @node(retry=RetryPolicy(max_attempts=3, initial_delay=0.0), timeout=0.03)
    def slow_sync() -> int:
        return 1

    eng = Engine(default_worker=_CancelAwareWorker())
    with pytest.raises(NodeTimeoutError):
        await eng.arun(slow_sync)
    assert release.wait(timeout=1.0)
    assert attempts == 1

    # External CancelledError sets caller cancel_event and propagates
    ext_cancel = threading.Event()
    ext_ctx = TaskContext(
        run_id="r", task_id="t", store=InMemoryStore(), cancel_event=ext_cancel
    )

    async def _cancelled(
        _t: TaskSpec, _a: tuple[Any, ...], _k: dict[str, Any], _c: TaskContext
    ) -> Any:
        raise asyncio.CancelledError("caller cancelled")

    with pytest.raises(asyncio.CancelledError):
        await mw(_cancelled, spec, (), {}, ext_ctx)
    assert ext_cancel.is_set()


async def test_timeout_middleware_py310_fallback_branches() -> None:
    mw = TimeoutMiddleware()
    spec = TaskSpec(
        id="p310",
        name="p310",
        fn=lambda: 1,
        kind="sync",
        signature=inspect.signature(lambda: 1),
        timeout=1.0,
    )
    fast_spec = TaskSpec(
        id="p310_fast",
        name="p310_fast",
        fn=lambda: 1,
        kind="sync",
        signature=inspect.signature(lambda: 1),
        timeout=0.02,
    )
    ctx = TaskContext(run_id="r", task_id="p310", store=InMemoryStore())

    with patch.object(sys, "version_info", (3, 10, 14, "final", 0)):
        # Normal completion
        async def _ok(
            _t: TaskSpec, _a: tuple[Any, ...], _k: dict[str, Any], _c: TaskContext
        ) -> Any:
            return "ok310"

        assert await mw(_ok, spec, (), {}, ctx) == "ok310"

        # User exception propagates intact
        async def _boom(
            _t: TaskSpec, _a: tuple[Any, ...], _k: dict[str, Any], _c: TaskContext
        ) -> Any:
            raise KeyError("k310")

        with pytest.raises(KeyError, match="k310"):
            await mw(_boom, spec, (), {}, ctx)

        # Timeout sets cancel_event and raises NodeTimeoutError
        gate = asyncio.Event()

        async def _hang(
            _t: TaskSpec, _a: tuple[Any, ...], _k: dict[str, Any], _c: TaskContext
        ) -> Any:
            await gate.wait()

        ev = threading.Event()
        ev_ctx = TaskContext(
            run_id="r", task_id="p310", store=InMemoryStore(), cancel_event=ev
        )
        with pytest.raises(NodeTimeoutError) as timeout_info:
            await mw(_hang, fast_spec, (), {}, ev_ctx)
        assert timeout_info.value.node_name == "p310_fast"
        assert ev.is_set()

        # External task cancellation propagates CancelledError and cleans up inner task
        ext_started = asyncio.Event()
        ext_gate = asyncio.Event()
        inner_cancelled = False

        async def _hang_ext(
            _t: TaskSpec, _a: tuple[Any, ...], _k: dict[str, Any], _c: TaskContext
        ) -> Any:
            nonlocal inner_cancelled
            ext_started.set()
            try:
                await ext_gate.wait()
            except asyncio.CancelledError:
                inner_cancelled = True
                raise

        ext_ev = threading.Event()
        ext_ctx = TaskContext(
            run_id="r", task_id="p310", store=InMemoryStore(), cancel_event=ext_ev
        )
        task = asyncio.create_task(mw(_hang_ext, spec, (), {}, ext_ctx))
        await ext_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert inner_cancelled is True
        assert ext_ev.is_set() is True

        # Inner CancelledError also propagates CancelledError (never NodeTimeoutError)
        async def _inner_cancel(
            _t: TaskSpec, _a: tuple[Any, ...], _k: dict[str, Any], _c: TaskContext
        ) -> Any:
            raise asyncio.CancelledError("inner")

        with pytest.raises(asyncio.CancelledError):
            await mw(_inner_cancel, spec, (), {}, ctx)


async def test_local_worker_sync_awaitable_and_daemon_cancel() -> None:
    calls = 0

    async def _helper() -> int:
        return 7

    @node(retry=RetryPolicy(max_attempts=3, initial_delay=0.0))
    def bad_sync() -> Any:
        nonlocal calls
        calls += 1
        return _helper()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with pytest.raises(TypeError, match="returned an awaitable"):
            await Engine().arun(bad_sync)
        assert calls == 1
        gc.collect()

    unawaited = [
        w
        for w in caught
        if issubclass(w.category, RuntimeWarning) and "never awaited" in str(w.message)
    ]
    assert unawaited == []

    # Pre-cancelled daemon thread skips execution and raises CancelledError
    worker: Worker = LocalWorker(tags="cpu")
    assert worker.tags == frozenset({"cpu"})
    pre_cancel = threading.Event()
    pre_cancel.set()
    ran = False

    def _sync_fn() -> int:
        nonlocal ran
        ran = True
        return 1

    spec = TaskSpec(
        id="w1",
        name="w1",
        fn=_sync_fn,
        kind="sync",
        signature=inspect.signature(_sync_fn),
        timeout=1.0,
    )
    ctx = TaskContext(
        run_id="r", task_id="w1", store=InMemoryStore(), cancel_event=pre_cancel
    )
    with pytest.raises(asyncio.CancelledError):
        await worker.execute(spec, (), {}, ctx)
    assert ran is False

    # Non-coroutine awaitable returned from sync @node raises non-retryable TypeError
    awaitable_calls = 0

    class _CustomAwaitable:
        def __await__(self) -> Any:
            return iter(())

    @node(retry=RetryPolicy(max_attempts=3, initial_delay=0.0))
    def bad_sync_awaitable() -> Any:
        nonlocal awaitable_calls
        awaitable_calls += 1
        return _CustomAwaitable()

    with pytest.raises(TypeError, match="returned an awaitable") as await_err:
        await Engine().arun(bad_sync_awaitable)
    assert getattr(await_err.value, "retryable", None) is False
    assert awaitable_calls == 1

    # Exception raised on daemon thread propagates cleanly
    def _boom_sync() -> int:
        raise ValueError("daemon boom")

    boom_spec = TaskSpec(
        id="w2",
        name="w2",
        fn=_boom_sync,
        kind="sync",
        signature=inspect.signature(_boom_sync),
        timeout=1.0,
    )
    ok_ctx = TaskContext(run_id="r", task_id="w2", store=InMemoryStore())
    with pytest.raises(ValueError, match="daemon boom"):
        await worker.execute(boom_spec, (), {}, ok_ctx)
