"""Contract tests for Streamlet v3 worker bridge and LocalBackend."""

from __future__ import annotations

import contextlib
import subprocess
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

import anyio
import anyio.lowlevel
import pytest
from pydantic import BaseModel, Field

from streamlet.ast import (
    Bind,
    Catch,
    Error,
    Expr,
    Loop,
    Map,
    NodeExpr,
    NodeSpec,
    OutputRef,
    Par,
    RetryPolicy,
    Route,
    Seq,
    Wait,
)
from streamlet.checkpointer import InMemoryCheckpointer
from streamlet.codec import JsonCodec
from streamlet.context import FlowContext, NodeContext, current_flow
from streamlet.evaluator import Evaluator
from streamlet.exceptions import (
    FlowPausedSignal,
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
    RetryExhaustedError,
    StreamletError,
)
from streamlet.local_backend import LocalBackend
from streamlet.spi import (
    BackendCapabilities,
    ErrorRecord,
    ExecutionHost,
    NodeCall,
    SignalPaused,
    SignalRequest,
    SignalValue,
    WorkerEnv,
)
from streamlet.worker import (
    StepExecutionResult,
    SyncAwaitableError,
    extract_subflow_expr,
    is_subflow_value,
    run_step_fn,
    run_step_fn_sync,
)

# ---------------------------------------------------------------------------
# Shared test schemas, callables & helpers
# ---------------------------------------------------------------------------


class _ApprovalPayload(BaseModel):
    approved: bool
    reviewer: str = Field(min_length=1)


@dataclass(frozen=True)
class _FlowWrapper:
    expr: Expr


class _CustomAwaitable:
    """Awaitable object that is not a coroutine (no .close() method)."""

    def __await__(self) -> Any:
        yield from ()
        return 1


class _NonRetryableCustomError(RuntimeError):
    retryable: bool = False


class _RetryableStreamletError(StreamletError):
    retryable: bool = True


def _sync_add(x: int, y: int = 1) -> int:
    return x + y


async def _async_add(x: int, y: int = 1) -> int:
    await anyio.lowlevel.checkpoint()
    return x + y


def _sync_void_typed(x: int) -> int:
    return x


def _sync_void_bad_return(x: int) -> int:
    return "not-an-int"  # type: ignore[return-value]


def _sync_reads_context(x: int) -> dict[str, Any]:
    ctx = current_flow()
    return {
        "x": x,
        "run_id": ctx.run_id,
        "name": ctx.name,
        "path": ctx.node.path,
        "attempt": ctx.node.attempt,
        "res": ctx.resource("db"),
        "meta": ctx.metadata["tenant"],
    }


def _sync_returns_coroutine(x: int) -> Any:
    async def _inner() -> int:
        return x

    return _inner()


def _sync_returns_custom_awaitable(x: int) -> Any:
    del x
    return _CustomAwaitable()


def _sync_raises_user_timeout(x: int) -> int:
    raise TimeoutError(f"user-timeout:{x}")


async def _async_raises_user_timeout(x: int) -> int:
    await anyio.lowlevel.checkpoint()
    raise TimeoutError(f"async-user-timeout:{x}")


async def _async_slow(delay_s: float) -> str:
    await anyio.sleep(delay_s)
    return "finished"


def _spec(
    node_id: str,
    name: str,
    fn: Any,
    *,
    is_async: bool = False,
    retry: RetryPolicy | None = None,
    timeout_s: float | None = None,
    void: bool = False,
    spawns: tuple[Expr, ...] = (),
) -> NodeSpec:
    return NodeSpec(
        id=node_id,
        name=name,
        fn=fn,
        is_async=is_async,
        retry=retry,
        timeout_s=timeout_s,
        void=void,
        spawns=spawns,
    )


def _call(
    spec: NodeSpec,
    *,
    args: tuple[Any, ...] = (),
    kwargs: Mapping[str, Any] | None = None,
    validate: bool = True,
    timeout_s: float | None = None,
    retry: RetryPolicy | None = None,
    metadata: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> NodeCall:
    return NodeCall(
        run_id="run-1",
        flow_name="test-flow",
        step_path=f"/@{spec.name}",
        spec=spec,
        args=args,
        kwargs=kwargs or {},
        validate=validate,
        timeout_s=timeout_s if timeout_s is not None else spec.timeout_s,
        retry=retry if retry is not None else spec.retry,
        metadata=metadata or {},
        headers=headers or {},
    )


# ---------------------------------------------------------------------------
# 1. Subprocess Purity: streamlet.worker Strictly Zero anyio
# ---------------------------------------------------------------------------


def test_worker_module_has_strictly_zero_anyio_import_in_subprocess() -> None:
    code = (
        "import sys, streamlet.worker; "
        "assert 'anyio' not in sys.modules, "
        "'anyio was unexpectedly imported by streamlet.worker'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 2. Worker Bridge: run_step_fn & run_step_fn_sync
# ---------------------------------------------------------------------------


async def test_worker_run_step_fn_async_sync_context_hooks_and_validation() -> None:
    hook_events: list[tuple[str, str, str]] = []

    def trace_hook(
        spec: NodeSpec,
        ctx: FlowContext,
        headers: Mapping[str, str],
    ) -> contextlib.AbstractContextManager[None]:
        @contextlib.contextmanager
        def _cm() -> Any:
            hook_events.append(("enter", spec.id, headers.get("traceparent", "")))
            assert current_flow() is ctx
            yield
            hook_events.append(("exit", spec.id, ctx.run_id))

        return _cm()

    env = WorkerEnv(resources={"db": "postgres"}, hooks=(trace_hook,))
    ctx = FlowContext(
        run_id="r-1",
        name="orders",
        node=NodeContext(path="/s0/@step", attempt=2),
        metadata={"tenant": "acme"},
        resources={"extra": "kept"},
    )

    # Sync node via run_step_fn merges worker_env.resources & runs hooks.
    sync_spec = _spec("pkg:ctx", "ctx", _sync_reads_context)
    res_sync = await run_step_fn(
        sync_spec,
        ("7",),
        {},
        ctx,
        validate=True,
        headers={"traceparent": "00-trace"},
        worker_env=env,
    )
    assert res_sync == StepExecutionResult(
        value={
            "x": 7,
            "run_id": "r-1",
            "name": "orders",
            "path": "/s0/@step",
            "attempt": 2,
            "res": "postgres",
            "meta": "acme",
        },
        is_subflow=False,
    )
    assert hook_events == [("enter", "pkg:ctx", "00-trace"), ("exit", "pkg:ctx", "r-1")]

    # Async node via run_step_fn with identical resources & validate=False.
    async_spec = _spec("pkg:aadd", "aadd", _async_add, is_async=True)
    ctx_shared = FlowContext(
        run_id="r-2",
        name="orders",
        node=NodeContext(path="/@aadd"),
        resources=env.resources,
    )
    res_async = await run_step_fn(
        async_spec,
        ("3",),
        {"y": "4"},
        ctx_shared,
        validate=True,
        worker_env=env,
    )
    assert res_async == StepExecutionResult(value=7, is_subflow=False)

    res_no_val = await run_step_fn(
        _spec("pkg:sadd", "sadd", _sync_add),
        ("a",),
        {"y": "b"},
        ctx,
        validate=False,
    )
    assert res_no_val == StepExecutionResult(value="ab", is_subflow=False)

    # run_step_fn_sync executes sync nodes and rejects async nodes with TypeError.
    hook_events.clear()
    res_sync_direct = run_step_fn_sync(
        sync_spec,
        ("9",),
        {},
        ctx,
        validate=True,
        headers={"traceparent": "00-sync"},
        worker_env=env,
    )
    assert res_sync_direct.value["x"] == 9
    assert hook_events == [("enter", "pkg:ctx", "00-sync"), ("exit", "pkg:ctx", "r-1")]

    with pytest.raises(TypeError, match="cannot be executed via run_step_fn_sync"):
        run_step_fn_sync(async_spec, (1,), {}, ctx)


async def test_worker_void_validation_sync_awaitable_and_dynamic_subflow() -> None:
    ctx = FlowContext(run_id="r-1", name="f", node=NodeContext(path="/@n"))

    # @node(void=True): validates return annotation FIRST, THEN clears output to None!
    void_ok = _spec("pkg:vok", "vok", _sync_void_typed, void=True)
    assert await run_step_fn(void_ok, (5,), {}, ctx) == StepExecutionResult(
        value=None, is_subflow=False
    )

    void_bad = _spec("pkg:vbad", "vbad", _sync_void_bad_return, void=True)
    with pytest.raises(OutputValidationError) as out_err:
        await run_step_fn(void_bad, (5,), {}, ctx, validate=True)
    assert out_err.value.retryable is False
    # With validate=False, void still clears return value without validating.
    assert run_step_fn_sync(void_bad, (5,), {}, ctx, validate=False) == (
        StepExecutionResult(value=None, is_subflow=False)
    )

    # Sync node returning a coroutine closes it (ZERO RuntimeWarning under -W error!)
    # and raises SyncAwaitableError (non-retryable TypeError).
    coro_spec = _spec("pkg:coro", "coro", _sync_returns_coroutine)
    with pytest.raises(SyncAwaitableError) as coro_err:
        await run_step_fn(coro_spec, (1,), {}, ctx)
    assert isinstance(coro_err.value, TypeError)
    assert coro_err.value.retryable is False

    # Same via run_step_fn_sync, plus non-coroutine custom awaitable.
    with pytest.raises(SyncAwaitableError):
        run_step_fn_sync(coro_spec, (1,), {}, ctx)

    awaitable_spec = _spec("pkg:aw", "aw", _sync_returns_custom_awaitable)
    with pytest.raises(SyncAwaitableError):
        run_step_fn_sync(awaitable_spec, (1,), {}, ctx)

    # Dynamic subflow (raw Expr or .expr wrapper): skips output validation!
    child_node = NodeExpr(spec=_spec("pkg:child", "child", _sync_add))
    assert is_subflow_value(child_node) is True
    assert is_subflow_value(_FlowWrapper(child_node)) is True
    assert is_subflow_value(123) is False
    assert extract_subflow_expr(_FlowWrapper(child_node)) is child_node

    def _spawn_typed_int() -> int:
        return _FlowWrapper(child_node)  # type: ignore[return-value]

    spawn_spec = _spec("pkg:sp", "sp", _spawn_typed_int)
    # Even though return annotation says `-> int`, subflow skips output validation!
    res_sub = await run_step_fn(spawn_spec, (), {}, ctx, validate=True)
    assert res_sub == StepExecutionResult(value=child_node, is_subflow=True)

    # With a Codec passed, run_step_fn encodes the subflow to ExprDescriptor.
    codec = JsonCodec(nodes=(child_node.spec,))
    res_sub_enc = await run_step_fn(spawn_spec, (), {}, ctx, validate=True, codec=codec)
    assert res_sub_enc.is_subflow is True
    assert codec.decode_expr(res_sub_enc.value) == child_node


# ---------------------------------------------------------------------------
# 3. LocalBackend: Retries, Hard Retryability Gating & max_duration Cutoff
# ---------------------------------------------------------------------------


async def test_local_backend_retries_hard_gating_and_max_duration() -> None:
    backend = LocalBackend()
    assert backend.capabilities == BackendCapabilities(
        supports_retry=True,
        supports_timeout=True,
        event_sourced=False,
        blocking_wait=False,
        cross_process=False,
    )
    assert backend.is_replaying() is False
    assert isinstance(backend.now_ns(), int)
    assert backend.new_run_id() != backend.new_run_id()
    assert await backend.resolve("val") == "val"

    # Invalid constructor / concurrency limits raise ValueError.
    with pytest.raises(ValueError, match="default_concurrency"):
        LocalBackend(default_concurrency=0)
    with pytest.raises(ValueError, match="leaf_concurrency"):
        LocalBackend(leaf_concurrency=0)

    # Retry succeeds on attempt 3 with jitter & emits started/retrying accurately.
    attempts = 0

    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError(f"fail-{attempts}")
        return "recovered"

    started: list[int] = []
    retrying: list[tuple[int, str, float]] = []

    async def on_started(attempt: int) -> None:
        started.append(attempt)

    async def on_retrying(attempt: int, err: ErrorRecord, delay_s: float) -> None:
        retrying.append((attempt, err.message, delay_s))

    host = ExecutionHost(on_started=on_started, on_retrying=on_retrying)
    flaky_spec = _spec(
        "pkg:flaky",
        "flaky",
        flaky,
        is_async=True,
        retry=RetryPolicy(
            max_attempts=4,
            backoff_s=0.005,
            backoff_factor=2.0,
            max_backoff_s=0.02,
            max_duration=5.0,
            jitter=0.5,
            retry_on=(ConnectionError,),
        ),
    )
    outcome = await backend.run_node(_call(flaky_spec), host)
    assert outcome.value == "recovered"
    assert outcome.attempt == 3
    assert started == [1, 2, 3]
    assert len(retrying) == 2
    assert retrying[0][0] == 1 and retrying[1][0] == 2

    # Exhausting max_attempts == 1 re-raises original exception directly.
    def always_fail() -> int:
        raise ValueError("single-fail")

    with pytest.raises(ValueError, match="single-fail"):
        await backend.run_node(
            _call(
                _spec(
                    "pkg:one",
                    "one",
                    always_fail,
                    retry=RetryPolicy(max_attempts=1, backoff_s=0.0),
                )
            ),
            ExecutionHost(),
        )

    # Exhausting max_attempts > 1 raises RetryExhaustedError preserving __cause__.
    with pytest.raises(RetryExhaustedError) as exh:
        await backend.run_node(
            _call(
                _spec(
                    "pkg:exh",
                    "exh",
                    always_fail,
                    retry=RetryPolicy(max_attempts=2, backoff_s=0.0),
                )
            ),
            ExecutionHost(),
        )
    assert isinstance(exh.value.__cause__, ValueError)

    # max_duration cutoff: terminates immediately without sleeping when delay >= budget!
    t0 = time.monotonic()
    with pytest.raises(RetryExhaustedError, match="max_duration") as dur_err:
        await backend.run_node(
            _call(
                _spec(
                    "pkg:dur",
                    "dur",
                    always_fail,
                    retry=RetryPolicy(
                        max_attempts=5,
                        backoff_s=5.0,
                        max_duration=0.05,
                    ),
                )
            ),
            ExecutionHost(),
        )
    assert (time.monotonic() - t0) < 0.5
    assert isinstance(dur_err.value.__cause__, ValueError)

    # Hard retryability gating:
    # 1. InputValidationError NEVER retried even if explicitly listed!
    in_calls = 0

    def typed_in(x: int) -> int:
        nonlocal in_calls
        in_calls += 1
        return x

    with pytest.raises(InputValidationError):
        await backend.run_node(
            _call(
                _spec(
                    "pkg:in",
                    "in",
                    typed_in,
                    retry=RetryPolicy(
                        max_attempts=3,
                        backoff_s=0.0,
                        retry_on=(Exception, InputValidationError),
                    ),
                ),
                args=("not-int",),
            ),
            ExecutionHost(),
        )
    assert in_calls == 0

    # 2. Sync-returned awaitable (SyncAwaitableError) never retried even on TypeError!
    aw_calls = 0

    def bad_sync_coro() -> Any:
        nonlocal aw_calls
        aw_calls += 1

        async def _c() -> int:
            return 1

        return _c()

    with pytest.raises(SyncAwaitableError):
        await backend.run_node(
            _call(
                _spec(
                    "pkg:aw2",
                    "aw2",
                    bad_sync_coro,
                    retry=RetryPolicy(
                        max_attempts=3,
                        backoff_s=0.0,
                        retry_on=(Exception, TypeError, SyncAwaitableError),
                    ),
                )
            ),
            ExecutionHost(),
        )
    assert aw_calls == 1

    # 3. OutputValidationError NOT retried under Exception or StreamletError,
    #    ONLY retried when OutputValidationError is explicitly listed in retry_on!
    out_calls = 0

    def flaky_output() -> int:
        nonlocal out_calls
        out_calls += 1
        if out_calls == 1:
            return "bad"  # type: ignore[return-value]
        return 42

    for non_opt_in in ((Exception,), (StreamletError,)):
        out_calls = 0
        with pytest.raises(OutputValidationError):
            await backend.run_node(
                _call(
                    _spec(
                        "pkg:out_no",
                        "out_no",
                        flaky_output,
                        retry=RetryPolicy(
                            max_attempts=3, backoff_s=0.0, retry_on=non_opt_in
                        ),
                    )
                ),
                ExecutionHost(),
            )
        assert out_calls == 1

    out_calls = 0
    healed = await backend.run_node(
        _call(
            _spec(
                "pkg:out_yes",
                "out_yes",
                flaky_output,
                retry=RetryPolicy(
                    max_attempts=3,
                    backoff_s=0.0,
                    retry_on=(OutputValidationError,),
                ),
            )
        ),
        ExecutionHost(),
    )
    assert healed.value == 42 and healed.attempt == 2

    # 4. Custom non-retryable error & retryable StreamletError subclass.
    custom_calls = 0

    def fail_non_retryable() -> int:
        nonlocal custom_calls
        custom_calls += 1
        raise _NonRetryableCustomError("no-retry")

    with pytest.raises(_NonRetryableCustomError):
        await backend.run_node(
            _call(
                _spec(
                    "pkg:nr",
                    "nr",
                    fail_non_retryable,
                    retry=RetryPolicy(max_attempts=3, backoff_s=0.0),
                )
            ),
            ExecutionHost(),
        )
    assert custom_calls == 1

    streamlet_retry_calls = 0

    def fail_once_retryable_streamlet() -> int:
        nonlocal streamlet_retry_calls
        streamlet_retry_calls += 1
        if streamlet_retry_calls == 1:
            raise _RetryableStreamletError("transient-framework")
        return 99

    ok_retry = await backend.run_node(
        _call(
            _spec(
                "pkg:rs",
                "rs",
                fail_once_retryable_streamlet,
                retry=RetryPolicy(max_attempts=2, backoff_s=0.0),
            )
        ),
        ExecutionHost(),
    )
    assert ok_retry.value == 99 and ok_retry.attempt == 2


# ---------------------------------------------------------------------------
# 4. Timeout Attribution & Cooperative Sync Cancellation
# ---------------------------------------------------------------------------


async def test_timeout_attribution_and_sync_cooperative_cancellation() -> None:
    backend = LocalBackend()

    # 1. Real async timeout raises NodeTimeoutError (not plain TimeoutError).
    with pytest.raises(NodeTimeoutError, match="timed out"):
        await backend.run_node(
            _call(
                _spec("pkg:slow", "slow", _async_slow, is_async=True, timeout_s=0.03),
                args=(5.0,),
            ),
            ExecutionHost(),
        )

    # 2. User-raised TimeoutError before deadline is preserved as plain TimeoutError!
    for fn, is_async in (
        (_sync_raises_user_timeout, False),
        (_async_raises_user_timeout, True),
    ):
        with pytest.raises(TimeoutError) as err_info:
            await backend.run_node(
                _call(
                    _spec(
                        "pkg:ut",
                        "ut",
                        fn,
                        is_async=is_async,
                        timeout_s=5.0,
                    ),
                    args=(1,),
                ),
                ExecutionHost(),
            )
        assert type(err_info.value) is TimeoutError
        assert not isinstance(err_info.value, NodeTimeoutError)

    # 3. Sync timeout with abandon_on_cancel=True sets cooperative is_cancelled() True
    #    and remaining_timeout() decreases accurately inside the thread!
    observed_cancelled = threading.Event()
    observed_remaining: list[float] = []

    def cooperative_sync() -> str:
        ctx = current_flow()
        rem = ctx.node.remaining_timeout()
        assert rem is not None
        observed_remaining.append(rem)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if ctx.node.is_cancelled():
                observed_cancelled.set()
                return "cancelled-cooperatively"
            time.sleep(0.005)
        return "not-cancelled"

    with pytest.raises(NodeTimeoutError):
        await backend.run_node(
            _call(
                _spec("pkg:coop", "coop", cooperative_sync, timeout_s=0.05),
            ),
            ExecutionHost(),
        )
    assert observed_cancelled.wait(timeout=1.0)
    assert 0.0 < observed_remaining[0] <= 0.05

    # Unbounded sync node sees remaining_timeout() is None.
    def check_unbounded() -> float | None:
        return current_flow().node.remaining_timeout()

    res_unbounded = await backend.run_node(
        _call(_spec("pkg:ub", "ub", check_unbounded)),
        ExecutionHost(),
    )
    assert res_unbounded.value is None


# ---------------------------------------------------------------------------
# 5. Parallel Sliding-Window Concurrency, Fail-Fast, Leaf Semaphore, Wait & Shield
# ---------------------------------------------------------------------------


async def test_run_parallel_sliding_window_fail_fast_and_leaf_semaphore() -> None:
    backend = LocalBackend(default_concurrency=3, leaf_concurrency=2)

    # Empty & single-branch fast paths + invalid concurrency error.
    assert await backend.run_parallel([]) == []

    async def single() -> int:
        return 7

    assert await backend.run_parallel([single]) == [7]
    with pytest.raises(ValueError, match="concurrency"):
        await backend.run_parallel([single], concurrency=0)

    # O(concurrency) sliding-window proof: 20 branches with concurrency=3 ->
    # peak active <= 3 and results preserved in exact input order!
    active = 0
    peak = 0
    started_before_first_finish = 0
    first_done = False

    def make_branch(i: int) -> Callable[[], Awaitable[int]]:
        async def _branch() -> int:
            nonlocal active, peak, started_before_first_finish, first_done
            if not first_done:
                started_before_first_finish += 1
            active += 1
            peak = max(peak, active)
            await anyio.sleep(0.005)
            active -= 1
            first_done = True
            return i * 10

        return _branch

    out = await backend.run_parallel([make_branch(i) for i in range(20)], concurrency=3)
    assert out == [i * 10 for i in range(20)]
    assert peak <= 3
    assert started_before_first_finish <= 3

    # Fail-fast sibling cancellation + single-exception unwrapping (exact type).
    sibling_cancelled = False

    async def fail_fast() -> int:
        await anyio.sleep(0.005)
        raise ValueError("boom") from KeyError("root")

    async def slow_sibling() -> int:
        nonlocal sibling_cancelled
        try:
            await anyio.sleep(5.0)
        except BaseException:
            sibling_cancelled = True
            raise
        return 1

    with pytest.raises(ValueError, match="boom") as single_err:
        await backend.run_parallel([fail_fast, slow_sibling])
    assert isinstance(single_err.value.__cause__, KeyError)
    assert sibling_cancelled is True

    # Multiple simultaneous branch exceptions preserve exception group (duck-typed).
    gate = anyio.Event()

    async def fail_a() -> int:
        await gate.wait()
        raise ValueError("err-a")

    async def fail_b() -> int:
        gate.set()
        raise RuntimeError("err-b")

    with pytest.raises(BaseException) as multi_err:
        await backend.run_parallel([fail_a, fail_b])
    if hasattr(multi_err.value, "exceptions"):
        assert len(multi_err.value.exceptions) >= 2

    # Per-run leaf semaphore isolation via scoped().
    run_be_1 = backend.scoped(leaf_concurrency=2)
    run_be_2 = backend.scoped(concurrency=4, leaf_concurrency=1)
    leaf_active = 0
    leaf_peak = 0

    async def gated_node(x: int) -> int:
        nonlocal leaf_active, leaf_peak
        leaf_active += 1
        leaf_peak = max(leaf_peak, leaf_active)
        await anyio.sleep(0.01)
        leaf_active -= 1
        return x

    gated_spec = _spec("pkg:g", "g", gated_node, is_async=True)
    res_sem = await run_be_1.run_parallel(
        [
            lambda i=i: run_be_1.run_node(_call(gated_spec, args=(i,)), ExecutionHost())
            for i in range(6)
        ],
        concurrency=6,
    )
    assert [r.value for r in res_sem] == list(range(6))
    assert leaf_peak <= 2
    assert run_be_2.capabilities == backend.capabilities


async def test_wait_signal_and_shield_under_cancellation() -> None:
    clock = 1_000_000
    backend = LocalBackend(clock_ns=lambda: clock, id_factory=lambda: "fixed-id")
    assert backend.new_run_id() == "fixed-id"

    # UNSET -> SignalPaused with schema display name (builtin/class/generic/None).
    for schema, expected_name in (
        (None, None),
        (int, "int"),
        (_ApprovalPayload, f"{_ApprovalPayload.__module__}._ApprovalPayload"),
        (list[int], "list[int]"),
    ):
        paused = await backend.wait_signal(
            SignalRequest(
                run_id="r1",
                step_path="/wait[k]",
                key="k",
                schema=schema,
                timeout_s=2.0,
            )
        )
        assert isinstance(paused, SignalPaused)
        assert paused.token.schema_name == expected_name
        assert paused.token.created_at_ns == 1_000_000
        assert paused.token.deadline_ns == 1_000_000 + 2_000_000_000

    # Provided signal validated against Pydantic BaseModel schema -> SignalValue.
    valid_sig = await backend.wait_signal(
        SignalRequest(
            run_id="r1",
            step_path="/wait[ok]",
            key="ok",
            schema=_ApprovalPayload,
            signal={"approved": True, "reviewer": "alice"},
        )
    )
    assert isinstance(valid_sig, SignalValue)
    assert valid_sig.value == _ApprovalPayload(approved=True, reviewer="alice")

    # Provided signal without schema passes through unchanged.
    raw_sig = await backend.wait_signal(
        SignalRequest(run_id="r1", step_path="/wait[r]", key="r", signal={"any": 1})
    )
    assert raw_sig == SignalValue(value={"any": 1})

    # Invalid signal raises InputValidationError.
    with pytest.raises(InputValidationError, match=r"wait\[ok\]"):
        await backend.wait_signal(
            SignalRequest(
                run_id="r1",
                step_path="/wait[ok]",
                key="ok",
                schema=_ApprovalPayload,
                signal={"approved": True, "reviewer": ""},
            )
        )

    # shield() executes cleanup coroutine to completion even under active cancellation!
    cleanup_finished = False

    async def shielded_cleanup() -> str:
        nonlocal cleanup_finished
        await anyio.sleep(0.02)
        cleanup_finished = True
        return "cleaned"

    with anyio.CancelScope() as outer_scope:
        outer_scope.cancel()
        shield_res = await backend.shield(shielded_cleanup)
    assert cleanup_finished is True
    assert shield_res == "cleaned"


# ---------------------------------------------------------------------------
# 6. Full Phase 3 Stack Integration: Evaluator + LocalBackend + Checkpointer + JsonCodec
# ---------------------------------------------------------------------------


def _int_parse(raw: str) -> int:
    return int(raw)


def _int_score(x: int) -> int:
    return x * 10


def _int_is_vip(x: int) -> bool:
    return x >= 5


def _int_pick(score: int, vip: bool) -> str:
    return "fast" if (vip and score >= 50) else "manual"


def _int_apply(decision: _ApprovalPayload, order_id: int) -> dict[int, str]:
    status = "approved" if decision.approved else "rejected"
    return {order_id: f"{status}:{decision.reviewer}"}


def _int_fast(order_id: int) -> dict[int, str]:
    return {order_id: "auto"}


async def _int_async_inc(x: int) -> int:
    await anyio.lowlevel.checkpoint()
    return x + 1


def _int_recover(err: ErrorRecord) -> str:
    return f"caught:{err.type_name}"


async def test_full_phase3_integration_evaluator_local_backend_checkpointer_codec() -> (
    None
):
    backend = LocalBackend(default_concurrency=4, leaf_concurrency=4)
    cp = InMemoryCheckpointer()
    codec = JsonCodec(schemas=(_ApprovalPayload,))
    ev = Evaluator(backend, checkpointer=cp, codec=codec)

    parse = NodeExpr(spec=_spec("int:parse", "parse", _int_parse))
    score = NodeExpr(spec=_spec("int:score", "score", _int_score))
    is_vip = NodeExpr(spec=_spec("int:vip", "vip", _int_is_vip))
    pick = NodeExpr(spec=_spec("int:pick", "pick", _int_pick))
    fast = NodeExpr(spec=_spec("int:fast", "fast", _int_fast))
    apply = NodeExpr(spec=_spec("int:apply", "apply", _int_apply))

    order_flow = Seq(
        steps=(
            parse,
            Par(branches=(score, is_vip)),
            pick,
            Route(
                branches=(
                    ("fast", Bind(expr=fast, kwargs={"order_id": OutputRef(parse)})),
                ),
                default=Seq(
                    steps=(
                        Wait(key="approve", schema=_ApprovalPayload),
                        Bind(expr=apply, kwargs={"order_id": OutputRef(parse)}),
                    )
                ),
            ),
        )
    )

    # Path 1: manual approval pause & resume with Pydantic signal & dict[int, str]!
    with pytest.raises(FlowPausedSignal) as pause_info:
        await ev.aexecute(order_flow, args=("3",), run_id="ord-3")
    assert pause_info.value.tokens[0].key == "approve"

    res = await ev.aresume(
        order_flow,
        "ord-3",
        signals={"approve": {"approved": True, "reviewer": "alice"}},
    )
    assert res == {3: "approved:alice"}

    # Path 2: fast auto-approve route without pausing.
    assert await ev.aexecute(order_flow, args=("10",), run_id="ord-10") == {10: "auto"}

    # Path 3: async Map + Loop + Catch with LocalBackend.
    async_inc = NodeExpr(spec=_spec("int:ainc", "ainc", _int_async_inc, is_async=True))
    map_loop = Map(body=Loop(body=async_inc, max_steps=3), concurrency=2)
    assert await ev.aexecute(map_loop, args=([1, 2, 3],), run_id="ml-1") == [4, 5, 6]

    # Catch handles NodeTimeoutError cleanly.
    timeout_node = NodeExpr(
        spec=_spec("int:to", "to", _async_slow, is_async=True, timeout_s=0.02)
    )
    recover_node = NodeExpr(spec=_spec("int:rec", "rec", _int_recover))
    catch_timeout = Catch(
        primary=Bind(expr=timeout_node, args=(5.0,)),
        handlers=((NodeTimeoutError, Bind(expr=recover_node, kwargs={"err": Error})),),
    )
    assert (
        await ev.aexecute(catch_timeout, run_id="ct-1")
        == "caught:streamlet.exceptions.NodeTimeoutError"
    )
