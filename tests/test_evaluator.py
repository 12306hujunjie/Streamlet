"""Contract tests for Streamlet v3 pure-stdlib asynchronous Evaluator."""

from __future__ import annotations

import asyncio
import gc
import subprocess
import sys
import weakref
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pytest

from streamlet.ast import (
    Bind,
    Catch,
    Error,
    Expr,
    ExprDescriptor,
    Loop,
    Map,
    Named,
    NodeExpr,
    NodeSpec,
    OutputRef,
    Par,
    RetryPolicy,
    Route,
    Safe,
    Seq,
    Wait,
)
from streamlet.checkpointer import InMemoryCheckpointer
from streamlet.evaluator import MAX_SUBFLOW_DEPTH, EvalCursor, Evaluator
from streamlet.exceptions import (
    AmbiguousSignalError,
    FlowPausedSignal,
    FlowTimeoutError,
    NodeTimeoutError,
    PauseToken,
    ReplayDeterminismError,
    RunAlreadyExistsError,
    WaitTimeoutError,
    WiringError,
)
from streamlet.spi import (
    UNSET,
    BackendCapabilities,
    Codec,
    ErrorRecord,
    Event,
    ExecutionHost,
    FlowFinished,
    FlowPaused,
    FlowResumed,
    FlowStarted,
    FlowStatus,
    NextFn,
    NodeCall,
    NodeFinished,
    NodeOutcome,
    NodeQueued,
    NodeRetrying,
    NodeStarted,
    NodeStatus,
    Result,
    RunRecord,
    SignalPaused,
    SignalRequest,
    SignalResult,
    SignalValue,
    StepRecord,
)
from streamlet.validator import compile_flow

FORBIDDEN_SANDBOX_MODULES = (
    "pydantic",
    "pydantic_core",
    "anyio",
    "tenacity",
    "threading",
    "uuid",
    "random",
    "logging",
    "asyncio",
)


# ---------------------------------------------------------------------------
# Test doubles (strictly for evaluator contract testing)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _SubflowWrapper:
    """Minimal Flow-like wrapper exposing ``.expr``."""

    expr: Expr


@dataclass(frozen=True, slots=True)
class _DynamicResult:
    """Signals to ``_TestBackend`` that a node returned a dynamic subflow."""

    value: Any


class _TestBackend:
    """Controllable in-memory ExecutionBackend for Evaluator contract tests."""

    def __init__(
        self,
        *,
        capabilities: BackendCapabilities | None = None,
        replaying: bool = False,
        start_ns: int = 1_000_000_000,
    ) -> None:
        self._capabilities = capabilities or BackendCapabilities(
            supports_retry=True,
            supports_timeout=True,
        )
        self._replaying = replaying
        self.clock_ns = start_ns
        self._run_seq = 0
        self.shield_calls = 0
        self.recorded_concurrency: list[int | None] = []
        self.emit_retry_once_for: set[str] = set()
        self.blocking_signal_values: dict[str, Any] = {}
        self.executed_node_ids: list[str] = []
        self.flip_replay_off_on_node: set[str] = set()

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._capabilities

    async def run_node(
        self,
        call: NodeCall,
        host: ExecutionHost,
    ) -> NodeOutcome:
        self.executed_node_ids.append(call.spec.id)
        if call.spec.id in self.flip_replay_off_on_node:
            self.flip_replay_off_on_node.remove(call.spec.id)
            self._replaying = False
        await host.emit_started(1)
        if call.spec.id in self.emit_retry_once_for:
            self.emit_retry_once_for.remove(call.spec.id)
            err = ErrorRecord.from_exception(RuntimeError("transient"))
            await host.emit_retrying(1, err, 0.01)
            await host.emit_started(2)

        raw = call.spec.fn(*call.args, **call.kwargs)
        if asyncio.iscoroutine(raw):
            raw = await raw
        if isinstance(raw, _DynamicResult):
            return NodeOutcome(value=raw.value, is_subflow=True)
        return NodeOutcome(value=raw)

    async def run_parallel(
        self,
        branches: Sequence[Callable[[], Awaitable[Any]]],
        *,
        concurrency: int | None = None,
    ) -> list[Any]:
        self.recorded_concurrency.append(concurrency)
        sem = asyncio.Semaphore(concurrency) if concurrency is not None else None

        async def _run(fn: Callable[[], Awaitable[Any]]) -> Any:
            if sem is None:
                return await fn()
            async with sem:
                return await fn()

        tasks = [asyncio.create_task(_run(b)) for b in branches]
        try:
            return list(await asyncio.gather(*tasks))
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def resolve(self, value: Any) -> Any:
        return value

    async def wait_signal(self, req: SignalRequest) -> SignalResult:
        if req.signal is not UNSET:
            return SignalValue(value=req.signal)
        if self._capabilities.blocking_wait and req.key in self.blocking_signal_values:
            return SignalValue(value=self.blocking_signal_values[req.key])
        token = PauseToken(
            step_path=req.step_path,
            key=req.key,
            schema_name=(
                req.schema.__name__
                if isinstance(req.schema, type)
                else (None if req.schema is None else str(req.schema))
            ),
            created_at_ns=self.now_ns(),
            deadline_ns=req.deadline_ns,
        )
        return SignalPaused(token=token)

    async def shield(self, fn: Callable[[], Awaitable[Any]]) -> Any:
        self.shield_calls += 1
        return await asyncio.shield(fn())

    def now_ns(self) -> int:
        self.clock_ns += 10
        return self.clock_ns

    def new_run_id(self) -> str:
        self._run_seq += 1
        return f"run-{self._run_seq}"

    def is_replaying(self) -> bool:
        return self._replaying


class _ListSink:
    """Minimal EventSink collecting emitted events."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def __call__(self, event: Event) -> None:
        self.events.append(event)


class _RegistryCodec:
    """Minimal whitelist Codec mapping Expr <-> ExprDescriptor by registry."""

    def __init__(self, expr_registry: dict[str, Expr] | None = None) -> None:
        self._registry: dict[str, Expr] = (
            expr_registry if expr_registry is not None else {}
        )
        self.bound_scopes: list[tuple[tuple[Any, ...], tuple[str, ...]]] = []

    def bind_scope(
        self,
        schemas: Iterable[Any],
        nodes: Mapping[str, NodeSpec],
    ) -> Codec:
        self.bound_scopes.append((tuple(schemas), tuple(sorted(nodes))))
        return self

    def encode(self, value: Any) -> Any:
        return {"v": value}

    def decode(self, payload: Any) -> Any:
        assert isinstance(payload, dict) and "v" in payload
        return payload["v"]

    def encode_expr(self, expr: Expr) -> ExprDescriptor:
        key = f"expr:{id(expr)}"
        self._registry[key] = expr
        return ExprDescriptor(kind="registered", payload={"key": key})

    def decode_expr(self, descriptor: ExprDescriptor) -> Expr:
        key = descriptor.payload["key"]
        return self._registry[key]


# ---------------------------------------------------------------------------
# Portable module-level node callables
# ---------------------------------------------------------------------------


def _add_one(x: int) -> int:
    return x + 1


def _double(x: int) -> int:
    return x * 2


def _add_pair(x: int, y: int) -> int:
    return x + y


def _add_pair_or_one(x: int, y: int = 1) -> int:
    return x + y


def _format_safe_result(sig: str, res: Result[Any]) -> str:
    assert not res.ok and res.error is not None
    return f"{sig}:{res.error.message}"


def _add_triple(x: int, y: int, z: int) -> int:
    return x + y + z


def _const_ten() -> int:
    return 10


def _const_bool_true() -> bool:
    return True


def _const_int_one() -> int:
    return 1


def _void_side_effect(x: int) -> int:
    return x * 100


def _fail_value(x: int) -> int:
    raise ValueError(f"bad:{x}")


def _fail_key(x: int) -> int:
    raise KeyError(f"missing:{x}")


def _fail_node_timeout(x: int) -> int:
    raise NodeTimeoutError(f"timeout:{x}")


def _fail_flow_timeout(x: int) -> int:
    raise FlowTimeoutError(f"flow_timeout:{x}")


def _fail_base_exc(x: int) -> int:
    raise asyncio.CancelledError("cancelled")


def _format_error(x: int, err: ErrorRecord) -> str:
    return f"recovered:{x}:{err.type_name}:{err.message}"


def _append_error(prev: str, err: ErrorRecord) -> str:
    return f"{prev}|still:{err.message}"


def _format_wait_timeout(err: ErrorRecord) -> str:
    return f"timed_out:{err.matches(WaitTimeoutError)}:{err.matches(TimeoutError)}"


def _until_ge_five(x: int) -> bool:
    return x >= 5


def _until_never(x: int) -> bool:
    return False


def _identity(x: Any) -> Any:
    return x


def _make_list(n: int) -> list[int]:
    return list(range(n))


def _combine_with_outer(x: int, outer: int) -> int:
    return x * 100 + outer


def _node(
    node_id: str,
    name: str,
    fn: Any,
    *,
    is_async: bool = False,
    retry: RetryPolicy | None = None,
    timeout_s: float | None = None,
    validate: bool | None = None,
    void: bool = False,
    spawns: tuple[Expr, ...] = (),
) -> NodeExpr:
    return NodeExpr(
        spec=NodeSpec(
            id=node_id,
            name=name,
            fn=fn,
            is_async=is_async,
            retry=retry,
            timeout_s=timeout_s,
            validate=validate,
            void=void,
            spawns=spawns,
        )
    )


class _LargePayload:
    """Weakrefable object used to prove GC of unreferenced intermediate outputs."""

    def __init__(self, tag: str) -> None:
        self.tag = tag


# ---------------------------------------------------------------------------
# 1. All 11 AST Nodes Execution, EvalCursor & retained_expr_ids GC
# ---------------------------------------------------------------------------


async def test_all_eleven_nodes_execution_and_eval_cursor() -> None:
    cursor = EvalCursor(step_path=("s0",), scope_prefixes=((),))
    assert cursor.active_error is None

    backend = _TestBackend()
    ev = Evaluator(backend)

    # Seq, Par, Bind, OutputRef, Named, Safe, Map, Route, Catch, Loop, Wait.
    inc = _node("pkg:inc", "inc", _add_one)
    dbl = _node("pkg:dbl", "dbl", _double)
    add2 = _node("pkg:add2", "add2", _add_pair)
    const10 = _node("pkg:c10", "c10", _const_ten)
    void_n = _node("pkg:void", "void", _void_side_effect, void=True)
    named_inc = Named(alias="first_inc", expr=inc)
    add3 = _node("pkg:add3", "add3", _add_triple)
    flow_clean = Seq(
        steps=(
            named_inc,
            Par(branches=(dbl, inc)),
            Bind(expr=add3, kwargs={"z": OutputRef(target=named_inc)}),
        )
    )
    # entry=3 -> named_inc=4 -> Par(8, 5) -> add3(8, 5, z=4) = 17
    assert await ev.aexecute(flow_clean, args=(3,)) == 17

    # Safe success, Safe failure, and non-Exception BaseException pass-through.
    ok_res = await ev.aexecute(Safe(expr=inc), args=(5,))
    assert isinstance(ok_res, Result) and ok_res.ok and ok_res.unwrap() == 6

    fail_res = await ev.aexecute(
        Safe(expr=_node("pkg:fail", "fail", _fail_value)), args=(5,)
    )
    assert isinstance(fail_res, Result) and not fail_res.ok
    assert fail_res.error is not None and fail_res.error.matches(ValueError)

    with pytest.raises(asyncio.CancelledError):
        await ev.aexecute(
            Safe(expr=_node("pkg:cancel", "cancel", _fail_base_exc)), args=(1,)
        )

    # @node(void=True) clears return value & feeds 0-arg downstream.
    assert await ev.aexecute(Seq(steps=(void_n, const10)), args=(5,)) == 10
    assert await ev.aexecute(void_n, args=(5,)) is None

    # Map (non-empty, empty, entry-layer, concurrency override, nested outer .out).
    map_empty = await ev.aexecute(Map(body=dbl), args=([],))
    assert map_empty == []

    outer = _node("pkg:outer", "outer", _add_one)
    mk_list = _node("pkg:mk", "mk", _make_list)
    comb = _node("pkg:comb", "comb", _combine_with_outer)
    map_nested = Seq(
        steps=(
            outer,
            mk_list,
            Map(
                body=Bind(expr=comb, kwargs={"outer": OutputRef(target=outer)}),
                concurrency=2,
            ),
        )
    )
    # entry=2 -> outer=3 -> mk_list=[0, 1, 2] -> [3, 103, 203]
    assert await ev.aexecute(map_nested, args=(2,)) == [3, 103, 203]
    assert 2 in backend.recorded_concurrency

    # Route bool vs int disambiguation, default branch, unmatched error.
    c_true = _node("pkg:ct", "ct", _const_bool_true)
    c_one = _node("pkg:c1", "c1", _const_int_one)
    tag_int = _node("pkg:ti", "ti", lambda: "int_branch")
    tag_bool = _node("pkg:tb", "tb", lambda: "bool_branch")
    tag_def = _node("pkg:td", "td", lambda: "default_branch")
    route_disambig = Route(
        branches=((1, tag_int), (True, tag_bool)),
        default=tag_def,
    )
    assert await ev.aexecute(Seq(steps=(c_true, route_disambig))) == "bool_branch"
    assert await ev.aexecute(Seq(steps=(c_one, route_disambig))) == "int_branch"
    assert await ev.aexecute(route_disambig, args=("other",)) == "default_branch"

    route_no_def = Route(branches=((1, tag_int),))
    with pytest.raises(WiringError, match="no branch matching"):
        await ev.aexecute(route_no_def, args=("unmatched",))

    # Entry validation for Map/Route and duplicate entry kwargs with Bind.
    with pytest.raises(WiringError, match="expects exactly 1 positional"):
        await ev.aexecute(Map(body=dbl), args=(), kwargs={"x": [1]})
    with pytest.raises(WiringError, match="expects exactly 1 positional"):
        await ev.aexecute(route_no_def, args=(1, 2))
    with pytest.raises(WiringError, match="Duplicate entry keyword argument"):
        await ev.aexecute(Bind(expr=add2, kwargs={"x": 1}), kwargs={"x": 2, "y": 3})

    # Blocking wait backend returns SignalValue directly without pausing.
    blocking_be = _TestBackend(
        capabilities=BackendCapabilities(blocking_wait=True),
    )
    blocking_be.blocking_signal_values["go"] = "yes"
    ev_blocking = Evaluator(blocking_be)
    assert await ev_blocking.aexecute(Wait(key="go")) == "yes"
    # Pre-compiled flow & default flow_name branches (Named, NodeExpr, Seq).
    assert (
        await ev.aexecute(compile_flow(Named(alias="named_root", expr=inc)), args=(1,))
        == 2
    )
    assert await ev.aexecute(inc, args=(1,)) == 2


async def test_retained_expr_ids_gc_releases_unreferenced_outputs() -> None:
    refs: dict[str, weakref.ref[_LargePayload]] = {}
    gc_observed: dict[str, bool] = {}

    def make_unreferenced() -> _LargePayload:
        obj = _LargePayload("unreferenced")
        refs["unreferenced"] = weakref.ref(obj)
        return obj

    def make_referenced() -> _LargePayload:
        obj = _LargePayload("referenced")
        refs["referenced"] = weakref.ref(obj)
        return obj

    def drop_payload(p: _LargePayload) -> str:
        return p.tag

    def check_gc_unreferenced(tag: str) -> str:
        gc.collect()
        gc_observed["unreferenced_collected"] = refs["unreferenced"]() is None
        return tag

    def check_gc_referenced(tag: str, kept: _LargePayload) -> str:
        gc.collect()
        gc_observed["referenced_alive"] = refs["referenced"]() is kept
        return f"{tag}:{kept.tag}"

    ev = Evaluator(_TestBackend())

    # Unreferenced node output is NOT retained in Evaluator's output map -> GC'd!
    flow_unreferenced = Seq(
        steps=(
            _node("pkg:u1", "u1", make_unreferenced),
            _node("pkg:u2", "u2", drop_payload),
            _node("pkg:u3", "u3", check_gc_unreferenced),
        )
    )
    assert await ev.aexecute(flow_unreferenced) == "unreferenced"
    assert gc_observed["unreferenced_collected"] is True

    # Referenced node output (.out) IS retained until consumer runs!
    n_ref = _node("pkg:r1", "r1", make_referenced)
    flow_referenced = Seq(
        steps=(
            n_ref,
            _node("pkg:r2", "r2", drop_payload),
            Bind(
                expr=_node("pkg:r3", "r3", check_gc_referenced),
                kwargs={"kept": OutputRef(target=n_ref)},
            ),
        )
    )
    assert await ev.aexecute(flow_referenced) == "referenced:referenced"
    assert gc_observed["referenced_alive"] is True


# ---------------------------------------------------------------------------
# 2. Loop & Catch Semantics
# ---------------------------------------------------------------------------


async def test_loop_early_exit_and_max_steps_return_nth_output() -> None:
    ev = Evaluator(_TestBackend())
    inc = _node("pkg:inc", "inc", _add_one)

    # Early exit when until(val) becomes True (0 -> 1 -> 2 -> 3 -> 4 -> 5).
    assert (
        await ev.aexecute(Loop(body=inc, max_steps=10, until=_until_ge_five), args=(0,))
        == 5
    )
    # Full max_steps without until matching returns the N-th output (0 -> 1 -> 2 -> 3).
    assert (
        await ev.aexecute(Loop(body=inc, max_steps=3, until=_until_never), args=(0,))
        == 3
    )
    # Loop with until=None runs exact max_steps iterations.
    assert await ev.aexecute(Loop(body=inc, max_steps=4, until=None), args=(10,)) == 14


async def test_catch_typed_multi_step_fallback_unmatched_and_resume_replay() -> None:
    cp = InMemoryCheckpointer()
    backend = _TestBackend()
    ev = Evaluator(backend, checkpointer=cp)

    fail_val = _node("pkg:fv", "fv", _fail_value)
    fail_key = _node("pkg:fk", "fk", _fail_key)
    fmt_err = _node("pkg:fmt", "fmt", _format_error)
    app_err = _node("pkg:app", "app", _append_error)

    # Typed handler + multi-step fallback propagates active_error across steps.
    multi_fb = Seq(
        steps=(
            Bind(expr=fmt_err, kwargs={"err": Error}),
            Bind(expr=app_err, kwargs={"err": Error}),
        )
    )
    catch_typed = Catch(
        primary=fail_val,
        handlers=((ValueError, multi_fb),),
    )
    res = await ev.aexecute(catch_typed, args=(7,))
    assert res == "recovered:7:builtins.ValueError:bad:7|still:bad:7"

    # Unmatched exception re-raises cleanly; non-Exception BaseException is not caught.
    with pytest.raises(KeyError, match="missing:7"):
        await ev.aexecute(
            Catch(primary=fail_key, handlers=((ValueError, multi_fb),)),
            args=(7,),
        )
    with pytest.raises(asyncio.CancelledError):
        await ev.aexecute(
            Catch(
                primary=_node("pkg:cb", "cb", _fail_base_exc),
                default=_node("pkg:c10", "c10", _const_ten),
            ),
            args=(1,),
        )

    # Primary succeeds: outputs merge cleanly into downstream .out!
    ok_primary = _node("pkg:okp", "okp", _add_one)
    catch_ok = Catch(primary=ok_primary, default=_node("pkg:c10", "c10", _const_ten))
    assert await ev.aexecute(catch_ok, args=(4,)) == 5

    # Pause inside Catch fallback: on resume, primary MUST NOT re-execute!
    backend.executed_node_ids.clear()
    wait_fb = Seq(
        steps=(
            Wait(key="fix"),
            Bind(expr=fmt_err, kwargs={"err": Error}),
        )
    )
    catch_pause_fb = Catch(primary=fail_val, default=wait_fb)
    with pytest.raises(FlowPausedSignal) as pause_info:
        await ev.aexecute(catch_pause_fb, args=(9,), run_id="catch-fb-pause")
    assert len(pause_info.value.tokens) == 1
    assert backend.executed_node_ids.count("pkg:fv") == 1

    resumed = await ev.aresume(
        catch_pause_fb,
        "catch-fb-pause",
        signals={"fix": 99},
    )
    assert resumed == "recovered:99:builtins.ValueError:bad:9"
    # Primary was NOT re-executed on resume (replayed from /try FAILED record).
    assert backend.executed_node_ids.count("pkg:fv") == 1

    # Corrupted Catch failure matching no handler raises ReplayDeterminismError.
    cp2 = InMemoryCheckpointer()
    ev2 = Evaluator(backend, checkpointer=cp2)
    catch_only_key = Catch(
        primary=fail_val,
        handlers=((KeyError, Bind(expr=fmt_err, kwargs={"err": Error})),),
    )
    compiled_k = compile_flow(catch_only_key)
    await cp2.save_run(
        RunRecord(
            run_id="bad-catch",
            topology_digest=compiled_k.topology_digest,
            flow_name="f",
            status=FlowStatus.PAUSED,
            entry_args=(1,),
        )
    )
    await cp2.save_step(
        StepRecord(
            run_id="bad-catch",
            step_path="/try",
            status=NodeStatus.FAILED,
            error=ErrorRecord.from_exception(ValueError("unmatched")),
        )
    )
    with pytest.raises(ReplayDeterminismError, match="no longer matches any handler"):
        await ev2.aresume(catch_only_key, "bad-catch")


# ---------------------------------------------------------------------------
# 3. Checkpointer Lifecycle, Non-Destructive Pause, Signals & Deadlines
# ---------------------------------------------------------------------------


async def test_checkpointer_lifecycle_idempotency_and_cancel() -> None:
    cp = InMemoryCheckpointer()
    backend = _TestBackend()
    sink = _ListSink()
    events = sink.events
    ev = Evaluator(backend, checkpointer=cp, codec=_RegistryCodec(), sinks=(sink,))

    inc = _node("pkg:inc", "inc", _add_one)

    # Without checkpointer, aresume and acancel raise WiringError.
    ev_no_cp = Evaluator(backend)
    with pytest.raises(WiringError, match="aresume requires"):
        await ev_no_cp.aresume(inc, "r1")
    with pytest.raises(WiringError, match="acancel requires"):
        await ev_no_cp.acancel("r1")

    # Execute and verify RunAlreadyExistsError on duplicate run_id.
    assert await ev.aexecute(inc, args=(10,), run_id="dup-1") == 11
    with pytest.raises(RunAlreadyExistsError):
        await ev.aexecute(inc, args=(10,), run_id="dup-1")

    # Idempotent aresume on COMPLETED returns saved $flow_result without re-running.
    before_calls = len(backend.executed_node_ids)
    assert await ev.aresume(inc, "dup-1") == 11
    assert len(backend.executed_node_ids) == before_calls

    # acancel on COMPLETED or missing returns False; on PAUSED returns True.
    assert await ev.acancel("dup-1") is False
    assert await ev.acancel("nonexistent") is False

    with pytest.raises(KeyError):
        await ev.aresume(inc, "nonexistent")

    # Corrupted COMPLETED run missing /$flow_result raises ReplayDeterminismError.
    await cp.save_run(
        RunRecord(
            run_id="corrupt-done",
            topology_digest=compile_flow(inc).topology_digest,
            flow_name="inc",
            status=FlowStatus.COMPLETED,
        )
    )
    with pytest.raises(ReplayDeterminismError, match="missing '/\\$flow_result'"):
        await ev.aresume(inc, "corrupt-done")

    # Pause -> acancel -> True + FlowFinished(CANCELLED); re-cancel -> False;
    # aresume on CANCELLED -> WiringError.
    wait_flow = Seq(steps=(inc, Wait(key="approve"), inc))
    with pytest.raises(FlowPausedSignal):
        await ev.aexecute(wait_flow, args=(1,), run_id="cancel-me")

    assert await ev.acancel("cancel-me") is True
    assert await ev.acancel("cancel-me") is False
    assert any(
        isinstance(e, FlowFinished)
        and e.run_id == "cancel-me"
        and e.status is FlowStatus.CANCELLED
        for e in events
    )
    with pytest.raises(WiringError, match="Cannot resume cancelled run"):
        await ev.aresume(wait_flow, "cancel-me", signals={"approve": 1})

    # Idempotent aresume without codec (raw pass-through payload) and quiet acancel.
    cp_raw = InMemoryCheckpointer()
    ev_raw = Evaluator(backend, checkpointer=cp_raw)
    assert await ev_raw.aexecute(inc, args=(5,), run_id="raw-done") == 6
    assert await ev_raw.aresume(inc, "raw-done") == 6
    with pytest.raises(FlowPausedSignal):
        await ev_raw.aexecute(Wait(key="quiet_cancel"), run_id="raw-pause")
    assert await ev_raw.acancel("raw-pause") is True


async def test_non_destructive_pause_in_par_map_and_partial_signal_resume() -> None:
    cp = InMemoryCheckpointer()
    backend = _TestBackend()
    ev = Evaluator(backend, checkpointer=cp)

    # Par with pausing branches and a healthy sibling: sibling completes & persists!
    dbl = _node("pkg:dbl", "dbl", _double)
    inc = _node("pkg:inc", "inc", _add_one)
    par_pause = Seq(
        steps=(
            Par(
                branches=(
                    Wait(key="approval_a"),
                    Wait(key="approval_b"),
                    dbl,
                )
            ),
            _node("pkg:id", "id", _identity),
        )
    )
    with pytest.raises(FlowPausedSignal) as exc_info:
        await ev.aexecute(par_pause, args=(5,), run_id="par-1")
    tokens = exc_info.value.tokens
    assert {t.key for t in tokens} == {"approval_a", "approval_b"}

    # Healthy sibling `dbl` finished and persisted before FlowPausedSignal!
    steps = await cp.load_steps("par-1")
    assert "/s0/p2/@dbl" in steps
    assert steps["/s0/p2/@dbl"].status is NodeStatus.COMPLETED
    assert steps["/s0/p2/@dbl"].payload == 10

    # Partial resume: supply approval_a (+ ignored key); approval_b remains paused.
    backend.executed_node_ids.clear()
    with pytest.raises(FlowPausedSignal) as partial_info:
        await ev.aresume(
            par_pause,
            "par-1",
            signals={"approval_a": 100, "unknown_key": 999},
        )
    assert len(partial_info.value.tokens) == 1
    assert partial_info.value.tokens[0].key == "approval_b"
    # Healthy sibling dbl was replayed from checkpoint, NOT re-executed!
    assert "pkg:dbl" not in backend.executed_node_ids

    # Final resume: supply approval_b by exact path and logical key (path wins).
    b_path = partial_info.value.tokens[0].step_path
    final = await ev.aresume(
        par_pause,
        "par-1",
        signals={b_path: 200, "approval_b": -1},
    )
    assert final == (100, 200, 10)

    # Map with shared wait key across items -> AmbiguousSignalError on logical key,
    # succeeds via exact step_path partial and full resume!
    map_wait = Map(body=Seq(steps=(inc, Wait(key="approve"), dbl)))
    with pytest.raises(FlowPausedSignal) as map_pause:
        await ev.aexecute(map_wait, args=([1, 2],), run_id="map-1")
    assert len(map_pause.value.tokens) == 2
    p0, p1 = map_pause.value.tokens[0].step_path, map_pause.value.tokens[1].step_path

    with pytest.raises(AmbiguousSignalError, match="ambiguously matches 2"):
        await ev.aresume(map_wait, "map-1", signals={"approve": 10})

    with pytest.raises(FlowPausedSignal) as map_partial:
        await ev.aresume(map_wait, "map-1", signals={p0: 3})
    assert [t.step_path for t in map_partial.value.tokens] == [p1]

    assert await ev.aresume(map_wait, "map-1", signals={p1: 7}) == [6, 14]

    # Pause inside Safe, Catch.primary, Loop, Bind, Named bubbles cleanly.
    for expr_with_wait, rid in (
        (Safe(expr=Wait(key="sw")), "p-safe"),
        (Catch(primary=Wait(key="cw"), default=inc), "p-catch"),
        (Loop(body=Wait(key="lw"), max_steps=2), "p-loop"),
        (
            Bind(
                expr=Named(alias="nw", expr=Seq(steps=(inc, Wait(key="bw")))),
                args=(1,),
            ),
            "p-bn",
        ),
    ):
        with pytest.raises(FlowPausedSignal):
            await ev.aexecute(expr_with_wait, run_id=rid)


async def test_wait_deadline_precedes_late_signal_and_is_catchable() -> None:
    cp = InMemoryCheckpointer()
    backend = _TestBackend(start_ns=1_000_000_000)
    sink = _ListSink()
    events = sink.events
    ev = Evaluator(backend, checkpointer=cp, sinks=(sink,))

    wait_step = Wait(key="approve", timeout_s=1.0)
    fallback = Bind(
        expr=_node("pkg:wt_fb", "wt_fb", _format_wait_timeout),
        kwargs={"err": Error},
    )
    flow = Catch(
        primary=wait_step,
        handlers=((WaitTimeoutError, fallback),),
    )

    with pytest.raises(FlowPausedSignal) as paused:
        await ev.aexecute(flow, run_id="deadline-1")
    token = paused.value.tokens[0]
    assert token.deadline_ns is not None

    # Advance clock PAST deadline with late signal: timeout wins over late signal!
    assert any(isinstance(e, FlowPaused) for e in events)
    backend.clock_ns = token.deadline_ns + 500
    res = await ev.aresume(flow, "deadline-1", signals={"approve": "too-late"})
    assert res == "timed_out:True:True"
    assert any(isinstance(e, FlowResumed) for e in events)

    steps = await cp.load_steps("deadline-1")
    wait_rec = steps[token.step_path]
    assert wait_rec.status is NodeStatus.CANCELLED
    assert wait_rec.error is not None and wait_rec.error.matches(WaitTimeoutError)
    assert any(
        isinstance(e, NodeFinished)
        and e.step_path == token.step_path
        and e.status is NodeStatus.CANCELLED
        for e in events
    )

    # Replaying a persisted CANCELLED wait raises WaitTimeoutError (with/without error).
    cp_replay = InMemoryCheckpointer()
    ev_replay = Evaluator(backend, checkpointer=cp_replay)
    w_only = Wait(key="expired")
    for rid, err in (
        ("exp-msg", ErrorRecord.from_exception(WaitTimeoutError("custom expired"))),
        ("exp-none", None),
    ):
        await cp_replay.save_run(
            RunRecord(
                run_id=rid,
                topology_digest=compile_flow(w_only).topology_digest,
                flow_name="f",
                status=FlowStatus.PAUSED,
            )
        )
        await cp_replay.save_step(
            StepRecord(
                run_id=rid,
                step_path="/wait[expired]",
                status=NodeStatus.CANCELLED,
                error=err,
            )
        )
        with pytest.raises(WaitTimeoutError):
            await ev_replay.aresume(w_only, rid)


# ---------------------------------------------------------------------------
# 4. allow_downstream_changes & Replay Determinism Checks
# ---------------------------------------------------------------------------


async def test_allow_downstream_changes_and_replay_determinism_errors() -> None:
    cp = InMemoryCheckpointer()
    backend = _TestBackend()
    ev = Evaluator(backend, checkpointer=cp)

    inc = _node("pkg:inc", "inc", _add_one)
    dbl = _node("pkg:dbl", "dbl", _double)
    c10 = _node("pkg:c10", "c10", _const_ten)

    flow_v1 = Seq(
        steps=(
            inc,
            Route(branches=((2, Wait(key="approve")),), default=c10),
            inc,
        )
    )
    flow_v2_downstream = Seq(
        steps=(
            inc,
            Route(branches=((2, Wait(key="approve")),), default=c10),
            dbl,  # changed downstream step after Wait
        )
    )
    flow_v2_prefix_changed = Seq(
        steps=(
            dbl,  # changed ALREADY EXECUTED prefix step!
            Route(branches=((2, Wait(key="approve")),), default=c10),
            inc,
        )
    )

    with pytest.raises(FlowPausedSignal):
        await ev.aexecute(flow_v1, args=(1,), run_id="upgrade-1")

    # Strict resume rejects digest mismatch by default.
    with pytest.raises(ReplayDeterminismError, match="Topology digest mismatch"):
        await ev.aresume(flow_v2_downstream, "upgrade-1", signals={"approve": 5})

    # allow_downstream_changes rejects diverged executed prefix.
    with pytest.raises(ReplayDeterminismError, match="Executed prefix diverged"):
        await ev.aresume(
            flow_v2_prefix_changed,
            "upgrade-1",
            signals={"approve": 5},
            allow_downstream_changes=True,
        )

    # allow_downstream_changes succeeds for downstream-only edit (and replays $route!).
    res = await ev.aresume(
        flow_v2_downstream,
        "upgrade-1",
        signals={"approve": 5},
        allow_downstream_changes=True,
    )
    assert res == 10

    # Corrupted persisted steps: node_id mismatch, non-string route, missing branch.
    cp_bad = InMemoryCheckpointer()
    ev_bad = Evaluator(backend, checkpointer=cp_bad)

    await cp_bad.save_run(
        RunRecord(
            run_id="bad-node",
            topology_digest=compile_flow(inc).topology_digest,
            flow_name="f",
            status=FlowStatus.PAUSED,
            entry_args=(1,),
        )
    )
    await cp_bad.save_step(
        StepRecord(
            run_id="bad-node",
            step_path="/@inc",
            node_id="pkg:WRONG",
            status=NodeStatus.COMPLETED,
            payload=2,
        )
    )
    with pytest.raises(ReplayDeterminismError, match="recorded node_id='pkg:WRONG'"):
        await ev_bad.aresume(inc, "bad-node")

    route_expr = Route(branches=((1, c10),), default=c10)
    for rid, bad_payload, match in (
        ("bad-route-type", 123, "is not a string"),
        ("bad-route-branch", "r9", "does not exist in workflow"),
    ):
        await cp_bad.save_run(
            RunRecord(
                run_id=rid,
                topology_digest=compile_flow(route_expr).topology_digest,
                flow_name="f",
                status=FlowStatus.PAUSED,
                entry_args=(1,),
            )
        )
        await cp_bad.save_step(
            StepRecord(
                run_id=rid,
                step_path="/$route",
                status=NodeStatus.COMPLETED,
                payload=bad_payload,
            )
        )
        with pytest.raises(ReplayDeterminismError, match=match):
            await ev_bad.aresume(route_expr, rid)

    # Replay default route branch (r*) cleanly.
    await cp_bad.save_run(
        RunRecord(
            run_id="good-route-default",
            topology_digest=compile_flow(route_expr).topology_digest,
            flow_name="f",
            status=FlowStatus.PAUSED,
            entry_args=(99,),
        )
    )
    await cp_bad.save_step(
        StepRecord(
            run_id="good-route-default",
            step_path="/$route",
            status=NodeStatus.COMPLETED,
            payload="r*",
        )
    )
    assert await ev_bad.aresume(route_expr, "good-route-default") == 10


# ---------------------------------------------------------------------------
# 5. Shielding, Events (Zero-Allocation & Sink Isolation) & Middlewares
# ---------------------------------------------------------------------------


async def test_shield_cleanup_events_zero_alloc_and_sink_warning_isolation() -> None:
    cp = InMemoryCheckpointer()
    backend = _TestBackend()
    backend.emit_retry_once_for.add("pkg:inc")

    sync_sink = _ListSink()
    sync_events = sync_sink.events
    async_events: list[Event] = []

    async def async_sink(event: Event) -> None:
        async_events.append(event)

    def broken_sink(event: Event) -> None:
        raise RuntimeError("sink exploded")

    ev = Evaluator(
        backend,
        checkpointer=cp,
        sinks=(sync_sink, async_sink, broken_sink),
    )

    inc = _node("pkg:inc", "inc", _add_one, validate=False)
    with pytest.warns(RuntimeWarning, match="sink exploded"):
        assert (
            await ev.aexecute(inc, args=(1,), run_id="ev-ok", metadata={"k": "v"}) == 2
        )

    event_types = [type(e) for e in sync_events]
    assert event_types == [
        FlowStarted,
        NodeQueued,
        NodeStarted,
        NodeRetrying,
        NodeStarted,
        NodeFinished,
        FlowFinished,
    ]
    assert sync_events == async_events

    # Shielded terminal cleanup: Exception (FAILED), FlowTimeoutError (CANCELLED),
    # NodeTimeoutError (NodeStatus.CANCELLED), and BaseException cancel (CANCELLED).
    for node_fn, rid, expected_flow_status, expected_node_status, exc_cls in (
        (_fail_value, "sh-fail", FlowStatus.FAILED, NodeStatus.FAILED, ValueError),
        (
            _fail_node_timeout,
            "sh-nt",
            FlowStatus.FAILED,
            NodeStatus.CANCELLED,
            NodeTimeoutError,
        ),
        (
            _fail_flow_timeout,
            "sh-ft",
            FlowStatus.CANCELLED,
            NodeStatus.FAILED,
            FlowTimeoutError,
        ),
        (
            _fail_base_exc,
            "sh-cancel",
            FlowStatus.CANCELLED,
            NodeStatus.CANCELLED,
            asyncio.CancelledError,
        ),
    ):
        sync_events.clear()
        shields_before = backend.shield_calls
        failing_node = _node(f"pkg:{rid}", rid, node_fn)
        with (
            pytest.warns(RuntimeWarning, match="sink exploded"),
            pytest.raises(exc_cls),
        ):
            await ev.aexecute(failing_node, args=(1,), run_id=rid)
        assert backend.shield_calls == shields_before + 1
        rec = await cp.load_run(rid)
        assert rec is not None and rec.status is expected_flow_status
        node_fin = [e for e in sync_events if isinstance(e, NodeFinished)]
        flow_fin = [e for e in sync_events if isinstance(e, FlowFinished)]
        assert node_fin[-1].status is expected_node_status
        assert flow_fin[-1].status is expected_flow_status

    # Zero-allocation fast-path when sinks=() or backend.is_replaying() is True.
    # Verify neither Event allocation nor sink invocation occurs.
    replay_backend = _TestBackend(
        capabilities=BackendCapabilities(event_sourced=True),
        replaying=True,
    )
    replay_sink = _ListSink()
    ev_replaying = Evaluator(replay_backend, sinks=(replay_sink,))
    assert await ev_replaying.aexecute(inc, args=(2,)) == 3
    assert replay_sink.events == []

    # Wait node without sinks emits nothing (exercises events_active=False branches).
    ev_no_sinks = Evaluator(_TestBackend())
    with pytest.raises(FlowPausedSignal):
        await ev_no_sinks.aexecute(Wait(key="quiet"))

    # Node failure/cancel without sinks (exercises events_active=False error paths).
    with pytest.raises(ValueError):
        await ev_no_sinks.aexecute(_node("pkg:fv", "fv", _fail_value), args=(1,))
    with pytest.raises(asyncio.CancelledError):
        await ev_no_sinks.aexecute(_node("pkg:fb", "fb", _fail_base_exc), args=(1,))


async def test_middleware_onion_cache_short_circuit_and_replay_safe() -> None:
    trace: list[str] = []

    class _TracingMiddleware:
        replay_safe: bool = True

        def __init__(self, label: str) -> None:
            self._label = label

        async def __call__(self, call: NodeCall, call_next: NextFn) -> NodeOutcome:
            trace.append(f"before:{self._label}")
            outcome = await call_next(call)
            trace.append(f"after:{self._label}")
            return outcome

    class _CacheMiddleware:
        replay_safe: bool = True

        async def __call__(self, call: NodeCall, call_next: NextFn) -> NodeOutcome:
            trace.append("cache_hit")
            return NodeOutcome(value=777, cached=True)

    class _UnsafeMiddleware:
        replay_safe: bool = False

        async def __call__(self, call: NodeCall, call_next: NextFn) -> NodeOutcome:
            return await call_next(call)

    backend = _TestBackend()
    cache_sink = _ListSink()
    inc = _node("pkg:inc", "inc", _add_one)

    ev_order = Evaluator(
        backend,
        middlewares=(_TracingMiddleware("outer"), _TracingMiddleware("inner")),
    )
    assert await ev_order.aexecute(inc, args=(4,)) == 5
    assert trace == ["before:outer", "before:inner", "after:inner", "after:outer"]

    # Cache middleware short-circuits backend.run_node and sets cached=True.
    trace.clear()
    backend.executed_node_ids.clear()
    ev_cache = Evaluator(
        backend,
        middlewares=(_TracingMiddleware("outer"), _CacheMiddleware()),
        sinks=(cache_sink,),
    )
    assert await ev_cache.aexecute(inc, args=(4,)) == 777
    assert backend.executed_node_ids == []
    assert trace == ["before:outer", "cache_hit", "after:outer"]
    node_finished = [e for e in cache_sink.events if isinstance(e, NodeFinished)][0]
    assert node_finished.cached is True

    # Non-replay-safe middleware rejected on event_sourced backend.
    es_backend = _TestBackend(capabilities=BackendCapabilities(event_sourced=True))
    ev_es = Evaluator(es_backend, middlewares=(_UnsafeMiddleware(),))
    with pytest.raises(WiringError, match="replay_safe=False"):
        await ev_es.aexecute(inc, args=(1,))


# ---------------------------------------------------------------------------
# 6. Dynamic Subflows (Atomic Resume, Whitelist, Depth Limit)
# ---------------------------------------------------------------------------


_SPAWN_CHILD_WAIT = Seq(
    steps=(
        Bind(expr=_node("pkg:sub_inc", "sub_inc", _add_one), args=(1,)),
        Wait(key="sub_approve"),
        _node("pkg:sub_dbl", "sub_dbl", _double),
    )
)
_SUB_OUT_A = Bind(expr=_node("pkg:sub_a", "sub_a", _add_one), args=(4,))
_SPAWN_CHILD_SIMPLE = Seq(
    steps=(
        _SUB_OUT_A,
        _node("pkg:sub_c", "sub_c", _add_one),
        Bind(
            expr=_node("pkg:sub_sum", "sub_sum", _add_pair),
            kwargs={"y": OutputRef(target=_SUB_OUT_A)},
        ),
    )
)


def _spawn_wait_flow() -> _DynamicResult:
    return _DynamicResult(_SPAWN_CHILD_WAIT)


def _spawn_wrapper_flow() -> _DynamicResult:
    return _DynamicResult(_SubflowWrapper(_SPAWN_CHILD_SIMPLE))


def _spawn_invalid_object() -> _DynamicResult:
    return _DynamicResult("not_an_expr")


def _spawn_undeclared() -> _DynamicResult:
    return _DynamicResult(_node("pkg:secret", "secret", _const_ten))


_RECURSIVE_SPAWNER_HOLDER: list[Expr] = []


def _spawn_self_recursively() -> _DynamicResult:
    return _DynamicResult(_RECURSIVE_SPAWNER_HOLDER[0])


async def test_dynamic_subflow_atomic_resume_whitelist_and_depth_limit() -> None:
    cp = InMemoryCheckpointer()
    codec = _RegistryCodec()
    backend = _TestBackend()
    ev = Evaluator(backend, checkpointer=cp, codec=codec)

    codec_holder = _RegistryCodec()

    def _make_subflow_descriptor() -> _DynamicResult:
        return _DynamicResult(codec_holder.encode_expr(_SPAWN_CHILD_SIMPLE))

    # Test 1: In-memory (no checkpointer) dynamic subflow via wrapper & void clearing.
    # _SPAWN_CHILD_SIMPLE: sub_a(4)=5 -> sub_c(5)=6 -> sub_sum(6, y=sub_a.out=5) = 11.
    ev_mem = Evaluator(backend, codec=codec_holder)
    spawner_wrap = _node("pkg:sw", "sw", _spawn_wrapper_flow)
    assert await ev_mem.aexecute(spawner_wrap) == 11

    spawner_void = _node("pkg:sv", "sv", _spawn_wrapper_flow, void=True)
    assert await ev_mem.aexecute(spawner_void) is None

    # Retained .out on spawning node propagates subflow result!
    flow_retain_sub = Seq(
        steps=(
            spawner_wrap,
            _node("pkg:c10", "c10", _const_ten),
            Bind(
                expr=_node("pkg:add2", "add2", _add_pair),
                kwargs={"y": OutputRef(target=spawner_wrap)},
            ),
        )
    )
    assert await ev_mem.aexecute(flow_retain_sub) == 21

    # Non-Expr returned as subflow raises WiringError.
    with pytest.raises(WiringError, match="returned non-Expr object"):
        await ev_mem.aexecute(_node("pkg:bad_sub", "bad_sub", _spawn_invalid_object))

    # ExprDescriptor returned directly decodes via codec (and fails without codec).
    desc_spawner = _node("pkg:desc_sp", "desc_sp", _make_subflow_descriptor)
    assert await ev_mem.aexecute(desc_spawner) == 11
    with pytest.raises(WiringError, match="requires a Codec"):
        await Evaluator(backend).aexecute(desc_spawner)

    # Test 2: Checkpointer atomic subflow persistence & pause/resume!
    portable_spawner = _node(
        "pkg:p_sp",
        "p_sp",
        _spawn_wrapper_flow,
        spawns=(_SPAWN_CHILD_SIMPLE,),
    )
    # Without codec, persisting subflow with checkpointer raises WiringError.
    with pytest.raises(WiringError, match="requires a Codec"):
        await Evaluator(backend, checkpointer=InMemoryCheckpointer()).aexecute(
            portable_spawner
        )

    # With checkpointer + codec, spawner persists atomic StepRecord(subflow=...)!
    backend.executed_node_ids.clear()
    assert await ev.aexecute(portable_spawner, run_id="sub-done") == 11
    steps = await cp.load_steps("sub-done")
    assert steps["/@p_sp"].subflow is not None

    # Pause inside dynamic subflow and resume without re-running spawner!
    spawner_pause = _node(
        "pkg:sp_pause",
        "sp_pause",
        _spawn_wait_flow,
        spawns=(_SPAWN_CHILD_WAIT,),
    )
    backend.executed_node_ids.clear()
    with pytest.raises(FlowPausedSignal) as sub_pause:
        await ev.aexecute(spawner_pause, run_id="sub-pause-1")
    assert sub_pause.value.tokens[0].key == "sub_approve"
    assert "$sub" in sub_pause.value.tokens[0].step_path
    assert backend.executed_node_ids.count("pkg:sp_pause") == 1

    resumed = await ev.aresume(
        spawner_pause, "sub-pause-1", signals={"sub_approve": 21}
    )
    assert resumed == 42
    # Spawner was NOT re-executed on resume; subflow resumed from atomic StepRecord!
    assert backend.executed_node_ids.count("pkg:sp_pause") == 1

    # Test 3: spawns whitelist enforcement (missing spawns & undeclared nested node).
    ev_cross = Evaluator(
        _TestBackend(capabilities=BackendCapabilities(cross_process=True))
    )
    with pytest.raises(WiringError, match="without declaring spawns"):
        await ev_cross.aexecute(_node("pkg:no_sp", "no_sp", _spawn_wrapper_flow))

    nested_spawner = _node(
        "pkg:nested_sp",
        "nested_sp",
        _spawn_undeclared,
        spawns=(portable_spawner, portable_spawner),
    )
    with pytest.raises(WiringError, match="contains undeclared node 'pkg:secret'"):
        await ev_cross.aexecute(nested_spawner)

    # Test 4: 64-layer recursion depth limit raises RecursionError!
    recursive_node = _node("pkg:rec", "rec", _spawn_self_recursively)
    _RECURSIVE_SPAWNER_HOLDER[:] = [recursive_node]
    try:
        with pytest.raises(
            RecursionError, match=f"maximum recursion depth \\({MAX_SUBFLOW_DEPTH}\\)"
        ):
            await ev_mem.aexecute(recursive_node)
    finally:
        _RECURSIVE_SPAWNER_HOLDER.clear()


async def test_regressions_nested_loop_safe_replay_wait_clock_and_frontier() -> None:
    # 1. Nested Loop after Par inside outer Loop(max_steps=2) preserves UNPACK_PAR!
    backend = _TestBackend()
    ev = Evaluator(backend)
    inc = _node("pkg:inc", "inc", _add_one)
    dbl = _node("pkg:dbl_loop", "dbl_loop", _double)
    sum_or_inc = _node("pkg:sum_or_inc", "sum_or_inc", _add_pair_or_one)
    nested_loop = Loop(
        body=Seq(
            steps=(
                Par(branches=(inc, dbl)),
                Loop(body=sum_or_inc, max_steps=2),
            )
        ),
        max_steps=2,
    )
    # iter 0: entry=1 -> Par(2, 2) -> inner0=4 -> inner1=5
    # iter 1: pipe=5 -> Par(6, 10) -> inner0=16 -> inner1=17
    assert await ev.aexecute(nested_loop, args=(1,)) == 17

    # 2. Safe failure persists to Checkpointer and replays on resume without re-running!
    cp = InMemoryCheckpointer()
    ev_cp = Evaluator(backend, checkpointer=cp)
    fail_val = _node("pkg:safe_fail", "safe_fail", _fail_value)
    named_safe = Named(alias="safe_out", expr=Safe(expr=fail_val))
    fmt_safe = _node("pkg:fmt_safe", "fmt_safe", _format_safe_result)
    safe_wait_flow = Seq(
        steps=(
            named_safe,
            Wait(key="after_safe"),
            Bind(expr=fmt_safe, kwargs={"res": OutputRef(target=named_safe)}),
        )
    )
    backend.executed_node_ids.clear()
    with pytest.raises(FlowPausedSignal):
        await ev_cp.aexecute(safe_wait_flow, args=(7,), run_id="safe-replay")
    assert backend.executed_node_ids.count("pkg:safe_fail") == 1
    steps = await cp.load_steps("safe-replay")
    assert steps["/s0/n[safe_out]/safe"].status is NodeStatus.FAILED

    res = await ev_cp.aresume(
        safe_wait_flow,
        "safe-replay",
        signals={"after_safe": "ok"},
        allow_downstream_changes=True,
    )
    assert res == "ok:bad:7"
    assert backend.executed_node_ids.count("pkg:safe_fail") == 1

    # 3. Replaying retained NodeExpr & Bind across Wait, plus non-COMPLETED step.
    bound_inc = Bind(expr=inc, args=(5,))
    node_dbl = _node("pkg:dbl_r", "dbl_r", _double)
    add3 = _node("pkg:add3_r", "add3_r", _add_triple)
    retain_flow = Seq(
        steps=(
            bound_inc,
            node_dbl,
            Wait(key="go"),
            Bind(
                expr=add3,
                kwargs={
                    "y": OutputRef(target=bound_inc),
                    "z": OutputRef(target=node_dbl),
                },
            ),
        )
    )
    with pytest.raises(FlowPausedSignal):
        await ev_cp.aexecute(retain_flow, run_id="retain-replay")
    # bound_inc=6, node_dbl=12, signal=10 -> 10 + 6 + 12 = 28
    assert await ev_cp.aresume(retain_flow, "retain-replay", signals={"go": 10}) == 28

    # Non-COMPLETED recorded StepRecord on a NodeExpr re-executes on resume.
    await cp.save_run(
        RunRecord(
            run_id="retry-failed-step",
            topology_digest=compile_flow(inc).topology_digest,
            flow_name="inc",
            status=FlowStatus.FAILED,
            entry_args=(3,),
        )
    )
    await cp.save_step(
        StepRecord(
            run_id="retry-failed-step",
            step_path="/@inc",
            node_id="pkg:inc",
            status=NodeStatus.FAILED,
        )
    )
    assert await ev_cp.aresume(inc, "retry-failed-step") == 4

    # 4. Brand-new Wait with tiny timeout_s on ticking clock must not expire early!
    ticking_be = _TestBackend(start_ns=1_000_000_000)
    ev_tick = Evaluator(ticking_be, checkpointer=InMemoryCheckpointer())
    tiny_wait = Wait(key="tiny", timeout_s=1e-9)
    with pytest.raises(FlowPausedSignal) as tiny_pause:
        await ev_tick.aexecute(tiny_wait, run_id="tiny-1")
    assert tiny_pause.value.tokens[0].key == "tiny"
    # On resume after deadline without sinks, Wait expires with WaitTimeoutError.
    ticking_be.clock_ns = (tiny_pause.value.tokens[0].deadline_ns or 0) + 100
    with pytest.raises(WaitTimeoutError):
        await ev_tick.aresume(tiny_wait, "tiny-1")

    # 5. Replay frontier: is_replaying() True -> False mid-run_node gives duration=0.
    frontier_be = _TestBackend(
        capabilities=BackendCapabilities(event_sourced=True),
        replaying=True,
    )
    frontier_be.flip_replay_off_on_node.add("pkg:inc")
    frontier_sink = _ListSink()
    ev_frontier = Evaluator(frontier_be, sinks=(frontier_sink,))
    assert await ev_frontier.aexecute(inc, args=(10,)) == 11
    node_fin = [e for e in frontier_sink.events if isinstance(e, NodeFinished)]
    assert len(node_fin) == 1
    assert node_fin[0].duration_ns == 0


# ---------------------------------------------------------------------------
# 7. Subprocess Sandbox Purity
# ---------------------------------------------------------------------------


def test_evaluator_imports_pure_stdlib_in_subprocess() -> None:
    code = (
        "import sys, streamlet.evaluator; "
        f"forbidden = {list(FORBIDDEN_SANDBOX_MODULES)!r}; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Forbidden modules loaded by evaluator: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
