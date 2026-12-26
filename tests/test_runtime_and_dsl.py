"""Contract and integration tests for Streamlet v3 Runtime, DSL, and lazy exports."""

from __future__ import annotations

import contextlib
import functools
import subprocess
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

import anyio
import pytest
from pydantic import BaseModel, Field

import streamlet
from streamlet import (
    Error,
    ErrorRecord,
    Event,
    Flow,
    FlowContext,
    FlowFinished,
    FlowPausedSignal,
    FlowStatus,
    FlowTimeoutError,
    InMemoryCheckpointer,
    JsonCodec,
    LocalBackend,
    Node,
    NodeCall,
    NodeOutcome,
    NodeSpec,
    NodeTimeoutError,
    PauseToken,
    Result,
    Runtime,
    RuntimeConfigBuilder,
    SignalPaused,
    SignalRequest,
    SignalResult,
    SignalValue,
    WiringError,
    current_flow,
    current_runtime,
    loop,
    named,
    node,
    par,
    safe,
    wait,
)
from streamlet.spi import UNSET, BackendCapabilities, ExecutionHost, NextFn

FORBIDDEN_IMPORT_MODULES = (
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
# Module-level portable nodes & schemas for DSL and Runtime tests
# ---------------------------------------------------------------------------


class _Approval(BaseModel):
    approved: bool
    reviewer: str = Field(min_length=1)


@node
def _parse_int(raw: str) -> int:
    return int(raw)


@node
def _add_one(x: int) -> int:
    return x + 1


@node
def _double(x: int) -> int:
    return x * 2


@node
async def _async_inc(x: int) -> int:
    await anyio.lowlevel.checkpoint()
    return x + 1


@node
def _sum_pair(a: int, b: int) -> int:
    return a + b


@node
def _sum_triple(a: int, b: int, c: int) -> int:
    return a + b + c


@node(void=True, tags=("side-effect",), meta={"tier": "low"})
def _void_audit(x: int) -> int:
    return x


@node
def _pick_route(score: int) -> str:
    return "fast" if score >= 10 else "manual"


@node
def _fast_tag(val: int) -> str:
    return f"fast:{val}"


@node
def _manual_apply(decision: _Approval, val: int) -> str:
    state = "ok" if decision.approved else "no"
    return f"manual:{val}:{state}:{decision.reviewer}"


@node
def _fail_value(x: int) -> int:
    raise ValueError(f"bad:{x}")


@node
def _fail_key(x: int) -> int:
    raise KeyError(f"key:{x}")


@node
def _recover_err(x: int, err: ErrorRecord) -> str:
    return f"recovered:{x}:{err.type_name}"


@node
def _recover_default(x: int) -> str:
    return f"default:{x}"


@node
def _biz_kwargs_node(
    run_id: str,
    flow: str,
    metadata: str,
    timeout: int,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "flow": flow,
        "metadata": metadata,
        "timeout": timeout,
    }


@node(timeout=5.0)
def _inspect_ctx_sync(x: int) -> dict[str, Any]:
    ctx = current_flow()
    rem = ctx.node.remaining_timeout()
    return {
        "x": x,
        "run_id": ctx.run_id,
        "name": ctx.name,
        "meta": ctx.metadata["tenant"],
        "res": ctx.resource("db"),
        "path": ctx.node.path,
        "attempt": ctx.node.attempt,
        "has_rem": rem is not None and rem > 0,
        "cancelled": ctx.node.is_cancelled(),
    }


@node(timeout=5.0)
async def _inspect_ctx_async(x: int) -> dict[str, Any]:
    await anyio.lowlevel.checkpoint()
    ctx = current_flow()
    return {
        "x": x,
        "run_id": ctx.run_id,
        "res": ctx.resource("db"),
        "path": ctx.node.path,
    }


@node(timeout=5.0)
async def _slow_step(delay_s: float) -> str:
    await anyio.sleep(delay_s)
    return "done"


@node(timeout=0.02)
async def _short_step_timeout(delay_s: float) -> str:
    await anyio.sleep(delay_s)
    return "done"


@node
def _until_check(v: int) -> int:
    return v


def _ge_five(v: int) -> bool:
    return v >= 5


class _CallableNodeObj:
    def __call__(self, x: int) -> int:
        return x + 10


@node
async def _portable_reenter_resume(x: int) -> int:
    del x
    rt: Runtime = current_flow().resource("box")[0]
    return int(await rt.aresume(_add_one, "r-other"))


# ---------------------------------------------------------------------------
# 1. Subprocess Pure-Stdlib Import Gate & Lazy PEP 562 Top-Level Exports
# ---------------------------------------------------------------------------


def test_top_level_import_and_runtime_init_are_pure_stdlib_in_subprocess() -> None:
    code = (
        "import sys; "
        "from streamlet import ("
        "node, Node, Flow, wait, safe, loop, named, Error, Runtime"
        "); "
        "rt = Runtime(); "
        f"forbidden = {list(FORBIDDEN_IMPORT_MODULES)!r}; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Forbidden modules eagerly loaded: {loaded}'; "
        "assert isinstance(rt, Runtime)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_top_level_lazy_exports_dir_and_missing_attr() -> None:
    listed = dir(streamlet)
    for name in streamlet.__all__:
        assert name in listed

    # Lazy L2 exports resolve cleanly on demand.
    assert streamlet.JsonCodec is JsonCodec
    assert streamlet.LocalBackend is LocalBackend
    assert streamlet.InMemoryCheckpointer is InMemoryCheckpointer

    missing_name = "NoSuchSymbol"
    with pytest.raises(AttributeError, match="has no attribute 'NoSuchSymbol'"):
        _ = getattr(streamlet, missing_name)


# ---------------------------------------------------------------------------
# 2. Declarative DSL Operators, @node Decorator & Combinators
# ---------------------------------------------------------------------------


def test_dsl_node_decorator_and_zero_method_chain_combinators() -> None:
    # Node metadata, properties, repr, callable object, spawns coercion.
    assert isinstance(_add_one, Node)
    assert isinstance(_add_one, Flow)
    assert _add_one.id.endswith("._add_one")
    assert _add_one.name == "_add_one"
    assert _add_one.fn is not None
    assert "Node(" in repr(_add_one)
    assert _void_audit.spec.void is True
    assert _void_audit.spec.tags == frozenset({"side-effect"})
    assert _void_audit.spec.meta["tier"] == "low"

    callable_node = node(id="custom:callable", name="cobj")(_CallableNodeObj())
    assert callable_node.id == "custom:callable"
    assert callable_node.run(5) == 15

    # spawns accepts Node, Flow, NodeSpec, and raw Expr; rejects invalid items.
    @node(spawns=(_add_one, _add_one >> _double, _double.spec, _double.expr))
    def _spawner_ok(x: int) -> Flow[int]:
        return _add_one(x)

    assert len(_spawner_ok.spec.spawns) == 4
    assert _spawner_ok.run(4) == 5

    with pytest.raises(WiringError, match="spawns entries must be"):
        node(spawns=(123,))(lambda x: x)  # type: ignore[arg-type]

    # Rejects functools.partial and non-callable.
    with pytest.raises(WiringError, match="functools.partial is not supported"):
        node(functools.partial(_sum_pair.fn, 1))
    with pytest.raises(WiringError, match="@node expects a callable"):
        node(123)  # type: ignore[call-overload]

    # Seq, Par, __rrshift__, Map, Route, Named.out, Bind, par() entry bind.
    named_pair = named("init_inc", _add_one >> _double)
    pipeline = named_pair >> [_add_one, _double] >> _sum_triple(c=named_pair.out)
    # 2 -> inc=3 -> dbl=6 (init_inc) -> Par(7, 12) -> 7 + 12 + 6 = 25
    assert pipeline.run(2) == 25

    # [a, b] >> c (__rrshift__) and par(a, b)(x=...) entry binding.
    assert ([_add_one, _double] >> _sum_pair).run(3) == 10
    assert (par(_add_one, _double)(x=3) >> _sum_pair).run() == 10

    # Map syntax: [step, ...] and a >> [step, ...] >> b.
    @node
    def _make_range(n: int) -> list[int]:
        return list(range(1, n + 1))

    @node
    def _sum_list(items: list[int]) -> int:
        return sum(items)

    assert (_make_range >> [_double, ...] >> _sum_list).run(3) == 12
    assert ([_double, ...] >> _sum_list).run([1, 2, 3]) == 12

    # Route syntax: a >> {k: b, ...: d}.
    route_flow = _pick_route >> {
        "fast": _fast_tag(val=10),
        ...: _fast_tag(val=0),
    }
    assert route_flow.run(12) == "fast:10"
    assert route_flow.run(2) == "fast:0"

    # Catch syntax: a | fb, a | {Exc: h, (E1, E2): h2, ...: d}, [a, b] | fb.
    assert (_fail_value | _recover_default).run(5) == "default:5"
    assert ([_fail_value, _add_one] | _recover_default).run(5) == "default:5"
    typed_catch = _fail_value | {
        (KeyError, ValueError): _recover_err(err=Error),
        ...: _recover_default,
    }
    assert typed_catch.run(3) == "recovered:3:builtins.ValueError"
    typed_catch_single = _fail_key | {
        ValueError: _recover_default,
        KeyError: _recover_err(err=Error),
    }
    assert typed_catch_single.run(3) == "recovered:3:builtins.KeyError"

    # Loop: step * 3, 3 * step, loop(step, until=..., max_steps=...).
    assert (_add_one * 3).run(1) == 4
    assert (3 * _add_one).run(1) == 4
    assert loop(_add_one, until=_ge_five, max_steps=10).run(1) == 5
    assert loop([_add_one, _double], max_steps=1).run(2) == (3, 4)

    # safe(step) & safe([a, b]) & named("p", [a, b]).
    ok_safe = safe(_add_one).run(4)
    assert isinstance(ok_safe, Result) and ok_safe.unwrap() == 5
    err_safe = safe(_fail_value).run(4)
    assert isinstance(err_safe, Result) and not err_safe.ok
    assert safe([_add_one, _double]).run(2).unwrap() == (3, 4)
    assert named("p", [_add_one, _double]).run(2) == (3, 4)

    # to_mermaid, validate(portable=True), equality, repr.
    diagram = pipeline.to_mermaid(direction="TD")
    assert diagram.startswith("flowchart TD\n")
    compiled = pipeline.validate(portable=True)
    assert compiled.topology_digest
    assert (_add_one >> _double) == (_add_one >> _double)
    assert (_add_one >> _double) != "not-a-flow"
    assert repr(_add_one >> _double).startswith("Flow(")

    # Zero business parameter name hijacking on flow.run / rt.run!
    biz_kwargs = {
        "run_id": "biz-1",
        "flow": "orders",
        "metadata": "custom",
        "timeout": 99,
    }
    assert _biz_kwargs_node.run(**biz_kwargs) == biz_kwargs
    assert Runtime().run(_biz_kwargs_node, **biz_kwargs) == biz_kwargs


async def test_dsl_async_arun_and_no_kwarg_hijacking() -> None:
    named_pair = named("init_inc", _add_one >> _double)
    pipeline = named_pair >> [_add_one, _double] >> _sum_triple(c=named_pair.out)
    assert await pipeline.arun(2) == 25

    biz_kwargs = {
        "run_id": "biz-1",
        "flow": "orders",
        "metadata": "custom",
        "timeout": 99,
    }
    assert await _biz_kwargs_node.arun(**biz_kwargs) == biz_kwargs
    rt = Runtime()
    assert await rt.arun(_biz_kwargs_node, **biz_kwargs) == biz_kwargs
    assert await rt.arun(_add_one.validate(), 5) == 6


def test_dsl_invalid_operator_and_combinator_errors() -> None:
    with pytest.raises(WiringError, match="cannot be empty"):
        _ = _add_one >> []
    with pytest.raises(WiringError, match="Map target cannot be Ellipsis"):
        _ = _add_one >> [..., ...]
    with pytest.raises(WiringError, match=r"exactly \[step, \.\.\.\]"):
        _ = _add_one >> [_add_one, ..., _double]
    with pytest.raises(WiringError, match="Expected Flow, list"):
        _ = _add_one >> 123  # type: ignore[operator]
    with pytest.raises(WiringError, match="Expected Flow or list"):
        _ = _add_one | 123  # type: ignore[operator]
    with pytest.raises(WiringError, match="tuple cannot be empty"):
        _ = _add_one | {(): _double}
    with pytest.raises(WiringError, match="Loop repetition count must be an int"):
        _ = _add_one * True
    with pytest.raises(WiringError, match="Loop repetition count must be an int"):
        _ = "2" * _add_one  # type: ignore[operator]
    with pytest.raises(WiringError, match="max_steps must be >= 1"):
        _ = _add_one * 0
    with pytest.raises(WiringError, match="requires at least one branch"):
        par()


# ---------------------------------------------------------------------------
# 3. Immutable Runtime, Plugin Freezing, with_, Context Manager & Lifecycle
# ---------------------------------------------------------------------------


class _AuditPlugin:
    """Test plugin exercising every RuntimeConfigBuilder registration hook."""

    def __init__(self, sink_events: list[Event], hook_log: list[str]) -> None:
        self.configure_calls = 0
        self._sink_events = sink_events
        self._hook_log = hook_log

    def configure(self, builder: RuntimeConfigBuilder) -> None:
        self.configure_calls += 1

        class _PassThroughMW:
            replay_safe: bool = True

            async def __call__(self, call: NodeCall, call_next: NextFn) -> NodeOutcome:
                return await call_next(call)

        def _sink(event: Event) -> None:
            self._sink_events.append(event)

        def _hook(
            spec: NodeSpec,
            ctx: FlowContext,
            headers: Mapping[str, str],
        ) -> contextlib.AbstractContextManager[None]:
            del ctx, headers

            @contextlib.contextmanager
            def _cm() -> Any:
                self._hook_log.append(spec.id)
                yield

            return _cm()

        builder.add_middleware(_PassThroughMW())
        builder.add_sink(_sink)
        builder.add_resource("db", "plugin-db")
        builder.add_resource("cache", "plugin-cache")
        builder.add_worker_hook(_hook)
        builder.set_codec(JsonCodec(schemas=(_Approval,)))


async def test_runtime_immutability_plugins_with_and_context_manager() -> None:
    events: list[Event] = []
    hook_log: list[str] = []
    plugin = _AuditPlugin(events, hook_log)
    cp = InMemoryCheckpointer()

    rt = Runtime(
        checkpointer=cp,
        plugins=(plugin,),
        resources={"db": "user-db"},  # user resource overrides plugin default
        concurrency=4,
        validate=True,
    )
    assert plugin.configure_calls == 1
    assert rt.backend is None
    assert rt.checkpointer is cp
    assert len(rt.middlewares) == 1
    assert len(rt.sinks) == 1
    assert rt.plugins == (plugin,)
    assert rt.resources["db"] == "user-db"
    assert rt.resources["cache"] == "plugin-cache"
    assert rt.concurrency == 4
    assert rt.validate is True
    assert isinstance(rt.codec, JsonCodec)
    assert len(rt.worker_hooks) == 1
    assert rt.worker_env.resources["db"] == "user-db"

    # Immutability checks.
    with pytest.raises(AttributeError, match="Runtime is immutable"):
        rt.concurrency = 8  # type: ignore[misc]
    with pytest.raises(AttributeError, match="Runtime is immutable"):
        del rt.validate
    with pytest.raises(TypeError):
        rt.resources["db"] = "mutated"  # type: ignore[index]

    # Validation errors on bad concurrency & bad flow_timeout & invalid flow.
    for bad_conc in (0, -1, True):
        with pytest.raises(ValueError, match="concurrency"):
            Runtime(concurrency=bad_conc)
    for bad_timeout in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="flow_timeout"):
            await rt.aexecute(_add_one, args=(1,), flow_timeout=bad_timeout)
    with pytest.raises(WiringError, match="Expected a Flow"):
        await rt.aexecute("not-a-flow")  # type: ignore[arg-type]

    # with_() derives cleanly without re-running unchanged plugins or duplicating hooks.
    derived = rt.with_(checkpointer=None, concurrency=None, validate=False)
    assert plugin.configure_calls == 1
    assert derived.checkpointer is None
    assert derived.concurrency is None
    assert derived.validate is False
    assert len(derived.middlewares) == 1
    assert len(derived.sinks) == 1
    assert len(derived.worker_hooks) == 1
    assert derived.resources["cache"] == "plugin-cache"

    # with_(plugins=...) configures new plugins once; resources=None clears overrides.
    plugin2 = _AuditPlugin([], [])
    replaced = rt.with_(plugins=(plugin2,), resources=None)
    assert plugin2.configure_calls == 1
    assert replaced.resources["db"] == "plugin-db"

    # with rt: context manager nesting + exception unwinding.
    default_rt = current_runtime()
    with rt as entered:
        assert entered is rt
        assert current_runtime() is rt
        # Verify current_flow() in sync & async @node sees resources and metadata!
        sync_ctx = await rt.aexecute(
            _inspect_ctx_sync,
            args=(7,),
            run_id="ctx-sync",
            flow_name="orders",
            metadata={"tenant": "acme"},
        )
        assert sync_ctx["run_id"] == "ctx-sync"
        assert sync_ctx["name"] == "orders"
        assert sync_ctx["meta"] == "acme"
        assert sync_ctx["res"] == "user-db"
        assert sync_ctx["attempt"] == 1
        assert sync_ctx["has_rem"] is True
        assert sync_ctx["cancelled"] is False
        assert hook_log and hook_log[-1] == _inspect_ctx_sync.id

        async_ctx = await rt.aexecute(_inspect_ctx_async, args=(8,), run_id="ctx-async")
        assert async_ctx["res"] == "user-db"

        with pytest.raises(RuntimeError, match="inner-err"), derived:
            assert current_runtime() is derived
            raise RuntimeError("inner-err")
        assert current_runtime() is rt
    assert current_runtime() is default_rt


async def test_runtime_hitl_execute_resume_cancel_and_sync_wrappers() -> None:
    cp = InMemoryCheckpointer()
    rt = Runtime(checkpointer=cp, backend=LocalBackend())

    order_flow = (
        _parse_int
        >> _pick_route
        >> {
            "fast": _fast_tag(val=_parse_int.out),
            ...: wait("approve", schema=_Approval) >> _manual_apply(val=_parse_int.out),
        }
    )

    # Async HITL: aexecute -> FlowPausedSignal -> aresume -> idempotent -> acancel.
    with pytest.raises(FlowPausedSignal) as paused:
        await rt.aexecute(order_flow, args=("4",), run_id="ord-4", flow_version="v1")
    assert paused.value.tokens[0].key == "approve"

    res = await rt.aresume(
        order_flow,
        "ord-4",
        signals={"approve": {"approved": True, "reviewer": "alice"}},
    )
    assert res == "manual:4:ok:alice"
    assert await rt.aresume(order_flow, "ord-4") == "manual:4:ok:alice"
    assert await rt.acancel("ord-4") is False
    assert await rt.acancel("missing-run") is False

    # Pause -> acancel -> True, then re-cancel -> False.
    with pytest.raises(FlowPausedSignal):
        await rt.aexecute(order_flow, args=("2",), run_id="ord-2")
    assert await rt.acancel("ord-2") is True
    assert await rt.acancel("ord-2") is False

    # Sync wrappers (execute / resume / cancel) run cleanly in a worker thread.
    def _sync_hitl() -> tuple[str, bool, bool]:
        rt_sync = Runtime(checkpointer=InMemoryCheckpointer())
        with pytest.raises(FlowPausedSignal):
            rt_sync.execute(order_flow, args=("3",), run_id="sync-3")
        out = rt_sync.resume(
            order_flow,
            "sync-3",
            signals={"approve": {"approved": False, "reviewer": "bob"}},
        )
        with pytest.raises(FlowPausedSignal):
            rt_sync.execute(order_flow, args=("1",), run_id="sync-1")
        cancelled = rt_sync.cancel("sync-1")
        cancelled_again = rt_sync.cancel("sync-1")
        return str(out), cancelled, cancelled_again

    sync_out, sync_c1, sync_c2 = await anyio.to_thread.run_sync(_sync_hitl)
    assert sync_out == "manual:3:no:bob"
    assert sync_c1 is True and sync_c2 is False


# ---------------------------------------------------------------------------
# 4. flow_timeout Clamping & Cancellation + Bounded Concurrency Re-Entry Guard
# ---------------------------------------------------------------------------


class _CustomClockBackend:
    """Minimal custom ExecutionBackend (no .scoped()) for deadline middleware tests."""

    def __init__(self, step_advance_ns: int = 0) -> None:
        self.clock_ns = 1_000_000_000
        self.step_advance_ns = step_advance_ns
        self.seen_timeouts: list[float | None] = []

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(supports_timeout=True)

    async def run_node(self, call: NodeCall, host: ExecutionHost) -> NodeOutcome:
        del host
        self.seen_timeouts.append(call.timeout_s)
        self.clock_ns += self.step_advance_ns
        if call.spec.name == "raise_nt":
            raise NodeTimeoutError("step timed out")
        return NodeOutcome(value=call.spec.fn(*call.args, **call.kwargs))

    async def run_parallel(
        self,
        branches: Sequence[Callable[[], Awaitable[Any]]],
        *,
        concurrency: int | None = None,
    ) -> list[Any]:
        del concurrency
        return [await b() for b in branches]

    async def resolve(self, value: Any) -> Any:
        return value

    async def wait_signal(self, req: SignalRequest) -> SignalResult:
        if req.signal is UNSET:
            return SignalPaused(
                PauseToken(step_path=req.step_path, key=req.key, created_at_ns=0)
            )
        return SignalValue(value=req.signal)

    async def shield(self, fn: Callable[[], Awaitable[Any]]) -> Any:
        return await fn()

    def now_ns(self) -> int:
        return self.clock_ns

    def new_run_id(self) -> str:
        return "custom-1"

    def is_replaying(self) -> bool:
        return False


async def test_runtime_flow_timeout_clamping_and_cancellation() -> None:
    # 1. Stalled flow under LocalBackend cancels cleanly with FlowTimeoutError,
    #    persists FlowStatus.CANCELLED, and emits FlowFinished(CANCELLED)!
    cp = InMemoryCheckpointer()
    events: list[Event] = []

    def _collect(event: Event) -> None:
        events.append(event)

    rt = Runtime(checkpointer=cp, sinks=(_collect,))
    with pytest.raises(FlowTimeoutError):
        await rt.aexecute(_slow_step, args=(5.0,), run_id="ft-1", flow_timeout=0.04)

    rec = await cp.load_run("ft-1")
    assert rec is not None and rec.status is FlowStatus.CANCELLED
    fin = [e for e in events if isinstance(e, FlowFinished)]
    assert fin and fin[-1].status is FlowStatus.CANCELLED

    # 2. Fast flow within flow_timeout succeeds normally.
    assert await rt.aexecute(_add_one, args=(5,), flow_timeout=5.0) == 6

    # 3. Node timeout smaller than flow_timeout stays NodeTimeoutError (not hijacked).
    with pytest.raises(NodeTimeoutError):
        await rt.aexecute(_short_step_timeout, args=(5.0,), flow_timeout=5.0)

    # 4. Deadline middleware clamps timeout_s to flow_remaining and raises
    #    FlowTimeoutError when budget expires before next step or clamped timeout.
    be_exhaust = _CustomClockBackend(step_advance_ns=2_000_000_000)
    rt_custom = Runtime(backend=be_exhaust)
    with pytest.raises(FlowTimeoutError, match="exceeded flow_timeout before step"):
        await rt_custom.aexecute(_add_one >> _double, args=(1,), flow_timeout=0.5)
    assert be_exhaust.seen_timeouts[0] is not None
    assert be_exhaust.seen_timeouts[0] <= 0.5

    @node(name="raise_nt", timeout=10.0)
    def _raise_nt(x: int) -> int:
        return x

    be_clamp = _CustomClockBackend()
    with pytest.raises(FlowTimeoutError, match="exceeded flow_timeout at step"):
        await Runtime(backend=be_clamp).aexecute(_raise_nt, args=(1,), flow_timeout=0.5)
    assert be_clamp.seen_timeouts == [0.5]


async def test_bounded_concurrency_reentry_guard() -> None:
    bounded_rt = Runtime(concurrency=2)
    other_bounded_rt = Runtime(concurrency=2)
    unbounded_rt = Runtime()

    # Re-entering the SAME bounded Runtime from inside an async @node fails.
    @node
    async def _reenter_async(x: int) -> int:
        return int(await bounded_rt.arun(_add_one, x))

    with pytest.raises(WiringError, match="Cannot re-enter a bounded Runtime"):
        await bounded_rt.arun(_reenter_async, 1)

    # Re-entering the SAME bounded Runtime synchronously inside a sync @node raises too!
    @node
    def _reenter_sync(x: int) -> int:
        return int(bounded_rt.run(_add_one, x))

    with pytest.raises(WiringError, match="Cannot re-enter a bounded Runtime"):
        await bounded_rt.arun(_reenter_sync, 1)

    # Re-entering via aresume on the SAME bounded Runtime also raises WiringError!
    rt_box: list[Runtime] = []
    bounded_cp_rt = Runtime(
        checkpointer=InMemoryCheckpointer(),
        concurrency=2,
        resources={"box": rt_box},
    )
    rt_box.append(bounded_cp_rt)
    with pytest.raises(WiringError, match="Cannot re-enter a bounded Runtime"):
        await bounded_cp_rt.aexecute(
            _portable_reenter_resume, args=(1,), run_id="r-main"
        )

    # Returning a dynamic Flow on the SAME bounded Runtime succeeds cleanly!
    @node
    def _dynamic_instead(x: int) -> Flow[int]:
        return _add_one(x) >> _double

    assert await bounded_rt.arun(_dynamic_instead, 3) == 8

    # Calling a DIFFERENT bounded Runtime or an UNBOUNDED Runtime inside a node works!
    @node
    async def _call_other_runtimes(x: int) -> int:
        a = int(await other_bounded_rt.arun(_add_one, x))
        b = int(await unbounded_rt.arun(_double, a))
        return b

    assert await bounded_rt.arun(_call_other_runtimes, 4) == 10
