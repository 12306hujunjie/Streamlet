"""SPI completeness tests using zero-copy and event-sourced reference adapters."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any

import pytest
from _spi_stub_adapters import (
    ReplaySafeHeaderMiddleware,
    ReplayStubBackend,
    SpyEventSink,
    UnsafeAuditMiddleware,
    ZeroCopyStubBackend,
)

from streamlet.ast import (
    Bind,
    Expr,
    Loop,
    Map,
    NodeExpr,
    NodeSpec,
    OutputRef,
    Par,
    Route,
    Seq,
    Wait,
)
from streamlet.checkpointer import InMemoryCheckpointer
from streamlet.evaluator import Evaluator
from streamlet.exceptions import WiringError
from streamlet.spi import (
    EventSink,
    ExecutionBackend,
    FlowFinished,
    FlowStarted,
    Middleware,
    NodeFinished,
    NodeQueued,
    NodeStarted,
)

ADAPTERS_PATH = Path(__file__).resolve().with_name("_spi_stub_adapters.py")


# ---------------------------------------------------------------------------
# Module-level portable callables (required by cross_process=True portability)
# ---------------------------------------------------------------------------


def _add_one(x: int) -> int:
    return x + 1


def _double(x: int) -> int:
    return x * 2


def _add_pair(a: int, b: int) -> int:
    return a + b


def _choose_route(x: int) -> str:
    return "fast" if x > 10 else "slow"


def _fast_result(origin: int) -> str:
    return f"fast:{origin}"


def _slow_result(origin: int) -> str:
    return f"slow:{origin}"


def _make_items(n: int) -> list[int]:
    return list(range(1, n + 1))


def _reached_four(val: int) -> bool:
    return val >= 4


def _finish_subflow() -> str:
    return "from-dynamic-subflow"


def _make_spec(
    fn: Any,
    *,
    name: str | None = None,
    spawns: tuple[Expr, ...] = (),
) -> NodeSpec:
    resolved_name = name or fn.__name__.lstrip("_")
    return NodeSpec(
        id=f"{fn.__module__}.{fn.__qualname__}",
        name=resolved_name,
        fn=fn,
        is_async=False,
        spawns=spawns,
    )


_CHILD_SUBFLOW_NODE = NodeExpr(_make_spec(_finish_subflow, name="finish_subflow"))


def _spawn_dynamic(flag: str) -> Expr:
    assert flag == "go"
    return _CHILD_SUBFLOW_NODE


async def _async_format(decision: str) -> str:
    return f"approved:{decision}"


def _make_async_spec(fn: Any, *, name: str) -> NodeSpec:
    return NodeSpec(
        id=f"{fn.__module__}.{fn.__qualname__}",
        name=name,
        fn=fn,
        is_async=True,
    )


# ---------------------------------------------------------------------------
# 1. Strict SPI-only import proof for reference adapters
# ---------------------------------------------------------------------------


def test_spi_stub_adapters_import_only_stdlib_and_streamlet_spi() -> None:
    """AST scan proves external adapters need zero private streamlet imports."""
    tree = ast.parse(
        ADAPTERS_PATH.read_text(encoding="utf-8"),
        filename=str(ADAPTERS_PATH),
    )

    imported_streamlet: set[str] = set()
    imported_external: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root == "streamlet":
                    imported_streamlet.add(alias.name)
                else:
                    imported_external.add(root)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports are forbidden in stub adapters"
            assert node.module is not None
            root = node.module.split(".", 1)[0]
            if root == "streamlet":
                imported_streamlet.add(node.module)
            else:
                imported_external.add(root)

    assert imported_streamlet == {"streamlet.spi"}, (
        f"Stub adapters must import ONLY streamlet.spi, found: {imported_streamlet}"
    )
    non_stdlib = imported_external - sys.stdlib_module_names
    assert not non_stdlib, f"Unexpected non-stdlib imports in adapters: {non_stdlib}"


def test_stub_adapters_satisfy_spi_protocols() -> None:
    zc = ZeroCopyStubBackend()
    replay = ReplayStubBackend()
    safe_mw = ReplaySafeHeaderMiddleware("x-trace", "abc")
    unsafe_mw = UnsafeAuditMiddleware()
    sink = SpyEventSink()

    assert isinstance(zc, ExecutionBackend)
    assert isinstance(replay, ExecutionBackend)
    assert isinstance(safe_mw, Middleware)
    assert isinstance(unsafe_mw, Middleware)
    assert isinstance(sink, EventSink)


# ---------------------------------------------------------------------------
# 2. ZeroCopyStubBackend (Ray-style lazy handle propagation)
# ---------------------------------------------------------------------------


async def test_zero_copy_never_resolves_between_ordinary_seq_steps() -> None:
    backend = ZeroCopyStubBackend()
    n1 = NodeExpr(_make_spec(_add_one, name="step1"))
    n2 = NodeExpr(_make_spec(_double, name="step2"))
    n3 = NodeExpr(_make_spec(_add_pair, name="step3"))
    flow = Seq((n1, n2, Bind(n3, kwargs={"b": OutputRef(n1)})))

    result = await Evaluator(backend).aexecute(flow, args=(4,))

    assert result == 15  # n1=5, n2=10, n3=10+5=15
    assert backend.executed_steps == ["/s0/@step1", "/s1/@step2", "/s2/@step3"]
    assert [ref.producer_path for ref in backend.resolved_refs] == ["/s2/@step3"]


async def test_zero_copy_resolves_only_at_route_and_final_result() -> None:
    backend = ZeroCopyStubBackend()
    n_start = NodeExpr(_make_spec(_add_one, name="start"))
    n_pick = NodeExpr(_make_spec(_choose_route, name="pick"))
    n_fast = NodeExpr(_make_spec(_fast_result, name="fast"))
    n_slow = NodeExpr(_make_spec(_slow_result, name="slow"))
    flow = Seq(
        (
            n_start,
            n_pick,
            Route(
                branches=(
                    ("fast", Bind(n_fast, kwargs={"origin": OutputRef(n_start)})),
                ),
                default=Bind(n_slow, kwargs={"origin": OutputRef(n_start)}),
            ),
        )
    )

    result = await Evaluator(backend).aexecute(flow, args=(20,))

    assert result == "fast:21"
    assert [ref.producer_path for ref in backend.resolved_refs] == [
        "/s1/@pick",
        "/s2/r0/@fast",
    ]


async def test_zero_copy_resolves_at_map_sequence_and_final_list() -> None:
    backend = ZeroCopyStubBackend()
    n_items = NodeExpr(_make_spec(_make_items, name="make_items"))
    n_double = NodeExpr(_make_spec(_double, name="double"))
    flow = Seq((n_items, Map(n_double)))

    result = await Evaluator(backend).aexecute(flow, args=(3,))

    assert result == [2, 4, 6]
    assert [ref.producer_path for ref in backend.resolved_refs] == [
        "/s0/@make_items",
        "/s1/m0/@double",
        "/s1/m1/@double",
        "/s1/m2/@double",
    ]


async def test_zero_copy_loop_resolves_only_when_until_present() -> None:
    # Fixed loop without until: intermediate iterations stay remote handles.
    fixed_backend = ZeroCopyStubBackend()
    n_inc = NodeExpr(_make_spec(_add_one, name="inc"))
    fixed_flow = Loop(n_inc, max_steps=3)

    fixed_result = await Evaluator(fixed_backend).aexecute(fixed_flow, args=(0,))

    assert fixed_result == 3
    assert [ref.producer_path for ref in fixed_backend.resolved_refs] == ["/i2/@inc"]

    # Predicate loop with until: every iteration resolves for predicate check.
    until_backend = ZeroCopyStubBackend()
    until_flow = Loop(n_inc, max_steps=6, until=_reached_four)

    until_result = await Evaluator(until_backend).aexecute(until_flow, args=(1,))

    assert until_result == 4
    assert [ref.producer_path for ref in until_backend.resolved_refs] == [
        "/i0/@inc",
        "/i1/@inc",
        "/i2/@inc",
    ]


async def test_zero_copy_resolves_dynamic_subflow_outcome() -> None:
    backend = ZeroCopyStubBackend()
    spawner = NodeExpr(
        _make_spec(_spawn_dynamic, name="spawner", spawns=(_CHILD_SUBFLOW_NODE,))
    )

    result = await Evaluator(backend).aexecute(spawner, args=("go",))

    assert result == "from-dynamic-subflow"
    assert [ref.producer_path for ref in backend.resolved_refs] == [
        "/@spawner",
        "/@spawner/$sub/@finish_subflow",
    ]


async def test_zero_copy_materializes_every_step_when_checkpointer_attached() -> None:
    backend = ZeroCopyStubBackend()
    cp = InMemoryCheckpointer()
    n1 = NodeExpr(_make_spec(_add_one, name="step1"))
    n2 = NodeExpr(_make_spec(_double, name="step2"))
    flow = Seq((n1, n2))

    result = await Evaluator(backend, checkpointer=cp).aexecute(
        flow,
        args=(3,),
        run_id="zc-cp-1",
    )

    assert result == 8
    assert [ref.producer_path for ref in backend.resolved_refs] == [
        "/s0/@step1",
        "/s1/@step2",
    ]
    steps = await cp.load_steps("zc-cp-1")
    assert steps["/s0/@step1"].payload == 4
    assert steps["/s1/@step2"].payload == 8
    assert steps["/$flow_result"].payload == 8


async def test_zero_copy_enforces_portability_for_cross_process() -> None:
    def _local_fn(x: int) -> int:
        return x + 1

    backend = ZeroCopyStubBackend()
    local_node = NodeExpr(
        NodeSpec(
            id="tests.local_fn",
            name="local_fn",
            fn=_local_fn,
            is_async=False,
        )
    )

    with pytest.raises(WiringError, match="local callable"):
        await Evaluator(backend).aexecute(local_node, args=(1,))
    assert backend.executed_steps == []


# ---------------------------------------------------------------------------
# 3. ReplayStubBackend (Temporal/DBOS event-sourced replay)
# ---------------------------------------------------------------------------


async def test_replay_backend_rejects_checkpointer_and_unsafe_middleware() -> None:
    backend = ReplayStubBackend()
    node = NodeExpr(_make_spec(_add_one, name="step"))

    with pytest.raises(WiringError, match="mutually exclusive"):
        await Evaluator(backend, checkpointer=InMemoryCheckpointer()).aexecute(
            node,
            args=(1,),
        )

    with pytest.raises(WiringError, match="replay_safe=False"):
        await Evaluator(backend, middlewares=(UnsafeAuditMiddleware(),)).aexecute(
            node,
            args=(1,),
        )


async def test_replay_backend_full_run_and_muted_event_sink_on_replay() -> None:
    n1 = NodeExpr(_make_spec(_add_one, name="step1"))
    n2 = NodeExpr(_make_spec(_double, name="step2"))
    w = Wait(key="approval")
    n3 = NodeExpr(_make_async_spec(_async_format, name="fmt"))
    flow = Seq((n1, n2, w, n3))

    # Run 1 (live): emits full lifecycle events, blocks inline on wait_signal,
    # and runs replay_safe middleware.
    live_backend = ReplayStubBackend(signals={"approval": "yes"})
    live_mw = ReplaySafeHeaderMiddleware("traceparent", "00-abc-123-01")
    live_sink = SpyEventSink()

    live_result = await Evaluator(
        live_backend,
        middlewares=(live_mw,),
        sinks=(live_sink,),
    ).aexecute(flow, args=(2,))

    assert live_result == "approved:yes"
    assert live_backend.live_executed_steps == [
        "/s0/@step1",
        "/s1/@step2",
        "/s3/@fmt",
    ]
    assert live_backend.observed_headers["/s0/@step1"]["traceparent"] == "00-abc-123-01"
    assert live_mw.seen_paths == ["/s0/@step1", "/s1/@step2", "/s3/@fmt"]
    assert any(isinstance(ev, FlowStarted) for ev in live_sink.events)
    assert any(isinstance(ev, NodeQueued) for ev in live_sink.events)
    assert any(isinstance(ev, NodeStarted) for ev in live_sink.events)
    assert any(isinstance(ev, NodeFinished) for ev in live_sink.events)
    assert any(isinstance(ev, FlowFinished) for ev in live_sink.events)

    # Run 2 (partial replay of prefix /s0 and /s1, live execution for /s2 and /s3):
    # Replayed steps do NOT invoke callables or emit events; once replay frontier
    # finishes, live steps execute and emit events normally.
    prefix_history = {
        "/s0/@step1": live_backend.recorded_history["/s0/@step1"],
        "/s1/@step2": live_backend.recorded_history["/s1/@step2"],
    }
    partial_backend = ReplayStubBackend(
        replay_history=prefix_history,
        signals={"approval": "replayed-ok"},
    )
    partial_sink = SpyEventSink()

    partial_result = await Evaluator(
        partial_backend,
        middlewares=(ReplaySafeHeaderMiddleware("traceparent", "00-abc-123-01"),),
        sinks=(partial_sink,),
    ).aexecute(flow, args=(2,))

    assert partial_result == "approved:replayed-ok"
    assert partial_backend.replayed_steps == ["/s0/@step1", "/s1/@step2"]
    assert partial_backend.live_executed_steps == ["/s3/@fmt"]
    # Prefix events were muted while is_replaying() was True.
    emitted_paths = {ev.step_path for ev in partial_sink.events}
    assert "/s0/@step1" not in emitted_paths
    assert "/s1/@step2" not in emitted_paths
    # Post-replay live events were emitted.
    assert "/s2/wait[approval]" in emitted_paths
    assert "/s3/@fmt" in emitted_paths
    assert any(isinstance(ev, FlowFinished) for ev in partial_sink.events)

    # Run 3 (full replay): zero live executions and zero events allocated/delivered.
    full_replay_backend = ReplayStubBackend(
        replay_history=live_backend.recorded_history,
    )
    full_sink = SpyEventSink()
    full_result = await Evaluator(
        full_replay_backend,
        sinks=(full_sink,),
    ).aexecute(flow, args=(2,))

    assert full_result == "approved:yes"
    assert full_replay_backend.live_executed_steps == []
    assert full_replay_backend.replayed_steps == [
        "/s0/@step1",
        "/s1/@step2",
        "/s2/wait[approval]",
        "/s3/@fmt",
    ]
    assert full_sink.events == []
    assert full_replay_backend.clock_reads == 1  # only started_at_ns; zero event clocks


async def test_zero_copy_parallel_passes_handles_and_resolves_only_at_exit() -> None:
    backend = ZeroCopyStubBackend()
    n1 = NodeExpr(_make_spec(_add_one, name="left"))
    n2 = NodeExpr(_make_spec(_double, name="right"))
    n3 = NodeExpr(_make_spec(_add_pair, name="combine"))
    flow = Seq((Par((n1, n2)), n3))

    result = await Evaluator(backend).aexecute(flow, args=(5,))

    assert result == 16  # (5+1) + (5*2) = 16
    assert [ref.producer_path for ref in backend.resolved_refs] == ["/s1/@combine"]
