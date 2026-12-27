"""Tests for spawn cloudpickle, resolve_value, Tier-1 wrapping, HITL, and DAG."""

from __future__ import annotations

import ast
import concurrent.futures
import copy
import multiprocessing
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import anyio
import pytest

from streamlet import (
    ErrorRecord,
    Runtime,
    WiringError,
    current_flow,
    loop,
    node,
    par,
    safe,
)
from streamlet.compiler import CompiledFlow
from streamlet.dsl import ext
from streamlet.exceptions import FlowControlSignal, RetryExhaustedError
from streamlet.ir import EMPTY_MAP, ExtExpr
from streamlet.local import (
    LocalRunner,
    RetryMiddleware,
    TimeoutMiddleware,
    default_middlewares,
)
from streamlet.spi import (
    ExtensionContext,
    FlowContext,
    NextCall,
    NodeCall,
    NodeContext,
    dumps,
    loads,
)
from streamlet.validation import PydanticValidationMiddleware
from tests import _worker_fixtures as wf
from tests.conftest import ItemModel


def test_real_spawn_process_pool_cloudpickle_roundtrip() -> None:
    compiled = wf.build_ref_flow().compile()
    restored = loads(dumps(compiled))
    assert restored.topology_digest == compiled.topology_digest
    assert restored.pipe_modes == compiled.pipe_modes
    assert restored.loop_repeat_modes == compiled.loop_repeat_modes
    assert restored.resolved_refs == compiled.resolved_refs
    assert restored.retained_paths == compiled.retained_paths
    assert restored.ext_kinds == compiled.ext_kinds
    assert restored.tags == compiled.tags
    assert set(restored.node_specs) == set(compiled.node_specs)
    assert Runtime().run(restored, 6) == 24
    assert copy.deepcopy(compiled) == compiled
    assert loads(dumps(wf.double_value)).run(7) == 14
    composite_flow = wf.double_value >> wf.add_numbers(b=3)
    assert loads(dumps(composite_flow)).run(5) == 13
    assert loads(dumps(par(wf.double_value, wf.double_value))).run(4) == (8, 8)

    ext_node = ExtExpr("hitl", "approve", config={"step": 1})
    assert loads(dumps(ext_node)) == ext_node
    fc = FlowContext(
        "r1", "f1", NodeContext("/@x", 2), metadata={"m": 1}, _resources={"k": 9}
    )
    fc2 = loads(dumps(fc))
    assert fc2.run_id == "r1" and fc2.metadata["m"] == 1 and fc2.resource("k") == 9

    # Closures and lambdas serialize cleanly across real spawned workers!
    multiplier = 7

    @node
    def closure_mul(x: int) -> int:
        return x * multiplier

    lam_inc = node(lambda x: x + 1)
    closure_compiled = (closure_mul >> lam_inc).compile()

    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        call1 = NodeCall(
            run_id="r1",
            flow_name="f1",
            step_path="/@double_value",
            spec=wf.double_value.spec,
            args=(21,),
            cancel_event=threading.Event(),
            deadline_mono=time.monotonic() + 10.0,
        )
        assert (
            pool.submit(wf.worker_run_serialized_call, dumps(call1)).result(timeout=20)
            == 42
        )

        call2 = NodeCall(
            run_id="r2",
            flow_name="f2",
            step_path="/@adder",
            spec=wf.add_numbers.spec,
            args=(10, 32),
        )
        assert (
            pool.submit(wf.worker_run_serialized_call, dumps(call2)).result(timeout=20)
            == 42
        )

        call3 = NodeCall(
            run_id="r3",
            flow_name="f3",
            step_path="/@check",
            spec=wf.read_remaining_timeout.spec,
            args=(7,),
            timeout_s=5.0,
        )
        assert pool.submit(wf.worker_run_serialized_call, dumps(call3)).result(
            timeout=20
        ) == (7, True)

        assert (
            pool.submit(wf.worker_run_serialized_compiled, dumps(compiled), 6).result(
                timeout=20
            )
            == 24
        )
        assert (
            pool.submit(
                wf.worker_run_serialized_compiled, dumps(closure_compiled), 5
            ).result(timeout=20)
            == 36
        )

        # RetryExhaustedError preserves cause across real spawned subprocess
        orig = RetryExhaustedError(
            "exhausted",
            attempts=3,
            last_exception=ValueError("root-boom"),
            node_name="n",
        )
        rt_bytes = pool.submit(wf.worker_roundtrip_bytes, dumps(orig)).result(
            timeout=20
        )
        unpickled_err = loads(rt_bytes)
        assert isinstance(unpickled_err.__cause__, ValueError)
        assert ErrorRecord.from_exception(unpickled_err).cause is not None


def test_resolve_value_hook_and_distributed_handle_bridge_middleware() -> None:
    @dataclass(frozen=True)
    class RemoteRef:
        payload: Any

    def is_ref(val: Any) -> bool:
        return isinstance(val, RemoteRef)

    received_on_remote: list[Any] = []

    class RemoteExec:
        tags = frozenset({"remote"})

        async def execute(self, call: NodeCall) -> Any:
            received_on_remote.append(call.args)
            args = tuple(
                a.payload if isinstance(a, RemoteRef) else a for a in call.args
            )
            return RemoteRef(call.spec.fn(*args, **call.kwargs))

    class HandleBridgeMW:
        """Distributed plugin middleware: materialize RemoteRef for local nodes."""

        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            if "remote" not in call.spec.tags:
                args = tuple(
                    a.payload if isinstance(a, RemoteRef) else a for a in call.args
                )
                kwargs = {
                    k: (v.payload if isinstance(v, RemoteRef) else v)
                    for k, v in call.kwargs.items()
                }
                call = replace(call, args=args, kwargs=kwargs)
            return await call_next(call)

    async def resolve_ref(val: Any) -> Any:
        return val.payload if isinstance(val, RemoteRef) else val

    @node(tags="remote")
    def produce(x: int) -> ItemModel:
        return ItemModel(id=f"i-{x}", value=x + 1)

    @node(tags="remote")
    def consume(item: ItemModel) -> int:
        return item.value * 2

    @node
    def local_read(item: ItemModel) -> int:
        assert not isinstance(item, RemoteRef)
        return item.value * 3

    @node(tags="remote")
    def pick_key(x: int) -> str:
        return "hi" if x > 0 else "lo"

    @node
    def on_hi() -> str:
        return "HI"

    @node(tags="remote")
    def make_seq(n: int) -> list[int]:
        return [n, n + 1]

    @node
    def double_item(x: int) -> int:
        return x * 2

    @node(tags="remote")
    def inc_remote(x: int) -> int:
        return x + 1

    rt = Runtime(
        executors=[RemoteExec()],
        resolve_value=resolve_ref,
        middlewares=[
            RetryMiddleware(),
            HandleBridgeMW(),
            PydanticValidationMiddleware(skip_value=is_ref),
            TimeoutMiddleware(),
        ],
    )
    # 1. Homogeneous remote >> remote stays zero-copy
    assert rt.run(produce >> consume, 9) == 20
    assert isinstance(received_on_remote[-1][0], RemoteRef)
    # 2. Heterogeneous remote >> local bridged via HandleBridgeMW
    assert rt.run(produce >> local_read, 9) == 30
    # 3. Boundary resolve_value at Route key, Map sequence, Loop.until, and final return
    assert rt.run(pick_key >> {"hi": on_hi}, 1) == "HI"
    assert rt.run(make_seq >> [double_item, ...], 3) == [6, 8]
    assert rt.run(loop(inc_remote, until=lambda v: v >= 4, max_steps=10), 1) == 4
    assert rt.run(produce, 5) == ItemModel(id="i-5", value=6)

    # 4. M-10: Recursive boundary materialization for terminal par / map / safe
    par_out = rt.run(par(produce, produce), 2)
    assert par_out == (ItemModel(id="i-2", value=3), ItemModel(id="i-2", value=3))
    map_out = rt.run(make_seq >> [produce, ...], 1)
    assert map_out == [ItemModel(id="i-1", value=2), ItemModel(id="i-2", value=3)]
    safe_out = rt.run(safe(produce), 4)
    assert safe_out.ok and safe_out.unwrap() == ItemModel(id="i-4", value=5)


def test_tier1_flow_runner_composition_and_isolation_guards() -> None:
    class CheckpointingRunner:
        """External Tier-1 FlowRunner composing LocalRunner directly."""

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
            return await self._inner.arun(compiled, args, kwargs, **opts)

    @node
    def add_offset(x: int) -> int:
        return x + current_flow().resource("offset")

    wrapped = CheckpointingRunner(LocalRunner(resources={"offset": 100}))
    rt = Runtime(runner=wrapped)
    assert rt.default_executor is None
    assert rt.middlewares == ()
    assert rt.resources == EMPTY_MAP
    assert rt.extensions == EMPTY_MAP
    assert rt.executors == ()
    assert rt.resolve_value is None
    assert rt.concurrency is None
    assert rt.strict_tags is False
    assert rt.run(add_offset, "5") == 105
    assert wrapped.runs == 1

    # Mixing custom FlowRunner with LocalRunner options raises WiringError
    with pytest.raises(WiringError, match="Cannot combine custom FlowRunner"):
        Runtime(runner=wrapped, resources={"offset": 1})
    with pytest.raises(WiringError, match="Cannot override LocalRunner options"):
        rt.with_(resources={"offset": 2})


def test_hitl_control_signals_ext_eval_child_and_digests() -> None:
    seen_ext: dict[str, Any] = {}
    seen_call_digests: list[str] = []

    async def wait_handler(ctx: ExtensionContext) -> Any:
        seen_ext["digest"] = ctx.topology_digest
        seen_ext["deadline"] = ctx.flow_deadline_mono
        raise FlowControlSignal(f"wait:{ctx.expr.name}", step_path=ctx.step_path)

    async def inject_handler(ctx: ExtensionContext) -> Any:
        if "override" in ctx.expr.config:
            return await ctx.eval_child(0, ctx.expr.config["override"])
        return await ctx.eval_child(0)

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

    @node
    def triple(x: int) -> int:
        return x * 3

    wait_a = ext("hitl", "a")

    rt = Runtime(
        extensions={"hitl": wait_handler, "inj": inject_handler},
        middlewares=default_middlewares(outer=[CaptureDigestMW()]),
    )

    compiled = (prep >> safe(wait_a)).compile()
    with pytest.raises(FlowControlSignal, match="wait:a"):
        rt.execute(compiled, args=(1,), flow_timeout=5.0)
    assert seen_ext["digest"] == compiled.topology_digest
    assert seen_ext["deadline"] is not None
    assert seen_call_digests[-1] == compiled.topology_digest

    with pytest.raises(FlowControlSignal, match="wait:a"):
        rt.run((prep >> wait_a) | fb, 1)

    # Entry ExtExpr eval_child(0, pipe_override) & child_pipe="single"
    assert rt.run(ext("inj", "i1", config={"override": 14}, children=[triple])) == 42
    assert rt.run(ext("inj", "i2", children=[triple]), 7) == 21
    assert (
        rt.run(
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

    # ExtExpr(child_pipe="empty") rejects explicit pipe_override
    @node
    def optional_arg(x: int = 5) -> int:
        return x

    with pytest.raises(WiringError, match="child_pipe='empty'"):
        rt.run(
            ext(
                "inj",
                "bad_empty",
                config={"override": 10},
                children=[optional_arg],
                child_pipe="empty",
            )
        )

    # Missing ExtensionHandler raises WiringError
    with pytest.raises(WiringError, match="ExtensionHandler"):
        Runtime().run(ext("missing_kind", "x"))

    # ExtExpr(child_pipe="single") inside Loop(max_steps=3) without pipe_override
    @node
    def seed(x: int) -> int:
        return x

    @node
    def double(x: int) -> int:
        return x * 2

    @node(void=True)
    def void_step() -> None:
        return None

    loop_single_ext = ext("inj", "loop_single", children=[double], child_pipe="single")
    assert rt.run(seed >> loop(loop_single_ext, max_steps=3), 2) == 16

    # ExtExpr(child_pipe="single") without upstream pipe or override raises WiringError
    with pytest.raises(WiringError, match="child_pipe='single'"):
        rt.run(ext("inj", "entry_single", children=[double], child_pipe="single"), 2)
    with pytest.raises(WiringError, match="child_pipe='single'"):
        rt.run(
            void_step
            >> ext("inj", "after_void", children=[double], child_pipe="single")
        )

    # ExtExpr(child_pipe="empty") normal call without override + ExtExpr.out at runtime
    assert (
        rt.run(ext("inj", "ok_empty", children=[optional_arg], child_pipe="empty")) == 5
    )
    e_ref = ext("inj", "ref_ext", children=[double])

    @node
    def pair_with_ref(x: int, ref: int) -> tuple[int, int]:
        return x, ref

    assert rt.run(seed >> e_ref >> double >> pair_with_ref(ref=e_ref.out), 3) == (12, 6)


def test_ext_void_sentinel_isolation_matrix_and_index_bounds() -> None:
    # H-4: eval_child(0) on void child must return None (never _NO_PIPE)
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

    async def chain_two_handler(ctx: ExtensionContext) -> Any:
        first = await ctx.eval_child(0)
        assert first is None
        return await ctx.eval_child(1, first)

    async def override_handler(ctx: ExtensionContext) -> Any:
        if "override" in ctx.expr.config:
            return await ctx.eval_child(0, ctx.expr.config["override"])
        return await ctx.eval_child(0)

    async def loop_override_handler(ctx: ExtensionContext) -> Any:
        base = ctx.pipe if ctx.has_pipe else 10
        return await ctx.eval_child(0, base + 5)

    async def bad_index_handler(ctx: ExtensionContext) -> Any:
        return await ctx.eval_child(ctx.expr.config["idx"])

    rt = Runtime(
        extensions={
            "chain2": chain_two_handler,
            "ovr": override_handler,
            "loop_ovr": loop_override_handler,
            "bad_idx": bad_index_handler,
        }
    )

    # H-4: void child result passed as pipe_override passes None, not parent pipe 99
    e_chain = ext("chain2", "c", children=[void_child, accept_any])
    assert rt.run(seed >> e_chain, 99) is None

    # H-5: child_pipe="inherit" in Loop(max_steps=3) + override keeps repeat_loop_path
    loop_ext = ext("loop_ovr", "l", children=[inc], child_pipe="inherit")
    assert rt.run(loop(loop_ext, max_steps=3)) == 28

    # H-5: child_pipe="inherit" after void rejects pipe_override with WiringError
    with pytest.raises(WiringError, match="child_pipe='single'"):
        rt.run(
            void_producer
            >> ext(
                "ovr",
                "v_ovr",
                config={"override": 123},
                children=[opt_node],
                child_pipe="inherit",
            )
        )

    # H-5: child_pipe="inherit" after Par rejects pipe_override, allows no-override
    assert (
        rt.run(
            par(seed, inc)
            >> ext("ovr", "p_ok", children=[add_two], child_pipe="inherit"),
            3,
        )
        == 7
    )
    with pytest.raises(WiringError, match="child_pipe='single'"):
        rt.run(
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

    # M-9: negative, out-of-bounds, bool, and non-int indices raise IndexError
    for bad_idx in (-1, 1, True, False, "0"):
        with pytest.raises(IndexError):
            rt.run(
                seed
                >> ext(
                    "bad_idx",
                    "bi",
                    config={"idx": bad_idx},
                    children=[inc],
                ),
                1,
            )


async def test_control_signal_penetrates_par_retry_catch_and_safe() -> None:
    @node(retry=3)
    def suspend_node(x: int) -> int:
        raise FlowControlSignal(f"node-suspend:{x}")

    with pytest.raises(FlowControlSignal, match="node-suspend:9"):
        await Runtime().arun(suspend_node, 9)

    raised: list[str] = []
    ready_count = 0
    both_ready = anyio.Event()

    async def _sync_raise(tag: str, exc: BaseException) -> int:
        nonlocal ready_count
        ready_count += 1
        if ready_count == 2:
            both_ready.set()
        await both_ready.wait()
        raised.append(tag)
        raise exc

    @node
    async def wait_sig() -> int:
        return await _sync_raise("sig", FlowControlSignal("w-sig"))

    @node
    async def fail_same_tick() -> int:
        return await _sync_raise("val", ValueError("sibling-boom"))

    @node
    def fallback() -> str:
        return "recovered"

    with pytest.raises(FlowControlSignal, match="w-sig"):
        await Runtime().arun(safe(par(wait_sig, fail_same_tick)))
    assert set(raised) == {"sig", "val"}

    raised.clear()
    ready_count = 0
    both_ready = anyio.Event()
    with pytest.raises(FlowControlSignal, match="w-sig"):
        await Runtime().arun(par(wait_sig, fail_same_tick) | fallback)
    assert set(raised) == {"sig", "val"}


def test_module_dependency_graph_is_strictly_acyclic() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet"
    py_files = sorted(p for p in pkg_dir.rglob("*.py"))
    mod_names = {p.stem if p.stem != "__init__" else "streamlet" for p in py_files}
    expected_layers = {
        "exceptions": 0,
        "ir": 1,
        "compiler": 2,
        "spi": 3,
        "mermaid": 4,
        "validation": 4,
        "local": 5,
        "runtime": 6,
        "dsl": 7,
        "streamlet": 8,
    }
    expected_modules = set(expected_layers)
    assert mod_names == expected_modules

    graph: dict[str, set[str]] = {}
    for py_file in py_files:
        name = "streamlet" if py_file.stem == "__init__" else py_file.stem
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        deps: set[str] = set()
        for node_ast in ast.walk(tree):
            if isinstance(node_ast, ast.Import):
                for alias in node_ast.names:
                    if alias.name == "streamlet":
                        deps.add("streamlet")
                    elif alias.name.startswith("streamlet."):
                        deps.add(alias.name.split(".")[1])
            elif isinstance(node_ast, ast.ImportFrom) and node_ast.module:
                if node_ast.module == "streamlet":
                    for alias in node_ast.names:
                        if alias.name in expected_modules:
                            deps.add(alias.name)
                elif node_ast.module.startswith("streamlet."):
                    deps.add(node_ast.module.split(".")[1])
        graph[name] = deps

    # Enforce strict topological layer hierarchy (zero cycles, zero upward/peer edges)
    for mod, deps in graph.items():
        for dep in deps:
            assert expected_layers[dep] < expected_layers[mod], (
                f"Layer violation: {mod!r} (L{expected_layers[mod]}) "
                f"imports {dep!r} (L{expected_layers[dep]})"
            )
