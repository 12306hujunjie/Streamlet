"""Tests for spawn cloudpickle, custom Executors, Tier-1 wrapping, HITL, and DAG."""

from __future__ import annotations

import ast
import concurrent.futures
import copy
import multiprocessing
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio
import pytest

from streamlet import (
    ErrorRecord,
    Flow,
    Runtime,
    WiringError,
    current_flow,
    loop,
    named,
    node,
    par,
    safe,
)
from streamlet.compiler import CompiledFlow, to_static_path
from streamlet.dsl import ext
from streamlet.exceptions import FlowControlSignal, RetryExhaustedError
from streamlet.ir import EMPTY_MAP, ExtExpr, format_step_path, parse_step_path
from streamlet.local import (
    LocalRunner,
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


def test_custom_executor_tag_routing_and_middleware_composition() -> None:
    dispatched: list[str] = []

    class ProcessPoolTagExecutor:
        def __init__(
            self,
            tags: set[str],
            label: str,
            pool: concurrent.futures.ProcessPoolExecutor,
        ) -> None:
            self._tags = frozenset(tags)
            self._label = label
            self._pool = pool

        @property
        def tags(self) -> frozenset[str]:
            return self._tags

        async def execute(self, call: NodeCall) -> Any:
            dispatched.append(f"{self._label}:{call.spec.name}")
            payload = dumps(call)
            fut = self._pool.submit(wf.worker_run_serialized_call, payload)
            return await anyio.to_thread.run_sync(lambda: fut.result(timeout=20))

    seen_paths: list[str] = []

    class AuditMiddleware:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            seen_paths.append(call.step_path)
            return await call_next(call)

    @node(tags="worker")
    def build_item(x: int) -> ItemModel:
        return ItemModel(id=f"i-{x}", value=x + 1)

    @node(tags={"worker", "heavy"})
    def scale_item(item: ItemModel) -> int:
        return item.value * 2

    @node
    def local_finish(total: int) -> int:
        return total + 3

    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        basic_exec = ProcessPoolTagExecutor({"worker"}, "basic", pool)
        heavy_exec = ProcessPoolTagExecutor({"worker", "heavy"}, "heavy", pool)
        # Non-serializable local resources (threading.Lock) are stripped in NodeCall
        rt = Runtime(
            executors=[basic_exec, heavy_exec],
            middlewares=default_middlewares(outer=[AuditMiddleware()]),
            resources={"local_lock": threading.Lock()},
            strict_tags=True,
        )
        assert rt.run(build_item >> scale_item >> local_finish, 9) == 23
        assert dispatched == ["basic:build_item", "heavy:scale_item"]
        assert seen_paths == ["/s0/@build_item", "/s1/@scale_item", "/s2/@local_finish"]

        # Direct NodeCall dumps/loads strips resources back to EMPTY_MAP
        call_with_lock = NodeCall(
            run_id="r-lock",
            flow_name="f-lock",
            step_path="/@double_value",
            spec=wf.double_value.spec,
            args=(21,),
            resources={"lock": threading.Lock()},
        )
        restored_call = loads(dumps(call_with_lock))
        assert restored_call.resources == EMPTY_MAP


def test_tier1_flow_runner_composition_and_isolation_guards() -> None:
    seen_wrapper_opts: list[tuple[str | None, str | None]] = []
    seen_node_ctx: list[tuple[str, str]] = []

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
            seen_wrapper_opts.append((opts.get("run_id"), opts.get("flow_name")))
            return await self._inner.arun(compiled, args, kwargs, **opts)

    @node
    def add_offset(x: int) -> int:
        ctx = current_flow()
        seen_node_ctx.append((ctx.run_id, ctx.name))
        return x + ctx.resource("offset")

    @node
    def inc(x: int) -> int:
        ctx = current_flow()
        seen_node_ctx.append((ctx.run_id, ctx.name))
        return x + 1

    wrapped = CheckpointingRunner(LocalRunner(resources={"offset": 100}, concurrency=2))
    rt = Runtime(runner=wrapped)
    assert rt.default_executor is None
    assert rt.middlewares == ()
    assert rt.resources == EMPTY_MAP
    assert rt.extensions == EMPTY_MAP
    assert rt.executors == ()
    assert rt.concurrency is None
    assert rt.strict_tags is False
    assert rt.run(add_offset, "5") == 105
    assert wrapped.runs == 1

    # Early materialized run_id & flow_name match NodeCall/FlowContext exactly
    wrap_run_id, wrap_flow_name = seen_wrapper_opts[-1]
    assert isinstance(wrap_run_id, str) and len(wrap_run_id) > 0
    assert wrap_flow_name == "add_offset"
    assert seen_node_ctx[-1] == (wrap_run_id, wrap_flow_name)

    # Named and composite flows also materialize consistent default flow_name
    assert rt.run(named("custom_alias", add_offset), 1) == 101
    assert seen_wrapper_opts[-1][1] == "custom_alias"
    assert seen_node_ctx[-1] == seen_wrapper_opts[-1]

    assert rt.run(add_offset >> inc, 1) == 102
    assert seen_wrapper_opts[-1][1] == "flow"
    assert seen_node_ctx[-1] == seen_wrapper_opts[-1]

    # Direct LocalRunner.arun still materializes fallback run_id & flow_name
    direct_runner = LocalRunner(resources={"offset": 10})
    assert anyio.run(direct_runner.arun, add_offset.compile(), (5,)) == 15
    assert len(seen_node_ctx[-1][0]) > 0 and seen_node_ctx[-1][1] == "add_offset"

    # Bounded re-entry guard works even when LocalRunner is wrapped by custom FlowRunner
    @node
    def sync_reenter(x: int) -> int:
        return rt.run(add_offset, x)

    @node
    async def async_reenter(x: int) -> int:
        return await rt.arun(add_offset, x)

    with pytest.raises(WiringError, match="Cannot re-enter bounded Runtime"):
        rt.run(sync_reenter, 1)
    with pytest.raises(WiringError, match="Cannot re-enter bounded Runtime"):
        anyio.run(rt.arun, async_reenter, 1)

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


def test_dynamic_subflow_digest_continuity_and_ext_multi_eval_and_active_error() -> (
    None
):
    recorded: list[tuple[str, str]] = []

    class RecordCallMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            recorded.append((call.step_path, call.topology_digest))
            return await call_next(call)

    @node
    def leaf(x: int) -> int:
        return x * 2

    @node
    def prefix_a(x: int) -> int:
        return x + 1

    @node
    def prefix_b(x: int) -> int:
        return x + 10

    @node
    def plan(x: int) -> Flow[int]:
        return leaf(x)

    sub_static_digest = leaf(0).compile().topology_digest
    flow_a = (prefix_a >> plan).compile()
    flow_b = (prefix_b >> plan).compile()
    rt_sub = Runtime(middlewares=default_middlewares(outer=[RecordCallMW()]))

    assert rt_sub.run(flow_a, 3) == 8
    run_a_records = list(recorded)
    recorded.clear()
    assert rt_sub.run(flow_a, 3) == 8
    run_a_repeat = list(recorded)
    recorded.clear()
    assert rt_sub.run(flow_b, 3) == 26
    run_b_records = list(recorded)

    # Factory node keeps parent digest; subflow leaf gets deterministic derived digest
    assert run_a_records == run_a_repeat
    assert run_a_records[1] == ("/s1/@plan", flow_a.topology_digest)
    assert run_a_records[2][0] == "/s1/@plan/$sub/@leaf"
    sub_digest_a = run_a_records[2][1]
    sub_digest_b = run_b_records[2][1]
    assert sub_digest_a != flow_a.topology_digest
    assert sub_digest_a != sub_static_digest
    assert sub_digest_a != sub_digest_b
    assert leaf(0).compile().topology_digest == sub_static_digest

    # ExtExpr repeated eval_child(0) gets distinct paths & supports .out refs
    ext_paths: list[str] = []

    class RecordPathMW:
        async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
            ext_paths.append(call.step_path)
            return await call_next(call)

    async def poll_handler(ctx: ExtensionContext) -> Any:
        val = ctx.pipe
        for _ in range(3):
            val = await ctx.eval_child(0, val)
        return val

    seen_errors: list[ErrorRecord | None] = []

    async def inspect_err_handler(ctx: ExtensionContext) -> Any:
        seen_errors.append(ctx.active_error)
        return ctx.active_error.type_name if ctx.active_error is not None else "none"

    @node
    def outer_seed(x: int) -> int:
        return x

    @node
    def inner_step(x: int) -> int:
        return x + 1

    @node
    def combine_refs(cur: int, inner_ref: int, outer_ref: int) -> int:
        return cur + inner_ref + outer_ref

    @node
    def boom(x: int) -> int:
        raise ValueError(f"bad:{x}")

    rt_ext = Runtime(
        extensions={"poll": poll_handler, "err_ext": inspect_err_handler},
        middlewares=default_middlewares(outer=[RecordPathMW()]),
    )
    child_flow = inner_step >> combine_refs(
        inner_ref=inner_step.out, outer_ref=outer_seed.out
    )
    poll_flow = outer_seed >> ext("poll", "retry3", children=[child_flow])
    # x=1: iter1: (1+1)+2+1=5; iter2: (5+1)+6+1=13; iter3: (13+1)+14+1=29
    assert rt_ext.run(poll_flow, 1) == 29
    assert ext_paths == [
        "/s0/@outer_seed",
        "/s1/x[poll:retry3]/c0/s0/@inner_step",
        "/s1/x[poll:retry3]/c0/s1/@combine_refs",
        "/s1/x[poll:retry3]/c0#2/s0/@inner_step",
        "/s1/x[poll:retry3]/c0#2/s1/@combine_refs",
        "/s1/x[poll:retry3]/c0#3/s0/@inner_step",
        "/s1/x[poll:retry3]/c0#3/s1/@combine_refs",
    ]
    for path in ext_paths:
        parsed = parse_step_path(path)
        assert format_step_path(parsed) == path
    assert to_static_path(
        parse_step_path("/s1/x[poll:retry3]/c0#2/s0/@inner_step")
    ) == (
        "s1",
        "x[poll:retry3]",
        "c0",
        "s0",
        "@inner_step",
    )
    assert to_static_path(("c0#bad", "cx#2")) == ("c0#bad", "cx#2")

    # ExtensionContext.active_error is None outside Catch and ErrorRecord inside Catch
    assert rt_ext.run(ext("err_ext", "outside")) == "none"
    assert seen_errors[-1] is None
    catch_res = rt_ext.run(boom | {ValueError: ext("err_ext", "inside")}, 7)
    assert catch_res == "builtins.ValueError"
    assert seen_errors[-1] is not None and seen_errors[-1].matches(ValueError)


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


@dataclass
class _DomainQuery:
    expr: Any
    label: str = "q"


def test_extract_subflow_expr_no_duck_typing_hijack() -> None:
    from streamlet.exceptions import OutputValidationError
    from streamlet.ir import extract_subflow_expr
    from streamlet.mermaid import render_mermaid

    @node
    def leaf(x: int) -> int:
        return x + 1

    compiled = leaf.compile()
    query = _DomainQuery(expr=leaf.expr)
    assert extract_subflow_expr(compiled) is None
    assert extract_subflow_expr(query) is None
    assert extract_subflow_expr(leaf) is leaf.expr

    @node
    def return_compiled() -> CompiledFlow:
        return compiled

    @node
    def return_query() -> _DomainQuery:
        return query

    @node
    def return_query_bad_type() -> int:
        return query  # type: ignore[return-value]

    rt = Runtime()
    assert rt.run(return_compiled) is compiled
    assert rt.run(return_query) is query
    with pytest.raises(OutputValidationError):
        rt.run(return_query_bad_type)

    with pytest.raises(WiringError, match="Expected Flow/CompiledFlow/Expr"):
        rt.run(query)  # type: ignore[arg-type]
    with pytest.raises(WiringError, match="Expected Flow/CompiledFlow/Expr"):
        render_mermaid(query)


async def test_ext_entry_inherit_kwargs_no_pipe_and_context_helpers() -> None:
    import streamlet
    from streamlet import spi
    from streamlet.exceptions import FlowTimeoutError

    # A-14: spi.NO_PIPE public export (NOT in top-level streamlet.__all__)
    assert "NO_PIPE" in spi.__all__
    assert "NO_PIPE" not in streamlet.__all__
    assert repr(spi.NO_PIPE) == "NO_PIPE"

    @node
    def scaled(x: int, *, factor: int = 1) -> int:
        return x * factor

    async def override_handler(ctx: ExtensionContext) -> Any:
        if "override" in ctx.expr.config:
            return await ctx.eval_child(0, ctx.expr.config["override"])
        return await ctx.eval_child(0, spi.NO_PIPE)

    rt = Runtime(extensions={"ovr": override_handler})
    # A-10: entry ExtExpr(child_pipe='inherit') forwards entry_kwargs with pipe_override
    e_ovr = ext("ovr", "e1", config={"override": 7}, children=[scaled])
    assert await rt.arun(e_ovr, 999, factor=6) == 42
    # Passing spi.NO_PIPE explicitly behaves identically to omitting pipe_override
    e_no = ext("ovr", "e2", children=[scaled])
    assert await rt.arun(e_no, 5, factor=3) == 15

    # A-18(5): ExtensionContext.remaining_timeout() and is_cancelled()
    observed: dict[str, Any] = {}

    async def inspect_timeout_handler(ctx: ExtensionContext) -> Any:
        observed["rem"] = ctx.remaining_timeout()
        observed["cancelled"] = ctx.is_cancelled()
        return "ok"

    rt_obs = Runtime(extensions={"obs": inspect_timeout_handler})
    assert await rt_obs.arun(ext("obs", "unbounded")) == "ok"
    assert observed == {"rem": None, "cancelled": False}

    assert await rt_obs.aexecute(ext("obs", "bounded"), flow_timeout=5.0) == "ok"
    assert observed["rem"] is not None and 0.0 < observed["rem"] <= 5.0
    assert observed["cancelled"] is False

    # ExtensionContext.is_cancelled() turns True on flow_timeout
    ext_cancel_seen: list[bool] = []

    async def slow_ext_handler(ctx: ExtensionContext) -> Any:
        try:
            await anyio.sleep(5.0)
        except anyio.get_cancelled_exc_class():
            ext_cancel_seen.append(ctx.is_cancelled())
            raise
        return "never"

    rt_slow = Runtime(extensions={"slow": slow_ext_handler})
    with pytest.raises(FlowTimeoutError):
        await rt_slow.aexecute(ext("slow", "s"), flow_timeout=0.03)
    assert ext_cancel_seen == [True]

    # Third-party ExtensionHandler cancelling nested ExtExpr via anyio.CancelScope
    # or anyio.create_task_group() makes inner ctx.is_cancelled() return True
    inner_cancelled: list[bool] = []
    captured_ctx: list[ExtensionContext] = []

    async def outer_cancel_handler(ctx: ExtensionContext) -> Any:
        with anyio.CancelScope() as scope:
            scope.cancel()
            return await ctx.eval_child(0)
        return "cancelled-outer"

    async def inner_probe_handler(ctx: ExtensionContext) -> Any:
        captured_ctx.append(ctx)
        inner_cancelled.append(ctx.is_cancelled())
        return "inner"

    rt_nested = Runtime(
        extensions={
            "outer_cancel": outer_cancel_handler,
            "inner_probe": inner_probe_handler,
        }
    )
    nested_flow = ext("outer_cancel", "o", children=[ext("inner_probe", "i")])
    assert await rt_nested.arun(nested_flow) == "inner"
    assert inner_cancelled == [True]

    # Also works via task_group.cancel_scope cancellation
    tg_cancelled: list[bool] = []

    async def tg_cancel_handler(ctx: ExtensionContext) -> Any:
        async with anyio.create_task_group() as tg:
            tg.cancel_scope.cancel()
            await ctx.eval_child(0)
        return "tg-done"

    async def tg_inner_handler(ctx: ExtensionContext) -> Any:
        tg_cancelled.append(ctx.is_cancelled())
        return "tg-inner"

    rt_tg = Runtime(
        extensions={"tg_outer": tg_cancel_handler, "tg_inner": tg_inner_handler}
    )
    assert await rt_tg.arun(ext("tg_outer", "o", children=[ext("tg_inner", "i")])) == (
        "tg-done"
    )
    assert tg_cancelled == [True]

    # Captured ctx from cancelled handler stays True even in a worker thread
    import asyncio
    import sys

    from anyio.lowlevel import checkpoint

    sync_ctx_result: list[bool] = []

    def _check_cancelled_outside_loop() -> None:
        sync_ctx_result.append(captured_ctx[0].is_cancelled())

    await anyio.to_thread.run_sync(_check_cancelled_outside_loop)
    assert sync_ctx_result == [True]

    # Uncancelled handler ctx returns False during worker-thread call & post-return
    uncancelled_ctx: list[ExtensionContext] = []
    worker_during: list[bool] = []

    async def uncancelled_handler(ctx: ExtensionContext) -> Any:
        uncancelled_ctx.append(ctx)
        worker_during.append(await anyio.to_thread.run_sync(ctx.is_cancelled))
        return "ok"

    rt_unc = Runtime(extensions={"unc": uncancelled_handler})
    assert await rt_unc.arun(ext("unc", "u")) == "ok"
    assert worker_during == [False]
    assert await anyio.to_thread.run_sync(uncancelled_ctx[0].is_cancelled) is False

    # ExtensionContext.is_cancelled() stays True across CancelScope(shield=True)
    # under anyio.move_on_after, third-party Race CancelScope, and asyncio cancellation
    ext_shield_states: list[tuple[bool, bool]] = []

    async def shield_ext_handler(ctx: ExtensionContext) -> Any:
        try:
            await anyio.sleep(5.0)
        except anyio.get_cancelled_exc_class():
            before_shield = ctx.is_cancelled()
            with anyio.CancelScope(shield=True):
                await checkpoint()
                in_shield = ctx.is_cancelled()
            ext_shield_states.append((before_shield, in_shield))
            raise
        return "never"

    rt_shield = Runtime(extensions={"sh": shield_ext_handler})
    with anyio.move_on_after(0.02):
        await rt_shield.arun(ext("sh", "m"))
    assert ext_shield_states == [(True, True)]

    if sys.version_info >= (3, 11):
        ext_shield_states.clear()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(rt_shield.arun(ext("sh", "w")), timeout=0.02)
        assert ext_shield_states == [(True, True)]

        ext_shield_states.clear()
        task = asyncio.create_task(rt_shield.arun(ext("sh", "t")))
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ext_shield_states == [(True, True)]
