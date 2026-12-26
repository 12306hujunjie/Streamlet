"""Tests for spawn pickle, ValueHandle/Resolver, Tier 1/2, HITL, and zero-dep core."""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import multiprocessing
import os
import pickle
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from streamlet import ErrorRecord, Runtime, WiringError, current_flow, node, par, safe
from streamlet.compiler import CompiledFlow
from streamlet.context import FlowContext, NodeContext
from streamlet.dsl import ext
from streamlet.exceptions import (
    FlowControlSignal,
    FlowControlSignalGroup,
    RetryExhaustedError,
)
from streamlet.ext.pydantic import PydanticPlugin
from streamlet.ir import ExtExpr
from streamlet.plugins import InterpreterRunner
from streamlet.spi import (
    ExtensionContext,
    FlowFinished,
    FlowStatus,
    NextCall,
    NodeCall,
    NodeFinished,
    NodeStatus,
    RuntimeComponents,
    is_value_handle,
    resolve_callable_ref,
)
from tests import _worker_fixtures as wf
from tests.conftest import ItemModel, RecordingObserver


def test_real_spawn_process_pool_pickle_roundtrip() -> None:
    assert (
        resolve_callable_ref("tests._worker_fixtures", "double_value")
        is wf.double_value.fn
    )
    assert (
        resolve_callable_ref("tests._worker_fixtures", "add_numbers")
        is wf.add_numbers.fn
    )
    assert wf.add_numbers.spec.id == "custom.alias"
    assert wf.add_numbers.spec.callable_ref == ("tests._worker_fixtures", "add_numbers")

    compiled = wf.build_portable_ref_flow().compile(portable=True)
    assert pickle.loads(pickle.dumps(compiled)) == compiled
    assert copy.deepcopy(compiled) == compiled
    assert pickle.loads(pickle.dumps(wf.double_value)) == wf.double_value

    ext_node = ExtExpr("hitl", "approve", config={"step": 1})
    assert pickle.loads(pickle.dumps(ext_node)) == ext_node
    fc = FlowContext(
        "r1", "f1", NodeContext("/@x", 2), metadata={"m": 1}, _resources={"k": 9}
    )
    fc2 = pickle.loads(pickle.dumps(fc))
    assert fc2.run_id == "r1" and fc2.metadata["m"] == 1 and fc2.resource("k") == 9

    async def _noop_emit(_ev: Any) -> None:
        return None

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
            emit=_noop_emit,
        )
        assert (
            pool.submit(wf.worker_run_pickled_call, pickle.dumps(call1)).result(
                timeout=20
            )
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
            pool.submit(wf.worker_run_pickled_call, pickle.dumps(call2)).result(
                timeout=20
            )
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
        assert pool.submit(wf.worker_run_pickled_call, pickle.dumps(call3)).result(
            timeout=20
        ) == (
            7,
            True,
        )

        assert (
            pool.submit(
                wf.worker_run_pickled_compiled, pickle.dumps(compiled), 6
            ).result(timeout=20)
            == 24
        )

        # RetryExhaustedError preserves cause across real spawned subprocess
        orig = RetryExhaustedError(
            "exhausted",
            attempts=3,
            last_exception=ValueError("root-boom"),
            node_name="n",
        )
        rt_bytes = pool.submit(wf.worker_roundtrip_pickle, pickle.dumps(orig)).result(
            timeout=20
        )
        unpickled_err = pickle.loads(rt_bytes)
        assert isinstance(unpickled_err.__cause__, ValueError)
        assert ErrorRecord.from_exception(unpickled_err).cause is not None


def test_zero_copy_value_handle_and_resolver_with_pydantic() -> None:
    @dataclass(frozen=True)
    class RemoteHandle:
        payload: Any
        __streamlet_handle__: bool = True

    assert is_value_handle(RemoteHandle(1)) is True
    assert is_value_handle(1) is False

    received_on_remote: list[Any] = []

    class RemoteExec:
        tags = frozenset({"remote"})

        async def execute(self, call: NodeCall) -> Any:
            received_on_remote.append(call.args)
            args = tuple(
                a.payload if isinstance(a, RemoteHandle) else a for a in call.args
            )
            return RemoteHandle(call.spec.fn(*args, **call.kwargs))

    class HandleResolver:
        async def resolve(self, value: Any) -> Any:
            return value.payload if isinstance(value, RemoteHandle) else value

    @node(tags="remote")
    def produce(x: int) -> ItemModel:
        return ItemModel(id=f"i-{x}", value=x + 1)

    @node(tags="remote")
    def consume(item: ItemModel) -> int:
        return item.value * 2

    @node
    def local_read(item: ItemModel) -> int:
        assert not is_value_handle(item)
        return item.value * 3

    @node
    def local_sum(a: ItemModel, b: ItemModel) -> int:
        return a.value + b.value

    @node
    def make_list(n: int) -> list[int]:
        return [n, n + 1]

    rt = Runtime(
        executors=[RemoteExec()],
        resolver=HandleResolver(),
        plugins=[PydanticPlugin()],
    )
    # Homogeneous remote >> remote stays strictly zero-copy
    assert rt.run(produce >> consume, 9) == 20
    assert isinstance(received_on_remote[-1][0], RemoteHandle)

    # Heterogeneous remote >> local auto-materializes before LocalExecutor & Pydantic
    assert rt.run(produce >> local_read, 9) == 30
    assert rt.run(par(produce, produce) >> local_sum, 4) == 10

    # Final output boundary recursively materializes handles in tuple / list / Result
    par_out = rt.run(par(produce, produce), 3)
    assert all(isinstance(item, ItemModel) for item in par_out)
    assert par_out == (ItemModel(id="i-3", value=4), ItemModel(id="i-3", value=4))

    map_out = rt.run(make_list >> [produce, ...], 5)
    assert map_out == [ItemModel(id="i-5", value=6), ItemModel(id="i-6", value=7)]

    safe_out = rt.run(safe(produce), 7)
    assert safe_out.ok and safe_out.unwrap() == ItemModel(id="i-7", value=8)


def test_tier1_plain_vs_composable_flow_runner() -> None:
    class ComposableRunner:
        def __init__(self, inner: InterpreterRunner | None = None) -> None:
            self._inner = inner
            self.runs = 0

        def with_components(self, components: RuntimeComponents) -> ComposableRunner:
            return ComposableRunner(InterpreterRunner.from_components(components))

        async def arun(
            self,
            compiled: CompiledFlow,
            args: tuple[Any, ...] = (),
            kwargs: Mapping[str, Any] = {},
            **opts: Any,
        ) -> Any:
            assert self._inner is not None
            self.runs += 1
            return await self._inner.arun(compiled, args, kwargs, **opts)

    @node
    def add_offset(x: int) -> int:
        return x + current_flow().resource("offset")

    rt_comp = Runtime(
        runner=ComposableRunner(),
        plugins=[PydanticPlugin()],
        resources={"offset": 100},
    )
    assert rt_comp.components is not None
    assert rt_comp.run(add_offset, "5") == 105
    assert isinstance(rt_comp.runner, ComposableRunner) and rt_comp.runner.runs == 1

    class PlainRunner:
        async def arun(
            self,
            compiled: CompiledFlow,
            args: tuple[Any, ...] = (),
            kwargs: Mapping[str, Any] = {},
            **opts: Any,
        ) -> Any:
            return f"plain:{compiled.topology_digest[:8]}"

    rt_plain = Runtime(runner=PlainRunner())
    assert rt_plain.components is None
    assert rt_plain.default_executor is None
    assert rt_plain.middlewares == () and rt_plain.observers == ()
    assert rt_plain.run(add_offset, 1).startswith("plain:")

    # M-4: Plain FlowRunner cannot silently drop resources or other Tier-2 options
    with pytest.raises(WiringError, match="with_components"):
        Runtime(runner=PlainRunner(), resources={"offset": 1})


def test_hitl_control_signals_ext_eval_child_and_digests(
    recorder: RecordingObserver,
) -> None:
    seen_ext: dict[str, Any] = {}
    seen_call_digests: list[str] = []
    marked: list[str] = []

    async def wait_handler(ctx: ExtensionContext) -> Any:
        seen_ext["digest"] = ctx.topology_digest
        seen_ext["deadline"] = ctx.flow_deadline_mono
        seen_ext["has_emit"] = ctx.emit is not None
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
    def mark(x: int) -> int:
        marked.append(f"m:{x}")
        return x

    @node
    def fb(x: int) -> int:
        return -1

    @node
    def triple(x: int) -> int:
        return x * 3

    @node
    def pass_list(items: list[int]) -> list[int]:
        return items

    wait_a = ext("hitl", "a")
    wait_b = ext("hitl", "b")

    rt = Runtime(
        extensions={"hitl": wait_handler, "inj": inject_handler},
        middlewares=[CaptureDigestMW()],
        observers=[recorder],
    )

    compiled = (prep >> safe(wait_a)).compile()
    with pytest.raises(FlowControlSignal, match="wait:a"):
        rt.execute(compiled, args=(1,), flow_timeout=5.0)
    assert seen_ext["digest"] == compiled.topology_digest
    assert seen_ext["deadline"] is not None and seen_ext["has_emit"] is True
    assert seen_call_digests[-1] == compiled.topology_digest
    fin = [e for e in recorder.events if isinstance(e, FlowFinished)][-1]
    assert fin.status is FlowStatus.SUSPENDED

    with pytest.raises(FlowControlSignal, match="wait:a"):
        rt.run((prep >> wait_a) | fb, 1)

    # Par non-fail-fast for FlowControlSignal
    marked.clear()
    with pytest.raises(FlowControlSignalGroup) as grp_info:
        rt.run(par(wait_a, mark >> wait_b), 2)
    assert marked == ["m:2"]
    assert {s.args[0] for s in grp_info.value.signals} == {"wait:a", "wait:b"}

    # Map non-fail-fast for FlowControlSignal
    marked.clear()

    async def even_wait(ctx: ExtensionContext) -> Any:
        if ctx.pipe % 2 == 0:
            raise FlowControlSignal(f"even:{ctx.pipe}")
        return ctx.pipe

    rt_map = rt.with_(extensions={"even": even_wait})
    with pytest.raises(FlowControlSignalGroup) as map_grp:
        rt_map.run(pass_list >> [mark >> ext("even", "chk"), ...], [1, 2, 3, 4])
    assert sorted(marked) == ["m:1", "m:2", "m:3", "m:4"]
    assert {s.args[0] for s in map_grp.value.signals} == {"even:2", "even:4"}

    # H-3: Entry ExtExpr eval_child(0, pipe_override) & child_pipe="single"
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

    # M-2: ExtExpr(child_pipe="empty") rejects explicit pipe_override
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


async def test_control_signal_node_status_ordering_metadata_and_sibling_error(
    recorder: RecordingObserver,
) -> None:
    # H-4(a): @node raising FlowControlSignal emits Node/Flow SUSPENDED status
    @node
    def suspend_node(x: int) -> int:
        raise FlowControlSignal(f"node-suspend:{x}")

    rt = Runtime(observers=[recorder])
    with pytest.raises(FlowControlSignal, match="node-suspend:9"):
        await rt.arun(suspend_node, 9)
    node_done = [e for e in recorder.events if isinstance(e, NodeFinished)][-1]
    flow_done = [e for e in recorder.events if isinstance(e, FlowFinished)][-1]
    assert node_done.status is NodeStatus.SUSPENDED
    assert flow_done.status is FlowStatus.SUSPENDED

    # H-4(b): Par deterministic branch-index ordering regardless of async timing
    @node
    async def wait_1() -> int:
        await asyncio.sleep(0.03)
        raise FlowControlSignal("w1")

    @node
    async def wait_2() -> int:
        await asyncio.sleep(0.01)
        raise FlowControlSignal("w2")

    @node
    async def wait_3() -> int:
        raise FlowControlSignal("w3")

    with pytest.raises(FlowControlSignalGroup) as ordered_grp:
        await Runtime().arun(par(par(wait_1, wait_2), wait_3))
    assert [sig.args[0] for sig in ordered_grp.value.signals] == ["w1", "w2", "w3"]

    # H-4(c): Nested FlowControlSignalGroup with custom payload/step_path keeps metadata
    @node
    async def custom_group_node() -> int:
        raise FlowControlSignalGroup(
            "custom-grp",
            signals=[FlowControlSignal("inner")],
            step_path="/custom",
            payload={"ticket": 42},
        )

    with pytest.raises(FlowControlSignalGroup) as meta_grp:
        await Runtime().arun(par(custom_group_node, wait_3))
    first_sig = meta_grp.value.signals[0]
    assert isinstance(first_sig, FlowControlSignalGroup)
    assert first_sig.step_path == "/custom" and first_sig.payload == {"ticket": 42}
    assert meta_grp.value.signals[1].args[0] == "w3"

    # H-4(d): Par with signal + sibling Exception prioritizes signal over Catch/Safe
    @node
    async def fail_late() -> int:
        await asyncio.sleep(0.02)
        raise ValueError("sibling-boom")

    @node
    def fallback() -> str:
        return "recovered"

    with pytest.raises(FlowControlSignal, match="w3"):
        await Runtime().arun(safe(par(wait_3, fail_late)))
    with pytest.raises(FlowControlSignal, match="w3"):
        await Runtime().arun(par(wait_3, fail_late) | fallback)


def test_cold_start_zero_third_party_core_isolation() -> None:
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    code = """
import sys
stdlib = set(sys.stdlib_module_names) | set(sys.builtin_module_names)
for mod in (
    "streamlet", "streamlet.exceptions", "streamlet.ir", "streamlet.context",
    "streamlet.compiler", "streamlet.spi", "streamlet.mermaid",
    "streamlet.runner", "streamlet.plugins", "streamlet.runtime", "streamlet.dsl",
):
    __import__(mod)
third_party = [
    name for name, m in sys.modules.items()
    if name.split(".")[0] not in stdlib
    and name.split(".")[0] != "streamlet"
    and not name.startswith("_")
    and any(
        k in (getattr(m, "__file__", "") or "")
        for k in ("site-packages", "dist-packages")
    )
]
assert not third_party, f"Non-stdlib modules loaded: {third_party}"
from streamlet import node
@node
def add1(x: int) -> int:
    return x + 1
assert (add1 >> add1).run(3) == 5
"""
    env = dict(os.environ, PYTHONPATH=repo_src)
    res = subprocess.run(
        [sys.executable, "-S", "-W", "error", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}"
