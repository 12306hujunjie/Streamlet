"""IR contracts, StepPath bijection, Route keys, public exports, and DAG guards."""

from __future__ import annotations

import ast
import copy
import inspect
import pickle
import threading
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum, Flag, IntEnum
from pathlib import Path
from typing import Any

import pytest
from immutables import Map as FrozenMap

import streamlet
import streamlet.ir as ir_mod
import streamlet.local as local_mod
from streamlet import (
    Error,
    ErrorRecord,
    Flow,
    Runtime,
    WiringError,
    current_flow,
    node,
    spi,
)
from streamlet.compiler import compile_flow, to_static_path
from streamlet.dsl import ext
from streamlet.ir import (
    Bind,
    Catch,
    ExtExpr,
    Loop,
    Map,
    Named,
    NodeExpr,
    NodeSpec,
    OutputRef,
    Par,
    Route,
    Safe,
    Seq,
    extract_subflow_expr,
    format_step_path,
    parse_step_path,
    topology_digest,
    walk_expr,
)
from streamlet.mermaid import render_mermaid
from streamlet.spi import ExtensionContext, FlowContext, NodeCall, NodeContext
from tests import _worker_fixtures as wf


def test_public_ir_deep_freezing_tuple_normalization_and_walk() -> None:
    assert repr(Error) == "Error"
    assert pickle.loads(pickle.dumps(Error)) is Error

    raw_meta: dict[str, Any] = {
        "items": [1, 2],
        "nested": {"k": [3]},
        "s": {4},
        "buf": bytearray(b"hi"),
    }
    spec = NodeSpec(
        id="m.test", name="m", fn=wf.double_value.fn, is_async=False, meta=raw_meta
    )
    ext_expr = ExtExpr(kind="k", name="n", config=raw_meta)
    raw_meta["items"].append(99)
    raw_meta["nested"]["k"].append(99)
    raw_meta["s"].add(99)
    assert spec.meta["items"] == (1, 2)
    assert spec.meta["nested"]["k"] == (3,)
    assert spec.meta["s"] == frozenset({4})
    assert spec.meta["buf"] == b"hi"
    assert ext_expr.config["items"] == (1, 2)
    assert hash(spec) == hash(copy.deepcopy(spec))
    assert hash(ext_expr) == hash(copy.deepcopy(ext_expr))

    # Nested mutable mapping inside FrozenMap is frozen recursively
    nested_fm = FrozenMap({"a": FrozenMap({"b": {"c": 1}, "items": [1, 2]})})
    fc = FlowContext("r", "f", NodeContext("/@n"), metadata=nested_fm)
    assert isinstance(fc.metadata["a"]["b"], FrozenMap)
    assert isinstance(fc.metadata["a"]["items"], list)

    # Bind.kwargs keeps caller types & list inputs normalize to immutable tuples
    lock = threading.Lock()
    ne = NodeExpr(spec)
    assert extract_subflow_expr(ne) is ne
    assert extract_subflow_expr(123) is None
    bound = Bind(ne, args=([1, 2],), kwargs={"items": [3, 4], "lock": lock})
    assert isinstance(bound.kwargs, FrozenMap) and isinstance(
        bound.kwargs["items"], list
    )
    assert bound.kwargs["lock"] is lock and isinstance(hash(bound), int)

    par_list = [ne, ne]
    p = Par(branches=par_list)  # type: ignore[arg-type]
    par_list.clear()
    assert isinstance(p.branches, tuple) and len(p.branches) == 2

    route_list = [[1, ne], [2, ne]]
    r = Route(branches=route_list)  # type: ignore[arg-type]
    route_list.clear()
    assert r.branches == ((1, ne), (2, ne))

    ext_list = [ne]
    e = ExtExpr(kind="k", name="n", children=ext_list)  # type: ignore[arg-type]
    ext_list.clear()
    assert len(e.children) == 1

    call = NodeCall("r", "f", "/@m", spec, args=[1, 2])  # type: ignore[arg-type]
    assert call.args == (1, 2) and isinstance(call.args, tuple)

    async def _dummy_eval(index: int, pipe_override: Any = spi.NO_PIPE) -> Any:
        return index

    ext_ctx = ExtensionContext(
        expr=ExtExpr("k", "n"),
        step_path="/x[k:n]",
        run_id="r",
        flow_name="f",
        pipe=None,
        has_pipe=False,
        entry_args=[3, 4],  # type: ignore[arg-type]
        entry_kwargs={},
        metadata={},
        resources={},
        eval_child=_dummy_eval,
    )
    assert ext_ctx.entry_args == (3, 4) and isinstance(ext_ctx.entry_args, tuple)

    full_expr = Seq(
        (
            Named("n", Bind(ne, args=(1,), kwargs={"k": Error})),
            Par((ne, ne)),
            Map(body=ne, concurrency=2),
            Route(branches=((1, ne),), default=ne),
            Catch(primary=ne, handlers=(((ValueError,), ne),), default=ne),
            Safe(ne),
            Loop(body=ne, max_steps=2),
            ExtExpr("k", "e", children=(ne,)),
        )
    )
    assert len(list(walk_expr(full_expr))) >= 15


def test_public_ir_and_spi_construction_boundary_guards() -> None:
    spec = NodeSpec(id="m.ok", name="m", fn=lambda x: x, is_async=False)
    ne = NodeExpr(spec)
    with pytest.raises(WiringError):
        NodeSpec(id=" ", name="a", fn=lambda: 1, is_async=False)
    with pytest.raises(WiringError):
        NodeSpec(id=123, name="a", fn=lambda: 1, is_async=False)  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        NodeSpec(id="a", name=" ", fn=lambda: 1, is_async=False)
    with pytest.raises(WiringError, match="must be callable") as ns_exc:
        NodeSpec(id="bad.fn", name="bad_node", fn=None, is_async=False)  # type: ignore[arg-type]
    assert ns_exc.value.node_name == "bad_node"
    with pytest.raises(TypeError, match="each tag must be a str"):
        NodeSpec(
            id="t1", name="t1", fn=lambda: 1, is_async=False, tags=frozenset({123})
        )  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tag cannot be empty"):
        NodeSpec(id="t2", name="t2", fn=lambda: 1, is_async=False, tags=frozenset({""}))
    with pytest.raises(TypeError):
        NodeSpec(id="t3", name="t3", fn=lambda: 1, is_async=False, tags=b"gpu")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="NodeSpec retry must be RetryPolicy or None"):
        NodeSpec(id="r1", name="r1", fn=lambda: 1, is_async=False, retry=3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="is_async must be a bool"):
        NodeSpec(id="b1", name="b1", fn=lambda: 1, is_async="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="void must be a bool"):
        NodeSpec(id="b2", name="b2", fn=lambda: 1, is_async=False, void="false")  # type: ignore[arg-type]

    for bad_map in ([1, 2], [], 123, "abc"):
        with pytest.raises(TypeError, match="Expected a Mapping"):
            NodeSpec(id="m", name="m", fn=lambda: 1, is_async=False, meta=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            ext("k", "n", config=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            FlowContext("r", "f", NodeContext("/@n"), metadata=bad_map)  # type: ignore[arg-type]

    with pytest.raises(WiringError):
        Seq(steps=())
    with pytest.raises(WiringError):
        Par(branches=())
    with pytest.raises(WiringError):
        Route(branches=(), default=None)
    with pytest.raises(WiringError):
        Catch(primary=ne, handlers=(), default=None)
    with pytest.raises(WiringError):
        Catch(primary=ne, handlers=(((BaseException,), ne),))  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        Loop(body=ne, max_steps=0)
    with pytest.raises(WiringError):
        Loop(body=ne, max_steps=2, until=123)  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        Named(alias=" ", expr=ne)
    with pytest.raises(WiringError):
        Named(alias=123, expr=ne)  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        ExtExpr(kind=" ", name="x")
    with pytest.raises(WiringError):
        ExtExpr(kind=123, name="x")  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        ExtExpr(kind="k", name=" ")
    with pytest.raises(WiringError):
        ExtExpr(kind="k", name="n", pipe_out="bad")  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        ExtExpr(kind="k", name="n", child_pipe="bad")  # type: ignore[arg-type]
    with pytest.raises(WiringError, match=r"wrap with named\('alias', flow\)"):
        OutputRef(Seq((ne, ne)))
    with pytest.raises(WiringError) as comp_exc:
        compile_flow(NodeExpr(NodeSpec("b.int", "int", int, False)))
    assert comp_exc.value.node_name == "int"


def test_step_path_bijection_and_static_path_normalization() -> None:
    assert format_step_path(()) == "/"
    assert parse_step_path("/") == ()

    @node(name="my step/v1 100%")
    def escaped_step() -> str:
        return current_flow().node.path

    @node
    def seed() -> int:
        return 1

    rendered = Runtime().run(seed >> escaped_step)
    assert rendered == "/s1/@my%20step%2Fv1%20100%25"
    parsed = parse_step_path(rendered)
    assert parsed == ("s1", "@my%20step%2Fv1%20100%25")
    assert format_step_path(parsed) == rendered
    assert to_static_path(
        ("m²", "i٣", "c0#²", "c²#1", "c0#bad", "cx#2", "m12", "i3", "c0#2")
    ) == (
        "m²",
        "i٣",
        "c0#²",
        "c²#1",
        "c0#bad",
        "cx#2",
        "m*",
        "i*",
        "c0",
    )
    with pytest.raises(WiringError):
        format_step_path(("bad/seg",))
    with pytest.raises(WiringError):
        format_step_path(["s0"])  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        format_step_path((123,))  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        parse_step_path("no-leading-slash")
    with pytest.raises(WiringError):
        parse_step_path("/a//b")
    with pytest.raises(WiringError):
        parse_step_path(123)  # type: ignore[arg-type]


def test_public_route_nan_guards_and_rich_key_rendering() -> None:
    @dataclass(frozen=True)
    class Box:
        val: Any
        note: str = field(default="x", compare=False)

    @dataclass(frozen=True)
    class TagKey:
        tags: frozenset[str]
        meta: FrozenMap[str, int]

    class Color(Enum):
        RED = "red"

    class Code(IntEnum):
        OK = 200

    class Perm(Flag):
        R = 1
        W = 2

    @node
    def leaf(label: str = "ok") -> str:
        return label

    cyc_nan: list[Any] = [float("nan")]
    cyc_nan.append(cyc_nan)
    for bad_key in (
        float("nan"),
        (1, float("nan")),
        (1, ("deep", (float("nan"),))),
        Decimal("NaN"),
        Decimal("sNaN"),
        (1, Decimal("NaN")),
        complex(float("nan"), 0.0),
        complex(0.0, float("nan")),
        (1, complex(0.0, float("nan"))),
        frozenset({float("nan")}),
        {float("nan")},
        [1, float("nan")],
        FrozenMap({"x": float("nan")}),
        FrozenMap({float("nan"): 1}),
        {"x": [float("nan")]},
        Box(float("nan")),
        cyc_nan,
    ):
        with pytest.raises(WiringError, match="NaN"):
            Route(branches=((bad_key, leaf.expr),))

    # Rich key types render and digest cleanly without 0x addresses or RecursionError
    def sample_fn() -> int:
        return 1

    class Holder:
        def method(self) -> int:
            return 2

    cyc_ok: list[Any] = [1]
    cyc_ok.append(cyc_ok)
    dc_key = TagKey(tags=frozenset({"b", "a"}), meta=FrozenMap({"y": 2, "x": 1}))
    rich_route = Route(
        branches=(
            (Decimal("1.5"), leaf.expr),
            (complex(1.0, 2.0), leaf.expr),
            (float("inf"), leaf.expr),
            (None, leaf.expr),
            (b"\x01\x02", leaf.expr),
            ((), leaf.expr),
            ((1,), leaf.expr),
            ([], leaf.expr),
            (frozenset(), leaf.expr),
            (set(), leaf.expr),
            ({1, 2}, leaf.expr),
            ({"b": 2, "a": 1}, leaf.expr),
            (Color.RED, leaf.expr),
            (Code.OK, leaf.expr),
            (Perm.R | Perm.W, leaf.expr),
            (dc_key, leaf.expr),
            (sample_fn, leaf.expr),
            (Holder().method, leaf.expr),
            (Holder, leaf.expr),
            (cyc_ok, leaf.expr),
        )
    )
    assert topology_digest(rich_route) == topology_digest(rich_route)
    rich_mmd = render_mermaid(rich_route)
    assert "Color.RED" in rich_mmd and "sample_fn" in rich_mmd
    assert "#lt;cycle#gt;" in rich_mmd and "0x" not in rich_mmd
    assert "frozenset()" in rich_mmd and "set()" in rich_mmd
    assert "TagKey(tags=frozenset({'a', 'b'}), meta=Map({'x': 1, 'y': 2}))" in rich_mmd


def test_public_route_compound_bool_int_equality_and_cyclic_dispatch() -> None:
    @dataclass(frozen=True)
    class Box:
        val: Any
        note: str = field(default="x", compare=False)

    @dataclass(frozen=True)
    class OtherBox:
        val: Any

    @node
    def identity(k: Any) -> Any:
        return k

    @node
    def leaf(label: str = "ok") -> str:
        return label

    assert Route(branches=((True, leaf.expr),)) != Route(branches=((1, leaf.expr),))
    assert (Route(branches=((True, leaf.expr),)) == "not-a-route") is False
    assert Route(branches=(((True, "a"), leaf.expr),)) != Route(
        branches=(((1, "a"), leaf.expr),)
    )
    assert Route(branches=((frozenset({True}), leaf.expr),)) != Route(
        branches=((frozenset({1}), leaf.expr),)
    )
    assert Route(branches=((frozenset({1}), leaf.expr),)) != Route(
        branches=((frozenset({1, 2}), leaf.expr),)
    )
    assert Route(branches=((FrozenMap({"a": True}), leaf.expr),)) != Route(
        branches=((FrozenMap({"a": 1}), leaf.expr),)
    )
    assert Route(branches=((FrozenMap({"a": 1}), leaf.expr),)) != Route(
        branches=((FrozenMap({"a": 1, "b": 2}), leaf.expr),)
    )
    assert Route(branches=(([True, 1], leaf.expr),)) != Route(
        branches=(([1, 1], leaf.expr),)
    )
    assert Route(branches=(([True, 1], leaf.expr),)) != Route(
        branches=(((True, 1), leaf.expr),)
    )
    assert Route(branches=((Box(True, note="a"), leaf.expr),)) == Route(
        branches=((Box(True, note="b"), leaf.expr),)
    )
    assert Route(branches=((Box(True), leaf.expr),)) != Route(
        branches=((Box(1), leaf.expr),)
    )
    assert Route(branches=((Box(True), leaf.expr),)) != Route(
        branches=((OtherBox(True), leaf.expr),)
    )

    rt = Runtime()
    r_set_ir = Flow(
        Seq(
            (
                identity.expr,
                Route(
                    branches=(
                        (frozenset({True}), leaf("bool-set").expr),
                        (frozenset({1}), leaf("int-set").expr),
                    )
                ),
            )
        )
    )
    assert rt.run(r_set_ir, frozenset({True})) == "bool-set"
    assert rt.run(r_set_ir, frozenset({1})) == "int-set"
    assert rt.run(r_set_ir, {True}) == "bool-set"

    r_map_ir = Flow(
        Seq(
            (
                identity.expr,
                Route(
                    branches=(
                        (FrozenMap({"a": True}), leaf("bool-map").expr),
                        (FrozenMap({"a": 1}), leaf("int-map").expr),
                    )
                ),
            )
        )
    )
    assert rt.run(r_map_ir, FrozenMap({"a": True})) == "bool-map"
    assert rt.run(r_map_ir, FrozenMap({"a": 1})) == "int-map"
    assert rt.run(r_map_ir, {"a": True}) == "bool-map"


def test_public_route_cyclic_key_dispatch_without_recursion_error() -> None:
    @dataclass
    class MutBox:
        val: Any
        nxt: Any = None

    @node
    def identity(k: Any) -> Any:
        return k

    @node
    def leaf(label: str = "ok") -> str:
        return label

    rt = Runtime()
    # Cyclic list, dict, and dataclass route keys match without RecursionError
    c_true: list[Any] = [True]
    c_true.append(c_true)
    c_true2: list[Any] = [True]
    c_true2.append(c_true2)
    c_one: list[Any] = [1]
    c_one.append(c_one)
    r_cyc_list = Flow(
        Seq(
            (
                identity.expr,
                Route(
                    branches=(
                        (c_true, leaf("cyc-bool").expr),
                        (c_one, leaf("cyc-int").expr),
                    )
                ),
            )
        )
    )
    assert rt.run(r_cyc_list, c_true2) == "cyc-bool"
    assert rt.run(r_cyc_list, c_one) == "cyc-int"

    d_true: dict[str, Any] = {"v": True}
    d_true["self"] = d_true
    d_one: dict[str, Any] = {"v": 1}
    d_one["self"] = d_one
    r_cyc_dict = Flow(
        Seq(
            (
                identity.expr,
                Route(
                    branches=(
                        (d_true, leaf("d-bool").expr),
                        (d_one, leaf("d-int").expr),
                    )
                ),
            )
        )
    )
    assert rt.run(r_cyc_dict, d_true) == "d-bool"
    assert rt.run(r_cyc_dict, d_one) == "d-int"

    m_true = MutBox(val=True)
    m_true.nxt = m_true
    m_one = MutBox(val=1)
    m_one.nxt = m_one
    r_cyc_dc = Flow(
        Seq(
            (
                identity.expr,
                Route(
                    branches=(
                        (m_true, leaf("m-bool").expr),
                        (m_one, leaf("m-int").expr),
                    )
                ),
            )
        )
    )
    assert rt.run(r_cyc_dc, m_true) == "m-bool"
    assert rt.run(r_cyc_dc, m_one) == "m-int"


def test_top_level_exports_exact_19() -> None:
    expected = {
        "Error",
        "ErrorRecord",
        "Flow",
        "Node",
        "OutputValidationError",
        "Result",
        "RetryPolicy",
        "RoutingError",
        "Runtime",
        "StreamletError",
        "WiringError",
        "current_flow",
        "each",
        "loop",
        "named",
        "node",
        "par",
        "route",
        "safe",
    }
    assert len(streamlet.__all__) == 19
    assert set(streamlet.__all__) == expected
    assert streamlet.__all__ == sorted(
        streamlet.__all__, key=lambda s: (s.islower(), s)
    )
    for name in expected:
        assert hasattr(streamlet, name)


def test_public_api_purity_node_call_helpers_and_flow_guard() -> None:
    expected_ir_all = {
        "EMPTY_MAP",
        "Bind",
        "Catch",
        "Error",
        "ErrorSentinel",
        "Expr",
        "ExtExpr",
        "Loop",
        "Map",
        "Named",
        "NodeExpr",
        "NodeSpec",
        "OutputRef",
        "Par",
        "RetryPolicy",
        "Route",
        "Safe",
        "Seq",
        "StepPath",
        "default_flow_name",
        "extract_subflow_expr",
        "format_step_path",
        "freeze_mapping",
        "iter_children_with_segments",
        "parse_step_path",
        "topology_digest",
        "walk_expr",
    }
    assert set(ir_mod.__all__) == expected_ir_all
    assert len(ir_mod.__all__) == 27

    expected_local_all = {
        "LocalExecutor",
        "LocalRunner",
        "LoggingMiddleware",
        "RetryMiddleware",
        "TimeoutMiddleware",
        "default_middlewares",
    }
    assert set(local_mod.__all__) == expected_local_all
    assert not hasattr(local_mod, "toggle_validation_middleware")

    assert "ChildEvaluator" in spi.__all__
    assert "_seen" not in inspect.signature(ErrorRecord.from_exception).parameters
    expected_rt_kw = [
        "concurrency",
        "resources",
        "validate",
        "middlewares",
        "executors",
        "default_executor",
        "strict_tags",
        "extensions",
    ]
    assert list(inspect.signature(Runtime.__init__).parameters)[2:] == expected_rt_kw
    assert list(inspect.signature(Runtime.with_).parameters)[2:] == expected_rt_kw

    with pytest.raises(WiringError, match="Flow expects an IR Expr"):
        Flow("bad")  # type: ignore[arg-type]

    @node
    def identity(x: int) -> int:
        return x

    plain_call = NodeCall("r", "f", "/@id", identity.spec, args=(1,))
    assert plain_call.remaining_timeout() is None
    assert plain_call.is_cancelled() is False

    ev = threading.Event()
    timed_call = NodeCall(
        "r", "f", "/@id", identity.spec, args=(1,), timeout_s=3.5, cancel_event=ev
    )
    assert timed_call.remaining_timeout() == 3.5
    assert timed_call.is_cancelled() is False
    ev.set()
    assert timed_call.is_cancelled() is True


def test_architecture_invariants_dag_layers_and_runtime_hygiene() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet"
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert py_files
    mod_names = {"streamlet" if p.stem == "__init__" else p.stem for p in py_files}

    graph: dict[str, set[str]] = {}
    for py_file in py_files:
        mod = "streamlet" if py_file.stem == "__init__" else py_file.stem
        tree = ast.parse(py_file.read_text(encoding="utf-8"))

        # 1. Zero top-level asyncio imports in src/streamlet/
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    assert alias.name != "asyncio" and not alias.name.startswith(
                        "asyncio."
                    ), f"Forbidden top-level asyncio import in {py_file}"
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                assert stmt.module != "asyncio" and not stmt.module.startswith(
                    "asyncio."
                ), f"Forbidden top-level asyncio import in {py_file}"

        # 2. Zero direct instantiation of get_cancelled_exc_class()(...) in src/
        deps: set[str] = set()
        for ast_node in ast.walk(tree):
            if (
                isinstance(ast_node, ast.Call)
                and isinstance(ast_node.func, ast.Call)
                and isinstance(ast_node.func.func, ast.Attribute)
                and ast_node.func.func.attr == "get_cancelled_exc_class"
            ):
                raise AssertionError(
                    f"Forbidden get_cancelled_exc_class() instantiation in {py_file}"
                )
            if isinstance(ast_node, ast.Import):
                for alias in ast_node.names:
                    if alias.name == "streamlet":
                        deps.add("streamlet")
                    elif alias.name.startswith("streamlet."):
                        deps.add(alias.name.split(".")[1])
            elif isinstance(ast_node, ast.ImportFrom) and ast_node.module:
                if ast_node.module == "streamlet":
                    for alias in ast_node.names:
                        if alias.name in mod_names:
                            deps.add(alias.name)
                elif ast_node.module.startswith("streamlet."):
                    deps.add(ast_node.module.split(".")[1])
        graph[mod] = deps

    # 3. Strict acyclic module dependency graph (including TYPE_CHECKING imports)
    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node_mod: str, trail: list[str]) -> None:
        visiting.add(node_mod)
        for dep in sorted(graph.get(node_mod, ())):
            if dep in visiting:
                cycle = " -> ".join([*trail, dep])
                raise AssertionError(f"Module import cycle detected: {cycle}")
            if dep not in visited:
                _dfs(dep, [*trail, dep])
        visiting.remove(node_mod)
        visited.add(node_mod)

    for mod in sorted(graph):
        if mod not in visited:
            _dfs(mod, [mod])

    # 4. Layer boundary invariants: lower modules never depend on public facades
    facades = {"dsl", "runtime", "streamlet"}
    assert graph.get("exceptions", set()) == set(), (
        f"exceptions must not depend on internal modules: {graph.get('exceptions')}"
    )
    assert graph.get("_route_key", set()) == set(), (
        f"_route_key must not depend on internal modules: {graph.get('_route_key')}"
    )
    assert graph.get("_primitives", set()) <= {"exceptions"}, (
        f"_primitives may only depend on exceptions: {graph.get('_primitives')}"
    )
    assert "local" not in graph.get("_middlewares", set()), (
        f"_middlewares must not depend on local: {graph.get('_middlewares')}"
    )
    assert not (graph.get("runtime", set()) & {"dsl", "streamlet"})
    assert "streamlet" not in graph.get("dsl", set())
    for mod, deps in graph.items():
        if mod not in facades:
            illegal = deps & facades
            assert not illegal, (
                f"Lower module {mod!r} must not depend on high-level facade {illegal}"
            )
