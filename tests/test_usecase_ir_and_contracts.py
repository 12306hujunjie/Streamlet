"""Node contracts, exports, 20-file DAG, purity, and 8-thread cold-import stress."""

from __future__ import annotations

import ast
import copy
import inspect
import os
import random
import subprocess
import sys
from enum import Enum, Flag, IntEnum
from graphlib import TopologicalSorter
from pathlib import Path
from typing import Any

import pytest
from immutables import Map as FrozenMap

import streamlet
import streamlet.context as context_mod
import streamlet.events as events_mod
import streamlet.exceptions as exceptions_mod
import streamlet.executors as executors_mod
import streamlet.flow as flow_mod
import streamlet.nodes as nodes_mod
import streamlet.plugins as plugins_mod
import streamlet.runtime as runtime_mod
import streamlet.spec as spec_mod
import streamlet.storage as storage_mod
from streamlet import (
    Flow,
    FlowDefinitionError,
    Node,
    RoutingError,
    RunState,
    Runtime,
    current_context,
    node,
)
from streamlet.context import FlowContext, NodeCall
from streamlet.nodes import Each, Loop, Parallel, Route, Sequence
from streamlet.spec import NodeSpec
from streamlet.storage import MemoryStore
from tests import _worker_fixtures as wf


def test_public_nodes_freezing_and_container_preservation() -> None:
    raw_meta: dict[str, Any] = {
        "items": [1, 2],
        "nested": {"k": [3]},
        "s": {4},
        "buf": bytearray(b"hi"),
    }
    spec = NodeSpec(
        name="m",
        fn=wf.double_value.fn,
        is_async=False,
        metadata=raw_meta,
        fallback=wf.default_fallback_zero,
    )
    assert isinstance(spec.metadata, FrozenMap)
    assert isinstance(spec.metadata["nested"], FrozenMap)
    assert isinstance(spec.metadata["items"], list)
    assert isinstance(spec.metadata["s"], set)
    assert isinstance(spec.metadata["buf"], bytearray)
    assert spec.fallback is wf.default_fallback_zero
    assert hash(spec) == hash(copy.deepcopy(spec))

    # Already-frozen FrozenMap short-circuits in O(1) identity
    state = RunState(MemoryStore(), "r")
    fc = FlowContext("r", "f", state, metadata=spec.metadata)
    assert fc.metadata is spec.metadata

    leaf: Node[Any, Any] = Node(spec)
    assert isinstance(leaf, Flow)
    assert leaf.spec.fallback is wf.default_fallback_zero
    renamed = leaf.with_options(name="m_renamed")
    assert renamed.name == "m_renamed" and renamed.fn is leaf.fn
    cleared = leaf.with_fallback(None)
    assert cleared.spec.fallback is None

    par_list = [leaf, leaf]
    par_node = Parallel(branches=par_list)  # type: ignore[arg-type]
    par_list.clear()
    assert isinstance(par_node.branches, tuple) and len(par_node.branches) == 2

    route_list = [[1, leaf], [2, leaf]]
    route_node = Route(branches=route_list)  # type: ignore[arg-type]
    route_list.clear()
    assert route_node.branches == ((1, leaf), (2, leaf))

    seq = Sequence(
        (
            renamed,
            Parallel((leaf, leaf)),
            Each(body=leaf, concurrency=2),
            Route(branches=((1, leaf),), default=leaf),
            Loop(body=leaf, max_steps=2),
        )
    )
    assert len(seq.nodes) == 5


def test_public_nodes_and_plugins_construction_boundary_guards() -> None:
    spec = NodeSpec(name="m", fn=lambda x: x, is_async=False)
    leaf: Node[Any, Any] = Node(spec)
    with pytest.raises(FlowDefinitionError):
        NodeSpec(name=" ", fn=lambda: 1, is_async=False)
    with pytest.raises(FlowDefinitionError):
        NodeSpec(name=123, fn=lambda: 1, is_async=False)  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError, match="must be callable") as ns_exc:
        NodeSpec(name="bad_node", fn=None, is_async=False)  # type: ignore[arg-type]
    assert ns_exc.value.node_name == "bad_node"
    with pytest.raises(TypeError, match="each tag must be a str"):
        NodeSpec(name="t1", fn=lambda: 1, is_async=False, tags=frozenset({123}))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty strings"):
        NodeSpec(name="t2", fn=lambda: 1, is_async=False, tags=frozenset({""}))
    with pytest.raises(TypeError):
        NodeSpec(name="t3", fn=lambda: 1, is_async=False, tags=b"gpu")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="NodeSpec retry must be RetryPolicy or None"):
        NodeSpec(name="r1", fn=lambda: 1, is_async=False, retry=3)  # type: ignore[arg-type]

    for bad_map in ([1, 2], [], 123, "abc"):
        with pytest.raises(TypeError, match="Expected a Mapping"):
            NodeSpec(name="m", fn=lambda: 1, is_async=False, metadata=bad_map)  # type: ignore[arg-type]

    with pytest.raises(FlowDefinitionError):
        Sequence(nodes=())
    with pytest.raises(FlowDefinitionError):
        Parallel(branches=())
    with pytest.raises(FlowDefinitionError):
        Each(body=123)  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        Route(branches=(), default=None)
    with pytest.raises(FlowDefinitionError):
        Route(default=123)  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        Loop(body=123, max_steps=1)  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        Loop(body=leaf, max_steps=0)
    with pytest.raises(FlowDefinitionError):
        Loop(body=leaf, max_steps=2, until=123)  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError, match="non-empty string"):
        leaf.with_options(name="   ")
    with pytest.raises(FlowDefinitionError, match="not a Flow"):
        leaf.with_fallback(leaf)  # type: ignore[call-overload]
    with pytest.raises(FlowDefinitionError) as spec_exc:
        NodeSpec("int", int, False)
    assert spec_exc.value.node_name == "int"


def test_node_path_formatting_and_escaping() -> None:
    @node(name="my node/v1 100%")
    def escaped_node() -> str:
        return current_context().node_path

    @node
    def seed() -> int:
        return 1

    assert Runtime().run(seed >> escaped_node) == "/s1/@my%20node%2Fv1%20100%25"
    assert Runtime().run(escaped_node) == "/@my%20node%2Fv1%20100%25"


def test_public_route_scalar_keys_validation_and_dispatch() -> None:
    class Color(Enum):
        RED = "red"
        BLUE = "blue"

    class Code(IntEnum):
        OK = 200

    class Perm(Flag):
        R = 1
        W = 2

    def _emit_label(label: str) -> Node[[], str]:
        @node(name=f"emit_{label}")
        def _leaf() -> str:
            return label

        return _leaf

    @node
    def identity(k: Any) -> Any:
        return k

    leaf_ok = _emit_label("ok")
    for bad_key in (
        None,
        1.5,
        float("nan"),
        [1, 2],
        {"a": 1},
        (1, 2),
        frozenset({"a"}),
        object(),
    ):
        with pytest.raises(FlowDefinitionError, match="str, int, bool or Enum"):
            Route(branches=((bad_key, leaf_ok),))  # type: ignore[arg-type]

    with pytest.raises(FlowDefinitionError, match="Duplicate route key"):
        Route(branches=(("dup", _emit_label("a")), ("dup", _emit_label("b"))))

    rich_route = Route(
        branches=(
            ("vip", _emit_label("vip")),
            (42, _emit_label("num")),
            (False, _emit_label("no")),
            (Color.RED, _emit_label("red")),
            (Code.OK, _emit_label("ok200")),
            (Perm.R | Perm.W, _emit_label("rw")),
        ),
        default=_emit_label("fallback"),
    )
    assert "Color.RED" in repr(rich_route)

    rt = Runtime()
    flow = identity >> rich_route
    assert rt.run(flow, "vip") == "vip"
    assert rt.run(flow, 42) == "num"
    assert rt.run(flow, False) == "no"
    assert rt.run(flow, 0) == "fallback"  # int 0 does NOT match bool False
    assert rt.run(flow, Color.RED) == "red"
    assert rt.run(flow, Code.OK) == "ok200"
    assert rt.run(flow, 200) == "ok200"  # IntEnum == int preserved
    assert rt.run(flow, Perm.R | Perm.W) == "rw"
    assert rt.run(flow, "other") == "fallback"
    assert rt.run(flow, {"unhashable": 1}) == "fallback"

    strict_route: Route[str] = Route(branches=(("only", leaf_ok),))
    with pytest.raises(RoutingError, match="Color.BLUE"):
        rt.run(identity >> strict_route, Color.BLUE)


def test_top_level_exports_exact_17() -> None:
    expected = [
        "node",
        "Node",
        "Flow",
        "Runtime",
        "RetryPolicy",
        "ErrorRecord",
        "parallel",
        "each",
        "route",
        "loop",
        "current_context",
        "RunState",
        "StreamletError",
        "FlowDefinitionError",
        "InputValidationError",
        "OutputValidationError",
        "RoutingError",
    ]
    assert len(streamlet.__all__) == 17
    assert streamlet.__all__ == expected
    assert "importlib" not in dir(streamlet)
    for name in expected:
        assert hasattr(streamlet, name)
        assert name in dir(streamlet)
    missing_root = "nonexistent_symbol_xyz"
    with pytest.raises(AttributeError):
        getattr(streamlet, missing_root)
    for removed in (
        "Result",
        "Ok",
        "Err",
        "LoopExhaustedError",
        "dumps",
        "loads",
        "MemoryEventBus",
    ):
        assert not hasattr(streamlet, removed)
    assert not hasattr(Flow, "compile")
    assert not hasattr(Flow, "run_with")
    assert not hasattr(Flow, "arun_with")
    assert "__or__" not in Flow.__dict__
    assert "__call__" not in Flow.__dict__
    assert "__mul__" not in Flow.__dict__


def test_public_api_purity_exact_all_counts() -> None:
    expected_by_mod: dict[Any, list[str]] = {
        exceptions_mod: [
            "ErrorRecord",
            "FlowDefinitionError",
            "InputValidationError",
            "LoopExhaustedError",
            "NodeTimeoutError",
            "OutputValidationError",
            "RetryExhaustedError",
            "RoutingError",
            "StreamletError",
        ],
        spec_mod: ["NodeSpec", "RetryPolicy", "resolve_node_ref"],
        storage_mod: ["MemoryStore", "StateStore"],
        context_mod: ["FlowContext", "NodeCall", "RunState", "current_context"],
        events_mod: [
            "EventKind",
            "EventSink",
            "FlowEvent",
            "NodeState",
            "RunSnapshot",
            "RunTracker",
        ],
        nodes_mod: [
            "Each",
            "Flow",
            "Loop",
            "Node",
            "Parallel",
            "Route",
            "RouteKey",
            "Sequence",
        ],
        executors_mod: ["LocalExecutor", "NodeExecutor", "run_node_callable"],
        plugins_mod: ["CheckpointMiddleware", "Middleware", "NextCall"],
        runtime_mod: ["Runtime", "current_runtime"],
        flow_mod: ["each", "loop", "node", "parallel", "route"],
    }
    all_symbols: list[str] = []
    for mod, expected in expected_by_mod.items():
        assert sorted(mod.__all__) == sorted(expected), (
            f"{mod.__name__}.__all__ mismatch"
        )
        for name in expected:
            assert hasattr(mod, name)
        all_symbols.extend(expected)
    # Every symbol has exactly one home module; 45 unique public exports total
    assert len(all_symbols) == 45
    assert len(set(all_symbols)) == 45
    assert "importlib" not in dir(nodes_mod)
    missing_node = "no_such_node"
    with pytest.raises(AttributeError):
        getattr(nodes_mod, missing_node)


def test_runtime_signature_node_slots_and_node_call_fields() -> None:
    expected_kw = [
        "concurrency",
        "validate",
        "middlewares",
        "executors",
        "default_executor",
        "strict_tags",
        "store",
        "events",
    ]
    assert list(inspect.signature(Runtime.__init__).parameters)[1:] == expected_kw
    assert not hasattr(Runtime, "from_runner")

    with pytest.raises(TypeError):
        Flow()  # type: ignore[abstract]

    @node(metadata={"tier": "fast"})
    def identity(x: int) -> int:
        return x

    assert identity.spec.metadata == FrozenMap({"tier": "fast"})
    assert not hasattr(identity, "__dict__")
    assert not hasattr(identity >> identity, "__dict__")
    assert not hasattr(Runtime(), "__dict__")

    field_names = [f.name for f in inspect.signature(NodeCall).parameters.values()]
    assert field_names == [
        "run_id",
        "flow_name",
        "node_path",
        "spec",
        "state",
        "args",
        "kwargs",
        "attempt",
        "last_error",
        "metadata",
    ]
    assert not any(n.startswith("_") for n in field_names)
    public_methods = [
        m for m in vars(NodeCall) if not m.startswith("__") and m not in field_names
    ]
    assert public_methods == []


def _dotted_module_name(pkg_dir: Path, py_file: Path) -> str:
    rel = py_file.relative_to(pkg_dir)
    parts = rel.parts[:-1] if rel.name == "__init__.py" else (*rel.parts[:-1], rel.stem)
    return ".".join(("streamlet", *parts))


def _assert_no_dunder_all(mod: str, tree: ast.Module) -> None:
    for stmt in tree.body:
        targets = (
            stmt.targets
            if isinstance(stmt, ast.Assign)
            else ([stmt.target] if isinstance(stmt, ast.AnnAssign) else [])
        )
        for target in targets:
            assert not (isinstance(target, ast.Name) and target.id == "__all__"), (
                f"Module {mod} must not define __all__"
            )


def _extract_import_targets(
    node_ast: ast.Import | ast.ImportFrom, actual_mods: set[str]
) -> tuple[set[str], set[tuple[str, str]]]:
    deps: set[str] = set()
    private_imports: set[tuple[str, str]] = set()
    if isinstance(node_ast, ast.Import):
        for item in node_ast.names:
            if item.name in actual_mods:
                deps.add(item.name)
        return deps, private_imports
    base = node_ast.module or ""
    assert node_ast.level == 0, f"Relative import forbidden: {ast.unparse(node_ast)}"
    if base == "streamlet":
        for item in node_ast.names:
            assert f"streamlet.{item.name}" not in actual_mods, (
                f"Forbidden 'from streamlet import {item.name}'; use full module path"
            )
    if base.startswith("streamlet."):
        is_private_mod = any(part.startswith("_") for part in base.split(".")[1:])
        for item in node_ast.names:
            cand = f"{base}.{item.name}"
            if cand in actual_mods:
                deps.add(cand)
            elif base in actual_mods:
                deps.add(base)
                if item.name.startswith("_") and not is_private_mod:
                    private_imports.add((base, item.name))
    return deps, private_imports


def _inspect_module_purity(py_file: Path, mod: str) -> ast.Module:
    forbidden_imports = ("asyncio", "pydantic_core", "typing_extensions", "cloudpickle")
    forbidden_tokens = ("<locals>", "__tracebackhide__")
    raw_text = py_file.read_text(encoding="utf-8")
    for banned_comment in ("# noqa", "# nosec", "# type: ignore", "print("):
        assert banned_comment not in raw_text, (
            f"Forbidden directive {banned_comment!r} in {py_file}"
        )
    tree = ast.parse(raw_text)
    if any(part.startswith("_") for part in mod.split(".")[1:]):
        _assert_no_dunder_all(mod, tree)
    for ast_node in ast.walk(tree):
        if isinstance(ast_node, ast.Import):
            for item in ast_node.names:
                for banned in forbidden_imports:
                    assert item.name != banned and not item.name.startswith(
                        f"{banned}."
                    ), f"Forbidden {banned} import in {py_file}"
        elif isinstance(ast_node, ast.ImportFrom):
            target_mod = ast_node.module or ""
            for banned in forbidden_imports:
                assert target_mod != banned and not target_mod.startswith(
                    f"{banned}."
                ), f"Forbidden {banned} import in {py_file}"
        elif isinstance(ast_node, ast.Constant) and isinstance(ast_node.value, str):
            for token in forbidden_tokens:
                assert token not in ast_node.value, (
                    f"Forbidden token {token!r} in {py_file}"
                )
    return tree


def test_nodes_package_purity_and_zero_protocols() -> None:
    nodes_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet" / "nodes"
    node_files = sorted(nodes_dir.glob("*.py"))
    assert len(node_files) == 7
    for py_file in node_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        if py_file.name != "__init__.py":
            _assert_no_dunder_all(f"streamlet.nodes.{py_file.stem}", tree)
        for ast_node in ast.walk(tree):
            if isinstance(ast_node, ast.ClassDef):
                for base in ast_node.bases:
                    base_name = (
                        base.id
                        if isinstance(base, ast.Name)
                        else (base.attr if isinstance(base, ast.Attribute) else "")
                    )
                    assert base_name != "Protocol", (
                        f"Protocol class {ast_node.name!r} forbidden in {py_file.name}"
                    )
            elif isinstance(ast_node, ast.ImportFrom):
                for item in ast_node.names:
                    assert item.name != "Protocol", (
                        f"Protocol import forbidden in {py_file.name}"
                    )


def test_architecture_20_file_dag_import_rules_and_friend_whitelist() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet"
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert len(py_files) == 20
    assert (pkg_dir / "py.typed").is_file()
    actual_mods = {_dotted_module_name(pkg_dir, p) for p in py_files}

    graph: dict[str, set[str]] = {}
    lazy_edges: set[tuple[str, str]] = set()
    type_checking_mods: list[str] = []
    friend_privates: set[tuple[str, str]] = set()

    for py_file in py_files:
        mod = _dotted_module_name(pkg_dir, py_file)
        tree = _inspect_module_purity(py_file, mod)
        top_deps: set[str] = set()
        for stmt in tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                deps, priv = _extract_import_targets(stmt, actual_mods)
                top_deps |= deps
                friend_privates |= priv
            elif isinstance(stmt, ast.If) and "TYPE_CHECKING" in ast.unparse(stmt.test):
                type_checking_mods.append(mod)
                for sub in ast.walk(stmt):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        deps, priv = _extract_import_targets(sub, actual_mods)
                        top_deps |= deps
                        friend_privates |= priv
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(fn):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        deps, priv = _extract_import_targets(sub, actual_mods)
                        lazy_edges.update((mod, d) for d in deps)
                        friend_privates |= priv
        top_deps.discard(mod)
        graph[mod] = top_deps

    # Module-level DAG (including TYPE_CHECKING facade edges) has 0 cycles
    order = list(TopologicalSorter(graph).static_order())
    assert len(order) == 20
    # Only whitelisted function-level imports: nodes.{base,node} -> runtime
    assert lazy_edges == {
        ("streamlet.nodes.base", "streamlet.runtime"),
        ("streamlet.nodes.node", "streamlet.runtime"),
    }
    # TYPE_CHECKING blocks only in the two lazy PEP 562 facades
    assert sorted(type_checking_mods) == ["streamlet", "streamlet.nodes"]
    # Package-internal friend private symbols strictly locked to 2
    assert friend_privates == {
        ("streamlet.context", "_run_with_context"),
        ("streamlet.context", "_control_scope"),
    }


def test_all_20_modules_cold_import_cleanly() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet"
    mods = sorted(_dotted_module_name(pkg_dir, p) for p in pkg_dir.rglob("*.py"))
    assert len(mods) == 20
    cold_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for mod in mods:
        proc = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-c", f"import {mod}"],
            capture_output=True,
            text=True,
            env=cold_env,
            check=False,
        )
        assert proc.returncode == 0, f"Cold import failed for {mod}: {proc.stderr}"


def test_concurrent_8_thread_cold_import_stress_20_subprocesses() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet"
    mods = sorted(_dotted_module_name(pkg_dir, p) for p in pkg_dir.rglob("*.py"))
    stress_code = (
        "import importlib, random, sys, threading\n"
        "mods = sys.argv[1].split(',')\n"
        "random.seed(int(sys.argv[2]))\n"
        "barrier = threading.Barrier(8)\n"
        "errors = []\n"
        "def worker(i):\n"
        "    try:\n"
        "        barrier.wait()\n"
        "        importlib.import_module(random.choice(mods))\n"
        "        from streamlet import node\n"
        "        @node(name=f'n{i}')\n"
        "        def double(x: int) -> int:\n"
        "            return x * 2\n"
        "        assert double.run(i) == i * 2\n"
        "        assert (double >> double).run(i) == i * 4\n"
        "    except BaseException as exc:\n"
        "        errors.append(f'{type(exc).__name__}: {exc}')\n"
        "threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]\n"
        "[t.start() for t in threads]\n"
        "[t.join(30) for t in threads]\n"
        "alive = sum(t.is_alive() for t in threads)\n"
        "assert not errors and not alive, f'errors={errors} alive={alive}'\n"
    )
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for seed in range(20):
        shuffled = mods[:]
        random.Random(seed).shuffle(shuffled)
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-W",
                "error",
                "-c",
                stress_code,
                ",".join(shuffled),
                str(seed),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, (
            f"8-thread cold import failed on seed={seed}: {proc.stderr}"
        )


def test_suite_hygiene_imports_monkeypatch_and_compact_tests() -> None:
    tests_dir = Path(__file__).resolve().parents[1] / "tests"
    for py_file in sorted(tests_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for ast_node in ast.walk(tree):
            if isinstance(ast_node, ast.Import):
                for item in ast_node.names:
                    assert not item.name.startswith("streamlet._"), (
                        f"Private import {item.name!r} in {py_file.name}"
                    )
            elif isinstance(ast_node, ast.ImportFrom) and ast_node.module:
                assert not ast_node.module.startswith("streamlet._"), (
                    f"Private import from {ast_node.module!r} in {py_file.name}"
                )
            elif (
                isinstance(ast_node, ast.Call)
                and isinstance(ast_node.func, ast.Attribute)
                and ast_node.func.attr == "setattr"
                and ast_node.args
                and isinstance(ast_node.args[0], ast.Constant)
                and isinstance(ast_node.args[0].value, str)
                and ast_node.args[0].value.startswith("streamlet.")
            ):
                raise AssertionError(
                    f"Internal monkeypatch {ast_node.args[0].value!r} in {py_file.name}"
                )
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                stmt.name.startswith("test_")
            ):
                length = (stmt.end_lineno or stmt.lineno) - stmt.lineno + 1
                assert length < 100, (
                    f"{py_file.name}:{stmt.name} is {length} lines (must be < 100)"
                )


def test_frozen_map_o1_short_circuit_identity() -> None:
    nested = {"a": {"x": 1}, "items": [1, 2]}
    captured: list[Any] = []

    @node
    def read_meta() -> int:
        captured.append(current_context().metadata)
        return 1

    rt = Runtime()
    rt.run_with(read_meta, metadata=nested)
    first_meta = captured[0]
    assert isinstance(first_meta, FrozenMap)
    assert isinstance(first_meta["a"], FrozenMap)
    assert isinstance(first_meta["items"], list)

    rt.run_with(read_meta, metadata=first_meta)
    assert captured[1] is first_meta
