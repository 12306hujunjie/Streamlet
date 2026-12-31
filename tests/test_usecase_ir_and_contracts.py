"""Node contracts, NodePath, Route keys, hash slot, and 43-file DAG guards."""

from __future__ import annotations

import ast
import copy
import dataclasses
import functools
import inspect
import os
import pickle
import subprocess
import sys
import threading
from enum import Enum, Flag, IntEnum
from pathlib import Path
from typing import Any

import pytest
from immutables import Map as FrozenMap

import streamlet
import streamlet.events as events_mod
import streamlet.events.logging as events_logging_mod
import streamlet.events.memory as events_memory_mod
import streamlet.events.protocol as events_protocol_mod
import streamlet.events.tracker as events_tracker_mod
import streamlet.exceptions as exceptions_mod
import streamlet.executors as executors_mod
import streamlet.executors.local as executors_local_mod
import streamlet.executors.protocol as executors_protocol_mod
import streamlet.flow as flow_mod
import streamlet.nodes as nodes_mod
import streamlet.nodes.base as nodes_base_mod
import streamlet.nodes.each as nodes_each_mod
import streamlet.nodes.loop as nodes_loop_mod
import streamlet.nodes.node as nodes_node_mod
import streamlet.nodes.parallel as nodes_parallel_mod
import streamlet.nodes.route as nodes_route_mod
import streamlet.nodes.tree as nodes_tree_mod
import streamlet.plugins as plugins_mod
import streamlet.plugins.checkpoint as plugins_checkpoint_mod
import streamlet.plugins.fallback as plugins_fallback_mod
import streamlet.plugins.protocol as plugins_protocol_mod
import streamlet.plugins.retry as plugins_retry_mod
import streamlet.plugins.timeout as plugins_timeout_mod
import streamlet.plugins.validation as plugins_validation_mod
import streamlet.runners as runners_mod
import streamlet.runners.local as runners_local_mod
import streamlet.runners.protocol as runners_protocol_mod
import streamlet.runtime as runtime_mod
import streamlet.serializers as serializers_mod
import streamlet.serializers.cloudpickle as serializers_cloudpickle_mod
import streamlet.serializers.json as serializers_json_mod
import streamlet.serializers.protocol as serializers_protocol_mod
import streamlet.spec as spec_mod
import streamlet.storage as storage_mod
import streamlet.storage.memory as storage_memory_mod
import streamlet.storage.protocol as storage_protocol_mod
from streamlet import (
    Flow,
    FlowDefinitionError,
    Node,
    RoutingError,
    Runtime,
    current_context,
    node,
)
from streamlet.nodes import (
    NODE_TYPES,
    Each,
    Loop,
    Parallel,
    Route,
    Sequence,
    format_node_path,
    structure_hash,
    walk_nodes,
)
from streamlet.plugins import FlowContext, NodeCall, NodeContext
from streamlet.serializers import dumps, loads
from streamlet.spec import NodeSpec
from tests import _worker_fixtures as wf


def test_public_nodes_freezing_container_preservation_and_walk() -> None:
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
    fc = FlowContext("r", "f", NodeContext("/@n"), metadata=spec.metadata)
    assert fc.metadata is spec.metadata

    leaf: Node[Any, Any] = Node(spec)
    assert isinstance(leaf, Flow)
    assert leaf.fallback is wf.default_fallback_zero
    renamed = leaf.with_name("m_renamed")
    assert renamed.name == "m_renamed" and renamed.fn is leaf.fn
    cleared = leaf.with_fallback(None)
    assert cleared.fallback is None

    par_list = [leaf, leaf]
    par_node = Parallel(branches=par_list)  # type: ignore[arg-type]
    par_list.clear()
    assert isinstance(par_node.branches, tuple) and len(par_node.branches) == 2

    route_list = [[1, leaf], [2, leaf]]
    route_node = Route(branches=route_list)  # type: ignore[arg-type]
    route_list.clear()
    assert route_node.branches == ((1, leaf), (2, leaf))

    call = NodeCall("r", "f", "/@m", spec, args=[1, 2])  # type: ignore[arg-type]
    assert call.args == (1, 2) and isinstance(call.args, tuple)

    full_flow = Sequence(
        (
            renamed,
            Parallel((leaf, leaf)),
            Each(body=leaf, concurrency=2),
            Route(branches=((1, leaf),), default=leaf),
            Loop(body=leaf, max_steps=2),
        )
    )
    assert len(NODE_TYPES) == 6
    assert len(list(walk_nodes(full_flow))) == 12


def test_public_nodes_and_plugins_construction_boundary_guards() -> None:
    spec = NodeSpec(name="m", fn=lambda x: x, is_async=False)
    leaf: Node[Any, Any] = Node(spec)
    with pytest.raises(FlowDefinitionError):
        NodeSpec(name=" ", fn=lambda: 1, is_async=False)
    with pytest.raises(FlowDefinitionError):
        NodeSpec(name=123, fn=lambda: 1, is_async=False)  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError, match="functools.partial"):
        NodeSpec(name="p", fn=functools.partial(wf.add_numbers.fn, 1), is_async=False)
    with pytest.raises(FlowDefinitionError, match="must be callable") as ns_exc:
        NodeSpec(name="bad_node", fn=None, is_async=False)  # type: ignore[arg-type]
    assert ns_exc.value.node_name == "bad_node"
    with pytest.raises(TypeError, match="each tag must be a str"):
        NodeSpec(name="t1", fn=lambda: 1, is_async=False, tags=frozenset({123}))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tag cannot be empty"):
        NodeSpec(name="t2", fn=lambda: 1, is_async=False, tags=frozenset({""}))
    with pytest.raises(FlowDefinitionError, match="wildcard"):
        NodeSpec(name="t_wild", fn=lambda: 1, is_async=False, tags=frozenset({"*"}))
    with pytest.raises(FlowDefinitionError, match="wildcard"):
        node(lambda: 1, tags={"remote", "*"})
    with pytest.raises(TypeError):
        NodeSpec(name="t3", fn=lambda: 1, is_async=False, tags=b"gpu")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="NodeSpec retry must be RetryPolicy or None"):
        NodeSpec(name="r1", fn=lambda: 1, is_async=False, retry=3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="is_async must be a bool"):
        NodeSpec(name="b1", fn=lambda: 1, is_async="false")  # type: ignore[arg-type]

    for bad_map in ([1, 2], [], 123, "abc"):
        with pytest.raises(TypeError, match="Expected a Mapping"):
            NodeSpec(name="m", fn=lambda: 1, is_async=False, metadata=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            FlowContext("r", "f", NodeContext("/@n"), metadata=bad_map)  # type: ignore[arg-type]

    with pytest.raises(FlowDefinitionError):
        Sequence(nodes=())
    with pytest.raises(FlowDefinitionError):
        Parallel(branches=())
    with pytest.raises(FlowDefinitionError):
        Route(branches=(), default=None)
    with pytest.raises(FlowDefinitionError):
        Loop(body=leaf, max_steps=0)
    with pytest.raises(FlowDefinitionError):
        Loop(body=leaf, max_steps=2, until=123)  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError, match="non-empty string"):
        leaf.with_name("   ")
    with pytest.raises(FlowDefinitionError, match="not a Flow/Node"):
        leaf.with_fallback(leaf)  # type: ignore[call-overload]
    with pytest.raises(FlowDefinitionError) as spec_exc:
        NodeSpec("int", int, False)
    assert spec_exc.value.node_name == "int"


def test_node_path_formatting_and_escaping() -> None:
    assert format_node_path(()) == "/"

    @node(name="my node/v1 100%")
    def escaped_node() -> str:
        return current_context().node.path

    @node
    def seed() -> int:
        return 1

    rendered = Runtime().run(seed >> escaped_node)
    assert rendered == "/s1/@my%20node%2Fv1%20100%25"
    assert format_node_path(("s1", "@my%20node%2Fv1%20100%25")) == rendered

    with pytest.raises(FlowDefinitionError):
        format_node_path(("bad/seg",))
    with pytest.raises(FlowDefinitionError):
        format_node_path(["s0"])  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        format_node_path((123,))  # type: ignore[arg-type]


def test_public_route_scalar_keys_validation_hashing_and_dispatch() -> None:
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
        with pytest.raises(FlowDefinitionError, match="str, int, bool, or Enum"):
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
    assert structure_hash(rich_route) == structure_hash(rich_route)
    assert hash(rich_route) == hash(copy.deepcopy(rich_route))
    picklable_route = Route(
        branches=(("vip", wf.double_value), (42, wf.double_value)),
        default=wf.double_value,
    )
    assert pickle.loads(pickle.dumps(picklable_route)) == picklable_route
    assert "Color.RED" in repr(rich_route)

    rt = Runtime()
    flow = identity >> rich_route
    assert rt.run(flow, "vip") == "vip"
    assert rt.run(flow, 42) == "num"
    assert rt.run(flow, False) == "no"
    assert rt.run(flow, 0) == "fallback"  # int 0 does NOT match bool False!
    assert rt.run(flow, Color.RED) == "red"
    assert rt.run(flow, Code.OK) == "ok200"
    assert rt.run(flow, 200) == "ok200"  # IntEnum == int preserved
    assert rt.run(flow, Perm.R | Perm.W) == "rw"
    assert rt.run(flow, "other") == "fallback"
    assert rt.run(flow, {"unhashable": 1}) == "fallback"

    strict_route: Route[str] = Route(branches=(("only", leaf_ok),))
    with pytest.raises(RoutingError, match="Color.BLUE"):
        rt.run(identity >> strict_route, Color.BLUE)
    with pytest.raises(RoutingError, match="available keys: 'only'"):
        rt.run(identity >> strict_route, [1, 2])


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
    for name in expected:
        assert hasattr(streamlet, name)
    for removed in (
        "Result",
        "Ok",
        "Err",
        "Bound",
        "Alias",
        "Catch",
        "Safe",
        "OutputRef",
        "CAUGHT_ERROR",
        "ErrorSentinel",
        "safe",
        "alias",
        "bind",
        "LoopExhaustedError",
    ):
        assert not hasattr(streamlet, removed)
    assert not hasattr(Flow, "compile")
    assert not hasattr(Flow, "output")
    assert "__or__" not in Flow.__dict__
    assert "__call__" not in Flow.__dict__
    assert "__mul__" not in Flow.__dict__
    assert "__rmul__" not in Flow.__dict__
    assert "__rrshift__" not in Flow.__dict__
    assert not hasattr(Flow, "to_mermaid")
    assert not hasattr(plugins_mod, "FlowCompiler")


def test_public_api_purity_exact_all_counts() -> None:
    assert exceptions_mod.__all__ == [
        "ErrorRecord",
        "StreamletError",
        "FlowDefinitionError",
        "InputValidationError",
        "OutputValidationError",
        "RoutingError",
        "NodeTimeoutError",
        "RetryExhaustedError",
        "LoopExhaustedError",
        "RemoteNodeError",
    ]
    assert spec_mod.__all__ == [
        "EMPTY_MAPPING",
        "NodePath",
        "NodeSpec",
        "RetryPolicy",
        "resolve_node_ref",
    ]
    assert len(nodes_mod.__all__) == 19
    assert len(nodes_mod.NODE_TYPES) == 6
    assert len(flow_mod.__all__) == 7
    assert serializers_mod.__all__ == [
        "CloudPickleSerializer",
        "JsonSerializer",
        "Serializer",
        "dumps",
        "loads",
    ]
    assert serializers_protocol_mod.__all__ == ["Serializer"]
    assert serializers_cloudpickle_mod.__all__ == ["CloudPickleSerializer"]
    assert serializers_json_mod.__all__ == ["JsonSerializer"]
    assert storage_mod.__all__ == ["MemoryStore", "StateStore"]
    assert storage_protocol_mod.__all__ == ["StateStore"]
    assert storage_memory_mod.__all__ == ["MemoryStore"]
    assert events_mod.__all__ == [
        "ControlState",
        "EventKind",
        "EventSink",
        "FlowEvent",
        "LoggingEventSink",
        "MemoryEventBus",
        "NodeState",
        "NodeStatus",
        "RunSnapshot",
        "RunStatus",
        "RunTracker",
    ]
    assert events_protocol_mod.__all__ == ["EventKind", "EventSink", "FlowEvent"]
    assert events_memory_mod.__all__ == ["MemoryEventBus"]
    assert events_tracker_mod.__all__ == [
        "ControlState",
        "NodeState",
        "NodeStatus",
        "RunSnapshot",
        "RunStatus",
        "RunTracker",
    ]
    assert events_logging_mod.__all__ == ["LoggingEventSink"]
    assert executors_mod.__all__ == [
        "LocalExecutor",
        "NodeCall",
        "NodeExecutor",
        "resolve_node_ref",
        "run_node_callable",
        "run_node_callable_sync",
    ]
    assert executors_protocol_mod.__all__ == ["NodeExecutor"]
    assert executors_local_mod.__all__ == ["LocalExecutor"]
    assert len(plugins_mod.__all__) == 15
    assert plugins_protocol_mod.__all__ == ["Middleware"]
    assert plugins_fallback_mod.__all__ == ["FallbackMiddleware"]
    assert plugins_validation_mod.__all__ == ["PydanticValidationMiddleware"]
    assert plugins_timeout_mod.__all__ == ["TimeoutMiddleware"]
    assert plugins_retry_mod.__all__ == ["RetryMiddleware"]
    assert plugins_checkpoint_mod.__all__ == ["CheckpointMiddleware"]
    assert runners_mod.__all__ == ["FlowRunner", "LocalRunner"]
    assert runners_protocol_mod.__all__ == ["FlowRunner"]
    assert runners_local_mod.__all__ == ["LocalRunner"]
    assert runtime_mod.__all__ == ["Runtime", "current_runtime", "default_middlewares"]


def test_runtime_signature_node_slots_and_node_call_helpers() -> None:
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
    assert list(inspect.signature(Runtime.override).parameters)[1:] == expected_kw
    assert hasattr(Runtime, "from_runner")

    with pytest.raises(TypeError):
        Flow()  # type: ignore[abstract]

    @node(metadata={"tier": "fast"})
    def identity(x: int) -> int:
        return x

    assert identity.metadata == FrozenMap({"tier": "fast"})
    assert not hasattr(identity, "__dict__")
    assert not hasattr(identity >> identity, "__dict__")
    assert not hasattr(Runtime(), "__dict__")

    plain_call = NodeCall("r", "f", "/@id", identity.spec, args=(1,))
    assert plain_call.remaining_timeout() is None
    assert plain_call.is_cancelled() is False
    assert plain_call.latest_attempt == 1

    ev = threading.Event()
    timed_call = NodeCall(
        "r",
        "f",
        "/@id",
        identity.spec,
        args=(1,),
        timeout=3.5,
        cancel_event=ev,
    )
    assert timed_call.remaining_timeout() == 3.5
    assert timed_call.is_cancelled() is False
    ev.set()
    assert timed_call.is_cancelled() is True


def test_flow_cached_hash_slot_cold_hot_serialization_and_replace() -> None:
    def _build_all() -> list[Flow[Any]]:
        a = wf.double_value.with_name("h_a")
        b = wf.combine_with_state.with_name("h_b")
        return [
            a,
            a >> b,
            Parallel((a, b)),
            Each(body=a, concurrency=2),
            Route(branches=(("x", a), ("y", b)), default=a),
            Loop(body=a, max_steps=3),
        ]

    for mode in ("cold", "hot"):
        for flow in _build_all():
            if mode == "hot":
                digest = structure_hash(flow)
                assert getattr(flow, "_cached_hash", None) == digest
            else:
                assert getattr(flow, "_cached_hash", None) is None
            for proto in range(pickle.HIGHEST_PROTOCOL + 1):
                restored = pickle.loads(pickle.dumps(flow, protocol=proto))
                assert restored == flow and hash(restored) == hash(flow)
                assert structure_hash(restored) == structure_hash(flow)
            for clone in (loads(dumps(flow)), copy.deepcopy(flow)):
                assert clone == flow and hash(clone) == hash(flow)
                assert structure_hash(clone) == structure_hash(flow)

    cold_seq = wf.double_value >> wf.combine_with_state
    hot_seq = wf.double_value >> wf.combine_with_state
    _ = structure_hash(hot_seq)
    assert cold_seq == hot_seq and hash(cold_seq) == hash(hot_seq)

    lp_hot = Loop(body=wf.double_value, max_steps=2)
    old_h = structure_hash(lp_hot)
    lp_replaced = dataclasses.replace(lp_hot, max_steps=4)
    assert getattr(lp_replaced, "_cached_hash", None) is None
    assert structure_hash(lp_replaced) != old_h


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
                f"Private module {mod} must not define __all__"
            )


def _inspect_module_purity(py_file: Path, mod: str, actual_mods: set[str]) -> set[str]:
    forbidden_imports = ("asyncio", "pydantic_core", "typing_extensions")
    forbidden_tokens = ("<locals>", "__tracebackhide__")
    raw_text = py_file.read_text(encoding="utf-8")
    for banned_comment in ("# noqa", "# nosec", "# type: ignore", "print("):
        assert banned_comment not in raw_text, (
            f"Forbidden directive {banned_comment!r} in {py_file}"
        )
    tree = ast.parse(raw_text)
    if any(part.startswith("_") for part in mod.split(".")[1:]):
        _assert_no_dunder_all(mod, tree)
    deps: set[str] = set()
    for ast_node in ast.walk(tree):
        if isinstance(ast_node, ast.Import):
            for item in ast_node.names:
                for banned in forbidden_imports:
                    assert item.name != banned and not item.name.startswith(
                        f"{banned}."
                    ), f"Forbidden {banned} import in {py_file}"
                if item.name in actual_mods:
                    deps.add(item.name)
        elif isinstance(ast_node, ast.ImportFrom):
            if ast_node.level > 0:
                pkg_parts = (
                    mod.split(".")
                    if py_file.name == "__init__.py"
                    else mod.split(".")[:-1]
                )
                base_parts = pkg_parts[: len(pkg_parts) - (ast_node.level - 1)]
                extra = ast_node.module.split(".") if ast_node.module else []
                target_mod = ".".join((*base_parts, *extra))
            else:
                target_mod = ast_node.module or ""
            for banned in forbidden_imports:
                assert target_mod != banned and not target_mod.startswith(
                    f"{banned}."
                ), f"Forbidden {banned} import in {py_file}"
            if target_mod == "streamlet":
                deps.update(
                    f"streamlet.{item.name}"
                    for item in ast_node.names
                    if f"streamlet.{item.name}" in actual_mods
                )
            elif target_mod.startswith("streamlet."):
                for item in ast_node.names:
                    candidate = f"{target_mod}.{item.name}"
                    if candidate in actual_mods:
                        deps.add(candidate)
                    elif target_mod in actual_mods:
                        deps.add(target_mod)
        elif isinstance(ast_node, ast.Constant) and isinstance(ast_node.value, str):
            for token in forbidden_tokens:
                assert token not in ast_node.value, (
                    f"Forbidden token {token!r} in {py_file}"
                )
        elif (
            isinstance(ast_node, ast.Call)
            and isinstance(ast_node.func, ast.Call)
            and isinstance(ast_node.func.func, ast.Attribute)
            and ast_node.func.func.attr == "get_cancelled_exc_class"
        ):
            raise AssertionError(
                f"Forbidden get_cancelled_exc_class() call in {py_file}"
            )
    return deps


def test_nodes_package_purity_and_zero_protocols() -> None:
    assert nodes_base_mod.__all__ == ["Flow", "Sequence", "flatten_sequence"]
    assert nodes_node_mod.__all__ == ["Node"]
    assert nodes_parallel_mod.__all__ == ["Parallel"]
    assert nodes_each_mod.__all__ == ["Each"]
    assert nodes_route_mod.__all__ == ["Route", "RouteKey"]
    assert nodes_loop_mod.__all__ == ["Loop"]
    assert nodes_tree_mod.__all__ == [
        "NODE_TYPES",
        "AnyNode",
        "default_flow_name",
        "iter_children_with_segments",
        "structure_hash",
        "walk_nodes",
    ]

    nodes_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet" / "nodes"
    node_files = sorted(nodes_dir.glob("*.py"))
    assert len(node_files) == 8
    for py_file in node_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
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


def test_architecture_43_file_dag_layers_dip_and_purity() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet"
    py_files = sorted(pkg_dir.rglob("*.py"))
    layers: dict[str, tuple[int, int]] = {
        "streamlet.exceptions": (0, 0),
        "streamlet._helpers": (1, 0),
        "streamlet.spec": (1, 1),
        "streamlet._validation": (2, 0),
        "streamlet.serializers.protocol": (2, 0),
        "streamlet.serializers.cloudpickle": (2, 0),
        "streamlet.serializers.json": (2, 0),
        "streamlet.storage.protocol": (2, 0),
        "streamlet.storage.memory": (2, 0),
        "streamlet.events.protocol": (2, 0),
        "streamlet.events.memory": (2, 1),
        "streamlet.events.tracker": (2, 1),
        "streamlet.events.logging": (2, 1),
        "streamlet.serializers": (2, 1),
        "streamlet.storage": (2, 1),
        "streamlet._context": (2, 1),
        "streamlet.events": (2, 2),
        "streamlet._session": (2, 2),
        "streamlet._concurrency": (3, 0),
        "streamlet.nodes.base": (4, 0),
        "streamlet.nodes.node": (4, 1),
        "streamlet.nodes.parallel": (4, 1),
        "streamlet.nodes.each": (4, 1),
        "streamlet.nodes.route": (4, 1),
        "streamlet.nodes.loop": (4, 1),
        "streamlet.nodes.tree": (4, 2),
        "streamlet.nodes": (4, 3),
        "streamlet.flow": (4, 4),
        "streamlet.executors.protocol": (5, 0),
        "streamlet.executors.local": (5, 0),
        "streamlet.executors": (5, 1),
        "streamlet.plugins.protocol": (6, 0),
        "streamlet.plugins.fallback": (6, 0),
        "streamlet.plugins.validation": (6, 0),
        "streamlet.plugins.timeout": (6, 0),
        "streamlet.plugins.retry": (6, 0),
        "streamlet.plugins.checkpoint": (6, 0),
        "streamlet.plugins": (6, 1),
        "streamlet.runners.protocol": (7, 0),
        "streamlet.runners.local": (7, 1),
        "streamlet.runners": (7, 2),
        "streamlet.runtime": (8, 0),
        "streamlet": (9, 0),
    }
    actual_mods = {_dotted_module_name(pkg_dir, p) for p in py_files}
    assert actual_mods == set(layers)
    assert len(py_files) == 43
    assert (pkg_dir / "py.typed").is_file()

    deps_by_mod: dict[str, set[str]] = {}
    for py_file in py_files:
        mod = _dotted_module_name(pkg_dir, py_file)
        deps = _inspect_module_purity(py_file, mod, actual_mods)
        deps_by_mod[mod] = deps
        for dep in deps:
            assert layers[dep] < layers[mod], (
                f"Layer violation: {mod} (L{layers[mod]}) imports "
                f"{dep} (L{layers[dep]})"
            )

    for mod, deps in deps_by_mod.items():
        if mod == "streamlet.plugins" or mod.startswith("streamlet.plugins."):
            assert all(
                d != "streamlet.nodes" and not d.startswith("streamlet.nodes.")
                for d in deps
            ), f"{mod} must not import nodes/: {deps}"
            assert "streamlet._concurrency" not in deps, (
                f"{mod} must not import _concurrency"
            )

    local_deps = deps_by_mod["streamlet.runners.local"]
    assert all(not d.startswith("streamlet.serializers") for d in local_deps)
    assert "streamlet.storage.memory" not in local_deps
    assert all(
        not (d.startswith("streamlet.events.") and d != "streamlet.events.protocol")
        for d in local_deps
    )
    assert "streamlet.events" not in local_deps
    assert all(
        not (d.startswith("streamlet.plugins.") and d != "streamlet.plugins.protocol")
        for d in local_deps
    )
    assert "streamlet.plugins" not in local_deps
    assert "streamlet.storage.protocol" in local_deps
    assert "streamlet.plugins.protocol" in local_deps
    assert "streamlet.events.protocol" in local_deps
    assert all(
        not d.startswith("streamlet.serializers")
        for d in deps_by_mod["streamlet.runtime"]
    )


def test_all_43_modules_cold_import_cleanly() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet"
    mods = sorted(_dotted_module_name(pkg_dir, p) for p in pkg_dir.rglob("*.py"))
    assert len(mods) == 43
    cold_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for mod in mods:
        proc = subprocess.run(
            [sys.executable, "-W", "error", "-c", f"import {mod}"],
            capture_output=True,
            text=True,
            env=cold_env,
            check=False,
        )
        assert proc.returncode == 0, f"Cold import failed for {mod}: {proc.stderr}"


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


def test_frozen_map_o1_short_circuit_and_six_extension_packages_symmetry() -> None:
    nested = {"a": {"x": 1}, "items": [1, 2]}
    captured: list[Any] = []

    @node(metadata=nested)
    def inspect_meta() -> None:
        captured.append(current_context().metadata)

    assert isinstance(inspect_meta.spec.metadata["a"], FrozenMap)
    assert isinstance(inspect_meta.spec.metadata["items"], list)
    nested["a"]["x"] = 999  # type: ignore[index]
    assert inspect_meta.spec.metadata["a"]["x"] == 1

    Runtime().run_with(inspect_meta, metadata=inspect_meta.spec.metadata)
    assert captured[0] is inspect_meta.spec.metadata

    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet"
    for ext_pkg in (
        "serializers",
        "storage",
        "events",
        "executors",
        "plugins",
        "runners",
    ):
        assert (pkg_dir / ext_pkg / "protocol.py").is_file()
        assert not (pkg_dir / ext_pkg / "protocols.py").exists()
