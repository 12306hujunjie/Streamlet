"""Node contracts, NodePath bijection, Route keys, weak cache, and DAG guards."""

from __future__ import annotations

import ast
import copy
import gc
import inspect
import pickle
import subprocess
import sys
import threading
import weakref
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum, Flag, IntEnum
from pathlib import Path
from typing import Any

import pytest
from immutables import Map as FrozenMap

import streamlet
import streamlet.compiler as compiler_mod
import streamlet.exceptions as exceptions_mod
import streamlet.executors as executors_mod
import streamlet.executors.local as executors_local_mod
import streamlet.executors.protocol as executors_protocol_mod
import streamlet.flow as flow_mod
import streamlet.nodes as nodes_mod
import streamlet.plugins as plugins_mod
import streamlet.plugins.checkpoint as plugins_checkpoint_mod
import streamlet.plugins.logging as plugins_logging_mod
import streamlet.plugins.protocols as plugins_protocols_mod
import streamlet.plugins.retry as plugins_retry_mod
import streamlet.plugins.timeout as plugins_timeout_mod
import streamlet.plugins.tracker as plugins_tracker_mod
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
    CAUGHT_ERROR,
    ErrorRecord,
    Flow,
    FlowDefinitionError,
    Node,
    RoutingError,
    Runtime,
    current_context,
    node,
)
from streamlet.compiler import compile_flow, to_static_path
from streamlet.flow import extension
from streamlet.nodes import (
    Alias,
    Bound,
    Catch,
    Each,
    Extension,
    Loop,
    OutputRef,
    Parallel,
    Route,
    Safe,
    Sequence,
    format_node_path,
    parse_node_path,
    structure_hash,
    walk_nodes,
)
from streamlet.plugins import (
    NO_PIPE,
    ExtensionContext,
    FlowContext,
    NodeCall,
    NodeContext,
)
from streamlet.spec import NodeSpec
from tests import _worker_fixtures as wf


def test_public_nodes_deep_freezing_tuple_normalization_and_walk() -> None:
    assert repr(CAUGHT_ERROR) == "CAUGHT_ERROR"
    assert pickle.loads(pickle.dumps(CAUGHT_ERROR)) is CAUGHT_ERROR

    raw_meta: dict[str, Any] = {
        "items": [1, 2],
        "nested": {"k": [3]},
        "s": {4},
        "buf": bytearray(b"hi"),
    }
    spec = NodeSpec(
        id="m.test",
        name="m",
        fn=wf.double_value.fn,
        is_async=False,
        metadata=raw_meta,
    )
    ext = Extension(kind="k", name="n", config=raw_meta)
    raw_meta["items"].append(99)
    raw_meta["nested"]["k"].append(99)
    raw_meta["s"].add(99)
    assert spec.metadata["items"] == (1, 2)
    assert spec.metadata["nested"]["k"] == (3,)
    assert spec.metadata["s"] == frozenset({4})
    assert spec.metadata["buf"] == b"hi"
    assert ext.config["items"] == (1, 2)
    assert hash(spec) == hash(copy.deepcopy(spec))
    assert hash(ext) == hash(copy.deepcopy(ext))

    nested_fm = FrozenMap({"a": FrozenMap({"b": {"c": 1}, "items": [1, 2]})})
    fc = FlowContext("r", "f", NodeContext("/@n"), metadata=nested_fm)
    assert isinstance(fc.metadata["a"]["b"], FrozenMap)
    assert isinstance(fc.metadata["a"]["items"], list)

    lock = threading.Lock()
    leaf: Node[Any, Any] = Node(spec)
    assert isinstance(leaf, Flow)
    bound = Bound(leaf, args=([1, 2],), kwargs={"items": [3, 4], "lock": lock})
    assert isinstance(bound.kwargs, FrozenMap) and isinstance(
        bound.kwargs["items"], list
    )
    assert bound.kwargs["lock"] is lock and isinstance(hash(bound), int)

    par_list = [leaf, leaf]
    par_node = Parallel(branches=par_list)  # type: ignore[arg-type]
    par_list.clear()
    assert isinstance(par_node.branches, tuple) and len(par_node.branches) == 2

    route_list = [[1, leaf], [2, leaf]]
    route_node = Route(branches=route_list)  # type: ignore[arg-type]
    route_list.clear()
    assert route_node.branches == ((1, leaf), (2, leaf))

    ext_list = [leaf]
    ext_with_children = Extension(kind="k", name="n", children=ext_list)  # type: ignore[arg-type]
    ext_list.clear()
    assert len(ext_with_children.children) == 1

    call = NodeCall("r", "f", "/@m", spec, args=[1, 2])  # type: ignore[arg-type]
    assert call.args == (1, 2) and isinstance(call.args, tuple)

    async def _dummy_eval(index: int, pipe_override: Any = NO_PIPE) -> Any:
        return index

    ext_ctx = ExtensionContext(
        node=Extension("k", "n"),
        node_path="/x[k:n]",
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

    full_flow = Sequence(
        (
            Alias("n", Bound(leaf, args=(1,), kwargs={"k": CAUGHT_ERROR})),
            Parallel((leaf, leaf)),
            Each(body=leaf, concurrency=2),
            Route(branches=((1, leaf),), default=leaf),
            Catch(primary=leaf, handlers=(((ValueError,), leaf),), default=leaf),
            Safe(leaf),
            Loop(body=leaf, max_steps=2),
            Extension("k", "e", children=(leaf,)),
        )
    )
    assert len(list(walk_nodes(full_flow))) >= 15


def test_public_nodes_and_plugins_construction_boundary_guards() -> None:
    spec = NodeSpec(id="m.ok", name="m", fn=lambda x: x, is_async=False)
    leaf: Node[Any, Any] = Node(spec)
    with pytest.raises(FlowDefinitionError):
        NodeSpec(id=" ", name="a", fn=lambda: 1, is_async=False)
    with pytest.raises(FlowDefinitionError):
        NodeSpec(id=123, name="a", fn=lambda: 1, is_async=False)  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        NodeSpec(id="a", name=" ", fn=lambda: 1, is_async=False)
    with pytest.raises(FlowDefinitionError, match="must be callable") as ns_exc:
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
    with pytest.raises(TypeError, match="discard_output must be a bool"):
        NodeSpec(
            id="b2", name="b2", fn=lambda: 1, is_async=False, discard_output="false"
        )  # type: ignore[arg-type]

    for bad_map in ([1, 2], [], 123, "abc"):
        with pytest.raises(TypeError, match="Expected a Mapping"):
            NodeSpec(id="m", name="m", fn=lambda: 1, is_async=False, metadata=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            extension("k", "n", config=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            FlowContext("r", "f", NodeContext("/@n"), metadata=bad_map)  # type: ignore[arg-type]

    with pytest.raises(FlowDefinitionError):
        Sequence(nodes=())
    with pytest.raises(FlowDefinitionError):
        Parallel(branches=())
    with pytest.raises(FlowDefinitionError):
        Route(branches=(), default=None)
    with pytest.raises(FlowDefinitionError):
        Catch(primary=leaf, handlers=(), default=None)
    with pytest.raises(FlowDefinitionError):
        Catch(primary=leaf, handlers=(((BaseException,), leaf),))  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        Loop(body=leaf, max_steps=0)
    with pytest.raises(FlowDefinitionError):
        Loop(body=leaf, max_steps=2, until=123)  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        Alias(alias=" ", target=leaf)
    with pytest.raises(FlowDefinitionError):
        Alias(alias=123, target=leaf)  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        Extension(kind=" ", name="x")
    with pytest.raises(FlowDefinitionError):
        Extension(kind=123, name="x")  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        Extension(kind="k", name=" ")
    with pytest.raises(FlowDefinitionError):
        Extension(kind="k", name="n", pipe_out="bad")  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        Extension(kind="k", name="n", child_pipe="bad")  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError, match=r"wrap with alias\('name', flow\)"):
        OutputRef(Sequence((leaf, leaf)))
    with pytest.raises(FlowDefinitionError) as comp_exc:
        compile_flow(Node(NodeSpec("b.int", "int", int, False)))
    assert comp_exc.value.node_name == "int"


def test_node_path_bijection_and_static_path_normalization() -> None:
    assert format_node_path(()) == "/"
    assert parse_node_path("/") == ()

    @node(name="my node/v1 100%")
    def escaped_node() -> str:
        return current_context().node.path

    @node
    def seed() -> int:
        return 1

    rendered = Runtime().run(seed >> escaped_node)
    assert rendered == "/s1/@my%20node%2Fv1%20100%25"
    parsed = parse_node_path(rendered)
    assert parsed == ("s1", "@my%20node%2Fv1%20100%25")
    assert format_node_path(parsed) == rendered
    assert to_static_path(
        ("e²", "i٣", "c0#²", "c²#1", "c0#bad", "cx#2", "e12", "i3", "c0#2")
    ) == (
        "e²",
        "i٣",
        "c0#²",
        "c²#1",
        "c0#bad",
        "cx#2",
        "e*",
        "i*",
        "c0",
    )
    with pytest.raises(FlowDefinitionError):
        format_node_path(("bad/seg",))
    with pytest.raises(FlowDefinitionError):
        format_node_path(["s0"])  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        format_node_path((123,))  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        parse_node_path("no-leading-slash")
    with pytest.raises(FlowDefinitionError):
        parse_node_path("/a//b")
    with pytest.raises(FlowDefinitionError):
        parse_node_path(123)  # type: ignore[arg-type]


def test_public_route_nan_guards_and_rich_key_hashing_and_formatting() -> None:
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
    ):
        with pytest.raises(FlowDefinitionError, match="NaN"):
            Route(branches=((bad_key, leaf),))

    def sample_fn() -> int:
        return 1

    class Holder:
        def method(self) -> int:
            return 2

    dc_key = TagKey(tags=frozenset({"b", "a"}), meta=FrozenMap({"y": 2, "x": 1}))
    rich_route = Route(
        branches=(
            (Decimal("1.5"), leaf),
            (complex(1.0, 2.0), leaf),
            (float("inf"), leaf),
            (None, leaf),
            (b"\x01\x02", leaf),
            ((), leaf),
            ((1,), leaf),
            ([], leaf),
            (frozenset(), leaf),
            (set(), leaf),
            ({1, 2}, leaf),
            ({"b": 2, "a": 1}, leaf),
            (Color.RED, leaf),
            (Code.OK, leaf),
            (Perm.R | Perm.W, leaf),
            (dc_key, leaf),
            (sample_fn, leaf),
            (Holder().method, leaf),
            (Holder, leaf),
        )
    )
    assert structure_hash(rich_route) == structure_hash(rich_route)

    miss_route: Route[str] = Route(branches=(("only", leaf),))
    for miss_key, expected_snippet in (
        (Color.RED, "Color.RED"),
        (sample_fn, "sample_fn"),
        (frozenset(), "frozenset()"),
        (set(), "set()"),
        (dc_key, "TagKey(tags=frozenset({'a', 'b'}), meta=Map({'x': 1, 'y': 2}))"),
    ):
        with pytest.raises(RoutingError) as err:
            Runtime().run(miss_route, miss_key)
        assert expected_snippet in str(err.value)
        assert "0x" not in str(err.value)


def test_public_route_compound_bool_int_equality_and_dispatch() -> None:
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

    assert Route(branches=((True, leaf),)) != Route(branches=((1, leaf),))
    assert (Route(branches=((True, leaf),)) == "not-a-route") is False
    assert Route(branches=(((True, "a"), leaf),)) != Route(branches=(((1, "a"), leaf),))
    assert Route(branches=((frozenset({True}), leaf),)) != Route(
        branches=((frozenset({1}), leaf),)
    )
    assert Route(branches=((frozenset({1}), leaf),)) != Route(
        branches=((frozenset({1, 2}), leaf),)
    )
    assert Route(branches=((FrozenMap({"a": True}), leaf),)) != Route(
        branches=((FrozenMap({"a": 1}), leaf),)
    )
    assert Route(branches=((FrozenMap({"a": 1}), leaf),)) != Route(
        branches=((FrozenMap({"a": 1, "b": 2}), leaf),)
    )
    assert Route(branches=(([True, 1], leaf),)) != Route(branches=(([1, 1], leaf),))
    assert Route(branches=(([True, 1], leaf),)) != Route(branches=(((True, 1), leaf),))
    assert Route(branches=((Box(True, note="a"), leaf),)) == Route(
        branches=((Box(True, note="b"), leaf),)
    )
    assert Route(branches=((Box(True), leaf),)) != Route(branches=((Box(1), leaf),))
    assert Route(branches=((Box(True), leaf),)) != Route(
        branches=((OtherBox(True), leaf),)
    )

    rt = Runtime()
    r_set = Sequence(
        (
            identity,
            Route(
                branches=(
                    (frozenset({True}), leaf("bool-set")),
                    (frozenset({1}), leaf("int-set")),
                )
            ),
        )
    )
    assert rt.run(r_set, frozenset({True})) == "bool-set"
    assert rt.run(r_set, frozenset({1})) == "int-set"
    assert rt.run(r_set, {True}) == "bool-set"

    r_map = Sequence(
        (
            identity,
            Route(
                branches=(
                    (FrozenMap({"a": True}), leaf("bool-map")),
                    (FrozenMap({"a": 1}), leaf("int-map")),
                )
            ),
        )
    )
    assert rt.run(r_map, FrozenMap({"a": True})) == "bool-map"
    assert rt.run(r_map, FrozenMap({"a": 1})) == "int-map"
    assert rt.run(r_map, {"a": True}) == "bool-map"


def test_top_level_exports_exact_20() -> None:
    expected = [
        "node",
        "Node",
        "Flow",
        "Runtime",
        "RetryPolicy",
        "Result",
        "ErrorRecord",
        "parallel",
        "each",
        "route",
        "loop",
        "safe",
        "alias",
        "CAUGHT_ERROR",
        "current_context",
        "StreamletError",
        "FlowDefinitionError",
        "InputValidationError",
        "OutputValidationError",
        "RoutingError",
    ]
    assert len(streamlet.__all__) == 20
    assert streamlet.__all__ == expected
    for name in expected:
        assert hasattr(streamlet, name)
    assert not hasattr(Flow, "to_mermaid")
    assert not hasattr(plugins_mod, "FlowCompiler")


def test_public_api_purity_node_call_helpers_and_flow_guard() -> None:
    assert len(exceptions_mod.__all__) == 10
    assert len(spec_mod.__all__) == 6
    assert len(nodes_mod.__all__) == 35
    assert len(flow_mod.__all__) == 10
    assert len(compiler_mod.__all__) == 5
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
    assert plugins_mod.dumps is serializers_mod.dumps
    assert plugins_mod.loads is serializers_mod.loads
    assert executors_mod.__all__ == ["LocalExecutor", "NodeExecutor"]
    assert executors_protocol_mod.__all__ == ["NodeExecutor"]
    assert executors_local_mod.__all__ == ["LocalExecutor"]
    assert plugins_mod.NodeExecutor is executors_mod.NodeExecutor
    assert plugins_protocols_mod.NodeExecutor is executors_mod.NodeExecutor
    assert storage_mod.__all__ == ["MemoryStore", "StateStore"]
    assert storage_protocol_mod.__all__ == ["StateStore"]
    assert storage_memory_mod.__all__ == ["MemoryStore"]
    assert len(plugins_mod.__all__) == 27
    assert "FlowRunner" not in plugins_mod.__all__
    assert len(plugins_protocols_mod.__all__) == 7
    assert len(plugins_validation_mod.__all__) == 4
    assert plugins_timeout_mod.__all__ == ["TimeoutMiddleware"]
    assert plugins_retry_mod.__all__ == ["RetryMiddleware"]
    assert plugins_logging_mod.__all__ == ["LoggingMiddleware"]
    assert plugins_tracker_mod.__all__ == [
        "NodeState",
        "NodeStatus",
        "RunTrackerMiddleware",
    ]
    assert plugins_checkpoint_mod.__all__ == ["CheckpointMiddleware"]
    assert runners_mod.__all__ == ["FlowRunner", "LocalRunner"]
    assert runners_protocol_mod.__all__ == ["FlowRunner"]
    assert runners_local_mod.__all__ == ["LocalRunner"]
    assert runtime_mod.__all__ == ["Runtime", "current_runtime", "default_middlewares"]

    assert not hasattr(runners_mod, "toggle_validation_middleware")
    assert "freeze_mapping" not in nodes_mod.__all__
    assert "EMPTY_MAPPING" in plugins_mod.__all__
    assert "ChildEvaluator" in plugins_mod.__all__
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
    assert list(inspect.signature(Runtime.override).parameters)[2:] == expected_rt_kw

    with pytest.raises(TypeError):
        Flow()  # type: ignore[abstract]

    @node(discard_output=False, metadata={"tier": "fast"})
    def identity(x: int) -> int:
        return x

    assert identity.discard_output is False
    assert identity.metadata == FrozenMap({"tier": "fast"})
    assert not hasattr(identity, "__dict__")
    assert not hasattr(identity >> identity, "__dict__")

    plain_call = NodeCall("r", "f", "/@id", identity.spec, args=(1,))
    assert plain_call.remaining_timeout() is None
    assert plain_call.is_cancelled() is False

    ev = threading.Event()
    timed_call = NodeCall(
        "r",
        "f",
        "/@id",
        identity.spec,
        args=(1,),
        timeout_seconds=3.5,
        cancel_event=ev,
    )
    assert timed_call.remaining_timeout() == 3.5
    assert timed_call.is_cancelled() is False
    ev.set()
    assert timed_call.is_cancelled() is True


def test_weak_flow_cache_zero_gc_leak_and_bound_identity_isolation() -> None:
    @node
    def add_one(x: int) -> int:
        return x + 1

    @node
    def pair_sum(x: int, orig: int) -> int:
        return x + orig

    rt = Runtime()

    # 1. Temporary compiled/executed flows must be reclaimed by GC with 0 leaks
    refs: list[weakref.ref[Flow[Any]]] = []
    for i in range(5):
        tmp_flow = add_one(i) >> add_one
        refs.append(weakref.ref(tmp_flow))
        assert rt.run(tmp_flow) == i + 2
        del tmp_flow
    gc.collect()
    assert all(ref() is None for ref in refs)

    # 2. Value-equal Bound nodes with distinct identity must never share cache
    b1 = add_one(1)
    b2 = add_one(1)
    assert b1 == b2 and b1 is not b2
    valid_flow = b1 >> pair_sum(orig=b1.output)
    invalid_flow = b2 >> pair_sum(orig=b1.output)
    assert valid_flow == invalid_flow and hash(valid_flow) == hash(invalid_flow)
    assert rt.run(valid_flow) == 4
    with pytest.raises(FlowDefinitionError, match="outside this workflow"):
        rt.run(invalid_flow)


def test_weak_flow_cache_reclaims_self_capturing_closures_and_bounds_size() -> None:
    rt = Runtime()

    def _run_self_capturing_rec(idx: int) -> weakref.ref[Flow[Any]]:
        @node(id=f"test.rec_{idx}")
        def rec(n: int) -> Any:
            if n <= 0:
                return 0
            return rec(n - 1)

        assert rt.run(rec, 2) == 0
        return weakref.ref(rec)

    def _run_root_capturing_seq(idx: int) -> weakref.ref[Flow[Any]]:
        holder: list[Flow[Any]] = []

        @node(id=f"test.cap_head_{idx}")
        def head(x: int) -> int:
            return x + 1

        @node(id=f"test.cap_tail_{idx}")
        def tail(x: int) -> int:
            return x + len(holder)

        root_flow = head >> tail
        holder.append(root_flow)
        assert rt.run(root_flow, idx) == idx + 2
        return weakref.ref(root_flow)

    rec_refs = [_run_self_capturing_rec(idx) for idx in range(20)]
    seq_refs = [_run_root_capturing_seq(idx) for idx in range(20)]
    gc.collect()
    assert all(ref() is None for ref in rec_refs)
    assert all(ref() is None for ref in seq_refs)

    # 3. Bounded capacity evicts oldest live entries once maxsize (4096) is exceeded
    @node
    def bump(x: int) -> int:
        return x + 1

    live_flows = [bump(i) >> bump for i in range(4100)]
    first_c = live_flows[0].compile()
    for flow_item in live_flows[1:]:
        flow_item.compile()
    recompiled = live_flows[0].compile()
    assert recompiled == first_c and recompiled.pipe_modes is not first_c.pipe_modes
    last_c1 = live_flows[-1].compile()
    last_c2 = live_flows[-1].compile()
    assert last_c2 == last_c1 and last_c2.pipe_modes is last_c1.pipe_modes
    live_refs = [weakref.ref(live_flows[0]), weakref.ref(live_flows[-1])]
    del live_flows, flow_item, first_c, recompiled, last_c1, last_c2
    gc.collect()
    assert all(ref() is None for ref in live_refs)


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
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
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


def test_architecture_34_file_dag_layers_dip_and_purity() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet"
    py_files = sorted(pkg_dir.rglob("*.py"))
    layers: dict[str, tuple[int, int]] = {
        "streamlet.exceptions": (0, 0),
        "streamlet._route_key": (0, 0),
        "streamlet._helpers": (1, 0),
        "streamlet._node_path": (1, 1),
        "streamlet.spec": (1, 2),
        "streamlet._results": (2, 0),
        "streamlet.serializers.protocol": (2, 0),
        "streamlet.serializers.cloudpickle": (2, 0),
        "streamlet.serializers.json": (2, 0),
        "streamlet._context": (2, 1),
        "streamlet.serializers": (2, 1),
        "streamlet._concurrency": (3, 0),
        "streamlet.nodes": (4, 0),
        "streamlet.flow": (4, 1),
        "streamlet.compiler": (5, 0),
        "streamlet.executors.protocol": (5, 0),
        "streamlet.executors.local": (5, 0),
        "streamlet.executors": (5, 1),
        "streamlet.storage.protocol": (5, 0),
        "streamlet.storage.memory": (5, 0),
        "streamlet.storage": (5, 1),
        "streamlet.plugins.protocols": (6, 0),
        "streamlet.plugins.validation": (6, 0),
        "streamlet.plugins.timeout": (6, 0),
        "streamlet.plugins.retry": (6, 0),
        "streamlet.plugins.logging": (6, 0),
        "streamlet.plugins.tracker": (6, 0),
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
    assert len(py_files) == 34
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

    # Pure DIP guards: LocalRunner imports zero concrete middleware modules
    concrete_mws = {
        "streamlet.plugins",
        "streamlet.plugins.timeout",
        "streamlet.plugins.retry",
        "streamlet.plugins.logging",
        "streamlet.plugins.validation",
        "streamlet.plugins.tracker",
        "streamlet.plugins.checkpoint",
    }
    assert deps_by_mod["streamlet.runners.local"].isdisjoint(concrete_mws)
    assert "streamlet.storage" in deps_by_mod["streamlet.plugins.tracker"]
    assert "streamlet.storage" in deps_by_mod["streamlet.plugins.checkpoint"]


def test_all_34_modules_cold_import_cleanly() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet"
    mods = sorted(_dotted_module_name(pkg_dir, p) for p in pkg_dir.rglob("*.py"))
    assert len(mods) == 34
    for mod in mods:
        proc = subprocess.run(
            [sys.executable, "-W", "error", "-c", f"import {mod}"],
            capture_output=True,
            text=True,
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


def test_frozen_map_metadata_still_recursively_freezes_nested_dicts() -> None:
    nested_inner = {"x": 1}
    outer = FrozenMap({"a": nested_inner})
    captured: list[Any] = []

    @node(metadata=outer)
    def inspect_meta() -> None:
        captured.append(current_context().metadata)

    assert isinstance(inspect_meta.spec.metadata["a"], FrozenMap)
    assert inspect_meta.spec.metadata["a"]["x"] == 1

    Runtime().run_with(inspect_meta, metadata=outer)
    assert isinstance(captured[0]["a"], FrozenMap)
    nested_inner["x"] = 999
    assert inspect_meta.spec.metadata["a"]["x"] == 1
    assert captured[0]["a"]["x"] == 1
