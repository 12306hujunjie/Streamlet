"""Step contracts, StepPath bijection, Route keys, public exports, and DAG guards."""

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
import streamlet.compiler as compiler_mod
import streamlet.exceptions as exceptions_mod
import streamlet.flow as flow_mod
import streamlet.plugins as plugins_mod
import streamlet.plugins.context as plugins_context_mod
import streamlet.plugins.outcomes as plugins_outcomes_mod
import streamlet.plugins.protocols as plugins_protocols_mod
import streamlet.runner as runner_mod
import streamlet.runtime as runtime_mod
import streamlet.steps as steps_mod
import streamlet.validation as validation_mod
from streamlet import (
    CAUGHT_ERROR,
    ErrorRecord,
    Flow,
    FlowDefinitionError,
    RoutingError,
    Runtime,
    current_context,
    node,
)
from streamlet.compiler import compile_flow, to_static_path
from streamlet.flow import custom_step
from streamlet.plugins import (
    NO_PIPE,
    ExtensionContext,
    FlowContext,
    NodeCall,
    NodeContext,
)
from streamlet.steps import (
    AliasStep,
    BoundStep,
    CatchStep,
    CustomStep,
    EachStep,
    LoopStep,
    NodeSpec,
    NodeStep,
    OutputRef,
    ParallelStep,
    RouteStep,
    SafeStep,
    SequenceStep,
    extract_subflow_step,
    format_step_path,
    parse_step_path,
    structure_hash,
    walk_steps,
)
from tests import _worker_fixtures as wf


def test_public_steps_deep_freezing_tuple_normalization_and_walk() -> None:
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
    custom = CustomStep(kind="k", name="n", config=raw_meta)
    raw_meta["items"].append(99)
    raw_meta["nested"]["k"].append(99)
    raw_meta["s"].add(99)
    assert spec.metadata["items"] == (1, 2)
    assert spec.metadata["nested"]["k"] == (3,)
    assert spec.metadata["s"] == frozenset({4})
    assert spec.metadata["buf"] == b"hi"
    assert custom.config["items"] == (1, 2)
    assert hash(spec) == hash(copy.deepcopy(spec))
    assert hash(custom) == hash(copy.deepcopy(custom))

    # Nested mutable mapping inside FrozenMap is frozen recursively
    nested_fm = FrozenMap({"a": FrozenMap({"b": {"c": 1}, "items": [1, 2]})})
    fc = FlowContext("r", "f", NodeContext("/@n"), metadata=nested_fm)
    assert isinstance(fc.metadata["a"]["b"], FrozenMap)
    assert isinstance(fc.metadata["a"]["items"], list)

    # BoundStep.kwargs keeps caller types & list inputs normalize to immutable tuples
    lock = threading.Lock()
    ns = NodeStep(spec)
    assert extract_subflow_step(ns) is ns
    assert extract_subflow_step(123) is None
    bound = BoundStep(ns, args=([1, 2],), kwargs={"items": [3, 4], "lock": lock})
    assert isinstance(bound.kwargs, FrozenMap) and isinstance(
        bound.kwargs["items"], list
    )
    assert bound.kwargs["lock"] is lock and isinstance(hash(bound), int)

    par_list = [ns, ns]
    par_step = ParallelStep(branches=par_list)  # type: ignore[arg-type]
    par_list.clear()
    assert isinstance(par_step.branches, tuple) and len(par_step.branches) == 2

    route_list = [[1, ns], [2, ns]]
    route_step = RouteStep(branches=route_list)  # type: ignore[arg-type]
    route_list.clear()
    assert route_step.branches == ((1, ns), (2, ns))

    ext_list = [ns]
    custom_with_children = CustomStep(kind="k", name="n", children=ext_list)  # type: ignore[arg-type]
    ext_list.clear()
    assert len(custom_with_children.children) == 1

    call = NodeCall("r", "f", "/@m", spec, args=[1, 2])  # type: ignore[arg-type]
    assert call.args == (1, 2) and isinstance(call.args, tuple)

    async def _dummy_eval(index: int, pipe_override: Any = NO_PIPE) -> Any:
        return index

    ext_ctx = ExtensionContext(
        step=CustomStep("k", "n"),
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

    full_step = SequenceStep(
        (
            AliasStep("n", BoundStep(ns, args=(1,), kwargs={"k": CAUGHT_ERROR})),
            ParallelStep((ns, ns)),
            EachStep(body=ns, concurrency=2),
            RouteStep(branches=((1, ns),), default=ns),
            CatchStep(primary=ns, handlers=(((ValueError,), ns),), default=ns),
            SafeStep(ns),
            LoopStep(body=ns, max_steps=2),
            CustomStep("k", "e", children=(ns,)),
        )
    )
    assert len(list(walk_steps(full_step))) >= 15


def test_public_steps_and_plugins_construction_boundary_guards() -> None:
    spec = NodeSpec(id="m.ok", name="m", fn=lambda x: x, is_async=False)
    ns = NodeStep(spec)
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
            custom_step("k", "n", config=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            FlowContext("r", "f", NodeContext("/@n"), metadata=bad_map)  # type: ignore[arg-type]

    with pytest.raises(FlowDefinitionError):
        SequenceStep(steps=())
    with pytest.raises(FlowDefinitionError):
        ParallelStep(branches=())
    with pytest.raises(FlowDefinitionError):
        RouteStep(branches=(), default=None)
    with pytest.raises(FlowDefinitionError):
        CatchStep(primary=ns, handlers=(), default=None)
    with pytest.raises(FlowDefinitionError):
        CatchStep(primary=ns, handlers=(((BaseException,), ns),))  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        LoopStep(body=ns, max_steps=0)
    with pytest.raises(FlowDefinitionError):
        LoopStep(body=ns, max_steps=2, until=123)  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        AliasStep(alias=" ", step=ns)
    with pytest.raises(FlowDefinitionError):
        AliasStep(alias=123, step=ns)  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        CustomStep(kind=" ", name="x")
    with pytest.raises(FlowDefinitionError):
        CustomStep(kind=123, name="x")  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        CustomStep(kind="k", name=" ")
    with pytest.raises(FlowDefinitionError):
        CustomStep(kind="k", name="n", pipe_out="bad")  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        CustomStep(kind="k", name="n", child_pipe="bad")  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError, match=r"wrap with alias\('name', flow\)"):
        OutputRef(SequenceStep((ns, ns)))
    with pytest.raises(FlowDefinitionError) as comp_exc:
        compile_flow(NodeStep(NodeSpec("b.int", "int", int, False)))
    assert comp_exc.value.node_name == "int"


def test_step_path_bijection_and_static_path_normalization() -> None:
    assert format_step_path(()) == "/"
    assert parse_step_path("/") == ()

    @node(name="my step/v1 100%")
    def escaped_step() -> str:
        return current_context().node.path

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
    with pytest.raises(FlowDefinitionError):
        format_step_path(("bad/seg",))
    with pytest.raises(FlowDefinitionError):
        format_step_path(["s0"])  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        format_step_path((123,))  # type: ignore[arg-type]
    with pytest.raises(FlowDefinitionError):
        parse_step_path("no-leading-slash")
    with pytest.raises(FlowDefinitionError):
        parse_step_path("/a//b")
    with pytest.raises(FlowDefinitionError):
        parse_step_path(123)  # type: ignore[arg-type]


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
            RouteStep(branches=((bad_key, leaf.step),))

    def sample_fn() -> int:
        return 1

    class Holder:
        def method(self) -> int:
            return 2

    dc_key = TagKey(tags=frozenset({"b", "a"}), meta=FrozenMap({"y": 2, "x": 1}))
    rich_route = RouteStep(
        branches=(
            (Decimal("1.5"), leaf.step),
            (complex(1.0, 2.0), leaf.step),
            (float("inf"), leaf.step),
            (None, leaf.step),
            (b"\x01\x02", leaf.step),
            ((), leaf.step),
            ((1,), leaf.step),
            ([], leaf.step),
            (frozenset(), leaf.step),
            (set(), leaf.step),
            ({1, 2}, leaf.step),
            ({"b": 2, "a": 1}, leaf.step),
            (Color.RED, leaf.step),
            (Code.OK, leaf.step),
            (Perm.R | Perm.W, leaf.step),
            (dc_key, leaf.step),
            (sample_fn, leaf.step),
            (Holder().method, leaf.step),
            (Holder, leaf.step),
        )
    )
    assert structure_hash(rich_route) == structure_hash(rich_route)

    # RoutingError formats unmatched rich keys deterministically without 0x addresses
    miss_route = Flow(RouteStep(branches=(("only", leaf.step),)))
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

    assert RouteStep(branches=((True, leaf.step),)) != RouteStep(
        branches=((1, leaf.step),)
    )
    assert (RouteStep(branches=((True, leaf.step),)) == "not-a-route") is False
    assert RouteStep(branches=(((True, "a"), leaf.step),)) != RouteStep(
        branches=(((1, "a"), leaf.step),)
    )
    assert RouteStep(branches=((frozenset({True}), leaf.step),)) != RouteStep(
        branches=((frozenset({1}), leaf.step),)
    )
    assert RouteStep(branches=((frozenset({1}), leaf.step),)) != RouteStep(
        branches=((frozenset({1, 2}), leaf.step),)
    )
    assert RouteStep(branches=((FrozenMap({"a": True}), leaf.step),)) != RouteStep(
        branches=((FrozenMap({"a": 1}), leaf.step),)
    )
    assert RouteStep(branches=((FrozenMap({"a": 1}), leaf.step),)) != RouteStep(
        branches=((FrozenMap({"a": 1, "b": 2}), leaf.step),)
    )
    assert RouteStep(branches=(([True, 1], leaf.step),)) != RouteStep(
        branches=(([1, 1], leaf.step),)
    )
    assert RouteStep(branches=(([True, 1], leaf.step),)) != RouteStep(
        branches=(((True, 1), leaf.step),)
    )
    assert RouteStep(branches=((Box(True, note="a"), leaf.step),)) == RouteStep(
        branches=((Box(True, note="b"), leaf.step),)
    )
    assert RouteStep(branches=((Box(True), leaf.step),)) != RouteStep(
        branches=((Box(1), leaf.step),)
    )
    assert RouteStep(branches=((Box(True), leaf.step),)) != RouteStep(
        branches=((OtherBox(True), leaf.step),)
    )

    rt = Runtime()
    r_set = Flow(
        SequenceStep(
            (
                identity.step,
                RouteStep(
                    branches=(
                        (frozenset({True}), leaf("bool-set").step),
                        (frozenset({1}), leaf("int-set").step),
                    )
                ),
            )
        )
    )
    assert rt.run(r_set, frozenset({True})) == "bool-set"
    assert rt.run(r_set, frozenset({1})) == "int-set"
    assert rt.run(r_set, {True}) == "bool-set"

    r_map = Flow(
        SequenceStep(
            (
                identity.step,
                RouteStep(
                    branches=(
                        (FrozenMap({"a": True}), leaf("bool-map").step),
                        (FrozenMap({"a": 1}), leaf("int-map").step),
                    )
                ),
            )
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
    assert len(compiler_mod.__all__) == 5
    assert len(plugins_mod.__all__) == 20
    assert len(validation_mod.__all__) == 4
    assert len(runner_mod.__all__) == 6
    assert len(runtime_mod.__all__) == 2
    assert len(flow_mod.__all__) == 10
    assert len(steps_mod.__all__) == 27
    assert plugins_outcomes_mod.__all__ == ["ErrorRecord", "Result"]
    assert plugins_protocols_mod.__all__ == [
        "ExtensionHandler",
        "FlowRunner",
        "Middleware",
        "NodeExecutor",
    ]
    assert len(plugins_context_mod.__all__) == 11
    assert set(plugins_mod.__all__) == (
        set(plugins_outcomes_mod.__all__)
        | set(plugins_context_mod.__all__)
        | set(plugins_protocols_mod.__all__)
        | {"EMPTY_MAPPING", "dumps", "loads"}
    )

    assert not hasattr(runner_mod, "toggle_validation_middleware")
    assert "freeze_mapping" not in steps_mod.__all__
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

    with pytest.raises(FlowDefinitionError, match="Flow expects a FlowStep"):
        Flow("bad")  # type: ignore[arg-type]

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


def _inspect_module_purity(
    py_file: Path, mod: str, actual_mods: set[str]
) -> tuple[set[str], int]:
    forbidden_imports = ("asyncio", "pydantic_core", "typing_extensions")
    forbidden_tokens = ("<locals>", "__tracebackhide__")
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    if mod.startswith("streamlet._middlewares"):
        _assert_no_dunder_all(mod, tree)
    deps: set[str] = set()
    guards = 0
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
        elif isinstance(ast_node, ast.Call):
            if (
                isinstance(ast_node.func, ast.Name)
                and ast_node.func.id == "assert_all_step_types_covered"
            ) or (
                isinstance(ast_node.func, ast.Attribute)
                and ast_node.func.attr == "assert_all_step_types_covered"
            ):
                guards += 1
            if (
                isinstance(ast_node.func, ast.Call)
                and isinstance(ast_node.func.func, ast.Attribute)
                and ast_node.func.func.attr == "get_cancelled_exc_class"
            ):
                raise AssertionError(
                    f"Forbidden get_cancelled_exc_class() call in {py_file}"
                )
    return deps, guards


def test_architecture_21_file_dag_layers_and_purity() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "streamlet"
    py_files = sorted(pkg_dir.rglob("*.py"))
    layers: dict[str, tuple[int, int]] = {
        "streamlet.exceptions": (0, 0),
        "streamlet._route_key": (0, 0),
        "streamlet._helpers": (1, 0),
        "streamlet._step_ops": (2, 0),
        "streamlet.steps": (2, 1),
        "streamlet.compiler": (3, 0),
        "streamlet.plugins.outcomes": (4, 0),
        "streamlet.plugins.context": (4, 1),
        "streamlet.plugins.protocols": (4, 2),
        "streamlet.plugins": (4, 3),
        "streamlet.validation": (5, 0),
        "streamlet._concurrency": (5, 0),
        "streamlet._middlewares.timeout": (6, 0),
        "streamlet._middlewares.retry": (6, 0),
        "streamlet._middlewares.logging": (6, 0),
        "streamlet._middlewares": (6, 1),
        "streamlet._evaluator": (7, 0),
        "streamlet.runner": (7, 1),
        "streamlet.runtime": (8, 0),
        "streamlet.flow": (9, 0),
        "streamlet": (10, 0),
    }
    actual_mods = {_dotted_module_name(pkg_dir, p) for p in py_files}
    assert actual_mods == set(layers)
    assert len(py_files) == 21
    top_level_units = {m.split(".")[1] for m in actual_mods if m != "streamlet"} | {
        "streamlet"
    }
    assert len([m for m in top_level_units if m.startswith("_")]) == 6
    assert len([m for m in top_level_units if not m.startswith("_")]) == 9

    dispatch_guards = 0
    for py_file in py_files:
        mod = _dotted_module_name(pkg_dir, py_file)
        deps, guards = _inspect_module_purity(py_file, mod, actual_mods)
        dispatch_guards += guards
        for dep in deps:
            assert layers[dep] < layers[mod], (
                f"Layer violation: {mod} (L{layers[mod]}) imports "
                f"{dep} (L{layers[dep]})"
            )
    assert dispatch_guards == 4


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

    # NodeSpec metadata recursively freezes nested dict inside FrozenMap
    assert isinstance(inspect_meta.spec.metadata["a"], FrozenMap)
    assert inspect_meta.spec.metadata["a"]["x"] == 1

    # Runtime.run_with metadata recursively freezes nested dict inside FrozenMap
    Runtime().run_with(inspect_meta, metadata=outer)
    assert isinstance(captured[0]["a"], FrozenMap)
    nested_inner["x"] = 999
    assert inspect_meta.spec.metadata["a"]["x"] == 1
    assert captured[0]["a"]["x"] == 1
