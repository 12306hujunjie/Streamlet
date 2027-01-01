"""User usecase tests: Pydantic v2 validation engine and modern Python typing."""

from __future__ import annotations

import functools
import gc
import sys
import weakref
from dataclasses import dataclass
from typing import Annotated, Any, ForwardRef

import pytest
from pydantic import BaseModel, ConfigDict, Field

if sys.version_info >= (3, 11):
    from typing import Self as SelfType
else:
    from typing_extensions import Self as SelfType

from streamlet import Node, RetryPolicy, Runtime, node
from streamlet.exceptions import InputValidationError, OutputValidationError
from tests import _worker_fixtures as wf
from tests.conftest import ItemModel, ScoreModel


@dataclass
class DataBox:
    x: int


class _OpaqueHandle:
    def __init__(self, tag: str) -> None:
        self.tag = tag


@dataclass
class _StdDCWithCustom:
    handle: _OpaqueHandle
    count: int


@dataclass
class _ConfiguredDCWithCustom:
    __pydantic_config__ = ConfigDict(arbitrary_types_allowed=True)
    handle: _OpaqueHandle
    count: int


class _ArbBaseModel(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    handle: _OpaqueHandle
    count: int


@dataclass
class _SelfWidget:
    value: int

    @classmethod
    def from_value(cls, value: int) -> SelfType:
        return cls(value=value)

    def merge(self, other: SelfType) -> SelfType:
        return _SelfWidget(value=self.value + other.value)


_DEFAULT_BOX = DataBox(1)


def test_default_runtime_validates_inputs_outputs_annotated_and_varargs() -> None:
    @node
    def process(
        item: ItemModel,
        positive: Annotated[int, Field(gt=0)],
        *nums: int,
        box: Annotated[DataBox, "meta"] = _DEFAULT_BOX,
        **extras: int,
    ) -> ScoreModel:
        total = item.value + positive + sum(nums) + box.x + sum(extras.values())
        return {"score": total}  # type: ignore[return-value]

    rt = Runtime()
    out = rt.run(
        process, {"id": "a", "value": "10"}, "3", "2", "5", box={"x": "4"}, k="6"
    )
    assert isinstance(out, ScoreModel) and out.score == 30
    with pytest.raises(InputValidationError, match="positive"):
        rt.run(process, {"id": "a", "value": "10"}, -5)
    with pytest.raises(InputValidationError, match="nums"):
        rt.run(process, {"id": "a", "value": "10"}, 1, "bad")
    with pytest.raises(InputValidationError, match="extras"):
        rt.run(process, {"id": "a", "value": "10"}, 1, k="bad")


def test_default_self_healing_output_retry_and_hard_input_error() -> None:
    attempts = 0

    @node(
        retry=RetryPolicy(max_attempts=3, delay=0.0, retry_on=(OutputValidationError,))
    )
    def flaky_llm(x: int) -> ScoreModel:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return {"score": "bad-int"}  # type: ignore[return-value]
        return {"score": x * 10}  # type: ignore[return-value]

    rt = Runtime()
    out = rt.run(flaky_llm, "4")
    assert isinstance(out, ScoreModel) and out.score == 40 and attempts == 3

    in_calls = 0

    @node(retry=RetryPolicy(max_attempts=3, delay=0.0, retry_on=(Exception,)))
    def strict_in(x: int) -> int:
        nonlocal in_calls
        in_calls += 1
        return x

    with pytest.raises(InputValidationError):
        rt.run(strict_in, "not-an-int")
    assert in_calls == 0

    with pytest.raises(InputValidationError, match="Invalid arguments for node"):
        rt.run(strict_in, 1, 2)


def test_validation_disable_runtime_and_per_node_opt_out() -> None:
    @node(validate=False)
    def unchecked(x: int) -> int:
        return x

    @node
    def pass_int(x: int) -> int:
        return x

    assert Runtime(validate=False).run(pass_int, "raw") == "raw"
    assert Runtime().override(validate=False).run(pass_int, "raw") == "raw"
    assert Runtime().run(unchecked, "raw") == "raw"
    assert Runtime().run(pass_int.with_options(validate=False), "raw") == "raw"


def test_pep563_local_class_graceful_degradation_and_non_pep563_native() -> None:
    def build_local_pep563() -> Node[Any, Any]:
        class LocalPayload(BaseModel):
            v: int

        @node
        def use_local(p: LocalPayload, scale: int) -> Any:
            return (p, scale)

        return use_local

    rt = Runtime()
    assert rt.run(build_local_pep563(), "raw-payload", "3") == ("raw-payload", 3)
    with pytest.raises(InputValidationError, match="scale"):
        rt.run(build_local_pep563(), "raw-payload", "not-an-int")

    ns: dict[str, Any] = {}
    code_no563 = compile(
        "from pydantic import BaseModel\n"
        "from streamlet import node\n"
        "def make():\n"
        "    class LocalPayload(BaseModel):\n"
        "        v: int\n"
        "    @node\n"
        "    def use_local(p: LocalPayload, scale: int) -> int:\n"
        "        return p.v * scale\n"
        "    return use_local\n",
        "<no563>",
        "exec",
        dont_inherit=True,
    )
    exec(code_no563, ns)
    assert rt.run(ns["make"](), {"v": "4"}, "5") == 20


def test_pep695_generic_annotations() -> None:
    rt = Runtime()
    if sys.version_info >= (3, 12):
        source = (
            "from __future__ import annotations\n"
            "from streamlet import node\n"
            "@node\n"
            "def identity[T](x: T) -> T:\n"
            "    return x\n"
            "@node\n"
            "def bounded[T: int](x: T, scale: int) -> tuple[T, int]:\n"
            "    return x, scale\n"
        )
        ns: dict[str, Any] = {}
        exec(compile(source, "<pep695_test>", "exec"), ns)
        assert rt.run(ns["identity"], "hello") == "hello"
        assert rt.run(ns["bounded"], "3", "4") == (3, 4)
        with pytest.raises(InputValidationError):
            rt.run(ns["bounded"], "not-int", 1)


async def test_callable_matrix_p4_classes_methods_partial_and_unannotated() -> None:
    """Ported P4 callable matrix: sync, async, class, methods, partial, unannotated."""

    class PlainClass:
        def __init__(self, count: int, label: str = "ok") -> None:
            self.count = count
            self.label = label

    class EmptyClass:
        pass

    class Ops:
        factor = 3

        def __init__(self, bias: int) -> None:
            self.bias = bias

        @classmethod
        def cm(cls, x: int) -> int:
            return x * cls.factor

        @staticmethod
        def triple(x: int) -> int:
            return x * 3

        def add(self, x: int) -> int:
            return x + self.bias

        def __call__(self, x: int) -> int:
            return x * self.bias

    class SlottedCallable:
        __slots__ = ()

        def __call__(self, x: int) -> int:
            return x + 5

    class UnhashableCallable:
        __hash__ = None  # type: ignore[assignment]

        def __call__(self, x: int) -> int:
            return x + 7

    def add_pair(x: int, y: int = 1) -> int:
        return x + y

    @node
    def unannotated(x, y=1):  # type: ignore[no-untyped-def]
        return (x, y)

    rt = Runtime()
    inst = await rt.arun(node(PlainClass), "7")
    assert isinstance(inst, PlainClass) and inst.count == 7
    assert isinstance(await rt.arun(node(EmptyClass)), EmptyClass)
    assert await rt.arun(node(Ops.cm), "4") == 12
    assert await rt.arun(node(Ops(3).add), "4") == 7
    assert await rt.arun(node(Ops(3)), "4") == 12
    assert await rt.arun(node(staticmethod(Ops.triple)), "4") == 12
    assert await rt.arun(node(SlottedCallable()), "4") == 9
    assert await rt.arun(node(UnhashableCallable()), "4") == 11
    assert await rt.arun(node(functools.partial(add_pair, y=10)), "5") == 15
    marker = object()
    assert (await rt.arun(unannotated, marker))[0] is marker


def test_reflection_cache_weakref_gc_eviction_and_unhashable_annotations() -> None:
    rt = Runtime()
    refs: list[weakref.ref[Any]] = []

    def _run_one(idx: int) -> weakref.ref[Any]:
        def make(x: int) -> int:
            return x + idx

        assert rt.run(node(make, name=f"dyn_{idx}"), "1") == 1 + idx
        return weakref.ref(make)

    for idx in range(200):
        refs.append(_run_one(idx))
    gc.collect()
    assert all(ref() is None for ref in refs)

    @node
    def takes_unhashable(x: Annotated[int, {"meta": 1}]) -> int:
        return x + 1

    assert rt.run(takes_unhashable, "9") == 10
    with pytest.raises(InputValidationError):
        rt.run(takes_unhashable, "bad")

    def f_ref(x):  # type: ignore[no-untyped-def]
        return x

    f_ref.__annotations__ = {"x": ForwardRef("int"), "return": ForwardRef("int")}
    assert rt.run(node(name="f_ref")(f_ref), "17") == 17


def test_custom_field_structs_and_typing_self_graceful_handling() -> None:
    @node
    def use_bare_dc(item: _StdDCWithCustom) -> _StdDCWithCustom:
        return item

    @node
    def use_configured_dc(item: _ConfiguredDCWithCustom) -> _ConfiguredDCWithCustom:
        return item

    @node
    def use_arb_model(item: _ArbBaseModel) -> _ArbBaseModel:
        return item

    rt = Runtime()
    h = _OpaqueHandle("h1")
    raw_dc = _StdDCWithCustom(handle=h, count=42)
    assert rt.run(use_bare_dc, raw_dc) is raw_dc
    cfg_dc = rt.run(use_configured_dc, {"handle": h, "count": "42"})
    assert isinstance(cfg_dc, _ConfiguredDCWithCustom) and cfg_dc.count == 42
    arb_m = rt.run(use_arb_model, {"handle": h, "count": "9"})
    assert isinstance(arb_m, _ArbBaseModel) and arb_m.count == 9
    widget = rt.run(node(_SelfWidget.from_value), "7")
    assert isinstance(widget, _SelfWidget) and widget.value == 7
    assert rt.run(node(widget.merge), _SelfWidget(3)) == _SelfWidget(10)


def test_per_parameter_type_checking_forward_ref_degradation() -> None:
    rt = Runtime()
    out = rt.run(
        wf.partial_fwd_ref_node,
        {"item_id": "X1", "value": "10"},
        object(),
        "5",
    )
    assert isinstance(out, wf.JobItem) and out.value == 15

    with pytest.raises(InputValidationError, match="count"):
        rt.run(
            wf.partial_fwd_ref_node,
            {"item_id": "X1", "value": 10},
            object(),
            "not-an-int",
        )
    with pytest.raises(InputValidationError, match="item"):
        rt.run(
            wf.partial_fwd_ref_node,
            {"item_id": "X1", "value": "bad"},
            object(),
            5,
        )


def test_partial_typed_class_constructors_and_parenthesized_node_name() -> None:
    class Widget:
        def __init__(self, count: int, label: str) -> None:
            self.count = count
            self.label = label

    class Triple:
        def __init__(self, a: int, b: int, c: int) -> None:
            self.vals = (a, b, c)

    rt = Runtime()
    w = rt.run(node(functools.partial(Widget, 10)), "hi")
    assert isinstance(w, Widget) and w.count == 10 and w.label == "hi"

    t = rt.run(node(functools.partial(functools.partial(Triple, 1), 2)), "3")
    assert isinstance(t, Triple) and t.vals == (1, 2, 3)

    @node(name="calc(v2)")
    def calc(x: int) -> int:
        return x * 2

    with pytest.raises(InputValidationError) as err_info:
        rt.run(calc, "not-an-int")
    assert err_info.value.node_name == "calc(v2)"

    fb_rec = rt.run(calc.with_fallback(lambda err: err), "not-an-int")
    assert fb_rec.node_name == "calc(v2)"
