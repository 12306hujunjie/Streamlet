"""User usecase tests: minimal PydanticValidationMiddleware and modern Python typing."""

from __future__ import annotations

import functools
import gc
import sys
import weakref
from dataclasses import dataclass
from typing import Annotated, Any, ForwardRef, NamedTuple

import pytest
from pydantic import BaseModel, ConfigDict, Field

if sys.version_info >= (3, 11):
    from typing import Self as SelfType
else:
    from typing_extensions import Self as SelfType

if sys.version_info >= (3, 12):
    from typing import TypedDict
else:
    from typing_extensions import TypedDict

from streamlet import Node, RetryPolicy, Runtime, node
from streamlet.exceptions import InputValidationError, OutputValidationError
from streamlet.plugins import PydanticValidationMiddleware
from streamlet.plugins.validation import (
    _clear_validation_cache as clear_validation_cache,
)
from streamlet.plugins.validation import _get_validator as get_type_adapter
from streamlet.runtime import default_middlewares
from streamlet.serializers import dumps, loads
from tests import _worker_fixtures as wf
from tests.conftest import ItemModel, ScoreModel


class DictSchema(TypedDict):
    tag: str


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


class _ForwardItem(BaseModel):
    x: int


class _ForwardNamedTuple(NamedTuple):
    a: _ForwardItem
    b: int


class _ForwardOnlyNew:
    a: _ForwardItem
    b: int

    def __new__(cls, a: _ForwardItem, b: int) -> _ForwardOnlyNew:
        inst = super().__new__(cls)
        inst.a = a
        inst.b = b
        return inst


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
    assert get_type_adapter(Any) is None
    assert get_type_adapter(object) is None
    assert get_type_adapter(_StdDCWithCustom) is None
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


def test_validation_disable_metadata_opt_out_and_validate_outputs_false() -> None:
    @node(metadata={"validate": False})
    def unchecked(x: int) -> int:
        return x

    @node
    def pass_int(x: int) -> int:
        return x

    @node
    def loose_out(x: int) -> int:
        return "not-int"  # type: ignore[return-value]

    assert Runtime(validate=False).run(pass_int, "raw") == "raw"
    assert (
        Runtime()
        .override(middlewares=default_middlewares(validate=False))
        .run(pass_int, "raw")
        == "raw"
    )
    assert Runtime().run(unchecked, "raw") == "raw"

    rt_in_only = Runtime(
        middlewares=[PydanticValidationMiddleware(validate_outputs=False)]
    )
    assert rt_in_only.run(loose_out, "3") == "not-int"
    with pytest.raises(TypeError, match="validate_outputs must be a bool"):
        PydanticValidationMiddleware(validate_outputs="false")  # type: ignore[arg-type]


def test_pep563_local_class_graceful_degradation_and_non_pep563_native() -> None:
    clear_validation_cache()

    def build_local_pep563() -> Node[Any, Any]:
        class LocalPayload(BaseModel):
            v: int

        @node
        def use_local(p: LocalPayload, scale: int) -> Any:
            return (p, scale)

        return use_local

    rt = Runtime()
    # Under PEP 563, per-parameter fallback skips broken LocalPayload while
    # STILL validating resolvable parameters like `scale: int`!
    assert rt.run(build_local_pep563(), "raw-payload", "3") == ("raw-payload", 3)
    with pytest.raises(InputValidationError, match="scale"):
        rt.run(build_local_pep563(), "raw-payload", "not-an-int")

    # Without PEP 563, factory-local BaseModel validates and coerces natively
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


def test_pep695_generic_and_cloudpickled_closure_annotations() -> None:
    clear_validation_cache()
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

    bonus = 5

    @node
    def score_item(item: ItemModel) -> ScoreModel:
        return {"score": item.value + bonus}  # type: ignore[return-value]

    restored = loads(dumps(score_item))
    out = rt.run(restored, {"id": "cp-1", "value": "12"})
    assert isinstance(out, ScoreModel) and out.score == 17
    with pytest.raises(InputValidationError) as in_err:
        rt.run(restored, {"id": "cp-1", "value": "not-int"})
    assert in_err.value.node_name == "score_item"


async def test_callable_reflection_classes_methods_callables_and_wrappers() -> None:
    class PlainClass:
        def __init__(self, count: int, label: str = "ok") -> None:
            self.count = count
            self.label = label

    class EmptyClass:
        pass

    class Ops:
        def __init__(self, bias: int) -> None:
            self.bias = bias

        def add(self, x: int) -> int:
            return x + self.bias

        def __call__(self, x: int) -> int:
            return x * self.bias

        @staticmethod
        def triple(x: int) -> int:
            return x * 3

    class SlottedCallable:
        __slots__ = ()

        def __call__(self, x: int) -> int:
            return x + 5

    class UnhashableCallable:
        __hash__ = None  # type: ignore[assignment]

        def __call__(self, x: int) -> int:
            return x + 7

    def target_fn(x: int) -> int:
        return x + 100

    class WrappedCallable:
        def __init__(self) -> None:
            functools.update_wrapper(self, target_fn)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return target_fn(*args, **kwargs)

    @node
    def unannotated(x, y):  # type: ignore[no-untyped-def]
        return (x, y)

    rt = Runtime()
    inst = await rt.arun(node(PlainClass), "7")
    assert isinstance(inst, PlainClass) and inst.count == 7
    assert isinstance(await rt.arun(node(EmptyClass)), EmptyClass)
    assert await rt.arun(node(Ops(3).add), "4") == 7
    assert await rt.arun(node(Ops(3)), "4") == 12
    assert await rt.arun(node(staticmethod(Ops.triple)), "4") == 12
    assert await rt.arun(node(SlottedCallable()), "4") == 9
    assert await rt.arun(node(UnhashableCallable()), "4") == 11
    assert await rt.arun(node(WrappedCallable()), "5") == 105
    assert await rt.arun(unannotated, "a", 1) == ("a", 1)
    with pytest.raises(InputValidationError):
        await rt.arun(unannotated, "only-one")

    nt_res = await rt.arun(node(_ForwardNamedTuple), {"x": "5"}, "10")
    assert isinstance(nt_res, _ForwardNamedTuple) and nt_res.a.x == 5
    new_res = await rt.arun(node(_ForwardOnlyNew), {"x": "7"}, "12")
    assert isinstance(new_res, _ForwardOnlyNew) and new_res.a.x == 7


def test_reflection_cache_weakref_gc_eviction_and_unhashable_annotations() -> None:
    clear_validation_cache()
    rt = Runtime()
    refs: list[weakref.ref[Any]] = []

    def _run_one(idx: int) -> weakref.ref[Any]:
        class DynBox:
            pass

        default_inst = DynBox()

        def make(x: int, sentinel: Any = default_inst) -> Any:
            assert isinstance(x, int)
            return sentinel

        make.__annotations__ = {"x": int, "sentinel": Any, "return": DynBox}
        DynBox.make = staticmethod(make)  # type: ignore[attr-defined]
        out = rt.run(node(name=f"dyn_box_{idx}")(DynBox.make), "1")
        assert isinstance(out, DynBox)
        return weakref.ref(DynBox)

    for idx in range(1100):
        refs.append(_run_one(idx))
    gc.collect()
    assert all(ref() is None for ref in refs[:50])
    clear_validation_cache()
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
    assert get_type_adapter(SelfType) is None
    widget = rt.run(node(_SelfWidget.from_value), "7")
    assert isinstance(widget, _SelfWidget) and widget.value == 7
    assert rt.run(node(widget.merge), _SelfWidget(3)) == _SelfWidget(10)


def test_per_parameter_type_checking_forward_ref_degradation() -> None:
    clear_validation_cache()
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
