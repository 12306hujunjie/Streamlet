"""User usecase tests: Pydantic type validation and modern Python typing."""

from __future__ import annotations

import functools
import gc
import sys
import threading
import warnings
import weakref
from collections.abc import Generator, Iterable, Iterator
from dataclasses import dataclass
from typing import (
    Annotated,
    Any,
    Final,
    ForwardRef,
    Generic,
    NamedTuple,
    NewType,
    Protocol,
    TypeVar,
)

import anyio
import pytest
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainValidator,
    WrapValidator,
)
from typing_extensions import TypeAliasType
from typing_extensions import TypedDict as ExtTypedDict

if sys.version_info >= (3, 11):
    from typing import Self as SelfType
else:
    from typing_extensions import Self as SelfType

if sys.version_info >= (3, 12):
    from typing import TypedDict
else:
    from typing_extensions import TypedDict

from streamlet import Flow, Node, RetryPolicy, Runtime, current_context, node
from streamlet.exceptions import InputValidationError, OutputValidationError
from streamlet.plugins import NodeCall
from streamlet.plugins.validation import PydanticValidationMiddleware
from streamlet.plugins.validation import (
    _clear_validation_cache as clear_validation_cache,
)
from streamlet.plugins.validation import _get_validator as get_type_adapter
from streamlet.plugins.validation import _validate_value as validate_value
from streamlet.serializers import dumps, loads
from streamlet.spec import NodeSpec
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


class _StdTDWithCustom(TypedDict):
    handle: _OpaqueHandle
    count: int


class _ConfiguredTDWithCustom(TypedDict):
    __pydantic_config__ = ConfigDict(arbitrary_types_allowed=True)  # type: ignore[misc]
    handle: _OpaqueHandle
    count: int


class _ArbBaseModel(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    handle: _OpaqueHandle
    count: int


class _ExtTDPlain(ExtTypedDict):
    count: int


@dataclass
class _SelfWidget:
    value: int

    @classmethod
    def from_value(cls, value: int) -> SelfType:
        return cls(value=value)

    def merge(self, other: SelfType) -> SelfType:
        return _SelfWidget(value=self.value + other.value)


class _CustomIntIter(Iterator[int]):
    def __init__(self, items: Iterable[int], *, label: str) -> None:
        self._inner = iter(items)
        self.label = label

    def __next__(self) -> int:
        return next(self._inner)


_TItem = TypeVar("_TItem")


class _TaggedIter(Iterator[int]):
    def __init__(self, items: Iterable[int], *, tag: str = "init") -> None:
        self._items = [int(v) for v in items]
        self._idx = 0
        self.tag = tag

    def peek(self) -> int | None:
        return self._items[self._idx] if self._idx < len(self._items) else None

    def __next__(self) -> int:
        if self._idx >= len(self._items):
            raise StopIteration
        val = self._items[self._idx]
        self._idx += 1
        return val


class _GenericIter(Generic[_TItem], Iterator[_TItem]):
    def __init__(self, items: Iterable[_TItem], *, tag: str = "gen") -> None:
        self._items = list(items)
        self._idx = 0
        self.tag = tag

    def peek(self) -> _TItem | None:
        return self._items[self._idx] if self._idx < len(self._items) else None

    def __next__(self) -> _TItem:
        if self._idx >= len(self._items):
            raise StopIteration
        val = self._items[self._idx]
        self._idx += 1
        return val


class _CustomIterModel(BaseModel):
    items: list[int]
    cursor: int = 0
    tag: str = "model"

    def peek(self) -> int | None:
        return self.items[self.cursor] if self.cursor < len(self.items) else None

    def __iter__(self) -> _CustomIterModel:  # type: ignore[override]
        return self

    def __next__(self) -> int:
        if self.cursor >= len(self.items):
            raise StopIteration
        val = self.items[self.cursor]
        self.cursor += 1
        return val


@dataclass
class _IterDC:
    items: list[int]
    cursor: int = 0
    tag: str = "dc"

    def peek(self) -> int | None:
        return self.items[self.cursor] if self.cursor < len(self.items) else None

    def __iter__(self) -> _IterDC:
        return self

    def __next__(self) -> int:
        if self.cursor >= len(self.items):
            raise StopIteration
        val = self.items[self.cursor]
        self.cursor += 1
        return val


def _coerce_tagged_iter(value: Any) -> Any:
    if isinstance(value, list):
        return _TaggedIter(value, tag="from-list")
    return value


def _retag_iter(value: _TaggedIter) -> _TaggedIter:
    return _TaggedIter(list(value), tag=f"{value.tag}+after")


def _coerce_generic_int_iter(value: Any) -> Any:
    if isinstance(value, list):
        return _GenericIter([int(v) for v in value], tag="generic-list")
    return value


_BeforeTagged = Annotated[_TaggedIter, BeforeValidator(_coerce_tagged_iter)]
_AfterTagged = Annotated[_TaggedIter, AfterValidator(_retag_iter)]
_UnionModelOrIter = Annotated[
    _CustomIterModel | Iterable[int], Field(union_mode="left_to_right")
]
_UnionBeforeOrIter = Annotated[
    _BeforeTagged | Iterable[int], Field(union_mode="left_to_right")
]
_UnionGenericOrIter = Annotated[
    Annotated[_GenericIter[int], BeforeValidator(_coerce_generic_int_iter)]
    | Iterable[int],
    Field(union_mode="left_to_right"),
]
_UnionDictOrIter = Annotated[
    DictSchema | Iterable[int], Field(union_mode="left_to_right")
]
_IntStreamNT = NewType("_IntStreamNT", Iterable[int])
_IterModelNT = NewType("_IterModelNT", _CustomIterModel)
_UnionNewTypeModelOrIter = Annotated[
    _IterModelNT | Iterable[int], Field(union_mode="left_to_right")
]
_TBoundIter = TypeVar("_TBoundIter", bound=Iterable[int])
_TConstrainedIter = TypeVar("_TConstrainedIter", Iterable[int], str)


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


def test_default_runtime_validates_inputs_outputs_and_varargs() -> None:
    @node
    def process(
        item: ItemModel,
        *nums: int,
        box: Annotated[DataBox, "meta"] = _DEFAULT_BOX,
        **extras: int,
    ) -> ScoreModel:
        return {"score": item.value + sum(nums) + box.x + sum(extras.values())}  # type: ignore[return-value]

    rt = Runtime()
    out = rt.run(process, {"id": "a", "value": "10"}, "2", "3", box={"x": "4"}, k="5")
    assert isinstance(out, ScoreModel) and out.score == 24

    assert validate_value({"tag": "ok"}, DictSchema) == {"tag": "ok"}
    assert get_type_adapter(Any) is None
    assert get_type_adapter(object) is None
    assert get_type_adapter(_StdDCWithCustom) is None


def test_reflection_cache_has_zero_gc_leak_for_dynamic_callables() -> None:
    clear_validation_cache()
    rt = Runtime()

    def _run_dynamic() -> tuple[
        weakref.ref[Any],
        weakref.ref[Any],
        weakref.ref[Any],
        weakref.ref[Any],
    ]:
        offset = 10

        @node
        def local_closure(x: int) -> int:
            return x + offset

        class LocalClass:
            def __init__(self, x: int) -> None:
                self.x = x

        class LocalCallable:
            def __call__(self, x: int) -> int:
                return x * 2

        class SelfRefClass:
            def __init__(self, other: SelfType) -> None:
                self.other = other

        class SlottedCallable:
            __slots__ = ()

            def __call__(self, x: int) -> int:
                return x + 5

        inst = LocalCallable()
        slotted = SlottedCallable()
        seed_self = object.__new__(SelfRefClass)
        assert rt.run(local_closure, "1") == 11
        assert rt.run(local_closure, "2") == 12
        assert isinstance(rt.run(node(LocalClass), "3"), LocalClass)
        assert rt.run(node(name="lc")(inst), "4") == 8
        assert isinstance(rt.run(node(SelfRefClass), seed_self), SelfRefClass)
        assert rt.run(node(name="slotted")(slotted), "5") == 10
        return (
            weakref.ref(local_closure.fn),
            weakref.ref(LocalClass),
            weakref.ref(inst),
            weakref.ref(SelfRefClass),
        )

    closure_ref, cls_ref, inst_ref, self_cls_ref = _run_dynamic()
    gc.collect()
    assert closure_ref() is None
    assert cls_ref() is None
    assert inst_ref() is None
    clear_validation_cache()
    gc.collect()
    assert self_cls_ref() is None


def test_reflection_cache_bounded_lru_evicts_transitive_reference_cycles() -> None:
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

    for idx in range(1300):
        refs.append(_run_one(idx))

    gc.collect()
    assert all(ref() is None for ref in refs[:200])

    clear_validation_cache()
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_reflection_lock_reentrant_under_aggressive_cyclic_gc() -> None:
    clear_validation_cache()
    rt = Runtime()
    old_thresholds = gc.get_threshold()
    try:
        gc.set_threshold(1, 1, 1)
        for idx in range(60):

            class CyclicCallable:
                peer: Any = None
                offset: int = idx

                def __call__(self, x: int) -> int:
                    return x + self.offset

            inst = CyclicCallable()
            CyclicCallable.peer = inst
            inst.peer = CyclicCallable
            assert rt.run(node(name=f"cyc_{idx}")(inst), "1") == 1 + idx
    finally:
        gc.set_threshold(*old_thresholds)
        clear_validation_cache()


def test_reflection_lock_no_deadlock_on_sync_refcount_eviction() -> None:
    clear_validation_cache()
    rt = Runtime()

    def _register_held_pair(idx: int) -> tuple[Any, weakref.ref[Any]]:
        class TargetCallable:
            async def __call__(self, x: int) -> int:
                return x + 1

        target = TargetCallable()
        assert rt.run(node(name=f"held_target_{idx}")(target), "1") == 2

        async def holder(x: int, _held: Any = target) -> int:
            return x

        assert rt.run(node(name=f"held_holder_{idx}")(holder), "2") == 2
        holder.__defaults__ = (None,)
        return holder, weakref.ref(target)

    holder_clear, target_clear_ref = _register_held_pair(0)
    assert target_clear_ref() is not None
    clear_validation_cache()
    assert target_clear_ref() is None
    assert rt.run(node(name="after_clear")(holder_clear), 3) == 3

    holder_lru, target_lru_ref = _register_held_pair(1)
    assert target_lru_ref() is not None
    keep_alive: list[Any] = [holder_lru]
    for idx in range(1050):

        async def _filler(x: int, _offset: int = idx) -> int:
            return x + _offset

        keep_alive.append(_filler)
        assert rt.run(node(name=f"lru_filler_{idx}")(_filler), "1") == 1 + idx
    assert target_lru_ref() is None
    clear_validation_cache()


def test_default_self_healing_output_retry_and_hard_input_error() -> None:
    attempts = 0

    @node(
        retry=RetryPolicy(
            max_attempts=3, delay_seconds=0.0, retry_on=(OutputValidationError,)
        )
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

    @node(retry=RetryPolicy(max_attempts=3, delay_seconds=0.0, retry_on=(Exception,)))
    def strict_in(x: int) -> int:
        nonlocal in_calls
        in_calls += 1
        return x

    with pytest.raises(InputValidationError):
        rt.run(strict_in, "not-an-int")
    assert in_calls == 0

    with pytest.raises(InputValidationError, match="Invalid arguments for node"):
        rt.run(strict_in, 1, 2)


def test_validation_disable_opt_out_and_subflow_bypass() -> None:
    @node(metadata={"validate": False})
    def unchecked(x: int) -> int:
        return x

    @node
    def leaf() -> int:
        return int(current_context().state.get_sync("x", 0)) + 1

    @node
    def make_subflow(x: int) -> Flow[int]:
        current_context().state.set_sync("x", x)
        return leaf

    @node
    def pass_int(x: int) -> int:
        return x

    @node
    def loose_out(x: int) -> int:
        return "not-int"  # type: ignore[return-value]

    assert Runtime(validate=False).run(pass_int, "raw") == "raw"
    assert Runtime().override(validate=False).run(pass_int, "raw") == "raw"

    rt = Runtime(middlewares=[PydanticValidationMiddleware()])
    assert rt.run(unchecked, "raw") == "raw"
    assert rt.run(make_subflow, "5") == 6

    rt_in_only = Runtime(
        middlewares=[PydanticValidationMiddleware(validate_outputs=False)]
    )
    assert rt_in_only.run(loose_out, "3") == "not-int"

    with pytest.raises(TypeError, match="validate_outputs must be a bool"):
        PydanticValidationMiddleware(validate_outputs="false")  # type: ignore[arg-type]


def test_dataclass_and_annotated_callable_instance_validation() -> None:
    @dataclass
    class DataclassScaler:
        factor: int
        x: str = "class-field-shadow"

        def __call__(self, x: int) -> ScoreModel:
            return {"score": x * self.factor}  # type: ignore[return-value]

    class AnnotatedCallable:
        x: str = "not-an-int-param"
        label: float = 1.5

        def __call__(self, x: int) -> int:
            return x + 10

    @dataclass
    class FlakyDataclassCallable:
        calls: int = 0

        def __call__(self, x: int) -> ScoreModel:
            self.calls += 1
            if self.calls == 1:
                return {"score": "invalid-score"}  # type: ignore[return-value]
            return {"score": x * 2}  # type: ignore[return-value]

    rt = Runtime()
    scaler = node(name="scaler")(DataclassScaler(factor=3))
    out = rt.run(scaler, "5")
    assert isinstance(out, ScoreModel) and out.score == 15
    with pytest.raises(InputValidationError):
        rt.run(scaler, "not-an-int")

    ann_node = node(name="ann_callable")(AnnotatedCallable())
    assert rt.run(ann_node, "7") == 17
    with pytest.raises(InputValidationError):
        rt.run(ann_node, "bad-int")

    flaky_inst = FlakyDataclassCallable()
    flaky_node = node(
        name="flaky_dc",
        retry=RetryPolicy(
            max_attempts=2, delay_seconds=0.0, retry_on=(OutputValidationError,)
        ),
    )(flaky_inst)
    healed = rt.run(flaky_node, "6")
    assert isinstance(healed, ScoreModel) and healed.score == 12
    assert flaky_inst.calls == 2


async def test_callable_reflection_classes_methods_and_wrappers() -> None:
    class PlainClass:
        def __init__(self, count: int, label: str = "ok") -> None:
            self.count = count
            self.label = label

    class ShadowClass:
        count: str = "shadow"

        def __init__(self, count: int) -> None:
            self.count = count

    class EmptyClass:
        pass

    class CustomInitModel(BaseModel):
        total: int

        def __init__(self, raw: int) -> None:
            super().__init__(total=raw * 2)

    class BaseCallable:
        def __call__(self, x: int) -> int:
            return x * 2

    class SubCallable(BaseCallable):
        pass

    def target_fn(x: int) -> int:
        return x + 100

    class WrappedInstance:
        def __init__(self) -> None:
            functools.update_wrapper(self, target_fn)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return target_fn(*args, **kwargs)

    class WrappedCallMethod:
        def _impl(self, x: int) -> int:
            return x + 100

        @functools.wraps(_impl)
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self._impl(*args, **kwargs)

    class Ops:
        def __init__(self, bias: int) -> None:
            self.bias = bias

        def add(self, x: int) -> int:
            return x + self.bias

        @staticmethod
        def triple(x: int) -> int:
            return x * 3

    @node
    def no_return_ann(x: int):  # type: ignore[no-untyped-def]
        return {"raw": x}

    rt = Runtime()
    plain_inst = await rt.arun(node(PlainClass), "7")
    assert isinstance(plain_inst, PlainClass) and plain_inst.count == 7
    with pytest.raises(InputValidationError) as plain_err:
        await rt.arun(node(PlainClass), "bad")
    assert plain_err.value.node_name == "PlainClass"

    shadow_inst = await rt.arun(node(ShadowClass), "9")
    assert isinstance(shadow_inst, ShadowClass) and shadow_inst.count == 9
    with pytest.raises(InputValidationError):
        await rt.arun(node(ShadowClass), "not-int")

    assert isinstance(await rt.arun(node(EmptyClass)), EmptyClass)

    model_inst = await rt.arun(node(ItemModel), id="m1", value="42")
    assert isinstance(model_inst, ItemModel) and model_inst.value == 42
    with pytest.raises(InputValidationError):
        await rt.arun(node(ItemModel), id="m1", value="bad")

    custom_model = await rt.arun(node(CustomInitModel), "21")
    assert isinstance(custom_model, CustomInitModel) and custom_model.total == 42
    with pytest.raises(InputValidationError):
        await rt.arun(node(CustomInitModel), "bad")

    dc_inst = await rt.arun(node(DataBox), "12")
    assert isinstance(dc_inst, DataBox) and dc_inst.x == 12

    assert await rt.arun(node(SubCallable()), "5") == 10
    assert await rt.arun(node(WrappedInstance()), "5") == 105
    with pytest.raises(InputValidationError):
        await rt.arun(node(WrappedInstance()), "bad")
    assert await rt.arun(node(WrappedCallMethod()), "6") == 106
    assert await rt.arun(node(Ops(3).add), "4") == 7
    assert await rt.arun(node(staticmethod(Ops.triple)), "4") == 12
    assert await rt.arun(no_return_ann, "3") == {"raw": 3}


async def test_secret_safe_error_attribution_on_callable_instances() -> None:
    @dataclass
    class SecretClient:
        api_key: str

        def __call__(self, x: int) -> int:
            return "not-an-int"  # type: ignore[return-value]

    rt = Runtime()
    secret_node = node(name="secret_call")(SecretClient(api_key="sk-top-secret-999"))
    for exc_type, bad_args in (
        (InputValidationError, ("bad-int",)),
        (InputValidationError, (1, 2)),
        (OutputValidationError, (1,)),
    ):
        with pytest.raises(exc_type) as err:
            await rt.arun(secret_node, *bad_args)
        assert err.value.node_name == "secret_call"
        assert "sk-top-secret-999" not in str(err.value)


def test_posonly_optional_with_var_kwargs_validation_parity() -> None:
    @node
    def f(
        x: int, y: int = 1, /, z: int = 2, **kw: Any
    ) -> tuple[int, int, int, dict[str, Any]]:
        return x, y, z, kw

    @node
    def g(x: int = 0, /, **kw: int) -> tuple[int, dict[str, int]]:
        return x, kw

    @node
    def no_var_kw(x: int = 0, /) -> int:
        return x

    rt_val = Runtime(validate=True)
    rt_raw = Runtime(validate=False)
    expected_f = (10, 1, 2, {"x": 99, "y": 88})

    assert rt_val.run(f, 10, x=99, y=88) == expected_f
    assert rt_raw.run(f, 10, x=99, y=88) == expected_f
    assert rt_val.run(f, "10", z="5", x=99, y=88, extra="ok") == (
        10,
        1,
        5,
        {"x": 99, "y": 88, "extra": "ok"},
    )
    assert rt_val.run(g, x=99) == (0, {"x": 99})
    assert rt_raw.run(g, x=99) == (0, {"x": 99})
    assert rt_val.run(g, x="99") == (0, {"x": 99})
    with pytest.raises(InputValidationError) as bad_kw:
        rt_val.run(g, x="bad")
    assert bad_kw.value.node_name == "g"

    with pytest.raises(InputValidationError, match="Invalid arguments for node"):
        rt_val.run(no_var_kw, x=99)


def test_pep563_unresolvable_forward_ref_warns_once() -> None:
    clear_validation_cache()

    def build_local() -> Node[Any, Any]:
        class LocalOnly:
            v: int

        @node
        def takes_local(m: LocalOnly) -> int:
            return 1

        return takes_local

    def build_local_callable() -> Node[Any, Any]:
        class LocalOnly:
            v: int

        @dataclass
        class LocalCallable:
            tag: str = "x"

            def __call__(self, m: LocalOnly, n: int) -> int:
                return n + 1

        return node(name="local_callable")(LocalCallable())

    rt = Runtime()
    local_node = build_local()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert rt.run(local_node, "any") == 1
        assert rt.run(local_node, "any-again") == 1
    assert len([w for w in caught if issubclass(w.category, RuntimeWarning)]) == 1

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert rt.run(build_local_callable(), "opaque", "4") == 5


def test_unhashable_annotated_unannotated_param_and_explicit_forward_ref() -> None:
    unhashable_ann = Annotated[int, {"meta": 1}]
    assert validate_value("42", unhashable_ann) == 42
    with pytest.raises(InputValidationError):
        validate_value("not-int", unhashable_ann)

    @node
    def takes_unhashable(x: Annotated[int, {"meta": 1}]) -> int:
        return x + 1

    @node
    def mixed_ann(raw, count: int) -> tuple[Any, int]:  # type: ignore[no-untyped-def]
        return raw, count

    rt = Runtime()
    assert rt.run(takes_unhashable, "9") == 10
    with pytest.raises(InputValidationError):
        rt.run(takes_unhashable, "bad")

    sentinel = object()
    assert rt.run(mixed_ann, sentinel, "5") == (sentinel, 5)
    with pytest.raises(InputValidationError):
        rt.run(mixed_ann, sentinel, "bad")

    def f_ref(x):  # type: ignore[no-untyped-def]
        return x

    f_ref.__annotations__ = {
        "x": ForwardRef("int"),
        "return": ForwardRef("int"),
    }
    assert rt.run(node(name="f_ref")(f_ref), "17") == 17
    with pytest.raises(InputValidationError):
        rt.run(node(name="f_ref_bad")(f_ref), "bad")


def test_unresolvable_warning_cache_is_bounded_and_thread_safe() -> None:
    clear_validation_cache()

    def _make_missing_call(label: str) -> NodeCall:
        def _fn(x):  # type: ignore[no-untyped-def]
            return x

        _fn.__name__ = label
        _fn.__annotations__ = {"x": ForwardRef(f"Missing_{label}")}
        spec = NodeSpec(name=label, fn=_fn, is_async=False)
        return NodeCall("r", "f", f"/@{label}", spec, args=("opaque",))

    mw = PydanticValidationMiddleware()

    async def _noop(call: NodeCall) -> Any:
        return call.args[0]

    sentinel_call = _make_missing_call("evict_probe")
    with warnings.catch_warnings(record=True) as first_warn:
        warnings.simplefilter("always")
        assert anyio.run(mw, sentinel_call, _noop) == "opaque"
        assert anyio.run(mw, sentinel_call, _noop) == "opaque"
    assert len([w for w in first_warn if issubclass(w.category, RuntimeWarning)]) == 1

    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    def worker(worker_id: int) -> None:
        async def _run_batch() -> None:
            for idx in range(300):
                call = _make_missing_call(f"w{worker_id}_{idx}")
                assert await mw(call, _noop) == "opaque"

        try:
            barrier.wait()
            anyio.run(_run_batch)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert errors == []

    # After >1024 distinct unresolvable entries, earliest entry was evicted cleanly
    with warnings.catch_warnings(record=True) as evicted_warn:
        warnings.simplefilter("always")
        assert anyio.run(mw, sentinel_call, _noop) == "opaque"
    assert len([w for w in evicted_warn if issubclass(w.category, RuntimeWarning)]) == 1

    # clear_validation_cache resets deduplication so the next call warns again
    clear_validation_cache()
    with warnings.catch_warnings(record=True) as reset_warn:
        warnings.simplefilter("always")
        assert anyio.run(mw, sentinel_call, _noop) == "opaque"
    assert len([w for w in reset_warn if issubclass(w.category, RuntimeWarning)]) == 1


def test_pep695_top_level_generic_and_nested_generic_graceful_skip() -> None:
    if sys.version_info < (3, 12):
        pytest.skip("PEP 695 syntax requires Python 3.12+")

    clear_validation_cache()
    source = """\
from __future__ import annotations
from streamlet import node

@node
def identity[T](x: T) -> T:
    return x

@node
def bounded[T: int](x: T, scale: int) -> tuple[T, int]:
    return x, scale

def build_local_generic():
    class LocalBox[T: int]:
        def use(self, x: T, scale: int) -> tuple[T, int]:
            return x, scale
    return node(name="local_generic_use")(LocalBox().use)

local_generic_node = build_local_generic()
"""
    ns: dict[str, Any] = {}
    exec(compile(source, "<pep695_test>", "exec"), ns)

    rt = Runtime()
    with warnings.catch_warnings(record=True) as top_warns:
        warnings.simplefilter("always")
        assert rt.run(ns["identity"], "hello") == "hello"
        assert rt.run(ns["bounded"], "3", "4") == (3, 4)
    assert [w for w in top_warns if issubclass(w.category, RuntimeWarning)] == []
    with pytest.raises(InputValidationError):
        rt.run(ns["bounded"], "not-int", 1)

    # Nested generic referencing outer class type param warns once and skips cleanly
    with warnings.catch_warnings(record=True) as local_warns:
        warnings.simplefilter("always")
        assert rt.run(ns["local_generic_node"], "opaque", "5") == ("opaque", 5)
    assert any(issubclass(w.category, RuntimeWarning) for w in local_warns)
    with pytest.raises(InputValidationError):
        rt.run(ns["local_generic_node"], "opaque", "bad-int")


async def test_typing_self_annotation_skips_gracefully_without_crashing() -> None:
    rt = Runtime()
    assert get_type_adapter(SelfType) is None

    # Parameter int is still validated; Self return annotation is gracefully skipped
    widget = await rt.arun(node(_SelfWidget.from_value), "7")
    assert isinstance(widget, _SelfWidget) and widget.value == 7
    with pytest.raises(InputValidationError):
        await rt.arun(node(_SelfWidget.from_value), "not-an-int")

    merged = await rt.arun(node(widget.merge), _SelfWidget(3))
    assert merged == _SelfWidget(10)


def test_custom_field_structs_follow_pydantic_v2_native_contract() -> None:
    @node
    def use_bare_dc(item: _StdDCWithCustom) -> _StdDCWithCustom:
        return item

    @node
    def use_bare_td(item: _StdTDWithCustom) -> _StdTDWithCustom:
        return item

    @node
    def use_configured_dc(item: _ConfiguredDCWithCustom) -> _ConfiguredDCWithCustom:
        return item

    @node
    def use_configured_td(item: _ConfiguredTDWithCustom) -> _ConfiguredTDWithCustom:
        return item

    @node
    def use_arb_model(item: _ArbBaseModel) -> _ArbBaseModel:
        return item

    rt = Runtime()
    h = _OpaqueHandle("h1")

    # Bare dataclass / TypedDict with custom fields skip validation without crashing
    assert get_type_adapter(_StdDCWithCustom) is None
    assert get_type_adapter(_StdTDWithCustom) is None
    raw_dc = _StdDCWithCustom(handle=h, count=42)
    raw_td: _StdTDWithCustom = {"handle": h, "count": 7}
    assert rt.run(use_bare_dc, raw_dc) is raw_dc
    assert rt.run(use_bare_td, raw_td) is raw_td
    assert validate_value(raw_dc, _StdDCWithCustom) is raw_dc

    # Explicit BaseModel or __pydantic_config__ validates and coerces normally
    assert get_type_adapter(_ConfiguredDCWithCustom) is not None
    assert get_type_adapter(_ConfiguredTDWithCustom) is not None
    assert get_type_adapter(_ArbBaseModel) is not None

    cfg_dc = rt.run(use_configured_dc, {"handle": h, "count": "42"})
    assert isinstance(cfg_dc, _ConfiguredDCWithCustom) and cfg_dc.count == 42
    assert cfg_dc.handle is h

    cfg_td = rt.run(use_configured_td, {"handle": h, "count": "7"})
    assert cfg_td == {"handle": h, "count": 7} and cfg_td["handle"] is h

    arb_m = rt.run(use_arb_model, {"handle": h, "count": "9"})
    assert isinstance(arb_m, _ArbBaseModel) and arb_m.count == 9 and arb_m.handle is h

    for strict_node in (use_configured_dc, use_configured_td, use_arb_model):
        with pytest.raises(InputValidationError):
            rt.run(strict_node, {"handle": h, "count": "bad-int"})

    # Plain typing_extensions.TypedDict without custom fields works natively
    assert get_type_adapter(_ExtTDPlain) is not None
    assert validate_value({"count": "19"}, _ExtTDPlain) == {"count": 19}
    with pytest.raises(InputValidationError):
        validate_value({"count": "bad"}, _ExtTDPlain)


def test_lazy_validator_iterator_translates_errors_and_keeps_custom_iterators() -> None:
    produced: list[Any] = []
    attempts = 0

    def bad_source() -> Generator[Any, None, None]:
        produced.append(1)
        yield "1"
        produced.append("bad")
        yield "bad"
        produced.append(3)
        yield 3

    @node(retry=RetryPolicy(max_attempts=3, delay_seconds=0.0, retry_on=(Exception,)))
    def consume_iter(items: Iterable[int]) -> list[int]:
        nonlocal attempts
        attempts += 1
        return list(items)

    rt = Runtime()
    with pytest.raises(InputValidationError) as in_err:
        rt.run(consume_iter, bad_source())
    assert in_err.value.node_name == "consume_iter"
    assert "consume_iter(items)" in str(in_err.value)
    assert produced == [1, "bad"]
    assert attempts == 1  # InputValidationError during iteration is non-retryable

    out_produced: list[Any] = []

    @node
    def stream_ints() -> Iterable[int]:
        def _gen() -> Generator[Any, None, None]:
            out_produced.append(10)
            yield "10"
            out_produced.append("oops")
            yield "oops"

        return _gen()

    @node
    def stream_gen() -> Generator[int, None, None]:
        def _gen() -> Generator[Any, None, None]:
            yield "20"
            yield "bad-gen"

        return _gen()

    it = iter(rt.run(stream_ints))
    assert isinstance(it, Iterator) and bool(repr(it)) and out_produced == []
    assert next(it) == 10 and out_produced == [10]
    with pytest.raises(OutputValidationError) as out_err:
        next(it)
    assert out_err.value.node_name == "stream_ints"
    assert "stream_ints -> return" in str(out_err.value)

    gen_it = rt.run(stream_gen)
    assert next(gen_it) == 20
    with pytest.raises(OutputValidationError) as gen_err:
        next(gen_it)
    assert gen_err.value.node_name == "stream_gen"

    # Custom Iterator subclass passed through by Pydantic is NOT wrapped
    @node
    def keep_custom_iter(it_arg: _CustomIntIter) -> tuple[_CustomIntIter, str]:
        return it_arg, it_arg.label

    custom = _CustomIntIter([1, 2], label="user-iter")
    returned_iter, label = rt.run(keep_custom_iter, custom)
    assert returned_iter is custom and label == "user-iter"
    assert list(returned_iter) == [1, 2]


def test_validation_plan_fast_path_coercion_identity_and_arity_errors() -> None:
    rt = Runtime()

    # Identity coercion counter-examples: True == 1 and 1 == 1.0 MUST coerce types
    @node
    def exact_types(a: int, b: float) -> tuple[type[Any], Any, type[Any], Any]:
        return (type(a), a, type(b), b)

    t_a, v_a, t_b, v_b = rt.run(exact_types, True, 1)
    assert t_a is int and v_a == 1
    assert t_b is float and v_b == 1.0

    # Zero-copy fast path when already exact types
    assert rt.run(exact_types, 7, 2.5) == (int, 7, float, 2.5)

    # Fast path after first arg allocates new_args (unannotated & unchanged tail)
    @node
    def mixed_pos(a: int, raw, c: int = 5) -> tuple[type[Any], Any, Any, int]:  # type: ignore[no-untyped-def]
        return (type(a), a, raw, c)

    marker = object()
    ta, va, raw_out, vc = rt.run(mixed_pos, True, marker, 9)
    assert ta is int and va == 1 and raw_out is marker and vc == 9
    assert rt.run(mixed_pos, "3", marker) == (int, 3, marker, 5)

    # Unannotated function with wrong argument count still raises InputValidationError
    @node
    def unannotated(x):  # type: ignore[no-untyped-def]
        return x

    with pytest.raises(InputValidationError) as arity_err:
        rt.run(unannotated, 1, 2)
    assert arity_err.value.node_name == "unannotated"
    assert arity_err.value.node_path == "/@unannotated"


def test_validation_plan_complex_signatures_node_path_and_cache_lifecycle() -> None:
    rt = Runtime()

    @node
    def complex_sig(
        pos_only: int,
        /,
        opt: float = 1.5,
        *args: int,
        kw_only: str,
        **kwargs: float,
    ) -> dict[str, Any]:
        return {
            "pos": (type(pos_only), pos_only),
            "opt": (type(opt), opt),
            "args": [(type(x), x) for x in args],
            "kw": kw_only,
            "kwargs": {k: (type(v), v) for k, v in kwargs.items()},
        }

    out = rt.run(complex_sig, True, 2, True, "4", kw_only="ok", x=3, y=4.5)
    assert out == {
        "pos": (int, 1),
        "opt": (float, 2.0),
        "args": [(int, 1), (int, 4)],
        "kw": "ok",
        "kwargs": {"x": (float, 3.0), "y": (float, 4.5)},
    }
    # Zero-copy slow path when nothing requires coercion
    out_same = rt.run(complex_sig, 1, 1.5, 2, kw_only="ok", x=3.0)
    assert out_same["args"] == [(int, 2)] and out_same["kwargs"] == {"x": (float, 3.0)}

    # node_path propagation on input, output, and lazy iterator validation errors
    @node
    def bad_out(x: int) -> int:
        return "not-an-int"  # type: ignore[return-value]

    @node
    def bad_stream() -> Iterable[int]:
        return iter(["1", "oops"])  # type: ignore[arg-type]

    with pytest.raises(InputValidationError) as in_err:
        rt.run(complex_sig, "bad", kw_only="ok")
    assert in_err.value.node_path == "/@complex_sig"

    with pytest.raises(OutputValidationError) as out_err:
        rt.run(bad_out, 1)
    assert out_err.value.node_path == "/@bad_out"

    it = iter(rt.run(bad_stream))
    assert next(it) == 1
    with pytest.raises(OutputValidationError) as iter_err:
        next(it)
    assert iter_err.value.node_path == "/@bad_stream"

    # clear_validation_cache + weakref eviction
    def _make_ephemeral() -> tuple[weakref.ref[Any], int]:
        def tmp(v: int) -> int:
            return v + 1

        res = rt.run(node(tmp), "10")
        return weakref.ref(tmp), res

    ref, val = _make_ephemeral()
    assert val == 11
    gc.collect()
    assert ref() is None
    clear_validation_cache()
    assert rt.run(complex_sig, 1, kw_only="after-clear")["kw"] == "after-clear"


def test_custom_validators_models_and_dataclasses_preserve_iterator_types() -> None:
    @node
    def use_before(it: _BeforeTagged) -> tuple[type[Any], str, int | None, list[int]]:
        return type(it), it.tag, it.peek(), list(it)

    @node
    def use_after(it: _AfterTagged) -> tuple[type[Any], str, int | None, list[int]]:
        return type(it), it.tag, it.peek(), list(it)

    @node
    def use_model(
        it: _CustomIterModel,
    ) -> tuple[type[Any], str, int | None, list[int]]:
        return type(it), it.tag, it.peek(), list(it)

    @node
    def use_dc(it: _IterDC) -> tuple[type[Any], str, int | None, list[int]]:
        return type(it), it.tag, it.peek(), list(it)

    rt = Runtime()
    assert rt.run(use_before, ["1", "2"]) == (_TaggedIter, "from-list", 1, [1, 2])
    assert rt.run(use_after, _TaggedIter([3, 4], tag="raw")) == (
        _TaggedIter,
        "raw+after",
        3,
        [3, 4],
    )
    assert rt.run(use_model, {"items": ["5", "6"], "tag": "m1"}) == (
        _CustomIterModel,
        "m1",
        5,
        [5, 6],
    )
    assert rt.run(use_dc, {"items": ["7", "8"], "tag": "d1"}) == (
        _IterDC,
        "d1",
        7,
        [7, 8],
    )

    coerced_before = validate_value(["9", "10"], _BeforeTagged)
    assert isinstance(coerced_before, _TaggedIter) and coerced_before.peek() == 9
    coerced_model = validate_value({"items": ["11"]}, _CustomIterModel)
    assert isinstance(coerced_model, _CustomIterModel) and coerced_model.tag == "model"
    with pytest.raises(InputValidationError):
        rt.run(use_model, {"items": ["bad"]})
    with pytest.raises(InputValidationError):
        rt.run(use_dc, {"items": ["bad"]})


def test_lazy_iterator_unions_aliases_and_generic_iterators() -> None:
    @node
    def accept_model_union(v: _UnionModelOrIter) -> Any:
        if isinstance(v, _CustomIterModel):
            return ("model", v.tag, v.peek(), list(v))
        return ("iter", list(v))

    @node
    def accept_before_union(v: _UnionBeforeOrIter) -> Any:
        if isinstance(v, _TaggedIter):
            return ("tagged", v.tag, v.peek(), list(v))
        return ("iter", list(v))

    @node
    def accept_generic_union(v: _UnionGenericOrIter) -> Any:
        if isinstance(v, _GenericIter):
            return ("generic", v.tag, v.peek(), list(v))
        return ("iter", list(v))

    @node
    def accept_plain_union(v: Iterable[int] | _CustomIterModel) -> list[int]:
        return list(v)

    @node
    def accept_opt_iter(v: Annotated[Iterable[int], "meta"] | None) -> list[int] | None:
        return None if v is None else list(v)

    @node
    def accept_td_union(v: _UnionDictOrIter) -> Any:
        return v if isinstance(v, dict) else list(v)

    rt = Runtime()
    assert rt.run(accept_model_union, {"items": ["1", "2"], "tag": "u"}) == (
        "model",
        "u",
        1,
        [1, 2],
    )
    assert rt.run(accept_before_union, ["3", "4"]) == (
        "tagged",
        "from-list",
        3,
        [3, 4],
    )
    assert rt.run(accept_generic_union, ["5", "6"]) == (
        "generic",
        "generic-list",
        5,
        [5, 6],
    )
    assert rt.run(accept_opt_iter, None) is None
    assert rt.run(accept_td_union, {"tag": "ok"}) == {"tag": "ok"}

    for fn_node in (
        accept_model_union,
        accept_before_union,
        accept_generic_union,
        accept_plain_union,
        accept_opt_iter,
        accept_td_union,
    ):
        with pytest.raises(InputValidationError):
            rt.run(fn_node, (x for x in ["1", "bad"]))

    dup_ann = Annotated[Iterable[int], "a"] | Annotated[Iterable[int], "b"]
    dup_it = iter(validate_value((x for x in ["1", "bad"]), dup_ann))
    assert next(dup_it) == 1
    with pytest.raises(InputValidationError):
        next(dup_it)

    if sys.version_info >= (3, 12):
        src = (
            "from collections.abc import Iterable\n"
            "type IntStream = Iterable[int]\n"
            "type RecStream = Iterable[int] | RecStream\n"
        )
        ns: dict[str, Any] = {}
        exec(compile(src, "<pep695_lazy_iter>", "exec"), ns)
        for alias_key in ("IntStream", "RecStream"):
            it = iter(validate_value((x for x in ["7", "bad"]), ns[alias_key]))
            assert next(it) == 7
            with pytest.raises(InputValidationError):
                next(it)


def test_lazy_iterator_newtype_final_typevar_and_pep695() -> None:
    @node
    def consume_nt(xs: _IntStreamNT) -> list[int]:
        return list(xs)

    @node
    def produce_nt() -> _IntStreamNT:
        return _IntStreamNT(iter(["1", "bad"]))  # type: ignore[arg-type]

    @node
    def consume_final(xs: Final[Iterable[int]]) -> list[int]:
        return list(xs)

    @node
    def consume_bound(xs: _TBoundIter) -> list[int]:
        return list(xs)

    @node
    def consume_constrained(xs: _TConstrainedIter) -> Any:
        return xs if isinstance(xs, str) else list(xs)

    @node
    def accept_nt_union(v: _UnionNewTypeModelOrIter) -> Any:
        if isinstance(v, _CustomIterModel):
            return ("model", v.tag, v.peek(), list(v))
        return ("iter", list(v))

    rt = Runtime()
    for fn_node in (
        consume_nt,
        consume_final,
        consume_bound,
        consume_constrained,
        accept_nt_union,
    ):
        with pytest.raises(InputValidationError):
            rt.run(fn_node, (x for x in ["1", "bad"]))

    assert rt.run(consume_constrained, (x for x in ["1", "2"])) == [1, 2]
    assert rt.run(accept_nt_union, {"items": ["3", "4"], "tag": "nt"}) == (
        "model",
        "nt",
        3,
        [3, 4],
    )

    out_it = iter(rt.run(produce_nt))
    assert next(out_it) == 1
    with pytest.raises(OutputValidationError):
        next(out_it)

    if sys.version_info >= (3, 12):
        src = (
            "from __future__ import annotations\n"
            "from collections.abc import Iterable\n"
            "from streamlet import node\n"
            "@node\n"
            "def consume_pep695[T: Iterable[int]](xs: T) -> list[int]:\n"
            "    return list(xs)\n"
        )
        ns: dict[str, Any] = {}
        exec(compile(src, "<pep695_bound_iter>", "exec"), ns)
        assert rt.run(ns["consume_pep695"], (x for x in ["1", "2"])) == [1, 2]
        with pytest.raises(InputValidationError):
            rt.run(ns["consume_pep695"], (x for x in ["1", "bad"]))


def test_new_constructed_classes_resolve_pep563_forward_refs() -> None:
    clear_validation_cache()
    rt = Runtime()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nt_res = rt.run(node(_ForwardNamedTuple), {"x": "5"}, "10")
        new_res = rt.run(node(_ForwardOnlyNew), {"x": "7"}, "12")
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert isinstance(nt_res, _ForwardNamedTuple)
    assert isinstance(nt_res.a, _ForwardItem) and nt_res.a.x == 5 and nt_res.b == 10
    assert isinstance(new_res, _ForwardOnlyNew)
    assert isinstance(new_res.a, _ForwardItem) and new_res.a.x == 7 and new_res.b == 12

    for cls in (_ForwardNamedTuple, _ForwardOnlyNew):
        with pytest.raises(InputValidationError):
            rt.run(node(cls), {"x": "bad"}, "10")


class _NonRuntimePeekProtocol(Protocol):
    tag: str

    def peek(self) -> int | None: ...


def _after_iterable_to_tagged(value: Iterable[int]) -> _TaggedIter:
    return _TaggedIter(list(value), tag="after-iterable")


def _plain_iterable_to_tagged(value: Any) -> _TaggedIter:
    if isinstance(value, _TaggedIter):
        return value
    return _TaggedIter(list(value), tag="plain-iterable")


def _wrap_iterable_to_tagged(value: Any, handler: Any) -> Any:
    if isinstance(value, list):
        return _TaggedIter(list(handler(value)), tag="wrap-list")
    return handler(value)


def _coerce_proto_iter(value: Any) -> _TaggedIter:
    if isinstance(value, _TaggedIter):
        return value
    if isinstance(value, list):
        return _TaggedIter(value, tag="proto-from-list")
    raise ValueError("expected custom protocol iterator or list")


_AfterIterableTagged = Annotated[
    Iterable[int], AfterValidator(_after_iterable_to_tagged)
]
_PlainIterableTagged = Annotated[
    Iterable[int], PlainValidator(_plain_iterable_to_tagged)
]
_WrapIterableTagged = Annotated[Iterable[int], WrapValidator(_wrap_iterable_to_tagged)]
_ProtocolOrIterable = Annotated[
    Annotated[_NonRuntimePeekProtocol, PlainValidator(_coerce_proto_iter)]
    | Iterable[int],
    Field(union_mode="left_to_right"),
]


def test_iterable_validators_and_non_runtime_protocol_preserve_custom_iterators() -> (
    None
):
    @node
    def use_after_iter(
        it: _AfterIterableTagged,
    ) -> tuple[type[Any], str, int | None, list[int]]:
        assert isinstance(it, _TaggedIter)
        return type(it), it.tag, it.peek(), list(it)

    @node
    def use_plain_iter(
        it: _PlainIterableTagged,
    ) -> tuple[type[Any], str, int | None, list[int]]:
        assert isinstance(it, _TaggedIter)
        return type(it), it.tag, it.peek(), list(it)

    @node
    def use_wrap_iter(it: _WrapIterableTagged) -> Any:
        if isinstance(it, _TaggedIter):
            return (type(it), it.tag, it.peek(), list(it))
        return ("lazy", list(it))

    @node
    def use_proto_union(val: _ProtocolOrIterable) -> Any:
        if isinstance(val, _TaggedIter):
            return (type(val), val.tag, val.peek(), list(val))
        return ("lazy", list(val))  # type: ignore[arg-type]

    rt = Runtime()
    assert rt.run(use_after_iter, ["1", "2"]) == (
        _TaggedIter,
        "after-iterable",
        1,
        [1, 2],
    )
    assert rt.run(use_plain_iter, ["3", "4"]) == (
        _TaggedIter,
        "plain-iterable",
        3,
        [3, 4],
    )
    assert rt.run(use_wrap_iter, ["5", "6"]) == (_TaggedIter, "wrap-list", 5, [5, 6])
    with pytest.raises(InputValidationError):
        rt.run(use_wrap_iter, (x for x in ["5", "bad"]))

    custom = _TaggedIter([7, 8], tag="proto-impl")
    assert rt.run(use_proto_union, custom) == (_TaggedIter, "proto-impl", 7, [7, 8])
    assert rt.run(use_proto_union, ["9", "10"]) == (
        _TaggedIter,
        "proto-from-list",
        9,
        [9, 10],
    )
    with pytest.raises(InputValidationError):
        rt.run(use_proto_union, (x for x in ["7", "bad"]))


def test_cloudpickled_closure_resolves_pep563_module_level_annotations() -> None:
    clear_validation_cache()
    bonus = 5

    @node
    def score_item(item: ItemModel) -> ScoreModel:
        return {"score": item.value + bonus}  # type: ignore[return-value]

    restored = loads(dumps(score_item))
    rt = Runtime()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = rt.run(restored, {"id": "cp-1", "value": "12"})
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert isinstance(out, ScoreModel) and out.score == 17

    with pytest.raises(InputValidationError) as in_err:
        rt.run(restored, {"id": "cp-1", "value": "not-int"})
    assert in_err.value.node_name == "score_item"


_RecIntStream = TypeAliasType("_RecIntStream", "int | Iterable[_RecIntStream]")
_MutualStreamA = TypeAliasType("_MutualStreamA", "int | Iterable[_MutualStreamB]")
_MutualStreamB = TypeAliasType("_MutualStreamB", "int | Iterable[_MutualStreamA]")


def test_nested_lazy_iterators_wrap_inner_errors_without_retry() -> None:
    rt = Runtime()
    in_attempts = 0
    out_attempts = 0

    @node(retry=RetryPolicy(max_attempts=3, delay_seconds=0.0, retry_on=(Exception,)))
    def consume_nested(rows: Iterable[Iterable[int]]) -> list[list[int]]:
        nonlocal in_attempts
        in_attempts += 1
        return [list(row) for row in rows]

    @node
    def produce_nested() -> Iterable[Iterable[int]]:
        return ((x for x in ["10", "oops"]) for _ in range(1))  # type: ignore[misc]

    @node(retry=RetryPolicy(max_attempts=3, delay_seconds=0.0))
    def drain_nested(rows: Iterable[Iterable[int]]) -> list[list[int]]:
        nonlocal out_attempts
        out_attempts += 1
        return [list(row) for row in rows]

    ok_nested = ((x for x in ["1", "2"]) for _ in range(1))
    assert rt.run(consume_nested, ok_nested) == [[1, 2]]
    in_attempts = 0

    bad_nested = ((x for x in ["1", "bad"]) for _ in range(1))
    with pytest.raises(InputValidationError) as in_err:
        rt.run(consume_nested, bad_nested)
    assert in_attempts == 1
    assert in_err.value.node_name == "consume_nested"
    assert in_err.value.node_path == "/@consume_nested"

    with pytest.raises(OutputValidationError) as out_err:
        rt.run(produce_nested >> drain_nested)
    assert out_attempts == 1
    assert out_err.value.node_name == "produce_nested"
    assert out_err.value.node_path == "/s0/@produce_nested"


def test_recursive_and_mutual_lazy_iterators_wrap_inner_errors_without_retry() -> None:
    rt = Runtime()
    rec_attempts = 0
    mut_attempts = 0

    @node(retry=RetryPolicy(max_attempts=3, delay_seconds=0.0, retry_on=(Exception,)))
    def consume_rec(stream: _RecIntStream) -> list[int]:
        nonlocal rec_attempts
        rec_attempts += 1
        if isinstance(stream, int):
            return [stream]
        out: list[int] = []
        for item in stream:
            if isinstance(item, int):
                out.append(item)
            else:
                for sub in item:
                    out.append(sub if isinstance(sub, int) else sum(sub))
        return out

    @node(retry=RetryPolicy(max_attempts=3, delay_seconds=0.0, retry_on=(Exception,)))
    def consume_mutual(stream: _MutualStreamA) -> list[int]:
        nonlocal mut_attempts
        mut_attempts += 1
        assert not isinstance(stream, int)
        lvl1 = next(iter(stream))
        assert not isinstance(lvl1, int)
        lvl2 = next(iter(lvl1))
        assert not isinstance(lvl2, int)
        return [int(x) for x in lvl2]  # type: ignore[arg-type]

    @node
    def produce_mutual() -> _MutualStreamA:
        return (  # type: ignore[return-value]
            x for x in [(y for y in [(z for z in [4, object()])])]
        )

    bad_rec = (x for x in [(y for y in [1, (z for z in [2, object()])])])
    with pytest.raises(InputValidationError) as rec_err:
        rt.run(consume_rec, bad_rec)
    assert rec_attempts == 1
    assert rec_err.value.node_name == "consume_rec"

    bad_mut = (x for x in [(y for y in [(z for z in [3, object()])])])
    with pytest.raises(InputValidationError) as mut_err:
        rt.run(consume_mutual, bad_mut)
    assert mut_attempts == 1
    assert mut_err.value.node_name == "consume_mutual"

    mut_out = rt.run(produce_mutual)
    assert not isinstance(mut_out, int)
    lvl1 = next(iter(mut_out))
    assert not isinstance(lvl1, int)
    lvl2 = next(iter(lvl1))
    assert not isinstance(lvl2, int)
    lvl2_it = iter(lvl2)
    assert next(lvl2_it) == 4
    with pytest.raises(OutputValidationError) as mut_out_err:
        next(lvl2_it)
    assert mut_out_err.value.node_name == "produce_mutual"


def test_import_streamlet_does_not_eagerly_build_type_adapter() -> None:
    import subprocess

    probe = (
        "import pydantic\n"
        "calls = []\n"
        "orig = pydantic.TypeAdapter\n"
        "def tracked(*a, **kw):\n"
        "    calls.append(a)\n"
        "    return orig(*a, **kw)\n"
        "pydantic.TypeAdapter = tracked\n"
        "import streamlet\n"
        "import streamlet.plugins.validation\n"
        "assert calls == [], f'Eager TypeAdapter built on import: {calls!r}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
