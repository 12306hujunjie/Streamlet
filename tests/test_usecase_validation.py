"""User usecase tests: Pydantic type validation and modern Python typing."""

from __future__ import annotations

import functools
import gc
import inspect
import sys
import threading
import typing
import warnings
import weakref
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass
from typing import Annotated, Any, ForwardRef, Literal

import anyio
import pytest
from pydantic import AfterValidator, BaseModel, ConfigDict
from pydantic_core import PydanticCustomError
from typing_extensions import TypedDict as ExtTypedDict

if sys.version_info >= (3, 11):
    from typing import Self as SelfType
else:
    from typing_extensions import Self as SelfType

if sys.version_info >= (3, 12):
    from typing import TypedDict
else:
    from typing_extensions import TypedDict

from streamlet import Flow, Node, RetryPolicy, Runtime, node
from streamlet.exceptions import InputValidationError, OutputValidationError
from streamlet.plugins import NodeCall
from streamlet.steps import NodeSpec
from streamlet.validation import (
    PydanticValidationMiddleware,
    clear_validation_cache,
    get_type_adapter,
    validate_value,
)
from tests.conftest import ItemModel, ScoreModel


class DictSchema(TypedDict):
    tag: str


@dataclass
class DataBox:
    x: int


class _OpaqueHandle:
    def __init__(self, tag: str) -> None:
        self.tag = tag


def _require_pos(v: int) -> int:
    if v <= 0:
        raise PydanticCustomError("non_pos", "must be > 0, got {val}", {"val": v})
    return v


@dataclass
class _StdDCWithCustom:
    handle: _OpaqueHandle
    count: int


@dataclass
class _StdDCWithCustomErr:
    handle: _OpaqueHandle
    count: Annotated[int, AfterValidator(_require_pos)]


class _StdTDWithCustom(TypedDict):
    handle: _OpaqueHandle
    count: int


class _ExtTDPlain(ExtTypedDict):
    count: int


class _ExtTDWithCustom(ExtTypedDict):
    handle: _OpaqueHandle
    count: int


@dataclass
class _StrictStdDC:
    __pydantic_config__ = ConfigDict(arbitrary_types_allowed=False)
    handle: _OpaqueHandle
    count: int


_Opt = typing.Optional


@dataclass
class _SelfWidget:
    value: int

    @classmethod
    def from_value(cls, value: int) -> SelfType:
        return cls(value=value)

    @classmethod
    def maybe_build(cls, value: int | None) -> SelfType | None:
        return None if value is None else cls(value=value)

    @classmethod
    def build_many(cls, items: list[int]) -> list[SelfType]:
        return [cls(value=v) for v in items]

    @classmethod
    def maybe_many(cls, items: list[int] | None) -> list[SelfType] | None:
        return None if items is None else [cls(value=v) for v in items]

    @classmethod
    def optional_many(cls, items: list[int] | None) -> _Opt[list[SelfType]]:
        return None if items is None else [cls(value=v) for v in items]

    @classmethod
    def bad_return(cls, value: int) -> SelfType:
        return f"wrong:{value}"  # type: ignore[return-value]

    def merge(self, other: SelfType) -> SelfType:
        return _SelfWidget(value=self.value + other.value)

    def transform(
        self,
        fn: Callable[[SelfType], SelfType],
        other: Annotated[SelfType, "meta"],
    ) -> tuple[SelfType, SelfType]:
        return fn(self), other

    def apply_any(
        self,
        fn: Callable[..., SelfType],
        tag: Literal["a", 1],
    ) -> tuple[SelfType, Literal["a", 1]]:
        return fn(self), tag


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
            def __call__(self, x: int) -> int:
                return x + 1

        target = TargetCallable()
        assert rt.run(node(name=f"held_target_{idx}")(target), "1") == 2

        def holder(x: int, _held: Any = target) -> int:
            return x

        assert rt.run(node(name=f"held_holder_{idx}")(holder), "2") == 2
        holder.__defaults__ = (None,)
        return holder, weakref.ref(target)

    holder_clear, target_clear_ref = _register_held_pair(0)
    assert target_clear_ref() is not None
    clear_validation_cache()
    assert target_clear_ref() is None
    assert holder_clear(3) == 3

    holder_lru, target_lru_ref = _register_held_pair(1)
    assert target_lru_ref() is not None
    keep_alive: list[Any] = [holder_lru]
    for idx in range(1050):

        def _filler(x: int, _offset: int = idx) -> int:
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
    def leaf(x: int) -> int:
        return x + 1

    @node
    def make_subflow(x: int) -> Flow[int]:
        return leaf(x)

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


async def test_partial_validation_and_secret_safe_error_attribution() -> None:
    def add_pair(a: int, b: int) -> int:
        return a + b

    part = functools.partial(add_pair, 10)
    part_spec = NodeSpec(id="p.node", name="p_node", fn=part, is_async=False)
    mw = PydanticValidationMiddleware()

    async def invoke_fn(call: NodeCall) -> Any:
        return str(call.spec.fn(*call.args, **call.kwargs))

    part_call = NodeCall("r", "f", "/@p_node", part_spec, args=("5",))
    assert await mw(part_call, invoke_fn) == 15
    with pytest.raises(InputValidationError) as part_err:
        await mw(
            NodeCall("r", "f", "/@p_node", part_spec, args=("bad",)),
            invoke_fn,
        )
    assert part_err.value.node_name == "p_node"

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


def test_explicit_signature_and_basemodel_custom_init_reflection() -> None:
    def orig_fn(x: str) -> str:
        return x

    @functools.wraps(orig_fn)
    def sig_override(*args: Any, **kwargs: Any) -> Any:
        return args[0] + 10

    sig_override.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        parameters=[
            inspect.Parameter(
                "n", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation="int"
            )
        ],
        return_annotation="int",
    )

    @functools.wraps(orig_fn)
    def bad_ret_sig(*args: Any, **kwargs: Any) -> Any:
        return "not-an-int"

    bad_ret_sig.__signature__ = sig_override.__signature__  # type: ignore[attr-defined]

    class CustomInitModel(BaseModel):
        total: int

        def __init__(self, raw: int) -> None:
            super().__init__(total=raw * 2)

    class SigClass:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.value = args[0]

    SigClass.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        parameters=[
            inspect.Parameter(
                "val", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=int
            )
        ]
    )

    rt = Runtime()
    sig_node = node(name="sig_override")(sig_override)
    assert rt.run(sig_node, "5") == 15
    with pytest.raises(InputValidationError):
        rt.run(sig_node, "not-an-int")
    with pytest.raises(OutputValidationError):
        rt.run(node(name="bad_ret")(bad_ret_sig), "3")

    inst = rt.run(node(CustomInitModel), "21")
    assert isinstance(inst, CustomInitModel) and inst.total == 42
    with pytest.raises(InputValidationError):
        rt.run(node(CustomInitModel), "bad")

    sc_inst = rt.run(node(SigClass), "8")
    assert isinstance(sc_inst, SigClass) and sc_inst.value == 8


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

    @node
    def src(v: int) -> int:
        return v

    @node(discard_output=True)
    def void_src() -> None:
        return None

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

    assert rt_val.run(src >> f(x=99, y=88), 10) == expected_f
    assert rt_raw.run(src >> f(x=99, y=88), 10) == expected_f
    assert rt_val.run(void_src >> g(x=99)) == (0, {"x": 99})
    assert rt_raw.run(void_src >> g(x=99)) == (0, {"x": 99})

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

    def f_ref(x: Any) -> Any:
        return x

    f_ref.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        parameters=[
            inspect.Parameter(
                "x",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=ForwardRef("int"),
            )
        ],
        return_annotation=ForwardRef("int"),
    )
    assert rt.run(node(name="f_ref")(f_ref), "17") == 17
    with pytest.raises(InputValidationError):
        rt.run(node(name="f_ref_bad")(f_ref), "bad")


def test_unresolvable_warning_cache_is_bounded_and_thread_safe() -> None:
    clear_validation_cache()

    def _make_missing_call(label: str) -> NodeCall:
        def _fn(x: Any) -> Any:
            return x

        _fn.__name__ = label
        _fn.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
            parameters=[
                inspect.Parameter(
                    "x",
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    annotation=ForwardRef(f"Missing_{label}"),
                )
            ]
        )
        spec = NodeSpec(id=f"m.{label}", name=label, fn=_fn, is_async=False)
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


def test_pep695_generic_functions_and_callable_classes_with_future_annotations() -> (
    None
):
    if sys.version_info < (3, 12):
        pytest.skip("PEP 695 syntax requires Python 3.12+")

    source = """\
from __future__ import annotations
from streamlet import node

@node
def identity[T](x: T) -> T:
    return x

@node
def bounded[T: int](x: T, scale: int) -> tuple[T, int]:
    return x, scale

class GenericAdder[T]:
    def __init__(self, bias: int) -> None:
        self.bias = bias

    def __call__(self, x: T, count: int) -> tuple[T, int]:
        return x, count + self.bias

    def combine[U](self, first: T, second: U, step: int) -> tuple[T, U, int]:
        return first, second, step + self.bias

class SubAdder(GenericAdder[str]):
    pass

adder_node = node(name="generic_adder")(GenericAdder(10))
method_node = node(name="generic_method")(SubAdder(5).combine)
"""
    ns: dict[str, Any] = {}
    exec(compile(source, "<pep695_test>", "exec"), ns)

    rt = Runtime()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert rt.run(ns["identity"], "hello") == "hello"
        assert rt.run(ns["bounded"], "3", "4") == (3, 4)
        assert rt.run(ns["adder_node"], "tag", "2") == ("tag", 12)
        assert rt.run(ns["method_node"], "a", "b", "3") == ("a", "b", 8)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []

    with pytest.raises(InputValidationError):
        rt.run(ns["bounded"], "not-int", 1)
    with pytest.raises(InputValidationError):
        rt.run(ns["adder_node"], "tag", "not-int")
    with pytest.raises(InputValidationError):
        rt.run(ns["method_node"], "a", "b", "not-int")


def test_pep695_generic_subclass_does_not_hijack_inherited_type_params() -> None:
    if sys.version_info < (3, 12):
        pytest.skip("PEP 695 syntax requires Python 3.12+")

    source = """\
from __future__ import annotations
import functools
from typing import Any, Self
from streamlet import node

def _wrap_fn(fn: Any) -> Any:
    @functools.wraps(fn)
    def _inner(*args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs)
    return _inner

class Box[T: int]:
    def __init__(self, value: T) -> None:
        self.value = value

    def echo(self, x: T) -> T:
        return x

    @_wrap_fn
    def wrapped_echo(self, x: T) -> T:
        return x

    @classmethod
    def wrap(cls, x: T) -> tuple[type[Self], T]:
        return cls, x

    @classmethod
    def make(cls, x: T) -> Self:
        return cls(x)

class StrBox[T: str](Box):
    pass

sub_inst = StrBox(0)
echo_node = node(name="sub_echo")(sub_inst.echo)
wrapped_node = node(name="sub_wrapped_echo")(sub_inst.wrapped_echo)
wrap_node = node(name="sub_wrap")(StrBox.wrap)
make_node = node(name="sub_make")(StrBox.make)
"""
    ns: dict[str, Any] = {}
    exec(compile(source, "<pep695_sub_test>", "exec"), ns)

    rt = Runtime()
    sub_cls = ns["StrBox"]
    assert rt.run(ns["echo_node"], 123) == 123
    assert rt.run(ns["echo_node"], "45") == 45
    assert rt.run(ns["wrapped_node"], "7") == 7
    assert rt.run(ns["wrap_node"], 1) == (sub_cls, 1)
    made = rt.run(ns["make_node"], "9")
    assert isinstance(made, sub_cls) and made.value == 9

    with pytest.raises(InputValidationError):
        rt.run(ns["echo_node"], "not-int")
    with pytest.raises(InputValidationError):
        rt.run(ns["wrapped_node"], "not-int")
    with pytest.raises(InputValidationError):
        rt.run(ns["wrap_node"], "bad")
    with pytest.raises(InputValidationError):
        rt.run(ns["make_node"], "bad")


def test_pep695_lexical_scoping_static_nested_shadowing_and_wraps() -> None:
    if sys.version_info < (3, 12):
        pytest.skip("PEP 695 syntax requires Python 3.12+")

    source = """\
from __future__ import annotations
import functools
from typing import Any
from streamlet import node

ShadowedParam = str

class Box[T: int]:
    @staticmethod
    def static_id(x: T) -> T:
        return x
    def unbound_id(self, x: T) -> T:
        return x

class Outer[T: int]:
    class Inner[U: str]:
        def use_both(self, x: T, y: U) -> tuple[T, U]:
            return x, y

class ParentPEP[ShadowedParam: int]:
    def parent_fn(self, x: ShadowedParam) -> ShadowedParam:
        return x

class ChildPEP[U: float](ParentPEP[int]):
    def child_fn(self, x: ShadowedParam) -> ShadowedParam:
        return x

class Base[T: int]:
    def m(self, x: T) -> T:
        return x

class Sub[T: float](Base[int]):
    @functools.wraps(Base.m)
    def m(self, *args: Any, **kwargs: Any) -> Any:
        return Base.m(self, *args, **kwargs)

def make_local_cases() -> tuple[Any, Any]:
    class LocalParent[ShadowedParam: int]:
        pass
    class LocalChild[U: float](LocalParent[int]):
        def child_fn(self, x: ShadowedParam) -> ShadowedParam:
            return x
    class LocalBase[T: int]:
        def m(self, x: T) -> T:
            return x
    class LocalSub[T: float](LocalBase[int]):
        @functools.wraps(LocalBase.m)
        def m(self, *args: Any, **kwargs: Any) -> Any:
            return LocalBase.m(self, *args, **kwargs)
    return (
        node(name="local_child")(LocalChild().child_fn),
        node(name="local_sub_m")(LocalSub().m),
    )

static_node = node(name="box_static")(Box.static_id)
unbound_node = node(name="box_unbound")(Box.unbound_id)
box_inst = Box()
nested_node = node(name="nested_both")(Outer.Inner().use_both)
child_node = node(name="child_shadow")(ChildPEP().child_fn)
sub_wraps_node = node(name="sub_wraps")(Sub().m)
local_child_node, local_sub_node = make_local_cases()
"""
    ns: dict[str, Any] = {}
    exec(compile(source, "<pep695_lexical_test>", "exec"), ns)

    rt = Runtime()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert rt.run(ns["static_node"], 5) == 5
        assert rt.run(ns["unbound_node"], ns["box_inst"], 6) == 6
        assert rt.run(ns["nested_node"], 3, "ok") == (3, "ok")
        assert rt.run(ns["child_node"], "hello") == "hello"
        assert rt.run(ns["sub_wraps_node"], 3) == 3
        assert rt.run(ns["local_child_node"], "hi") == "hi"
        assert rt.run(ns["local_sub_node"], 4) == 4
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []

    for bad_node, bad_args in (
        (ns["static_node"], (5.5,)),
        (ns["unbound_node"], (ns["box_inst"], 5.5)),
        (ns["nested_node"], (3.5, "ok")),
        (ns["nested_node"], (3, 123)),
        (ns["child_node"], (123,)),
        (ns["sub_wraps_node"], (3.5,)),
        (ns["local_child_node"], (123,)),
        (ns["local_sub_node"], (3.5,)),
    ):
        with pytest.raises(InputValidationError):
            rt.run(bad_node, *bad_args)


def test_pep695_local_lexical_ownership_and_cross_class_wraps() -> None:
    if sys.version_info < (3, 12):
        pytest.skip("PEP 695 syntax requires Python 3.12+")

    source = """\
from __future__ import annotations
import functools
from typing import Any, Self
from streamlet import node

T = int
def _dec(fn: Any) -> Any:
    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs)
    return _wrapped

def make_cases() -> dict[str, Any]:
    def local_free(_self: Any, x: T) -> T: return x
    class LocalHelper:
        def helper_m(self, x: T) -> T: return x
    class LocalCrossBox[T: str]:
        @functools.wraps(LocalHelper.helper_m)
        def m(self, *a: Any, **kw: Any) -> Any:
            return LocalHelper.helper_m(self, *a, **kw)
        @functools.wraps(local_free)
        def free_m(self, *a: Any, **kw: Any) -> Any:
            return local_free(self, *a, **kw)
    class LocalBase:
        @_dec
        def m(self, x: T) -> T: return x
    class LocalSub[T: str](LocalBase):
        @functools.wraps(LocalBase.m)
        def m(self, *a: Any, **kw: Any) -> Any: return LocalBase.m(self, *a, **kw)
    class LocalGenBase[T: int]:
        def __init__(self, value: T) -> None: self.value = value
        @classmethod
        def make(cls, x: T) -> Self: return cls(x)
    class LocalGenSub[T: str](LocalGenBase): pass
    return {
        "cross": node(name="local_cross")(LocalCrossBox().m),
        "free": node(name="local_free_wrap")(LocalCrossBox().free_m),
        "sub_dec": node(name="local_sub_dec")(LocalSub().m),
        "gen_make": node(name="local_gen_make")(LocalGenSub.make),
        "gen_sub_cls": LocalGenSub,
    }
cases = make_cases()
"""
    rt = Runtime()
    for base_ns in ({}, {"__name__": __name__}):
        ns: dict[str, Any] = dict(base_ns)
        exec(compile(source, "<pep695_local_ownership>", "exec"), ns)
        cases = ns["cases"]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert rt.run(cases["cross"], "11") == 11
            assert rt.run(cases["free"], "12") == 12
            assert rt.run(cases["sub_dec"], "13") == 13
            made = rt.run(cases["gen_make"], "15")
            assert isinstance(made, cases["gen_sub_cls"]) and made.value == 15
        assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
        for bad_key, bad_val in (
            ("cross", "not-int"),
            ("free", "not-int"),
            ("sub_dec", "not-int"),
            ("gen_make", "not-int"),
        ):
            with pytest.raises(InputValidationError):
                rt.run(cases[bad_key], bad_val)


async def test_typing_self_on_classmethod_bound_wrapped_and_partial_callables() -> None:
    rt = Runtime()
    w = await rt.arun(node(_SelfWidget.from_value), "7")
    assert isinstance(w, _SelfWidget) and w.value == 7

    assert await rt.arun(node(_SelfWidget.maybe_build), None) is None
    assert await rt.arun(node(_SelfWidget.maybe_build), "9") == _SelfWidget(9)
    assert await rt.arun(node(_SelfWidget.build_many), ["1", "2"]) == [
        _SelfWidget(1),
        _SelfWidget(2),
    ]
    assert await rt.arun(node(_SelfWidget.maybe_many), None) is None
    assert await rt.arun(node(_SelfWidget.maybe_many), ["3"]) == [_SelfWidget(3)]
    assert await rt.arun(node(_SelfWidget.optional_many), None) is None
    assert await rt.arun(node(_SelfWidget.optional_many), ["4"]) == [_SelfWidget(4)]

    merged = await rt.arun(node(w.merge), {"value": "3"})
    assert isinstance(merged, _SelfWidget) and merged.value == 10
    assert await rt.arun(
        node(w.transform),
        lambda item: _SelfWidget(item.value * 2),
        {"value": "4"},
    ) == (_SelfWidget(14), _SelfWidget(4))
    assert await rt.arun(
        node(w.apply_any),
        lambda item: _SelfWidget(item.value + 1),
        "a",
    ) == (_SelfWidget(8), "a")

    with pytest.raises(OutputValidationError) as out_err:
        await rt.arun(node(name="bad_cls_ret")(_SelfWidget.bad_return), 1)
    assert out_err.value.node_name == "bad_cls_ret"
    with pytest.raises(InputValidationError):
        await rt.arun(node(w.merge), "not-a-widget")

    def _pass_through(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def _inner(*args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

        return _inner

    @dataclass
    class _WrappedSelfCallable:
        value: int

        @_pass_through
        def __call__(self, other: SelfType) -> SelfType:
            return type(self)(value=self.value + other.value)

    class _SubWrappedSelfCallable(_WrappedSelfCallable):
        pass

    @dataclass
    class _BadWrappedSelfCallable:
        value: int

        @_pass_through
        def __call__(self, x: int) -> SelfType:
            return "not-self"  # type: ignore[return-value]

    inst = _WrappedSelfCallable(10)
    merged_w = await rt.arun(node(name="wrapped_self")(inst), {"value": "5"})
    assert isinstance(merged_w, _WrappedSelfCallable) and merged_w.value == 15
    with pytest.raises(InputValidationError):
        await rt.arun(node(name="wrapped_self_bad_in")(inst), "not-a-dict")
    with pytest.raises(OutputValidationError):
        await rt.arun(node(name="wrapped_self_bad_out")(_BadWrappedSelfCallable(1)), 2)

    sub_inst = _SubWrappedSelfCallable(20)
    merged_sub = await rt.arun(node(name="sub_wrapped_self")(sub_inst), {"value": "7"})
    assert isinstance(merged_sub, _SubWrappedSelfCallable) and merged_sub.value == 27

    # functools.partial around wrapped callable instance resolves typing.Self via SPI
    mw = PydanticValidationMiddleware()

    async def invoke_fn(call: NodeCall) -> Any:
        return call.spec.fn(*call.args, **call.kwargs)

    part_inst = functools.partial(inst)
    part_spec = NodeSpec(
        id="partial.self", name="partial_wrapped_self", fn=part_inst, is_async=False
    )
    res_part = await mw(
        NodeCall("r", "f", "/@partial_wrapped_self", part_spec, args=({"value": "3"},)),
        invoke_fn,
    )
    assert res_part == _WrappedSelfCallable(13)


def test_std_dataclass_and_typeddict_with_custom_field_validation_parity() -> None:
    @node
    def use_dc(item: _StdDCWithCustom) -> _StdDCWithCustom:
        return item

    @node
    def use_dc_list(items: list[_StdDCWithCustom]) -> list[_StdDCWithCustom]:
        return items

    @node
    def use_td(item: _StdTDWithCustom) -> _StdTDWithCustom:
        return item

    @node
    def use_td_list(items: list[_StdTDWithCustom]) -> list[_StdTDWithCustom]:
        return items

    rt = Runtime()
    h = _OpaqueHandle("h1")

    dc_out = rt.run(use_dc, {"handle": h, "count": "42"})
    assert isinstance(dc_out, _StdDCWithCustom) and dc_out.handle is h
    assert dc_out.count == 42
    assert not hasattr(_StdDCWithCustom, "__pydantic_config__")
    assert get_type_adapter(_StdDCWithCustom) is None
    assert rt.run(use_dc_list, [{"handle": h, "count": "42"}]) == [
        _StdDCWithCustom(handle=h, count=42)
    ]

    assert rt.run(use_td, {"handle": h, "count": "7"}) == {"handle": h, "count": 7}
    assert not hasattr(_StdTDWithCustom, "__pydantic_config__")
    assert rt.run(use_td_list, [{"handle": h, "count": "7"}]) == [
        {"handle": h, "count": 7}
    ]

    ann_out = validate_value(
        {"handle": h, "count": "5"}, Annotated[_StdDCWithCustom, "meta"]
    )
    assert isinstance(ann_out, _StdDCWithCustom) and ann_out.count == 5

    for target_node in (use_dc, use_td):
        with pytest.raises(InputValidationError) as struct_err:
            rt.run(target_node, {"handle": h, "count": "bad-int"})
        assert "count" in str(struct_err.value)
        assert "0.count" not in str(struct_err.value)

    with pytest.raises(InputValidationError) as custom_err:
        validate_value({"handle": h, "count": -3}, _StdDCWithCustomErr)
    assert "must be > 0, got -3" in str(custom_err.value)
    assert "0.count" not in str(custom_err.value)

    raw = _StrictStdDC(handle=h, count="ignored")  # type: ignore[arg-type]
    assert validate_value(raw, _StrictStdDC) is raw

    assert get_type_adapter(_ExtTDPlain) is not None
    assert validate_value({"count": "19"}, _ExtTDPlain) == {"count": 19}
    with pytest.raises(InputValidationError):
        validate_value({"count": "bad"}, _ExtTDPlain)

    assert validate_value({"handle": h, "count": "23"}, _ExtTDWithCustom) == {
        "handle": h,
        "count": 23,
    }
    with pytest.raises(InputValidationError) as ext_td_err:
        validate_value({"handle": h, "count": "bad"}, _ExtTDWithCustom)
    assert "count" in str(ext_td_err.value)
    assert "0.count" not in str(ext_td_err.value)


def test_lazy_validator_iterator_translates_errors_and_preserves_laziness() -> None:
    produced: list[Any] = []

    def bad_source() -> Generator[Any, None, None]:
        produced.append(1)
        yield "1"
        produced.append("bad")
        yield "bad"
        produced.append(3)
        yield 3

    @node
    def consume_iter(items: Iterable[int]) -> list[int]:
        return list(items)

    rt = Runtime()
    with pytest.raises(InputValidationError) as in_err:
        rt.run(consume_iter, bad_source())
    assert in_err.value.node_name == "consume_iter"
    assert "consume_iter(items)" in str(in_err.value)
    assert produced == [1, "bad"]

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
    assert out_produced == []
    assert "ValidatorIterator" in repr(it)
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
    assert arity_err.value.step_path == "/@unannotated"


def test_validation_plan_complex_signatures_step_path_and_cache_lifecycle() -> None:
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

    # Step path propagation on input, output, and lazy iterator validation errors
    @node
    def bad_out(x: int) -> int:
        return "not-an-int"  # type: ignore[return-value]

    @node
    def bad_stream() -> Iterable[int]:
        return iter(["1", "oops"])  # type: ignore[arg-type]

    flow_in = complex_sig(kw_only="ok")
    with pytest.raises(InputValidationError) as in_err:
        rt.run(flow_in, "bad")
    assert in_err.value.step_path == "/@complex_sig"

    with pytest.raises(OutputValidationError) as out_err:
        rt.run(bad_out, 1)
    assert out_err.value.step_path == "/@bad_out"

    it = iter(rt.run(bad_stream))
    assert next(it) == 1
    with pytest.raises(OutputValidationError) as iter_err:
        next(it)
    assert iter_err.value.step_path == "/@bad_stream"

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
