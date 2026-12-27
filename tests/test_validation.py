"""Tests for built-in streamlet.validation Pydantic v2 middleware."""

from __future__ import annotations

import functools
import sys
import warnings
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import pytest
from pydantic import AfterValidator, ConfigDict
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
from streamlet.validation import (
    PydanticValidationMiddleware,
    _validate_inputs,
    _validate_output,
    clear_adapter_cache,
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

    # Built-in default Runtime validates out of the box without extra plugins
    rt = Runtime()
    out = rt.run(process, {"id": "a", "value": "10"}, "2", "3", box={"x": "4"}, k="5")
    assert isinstance(out, ScoreModel) and out.score == 24

    assert validate_value({"tag": "ok"}, DictSchema) == {"tag": "ok"}
    assert get_type_adapter(Any) is None
    assert get_type_adapter(object) is None


def test_default_self_healing_output_retry_and_hard_input_error() -> None:
    attempts = 0

    @node(
        retry=RetryPolicy(
            max_attempts=3, backoff_s=0.0, retry_on=(OutputValidationError,)
        )
    )
    def flaky_llm(x: int) -> ScoreModel:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return {"score": "bad-int"}  # type: ignore[return-value]
        return {"score": x * 10}  # type: ignore[return-value]

    # Out-of-the-box onion: Retry -> Pydantic -> Timeout
    rt = Runtime()
    out = rt.run(flaky_llm, "4")
    assert isinstance(out, ScoreModel) and out.score == 40 and attempts == 3

    # InputValidationError is hard non-retryable
    in_calls = 0

    @node(retry=RetryPolicy(max_attempts=3, backoff_s=0.0, retry_on=(Exception,)))
    def strict_in(x: int) -> int:
        nonlocal in_calls
        in_calls += 1
        return x

    with pytest.raises(InputValidationError):
        rt.run(strict_in, "not-an-int")
    assert in_calls == 0

    # Argument binding error surfaces as InputValidationError
    with pytest.raises(InputValidationError, match="Binding failed"):
        rt.run(strict_in, 1, 2)


def test_validation_disable_opt_out_and_subflow_bypass() -> None:
    @node(meta={"validate": False})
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

    # Runtime(validate=False) disables default Pydantic validation cleanly
    assert Runtime(validate=False).run(pass_int, "raw") == "raw"
    assert Runtime().with_(validate=False).run(pass_int, "raw") == "raw"

    rt = Runtime(middlewares=[PydanticValidationMiddleware()])
    assert rt.run(unchecked, "raw") == "raw"
    assert rt.run(make_subflow, "5") == 6

    # validate_outputs=False skips output validation
    @node
    def loose_out(x: int) -> int:
        return "not-int"  # type: ignore[return-value]

    rt_in_only = Runtime(
        middlewares=[PydanticValidationMiddleware(validate_outputs=False)]
    )
    assert rt_in_only.run(loose_out, "3") == "not-int"


def test_pep563_unresolvable_local_forward_ref_warns_once() -> None:
    clear_adapter_cache()

    def build_local() -> Node[Any, Any]:
        class LocalOnly:
            v: int

        @node
        def takes_local(m: LocalOnly) -> int:
            return 1

        return takes_local

    local_node = build_local()
    rt = Runtime()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert rt.run(local_node, "any") == 1
        assert rt.run(local_node, "any-again") == 1
    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(rt_warns) == 1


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
            max_attempts=2, backoff_s=0.0, retry_on=(OutputValidationError,)
        ),
    )(flaky_inst)
    healed = rt.run(flaky_node, "6")
    assert isinstance(healed, ScoreModel) and healed.score == 12
    assert flaky_inst.calls == 2

    # Unresolvable forward ref inside callable instance __call__ falls back cleanly
    clear_adapter_cache()

    def build_local_callable() -> Node[Any, Any]:
        class LocalOnly:
            v: int

        @dataclass
        class LocalCallable:
            tag: str = "x"

            def __call__(self, m: LocalOnly, n: int) -> int:
                return n + 1

        return node(name="local_callable")(LocalCallable())

    local_callable = build_local_callable()
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert rt.run(local_callable, "opaque", "4") == 5


def test_full_callable_reflection_matrix_and_error_attribution() -> None:
    # 1. Plain class without class attribute annotations
    class PlainClass:
        def __init__(self, count: int, label: str = "ok") -> None:
            self.count = count
            self.label = label

    # 2. Plain class with shadowing class attribute annotation
    class ShadowClass:
        count: str = "shadow"

        def __init__(self, count: int) -> None:
            self.count = count

    # 3. Plain class without custom __init__ (object.__init__)
    class EmptyClass:
        pass

    # 4. Inherited __call__
    class BaseCallable:
        def __call__(self, x: int) -> int:
            return x * 2

    class SubCallable(BaseCallable):
        pass

    # 5. Wrapped callable instance (__wrapped__ on instance & on __call__)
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

    # 6. Bound method & staticmethod
    class Ops:
        def __init__(self, bias: int) -> None:
            self.bias = bias

        def add(self, x: int) -> int:
            return x + self.bias

        @staticmethod
        def triple(x: int) -> int:
            return x * 3

    # 7. Function with no return annotation skips output validation
    @node
    def no_return_ann(x: int):  # type: ignore[no-untyped-def]
        return {"raw": x}

    rt = Runtime()

    plain_node = node(PlainClass)
    plain_inst = rt.run(plain_node, "7")
    assert isinstance(plain_inst, PlainClass) and plain_inst.count == 7
    with pytest.raises(InputValidationError) as plain_err:
        rt.run(plain_node, "bad")
    assert plain_err.value.node_name == "PlainClass"

    shadow_node = node(ShadowClass)
    shadow_inst = rt.run(shadow_node, "9")
    assert isinstance(shadow_inst, ShadowClass) and shadow_inst.count == 9
    with pytest.raises(InputValidationError):
        rt.run(shadow_node, "not-int")

    assert isinstance(rt.run(node(EmptyClass)), EmptyClass)

    # BaseModel subclass
    model_node = node(ItemModel)
    model_inst = rt.run(model_node, id="m1", value="42")
    assert isinstance(model_inst, ItemModel) and model_inst.value == 42
    with pytest.raises(InputValidationError):
        rt.run(model_node, id="m1", value="bad")

    # @dataclass class constructor
    dc_node = node(DataBox)
    dc_inst = rt.run(dc_node, "12")
    assert isinstance(dc_inst, DataBox) and dc_inst.x == 12

    # Inherited __call__, wrapped instance, wrapped __call__, bound method, staticmethod
    assert rt.run(node(SubCallable()), "5") == 10
    assert rt.run(node(WrappedInstance()), "5") == 105
    with pytest.raises(InputValidationError):
        rt.run(node(WrappedInstance()), "bad")
    assert rt.run(node(WrappedCallMethod()), "6") == 106
    assert rt.run(node(Ops(3).add), "4") == 7
    assert rt.run(node(staticmethod(Ops.triple)), "4") == 12
    assert rt.run(no_return_ann, "3") == {"raw": 3}

    # functools.partial validation directly via validation helpers
    def add_pair(a: int, b: int) -> int:
        return a + b

    part = functools.partial(add_pair, 10)
    v_args, v_kwargs = _validate_inputs(part, ("5",), {}, node_name="p_node")
    assert v_args == (5,) and v_kwargs == {}
    assert _validate_output(part, "15", node_name="p_node") == 15
    with pytest.raises(InputValidationError) as part_err:
        _validate_inputs(part, ("bad",), {}, node_name="p_node")
    assert part_err.value.node_name == "p_node"

    # M-8: Error attribution sets node_name and NEVER leaks secret repr(fn) fields
    @dataclass
    class SecretClient:
        api_key: str

        def __call__(self, x: int) -> int:
            return "not-an-int"  # type: ignore[return-value]

    secret_node = node(name="secret_call")(SecretClient(api_key="sk-top-secret-999"))
    with pytest.raises(InputValidationError) as in_exc:
        rt.run(secret_node, "bad-int")
    assert in_exc.value.node_name == "secret_call"
    assert "sk-top-secret-999" not in str(in_exc.value)

    with pytest.raises(InputValidationError) as bind_exc:
        rt.run(secret_node, 1, 2)
    assert bind_exc.value.node_name == "secret_call"
    assert "sk-top-secret-999" not in str(bind_exc.value)

    with pytest.raises(OutputValidationError) as out_exc:
        rt.run(secret_node, 1)
    assert out_exc.value.node_name == "secret_call"
    assert "sk-top-secret-999" not in str(out_exc.value)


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

    @node(void=True)
    def void_src() -> None:
        return None

    rt_val = Runtime(validate=True)
    rt_raw = Runtime(validate=False)

    # Direct entry calls: validate=True matches validate=False exactly
    expected_f = (10, 1, 2, {"x": 99, "y": 88})
    assert rt_val.run(f, 10, x=99, y=88) == expected_f
    assert rt_raw.run(f, 10, x=99, y=88) == expected_f
    assert rt_val.run(f, "10", z="5", x=99, y=88, extra="ok") == (
        10,
        1,
        5,
        {"x": 99, "y": 88, "extra": "ok"},
    )

    # Omitted optional pos-only + **kw: int coercion and validation
    assert rt_val.run(g, x=99) == (0, {"x": 99})
    assert rt_raw.run(g, x=99) == (0, {"x": 99})
    assert rt_val.run(g, x="99") == (0, {"x": 99})
    with pytest.raises(InputValidationError) as bad_kw:
        rt_val.run(g, x="bad")
    assert bad_kw.value.node_name == "g"

    # Piped and void-upstream bound flows: validate=True matches validate=False
    flow_piped = src >> f(x=99, y=88)
    assert rt_val.run(flow_piped, 10) == expected_f
    assert rt_raw.run(flow_piped, 10) == expected_f

    flow_void = void_src >> g(x=99)
    assert rt_val.run(flow_void) == (0, {"x": 99})
    assert rt_raw.run(flow_void) == (0, {"x": 99})

    # Without **kw, pos-only passed by keyword still raises InputValidationError
    with pytest.raises(InputValidationError, match="Binding failed"):
        rt_val.run(no_var_kw, x=99)


def test_explicit_signature_and_basemodel_custom_init_reflection() -> None:
    import inspect

    from pydantic import BaseModel

    # A-04: Wrapper with __wrapped__ + explicit __signature__ stops at __signature__
    def orig_fn(x: str) -> str:
        return x

    @functools.wraps(orig_fn)
    def sig_override(*args: Any, **kwargs: Any) -> Any:
        return args[0] + 10

    sig_override.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        parameters=[
            inspect.Parameter(
                "n",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation="int",
            )
        ],
        return_annotation="int",
    )

    rt = Runtime()
    sig_node = node(name="sig_override")(sig_override)
    assert rt.run(sig_node, "5") == 15
    with pytest.raises(InputValidationError):
        rt.run(sig_node, "not-an-int")

    @functools.wraps(orig_fn)
    def bad_ret_sig(*args: Any, **kwargs: Any) -> Any:
        return "not-an-int"

    bad_ret_sig.__signature__ = sig_override.__signature__  # type: ignore[attr-defined]
    with pytest.raises(OutputValidationError):
        rt.run(node(name="bad_ret")(bad_ret_sig), "3")

    # A-04: BaseModel with custom __init__ validates __init__ params, not -> None
    class CustomInitModel(BaseModel):
        total: int

        def __init__(self, raw: int) -> None:
            super().__init__(total=raw * 2)

    custom_model_node = node(CustomInitModel)
    inst = rt.run(custom_model_node, "21")
    assert isinstance(inst, CustomInitModel) and inst.total == 42
    with pytest.raises(InputValidationError):
        rt.run(custom_model_node, "bad")

    # Plain class with explicit __signature__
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
    sc_inst = rt.run(node(SigClass), "8")
    assert isinstance(sc_inst, SigClass) and sc_inst.value == 8


def test_warned_unresolvable_cache_is_bounded_and_thread_safe() -> None:
    import threading

    from streamlet import validation

    clear_adapter_cache()
    barrier = threading.Barrier(4)

    def worker(worker_id: int) -> None:
        barrier.wait()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for idx in range(300):
                validation._warn_unresolvable(
                    f"fn_{worker_id}_{idx}", "MissingType", NameError("missing")
                )

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(validation._WARNED_UNRESOLVABLE) <= validation._ADAPTER_CACHE_SIZE
    assert len(validation._WARNED_UNRESOLVABLE) == validation._ADAPTER_CACHE_SIZE
    clear_adapter_cache()
    assert len(validation._WARNED_UNRESOLVABLE) == 0


def test_unhashable_annotated_unannotated_param_and_forward_ref() -> None:
    from typing import ForwardRef

    # 1. Unhashable Annotated metadata triggers uncached TypeAdapter build path
    unhashable_ann = Annotated[int, {"meta": 1}]
    assert validate_value("42", unhashable_ann) == 42
    with pytest.raises(InputValidationError):
        validate_value("not-int", unhashable_ann)

    @node
    def takes_unhashable(x: Annotated[int, {"meta": 1}]) -> int:
        return x + 1

    rt = Runtime()
    assert rt.run(takes_unhashable, "9") == 10
    with pytest.raises(InputValidationError):
        rt.run(takes_unhashable, "bad")

    # 2. Unannotated parameter is skipped while annotated sibling is validated
    @node
    def mixed_ann(raw, count: int) -> tuple[Any, int]:  # type: ignore[no-untyped-def]
        return raw, count

    sentinel = object()
    assert rt.run(mixed_ann, sentinel, "5") == (sentinel, 5)
    with pytest.raises(InputValidationError):
        rt.run(mixed_ann, sentinel, "bad")

    # 3. Explicit ForwardRef annotation resolution (resolvable and unresolvable)
    import inspect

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

    clear_adapter_cache()

    def f_missing(x: Any) -> Any:
        return x

    f_missing.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        parameters=[
            inspect.Parameter(
                "x",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=ForwardRef("DefinitelyMissingSymbol"),
            )
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert rt.run(node(name="f_missing")(f_missing), "opaque") == "opaque"
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)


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
    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert rt_warns == []

    with pytest.raises(InputValidationError):
        rt.run(ns["bounded"], "not-int", 1)
    with pytest.raises(InputValidationError):
        rt.run(ns["adder_node"], "tag", "not-int")
    with pytest.raises(InputValidationError):
        rt.run(ns["method_node"], "a", "b", "not-int")


def test_typing_self_on_classmethod_and_bound_methods() -> None:
    import operator
    import typing

    from streamlet.validation import _substitute_self

    rt = Runtime()
    w = rt.run(node(_SelfWidget.from_value), "7")
    assert isinstance(w, _SelfWidget) and w.value == 7

    assert rt.run(node(_SelfWidget.maybe_build), None) is None
    w2 = rt.run(node(_SelfWidget.maybe_build), "9")
    assert isinstance(w2, _SelfWidget) and w2.value == 9

    many = rt.run(node(_SelfWidget.build_many), ["1", "2"])
    assert many == [_SelfWidget(1), _SelfWidget(2)]

    merged = rt.run(node(w.merge), {"value": "3"})
    assert isinstance(merged, _SelfWidget) and merged.value == 10

    pair = rt.run(
        node(w.transform),
        lambda item: _SelfWidget(item.value * 2),
        {"value": "4"},
    )
    assert pair == (_SelfWidget(14), _SelfWidget(4))

    with pytest.raises(OutputValidationError) as out_err:
        rt.run(node(name="bad_cls_ret")(_SelfWidget.bad_return), 1)
    assert out_err.value.node_name == "bad_cls_ret"

    with pytest.raises(InputValidationError):
        rt.run(node(w.merge), "not-a-widget")

    # Cross-version _substitute_self coverage: PEP 604 UnionType, typing.Union,
    # Callable[..., Self], and Literal
    assert _substitute_self(list[SelfType] | None, _SelfWidget) == (
        list[_SelfWidget] | None
    )
    union_ann = operator.getitem(typing.Union, (list[SelfType], type(None)))
    assert _substitute_self(union_ann, _SelfWidget) == (list[_SelfWidget] | None)
    assert (
        _substitute_self(Callable[..., SelfType], _SelfWidget)
        == Callable[..., _SelfWidget]
    )
    lit_ann = Literal["a", 1]
    assert _substitute_self(lit_ann, _SelfWidget) is lit_ann

    # Wrapped callable instance __call__ with @functools.wraps resolves typing.Self
    from streamlet.validation import _resolve_owner_class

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
    merged_w = rt.run(node(name="wrapped_self")(inst), {"value": "5"})
    assert isinstance(merged_w, _WrappedSelfCallable) and merged_w.value == 15

    with pytest.raises(InputValidationError):
        rt.run(node(name="wrapped_self_bad_in")(inst), "not-a-dict")

    with pytest.raises(OutputValidationError):
        rt.run(node(name="wrapped_self_bad_out")(_BadWrappedSelfCallable(1)), 2)

    sub_inst = _SubWrappedSelfCallable(20)
    merged_sub = rt.run(node(name="sub_wrapped_self")(sub_inst), {"value": "7"})
    assert isinstance(merged_sub, _SubWrappedSelfCallable) and merged_sub.value == 27

    # functools.partial around wrapped callable instance resolves instance class,
    # whereas functools.partial around a plain function resolves owner to None
    part_inst = functools.partial(inst)
    part_args, part_kwargs = _validate_inputs(
        part_inst, ({"value": "3"},), {}, node_name="partial_wrapped_self"
    )
    assert part_args == (_WrappedSelfCallable(3),) and part_kwargs == {}
    assert _validate_output(
        part_inst, {"value": "13"}, node_name="partial_wrapped_self"
    ) == _WrappedSelfCallable(13)

    def _plain_fn(x: int) -> int:
        return x

    part_plain = functools.partial(_plain_fn, 1)
    assert _resolve_owner_class(part_plain, _plain_fn, _plain_fn) is None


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

    # Bare and list[] coerce and validate identically without mutating user classes
    dc_out = rt.run(use_dc, {"handle": h, "count": "42"})
    assert isinstance(dc_out, _StdDCWithCustom) and dc_out.handle is h
    assert dc_out.count == 42
    assert not hasattr(_StdDCWithCustom, "__pydantic_config__")
    assert get_type_adapter(_StdDCWithCustom) is None

    dc_list_out = rt.run(use_dc_list, [{"handle": h, "count": "42"}])
    assert dc_list_out == [_StdDCWithCustom(handle=h, count=42)]

    td_out = rt.run(use_td, {"handle": h, "count": "7"})
    assert td_out == {"handle": h, "count": 7}
    assert not hasattr(_StdTDWithCustom, "__pydantic_config__")
    assert rt.run(use_td_list, [{"handle": h, "count": "7"}]) == [
        {"handle": h, "count": 7}
    ]

    # Annotated stdlib dataclass with custom field also validated cleanly
    ann_out = validate_value(
        {"handle": h, "count": "5"}, Annotated[_StdDCWithCustom, "meta"]
    )
    assert isinstance(ann_out, _StdDCWithCustom) and ann_out.count == 5

    # Error path strips synthetic leading tuple index '0'
    with pytest.raises(InputValidationError) as dc_err:
        rt.run(use_dc, {"handle": h, "count": "bad-int"})
    assert "count" in str(dc_err.value)
    assert "0.count" not in str(dc_err.value)

    with pytest.raises(InputValidationError) as td_err:
        rt.run(use_td, {"handle": h, "count": "bad-int"})
    assert "count" in str(td_err.value)
    assert "0.count" not in str(td_err.value)

    # Custom PydanticCustomError code also strips leading 0 cleanly
    with pytest.raises(InputValidationError) as custom_err:
        validate_value({"handle": h, "count": -3}, _StdDCWithCustomErr)
    assert "must be > 0, got -3" in str(custom_err.value)
    assert "0.count" not in str(custom_err.value)

    # Explicit __pydantic_config__ is respected (not bypassed by tuple proxy)
    raw = _StrictStdDC(handle=h, count="ignored")  # type: ignore[arg-type]
    assert validate_value(raw, _StrictStdDC) is raw

    # typing_extensions.TypedDict (plain and custom-field) works on ALL Python 3.10-3.14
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
    # 1. Input Iterable[int] stays lazy and translates bad item to InputValidationError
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
        out: list[int] = []
        for item in items:
            out.append(item)
        return out

    rt = Runtime()
    with pytest.raises(InputValidationError) as in_err:
        rt.run(consume_iter, bad_source())
    assert in_err.value.node_name == "consume_iter"
    assert "consume_iter(items)" in str(in_err.value)
    assert produced == [1, "bad"]

    # 2. Output Iterable[int] / Generator[int, None, None] stays lazy and raises
    #    OutputValidationError during consumption (never raw pydantic ValidationError)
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
    assert next(it) == 10
    assert out_produced == [10]
    with pytest.raises(OutputValidationError) as out_err:
        next(it)
    assert out_err.value.node_name == "stream_ints"
    assert "stream_ints -> return" in str(out_err.value)

    gen_it = rt.run(stream_gen)
    assert next(gen_it) == 20
    with pytest.raises(OutputValidationError) as gen_err:
        next(gen_it)
    assert gen_err.value.node_name == "stream_gen"

    # 3. PydanticValidationMiddleware rejects non-bool validate_outputs
    with pytest.raises(TypeError, match="validate_outputs must be a bool"):
        PydanticValidationMiddleware(validate_outputs="false")  # type: ignore[arg-type]
