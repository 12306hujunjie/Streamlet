"""Tests for built-in streamlet.validation Pydantic v2 middleware."""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

import pytest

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
