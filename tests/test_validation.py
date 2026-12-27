"""Tests for built-in streamlet.validation Pydantic v2 middleware."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

import pytest

from streamlet import Flow, Node, RetryPolicy, Runtime, node
from streamlet.exceptions import InputValidationError, OutputValidationError
from streamlet.validation import (
    PydanticValidationMiddleware,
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


def test_validation_disable_opt_out_subflow_bypass_and_skip_value() -> None:
    @node(meta={"validate": False})
    def unchecked(x: int) -> int:
        return x

    @node
    def leaf(x: int) -> int:
        return x + 1

    @node
    def make_subflow(x: int) -> Flow[int]:
        return leaf(x)

    class CustomRef:
        def __init__(self, v: Any) -> None:
            self.v = v

    @node
    def pass_ref(x: int) -> int:
        return x

    # Runtime(validate=False) disables default Pydantic validation cleanly
    assert Runtime(validate=False).run(pass_ref, "raw") == "raw"
    assert Runtime().with_(validate=False).run(pass_ref, "raw") == "raw"

    rt = Runtime(
        middlewares=[
            PydanticValidationMiddleware(skip_value=lambda v: isinstance(v, CustomRef))
        ]
    )
    assert rt.run(unchecked, "raw") == "raw"
    assert rt.run(make_subflow, "5") == 6
    ref = CustomRef("opaque")
    assert rt.run(pass_ref, ref) is ref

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
