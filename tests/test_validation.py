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
