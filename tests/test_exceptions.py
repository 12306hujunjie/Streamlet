"""Unit tests for Streamlet v2 exception hierarchy."""

from __future__ import annotations

import streamlet
from streamlet import (
    MaxStepsExceededException,
    NodeRetryExhaustedException,
    NodeTimeoutException,
    StreamletException,
    UserBusinessException,
    ValidationInputException,
    ValidationOutputException,
    WiringError,
)


def test_exception_hierarchy_and_exports() -> None:
    exported = set(streamlet.__all__)
    expected = {
        "StreamletException",
        "WiringError",
        "ValidationInputException",
        "ValidationOutputException",
        "UserBusinessException",
        "NodeTimeoutException",
        "NodeRetryExhaustedException",
        "MaxStepsExceededException",
    }
    assert expected.issubset(exported)

    for exc_cls in (
        WiringError,
        ValidationInputException,
        ValidationOutputException,
        UserBusinessException,
        NodeTimeoutException,
        NodeRetryExhaustedException,
        MaxStepsExceededException,
    ):
        assert issubclass(exc_cls, StreamletException)


def test_streamlet_exception_base_fields() -> None:
    err = StreamletException("boom", node_name="fetch", attempt=2, detail="bad")
    assert str(err) == "boom"
    assert err.node_name == "fetch"
    assert err.context == {"attempt": 2, "detail": "bad"}
    assert err.retryable is False


def test_specialized_exception_attributes_and_retryability() -> None:
    wiring = WiringError("mismatch", node_name="join")
    assert wiring.retryable is False
    assert wiring.node_name == "join"

    val_in = ValidationInputException(
        "bad input", validation_error="err_in", node_name="parse"
    )
    assert val_in.retryable is False
    assert val_in.validation_error == "err_in"
    assert val_in.node_name == "parse"

    val_out = ValidationOutputException(
        "bad output", validation_error="err_out", node_name="emit"
    )
    assert val_out.retryable is False
    assert val_out.validation_error == "err_out"
    assert val_out.node_name == "emit"

    timeout_err = NodeTimeoutException(
        "timed out", node_name="slow", timeout_seconds=1.5
    )
    assert timeout_err.retryable is False
    assert timeout_err.timeout_seconds == 1.5
    assert timeout_err.node_name == "slow"

    root = RuntimeError("downstream down")
    exhausted = NodeRetryExhaustedException(
        "exhausted", node_name="api", retry_count=3, last_exception=root
    )
    assert exhausted.retryable is False
    assert exhausted.retry_count == 3
    assert exhausted.last_exception is root
    assert exhausted.node_name == "api"

    max_steps = MaxStepsExceededException(
        "cycle limit", node_name="iter", steps=11, max_steps=10
    )
    assert max_steps.retryable is False
    assert max_steps.steps == 11
    assert max_steps.max_steps == 10
    assert max_steps.node_name == "iter"


def test_user_business_exception_retryable_default_and_override() -> None:
    default_err = UserBusinessException("rate limited", node_name="charge", code=429)
    assert UserBusinessException.retryable is True
    assert default_err.retryable is True
    assert default_err.node_name == "charge"
    assert default_err.context == {"code": 429}

    fatal_err = UserBusinessException("invalid card", retryable=False, code=400)
    assert fatal_err.retryable is False
    assert fatal_err.context == {"code": 400}

    explicit_retry = UserBusinessException("transient", retryable=True)
    assert explicit_retry.retryable is True
