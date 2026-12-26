"""Tests for top-level exports, exception hierarchy, control signals, and SPI DTOs."""

from __future__ import annotations

import copy
import pickle

import pytest

import streamlet
from streamlet import ErrorRecord, Result, StreamletError, WiringError
from streamlet.exceptions import (
    FlowControlSignal,
    FlowControlSignalGroup,
    FlowTimeoutError,
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
    RetryExhaustedError,
    SyncAwaitableError,
)


def test_top_level_exports_exact_15() -> None:
    expected = {
        "Error",
        "ErrorRecord",
        "Flow",
        "Node",
        "Result",
        "RetryPolicy",
        "Runtime",
        "StreamletError",
        "WiringError",
        "current_flow",
        "loop",
        "named",
        "node",
        "par",
        "safe",
    }
    assert len(streamlet.__all__) == 15
    assert set(streamlet.__all__) == expected
    for name in expected:
        assert hasattr(streamlet, name)


def test_exception_hierarchy_and_retryable_defaults() -> None:
    assert StreamletError("e").retryable is False
    assert StreamletError("e", retryable=True).retryable is True
    assert WiringError("w").retryable is False
    assert InputValidationError("i").retryable is False
    assert OutputValidationError("o").retryable is False
    assert NodeTimeoutError("t", timeout_seconds=1.5).retryable is True
    assert isinstance(NodeTimeoutError("t"), TimeoutError)
    assert FlowTimeoutError("ft", timeout_seconds=5.0).retryable is False
    assert isinstance(FlowTimeoutError("ft"), TimeoutError)
    assert RetryExhaustedError("r").retryable is False
    assert SyncAwaitableError("s").retryable is False
    assert isinstance(SyncAwaitableError("s"), TypeError)
    assert issubclass(FlowControlSignal, BaseException)
    assert not issubclass(FlowControlSignal, Exception)
    assert issubclass(FlowControlSignalGroup, FlowControlSignal)


@pytest.mark.parametrize(
    "exc",
    [
        StreamletError("base", node_name="n1", retryable=True, context={"k": 1}),
        WiringError("wire", node_name="n2"),
        InputValidationError("in"),
        OutputValidationError("out"),
        NodeTimeoutError("nt", timeout_seconds=2.5, node_name="n3"),
        FlowTimeoutError("ft", timeout_seconds=9.0),
        RetryExhaustedError(
            "exhausted",
            attempts=3,
            last_exception=ValueError("root"),
            node_name="n4",
        ),
        SyncAwaitableError("awaitable", node_name="n5"),
        FlowControlSignal("pause", step_path="/x[hitl:a]", payload={"id": 1}),
        FlowControlSignalGroup(
            "multi",
            signals=(FlowControlSignal("a"), FlowControlSignal("b")),
            step_path="/",
        ),
    ],
)
def test_exceptions_and_signals_pickle_and_deepcopy(exc: BaseException) -> None:
    unpickled = pickle.loads(pickle.dumps(exc))
    deepcopied = copy.deepcopy(exc)
    assert type(unpickled) is type(exc)
    assert type(deepcopied) is type(exc)
    assert str(unpickled) == str(exc)
    assert str(deepcopied) == str(exc)
    if isinstance(exc, RetryExhaustedError):
        assert isinstance(unpickled, RetryExhaustedError)
        assert unpickled.attempts == 3
        assert isinstance(unpickled.last_exception, ValueError)
        assert isinstance(unpickled.__cause__, ValueError)
    if isinstance(exc, FlowControlSignalGroup):
        assert isinstance(unpickled, FlowControlSignalGroup)
        assert len(unpickled.signals) == 2


def test_error_record_mro_cause_and_cycle_guard() -> None:
    root = KeyError("missing")
    wrapper = RuntimeError("outer")
    wrapper.__cause__ = root
    rec = ErrorRecord.from_exception(wrapper)
    assert rec.matches(RuntimeError, Exception)
    assert not rec.matches()
    assert not rec.matches(ValueError)
    assert rec.cause is not None
    assert rec.cause.matches(KeyError, LookupError)

    # Implicit __context__ vs suppressed context
    try:
        try:
            raise ValueError("inner")
        except ValueError:
            raise RuntimeError("ctx")  # noqa: B904
    except RuntimeError as err:
        rec_ctx = ErrorRecord.from_exception(err)
        assert rec_ctx.cause is not None and rec_ctx.cause.matches(ValueError)

    try:
        try:
            raise ValueError("suppressed")
        except ValueError:
            raise RuntimeError("clean") from None
    except RuntimeError as err:
        assert ErrorRecord.from_exception(err).cause is None

    # Fallback to last_exception when __cause__ cleared manually
    rerr = RetryExhaustedError("x", attempts=2, last_exception=ValueError("v"))
    rerr.__cause__ = None
    rec_r = ErrorRecord.from_exception(rerr)
    assert rec_r.cause is not None and rec_r.cause.matches(ValueError)

    # Cycle protection
    e1 = ValueError("a")
    e2 = ValueError("b")
    e1.__cause__ = e2
    e2.__cause__ = e1
    rec_cyc = ErrorRecord.from_exception(e1)
    assert rec_cyc.cause is not None and rec_cyc.cause.cause is None


def test_result_invariants_and_unwrap() -> None:
    ok = Result.success(42)
    assert ok.ok and ok.unwrap() == 42

    err = ErrorRecord.from_exception(ValueError("bad"))
    fail = Result.failure(err)
    assert not fail.ok
    with pytest.raises(StreamletError, match="ValueError: bad"):
        fail.unwrap()

    err_empty = ErrorRecord("builtins.ValueError", ("builtins.Exception",), "")
    with pytest.raises(StreamletError, match="builtins.ValueError"):
        Result.failure(err_empty).unwrap()

    with pytest.raises(ValueError, match="cannot carry an error"):
        Result(ok=True, value=1, error=err)
    with pytest.raises(ValueError, match="must carry an ErrorRecord"):
        Result(ok=False, value=None, error=None)
    with pytest.raises(ValueError, match="cannot carry a value"):
        Result(ok=False, value=1, error=err)
