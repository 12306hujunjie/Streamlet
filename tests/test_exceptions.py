"""Tests for top-level exports, exception hierarchy, control signals, and SPI DTOs."""

from __future__ import annotations

import copy
import pickle

import pytest

import streamlet
from streamlet import ErrorRecord, Result, StreamletError, WiringError
from streamlet.exceptions import (
    FlowControlSignal,
    FlowTimeoutError,
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
    RetryExhaustedError,
    RoutingError,
    SyncAwaitableError,
)
from streamlet.spi import NodeCall, dumps, loads
from tests.conftest import ExcGroup


class _CustomSlottedError(StreamletError):
    __slots__ = ("code", "__secret")

    def __init__(self, code: int, *, detail: str, secret: str) -> None:
        self.code = code
        self.__secret = secret
        self.detail = detail
        super().__init__(f"{code}: {detail}")

    @property
    def secret(self) -> str:
        return self.__secret


class _CustomSlottedSignal(FlowControlSignal):
    __slots__ = ("ticket",)

    def __init__(self, ticket: str, *, ttl: int) -> None:
        self.ticket = ticket
        self.ttl = ttl
        super().__init__(f"ticket:{ticket}", step_path="/x[hitl:wait]")


class ___(StreamletError):
    __slots__ = ("__token",)

    def __init__(self, token: str) -> None:
        self.__token = token
        super().__init__(f"underscore:{token}")

    @property
    def token(self) -> str:
        return self.__token


def test_top_level_exports_exact_19() -> None:
    expected = {
        "Error",
        "ErrorRecord",
        "Flow",
        "Node",
        "OutputValidationError",
        "Result",
        "RetryPolicy",
        "RoutingError",
        "Runtime",
        "StreamletError",
        "WiringError",
        "current_flow",
        "each",
        "loop",
        "named",
        "node",
        "par",
        "route",
        "safe",
    }
    assert len(streamlet.__all__) == 19
    assert set(streamlet.__all__) == expected
    assert streamlet.__all__ == sorted(
        streamlet.__all__, key=lambda s: (s.islower(), s)
    )
    for name in expected:
        assert hasattr(streamlet, name)


def test_exception_hierarchy_and_retryable_defaults() -> None:
    assert StreamletError("e").retryable is False
    assert StreamletError("e", retryable=True).retryable is True
    assert WiringError("w").retryable is False
    assert InputValidationError("i").retryable is False
    assert OutputValidationError("o").retryable is False
    assert RoutingError("rt").retryable is False
    assert RoutingError("rt", step_path="/s1/$route").step_path == "/s1/$route"
    assert isinstance(RoutingError("rt"), StreamletError)
    assert NodeTimeoutError("t", timeout_seconds=1.5).retryable is True
    assert isinstance(NodeTimeoutError("t"), TimeoutError)
    assert FlowTimeoutError("ft", timeout_seconds=5.0).retryable is False
    assert isinstance(FlowTimeoutError("ft"), TimeoutError)
    assert RetryExhaustedError("r").retryable is False
    assert SyncAwaitableError("s").retryable is False
    assert isinstance(SyncAwaitableError("s"), TypeError)
    assert issubclass(FlowControlSignal, BaseException)
    assert not issubclass(FlowControlSignal, Exception)


@pytest.mark.parametrize(
    "exc",
    [
        StreamletError("base", node_name="n1", retryable=True, context={"k": 1}),
        WiringError("wire", node_name="n2"),
        InputValidationError("in"),
        OutputValidationError("out"),
        RoutingError("miss", step_path="/s1/$route"),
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
    ],
)
def test_exceptions_and_signals_serialize_and_deepcopy(exc: BaseException) -> None:
    unpickled = pickle.loads(pickle.dumps(exc))
    cloud_unpickled = loads(dumps(exc))
    deepcopied = copy.deepcopy(exc)
    for copy_obj in (unpickled, cloud_unpickled, deepcopied):
        assert type(copy_obj) is type(exc)
        assert str(copy_obj) == str(exc)
    if isinstance(exc, RetryExhaustedError):
        assert isinstance(unpickled, RetryExhaustedError)
        assert unpickled.attempts == 3
        assert isinstance(unpickled.last_exception, ValueError)
        assert isinstance(unpickled.__cause__, ValueError)
    if isinstance(exc, RoutingError):
        assert isinstance(unpickled, RoutingError)
        assert isinstance(cloud_unpickled, RoutingError)
        assert unpickled.step_path == "/s1/$route"
        assert cloud_unpickled.step_path == "/s1/$route"
    if isinstance(exc, FlowControlSignal):
        assert isinstance(cloud_unpickled, FlowControlSignal)
        assert cloud_unpickled.step_path == "/x[hitl:a]"
        assert cloud_unpickled.payload == {"id": 1}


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


def test_custom_exception_and_signal_subclass_serialization() -> None:
    err = _CustomSlottedError(503, detail="upstream down", secret="tok-1")
    sig = _CustomSlottedSignal("t-42", ttl=60)
    for obj in (err, sig):
        for cloned in (
            pickle.loads(pickle.dumps(obj)),
            loads(dumps(obj)),
            copy.deepcopy(obj),
        ):
            assert type(cloned) is type(obj)
            assert str(cloned) == str(obj)
            if isinstance(obj, _CustomSlottedError):
                assert isinstance(cloned, _CustomSlottedError)
                assert cloned.code == 503
                assert cloned.detail == "upstream down"
                assert cloned.secret == "tok-1"
            else:
                assert isinstance(cloned, _CustomSlottedSignal)
                assert cloned.ticket == "t-42"
                assert cloned.ttl == 60
                assert cloned.step_path == "/x[hitl:wait]"


def test_error_record_unified_retryable_sub_errors_and_unwrap() -> None:
    # Unified retryable via is_exception_retryable (A-15)
    eg_blocked = ExcGroup("eg", [ValueError("ok"), InputValidationError("bad-in")])
    rec_blocked = ErrorRecord.from_exception(eg_blocked)
    assert rec_blocked.retryable is False
    assert len(rec_blocked.sub_errors) == 2
    assert rec_blocked.sub_errors[0].matches(ValueError)
    assert rec_blocked.sub_errors[1].matches(InputValidationError)
    assert not rec_blocked.matches(ValueError)
    assert rec_blocked.matches(ValueError, InputValidationError)

    eg_same = ExcGroup("eg", [ValueError("v1"), ExcGroup("sub", [ValueError("v2")])])
    rec_same = ErrorRecord.from_exception(eg_same)
    assert rec_same.retryable is True
    assert len(rec_same.sub_errors) == 2
    assert rec_same.matches(ValueError)
    assert rec_same.cause is not None

    # node_name & step_path capture + structured Result.unwrap() (A-15)
    sig = FlowControlSignal("wait", step_path="/x[hitl:a]")
    rec_sig = ErrorRecord.from_exception(sig)
    assert rec_sig.retryable is False
    assert rec_sig.step_path == "/x[hitl:a]"

    in_err = InputValidationError("bad input", node_name="parse_step")
    rec_in = ErrorRecord.from_exception(in_err)
    assert rec_in.retryable is False
    assert rec_in.node_name == "parse_step"

    rt_err = RoutingError("no branch", step_path="/s1/$route")
    rec_rt = ErrorRecord.from_exception(rt_err)
    assert rec_rt.retryable is False
    assert rec_rt.step_path == "/s1/$route"
    assert rec_rt.matches(RoutingError, StreamletError)
    with pytest.raises(StreamletError) as unwrapped:
        Result.failure(rec_in).unwrap()
    assert unwrapped.value.node_name == "parse_step"
    assert unwrapped.value.retryable is False
    assert unwrapped.value.context == {"error": rec_in}

    # NodeCall strips flow_timeout_s as transient on serialization (A-18)
    @streamlet.node
    def identity(x: int) -> int:
        return x

    call = NodeCall(
        run_id="r",
        flow_name="f",
        step_path="/@identity",
        spec=identity.spec,
        args=(1,),
        flow_timeout_s=12.5,
    )
    restored_call = loads(dumps(call))
    assert restored_call.flow_timeout_s is None


def test_cyclic_exceptions_signals_and_all_underscore_slot_serialization() -> None:
    # 1. Direct & indirect self-reference in StreamletError.context
    self_err = StreamletError("self-ref", node_name="n1")
    self_err.context["self"] = self_err

    # 2. Mutual reference between two StreamletErrors
    peer_a = NodeTimeoutError("peer-a", timeout_seconds=1.5, node_name="a")
    peer_b = FlowTimeoutError("peer-b", timeout_seconds=3.0, node_name="b")
    peer_a.context["peer"] = peer_b
    peer_b.context["peer"] = peer_a

    # 3. RetryExhaustedError with cyclic last_exception back-reference
    cause_err = StreamletError("root-cause")
    retry_err = RetryExhaustedError(
        "exhausted", attempts=2, last_exception=cause_err, node_name="r"
    )
    cause_err.context["parent"] = retry_err

    # 4. FlowControlSignal cyclic payload
    sig = FlowControlSignal("pause", step_path="/x[hitl:wait]")
    sig.payload = {"self": sig}

    # 5. All-underscore class name with private __slot (not mangled per Python rules)
    under_err = ___("secret-val")

    for clone in (
        lambda obj: pickle.loads(pickle.dumps(obj)),
        lambda obj: loads(dumps(obj)),
        copy.deepcopy,
    ):
        c_self = clone(self_err)
        assert isinstance(c_self, StreamletError)
        assert c_self is not self_err
        assert c_self.context["self"] is c_self
        assert c_self.node_name == "n1"

        c_a = clone(peer_a)
        assert isinstance(c_a, NodeTimeoutError)
        c_b = c_a.context["peer"]
        assert isinstance(c_b, FlowTimeoutError)
        assert c_b.context["peer"] is c_a
        assert c_a.timeout_seconds == 1.5 and c_b.timeout_seconds == 3.0

        c_retry = clone(retry_err)
        assert isinstance(c_retry, RetryExhaustedError)
        assert isinstance(c_retry.last_exception, StreamletError)
        assert c_retry.__cause__ is c_retry.last_exception
        assert c_retry.last_exception.context["parent"] is c_retry

        c_sig = clone(sig)
        assert isinstance(c_sig, FlowControlSignal)
        assert c_sig.payload["self"] is c_sig
        assert c_sig.step_path == "/x[hitl:wait]"

        c_under = clone(under_err)
        assert isinstance(c_under, ___)
        assert c_under.token == "secret-val"
        assert hasattr(c_under, "__token")

    # Standard dict state compatibility in __setstate__ & invalid state guard
    plain = StreamletError("base")
    plain.__setstate__({"node_name": "restored", "retryable": True})
    assert plain.node_name == "restored" and plain.retryable is True
    with pytest.raises(TypeError, match="Unsupported exception state"):
        plain.__setstate__("invalid-state")
