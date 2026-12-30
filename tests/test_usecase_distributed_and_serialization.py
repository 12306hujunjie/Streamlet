"""User usecase tests: serialization, structure hashes, and spawn workers."""

from __future__ import annotations

import concurrent.futures
import copy
import functools
import json
import multiprocessing
import os
import pickle
import subprocess
import sys
import threading
import types
from enum import Enum
from typing import Any

import pytest

from streamlet import (
    ErrorRecord,
    FlowDefinitionError,
    InputValidationError,
    OutputValidationError,
    RoutingError,
    Runtime,
    StreamletError,
    node,
    parallel,
)
from streamlet.exceptions import (
    FlowControlSignal,
    NodeTimeoutError,
    RetryExhaustedError,
    UnexpectedAwaitableError,
)
from streamlet.nodes import (
    Route,
    structure_hash,
)
from streamlet.plugins import FlowContext, NodeCall, NodeContext
from streamlet.serializers import dumps, loads
from streamlet.spec import EMPTY_MAPPING
from tests import _worker_fixtures as wf


@pytest.mark.parametrize(
    "exc",
    [
        StreamletError("base", node_name="n1", retryable=True, context={"k": 1}),
        FlowDefinitionError("wire", node_name="n2"),
        InputValidationError("in"),
        OutputValidationError("out"),
        RoutingError("miss", node_path="/s1/$route"),
        NodeTimeoutError("nt", timeout=2.5, node_name="n3"),
        RetryExhaustedError(
            "exhausted",
            attempts=3,
            last_exception=ValueError("root"),
            node_name="n4",
        ),
        UnexpectedAwaitableError("awaitable", node_name="n5"),
        FlowControlSignal("pause", node_path="/x[hitl:a]", payload={"id": 1}),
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
        assert unpickled.node_path == "/s1/$route"
        assert cloud_unpickled.node_path == "/s1/$route"
    if isinstance(exc, FlowControlSignal):
        assert isinstance(cloud_unpickled, FlowControlSignal)
        assert cloud_unpickled.node_path == "/x[hitl:a]"
        assert cloud_unpickled.payload == {"id": 1}


def test_cyclic_exception_and_signal_roundtrip() -> None:
    self_err = StreamletError("self-ref", node_name="n1")
    self_err.context["self"] = self_err

    peer_a = NodeTimeoutError("peer-a", timeout=1.5, node_name="a")
    peer_b = NodeTimeoutError("peer-b", timeout=3.0, node_name="b")
    peer_a.context["peer"] = peer_b
    peer_b.context["peer"] = peer_a

    cause_err = StreamletError("root-cause")
    retry_err = RetryExhaustedError(
        "exhausted", attempts=2, last_exception=cause_err, node_name="r"
    )
    cause_err.context["parent"] = retry_err

    sig = FlowControlSignal("pause", node_path="/x[hitl:wait]")
    sig.payload = {"self": sig}

    for clone in (
        lambda obj: pickle.loads(pickle.dumps(obj)),
        lambda obj: loads(dumps(obj)),
        copy.deepcopy,
    ):
        c_self = clone(self_err)
        assert isinstance(c_self, StreamletError) and c_self is not self_err
        assert c_self.context["self"] is c_self and c_self.node_name == "n1"

        c_a = clone(peer_a)
        assert isinstance(c_a, NodeTimeoutError)
        c_b = c_a.context["peer"]
        assert isinstance(c_b, NodeTimeoutError) and c_b.context["peer"] is c_a
        assert c_a.timeout == 1.5 and c_b.timeout == 3.0

        c_retry = clone(retry_err)
        assert isinstance(c_retry, RetryExhaustedError)
        assert isinstance(c_retry.last_exception, StreamletError)
        assert c_retry.__cause__ is c_retry.last_exception
        assert c_retry.last_exception.context["parent"] is c_retry

        c_sig = clone(sig)
        assert isinstance(c_sig, FlowControlSignal)
        assert c_sig.payload["self"] is c_sig and c_sig.node_path == "/x[hitl:wait]"


def test_compiled_flow_context_and_transient_field_serialization() -> None:
    compiled = wf.build_state_flow().compile()
    restored = loads(dumps(compiled))
    assert restored == compiled and hash(restored) == hash(compiled)
    assert restored.structure_hash == compiled.structure_hash
    assert restored.pipe_modes == compiled.pipe_modes
    assert restored.loop_repeat_modes == compiled.loop_repeat_modes
    assert restored.tags == compiled.tags
    assert restored.node_specs[("s0", "@first")].fn is wf.save_and_double.fn
    assert (
        restored.node_specs[("s1", "@combine_with_state")].fn
        is wf.combine_with_state.fn
    )
    assert Runtime().run(restored, 6) == 24
    assert copy.deepcopy(compiled) == compiled

    named_fb = wf.fail_with_fallback.with_name("custom_fail")
    for clone in (
        lambda obj: pickle.loads(pickle.dumps(obj)),
        lambda obj: loads(dumps(obj)),
        copy.deepcopy,
    ):
        cloned = clone(named_fb)
        assert cloned == named_fb
        assert hash(cloned) == hash(named_fb)
        assert cloned.spec.fn is wf.fail_with_fallback.fn
        assert Runtime().run(cloned, 9) == "recovered:custom_fail:1:boom:9"

    assert loads(dumps(parallel(wf.double_value, wf.double_value))).run(4) == (8, 8)

    # ErrorRecord strips live exception on pickle/cloudpickle while preserving equality
    live_err = ErrorRecord.from_exception(ValueError("unpicklable-live"))
    assert live_err.exception is not None
    for cloned_err in (pickle.loads(pickle.dumps(live_err)), loads(dumps(live_err))):
        assert cloned_err == live_err and hash(cloned_err) == hash(live_err)
        assert cloned_err.exception is None

    fc = FlowContext(
        "r1", "f1", NodeContext("/@x", 2), metadata={"m": 1}, _resources={"k": 9}
    )
    fc2 = loads(dumps(fc))
    assert fc2.run_id == "r1" and fc2.metadata["m"] == 1 and fc2.resource("k") == 9
    restored_nctx = loads(dumps(NodeContext("/@x", 2)))
    assert restored_nctx.remaining_timeout() is None
    assert restored_nctx.is_cancelled() is False

    # NodeCall strips local-only resources, state & cancel_event, preserving timeout
    call_transient = NodeCall(
        run_id="r-lock",
        flow_name="f-lock",
        node_path="/@double_value",
        spec=wf.double_value.spec,
        args=(21,),
        timeout=12.5,
        resources={"lock": threading.Lock()},
        cancel_event=threading.Event(),
    )
    restored_call = loads(dumps(call_transient))
    assert restored_call.resources == EMPTY_MAPPING
    assert restored_call.cancel_event is None
    assert restored_call.state is None
    assert restored_call.timeout == 12.5
    assert restored_call.remaining_timeout() == 12.5
    assert restored_call.is_cancelled() is False


def test_real_spawn_process_pool_cloudpickle_execution() -> None:
    compiled = wf.build_state_flow().compile()
    multiplier = 7

    @node
    def closure_mul(x: int) -> int:
        return x * multiplier

    closure_compiled = (closure_mul >> node(lambda x: x + 1)).compile()
    fb_compiled = (
        wf.fail_with_fallback.with_name("spawn_fb")
        .with_fallback(lambda err: f"lambda:{err.node_name}:{err.message}")
        .compile()
    )

    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        call1 = NodeCall(
            run_id="r1",
            flow_name="f1",
            node_path="/@double_value",
            spec=wf.double_value.spec,
            args=(21,),
            cancel_event=threading.Event(),
            timeout=10.0,
        )
        assert (
            pool.submit(wf.worker_run_serialized_call, dumps(call1)).result(timeout=20)
            == 42
        )

        call2 = NodeCall(
            run_id="r2",
            flow_name="f2",
            node_path="/@adder",
            spec=wf.add_numbers.spec,
            args=(10, 32),
        )
        assert (
            pool.submit(wf.worker_run_serialized_call, dumps(call2)).result(timeout=20)
            == 42
        )

        call3 = NodeCall(
            run_id="r3",
            flow_name="f3",
            node_path="/@check",
            spec=wf.read_remaining_timeout.spec,
            args=(7,),
            timeout=5.0,
        )
        assert pool.submit(wf.worker_run_serialized_call, dumps(call3)).result(
            timeout=20
        ) == (7, True)

        assert (
            pool.submit(wf.worker_run_serialized_compiled, dumps(compiled), 6).result(
                timeout=20
            )
            == 24
        )
        assert (
            pool.submit(
                wf.worker_run_serialized_compiled, dumps(closure_compiled), 5
            ).result(timeout=20)
            == 36
        )
        assert (
            pool.submit(
                wf.worker_run_serialized_compiled, dumps(fb_compiled), 4
            ).result(timeout=20)
            == "lambda:spawn_fb:boom:4"
        )

        orig = RetryExhaustedError(
            "exhausted",
            attempts=3,
            last_exception=ValueError("root-boom"),
            node_name="n",
        )
        rt_bytes = pool.submit(wf.worker_roundtrip_bytes, dumps(orig)).result(
            timeout=20
        )
        unpickled_err = loads(rt_bytes)
        assert isinstance(unpickled_err.__cause__, ValueError)
        assert ErrorRecord.from_exception(unpickled_err).cause is not None


def test_node_serialization_adversarial_identity_and_broken_ref_deserialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def make_wrapped() -> Any:
        @functools.wraps(wf.double_value.fn)
        def wrapper(x: int) -> int:
            return x + 100

        return node(wrapper)

    wrapped_node = make_wrapped()
    assert copy.deepcopy(wrapped_node).run(5) == 105
    assert loads(dumps(wrapped_node)).run(5) == 105

    temp_mod = types.ModuleType("_streamlet_redef_test_mod")
    temp_mod.__spec__ = types.SimpleNamespace(name=temp_mod.__name__)  # type: ignore[assignment]
    sys.modules[temp_mod.__name__] = temp_mod
    try:
        exec(
            "from streamlet import node\n"
            "@node\n"
            "def dup(x: int) -> int:\n"
            "    return x + 1\n"
            "first = dup\n"
            "@node\n"
            "def dup(x: int) -> int:\n"
            "    return x + 100\n"
            "second = dup\n"
            "@node\n"
            "def target(x: int) -> int:\n"
            "    return x + 5\n",
            temp_mod.__dict__,
        )
        assert copy.deepcopy(temp_mod.first).run(5) == 6
        assert copy.deepcopy(temp_mod.second).run(5) == 105
        assert loads(dumps(temp_mod.first)).run(5) == 6
        assert loads(dumps(temp_mod.second)).run(5) == 105

        payload = dumps(temp_mod.target)
        monkeypatch.setattr(
            temp_mod,
            "target",
            types.SimpleNamespace(spec=types.SimpleNamespace(fn=123)),
        )
        with pytest.raises(AttributeError, match="neither a Node nor a callable"):
            loads(payload)

        class _ExplodingHolder:
            @property
            def spec(self) -> Any:
                raise RuntimeError("descriptor boom")

        monkeypatch.setattr(temp_mod, "exploding", _ExplodingHolder(), raising=False)

        def probe_fn(x: int) -> int:
            return x + 5

        probe_fn.__module__ = temp_mod.__name__
        probe_fn.__qualname__ = "exploding"
        assert loads(dumps(node(probe_fn))).run(7) == 12
    finally:
        sys.modules.pop(temp_mod.__name__, None)

    nospec_mod = types.ModuleType("_streamlet_nospec_mod")
    sys.modules[nospec_mod.__name__] = nospec_mod
    try:
        exec(
            "from streamlet import node\n"
            "@node\n"
            "def inc(x: int) -> int:\n"
            "    return x + 1\n",
            nospec_mod.__dict__,
        )
        assert loads(dumps(nospec_mod.inc)).run(4) == 5
    finally:
        sys.modules.pop(nospec_mod.__name__, None)

    ns: dict[str, Any] = {"__name__": "__main__", "node": node}
    exec("@node\ndef repl_fn(x: int) -> int:\n    return x + 1\n", ns)
    assert copy.deepcopy(ns["repl_fn"]).run(4) == 5
    assert loads(dumps(ns["repl_fn"])).run(4) == 5

    def temp_fn(x: int) -> int:
        return x * 3

    temp_fn.__module__ = "tests._worker_fixtures"
    temp_fn.__qualname__ = "deleted_symbol_not_present"
    deleted_node = node(temp_fn)
    del temp_fn
    assert copy.deepcopy(deleted_node).run(4) == 12
    assert loads(dumps(deleted_node)).run(4) == 12


def test_structure_hash_sensitivity_and_metadata_invariance() -> None:
    def _base(x: int) -> int:
        return x

    f1 = node(_base, name="n1")
    f2 = node(_base, name="n2")

    @node
    def s_a(x: int) -> int:
        return x

    @node
    def s_b(x: int) -> int:
        return x

    assert structure_hash(f1) != structure_hash(f2)
    assert structure_hash(f1.with_name("n2")) == structure_hash(f2)
    assert structure_hash(f1.with_fallback(wf.default_fallback_zero)) != structure_hash(
        f1
    )
    assert structure_hash(
        f1.with_fallback(wf.default_fallback_zero).with_fallback(None)
    ) == structure_hash(f1)
    assert structure_hash(node(_base, name="n1", metadata={"k": 1})) == structure_hash(
        f1
    )
    assert structure_hash(node(_base, name="n1", tags="gpu")) != structure_hash(f1)
    assert structure_hash(node(_base, name="n1", timeout=5.0)) != structure_hash(f1)
    assert structure_hash(node(_base, name="n1", retry=3)) != structure_hash(f1)
    assert structure_hash(parallel(parallel(s_a), s_b)) != structure_hash(
        parallel(parallel(s_a, s_b))
    )
    assert structure_hash(s_a) != structure_hash(s_b)

    class EnumA(Enum):
        OK = "ok"

    class EnumB(Enum):
        OK = "ok"

    assert structure_hash(Route(branches=((EnumA.OK, s_a),))) != structure_hash(
        Route(branches=((EnumB.OK, s_a),))
    )


def test_hash_and_error_formatting_determinism_across_4_pythonhashseed() -> None:
    probe_code = """
import json
from enum import Enum
from streamlet import ErrorRecord, RoutingError, node, route
from streamlet.nodes import structure_hash

class Mode(Enum):
    FAST = "fast"
    SLOW = "slow"

def fb_default(err: ErrorRecord) -> int:
    return err.attempts

@node
def target() -> int:
    return 1

r = route({
    "alpha": target.with_name("t_alpha"),
    42: target.with_fallback(fb_default),
    False: target,
    Mode.FAST: target.with_name("t_fast").with_fallback(fb_default),
})
try:
    r.run(Mode.SLOW)
except RoutingError as exc:
    err_msg = str(exc)
print(json.dumps({
    "hash": structure_hash(r),
    "err": err_msg,
}))
"""
    outputs = []
    for seed in ("1", "42", "12345", "99999"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(json.loads(proc.stdout))

    assert outputs[0] == outputs[1] == outputs[2] == outputs[3]
    assert "0x" not in outputs[0]["err"]
    assert "Mode.SLOW" in outputs[0]["err"]


def test_resolve_node_ref_and_node_spec_ref_property() -> None:
    from streamlet.executors import resolve_node_ref as exec_resolve
    from streamlet.spec import resolve_node_ref as spec_resolve

    assert exec_resolve is spec_resolve
    assert wf.double_value.spec.ref == ("tests._worker_fixtures", "double_value")
    assert spec_resolve("tests._worker_fixtures", "double_value") is wf.double_value.fn

    plain_node = node(wf.default_fallback_zero)
    assert plain_node.spec.ref == ("tests._worker_fixtures", "default_fallback_zero")
    assert (
        spec_resolve("tests._worker_fixtures", "default_fallback_zero")
        is wf.default_fallback_zero
    )

    local_node = node(lambda x: x + 1)
    assert local_node.spec.ref is None

    with pytest.raises(FlowDefinitionError):
        spec_resolve("", "double_value")
    with pytest.raises(FlowDefinitionError):
        spec_resolve("tests._worker_fixtures", "  ")
