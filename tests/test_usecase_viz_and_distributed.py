"""User usecase tests: Mermaid visualization, serialization, and spawn workers."""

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
from typing import Any

import pytest

from streamlet import (
    Error,
    ErrorRecord,
    Runtime,
    StreamletError,
    WiringError,
    loop,
    named,
    node,
    par,
    safe,
)
from streamlet.dsl import ext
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
from streamlet.ir import EMPTY_MAP, Bind, ExtExpr, Route, topology_digest
from streamlet.mermaid import MermaidCompiler, render_mermaid
from streamlet.spi import FlowContext, NodeCall, NodeContext, dumps, loads
from tests import _worker_fixtures as wf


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


def test_mermaid_renders_all_11_ast_nodes_and_validates_direction() -> None:
    @node(tags="gpu", void=True)
    def leaf_a() -> None:
        return None

    @node
    def leaf_b(x: int = 1) -> int:
        return x

    @node
    def route_k(x: int) -> int:
        return x

    flow = (
        named("grp", route_k(1))
        >> par(leaf_b, safe(leaf_b))
        >> {
            1: loop(leaf_b, max_steps=2),
            ...: (leaf_b | {(ValueError, KeyError): leaf_a, ...: leaf_b}),
        }
    )
    mmd = MermaidCompiler(direction="TD").compile(flow.compile())
    assert mmd.startswith("flowchart TD")
    assert "@gpu void" in mmd
    assert "ValueError, KeyError" in mmd
    assert "loop (max=2)" in mmd

    e_leaf = ext("hitl", "approve")
    e_wrap = ext("hitl", "group", children=[leaf_b])
    e_multi = ext("hitl", "multi", children=[leaf_a, leaf_b])
    assert 'ext1[["hitl: approve"]]' in render_mermaid(e_leaf.expr)
    assert 'subgraph ext1["hitl: group"]' in render_mermaid(e_wrap.expr)
    multi_mmd = render_mermaid((route_k >> e_multi).expr)
    assert 'ext_in3(("hitl: multi"))' in multi_mmd
    assert '|"c0"|' in multi_mmd and '|"c1"|' in multi_mmd

    for bad_dir in ("INVALID", "BAD", [], {}, 123, None):
        with pytest.raises(WiringError, match="Unsupported Mermaid direction"):
            render_mermaid(leaf_b, direction=bad_dir)  # type: ignore[arg-type]
        with pytest.raises(WiringError, match="Unsupported Mermaid direction"):
            MermaidCompiler(direction=bad_dir)  # type: ignore[arg-type]

    with pytest.raises(WiringError, match="Expected Flow/CompiledFlow/Expr"):
        render_mermaid(123)  # type: ignore[arg-type]


def test_mermaid_escapes_quotes_angles_comments_and_all_unicode_line_separators() -> (
    None
):
    @node
    def route_k(x: int) -> int:
        return x

    @node
    def leaf_a() -> int:
        return 1

    @node
    def leaf_b() -> int:
        return 2

    lam_node = node(lambda x: x)
    lam_mmd = lam_node.to_mermaid(direction="TB")
    assert lam_mmd.startswith("flowchart TB")
    assert "#lt;lambda#gt;" in lam_mmd
    assert "<lambda>" not in lam_mmd

    route_mmd = render_mermaid(route_k >> {'"': leaf_b, "'": leaf_a})
    assert "#quot;" in route_mmd
    assert "&#39;" not in route_mmd and "'\"'" not in route_mmd

    @node(name="bad\u2028\u2029\x85\x0b\x0c\x1c\x1d\x1e%%comment")
    def exotic_name() -> int:
        return 1

    exotic_mmd = render_mermaid(exotic_name)
    assert "%%" not in exotic_mmd
    assert "#37;#37;" in exotic_mmd
    for sep in ("\u2028", "\u2029", "\x85", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e"):
        assert sep not in exotic_mmd

    all_unicode = "a" + "".join(chr(cp) for cp in range(0x110000)) + "b"
    all_unicode_node = node(name=all_unicode)(lambda: 1)
    assert len(render_mermaid(all_unicode_node).splitlines()) == 2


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


def test_cyclic_and_slotted_exception_and_signal_roundtrip() -> None:
    slotted_err = _CustomSlottedError(503, detail="upstream down", secret="tok-1")
    slotted_sig = _CustomSlottedSignal("t-42", ttl=60)
    under_err = ___("secret-val")

    self_err = StreamletError("self-ref", node_name="n1")
    self_err.context["self"] = self_err

    peer_a = NodeTimeoutError("peer-a", timeout_seconds=1.5, node_name="a")
    peer_b = FlowTimeoutError("peer-b", timeout_seconds=3.0, node_name="b")
    peer_a.context["peer"] = peer_b
    peer_b.context["peer"] = peer_a

    cause_err = StreamletError("root-cause")
    retry_err = RetryExhaustedError(
        "exhausted", attempts=2, last_exception=cause_err, node_name="r"
    )
    cause_err.context["parent"] = retry_err

    sig = FlowControlSignal("pause", step_path="/x[hitl:wait]")
    sig.payload = {"self": sig}

    for clone in (
        lambda obj: pickle.loads(pickle.dumps(obj)),
        lambda obj: loads(dumps(obj)),
        copy.deepcopy,
    ):
        c_slot_err = clone(slotted_err)
        assert isinstance(c_slot_err, _CustomSlottedError)
        assert c_slot_err.code == 503 and c_slot_err.detail == "upstream down"
        assert c_slot_err.secret == "tok-1"

        c_slot_sig = clone(slotted_sig)
        assert isinstance(c_slot_sig, _CustomSlottedSignal)
        assert c_slot_sig.ticket == "t-42" and c_slot_sig.ttl == 60
        assert c_slot_sig.step_path == "/x[hitl:wait]"

        c_under = clone(under_err)
        assert isinstance(c_under, ___) and c_under.token == "secret-val"

        c_self = clone(self_err)
        assert isinstance(c_self, StreamletError) and c_self is not self_err
        assert c_self.context["self"] is c_self and c_self.node_name == "n1"

        c_a = clone(peer_a)
        assert isinstance(c_a, NodeTimeoutError)
        c_b = c_a.context["peer"]
        assert isinstance(c_b, FlowTimeoutError) and c_b.context["peer"] is c_a
        assert c_a.timeout_seconds == 1.5 and c_b.timeout_seconds == 3.0

        c_retry = clone(retry_err)
        assert isinstance(c_retry, RetryExhaustedError)
        assert isinstance(c_retry.last_exception, StreamletError)
        assert c_retry.__cause__ is c_retry.last_exception
        assert c_retry.last_exception.context["parent"] is c_retry

        c_sig = clone(sig)
        assert isinstance(c_sig, FlowControlSignal)
        assert c_sig.payload["self"] is c_sig and c_sig.step_path == "/x[hitl:wait]"


def test_compiled_flow_context_and_transient_field_serialization() -> None:
    compiled = wf.build_ref_flow().compile()
    restored = loads(dumps(compiled))
    assert restored == compiled and hash(restored) == hash(compiled)
    assert restored.topology_digest == compiled.topology_digest
    assert restored.pipe_modes == compiled.pipe_modes
    assert restored.loop_repeat_modes == compiled.loop_repeat_modes
    assert restored.resolved_refs == compiled.resolved_refs
    assert restored.retained_paths == compiled.retained_paths
    assert restored.ext_kinds == compiled.ext_kinds
    assert restored.tags == compiled.tags
    assert restored.node_specs[wf.double_value.id].fn is wf.double_value.fn
    assert Runtime().run(restored, 6) == 24
    assert copy.deepcopy(compiled) == compiled

    restored_node = loads(dumps(wf.double_value))
    assert restored_node == wf.double_value and hash(restored_node) == hash(
        wf.double_value
    )
    assert restored_node.spec.fn is wf.double_value.fn
    assert loads(dumps(wf.double_value >> wf.add_numbers(b=3))).run(5) == 13
    assert loads(dumps(par(wf.double_value, wf.double_value))).run(4) == (8, 8)
    assert loads(dumps(ExtExpr("hitl", "approve", config={"step": 1}))) == ExtExpr(
        "hitl", "approve", config={"step": 1}
    )

    fc = FlowContext(
        "r1", "f1", NodeContext("/@x", 2), metadata={"m": 1}, _resources={"k": 9}
    )
    fc2 = loads(dumps(fc))
    assert fc2.run_id == "r1" and fc2.metadata["m"] == 1 and fc2.resource("k") == 9
    restored_nctx = loads(dumps(NodeContext("/@x", 2)))
    assert restored_nctx.remaining_timeout() is None
    assert restored_nctx.is_cancelled() is False

    # NodeCall strips unserializable resources & cancel_event, preserving timeout_s
    call_transient = NodeCall(
        run_id="r-lock",
        flow_name="f-lock",
        step_path="/@double_value",
        spec=wf.double_value.spec,
        args=(21,),
        timeout_s=12.5,
        resources={"lock": threading.Lock()},
        cancel_event=threading.Event(),
    )
    restored_call = loads(dumps(call_transient))
    assert restored_call.resources == EMPTY_MAP
    assert restored_call.cancel_event is None
    assert restored_call.timeout_s == 12.5
    assert restored_call.remaining_timeout() == 12.5
    assert restored_call.is_cancelled() is False


def test_real_spawn_process_pool_cloudpickle_execution() -> None:
    compiled = wf.build_ref_flow().compile()
    multiplier = 7

    @node
    def closure_mul(x: int) -> int:
        return x * multiplier

    closure_compiled = (closure_mul >> node(lambda x: x + 1)).compile()

    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        call1 = NodeCall(
            run_id="r1",
            flow_name="f1",
            step_path="/@double_value",
            spec=wf.double_value.spec,
            args=(21,),
            cancel_event=threading.Event(),
            timeout_s=10.0,
        )
        assert (
            pool.submit(wf.worker_run_serialized_call, dumps(call1)).result(timeout=20)
            == 42
        )

        call2 = NodeCall(
            run_id="r2",
            flow_name="f2",
            step_path="/@adder",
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
            step_path="/@check",
            spec=wf.read_remaining_timeout.spec,
            args=(7,),
            timeout_s=5.0,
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

    # Same-module @node redefinition keeps distinct identities across dumps/loads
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

        # By-reference serialization fails cleanly when module attribute is corrupted
        payload = dumps(temp_mod.target)
        monkeypatch.setattr(
            temp_mod,
            "target",
            types.SimpleNamespace(spec=types.SimpleNamespace(fn=123)),
        )
        with pytest.raises(AttributeError, match=r"callable \.spec\.fn"):
            loads(payload)

        # Exploding descriptor falls back to by-value serialization without crashing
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

    # Dynamic module without __spec__ serializes safely by value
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

    # exec(__main__) and deleted module attribute survive deepcopy & cloudpickle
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


def test_topology_digest_structure_sensitivity_and_metadata_invariance() -> None:
    @node(id="same", name="n1")
    def f1(x: int) -> int:
        return x

    @node(id="same", name="n2")
    def f2(x: int) -> int:
        return x

    @node(id="a,b", name="c")
    def n_ab_c(x: int) -> int:
        return x

    @node(id="a", name="b,c")
    def n_a_bc(x: int) -> int:
        return x

    @node
    def s_a(x: int) -> int:
        return x

    @node
    def s_b(x: int) -> int:
        return x

    @node
    def s_c(x: int, ref: int) -> int:
        return x + ref

    assert topology_digest(f1.expr) != topology_digest(f2.expr)
    tuned = node(id="same", name="n1", retry=3, timeout=5.0, tags="gpu", meta={"k": 1})(
        f1.fn
    )
    assert topology_digest(f1.expr) == topology_digest(tuned.expr)
    assert topology_digest((s_a >> s_b >> s_c(ref=s_a.out)).expr) != topology_digest(
        (s_a >> s_b >> s_c(ref=s_b.out)).expr
    )
    assert topology_digest((s_a | s_c(ref=Error)).expr) != topology_digest(
        (s_a | s_c(ref=1)).expr
    )
    assert topology_digest(par(par(s_a), s_b).expr) != topology_digest(
        par(par(s_a, s_b)).expr
    )
    assert topology_digest(
        Bind(Bind(s_a.expr, args=(1,)), args=(2,))
    ) != topology_digest(Bind(s_a.expr, args=(1, 2)))
    assert topology_digest(n_ab_c.expr) != topology_digest(n_a_bc.expr)
    assert topology_digest(ExtExpr(kind="a,b", name="c")) != topology_digest(
        ExtExpr(kind="a", name="b,c")
    )

    class KeyType:
        def __repr__(self) -> str:
            return "K"

    key_a = type("KeyType", (KeyType,), {"__module__": "mod_a"})
    key_b = type("KeyType", (KeyType,), {"__module__": "mod_b"})
    assert topology_digest(Route(branches=((key_a(), s_a.expr),))) != topology_digest(
        Route(branches=((key_b(), s_a.expr),))
    )


def test_route_digest_and_mermaid_determinism_across_pythonhashseed() -> None:
    probe_code = """
import json
from dataclasses import dataclass
from enum import Enum
from immutables import Map as FrozenMap
from streamlet import node, route
from streamlet.ir import topology_digest

class Mode(Enum):
    FAST = "fast"

@dataclass(frozen=True)
class KeyBox:
    tags: frozenset[object]
    attrs: FrozenMap[str, int]

def helper_fn() -> None:
    return None

@node
def target() -> int:
    return 1

r = route({
    frozenset({"alpha", "beta", "gamma", "delta"}): target,
    frozenset({1, "a", True}): target,
    FrozenMap({"z": 1, "a": 2, "m": 3, "k": 4}): target,
    (frozenset({"x", "y"}), FrozenMap({"p": 10, "q": 20})): target,
    KeyBox(tags=frozenset({"u", "v", 1}), attrs=FrozenMap({"b": 2, "a": 1})): target,
    helper_fn: target,
    Mode.FAST: target,
})
print(json.dumps({
    "digest": topology_digest(r.expr),
    "mermaid": r.to_mermaid(),
}))
"""
    outputs = []
    for seed in ("1", "42", "99999"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(json.loads(proc.stdout))

    assert outputs[0] == outputs[1] == outputs[2]
    assert "0x" not in outputs[0]["mermaid"]
    assert "helper_fn" in outputs[0]["mermaid"]
    assert "frozenset({'alpha', 'beta', 'delta', 'gamma'})" in outputs[0]["mermaid"]
    assert "Map({'a': 2, 'k': 4, 'm': 3, 'z': 1})" in outputs[0]["mermaid"]
