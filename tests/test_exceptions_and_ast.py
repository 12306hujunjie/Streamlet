"""Contract tests for Streamlet v3 Phase 1 modules.

Covers L0 exceptions, L1 context/ast/mermaid/spi, L2 InMemoryCheckpointer,
and subprocess pure-stdlib sandbox purity.
"""

from __future__ import annotations

import contextlib
import inspect
import pickle
import subprocess
import sys
import types
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import FrozenInstanceError
from enum import Enum, IntEnum
from types import MappingProxyType
from typing import Any

import pytest

from streamlet.ast import (
    PATH_CATCH_DEFAULT,
    PATH_CATCH_TRY,
    PATH_FLOW_RESULT,
    PATH_ROUTE_DECISION,
    PATH_ROUTE_DEFAULT,
    PATH_SAFE,
    PATH_SUBFLOW,
    Bind,
    Catch,
    Error,
    ErrorSentinel,
    Expr,
    ExprDescriptor,
    Loop,
    Map,
    Named,
    NodeExpr,
    NodeSpec,
    OutputRef,
    Par,
    RetryPolicy,
    Route,
    Safe,
    Seq,
    Wait,
    catch_handler_segment,
    escape_path_token,
    flatten_seq,
    format_step_path,
    inspect_signature,
    iter_children,
    loop_segment,
    map_segment,
    named_segment,
    node_segment,
    par_segment,
    parse_step_path,
    route_branch_segment,
    seq_segment,
    topology_digest,
    unescape_path_token,
    wait_segment,
    walk_expr,
)
from streamlet.checkpointer import InMemoryCheckpointer
from streamlet.context import (
    FlowContext,
    NodeContext,
    bind_flow_context,
    current_flow,
    reset_flow_context,
    use_flow_context,
)
from streamlet.exceptions import (
    AmbiguousSignalError,
    FlowPausedSignal,
    FlowTimeoutError,
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
    PauseToken,
    ReplayDeterminismError,
    RetryExhaustedError,
    RunAlreadyExistsError,
    StreamletError,
    WaitTimeoutError,
    WiringError,
)
from streamlet.mermaid import render_mermaid
from streamlet.spi import (
    UNSET,
    BackendCapabilities,
    Checkpointer,
    Codec,
    ErrorRecord,
    Event,
    EventSink,
    ExecutionBackend,
    ExecutionHost,
    FlowFinished,
    FlowPaused,
    FlowResumed,
    FlowStarted,
    FlowStatus,
    Middleware,
    NextFn,
    NodeCall,
    NodeFinished,
    NodeOutcome,
    NodeQueued,
    NodeRetrying,
    NodeStarted,
    NodeStatus,
    Plugin,
    Result,
    RunRecord,
    RuntimeConfigBuilder,
    SignalPaused,
    SignalRequest,
    SignalResult,
    SignalValue,
    StepRecord,
    UnsetType,
    WorkerEnv,
    WorkerEnvBuilder,
    WorkerHook,
)

FORBIDDEN_SANDBOX_MODULES = (
    "pydantic",
    "pydantic_core",
    "anyio",
    "tenacity",
    "threading",
    "uuid",
    "random",
    "logging",
    "asyncio",
)


class _RetryableSubclassError(StreamletError):
    retryable: bool = True


class _CustomBaseException(BaseException):
    pass


class _RouteEnum(Enum):
    FAST = "fast"
    SLOW = "slow"


class _RouteIntEnum(IntEnum):
    ONE = 1
    TWO = 2


class _CustomKey:
    def __init__(self, label: str) -> None:
        self.label = label

    def __str__(self) -> str:
        return f"custom:{self.label}"


class _CallablePredicate:
    def __call__(self, value: Any) -> bool:
        return bool(value)


def _sample_fn(x: int) -> int:
    return x + 1


def _until_done(value: Any) -> bool:
    return bool(value)


def _make_node(
    node_id: str,
    name: str,
    *,
    retry: RetryPolicy | None = None,
    timeout_s: float | None = None,
    validate: bool | None = None,
    void: bool = False,
    tags: frozenset[str] = frozenset(),
    meta: MappingProxyType[str, Any] | dict[str, Any] | None = None,
    spawns: tuple[Expr, ...] = (),
) -> NodeExpr:
    spec = NodeSpec(
        id=node_id,
        name=name,
        fn=_sample_fn,
        is_async=False,
        retry=retry,
        timeout_s=timeout_s,
        validate=validate,
        void=void,
        tags=tags,
        meta=meta if meta is not None else {},
        spawns=spawns,
    )
    return NodeExpr(spec=spec)


# ---------------------------------------------------------------------------
# 1. Exceptions & PauseToken
# ---------------------------------------------------------------------------


def test_all_twelve_exceptions_hierarchy_and_retryable_defaults() -> None:
    simple_subclasses: tuple[type[StreamletError], ...] = (
        WiringError,
        InputValidationError,
        OutputValidationError,
        NodeTimeoutError,
        WaitTimeoutError,
        FlowTimeoutError,
        RetryExhaustedError,
        ReplayDeterminismError,
        RunAlreadyExistsError,
        AmbiguousSignalError,
    )
    all_subclasses: tuple[type[StreamletError], ...] = (
        *simple_subclasses,
        FlowPausedSignal,
    )
    timeout_subclasses: set[type[StreamletError]] = {
        NodeTimeoutError,
        WaitTimeoutError,
        FlowTimeoutError,
    }

    base_default = StreamletError()
    assert isinstance(base_default, Exception)
    assert str(base_default) == ""
    assert base_default.retryable is False

    base_retryable = StreamletError("transient", retryable=True)
    assert base_retryable.retryable is True

    sub_default = _RetryableSubclassError("custom default")
    assert sub_default.retryable is True
    sub_override = _RetryableSubclassError("override", retryable=False)
    assert sub_override.retryable is False

    for cls in all_subclasses:
        assert issubclass(cls, StreamletError)
        assert issubclass(cls, TimeoutError) is (cls in timeout_subclasses)

    for cls in simple_subclasses:
        assert cls("failure message").retryable is False
        assert cls("retryable failure", retryable=True).retryable is True

    token = PauseToken(step_path="/wait[approve]", key="approve")
    assert FlowPausedSignal(run_id="run-1", tokens=(token,)).retryable is False
    assert (
        FlowPausedSignal(run_id="run-1", tokens=(token,), retryable=True).retryable
        is True
    )


def test_flow_paused_signal_attributes_and_messages() -> None:
    t1 = PauseToken(step_path="/s0/wait[a]", key="a", created_at_ns=10)
    t2 = PauseToken(step_path="/s1/wait[b]", key="b", deadline_ns=20)

    sig_default = FlowPausedSignal(run_id="ord-42", tokens=[t1, t2])
    assert sig_default.run_id == "ord-42"
    assert sig_default.tokens == (t1, t2)
    assert isinstance(sig_default.tokens, tuple)
    assert "ord-42" in str(sig_default)
    assert "a, b" in str(sig_default)

    sig_custom = FlowPausedSignal(
        run_id="ord-43",
        tokens=(t1,),
        message="custom pause reason",
        retryable=True,
    )
    assert str(sig_custom) == "custom pause reason"
    assert sig_custom.retryable is True


@pytest.mark.parametrize(
    "protocol", [0, pickle.DEFAULT_PROTOCOL, pickle.HIGHEST_PROTOCOL]
)
def test_exceptions_pickle_round_trip(protocol: int) -> None:
    token = PauseToken(
        step_path="/s0/wait[approval]",
        key="approval",
        schema_name="ApprovalSchema",
        created_at_ns=123456,
        deadline_ns=999999,
    )
    instances: list[StreamletError] = [
        StreamletError("root", retryable=True),
        WiringError("bad wiring"),
        InputValidationError("bad input"),
        OutputValidationError("bad output", retryable=True),
        NodeTimeoutError("node timed out"),
        WaitTimeoutError("wait timed out"),
        FlowTimeoutError("flow timed out"),
        RetryExhaustedError("exhausted"),
        ReplayDeterminismError("replay mismatch"),
        RunAlreadyExistsError("duplicate run"),
        AmbiguousSignalError("ambiguous signal"),
        FlowPausedSignal(run_id="run-42", tokens=(token,)),
    ]

    for original in instances:
        restored = pickle.loads(pickle.dumps(original, protocol=protocol))
        assert type(restored) is type(original)
        assert str(restored) == str(original)
        assert restored.args == original.args
        assert restored.retryable is original.retryable
        if isinstance(original, TimeoutError):
            assert isinstance(restored, TimeoutError)
        if isinstance(original, FlowPausedSignal):
            assert isinstance(restored, FlowPausedSignal)
            assert restored.run_id == original.run_id
            assert restored.tokens == original.tokens


@pytest.mark.parametrize(
    "protocol", [0, pickle.DEFAULT_PROTOCOL, pickle.HIGHEST_PROTOCOL]
)
def test_pause_token_immutability_equality_and_pickle(protocol: int) -> None:
    token_default = PauseToken(step_path="/wait[k]", key="k")
    assert token_default.schema_name is None
    assert token_default.created_at_ns == 0
    assert token_default.deadline_ns is None

    token_a = PauseToken(
        step_path="/wait[k]",
        key="k",
        schema_name="Decision",
        created_at_ns=10,
        deadline_ns=20,
    )
    token_b = PauseToken(
        step_path="/wait[k]",
        key="k",
        schema_name="Decision",
        created_at_ns=10,
        deadline_ns=20,
    )
    assert token_a == token_b
    assert hash(token_a) == hash(token_b)
    assert token_a != token_default

    restored = pickle.loads(pickle.dumps(token_a, protocol=protocol))
    assert restored == token_a

    with pytest.raises((FrozenInstanceError, AttributeError)):
        token_a.key = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 2. Context
# ---------------------------------------------------------------------------


def test_current_flow_outside_context_raises_lookup_error() -> None:
    with pytest.raises(LookupError):
        current_flow()


def test_node_context_defaults_and_callbacks() -> None:
    default_node = NodeContext(path="/@step")
    assert default_node.path == "/@step"
    assert default_node.attempt == 1
    assert default_node.remaining_timeout() is None
    assert default_node.is_cancelled() is False

    remaining = 12.5
    cancelled = False
    dynamic_node = NodeContext(
        path="/s0/@step",
        attempt=3,
        remaining_timeout_fn=lambda: remaining,
        is_cancelled_fn=lambda: cancelled,
    )
    assert dynamic_node.attempt == 3
    assert dynamic_node.remaining_timeout() == 12.5
    assert dynamic_node.is_cancelled() is False

    remaining = 1.25
    cancelled = True
    assert dynamic_node.remaining_timeout() == 1.25
    assert dynamic_node.is_cancelled() is True

    with pytest.raises((FrozenInstanceError, AttributeError)):
        dynamic_node.attempt = 4  # type: ignore[misc]


def test_flow_context_readonly_metadata_and_resources() -> None:
    node_ctx = NodeContext(path="/s0/@step", attempt=2)
    raw_meta = {"tenant": "acme"}
    raw_res = {"db": "conn"}
    ctx = FlowContext(
        run_id="run-1",
        name="orders",
        node=node_ctx,
        metadata=raw_meta,
        resources=raw_res,
    )

    # Mutating original input dicts must not mutate FlowContext views.
    raw_meta["tenant"] = "mutated"
    raw_res["db"] = "mutated"

    assert ctx.run_id == "run-1"
    assert ctx.name == "orders"
    assert ctx.node is node_ctx
    assert isinstance(ctx.metadata, MappingProxyType)
    assert isinstance(ctx.resources, MappingProxyType)
    assert ctx.metadata["tenant"] == "acme"
    assert ctx.resource("db") == "conn"

    with pytest.raises(KeyError):
        ctx.resource("missing")
    with pytest.raises(TypeError):
        ctx.metadata["tenant"] = "evil"  # type: ignore[index]
    with pytest.raises((FrozenInstanceError, AttributeError)):
        ctx.name = "other"  # type: ignore[misc]

    # Passing already-wrapped MappingProxyType keeps it read-only directly.
    proxy_meta = MappingProxyType({"env": "prod"})
    proxy_res = MappingProxyType({"cache": "redis"})
    ctx_proxy = FlowContext(
        run_id="run-2",
        name="billing",
        node=node_ctx,
        metadata=proxy_meta,
        resources=proxy_res,
    )
    assert ctx_proxy.metadata is proxy_meta
    assert ctx_proxy.resources is proxy_res
    assert ctx_proxy.resource("cache") == "redis"


def test_bind_reset_and_nested_flow_contexts() -> None:
    outer = FlowContext(
        run_id="outer",
        name="outer-flow",
        node=NodeContext(path="/@outer"),
    )
    inner = FlowContext(
        run_id="inner",
        name="inner-flow",
        node=NodeContext(path="/@inner", attempt=2),
    )

    token = bind_flow_context(outer)
    try:
        assert current_flow() is outer
        with use_flow_context(inner) as bound:
            assert bound is inner
            assert current_flow() is inner
        assert current_flow() is outer

        with pytest.raises(RuntimeError, match="boom"), use_flow_context(inner):
            assert current_flow() is inner
            raise RuntimeError("boom")
        assert current_flow() is outer
    finally:
        reset_flow_context(token)

    with pytest.raises(LookupError):
        current_flow()


# ---------------------------------------------------------------------------
# 3. AST, Topology Digest, Walk, Step Path, Py 3.14 FORWARDREF
# ---------------------------------------------------------------------------


def test_retry_policy_defaults_and_validation() -> None:
    default_policy = RetryPolicy()
    assert default_policy.max_attempts == 3
    assert default_policy.backoff_s == 0.1
    assert default_policy.backoff_factor == 2.0
    assert default_policy.max_backoff_s == 30.0
    assert default_policy.max_duration is None
    assert default_policy.retry_on == (Exception,)
    assert default_policy.jitter == 0.0

    boundary = RetryPolicy(
        max_attempts=1,
        backoff_s=0.0,
        backoff_factor=1.0,
        max_backoff_s=0.0,
        max_duration=0.5,
        retry_on=(ValueError, KeyError),
        jitter=1.0,
    )
    assert boundary.max_duration == 0.5
    with pytest.raises((FrozenInstanceError, AttributeError)):
        boundary.max_attempts = 2  # type: ignore[misc]

    invalid_kwargs_list: list[dict[str, Any]] = [
        {"max_attempts": 0},
        {"backoff_s": -0.1},
        {"backoff_factor": 0.9},
        {"max_backoff_s": -1.0},
        {"max_duration": 0.0},
        {"max_duration": -5.0},
        {"jitter": -0.01},
        {"jitter": 1.01},
        {"retry_on": ()},
        {"retry_on": (int,)},
        {"retry_on": ("not-an-exception",)},
    ]
    for kwargs in invalid_kwargs_list:
        with pytest.raises(ValueError):
            RetryPolicy(**kwargs)


def test_node_spec_invariants_and_immutability() -> None:
    raw_meta = {"team": "core"}
    spec = NodeSpec(
        id="pkg:step",
        name="step",
        fn=_sample_fn,
        is_async=False,
        timeout_s=5.0,
        void=True,
        tags=frozenset({"fast"}),
        meta=raw_meta,
    )
    raw_meta["team"] = "changed"
    assert isinstance(spec.meta, MappingProxyType)
    assert spec.meta["team"] == "core"

    proxy_meta = MappingProxyType({"k": 1})
    spec_proxy = NodeSpec(
        id="pkg:step2",
        name="step2",
        fn=_sample_fn,
        is_async=True,
        meta=proxy_meta,
    )
    assert spec_proxy.meta is proxy_meta

    with pytest.raises((FrozenInstanceError, AttributeError)):
        spec.name = "other"  # type: ignore[misc]

    with pytest.raises(WiringError):
        NodeSpec(id="", name="step", fn=_sample_fn, is_async=False)
    with pytest.raises(WiringError):
        NodeSpec(id="pkg:step", name="", fn=_sample_fn, is_async=False)
    with pytest.raises(WiringError):
        NodeSpec(id="pkg:step", name="step", fn=_sample_fn, is_async=False, timeout_s=0)
    with pytest.raises(WiringError):
        NodeSpec(
            id="pkg:step", name="step", fn=_sample_fn, is_async=False, timeout_s=-2.0
        )


def test_all_eleven_ast_nodes_invariants_and_immutability() -> None:
    a = _make_node("pkg:a", "a")
    b = _make_node("pkg:b", "b")

    raw_kwargs = {"x": 1}
    bind_node = Bind(expr=a, args=(10,), kwargs=raw_kwargs)
    raw_kwargs["x"] = 999
    assert isinstance(bind_node.kwargs, MappingProxyType)
    assert bind_node.kwargs["x"] == 1

    proxy_kwargs = MappingProxyType({"y": 2})
    bind_proxy = Bind(expr=a, kwargs=proxy_kwargs)
    assert bind_proxy.kwargs is proxy_kwargs

    all_nodes: tuple[tuple[Expr, str], ...] = (
        (a, "spec"),
        (bind_node, "expr"),
        (Seq(steps=(a, b)), "steps"),
        (Par(branches=(a, b)), "branches"),
        (Map(body=a, concurrency=2), "concurrency"),
        (Route(branches=(("ok", a),), default=b), "default"),
        (Catch(primary=a, handlers=((ValueError, b),), default=b), "default"),
        (Safe(expr=a), "expr"),
        (Loop(body=a, max_steps=3, until=_until_done), "max_steps"),
        (Wait(key="approve", schema=str, timeout_s=10.0), "key"),
        (Named(alias="step_a", expr=a), "alias"),
    )
    assert len(all_nodes) == 11
    for node, attr in all_nodes:
        with pytest.raises((FrozenInstanceError, AttributeError)):
            setattr(node, attr, None)

    with pytest.raises(WiringError):
        Seq(steps=())
    with pytest.raises(WiringError):
        Par(branches=())
    with pytest.raises(WiringError):
        Map(body=a, concurrency=0)
    with pytest.raises(WiringError):
        Route(branches=(), default=None)
    with pytest.raises(WiringError):
        Catch(primary=a, handlers=(), default=None)
    with pytest.raises(WiringError):
        Catch(primary=a, handlers=((int, b),))  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        Loop(body=a, max_steps=0)
    with pytest.raises(WiringError):
        Loop(body=a, max_steps=2, until="not-callable")  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        Wait(key="")
    with pytest.raises(WiringError):
        Wait(key="k", timeout_s=0.0)
    with pytest.raises(WiringError):
        Wait(key="k", timeout_s=-1.0)
    with pytest.raises(WiringError):
        Named(alias="", expr=a)


def test_seq_associative_flattening_and_flatten_seq() -> None:
    a = _make_node("pkg:a", "a")
    b = _make_node("pkg:b", "b")
    c = _make_node("pkg:c", "c")

    left = Seq(steps=(Seq(steps=(a, b)), c))
    right = Seq(steps=(a, Seq(steps=(b, c))))
    expected = Seq(steps=(a, b, c))

    assert left == right == expected
    assert left.steps == (a, b, c)

    assert flatten_seq(a) is a
    assert flatten_seq(Seq(steps=(a,))) is a
    assert flatten_seq(Seq(steps=(a, b)), c) == expected
    assert flatten_seq(a, Seq(steps=(b, c))) == expected
    with pytest.raises(WiringError):
        flatten_seq()


def test_output_ref_error_sentinel_and_expr_descriptor() -> None:
    a = _make_node("pkg:a", "a")
    b = _make_node("pkg:b", "b")
    bind_a = Bind(expr=a, kwargs={"k": 1})
    named_a = Named(alias="n", expr=a)

    for valid_target in (a, bind_a, named_a):
        ref = OutputRef(target=valid_target)
        assert ref.target is valid_target

    invalid_targets: tuple[Expr, ...] = (
        Seq(steps=(a, b)),
        Par(branches=(a, b)),
        Map(body=a),
        Route(branches=(("k", a),)),
        Catch(primary=a, default=b),
        Safe(expr=a),
        Loop(body=a, max_steps=2),
        Wait(key="w"),
    )
    for bad_target in invalid_targets:
        with pytest.raises(WiringError):
            OutputRef(target=bad_target)

    assert isinstance(Error, ErrorSentinel)
    assert repr(Error) == "Error"
    assert pickle.loads(pickle.dumps(Error)) is Error

    desc = ExprDescriptor(kind="node", payload={"id": "pkg:a"})
    assert desc.kind == "node"
    assert desc.topology_digest == ""
    assert desc.version == 1
    with pytest.raises(WiringError):
        ExprDescriptor(kind="", payload={})
    with pytest.raises(WiringError):
        ExprDescriptor(kind="node", payload={}, version=0)


def test_step_path_bijective_encoding_and_zero_collisions() -> None:
    assert PATH_ROUTE_DECISION == "$route"
    assert PATH_ROUTE_DEFAULT == "r*"
    assert PATH_CATCH_TRY == "try"
    assert PATH_CATCH_DEFAULT == "fb*"
    assert PATH_SAFE == "safe"
    assert PATH_SUBFLOW == "$sub"
    assert PATH_FLOW_RESULT == "$flow_result"

    assert seq_segment(0) == "s0"
    assert par_segment(2) == "p2"
    assert map_segment(3) == "m3"
    assert loop_segment(4) == "i4"
    assert route_branch_segment(5) == "r5"
    assert catch_handler_segment(6) == "fb6"

    for builder in (
        seq_segment,
        par_segment,
        map_segment,
        loop_segment,
        route_branch_segment,
        catch_handler_segment,
    ):
        with pytest.raises(ValueError):
            builder(-1)

    tricky_tokens = [
        "",
        "simple",
        "safe-_.~AZ09",
        "a/b",
        "a%2Fb",
        "a%252Fb",
        "/",
        "%",
        "[x]",
        "%5Bx%5D",
        "a]b",
        "@node",
        "$route",
        "space here",
        "tab\there\nline",
        "审批/节点[1]@%$🚀",
    ]
    encoded = [escape_path_token(tok) for tok in tricky_tokens]
    assert len(set(encoded)) == len(tricky_tokens)
    for enc in encoded:
        assert "/" not in enc
        assert "[" not in enc
        assert "]" not in enc
    for original, enc in zip(tricky_tokens, encoded, strict=True):
        assert unescape_path_token(enc) == original

    path_ab = (seq_segment(0), node_segment("a/b"))
    path_a_pct_b = (seq_segment(0), node_segment("a%2Fb"))
    path_a_then_b = (seq_segment(0), node_segment("a"), node_segment("b"))
    rendered_paths = {
        format_step_path(path_ab),
        format_step_path(path_a_pct_b),
        format_step_path(path_a_then_b),
    }
    assert len(rendered_paths) == 3

    assert format_step_path(()) == "/"
    assert parse_step_path("/") == ()

    complex_path = (
        seq_segment(0),
        named_segment("alias/with[%]"),
        wait_segment("approve/键[0]"),
        node_segment("step@$% /中文"),
    )
    rendered = format_step_path(complex_path)
    assert parse_step_path(rendered) == complex_path

    for bad_segments in (("",), ("a/b",), ("s0", "")):
        with pytest.raises(ValueError):
            format_step_path(bad_segments)
    for bad_rendered in ("", "s0/@a", "/s0//s1", "/s0/"):
        with pytest.raises(ValueError):
            parse_step_path(bad_rendered)


def test_topology_digest_invariance_and_sensitivity() -> None:
    base_node = _make_node("mod:fn", "fn")
    tuned_node = _make_node(
        "mod:fn",
        "fn",
        retry=RetryPolicy(max_attempts=5),
        timeout_s=15.0,
        validate=False,
        tags=frozenset({"gpu", "v2"}),
        meta={"owner": "ml"},
    )
    base_flow = Seq(
        steps=(
            Map(body=base_node, concurrency=None),
            Wait(key="approve", schema=dict, timeout_s=None),
        )
    )
    tuned_flow = Seq(
        steps=(
            Map(body=tuned_node, concurrency=8),
            Wait(key="approve", schema=dict, timeout_s=60.0),
        )
    )

    digest_base = topology_digest(base_flow)
    assert len(digest_base) == 64
    assert digest_base == topology_digest(base_flow)
    assert digest_base == topology_digest(tuned_flow)

    assert topology_digest(base_node) != topology_digest(_make_node("mod:other", "fn"))
    assert topology_digest(base_node) != topology_digest(_make_node("mod:fn", "fn2"))
    assert topology_digest(base_node) != topology_digest(
        _make_node("mod:fn", "fn", void=True)
    )

    b = _make_node("mod:b", "b")
    assert topology_digest(Seq(steps=(base_node, b))) != topology_digest(
        Par(branches=(base_node, b))
    )
    assert topology_digest(Seq(steps=(base_node, b))) != topology_digest(
        Seq(steps=(b, base_node))
    )
    assert topology_digest(Safe(expr=base_node)) != topology_digest(base_node)
    assert topology_digest(Named(alias="x", expr=base_node)) != topology_digest(
        Named(alias="y", expr=base_node)
    )

    bind_val = Bind(expr=b, args=(1,), kwargs={"k": 2})
    bind_val_other = Bind(expr=b, args=(999,), kwargs={"k": 888})
    bind_err = Bind(expr=b, args=(Error,), kwargs={"k": 2})
    bind_ref = Bind(expr=b, args=(OutputRef(target=base_node),), kwargs={"k": 2})
    assert topology_digest(bind_val) == topology_digest(bind_val_other)
    assert (
        len(
            {
                topology_digest(bind_val),
                topology_digest(bind_err),
                topology_digest(bind_ref),
            }
        )
        == 3
    )

    route_variants = [
        Route(branches=((None, base_node),)),
        Route(branches=((True, base_node),)),
        Route(branches=((1, base_node),)),
        Route(branches=((1.0, base_node),)),
        Route(branches=(("1", base_node),)),
        Route(branches=((_RouteEnum.FAST, base_node),)),
        Route(branches=((_RouteIntEnum.ONE, base_node),)),
        Route(branches=((("a", 1), base_node),)),
        Route(branches=((_CustomKey("k"), base_node),)),
        Route(branches=(("fast", base_node),), default=b),
    ]
    assert len({topology_digest(r) for r in route_variants}) == len(route_variants)

    catch_a = Catch(primary=base_node, handlers=((ValueError, b),))
    catch_b = Catch(primary=base_node, handlers=((KeyError, b),))
    catch_c = Catch(primary=base_node, handlers=((ValueError, b),), default=b)
    assert len({topology_digest(x) for x in (catch_a, catch_b, catch_c)}) == 3

    loop_none = Loop(body=base_node, max_steps=3, until=None)
    loop_steps = Loop(body=base_node, max_steps=4, until=None)
    loop_fn = Loop(body=base_node, max_steps=3, until=_until_done)
    loop_obj = Loop(body=base_node, max_steps=3, until=_CallablePredicate())
    assert (
        len({topology_digest(x) for x in (loop_none, loop_steps, loop_fn, loop_obj)})
        == 4
    )

    wait_none = Wait(key="k", schema=None)
    wait_type = Wait(key="k", schema=int)
    wait_expr = Wait(key="k", schema=list[int])
    assert len({topology_digest(x) for x in (wait_none, wait_type, wait_expr)}) == 3


def test_walk_expr_and_iter_children_all_eleven_nodes() -> None:
    a = _make_node("pkg:a", "a")
    b = _make_node("pkg:b", "b")
    c = _make_node("pkg:c", "c")
    wait_node = Wait(key="approve")

    route_no_default = Route(branches=(("x", a),))
    assert iter_children(route_no_default) == (a,)
    catch_no_default = Catch(primary=a, handlers=((ValueError, b),))
    assert iter_children(catch_no_default) == (a, b)
    assert iter_children(a) == ()
    assert iter_children(wait_node) == ()

    bind_node = Bind(expr=a, kwargs={"k": 1})
    safe_node = Safe(expr=c)
    par_node = Par(branches=(b, safe_node))
    map_node = Map(body=a)
    route_node = Route(branches=(("fast", b),), default=wait_node)
    catch_node = Catch(primary=a, handlers=((ValueError, b),), default=c)
    loop_node = Loop(body=a, max_steps=3, until=_until_done)
    named_node = Named(alias="final", expr=b)
    root = Seq(
        steps=(
            bind_node,
            par_node,
            map_node,
            route_node,
            catch_node,
            loop_node,
            named_node,
        )
    )

    visited = list(walk_expr(root))
    assert visited == [
        root,
        bind_node,
        a,
        par_node,
        b,
        safe_node,
        c,
        map_node,
        a,
        route_node,
        b,
        wait_node,
        catch_node,
        a,
        b,
        c,
        loop_node,
        a,
        named_node,
        b,
    ]
    assert {type(node) for node in visited} == {
        NodeExpr,
        Bind,
        Seq,
        Par,
        Map,
        Route,
        Catch,
        Safe,
        Loop,
        Wait,
        Named,
    }


def test_inspect_signature_and_py314_forwardref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fn_with_forward_ref(value: NonExistentForwardType) -> int:  # type: ignore[name-defined]  # noqa: F821
        return int(value)

    sig = inspect_signature(fn_with_forward_ref)
    assert list(sig.parameters) == ["value"]

    sentinel_format = object()
    fake_annotationlib = types.ModuleType("annotationlib")
    fake_annotationlib.Format = types.SimpleNamespace(FORWARDREF=sentinel_format)  # type: ignore[attr-defined]
    captured: dict[str, Any] = {}
    real_signature = inspect.signature

    def spy_signature(obj: Any, **kwargs: Any) -> inspect.Signature:
        captured["obj"] = obj
        captured["kwargs"] = kwargs
        return real_signature(obj)

    monkeypatch.setitem(sys.modules, "annotationlib", fake_annotationlib)
    monkeypatch.setattr(sys, "version_info", (3, 14, 0, "final", 0))
    monkeypatch.setattr(inspect, "signature", spy_signature)

    sig_314 = inspect_signature(_sample_fn)
    assert list(sig_314.parameters) == ["x"]
    assert captured["obj"] is _sample_fn
    assert captured["kwargs"] == {"annotation_format": sentinel_format}


# ---------------------------------------------------------------------------
# 4. Mermaid Renderer
# ---------------------------------------------------------------------------


def test_render_mermaid_all_eleven_nodes_and_features() -> None:
    a = _make_node("pkg:a", "parse_order")
    void_node = _make_node("pkg:notify", "notify", void=True)
    b = _make_node("pkg:b", "score")
    c = _make_node("pkg:c", "fallback")
    orphan = _make_node("pkg:orphan", "orphan")

    bind_refs = Bind(
        expr=b,
        args=(OutputRef(target=a), "plain"),
        kwargs={
            "order": OutputRef(target=a),
            "missing": OutputRef(target=orphan),
            "flag": True,
        },
    )
    route_no_def = Route(branches=(("only", b),))
    catch_no_def = Catch(primary=a, handlers=((KeyError, c),))
    loop_no_until = Loop(body=a, max_steps=2)
    loop_callable = Loop(body=a, max_steps=3, until=_CallablePredicate())

    composite = Seq(
        steps=(
            a,
            void_node,
            bind_refs,
            Par(branches=(Safe(expr=b), Map(body=c))),
            Route(branches=(("fast", b),), default=Wait(key="approve")),
            route_no_def,
            Catch(primary=a, handlers=((ValueError, b),), default=c),
            catch_no_def,
            Loop(body=a, max_steps=4, until=_until_done),
            loop_no_until,
            loop_callable,
            Named(alias="final_stage", expr=b),
        )
    )

    diagram = render_mermaid(composite)
    assert diagram == render_mermaid(composite)
    assert diagram.startswith("flowchart LR\n")
    assert "parse_order" in diagram
    assert "notify (void)" in diagram
    assert '(["par"])' in diagram
    assert '(["join"])' in diagram
    assert '["map"]' in diagram
    assert '{"route"}' in diagram
    assert '|"fast"|' in diagram
    assert '|"default"|' in diagram
    assert '|"ValueError"|' in diagram
    assert '|"catch *"|' in diagram
    assert '["safe"]' in diagram
    assert "loop (max=4, until=_until_done)" in diagram
    assert "loop (max=2)" in diagram
    assert "loop (max=3, until=predicate)" in diagram
    assert '|"next"|' in diagram
    assert '(["wait: approve"])' in diagram
    assert '["final_stage"]' in diagram
    assert '-.->|".out"|' in diagram
    assert '-.->|"order=.out"|' in diagram
    assert "missing=.out" not in diagram


def test_render_mermaid_escaping_and_directions() -> None:
    special_node = _make_node("pkg:special", 'a & "b" <c>\nd\re')
    expr = Named(
        alias='grp <1> & "2"',
        expr=Route(
            branches=(('k&"1"\n<x>', special_node),),
            default=Wait(key='wait "k" & <tag>'),
        ),
    )

    for direction in ("LR", "RL", "TB", "TD", "BT"):
        diagram = render_mermaid(expr, direction=direction)
        assert diagram.startswith(f"flowchart {direction}\n")
        assert "&amp;" in diagram
        assert "&quot;" in diagram
        assert "&lt;" in diagram
        assert "&gt;" in diagram
        assert "a &amp; &quot;b&quot; &lt;c&gt; d e" in diagram

    with pytest.raises(ValueError):
        render_mermaid(special_node, direction="UP")


# ---------------------------------------------------------------------------
# 5. SPI DTOs, ErrorRecord, Result, Events & Protocols
# ---------------------------------------------------------------------------


def test_status_enums_and_unset_sentinel() -> None:
    assert {s.value for s in FlowStatus} == {
        "pending",
        "running",
        "paused",
        "completed",
        "failed",
        "cancelled",
    }
    assert {s.value for s in NodeStatus} == {
        "queued",
        "running",
        "retrying",
        "completed",
        "failed",
        "cancelled",
        "skipped",
        "paused",
    }
    assert isinstance(UNSET, UnsetType)
    assert repr(UNSET) == "UNSET"
    assert pickle.loads(pickle.dumps(UNSET)) is UNSET


def test_error_record_from_exception_chains_and_matches() -> None:
    # Explicit __cause__ chain (3 levels deep).
    root = KeyError("missing_key")
    mid = ValueError("bad_value")
    mid.__cause__ = root
    outer = RuntimeError("wrapper")
    outer.__cause__ = mid

    rec = ErrorRecord.from_exception(outer)
    assert rec.type_name == "builtins.RuntimeError"
    assert rec.message == "wrapper"
    assert rec.retryable is True
    assert rec.matches(RuntimeError)
    assert rec.matches(Exception)
    assert rec.matches(TypeError, RuntimeError)
    assert not rec.matches(ValueError)
    assert not rec.matches()
    assert rec.cause is not None
    assert rec.cause.matches(ValueError)
    assert rec.cause.cause is not None
    assert rec.cause.cause.matches(KeyError)
    assert rec.cause.cause.matches(LookupError)
    assert rec.cause.cause.cause is None

    # Implicit __context__ vs suppressed context (raise ... from None).
    try:
        try:
            raise KeyError("implicit_root")
        except KeyError:
            raise RuntimeError("implicit_outer")  # noqa: B904
    except RuntimeError as implicit_exc:
        implicit_rec = ErrorRecord.from_exception(implicit_exc)
        assert implicit_rec.cause is not None
        assert implicit_rec.cause.matches(KeyError)

    try:
        try:
            raise KeyError("suppressed_root")
        except KeyError:
            raise RuntimeError("suppressed_outer") from None
    except RuntimeError as suppressed_exc:
        suppressed_rec = ErrorRecord.from_exception(suppressed_exc)
        assert suppressed_rec.cause is None

    # Cycle protection in malformed __cause__ chain.
    cyc_a = ValueError("a")
    cyc_b = ValueError("b")
    cyc_a.__cause__ = cyc_b
    cyc_b.__cause__ = cyc_a
    cyc_rec = ErrorRecord.from_exception(cyc_a)
    assert cyc_rec.cause is not None
    assert cyc_rec.cause.cause is None

    # StreamletError retryable flag & explicit override & non-Exception BaseException.
    wiring_rec = ErrorRecord.from_exception(WiringError("bad"))
    assert wiring_rec.retryable is False
    assert wiring_rec.matches(WiringError)
    assert wiring_rec.matches(StreamletError)
    assert wiring_rec.matches(Exception)
    assert not wiring_rec.matches(NodeTimeoutError)

    timeout_rec = ErrorRecord.from_exception(NodeTimeoutError("slow"), retryable=True)
    assert timeout_rec.retryable is True
    assert timeout_rec.matches(NodeTimeoutError)
    assert timeout_rec.matches(StreamletError)
    assert timeout_rec.matches(TimeoutError)

    base_rec = ErrorRecord.from_exception(_CustomBaseException("stop"))
    assert base_rec.retryable is False
    assert base_rec.matches(_CustomBaseException)
    assert base_rec.matches(BaseException)
    assert not base_rec.matches(Exception)

    # Bare builtin names in persisted/hand-crafted ErrorRecord still match.
    bare_rec = ErrorRecord(
        type_name="ValueError",
        type_mro=("ValueError", "Exception", "BaseException"),
        message="bare",
    )
    assert bare_rec.matches(ValueError)
    assert bare_rec.matches(Exception)
    assert not bare_rec.matches(TypeError)


def test_result_ok_failure_invariants_and_unwrap() -> None:
    ok_val = Result.success(42)
    assert ok_val.ok is True
    assert ok_val.value == 42
    assert ok_val.error is None
    assert ok_val.unwrap() == 42

    ok_none: Result[None] = Result.success(None)
    assert ok_none.ok is True
    assert ok_none.unwrap() is None

    err_with_msg = ErrorRecord.from_exception(ValueError("boom"), retryable=True)
    fail_res = Result.failure(err_with_msg)
    assert fail_res.ok is False
    assert fail_res.value is None
    assert fail_res.error is err_with_msg
    with pytest.raises(StreamletError, match="builtins.ValueError: boom") as exc_info:
        fail_res.unwrap()
    assert exc_info.value.retryable is True

    err_empty_msg = ErrorRecord.from_exception(RuntimeError())
    fail_empty = Result.failure(err_empty_msg)
    with pytest.raises(StreamletError, match=r"^builtins\.RuntimeError$"):
        fail_empty.unwrap()

    with pytest.raises(ValueError, match="cannot carry an error"):
        Result(ok=True, value=1, error=err_with_msg)
    with pytest.raises(ValueError, match="must carry an ErrorRecord"):
        Result(ok=False, value=None, error=None)
    with pytest.raises(ValueError, match="cannot carry a value"):
        Result(ok=False, value=1, error=err_with_msg)


async def test_spi_dtos_host_and_eight_events() -> None:
    caps_default = BackendCapabilities()
    assert caps_default == BackendCapabilities(
        supports_retry=False,
        supports_timeout=False,
        event_sourced=False,
        blocking_wait=False,
        cross_process=False,
    )
    caps_custom = BackendCapabilities(
        supports_retry=True,
        supports_timeout=True,
        event_sourced=True,
        blocking_wait=True,
        cross_process=True,
    )
    assert caps_custom.event_sourced is True
    with pytest.raises((FrozenInstanceError, AttributeError)):
        caps_custom.cross_process = False  # type: ignore[misc]

    # WorkerEnv freezes resources & hooks.
    raw_res = {"db": "pg"}

    def dummy_hook(
        spec: NodeSpec,
        ctx: FlowContext,
        headers: Mapping[str, str],
    ) -> contextlib.AbstractContextManager[None]:
        del spec, ctx, headers
        return contextlib.nullcontext()

    env = WorkerEnv(resources=raw_res, hooks=(dummy_hook,))
    raw_res["db"] = "mutated"
    assert isinstance(env.resources, MappingProxyType)
    assert env.resources["db"] == "pg"
    assert env.hooks == (dummy_hook,)
    with pytest.raises(TypeError):
        env.resources["db"] = "evil"  # type: ignore[index]
    with pytest.raises((FrozenInstanceError, AttributeError)):
        env.hooks = ()  # type: ignore[misc]

    proxy_res = MappingProxyType({"k": 1})
    env_proxy = WorkerEnv(resources=proxy_res)
    assert env_proxy.resources is proxy_res

    # ExecutionHost no-op default callbacks & active callbacks.
    noop_host = ExecutionHost()
    err = ErrorRecord.from_exception(RuntimeError("retry me"))
    await noop_host.emit_started(1)
    await noop_host.emit_retrying(1, err, 0.25)

    started_calls: list[int] = []
    retrying_calls: list[tuple[int, ErrorRecord, float]] = []

    async def on_started(attempt: int) -> None:
        started_calls.append(attempt)

    async def on_retrying(attempt: int, error: ErrorRecord, delay_s: float) -> None:
        retrying_calls.append((attempt, error, delay_s))

    host = ExecutionHost(
        worker_env=env,
        on_started=on_started,
        on_retrying=on_retrying,
    )
    await host.emit_started(2)
    await host.emit_retrying(2, err, 0.5)
    assert started_calls == [2]
    assert retrying_calls == [(2, err, 0.5)]

    # SignalRequest / SignalValue / SignalPaused.
    token = PauseToken("/wait[a]", "a", "Decision", 10, 20)
    sig_val: SignalResult = SignalValue(value={"approved": True})
    sig_paused: SignalResult = SignalPaused(token=token)
    assert isinstance(sig_val, SignalValue)
    assert sig_val.value == {"approved": True}
    assert isinstance(sig_paused, SignalPaused)
    assert sig_paused.token == token

    req_default = SignalRequest(run_id="r1", step_path="/wait[a]", key="a")
    assert req_default.signal is UNSET
    req_with_val = SignalRequest(
        run_id="r1",
        step_path="/wait[a]",
        key="a",
        schema=dict,
        timeout_s=30.0,
        deadline_ns=999,
        signal={"approved": True},
    )
    assert req_with_val.signal == {"approved": True}

    # NodeCall freezes kwargs/meta/metadata/headers.
    node = _make_node("pkg:n", "n")
    raw_kwargs = {"x": 1}
    raw_headers = {"traceparent": "00-abc"}
    call = NodeCall(
        run_id="r1",
        flow_name="orders",
        step_path="/@n",
        spec=node.spec,
        args=(10,),
        kwargs=raw_kwargs,
        validate=True,
        timeout_s=5.0,
        retry=RetryPolicy(max_attempts=2),
        tags=frozenset({"critical"}),
        meta={"owner": "team"},
        metadata={"tenant": "acme"},
        headers=raw_headers,
        is_replaying=False,
    )
    raw_kwargs["x"] = 999
    raw_headers["traceparent"] = "mutated"
    assert isinstance(call.kwargs, MappingProxyType)
    assert isinstance(call.meta, MappingProxyType)
    assert isinstance(call.metadata, MappingProxyType)
    assert isinstance(call.headers, MappingProxyType)
    assert call.kwargs["x"] == 1
    assert call.headers["traceparent"] == "00-abc"

    outcome = NodeOutcome(value=123)
    assert outcome.value == 123
    assert outcome.is_subflow is False
    assert outcome.attempt == 1
    assert outcome.cached is False

    # All 8 frozen Event dataclasses carry run_id, timestamp_ns, step_path.
    events: tuple[Event, ...] = (
        FlowStarted(
            run_id="r1",
            timestamp_ns=1,
            flow_name="orders",
            topology_digest="abc",
            flow_version="v1",
        ),
        FlowPaused(run_id="r1", timestamp_ns=2, tokens=(token,)),
        FlowResumed(run_id="r1", timestamp_ns=3, signal_keys=("a",)),
        FlowFinished(
            run_id="r1",
            timestamp_ns=4,
            status=FlowStatus.COMPLETED,
            error=None,
            duration_ns=3,
        ),
        NodeQueued(
            run_id="r1",
            timestamp_ns=5,
            step_path="/@n",
            node_id="pkg:n",
            node_name="n",
        ),
        NodeStarted(
            run_id="r1",
            timestamp_ns=6,
            step_path="/@n",
            node_id="pkg:n",
            node_name="n",
            attempt=1,
        ),
        NodeRetrying(
            run_id="r1",
            timestamp_ns=7,
            step_path="/@n",
            node_id="pkg:n",
            node_name="n",
            attempt=1,
            error=err,
            delay_s=0.1,
        ),
        NodeFinished(
            run_id="r1",
            timestamp_ns=8,
            step_path="/@n",
            status=NodeStatus.COMPLETED,
            node_id="pkg:n",
            node_name="n",
            attempt=1,
            cached=False,
            error=None,
            duration_ns=2,
        ),
    )
    assert len(events) == 8
    for idx, event in enumerate(events, start=1):
        assert event.run_id == "r1"
        assert event.timestamp_ns == idx
        assert isinstance(event.step_path, str)
        with pytest.raises((FrozenInstanceError, AttributeError)):
            event.run_id = "other"  # type: ignore[misc]


def test_spi_protocols_structural_conformance() -> None:
    class _StubBackend:
        @property
        def capabilities(self) -> BackendCapabilities:
            return BackendCapabilities()

        async def run_node(self, call: NodeCall, host: ExecutionHost) -> NodeOutcome:
            return NodeOutcome(value=None)

        async def run_parallel(
            self,
            branches: Sequence[Callable[[], Awaitable[Any]]],
            *,
            concurrency: int | None = None,
        ) -> list[Any]:
            return []

        async def resolve(self, value: Any) -> Any:
            return value

        async def wait_signal(self, req: SignalRequest) -> SignalResult:
            return SignalValue(value=None)

        async def shield(self, fn: Callable[[], Awaitable[Any]]) -> Any:
            return await fn()

        def now_ns(self) -> int:
            return 0

        def new_run_id(self) -> str:
            return "run-1"

        def is_replaying(self) -> bool:
            return False

    class _StubCodec:
        def bind_scope(
            self,
            schemas: Iterable[Any],
            nodes: Mapping[str, NodeSpec],
        ) -> Codec:
            return self

        def encode(self, value: Any) -> Any:
            return value

        def decode(self, payload: Any) -> Any:
            return payload

        def encode_expr(self, expr: Expr) -> ExprDescriptor:
            return ExprDescriptor(kind="node", payload={})

        def decode_expr(self, descriptor: ExprDescriptor) -> Expr:
            return _make_node("pkg:x", "x")

    class _StubMiddleware:
        replay_safe: bool = True

        async def __call__(self, call: NodeCall, call_next: NextFn) -> NodeOutcome:
            return await call_next(call)

    class _StubSink:
        def __call__(self, event: Event) -> None:
            return None

    class _StubWorkerHook:
        def __call__(
            self,
            spec: NodeSpec,
            ctx: FlowContext,
            headers: Mapping[str, str],
        ) -> contextlib.AbstractContextManager[None]:
            return contextlib.nullcontext()

    class _StubBuilder:
        def add_resource(self, key: str, value: Any) -> None:
            return None

        def add_worker_hook(self, hook: WorkerHook) -> None:
            return None

        def add_middleware(self, middleware: Middleware) -> None:
            return None

        def add_sink(self, sink: EventSink) -> None:
            return None

        def set_codec(self, codec: Codec) -> None:
            return None

    class _StubPlugin:
        def configure(self, builder: RuntimeConfigBuilder) -> None:
            return None

    assert isinstance(_StubBackend(), ExecutionBackend)
    assert isinstance(InMemoryCheckpointer(), Checkpointer)
    assert isinstance(_StubCodec(), Codec)
    assert isinstance(_StubMiddleware(), Middleware)
    assert isinstance(_StubSink(), EventSink)
    assert isinstance(_StubWorkerHook(), WorkerHook)
    assert isinstance(_StubBuilder(), WorkerEnvBuilder)
    assert isinstance(_StubBuilder(), RuntimeConfigBuilder)
    assert isinstance(_StubPlugin(), Plugin)


# ---------------------------------------------------------------------------
# 6. InMemoryCheckpointer
# ---------------------------------------------------------------------------


async def test_in_memory_checkpointer_crud_and_mutation_isolation() -> None:
    cp = InMemoryCheckpointer()
    assert await cp.load_run("missing") is None
    assert await cp.load_steps("missing") == {}

    entry_arg = {"items": [1, 2]}
    entry_kwargs: dict[str, Any] = {"nested": [10, 20]}
    meta: dict[str, Any] = {"env": "test", "tags": ["a"]}
    run = RunRecord(
        run_id="run-1",
        topology_digest="digest-1",
        flow_name="orders",
        flow_version="1.0",
        status=FlowStatus.RUNNING,
        entry_args=(entry_arg,),
        entry_kwargs=entry_kwargs,
        metadata=meta,
        pending_tokens=(),
        error=None,
        created_at_ns=100,
        updated_at_ns=100,
    )
    await cp.save_run(run)

    # Empty steps after save_run returns empty dict.
    assert await cp.load_steps("run-1") == {}

    # Mutating caller inputs after save_run must not corrupt stored state.
    entry_arg["items"].append(999)
    entry_kwargs["nested"].append(999)
    meta["tags"].append("corrupt")

    # Duplicate run_id raises RunAlreadyExistsError.
    with pytest.raises(RunAlreadyExistsError):
        await cp.save_run(run)

    loaded = await cp.load_run("run-1")
    assert loaded is not None
    assert loaded.entry_args == ({"items": [1, 2]},)
    assert loaded.entry_kwargs == {"nested": [10, 20]}
    assert loaded.metadata == {"env": "test", "tags": ["a"]}

    # Mutating returned data must not corrupt stored state.
    loaded.entry_args[0]["items"].append(888)
    assert isinstance(loaded.entry_kwargs, dict)
    loaded.entry_kwargs["nested"].append(888)
    assert isinstance(loaded.metadata, dict)
    loaded.metadata["tags"].append("corrupt2")

    loaded_again = await cp.load_run("run-1")
    assert loaded_again is not None
    assert loaded_again.entry_args == ({"items": [1, 2]},)
    assert loaded_again.entry_kwargs == {"nested": [10, 20]}
    assert loaded_again.metadata == {"env": "test", "tags": ["a"]}

    # MappingProxyType inputs on RunRecord work cleanly as well.
    proxy_run = RunRecord(
        run_id="run-proxy",
        topology_digest="digest-2",
        flow_name="billing",
        entry_kwargs=MappingProxyType({"k": [1]}),
        metadata=MappingProxyType({"m": "v"}),
    )
    await cp.save_run(proxy_run)
    loaded_proxy = await cp.load_run("run-proxy")
    assert loaded_proxy is not None
    assert loaded_proxy.entry_kwargs == {"k": [1]}
    assert loaded_proxy.metadata == {"m": "v"}

    # update_run_status updates status/tokens/error while preserving other fields.
    token = PauseToken("/wait[ok]", "ok", "Schema", 200, 500)
    await cp.update_run_status(
        "run-1",
        FlowStatus.PAUSED,
        pending_tokens=(token,),
    )
    paused = await cp.load_run("run-1")
    assert paused is not None
    assert paused.status is FlowStatus.PAUSED
    assert paused.pending_tokens == (token,)
    assert paused.error is None
    assert paused.topology_digest == "digest-1"
    assert paused.created_at_ns == 100

    err = ErrorRecord.from_exception(RuntimeError("terminal failure"))
    await cp.update_run_status("run-1", FlowStatus.FAILED, error=err)
    failed = await cp.load_run("run-1")
    assert failed is not None
    assert failed.status is FlowStatus.FAILED
    assert failed.pending_tokens == ()
    assert failed.error == err

    # Unknown run_id on update_run_status raises KeyError.
    with pytest.raises(KeyError):
        await cp.update_run_status("unknown-run", FlowStatus.CANCELLED)

    # save_step, overwrite, subflow isolation, and load_steps isolation.
    payload: dict[str, Any] = {"items": ["a"]}
    subflow_payload: dict[str, Any] = {"nodes": ["x"]}
    step_paused = StepRecord(
        run_id="run-1",
        step_path="/s0/@step",
        node_id="pkg:step",
        status=NodeStatus.PAUSED,
        payload=payload,
        error=None,
        subflow=ExprDescriptor(kind="node", payload=subflow_payload),
        token=token,
        attempt=1,
    )
    await cp.save_step(step_paused)
    payload["items"].append("corrupt")
    subflow_payload["nodes"].append("corrupt")

    steps = await cp.load_steps("run-1")
    assert set(steps) == {"/s0/@step"}
    assert steps["/s0/@step"].payload == {"items": ["a"]}
    assert steps["/s0/@step"].subflow is not None
    assert steps["/s0/@step"].subflow.payload == {"nodes": ["x"]}
    assert steps["/s0/@step"].token == token

    # Mutating returned step records/payloads must not corrupt stored state.
    steps["/s0/@step"].payload["items"].append("corrupt2")
    steps["/s0/@step"].subflow.payload["nodes"].append("corrupt2")
    steps["/injected"] = step_paused

    steps_again = await cp.load_steps("run-1")
    assert set(steps_again) == {"/s0/@step"}
    assert steps_again["/s0/@step"].payload == {"items": ["a"]}
    assert steps_again["/s0/@step"].subflow is not None
    assert steps_again["/s0/@step"].subflow.payload == {"nodes": ["x"]}

    # Overwriting existing step_path updates stored step cleanly.
    step_done = StepRecord(
        run_id="run-1",
        step_path="/s0/@step",
        node_id="pkg:step",
        status=NodeStatus.COMPLETED,
        payload={"result": 42},
        attempt=2,
    )
    await cp.save_step(step_done)
    updated_steps = await cp.load_steps("run-1")
    assert updated_steps["/s0/@step"].status is NodeStatus.COMPLETED
    assert updated_steps["/s0/@step"].payload == {"result": 42}
    assert updated_steps["/s0/@step"].attempt == 2


# ---------------------------------------------------------------------------
# 7. Subprocess Sandbox Purity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_name",
    [
        "streamlet.exceptions",
        "streamlet.context",
        "streamlet.ast",
        "streamlet.mermaid",
        "streamlet.spi",
        "streamlet.checkpointer",
    ],
)
def test_phase1_modules_import_pure_stdlib_in_subprocess(module_name: str) -> None:
    code = (
        f"import sys, {module_name}; "
        f"forbidden = {list(FORBIDDEN_SANDBOX_MODULES)!r}; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Forbidden modules loaded by {module_name}: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
