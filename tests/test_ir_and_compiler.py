"""Tests for immutable Flow IR, immutables.Map, StepPath, digest, and compiler."""

from __future__ import annotations

import copy
import functools
import pickle
import sys
import threading
import types
from typing import Any

import pytest
from immutables import Map as FrozenMap

from streamlet import (
    Error,
    ErrorRecord,
    RetryPolicy,
    Runtime,
    StreamletError,
    WiringError,
    loop,
    named,
    node,
    par,
    safe,
)
from streamlet.compiler import PipeMode, compile_flow, to_static_path
from streamlet.dsl import ext
from streamlet.exceptions import (
    FlowTimeoutError,
    InputValidationError,
    OutputValidationError,
    RetryExhaustedError,
    RoutingError,
    SyncAwaitableError,
)
from streamlet.ir import (
    EMPTY_MAP,
    Bind,
    Catch,
    ExtExpr,
    Loop,
    Map,
    Named,
    NodeExpr,
    NodeSpec,
    OutputRef,
    Par,
    Route,
    Safe,
    Seq,
    extract_subflow_expr,
    flatten_seq,
    format_step_path,
    freeze_mapping,
    iter_children_with_segments,
    node_segment,
    normalize_tags,
    parse_step_path,
    topology_digest,
    validate_non_negative_finite,
    validate_positive_finite,
    validate_positive_int,
    walk_expr,
)
from streamlet.spi import dumps, loads
from tests import _worker_fixtures as wf
from tests.conftest import ExcGroup


def test_immutables_map_freezing_hashing_and_serialization() -> None:
    fm = freeze_mapping({"a": 1, "b": {"c": 2}})
    assert isinstance(fm, FrozenMap)
    assert isinstance(fm["b"], FrozenMap)
    assert fm == FrozenMap({"b": FrozenMap({"c": 2}), "a": 1})
    assert hash(fm) == hash(FrozenMap({"b": FrozenMap({"c": 2}), "a": 1}))
    assert freeze_mapping(fm) is fm
    assert freeze_mapping(None) is EMPTY_MAP
    assert freeze_mapping(FrozenMap({"x": {"y": 1}}))["x"] == FrozenMap({"y": 1})
    assert loads(dumps(fm)) == fm
    assert copy.deepcopy(fm) == fm

    # NodeSpec.meta & ExtExpr.config deeply isolate mutable containers from edits
    raw_meta: dict[str, object] = {
        "items": [1, 2],
        "nested": {"k": [3]},
        "s": {4},
        "buf": bytearray(b"hi"),
    }
    spec = NodeSpec(
        id="m.test", name="m", fn=wf.double_value.fn, is_async=False, meta=raw_meta
    )
    ext_expr = ExtExpr(kind="k", name="n", config=raw_meta)
    raw_meta["items"].append(99)  # type: ignore[attr-defined]
    raw_meta["nested"]["k"].append(99)  # type: ignore[index]
    raw_meta["s"].add(99)  # type: ignore[attr-defined]
    assert spec.meta["items"] == (1, 2)
    assert spec.meta["nested"]["k"] == (3,)
    assert spec.meta["s"] == frozenset({4})
    assert spec.meta["buf"] == b"hi"
    assert ext_expr.config["items"] == (1, 2)
    assert hash(spec) == hash(copy.deepcopy(spec))
    assert hash(ext_expr) == hash(copy.deepcopy(ext_expr))

    # Bind.kwargs keeps exact caller types and supports unhashable objects + hashing
    lock = threading.Lock()
    bound = Bind(NodeExpr(spec), args=([1, 2],), kwargs={"items": [3, 4], "lock": lock})
    assert isinstance(bound.kwargs, FrozenMap)
    assert isinstance(bound.kwargs["items"], list)
    assert bound.kwargs["lock"] is lock
    assert isinstance(hash(bound), int)
    assert bound == Bind(
        NodeExpr(spec), args=([1, 2],), kwargs={"items": [3, 4], "lock": lock}
    )


def test_node_spec_cloudpickle_and_deepcopy_adversarial_identity() -> None:
    # 1. functools.wraps closure keeps wrapper identity under deepcopy & cloudpickle
    def make_wrapped() -> object:
        @functools.wraps(wf.double_value.fn)
        def wrapper(x: int) -> int:
            return x + 100

        return node(wrapper)

    wrapped_node = make_wrapped()
    assert isinstance(wrapped_node, type(wf.double_value))
    assert copy.deepcopy(wrapped_node).run(5) == 105
    assert loads(dumps(wrapped_node)).run(5) == 105

    # 2. Same-module @node redefinition keeps first & second distinct
    temp_mod = types.ModuleType("_streamlet_redef_test_mod")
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
            "second = dup\n",
            temp_mod.__dict__,
        )
        first = temp_mod.first
        second = temp_mod.second
        assert copy.deepcopy(first).run(5) == 6
        assert copy.deepcopy(second).run(5) == 105
        assert loads(dumps(first)).run(5) == 6
        assert loads(dumps(second)).run(5) == 105
    finally:
        sys.modules.pop(temp_mod.__name__, None)

    # 3. exec(__main__) and deleted module attribute survive deepcopy & cloudpickle
    ns: dict[str, object] = {"__name__": "__main__", "node": node}
    exec("@node\ndef repl_fn(x: int) -> int:\n    return x + 1\n", ns)
    repl_node = ns["repl_fn"]
    assert copy.deepcopy(repl_node).run(4) == 5  # type: ignore[attr-defined]
    assert loads(dumps(repl_node)).run(4) == 5

    def temp_fn(x: int) -> int:
        return x * 3

    temp_fn.__module__ = "tests._worker_fixtures"
    temp_fn.__qualname__ = "deleted_symbol_not_present"
    deleted_node = node(temp_fn)
    del temp_fn
    assert copy.deepcopy(deleted_node).run(4) == 12
    assert loads(dumps(deleted_node)).run(4) == 12


def test_numeric_and_tag_validators() -> None:
    assert validate_positive_int("x", 3) == 3
    for bad in (True, "3", 1.5):
        with pytest.raises(TypeError):
            validate_positive_int("x", bad)
    with pytest.raises(ValueError):
        validate_positive_int("x", 0)

    assert validate_non_negative_finite("x", 0) == 0.0
    assert validate_positive_finite("x", 1.5) == 1.5
    for bad in (False, "1"):
        with pytest.raises(TypeError):
            validate_positive_finite("x", bad)
    for bad_f in (float("inf"), float("nan"), 10**400):
        with pytest.raises(ValueError):
            validate_positive_finite("x", bad_f)
    with pytest.raises(ValueError):
        validate_non_negative_finite("x", -0.1)
    with pytest.raises(ValueError):
        validate_positive_finite("x", 0.0)

    assert normalize_tags(None) == frozenset()
    assert normalize_tags("gpu") == frozenset({"gpu"})
    assert normalize_tags(["a", "b"]) == frozenset({"a", "b"})
    with pytest.raises(ValueError):
        normalize_tags("   ")
    with pytest.raises(ValueError):
        normalize_tags(["ok", ""])
    with pytest.raises(TypeError):
        normalize_tags(b"gpu")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        normalize_tags([123])  # type: ignore[list-item]


def test_retry_policy_validation_should_retry_and_delay() -> None:
    p = RetryPolicy(
        max_attempts=3, backoff_s=0.1, backoff_factor=2.0, max_backoff_s=0.5, jitter=0.2
    )
    assert p.should_retry(ValueError("x")) is True
    assert p.should_retry(WiringError("w")) is False
    assert p.should_retry(InputValidationError("i")) is False
    assert p.should_retry(OutputValidationError("o")) is False
    assert p.should_retry(RoutingError("rt")) is False
    assert p.should_retry(KeyboardInterrupt()) is False

    class NonRetryErr(Exception):
        retryable = False

    class NonRetryGroup(ExcGroup):
        retryable = False

    assert p.should_retry(NonRetryErr("x")) is False

    # ExceptionGroup with non-retryable outer, middle, or leaf nodes must not retry
    assert p.should_retry(ExcGroup("eg", [OutputValidationError("o")])) is False
    assert (
        p.should_retry(ExcGroup("eg", [ValueError("ok"), OutputValidationError("o")]))
        is False
    )
    assert p.should_retry(ExcGroup("eg", [NonRetryErr("no")])) is False
    assert (
        p.should_retry(ExcGroup("eg", [ValueError("ok"), NonRetryErr("no")])) is False
    )
    assert p.should_retry(NonRetryGroup("ng", [ValueError("v")])) is False
    assert (
        p.should_retry(ExcGroup("outer", [NonRetryGroup("mid", [ValueError("v")])]))
        is False
    )
    assert p.should_retry(ExcGroup("eg", [ValueError("ok")])) is True

    # Narrow retry_on matches ExceptionGroup when all leaves match retry_on
    p_out = RetryPolicy(retry_on=(OutputValidationError,))
    assert p_out.should_retry(OutputValidationError("o")) is True
    assert p_out.should_retry(StreamletError("s")) is False
    assert p_out.should_retry(ExcGroup("eg", [OutputValidationError("o")])) is True

    p_route = RetryPolicy(retry_on=(RoutingError,))
    assert p_route.should_retry(RoutingError("r")) is True
    assert p_route.should_retry(StreamletError("s")) is False
    assert (
        RetryPolicy(retry_on=(StreamletError,)).should_retry(RoutingError("r")) is False
    )

    p_val = RetryPolicy(retry_on=(ValueError,))
    assert (
        p_val.should_retry(ExcGroup("eg", [ValueError("v1"), ValueError("v2")])) is True
    )
    assert (
        p_val.should_retry(ExcGroup("eg", [ValueError("v1"), TypeError("t")])) is False
    )

    assert 0.0 <= p.compute_delay(1) <= 0.5
    assert 0.0 <= p.compute_delay(10000) <= 0.5
    assert RetryPolicy(backoff_s=0.0).compute_delay(1) == 0.0
    assert (
        RetryPolicy(
            backoff_s=1.0, backoff_factor=1e300, max_backoff_s=5.0
        ).compute_delay(5)
        == 5.0
    )

    with pytest.raises(ValueError):
        RetryPolicy(backoff_factor=0.5)
    with pytest.raises(ValueError):
        RetryPolicy(jitter=1.5)
    with pytest.raises(ValueError):
        RetryPolicy(retry_on=())
    with pytest.raises(ValueError):
        RetryPolicy(retry_on=(KeyboardInterrupt,))  # type: ignore[arg-type]


def test_ir_construction_errors_and_helpers() -> None:
    assert repr(Error) == "Error"
    assert pickle.loads(pickle.dumps(Error)) is Error

    with pytest.raises(WiringError):
        NodeSpec(id=" ", name="a", fn=lambda: 1, is_async=False)
    with pytest.raises(WiringError):
        NodeSpec(id="a", name=" ", fn=lambda: 1, is_async=False)
    spec = NodeSpec(id="a", name="a", fn=lambda x: x, is_async=False, tags=["t1"])  # type: ignore[arg-type]
    assert spec.tags == frozenset({"t1"})
    ne = NodeExpr(spec)
    assert extract_subflow_expr(ne) is ne
    assert extract_subflow_expr(123) is None

    with pytest.raises(WiringError):
        Seq(steps=())
    with pytest.raises(WiringError):
        flatten_seq()
    with pytest.raises(WiringError):
        Par(branches=())
    with pytest.raises(WiringError):
        Route(branches=(), default=None)
    with pytest.raises(WiringError):
        Catch(primary=ne, handlers=(), default=None)
    with pytest.raises(WiringError):
        Catch(primary=ne, handlers=(((BaseException,), ne),))  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        Loop(body=ne, max_steps=0)
    with pytest.raises(WiringError):
        Loop(body=ne, max_steps=2, until=123)  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        Named(alias=" ", expr=ne)
    with pytest.raises(WiringError):
        ExtExpr(kind=" ", name="x")
    with pytest.raises(WiringError):
        ExtExpr(kind="k", name=" ")
    with pytest.raises(WiringError):
        ExtExpr(kind="k", name="n", pipe_out="bad")  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        ExtExpr(kind="k", name="n", child_pipe="bad")  # type: ignore[arg-type]
    with pytest.raises(WiringError):
        OutputRef(Seq((ne, ne)))


def test_step_path_bijection_and_validation() -> None:
    assert format_step_path(()) == "/"
    assert parse_step_path("/") == ()

    seg = node_segment("my step/v1 100%")
    rendered = format_step_path(("s0", seg))
    assert rendered == "/s0/@my%20step%2Fv1%20100%25"
    assert "%2520" not in rendered and "%252F" not in rendered
    assert parse_step_path(rendered) == ("s0", seg)

    with pytest.raises(WiringError):
        format_step_path(("bad/seg",))
    with pytest.raises(WiringError):
        parse_step_path("no-leading-slash")
    with pytest.raises(WiringError):
        parse_step_path("/a//b")
    assert to_static_path(("s0", "m12", "i3", "@x")) == ("s0", "m*", "i*", "@x")


def test_topology_digest_and_walk_all_ast_nodes() -> None:
    @node(id="same", name="n1")
    def f1(x: int) -> int:
        return x

    @node(id="same", name="n2")
    def f2(x: int) -> int:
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

    full_expr = Seq(
        (
            Named("n", Bind(s_a.expr, args=(1,), kwargs={"k": Error})),
            Par((s_a.expr, s_b.expr)),
            Map(body=s_a.expr, concurrency=2),
            Route(branches=((1, s_a.expr),), default=s_b.expr),
            Catch(
                primary=s_a.expr,
                handlers=(((ValueError,), s_b.expr),),
                default=s_a.expr,
            ),
            Safe(s_a.expr),
            Loop(body=s_a.expr, max_steps=2),
            ExtExpr("k", "e", children=(s_a.expr,)),
        )
    )
    assert len(list(walk_expr(full_expr))) >= 15
    assert len(list(iter_children_with_segments(full_expr))) == 8
    alt_expr = Seq((*full_expr.steps[:-1], ExtExpr("k", "other", children=(s_a.expr,))))
    assert topology_digest(full_expr) != topology_digest(alt_expr)


def test_compiler_arity_bind_scoping_loop_repeat_and_tags_property() -> None:
    @node
    def need_kw(x: int, *, flag: bool) -> int:
        return x if flag else -x

    @node
    def two_pos(a: int, b: int) -> int:
        return a + b

    @node
    def zero_arg() -> int:
        return 1

    @node(void=True)
    def void_step(x: int) -> None:
        return None

    @node(tags={"cpu", "io"})
    def one_arg(x: int) -> int:
        return x

    @node
    def accept_tuple(t: tuple[int, int]) -> int:
        return t[0] + t[1]

    @node
    def three_args(a: int, b: int, c: int) -> int:
        return a + b + c

    # Derived CompiledFlow.tags property
    compiled_tagged = (one_arg >> zero_arg).compile()
    assert compiled_tagged.tags == frozenset({"cpu", "io"})
    assert isinstance(compiled_tagged.node_specs, FrozenMap)
    assert isinstance(compiled_tagged.pipe_modes, FrozenMap)

    # Kw-only missing
    with pytest.raises(WiringError, match="kwonly"):
        (one_arg >> need_kw).compile()
    # Positional blocked after keyword-bound parameter
    with pytest.raises(WiringError, match="blocked by kwarg"):
        (one_arg >> two_pos(a=1)).compile()
    # Invalid bind arg
    with pytest.raises(WiringError, match="Invalid binding"):
        one_arg(unknown_kw=1).compile()
    # Duplicate kw in nested bind
    with pytest.raises(WiringError, match="Duplicate keyword"):
        two_pos(a=1)(a=2).compile()
    # Void followed by required positional
    with pytest.raises(WiringError, match="empty pipe"):
        (void_step >> one_arg).compile()
    # Void followed by Map or Route
    with pytest.raises(WiringError, match="Map requires"):
        (void_step >> [one_arg, ...]).compile()
    with pytest.raises(WiringError, match="Route requires"):
        (void_step >> {1: one_arg}).compile()
    # Bind onto Map / Route / Catch / Ext
    with pytest.raises(WiringError, match="Bind cannot bind"):
        compile_flow(Bind(Map(one_arg.expr), args=(1,)))
    with pytest.raises(WiringError, match="Bind cannot bind"):
        (one_arg | zero_arg)(10).compile()
    with pytest.raises(WiringError, match="Bind cannot bind"):
        (one_arg >> (one_arg | zero_arg)(10)).compile()
    # Par arity mismatch vs single tuple vs discard
    with pytest.raises(WiringError, match="rejects Par"):
        ([one_arg, one_arg] >> three_args).compile()
    c_par = ([one_arg, one_arg] >> accept_tuple).compile()
    assert PipeMode.SINGLE in c_par.pipe_modes.values()
    c_disc = (one_arg >> zero_arg).compile()
    assert PipeMode.DISCARD in c_disc.pipe_modes.values()
    # Single piped value into 2-arg node
    with pytest.raises(WiringError, match="single pipe"):
        (one_arg >> two_pos).compile()
    # Error sentinel outside Catch
    with pytest.raises(WiringError, match="Error sentinel"):
        one_arg(Error).compile()
    # .out outside workflow / ambiguous / out of scope
    with pytest.raises(WiringError, match="outside this workflow"):
        two_pos(b=one_arg.out).compile()
    with pytest.raises(WiringError, match="Ambiguous .out"):
        (one_arg >> one_arg >> two_pos(b=one_arg.out)).compile()
    with pytest.raises(WiringError, match="outside current lexical scope"):
        (safe(one_arg) >> two_pos(b=one_arg.out)).compile()

    # Loop repeat entry re-check covers Bind, Par, Catch, Safe, Named, Ext, Map, Route
    assert loop(two_pos(b=1), max_steps=2).compile().loop_repeat_modes
    assert loop([one_arg, one_arg] >> accept_tuple, max_steps=2).compile()
    assert loop((one_arg | {ValueError: one_arg, ...: one_arg}), max_steps=2).compile()
    assert loop(safe(one_arg) >> zero_arg, max_steps=2).compile()
    assert loop(ext("k", "e", children=[one_arg]), max_steps=2).compile()
    assert loop(
        ext("k", "e", children=[zero_arg], child_pipe="empty"), max_steps=2
    ).compile()

    @node(void=True)
    def void_zero() -> None:
        return None

    with pytest.raises(WiringError, match="Map requires"):
        loop([one_arg, ...] >> void_step, max_steps=2).compile()
    with pytest.raises(WiringError, match="Route requires"):
        compile_flow(Loop(Route(branches=((1, void_zero.expr),)), max_steps=2))
    assert compile_flow(Loop(Named("alias", one_arg.expr), max_steps=2))

    # Duplicate distinct NodeSpec colliding on spec.id
    @node(id="same.id", name="a")
    def d1(x: int) -> int:
        return x

    @node(id="same.id", name="b")
    def d2(x: int) -> int:
        return x

    assert (d1 >> d1).compile()
    with pytest.raises(WiringError, match="pass explicit id= to @node"):
        (d1 >> d2).compile()

    # ExtExpr child_pipe modes
    c_ext = ext("k", "e", children=[zero_arg], child_pipe="empty").compile()
    assert "k" in c_ext.ext_kinds


def test_topology_digest_tree_structure_and_comma_injection() -> None:
    @node(id="a", name="a")
    def na(x: int) -> int:
        return x

    @node(id="b", name="b")
    def nb(x: int) -> int:
        return x

    @node(id="a,b", name="c")
    def n_ab_c(x: int) -> int:
        return x

    @node(id="a", name="b,c")
    def n_a_bc(x: int) -> int:
        return x

    assert topology_digest(par(par(na), nb).expr) != topology_digest(
        par(par(na, nb)).expr
    )
    assert topology_digest(
        Bind(Bind(na.expr, args=(1,)), args=(2,))
    ) != topology_digest(Bind(na.expr, args=(1, 2)))
    assert topology_digest(n_ab_c.expr) != topology_digest(n_a_bc.expr)
    assert topology_digest(ExtExpr(kind="a,b", name="c")) != topology_digest(
        ExtExpr(kind="a", name="b,c")
    )


def test_ir_list_inputs_normalized_to_immutable_tuples() -> None:
    spec = NodeSpec(id="t.x", name="x", fn=lambda v: v, is_async=False)
    ne = NodeExpr(spec)
    par_list = [ne, ne]
    p = Par(branches=par_list)  # type: ignore[arg-type]
    par_list.clear()
    assert isinstance(p.branches, tuple) and len(p.branches) == 2
    assert isinstance(hash(p), int)

    route_list = [[1, ne], [2, ne]]
    r = Route(branches=route_list)  # type: ignore[arg-type]
    route_list.clear()
    assert isinstance(r.branches, tuple) and r.branches == ((1, ne), (2, ne))
    assert isinstance(hash(r), int)

    ext_list = [ne]
    e = ExtExpr(kind="k", name="n", children=ext_list)  # type: ignore[arg-type]
    ext_list.clear()
    assert isinstance(e.children, tuple) and len(e.children) == 1
    assert isinstance(hash(e), int)

    arg_list = [1, 2]
    b = Bind(ne, args=arg_list)  # type: ignore[arg-type]
    arg_list.append(99)
    assert isinstance(b.args, tuple) and b.args == (1, 2)
    assert isinstance(hash(b), int)


@pytest.mark.parametrize("builtin_fn", [int, str, range, dict, getattr, next])
def test_uninspectable_builtins_raise_wiring_error(builtin_fn: object) -> None:
    with pytest.raises(WiringError) as dec_exc:
        node(builtin_fn)  # type: ignore[call-overload]
    assert dec_exc.value.node_name == builtin_fn.__name__  # type: ignore[attr-defined]

    spec = NodeSpec(
        id=f"b.{builtin_fn.__name__}",  # type: ignore[attr-defined]
        name=builtin_fn.__name__,  # type: ignore[attr-defined]
        fn=builtin_fn,  # type: ignore[arg-type]
        is_async=False,
    )
    with pytest.raises(WiringError) as comp_exc:
        compile_flow(NodeExpr(spec))
    assert comp_exc.value.node_name == spec.name


def test_catch_rejects_passthrough_and_retry_policy_hard_non_retryable() -> None:
    spec = NodeSpec(id="c.a", name="a", fn=lambda x: x, is_async=False)
    ne = NodeExpr(spec)

    class SubWiringError(WiringError):
        pass

    for bad_exc in (WiringError, FlowTimeoutError, SubWiringError):
        with pytest.raises(WiringError, match="passthrough"):
            Catch(primary=ne, handlers=(((bad_exc,), ne),))
        with pytest.raises(WiringError, match="passthrough"):
            Catch(primary=ne, handlers=(((ValueError, bad_exc), ne),))

    # RoutingError and InputValidationError are allowed in Catch
    assert Catch(primary=ne, handlers=(((RoutingError,), ne),))
    assert Catch(primary=ne, handlers=(((InputValidationError,), ne),))

    # RetryExhaustedError is hard non-retryable even when listed in retry_on
    p_all = RetryPolicy(retry_on=(RetryExhaustedError, Exception))
    assert p_all.should_retry(RetryExhaustedError("exhausted")) is False

    # ExceptionGroup containing any hard non-retryable leaf is never retried
    for hard_err in (
        WiringError("w"),
        InputValidationError("i"),
        FlowTimeoutError("ft"),
        RetryExhaustedError("r"),
        SyncAwaitableError("s"),
    ):
        eg = ExcGroup("eg", [ValueError("ok"), hard_err])
        assert p_all.should_retry(eg) is False


def test_maybe_empty_pipe_propagation_matrix() -> None:
    @node
    def pick(k: str) -> str:
        return k

    @node(void=True)
    def void_branch() -> None:
        return None

    @node
    def real_branch() -> str:
        return "real"

    @node
    def fail_or_real(ok: bool = True) -> str:
        if not ok:
            raise ValueError("fail")
        return "real"

    @node
    def required_consumer(val: str) -> str:
        return val

    @node
    def optional_consumer(val: str = "DEF") -> str:
        return val

    @node
    def zero_consumer() -> str:
        return "ZERO"

    @node
    def varargs_consumer(*vals: str) -> tuple[str, ...]:
        return vals

    @node(void=True)
    def void_fallback(ok: bool = True) -> None:
        del ok
        return None

    mixed_route = pick >> {"v": void_branch, "r": real_branch}
    mixed_catch = fail_or_real | void_fallback

    for mixed in (mixed_route, mixed_catch):
        with pytest.raises(WiringError, match="may be empty"):
            (mixed >> required_consumer).compile()
        with pytest.raises(WiringError, match="Map requires"):
            (mixed >> [optional_consumer, ...]).compile()
        with pytest.raises(WiringError, match="Route requires"):
            (mixed >> {"real": zero_consumer}).compile()

        c_opt = (mixed >> optional_consumer).compile()
        assert PipeMode.SINGLE in c_opt.pipe_modes.values()
        c_zero = (mixed >> zero_consumer).compile()
        assert PipeMode.DISCARD in c_zero.pipe_modes.values()
        c_var = (mixed >> varargs_consumer).compile()
        assert PipeMode.SINGLE in c_var.pipe_modes.values()

    rt = Runtime()
    assert rt.run(mixed_route >> optional_consumer, "v") == "DEF"
    assert rt.run(mixed_route >> optional_consumer, "r") == "real"
    assert rt.run(mixed_route >> zero_consumer, "v") == "ZERO"
    assert rt.run(mixed_route >> zero_consumer, "r") == "ZERO"
    assert rt.run(mixed_route >> varargs_consumer, "v") == ()
    assert rt.run(mixed_route >> varargs_consumer, "r") == ("real",)
    assert rt.run(mixed_catch >> optional_consumer, False) == "DEF"
    assert rt.run(mixed_catch >> optional_consumer, True) == "real"

    # Loop repeat entry rejects maybe_empty into required-arg, Map, or Route
    with pytest.raises(WiringError, match="may be empty"):
        loop(mixed_route, max_steps=2).compile()
    with pytest.raises(WiringError, match="Map requires"):
        compile_flow(
            Loop(
                Seq(
                    (
                        Map(optional_consumer.expr),
                        Catch(real_branch.expr, default=void_branch.expr),
                    )
                ),
                max_steps=2,
            )
        )
    with pytest.raises(WiringError, match="Route requires"):
        compile_flow(
            Loop(
                Route(branches=((1, void_branch.expr), (2, real_branch.expr))),
                max_steps=2,
            )
        )

    # Loop with optional-arg entry accepts maybe_empty body
    @node
    def opt_pick(k: str = "r") -> str:
        return k

    opt_loop = loop(opt_pick >> {"v": void_branch, "r": real_branch}, max_steps=2)
    assert rt.run(opt_loop, "v") == "real"


def test_lexical_out_scoping_reuse_and_ambiguity() -> None:
    @node
    def add_one(x: int) -> int:
        return x + 1

    @node
    def join_ref(x: int, ref: int) -> int:
        return x * 10 + ref

    @node
    def choose(k: str) -> str:
        return k

    @node
    def fail_then(x: int) -> int:
        raise ValueError(str(x))

    sub = add_one >> join_ref(ref=add_one.out)
    rt = Runtime()

    # 1. Disjoint Route branches
    route_flow = choose >> {"x": sub(1), "y": sub(2)}
    assert rt.run(route_flow, "x") == 22
    assert rt.run(route_flow, "y") == 33

    # 2. Independent Par branches
    assert rt.run(par(sub, sub), 3) == (44, 44)

    # 3. Catch primary + reused node in fallback, or sub in fallback
    assert rt.run(sub | add_one, 4) == 55
    assert rt.run(fail_then | sub, 4) == 55

    # 4. Sequential Named subflows
    s1 = named("first", sub)
    s2 = named("second", sub)
    assert rt.run(s1 >> s2, 1) == 253

    # 5. True same-scope ambiguity is still rejected
    with pytest.raises(WiringError, match="Ambiguous .out"):
        (sub >> sub).compile()
    with pytest.raises(WiringError, match="Ambiguous .out"):
        (par(add_one, add_one) >> join_ref(ref=add_one.out)).compile()


def test_positional_only_with_var_kwargs_bind() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def posonly_kw(x: int, /, **kw: int) -> tuple[int, dict[str, int]]:
        return x, kw

    @node
    def posonly_pair_kw(
        x: int, y: int, /, **kw: int
    ) -> tuple[int, int, dict[str, int]]:
        return x, y, kw

    @node
    def posonly_no_kw(x: int, /) -> int:
        return x

    rt = Runtime()
    assert rt.run(inc >> posonly_kw(x=99), 1) == (2, {"x": 99})
    assert rt.run(par(inc, inc) >> posonly_pair_kw(x=99), 1) == (2, 2, {"x": 99})

    with pytest.raises(WiringError, match="Invalid binding"):
        (inc >> posonly_no_kw(x=99)).compile()


def test_importable_node_cloudpickle_roundtrip_equality_and_hash() -> None:
    compiled = wf.build_ref_flow().compile()
    restored = loads(dumps(compiled))
    assert restored == compiled
    assert hash(restored) == hash(compiled)
    assert restored.node_specs[wf.double_value.id].fn is wf.double_value.fn

    restored_node = loads(dumps(wf.double_value))
    assert restored_node == wf.double_value
    assert hash(restored_node) == hash(wf.double_value)
    assert restored_node.spec.fn is wf.double_value.fn


def test_all_ir_flow_node_and_compiled_flow_hashable_with_unhashable_fields() -> None:
    class UnhashableBox:
        __hash__ = None  # type: ignore[assignment]

        def __init__(self, v: int) -> None:
            self.v = v

        def __eq__(self, other: object) -> bool:
            return isinstance(other, UnhashableBox) and self.v == other.v

    box = UnhashableBox(1)

    @node(meta={"box": box})
    def meta_node(x: int) -> int:
        return x + 1

    ext_flow = ext("k", "e", config={"box": box})
    route_expr = Route(branches=(([1, 2], meta_node.expr),), default=ext_flow.expr)
    route_expr_2 = Route(branches=(([1, 2], meta_node.expr),), default=ext_flow.expr)
    assert route_expr == route_expr_2
    assert hash(route_expr) == hash(route_expr_2)

    from streamlet import Flow

    as_flow = Flow(meta_node.expr)
    assert meta_node == as_flow
    assert hash(meta_node) == hash(as_flow)

    composed = meta_node >> ext_flow
    compiled = composed.compile()
    assert isinstance(hash(meta_node), int)
    assert isinstance(hash(ext_flow), int)
    assert isinstance(hash(composed), int)
    assert isinstance(hash(compiled), int)
    assert {composed, meta_node, compiled} == {composed, meta_node, compiled}


def test_freeze_mapping_depth_two_and_boundary_guards() -> None:
    # A-12: depth >= 2 mutable mapping inside FrozenMap is recursively frozen
    already_frozen = FrozenMap({"a": FrozenMap({"b": FrozenMap({"c": 1})})})
    assert freeze_mapping(already_frozen) is already_frozen

    nested_mutable = FrozenMap({"a": FrozenMap({"b": {"c": 1}, "items": [1, 2]})})
    frozen = freeze_mapping(nested_mutable)
    assert frozen is not nested_mutable
    assert isinstance(frozen["a"]["b"], FrozenMap)
    assert frozen["a"]["b"]["c"] == 1
    assert isinstance(frozen["a"]["items"], list)

    # A-17: Route rejects NaN key
    spec = NodeSpec(id="nan.n", name="n", fn=lambda x: x, is_async=False)
    ne = NodeExpr(spec)
    with pytest.raises(WiringError, match="NaN"):
        Route(branches=((float("nan"), ne),))

    # A-17: to_static_path only normalizes ASCII digits
    assert to_static_path(("m²", "i٣", "c0#²", "c²#1", "m12", "i3", "c0#2")) == (
        "m²",
        "i٣",
        "c0#²",
        "c²#1",
        "m*",
        "i*",
        "c0",
    )

    # A-17: _digest_route uses module-qualified type names
    class KeyType:
        def __repr__(self) -> str:
            return "K"

    KeyA = type("KeyType", (KeyType,), {"__module__": "mod_a"})
    KeyB = type("KeyType", (KeyType,), {"__module__": "mod_b"})
    assert topology_digest(Route(branches=((KeyA(), ne),))) != topology_digest(
        Route(branches=((KeyB(), ne),))
    )

    # A-18: OutputRef rejects void NodeExpr and pipe_out='empty' ExtExpr + alias hint
    @node(void=True)
    def void_n() -> None:
        return None

    with pytest.raises(WiringError, match="void node"):
        _ = void_n.out
    with pytest.raises(WiringError, match="pipe_out='empty'"):
        _ = ext("k", "e", pipe_out="empty").out
    with pytest.raises(WiringError, match=r"wrap with named\('alias', flow\)"):
        OutputRef(Seq((ne, ne)))

    # A-16: PASSTHROUGH_ERRORS, path/site helpers, cycle-safe flatten_exception_group
    from streamlet import ir

    assert "PASSTHROUGH_ERRORS" in ir.__all__
    assert ir.ext_child_segment(2) == "c2"
    assert ir.ext_child_segment(2, 3) == "c2#3"
    assert ir.bind_arg_site(("s0",), 2, 1) == ("s0", "$bind", "$bind", "$arg[1]")
    assert ir.bind_kw_site(("s0",), 1, "k") == ("s0", "$bind", "$kw[k]")

    class CyclicGroup(Exception):
        def __init__(self) -> None:
            super().__init__("cyclic")
            self.exceptions: tuple[BaseException, ...] = ()

    g1 = CyclicGroup()
    g2 = CyclicGroup()
    leaf = ValueError("leaf")
    g1.exceptions = (g2, leaf)
    g2.exceptions = (g1,)
    assert ir.flatten_exception_group(g1) == [leaf]


def test_par_strict_unpacking_preserves_optional_defaults() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def dbl(x: int) -> int:
        return x * 2

    @node
    def sqr(x: int) -> int:
        return x * x

    @node
    def summarize(pair: tuple[int, ...], title: str = "default") -> tuple[Any, str]:
        return pair, title

    @node
    def merge(a: int, b: int, tag: str = "ok") -> tuple[int, int, str]:
        return a, b, tag

    @node
    def collect(*items: int) -> tuple[int, ...]:
        return items

    @node
    def first_and_rest(first: Any, *rest: Any) -> tuple[Any, tuple[Any, ...]]:
        return first, rest

    @node
    def zero_arg() -> str:
        return "discarded"

    rt = Runtime()

    # Optional positional default is NOT borrowed by 2-way or 3-way Par
    c_sum2 = (par(inc, dbl) >> summarize).compile()
    assert PipeMode.SINGLE in c_sum2.pipe_modes.values()
    assert rt.run(par(inc, dbl) >> summarize, 3) == ((4, 6), "default")
    assert rt.run(par(inc, dbl, sqr) >> summarize, 3) == ((4, 6, 9), "default")

    # Exact required arity unpacks while preserving trailing optional default
    c_merge2 = (par(inc, dbl) >> merge).compile()
    assert PipeMode.UNPACK_PAR in c_merge2.pipe_modes.values()
    assert rt.run(par(inc, dbl) >> merge, 3) == (4, 6, "ok")

    # 3-way Par into merge(a, b, tag="ok") must NOT borrow optional tag -> WiringError
    with pytest.raises(WiringError, match=r"rejects Par\(3\)"):
        (par(inc, dbl, sqr) >> merge).compile()

    # Pure *args (no free named positional params + *args) unpacks any Par arity
    c_collect = (par(inc, dbl) >> collect).compile()
    assert PipeMode.UNPACK_PAR in c_collect.pipe_modes.values()
    assert rt.run(par(inc) >> collect, 3) == (4,)
    assert rt.run(par(inc, dbl) >> collect, 3) == (4, 6)
    assert rt.run(par(inc, dbl, sqr) >> collect, 3) == (4, 6, 9)

    # Optional named positional params + *args MUST NOT unpack (preserves defaults)
    @node
    def opt_varargs(
        pair: Any = None, title: str = "default", *rest: Any
    ) -> tuple[Any, str, tuple[Any, ...]]:
        return pair, title, rest

    @node
    def opt_one_varargs(x: Any = 1, *rest: Any) -> tuple[Any, tuple[Any, ...]]:
        return x, rest

    @node
    def prebound_opt_varargs(
        prefix: str, pair: Any = None, title: str = "default", *rest: Any
    ) -> tuple[str, Any, str, tuple[Any, ...]]:
        return prefix, pair, title, rest

    c_opt_var = (par(inc, dbl) >> opt_varargs).compile()
    assert PipeMode.SINGLE in c_opt_var.pipe_modes.values()
    assert rt.run(par(inc, dbl) >> opt_varargs, 3) == ((4, 6), "default", ())

    c_opt_one = (par(inc, dbl) >> opt_one_varargs).compile()
    assert PipeMode.SINGLE in c_opt_one.pipe_modes.values()
    assert rt.run(par(inc, dbl) >> opt_one_varargs, 3) == ((4, 6), ())

    c_prebound = (par(inc, dbl) >> prebound_opt_varargs("hdr")).compile()
    assert PipeMode.SINGLE in c_prebound.pipe_modes.values()
    assert rt.run(par(inc, dbl) >> prebound_opt_varargs("hdr"), 3) == (
        "hdr",
        (4, 6),
        "default",
        (),
    )

    # Ambiguous (a, *rest) with 2-way Par receives tuple as single arg
    c_rest = (par(inc, dbl) >> first_and_rest).compile()
    assert PipeMode.SINGLE in c_rest.pipe_modes.values()
    assert rt.run(par(inc, dbl) >> first_and_rest, 3) == ((4, 6), ())

    # Zero-arg downstream still discards Par output
    c_zero = (par(inc, dbl) >> zero_arg).compile()
    assert PipeMode.DISCARD in c_zero.pipe_modes.values()
    assert rt.run(par(inc, dbl) >> zero_arg, 3) == "discarded"


def test_route_key_ssot_empty_out_invariants_and_nodespec_guards() -> None:
    from streamlet import route
    from streamlet.ir import _importable_node_ref, _resolve_node_fn, route_key_equals

    # 1. Route key equality SSOT: bool vs int at top level and nested tuples
    assert route_key_equals(True, 1) is False
    assert route_key_equals(False, 0) is False
    assert route_key_equals(True, True) is True
    assert route_key_equals(1, 1.0) is True
    assert route_key_equals((True, "a"), (1, "a")) is False
    assert route_key_equals(((False,), "x"), ((0,), "x")) is False
    assert route_key_equals((True, ("b", 0)), (True, ("b", 0))) is True
    assert route_key_equals((True, ("b", 0)), (True, ("b", False))) is False

    @node
    def leaf(x: int = 1) -> int:
        return x

    r_true = route({True: leaf})
    r_one = route({1: leaf})
    assert r_true != r_one
    assert r_true.expr != r_one.expr
    assert (r_true.expr == "not-a-route") is False

    r_tup_true = route({(True, "a"): leaf})
    r_tup_one = route({(1, "a"): leaf})
    assert r_tup_true != r_tup_one
    assert r_tup_true == route({(True, "a"): leaf})
    assert hash(r_tup_true) == hash(route({(True, "a"): leaf}))

    # 2. Empty-output .out rejected through Bind/Named at AST creation AND in compiler
    @node(void=True)
    def void_fn(x: int = 0) -> None:
        del x

    @node
    def step_a(x: int = 1) -> int:
        return x + 1

    @node
    def consumer(x: Any = None) -> Any:
        return x

    with pytest.raises(WiringError, match="void node"):
        _ = void_fn(1).out
    with pytest.raises(WiringError, match="void node"):
        _ = named("nv", void_fn).out
    with pytest.raises(WiringError, match="void node"):
        _ = named("nv_bind", void_fn(1)).out
    with pytest.raises(WiringError, match="void node"):
        _ = named("outer", named("inner", void_fn(1))).out
    with pytest.raises(WiringError, match="pipe_out='empty'"):
        _ = named("ne", ext("k", "e", pipe_out="empty")).out

    # Composite empty-output expressions (Seq/Route/Loop ending in void) cannot be
    # referenced via .out after compilation
    empty_seq = named("empty_seq", step_a >> void_fn)
    with pytest.raises(WiringError, match="outside current lexical scope"):
        (empty_seq >> consumer(x=empty_seq.out)).compile()

    empty_route = named("empty_route", step_a >> {1: void_fn, 2: void_fn})
    with pytest.raises(WiringError, match="outside current lexical scope"):
        (empty_route >> consumer(x=empty_route.out)).compile()

    empty_loop = named("empty_loop", loop(void_fn, max_steps=2))
    with pytest.raises(WiringError, match="outside current lexical scope"):
        (empty_loop >> consumer(x=empty_loop.out)).compile()

    bound_empty_seq = (step_a >> void_fn)(1)
    with pytest.raises(WiringError, match="outside current lexical scope"):
        (bound_empty_seq >> consumer(x=bound_empty_seq.out)).compile()

    # Non-void inner node inside a Bind(Seq((step_a, void_fn))) remains visible
    assert Runtime().run(bound_empty_seq >> consumer(x=step_a.out)) == 2

    # 3. NodeSpec callable invariant, _resolve_node_fn guard, and _importable_node_ref
    with pytest.raises(WiringError, match="must be callable") as ns_exc:
        NodeSpec(id="bad.fn", name="bad_node", fn=None, is_async=False)  # type: ignore[arg-type]
    assert ns_exc.value.node_name == "bad_node"

    bad_mod = types.ModuleType("_streamlet_broken_ref_mod")
    bad_mod.__spec__ = types.SimpleNamespace(name=bad_mod.__name__)  # type: ignore[assignment]

    class _ExplodingHolder:
        @property
        def spec(self) -> Any:
            raise RuntimeError("descriptor boom")

    bad_mod.exploding = _ExplodingHolder()  # type: ignore[attr-defined]
    bad_mod.not_a_node = types.SimpleNamespace(spec=types.SimpleNamespace(fn=123))  # type: ignore[attr-defined]
    sys.modules[bad_mod.__name__] = bad_mod
    try:
        with pytest.raises(AttributeError, match=r"callable \.spec\.fn"):
            _resolve_node_fn(bad_mod.__name__, "not_a_node")

        def probe_fn(x: int) -> int:
            return x + 5

        probe_fn.__module__ = bad_mod.__name__
        probe_fn.__qualname__ = "exploding"
        assert _importable_node_ref(probe_fn) is None
        probe_node = node(probe_fn)
        assert loads(dumps(probe_node)).run(7) == 12
    finally:
        sys.modules.pop(bad_mod.__name__, None)


def test_route_catch_par_merging_and_loop_edge_branches() -> None:
    @node
    def pick(k: str) -> str:
        return k

    @node
    def inc(x: int = 1) -> int:
        return x + 1

    @node
    def dbl(x: int = 1) -> int:
        return x * 2

    @node
    def sqr(x: int = 1) -> int:
        return x * x

    @node
    def merge_two(a: int, b: int) -> int:
        return a * 10 + b

    @node
    def accept_tuple(t: tuple[int, ...]) -> tuple[int, ...]:
        return t

    @node
    def maybe_fail(x: int) -> int:
        if x < 0:
            raise ValueError("neg")
        return x

    rt = Runtime()

    # Route: same-arity Par preserved as UNPACK_PAR; hetero-arity downgrades to SINGLE
    same_par_route = (
        pick >> {"a": par(inc, dbl), "b": par(dbl, inc)} >> merge_two
    ).compile()
    assert PipeMode.UNPACK_PAR in same_par_route.pipe_modes.values()
    assert rt.run(same_par_route, "a") == 22
    assert rt.run(same_par_route, "b") == 22

    hetero_route = pick >> {"a": par(inc, dbl), "b": par(inc, dbl, sqr)}
    with pytest.raises(WiringError, match="single pipe"):
        (hetero_route >> merge_two).compile()
    c_hetero = (hetero_route >> accept_tuple).compile()
    assert PipeMode.SINGLE in c_hetero.pipe_modes.values()
    assert rt.run(c_hetero, "a") == (2, 2)
    assert rt.run(c_hetero, "b") == (2, 2, 1)

    # Catch: same-arity Par preserved; hetero-arity downgrades to SINGLE
    same_par_catch = ((par(maybe_fail, dbl) | par(dbl, inc)) >> merge_two).compile()
    assert PipeMode.UNPACK_PAR in same_par_catch.pipe_modes.values()
    assert rt.run(same_par_catch, 2) == 24
    assert rt.run(same_par_catch, -1) == -20

    hetero_catch = par(maybe_fail, dbl) | par(inc, dbl, sqr)
    with pytest.raises(WiringError, match="single pipe"):
        (hetero_catch >> merge_two).compile()
    assert rt.run(hetero_catch >> accept_tuple, -1) == (0, -2, 1)

    # loop(..., max_steps=1): does not check repeat-entry wiring and runs once
    @node
    def to_str(x: int) -> str:
        return f"v={x}"

    @node
    def require_two(a: int, b: int) -> str:
        return f"{a}+{b}"

    one_step_compiled = loop(require_two, max_steps=1).compile()
    assert not one_step_compiled.loop_repeat_modes
    assert rt.run(one_step_compiled, 2, 3) == "2+3"
    assert rt.run(loop(to_str, max_steps=1), 7) == "v=7"

    # Loop repeat entry with Catch lacking default
    loop_no_default_catch = loop(maybe_fail | {ValueError: dbl}, max_steps=2).compile()
    assert loop_no_default_catch.loop_repeat_modes
    assert rt.run(loop_no_default_catch, -3) == -12


def test_bind_rejects_nested_output_ref_and_error_in_containers() -> None:
    from streamlet import ErrorRecord

    @node
    def step_a(x: int) -> int:
        return x + 1

    @node
    def step_b(x: int) -> int:
        return x * 2

    @node
    def consume(val: Any) -> Any:
        return val

    # Direct top-level OutputRef and Error remain valid
    assert Runtime().run(step_a >> consume(val=step_a.out), 3) == 4
    assert isinstance(
        Runtime().run(
            (step_a >> step_b) | consume(val=Error),
            "bad",
        ),
        ErrorRecord,
    )

    # Nested inside containers -> WiringError
    bad_payloads: list[Any] = [
        [step_a.out, step_b.out],
        (1, step_a.out),
        {"bad": step_a.out},
        {step_a.out: "k"},
        {step_a.out},
        frozenset({step_a.out}),
        FrozenMap({"nested": [step_a.out]}),
        [Error],
        {"err": (Error,)},
        {Error: 1},
        frozenset({Error}),
        FrozenMap({"err": Error}),
    ]
    for payload in bad_payloads:
        with pytest.raises(WiringError, match="not nested inside containers"):
            consume(val=payload)
        with pytest.raises(WiringError, match="not nested inside containers"):
            consume(payload)

    # Self-referential cyclic container without sentinels is safely accepted
    cyclic: list[Any] = []
    cyclic.append(cyclic)
    bound_cyclic = consume(val=cyclic)
    assert bound_cyclic.expr is not None


def test_route_canonical_key_determinism_across_hash_seeds_and_nan_guards() -> None:
    import json
    import os
    import subprocess
    from dataclasses import dataclass
    from decimal import Decimal
    from enum import Enum, Flag, IntEnum

    from streamlet.ir import canonical_route_key, format_route_key

    # 1. Recursive NaN guard: float, complex, Decimal (qNaN & sNaN), nested tuples
    @node
    def leaf(x: int = 1) -> int:
        return x

    nan_keys: list[Any] = [
        float("nan"),
        (1, float("nan")),
        (1, ("deep", (float("nan"),))),
        Decimal("NaN"),
        Decimal("sNaN"),
        (1, Decimal("NaN")),
        complex(float("nan"), 0.0),
        complex(0.0, float("nan")),
        (1, complex(0.0, float("nan"))),
    ]
    for bad_key in nan_keys:
        with pytest.raises(WiringError, match="NaN"):
            Route(branches=((bad_key, leaf.expr),))

    # Valid finite Decimal, complex, inf, empty set/frozenset/tuple/dict/list
    valid_route = Route(
        branches=(
            (Decimal("1.5"), leaf.expr),
            (complex(1.0, 2.0), leaf.expr),
            (float("inf"), leaf.expr),
            (None, leaf.expr),
            (b"\x01\x02", leaf.expr),
            ((), leaf.expr),
            ((1,), leaf.expr),
            ([], leaf.expr),
            (frozenset(), leaf.expr),
            (set(), leaf.expr),
            ({1, 2}, leaf.expr),
            ({"b": 2, "a": 1}, leaf.expr),
        )
    )
    assert topology_digest(valid_route) == topology_digest(valid_route)
    assert "frozenset()" in format_route_key(frozenset())
    assert format_route_key(set()) == "set()"
    assert format_route_key((1,)) == "(1,)"
    assert format_route_key([1, 2]) == "[1, 2]"
    assert format_route_key({"b": 2, "a": 1}) == "{'a': 1, 'b': 2}"
    assert format_route_key(b"\x01") == "b'\\x01'"
    assert format_route_key(None) == "None"

    # Enum, IntEnum, Flag, dataclass, callable, and cycle handling
    class Color(Enum):
        RED = "red"

    class Code(IntEnum):
        OK = 200

    class Perm(Flag):
        R = 1
        W = 2

    @dataclass(frozen=True)
    class TagKey:
        tags: frozenset[str]
        meta: FrozenMap[str, int]

    def sample_fn() -> int:
        return 1

    class Holder:
        def method(self) -> int:
            return 2

    assert canonical_route_key(True) != canonical_route_key(1)
    assert canonical_route_key(Color.RED) != canonical_route_key("red")
    assert canonical_route_key(Code.OK) != canonical_route_key(200)
    assert format_route_key(Color.RED) == "Color.RED"
    assert "Perm." in format_route_key(Perm.R | Perm.W) or "Perm(" in format_route_key(
        Perm.R | Perm.W
    )
    fn_label = format_route_key(sample_fn)
    meth_label = format_route_key(Holder().method)
    cls_label = format_route_key(Holder)
    assert "0x" not in fn_label and "0x" not in meth_label and "0x" not in cls_label
    assert "sample_fn" in fn_label

    dc_key = TagKey(tags=frozenset({"b", "a"}), meta=FrozenMap({"y": 2, "x": 1}))
    assert format_route_key(dc_key) == (
        "TagKey(tags=frozenset({'a', 'b'}), meta=Map({'x': 1, 'y': 2}))"
    )

    # Cyclic container key encodes cleanly without RecursionError
    cyc: list[Any] = []
    cyc.append(cyc)
    assert "<cycle>" in format_route_key(cyc)
    assert canonical_route_key(cyc)[0] == "builtins.list"

    # 2. Cross-process determinism across distinct PYTHONHASHSEED values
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


def test_ir_and_spi_ssot_validation_invariants_and_singletons() -> None:
    import copy
    import math
    import pickle

    from streamlet import ErrorRecord, Flow, Result, spi
    from streamlet.ir import validate_bool

    # 1. Mapping guard across freeze_mapping / FlowContext / ExtExpr / NodeSpec
    for bad_map in ([1, 2], [], 123, "abc"):
        with pytest.raises(TypeError, match="Expected a Mapping"):
            freeze_mapping(bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            ext("k", "n", config=bad_map)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Expected a Mapping"):
            NodeSpec(
                id="m",
                name="m",
                fn=lambda: 1,
                is_async=False,
                meta=bad_map,  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="Expected a Mapping"):
            spi.FlowContext(
                run_id="r",
                name="f",
                node=spi.NodeContext("/@n"),
                metadata=bad_map,  # type: ignore[arg-type]
            )

    # 2. _require_non_empty, parse_step_path, format_step_path str/tuple guards
    with pytest.raises(WiringError, match="non-empty string"):
        NodeSpec(id=123, name="n", fn=lambda: 1, is_async=False)  # type: ignore[arg-type]
    with pytest.raises(WiringError, match="non-empty string"):
        Named(alias=123, expr=NodeExpr(NodeSpec("a", "a", lambda: 1, False)))  # type: ignore[arg-type]
    with pytest.raises(WiringError, match="non-empty string"):
        ExtExpr(kind=123, name="n")  # type: ignore[arg-type]
    with pytest.raises(WiringError, match="Invalid step_path"):
        parse_step_path(123)  # type: ignore[arg-type]
    with pytest.raises(WiringError, match="step_path segments must be a tuple"):
        format_step_path(["s0"])  # type: ignore[arg-type]
    with pytest.raises(WiringError, match="Invalid step_path segment"):
        format_step_path((123,))  # type: ignore[arg-type]

    # 3. NodeSpec frozenset tags bypass closed + retry type guard + bool guard
    with pytest.raises(TypeError, match="each tag must be a str"):
        NodeSpec(
            id="t1",
            name="t1",
            fn=lambda: 1,
            is_async=False,
            tags=frozenset({123}),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="tag cannot be empty"):
        NodeSpec(id="t2", name="t2", fn=lambda: 1, is_async=False, tags=frozenset({""}))
    with pytest.raises(TypeError, match="NodeSpec retry must be RetryPolicy or None"):
        NodeSpec(
            id="r1",
            name="r1",
            fn=lambda: 1,
            is_async=False,
            retry=3,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="is_async must be a bool"):
        NodeSpec(id="b1", name="b1", fn=lambda: 1, is_async="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="void must be a bool"):
        NodeSpec(id="b2", name="b2", fn=lambda: 1, is_async=False, void="false")  # type: ignore[arg-type]

    # 4. RetryPolicy.compute_delay(attempt) validation & -0.0 normalization
    rp = RetryPolicy(backoff_s=-0.0, max_backoff_s=-0.0, jitter=-0.0)
    assert math.copysign(1.0, rp.backoff_s) == 1.0
    assert math.copysign(1.0, rp.max_backoff_s) == 1.0
    assert math.copysign(1.0, rp.jitter) == 1.0
    for bad_attempt in (0, -1, True, 1.5, "1"):
        with pytest.raises((TypeError, ValueError)):
            rp.compute_delay(bad_attempt)  # type: ignore[arg-type]
    assert rp.compute_delay(1) == 0.0

    # 5. validate_bool
    assert validate_bool("flag", True) is True
    assert validate_bool("flag", False) is False
    for bad_bool in ("false", 1, 0, None):
        with pytest.raises(TypeError, match="flag must be a bool"):
            validate_bool("flag", bad_bool)

    # 6. spi.NO_PIPE singleton roundtrip across copy/deepcopy/pickle/cloudpickle
    for clone in (
        copy.copy,
        copy.deepcopy,
        lambda o: pickle.loads(pickle.dumps(o)),
        lambda o: loads(dumps(o)),
    ):
        assert clone(spi.NO_PIPE) is spi.NO_PIPE

    # 7. NodeCall / ExtensionContext freeze args & entry_args to tuple
    spec = NodeSpec(id="s", name="s", fn=lambda x: x, is_async=False)
    call = spi.NodeCall("r", "f", "/@s", spec, args=[1, 2])  # type: ignore[arg-type]
    assert call.args == (1, 2) and isinstance(call.args, tuple)

    async def _dummy_eval(index: int, pipe_override: Any = spi.NO_PIPE) -> Any:
        return index

    ext_ctx = spi.ExtensionContext(
        expr=ExtExpr("k", "n"),
        step_path="/x[k:n]",
        run_id="r",
        flow_name="f",
        pipe=None,
        has_pipe=False,
        entry_args=[3, 4],  # type: ignore[arg-type]
        entry_kwargs={},
        metadata={},
        resources={},
        eval_child=_dummy_eval,
    )
    assert ext_ctx.entry_args == (3, 4) and isinstance(ext_ctx.entry_args, tuple)

    # 8. Result invariants & ErrorRecord.matches validation
    with pytest.raises(TypeError, match="ok must be a bool"):
        Result(ok="false", value=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Result error must be ErrorRecord or None"):
        Result(ok=False, error="not-a-record")  # type: ignore[arg-type]
    err_rec = ErrorRecord.from_exception(ValueError("boom"))
    with pytest.raises(TypeError, match="BaseException subclasses"):
        err_rec.matches("ValueError")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="BaseException subclasses"):
        err_rec.matches(ValueError, int)  # type: ignore[arg-type]
    assert err_rec.matches(ValueError) is True

    # 9. Flow.__call__(self=...) & Flow/Node immutability + serialization
    @node
    def has_self_param(self: str) -> str:
        return f"self={self}"

    bound_self = has_self_param(self="ok")
    assert bound_self.run() == "self=ok"

    flow_obj = Flow(wf.double_value.expr)
    for target in (flow_obj, wf.double_value):
        with pytest.raises(AttributeError, match="immutable"):
            target._expr = wf.double_value.expr  # type: ignore[misc]
        with pytest.raises(AttributeError, match="immutable"):
            del target._expr  # type: ignore[misc]
        for clone in (
            copy.copy,
            copy.deepcopy,
            lambda o: pickle.loads(pickle.dumps(o)),
            lambda o: loads(dumps(o)),
        ):
            assert clone(target) == target


def test_entry_catch_par_discard_matrix() -> None:
    @node
    def fail(x: int) -> int:
        raise ValueError(f"boom:{x}")

    @node
    def fail_kw(*, env: str) -> str:
        raise ValueError(f"boom:{env}")

    @node
    def fail_b(*, b: int) -> tuple[int, int]:
        raise ValueError(f"boom:{b}")

    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def fb_zero() -> str:
        return "zero"

    @node
    def fallback(err: ErrorRecord, *, tag: str = "default") -> str:
        return f"{tag}:{err.message}"

    @node
    def health(*, verbose: bool = False) -> str:
        return "ok-v" if verbose else "ok"

    @node
    def fb_ab(a: int, b: int = 0) -> tuple[int, int]:
        return (a, b)

    @node
    def fb_ab_req(a: int, b: int) -> tuple[int, int]:
        return (a, b)

    @node
    def fb_opt(x: int = 0) -> int:
        return x

    @node
    def fb_req_kw(*, env: str) -> str:
        return env

    @node
    def fb_varargs(*args: int) -> tuple[int, ...]:
        return args

    @node
    def fb_varkw(**kwargs: Any) -> dict[str, Any]:
        return kwargs

    rt = Runtime()
    # Positive discard matrix in entry Catch and Par
    assert rt.run(fail | fb_zero, 5) == "zero"
    assert rt.run(par(inc, fb_zero), 5) == (6, "zero")
    assert rt.run(fail | fallback(err=Error), 5) == "default:boom:5"
    assert rt.run(par(inc, health), 5) == (6, "ok")
    assert rt.run(fail | health, 5) == "ok"
    assert rt.run(fail | fb_ab(a=1), 5) == (1, 0)
    assert rt.run(par(inc, fb_ab(a=1)), 5) == (6, (1, 0))

    # Negative matrix: optional positional, required kw, blocked required, varargs/kw
    assert rt.run(fail | fb_opt, 5) == 5
    assert rt.run(fail_kw | fb_req_kw, env="prod") == "prod"
    assert rt.run(fail_b | fb_ab_req(a=1), b=2) == (1, 2)
    assert rt.run(fail | fb_varargs, 5) == (5,)
    assert rt.run(fail_kw | fb_varkw, env="staging") == {"env": "staging"}

    # Direct single node and safe() do NOT discard extra entry args
    with pytest.raises(InputValidationError):
        rt.run(fb_zero, 5)
    safe_res = rt.run(safe(fb_zero), 5)
    assert safe_res.ok is False
    assert safe_res.error is not None
    assert safe_res.error.matches(InputValidationError)


def test_route_compound_key_equality_nan_and_cycles() -> None:
    from dataclasses import dataclass, field

    from streamlet import Flow, route
    from streamlet.ir import Seq, route_key_equals

    @dataclass(frozen=True)
    class Box:
        val: Any
        note: str = field(default="x", compare=False)

    @dataclass(frozen=True)
    class OtherBox:
        val: Any

    @dataclass
    class MutBox:
        val: Any
        nxt: Any = None

    @node
    def leaf(label: str = "ok") -> str:
        return label

    # 1. NaN guard across frozenset, set, list, Mapping/FrozenMap, dataclass, and cycles
    cyc_nan: list[Any] = [float("nan")]
    cyc_nan.append(cyc_nan)
    for bad_key in (
        frozenset({float("nan")}),
        {float("nan")},
        [1, float("nan")],
        FrozenMap({"x": float("nan")}),
        FrozenMap({float("nan"): 1}),
        {"x": [float("nan")]},
        Box(float("nan")),
        cyc_nan,
    ):
        with pytest.raises(WiringError, match="NaN"):
            Route(branches=((bad_key, leaf.expr),))

    # Cyclic container without NaN is accepted cleanly
    cyc_ok: list[Any] = [1]
    cyc_ok.append(cyc_ok)
    assert Route(branches=((cyc_ok, leaf.expr),)) is not None

    # 2. bool vs int distinction across frozenset/set, Mapping, list, and dataclass
    assert route_key_equals(frozenset({True}), frozenset({1})) is False
    assert route_key_equals(frozenset({True}), frozenset({True})) is True
    assert route_key_equals(frozenset({True}), {True}) is True
    assert route_key_equals(frozenset({True}), {1}) is False
    assert route_key_equals(frozenset({1}), frozenset({1, 2})) is False

    assert route_key_equals(FrozenMap({"a": True}), FrozenMap({"a": 1})) is False
    assert route_key_equals(FrozenMap({"a": True}), FrozenMap({"a": True})) is True
    assert route_key_equals(FrozenMap({True: "x"}), FrozenMap({1: "x"})) is False
    assert route_key_equals(FrozenMap({"a": True}), {"a": True}) is True
    assert route_key_equals({"a": True}, {"a": 1}) is False
    assert route_key_equals({"a": 1}, {"a": 1, "b": 2}) is False

    assert route_key_equals([True, 1], [1, 1]) is False
    assert route_key_equals([True, 1], [True, 1]) is True
    assert route_key_equals([True, 1], (True, 1)) is False

    assert route_key_equals(Box(True, note="a"), Box(True, note="b")) is True
    assert route_key_equals(Box(True), Box(1)) is False
    assert route_key_equals(Box(True), OtherBox(True)) is False

    # 3. Runtime Route dispatch with frozenset, FrozenMap, and dataclass bool/int keys
    @node
    def identity(k: Any) -> Any:
        return k

    rt = Runtime()
    r_set = identity >> route(
        {
            frozenset({True}): leaf("bool-set"),
            frozenset({1}): leaf("int-set"),
        }
    )
    # Note: Python dict collapses equal hash/eq keys, so build via Route directly
    r_set_ir = Flow(
        Seq(
            (
                identity.expr,
                Route(
                    branches=(
                        (frozenset({True}), leaf("bool-set").expr),
                        (frozenset({1}), leaf("int-set").expr),
                    )
                ),
            )
        )
    )
    assert r_set is not None
    assert rt.run(r_set_ir, frozenset({True})) == "bool-set"
    assert rt.run(r_set_ir, frozenset({1})) == "int-set"

    r_map_ir = Flow(
        Seq(
            (
                identity.expr,
                Route(
                    branches=(
                        (FrozenMap({"a": True}), leaf("bool-map").expr),
                        (FrozenMap({"a": 1}), leaf("int-map").expr),
                    )
                ),
            )
        )
    )
    assert rt.run(r_map_ir, FrozenMap({"a": True})) == "bool-map"
    assert rt.run(r_map_ir, FrozenMap({"a": 1})) == "int-map"

    # 4. Cyclic container equality without RecursionError
    c1: list[Any] = [True]
    c1.append(c1)
    c2: list[Any] = [True]
    c2.append(c2)
    c3: list[Any] = [1]
    c3.append(c3)
    assert route_key_equals(c1, c2) is True
    assert route_key_equals(c1, c3) is False

    cyc_empty: list[Any] = []
    cyc_empty.append(cyc_empty)
    assert route_key_equals(cyc_empty, [[1]]) is False

    d1: dict[str, Any] = {"v": True}
    d1["self"] = d1
    d2: dict[str, Any] = {"v": True}
    d2["self"] = d2
    d3: dict[str, Any] = {"v": 1}
    d3["self"] = d3
    assert route_key_equals(d1, d2) is True
    assert route_key_equals(d1, d3) is False

    m1 = MutBox(val=True)
    m1.nxt = m1
    m2 = MutBox(val=True)
    m2.nxt = m2
    m3 = MutBox(val=1)
    m3.nxt = m3
    assert route_key_equals(m1, m2) is True
    assert route_key_equals(m1, m3) is False
