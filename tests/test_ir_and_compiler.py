"""Tests for immutable Flow IR, FrozenDict, StepPath, topology_digest, and compiler."""

from __future__ import annotations

import copy
import functools
import pickle
import sys
import threading
import types
from dataclasses import dataclass

import pytest

from streamlet import (
    Error,
    RetryPolicy,
    StreamletError,
    WiringError,
    loop,
    node,
    safe,
)
from streamlet.compiler import PipeMode, compile_flow, to_static_path, validate_portable
from streamlet.dsl import ext
from streamlet.exceptions import InputValidationError, OutputValidationError
from streamlet.ir import (
    Bind,
    Catch,
    ExtExpr,
    FrozenDict,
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
    resolve_callable_ref,
    topology_digest,
    validate_non_negative_finite,
    validate_positive_finite,
    validate_positive_int,
    walk_expr,
)
from tests import _worker_fixtures as wf


def test_frozen_dict_immutability_hashing_and_pickle() -> None:
    fd = FrozenDict({"a": 1, "b": 2})
    assert len(fd) == 2 and fd["a"] == 1 and list(fd) == ["a", "b"]
    assert fd == {"a": 1, "b": 2}
    assert fd == FrozenDict({"b": 2, "a": 1})
    assert (fd == 123) is False
    assert hash(fd) == hash(FrozenDict({"b": 2, "a": 1}))
    assert "FrozenDict" in repr(fd)
    assert pickle.loads(pickle.dumps(fd)) == fd
    assert copy.deepcopy(fd) == fd
    assert freeze_mapping(fd) is fd
    assert freeze_mapping(None) == {}

    with pytest.raises(AttributeError):
        fd.x = 1  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        del fd._data

    # H-3: nested unhashable values hash safely (a == b => hash(a) == hash(b))
    @dataclass
    class MutableBox:
        value: int

    raw_nested = {"a": 1}
    raw_items = [1, 2]
    complex_fd1 = FrozenDict(
        {
            "nested": raw_nested,
            "items": raw_items,
            "tags": {"x", "y"},
            "raw": bytearray(b"abc"),
            "box": MutableBox(7),
        }
    )
    complex_fd2 = FrozenDict(
        {
            "nested": {"a": 1},
            "items": [1, 2],
            "tags": frozenset({"x", "y"}),
            "raw": b"abc",
            "box": MutableBox(7),
        }
    )
    assert isinstance(complex_fd1["nested"], FrozenDict)
    raw_nested["a"] = 999
    assert complex_fd1["nested"]["a"] == 1
    assert complex_fd1 == complex_fd2
    assert hash(complex_fd1) == hash(complex_fd2)

    # NodeSpec.meta & ExtExpr.config deeply isolate mutable containers from edits
    raw_meta: dict[str, object] = {"items": [1, 2], "nested": {"k": [3]}, "s": {4}}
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
    assert ext_expr.config["items"] == (1, 2)
    assert hash(spec) == hash(copy.deepcopy(spec))
    assert hash(ext_expr) == hash(copy.deepcopy(ext_expr))

    # Bind.kwargs keeps list type and supports non-deepcopyable objects + hashing
    lock = threading.Lock()
    bound = Bind(NodeExpr(spec), kwargs={"items": [1, 2], "lock": lock})
    assert isinstance(bound.kwargs["items"], list)
    assert bound.kwargs["lock"] is lock
    assert isinstance(hash(bound), int)


def test_node_spec_reduce_and_deepcopy_adversarial_identity() -> None:
    # 1. functools.wraps closure must never silently swap to wrapped target
    def make_wrapped() -> object:
        @functools.wraps(wf.double_value.fn)
        def wrapper(x: int) -> int:
            return x + 100

        return node(wrapper)

    wrapped_node = make_wrapped()
    assert isinstance(wrapped_node, type(wf.double_value))
    copied_wrapped = copy.deepcopy(wrapped_node)
    assert copied_wrapped.run(5) == 105
    with pytest.raises((pickle.PicklingError, AttributeError)):
        pickle.dumps(wrapped_node)

    # 2. Same-module @node redefinition keeps the first function on deepcopy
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
        # Pickling the shadowed first definition refuses to silently swap to second
        with pytest.raises((pickle.PicklingError, AttributeError)):
            pickle.dumps(first)
    finally:
        sys.modules.pop(temp_mod.__name__, None)

    # 3. exec(__main__) and deleted module attribute survive deepcopy cleanly
    ns: dict[str, object] = {"__name__": "__main__", "node": node}
    exec("@node\ndef repl_fn(x: int) -> int:\n    return x + 1\n", ns)
    repl_node = ns["repl_fn"]
    assert copy.deepcopy(repl_node).run(4) == 5  # type: ignore[attr-defined]

    def temp_fn(x: int) -> int:
        return x * 3

    temp_fn.__module__ = "tests._worker_fixtures"
    temp_fn.__qualname__ = "deleted_symbol_not_present"
    deleted_node = node(temp_fn)
    del temp_fn
    assert copy.deepcopy(deleted_node).run(4) == 12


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
    assert p.should_retry(KeyboardInterrupt()) is False

    class NonRetryErr(Exception):
        retryable = False

    assert p.should_retry(NonRetryErr("x")) is False

    p_out = RetryPolicy(retry_on=(OutputValidationError,))
    assert p_out.should_retry(OutputValidationError("o")) is True
    assert p_out.should_retry(StreamletError("s")) is False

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

    assert (
        resolve_callable_ref("tests._worker_fixtures", "double_value")
        is wf.double_value.fn
    )
    assert (
        resolve_callable_ref("tests._worker_fixtures", "stop_at_five")
        is wf.stop_at_five
    )
    with pytest.raises(TypeError):
        resolve_callable_ref("streamlet", "__version__")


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


def test_compiler_arity_bind_scoping_and_id_collisions() -> None:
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

    @node
    def one_arg(x: int) -> int:
        return x

    @node
    def accept_tuple(t: tuple[int, int]) -> int:
        return t[0] + t[1]

    @node
    def three_args(a: int, b: int, c: int) -> int:
        return a + b + c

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

    # Duplicate distinct NodeSpec colliding on spec.id
    @node(id="same.id", name="a")
    def d1(x: int) -> int:
        return x

    @node(id="same.id", name="b")
    def d2(x: int) -> int:
        return x

    assert (d1 >> d1).compile()
    with pytest.raises(WiringError, match="Duplicate node id"):
        (d1 >> d2).compile()

    # ExtExpr child_pipe modes
    c_ext = ext("k", "e", children=[zero_arg], child_pipe="empty").compile()
    assert "k" in c_ext.ext_kinds


def test_validate_portable_rules() -> None:
    wf.build_portable_ref_flow().compile(portable=True)

    # Local function
    @node(id="local.fn")
    def local_fn(x: int) -> int:
        return x

    with pytest.raises(WiringError, match="non-portable"):
        local_fn.compile(portable=True)

    # Lambda
    lam = node(id="lam")(lambda x: x)
    with pytest.raises(WiringError, match="non-portable"):
        lam.compile(portable=True)

    # Local exception in Catch & RetryPolicy
    class LocalExc(Exception):
        pass

    with pytest.raises(WiringError, match="local exception"):
        validate_portable((wf.double_value | {LocalExc: wf.double_value}).expr)

    bad_retry = NodeExpr(
        NodeSpec(
            "p.r",
            "r",
            wf.double_value.fn,
            False,
            retry=RetryPolicy(retry_on=(LocalExc,)),
        )
    )
    with pytest.raises(WiringError, match="local exception"):
        validate_portable(bad_retry)

    # Bound instance method
    class Box:
        def inc(self, x: int) -> int:
            return x + 1

    with pytest.raises(WiringError, match="bound instance method"):
        validate_portable(node(id="p.bound")(Box().inc).expr)

    # Unpicklable callable instance
    class Locked:
        def __init__(self) -> None:
            self.lock = threading.Lock()

        def __call__(self, x: int) -> int:
            return x

    with pytest.raises(WiringError, match="not pickleable"):
        validate_portable(node(id="p.lock")(Locked()).expr)

    # Portable callable instance passes
    validate_portable(node(id="p.ok")(wf.PortableCallable(3)).expr)

    # Loop until lambda fails, top-level function passes
    with pytest.raises(WiringError, match="Loop until"):
        validate_portable(
            loop(wf.double_value, until=lambda v: v > 5, max_steps=3).expr
        )
    validate_portable(loop(wf.double_value, until=wf.stop_at_five, max_steps=3).expr)

    # Manually simulate __main__ callable origin via a top-level-like dummy
    def _dummy_main(x: int) -> int:
        return x

    _dummy_main.__module__ = "__main__"
    _dummy_main.__qualname__ = "foo"
    with pytest.raises(WiringError, match="__main__"):
        validate_portable(NodeExpr(NodeSpec("__main__.foo", "foo", _dummy_main, False)))
