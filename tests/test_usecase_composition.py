"""User usecase tests: workflow composition, DSL wiring, scoping, and data flow."""

from __future__ import annotations

import asyncio
import copy
import functools
import pickle
from dataclasses import dataclass
from typing import Any

import anyio
import pytest
from immutables import Map as FrozenMap

from streamlet import (
    CAUGHT_ERROR,
    ErrorRecord,
    Flow,
    FlowDefinitionError,
    Result,
    Runtime,
    alias,
    current_context,
    each,
    loop,
    node,
    parallel,
    route,
    safe,
)
from streamlet.compiler import CompiledFlow, PipeMode
from streamlet.exceptions import (
    InputValidationError,
    OutputValidationError,
    RoutingError,
    UnexpectedAwaitableError,
)
from streamlet.flow import extension
from streamlet.nodes import Route
from streamlet.plugins import dumps, loads
from tests import _worker_fixtures as wf


def test_node_decorator_supports_sync_async_callable_and_staticmethod() -> None:
    @node
    def sync_fn(x: int) -> int:
        return x + 1

    @node(
        id="custom.async",
        name="async_step",
        tags=["io"],
        retry=2,
        timeout=5.0,
        metadata={"v": 1},
    )
    async def async_fn(x: int) -> int:
        await asyncio.sleep(0)
        return x * 2

    class AsyncCallable:
        async def __call__(self, x: int) -> int:
            await asyncio.sleep(0)
            return x + 10

    async_obj = node(AsyncCallable())
    assert async_obj.spec.is_async is True
    assert sync_fn.id.endswith(".sync_fn") and sync_fn.name == "sync_fn"
    assert async_fn.id == "custom.async" and async_fn.name == "async_step"
    assert (sync_fn >> async_fn >> async_obj).run(3) == 18
    assert sync_fn.run(3) == 4
    assert sync_fn == sync_fn and (sync_fn == 123) is False
    assert "Node(" in repr(sync_fn) and "Flow(" in repr(sync_fn >> async_fn)

    sm_sync = node(staticmethod(sync_fn.fn))
    assert sm_sync.spec.is_async is False and sm_sync.run(4) == 5
    sm_async = node(staticmethod(async_fn.fn))
    assert sm_async.spec.is_async is True and sm_async.run(4) == 8


def test_node_decorator_rejects_invalid_targets_and_sync_coroutines() -> None:
    @node
    def sync_fn(x: int) -> int:
        return x + 1

    def gen(x: int) -> Any:
        yield x

    async def agen(x: int) -> Any:
        yield x

    class SyncGenCallable:
        def __call__(self, x: int) -> Any:
            yield x

    class AsyncGenCallable:
        async def __call__(self, x: int) -> Any:
            yield x

    with pytest.raises(FlowDefinitionError, match="functools.partial"):
        node(functools.partial(sync_fn.fn, 1))
    with pytest.raises(FlowDefinitionError, match="expects a callable"):
        node(123)  # type: ignore[call-overload]
    for bad_gen in (
        gen,
        agen,
        SyncGenCallable(),
        AsyncGenCallable(),
        staticmethod(gen),
    ):
        with pytest.raises(FlowDefinitionError, match="generator"):
            node(bad_gen)
    with pytest.raises(
        FlowDefinitionError, match="cannot wrap an existing Flow or Node"
    ):
        node(sync_fn)
    with pytest.raises(
        FlowDefinitionError, match="cannot wrap an existing Flow or Node"
    ):
        node(sync_fn >> sync_fn)

    @node
    def bad_sync() -> Any:
        async def _coro() -> int:
            return 1

        return _coro()

    with pytest.raises(UnexpectedAwaitableError):
        bad_sync.run()


@pytest.mark.parametrize("builtin_fn", [int, str, range, dict, getattr, next])
def test_node_decorator_rejects_uninspectable_builtins(builtin_fn: object) -> None:
    with pytest.raises(FlowDefinitionError) as dec_exc:
        node(builtin_fn)  # type: ignore[call-overload]
    assert dec_exc.value.node_name == builtin_fn.__name__  # type: ignore[attr-defined]


def test_dsl_operators_coercion_errors_and_binding() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def add(a: int, b: int) -> int:
        return a + b

    @node
    def zero() -> str:
        return "discarded-ok"

    @node
    def combine(val: str, prev: int) -> str:
        return f"{val}:{prev}"

    @node
    def has_self_param(self: str) -> str:
        return f"self={self}"

    assert ([inc, inc] >> add).run(2) == 6
    assert (2 * inc).run(1) == 3
    assert (inc * 2).run(1) == 3
    assert ([inc, inc] | add).run(2) == (3, 3)
    assert has_self_param(self="ok").run() == "self=ok"

    bound = add(b=5)
    assert (bound >> zero >> combine(prev=bound.output)).run(3) == "discarded-ok:8"

    with pytest.raises(FlowDefinitionError, match="Duplicate entry keyword"):
        add(a=1).run(a=2, b=3)
    with pytest.raises(FlowDefinitionError):
        _ = inc >> []
    with pytest.raises(FlowDefinitionError):
        _ = inc >> [..., ...]
    with pytest.raises(FlowDefinitionError):
        _ = inc >> [inc, inc, ...]
    with pytest.raises(FlowDefinitionError):
        _ = inc >> 123  # type: ignore[operator]
    with pytest.raises(FlowDefinitionError):
        _ = inc | {(): inc}
    with pytest.raises(FlowDefinitionError):
        _ = inc * 0
    with pytest.raises(FlowDefinitionError):
        parallel()


def test_flow_and_node_immutability_serialization_and_unhashable_meta() -> None:
    class UnhashableBox:
        __hash__ = None  # type: ignore[assignment]

        def __init__(self, v: int) -> None:
            self.v = v

        def __eq__(self, other: object) -> bool:
            return isinstance(other, UnhashableBox) and self.v == other.v

    @node(metadata={"box": UnhashableBox(1)})
    def meta_node(x: int) -> int:
        return x + 1

    ext_flow = extension("k", "e", config={"box": UnhashableBox(1)})
    composed = meta_node >> ext_flow
    compiled = composed.compile()
    assert {composed, meta_node, compiled} == {composed, meta_node, compiled}

    seq_flow = wf.double_value >> wf.double_value
    with pytest.raises(AttributeError):
        wf.double_value.spec = wf.double_value.spec  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del wf.double_value.spec  # type: ignore[misc]
    with pytest.raises(AttributeError):
        seq_flow.nodes = ()  # type: ignore[attr-defined]
    for target in (seq_flow, wf.double_value):
        for clone in (
            copy.copy,
            copy.deepcopy,
            lambda o: pickle.loads(pickle.dumps(o)),
            lambda o: loads(dumps(o)),
        ):
            assert clone(target) == target


def test_route_combinator_bool_int_distinction_and_default_handling() -> None:
    @node
    def identity(x: Any) -> Any:
        return x

    @node
    def emit(label: str) -> str:
        return label

    @node
    def on_route_err(key: Any, err: ErrorRecord) -> str:
        return f"missed:{key}:{err.matches(RoutingError)}"

    rt = Runtime()
    flow_int = identity >> {1: emit("one"), None: emit("none"), ...: emit("default")}
    flow_bool = identity >> {True: emit("true"), ...: emit("default")}
    flow_tuple_bool = identity >> {(True, "a"): emit("true"), ...: emit("default")}
    flow_tuple_int = identity >> {(1, "a"): emit("one"), ...: emit("default")}
    flow_tuple_both = identity >> Route(
        branches=(((True, "a"), emit("true")), ((1, "a"), emit("one"))),
        default=emit("default"),
    )
    assert rt.run(flow_int, 1) == "one"
    assert rt.run(flow_int, True) == "default"
    assert rt.run(flow_int, None) == "none"
    assert rt.run(flow_bool, True) == "true"
    assert rt.run(flow_bool, 1) == "default"
    assert rt.run(flow_tuple_bool, (True, "a")) == "true"
    assert rt.run(flow_tuple_bool, (1, "a")) == "default"
    assert rt.run(flow_tuple_int, (1, "a")) == "one"
    assert rt.run(flow_tuple_int, (True, "a")) == "default"
    assert rt.run(flow_tuple_both, (True, "a")) == "true"
    assert rt.run(flow_tuple_both, (1, "a")) == "one"
    assert rt.run(flow_tuple_both, (False, "a")) == "default"

    r_default = route({"a": emit("A"), "b": emit("B")}, default=emit("DEF"))
    assert r_default.run("a") == "A"
    assert r_default.run("z") == "DEF"
    assert (identity >> r_default).run("b") == "B"
    assert route({1: emit("one"), ...: emit("other")}).run(True) == "other"
    assert route({}, default=emit("only-def")).run("anything") == "only-def"

    strict_route = alias("router", route({"vip": emit("VIP")}))
    assert strict_route.run("vip") == "VIP"
    assert loop(route({"go": emit("go")}), max_steps=2).run("go") == "go"
    with pytest.raises(RoutingError, match="no branch matching") as route_err:
        (identity >> {"a": emit("A")}).run("z")
    assert route_err.value.node_path == "/s1/$route"
    assert (strict_route | {RoutingError: on_route_err(err=CAUGHT_ERROR)}).run(
        "guest"
    ) == "missed:guest:True"
    assert strict_route.compile()


def test_route_combinator_rejects_invalid_definitions() -> None:
    @node
    def emit(label: str) -> str:
        return label

    with pytest.raises(
        FlowDefinitionError,
        match=r"Cannot specify both '\.\.\.' branch and default= in route\(\)",
    ):
        route({"a": emit("A"), ...: emit("E")}, default=emit("D"))
    with pytest.raises(FlowDefinitionError, match="at least one branch or a default"):
        route({})
    with pytest.raises(FlowDefinitionError, match="expects a Mapping"):
        route(123)  # type: ignore[arg-type]


def test_each_combinator_composition_empty_and_input_validation() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def sum_list(xs: list[int]) -> int:
        return sum(xs)

    @node
    def fallback_zero(_val: Any) -> int:
        return 0

    mapped = alias("mapped", each(inc, concurrency=2))
    assert (mapped >> sum_list).run([1, 2, 3]) == 9
    assert each(inc).run([]) == []
    assert loop(each(inc), max_steps=2).run([1, 2]) == [3, 4]
    assert each([inc, inc]).run([1, 2]) == [(2, 2), (3, 3)]
    assert (each(inc) | fallback_zero).run("not-a-list") == 0
    assert each(inc, concurrency=2).compile()

    for invalid_scalar in (None, 42):
        with pytest.raises(InputValidationError, match="requires an iterable"):
            each(inc).run(invalid_scalar)
    for rejected_container in ("abc", b"bytes", bytearray(b"x"), {"a": 1}):
        with pytest.raises(InputValidationError, match="rejects str/bytes/Mapping"):
            each(inc).run(rejected_container)

    with pytest.raises(FlowDefinitionError, match="expects exactly 1 positional"):
        each(inc).run(1, 2)
    with pytest.raises(FlowDefinitionError, match="concurrency"):
        each(inc, concurrency=0)
    with pytest.raises(FlowDefinitionError, match="concurrency"):
        each(inc, concurrency=True)


async def test_loop_until_max_steps_void_and_nested_repeat_wiring() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def sum_or_inc(*vals: int) -> int:
        return sum(vals) + 1 if len(vals) == 1 else sum(vals)

    @node
    def split_a(x: int) -> int:
        return x + 1

    @node
    def split_b(x: int) -> int:
        return x + 2

    async def async_until(v: int) -> bool:
        await asyncio.sleep(0)
        return v >= 4

    assert await loop(inc, until=async_until, max_steps=10).arun(1) == 4
    assert await inc.arun(1) == 2
    assert await loop(inc, until=lambda v: v > 100, max_steps=3).arun(0) == 3

    nested = loop(loop(sum_or_inc, max_steps=2) >> [split_a, split_b], max_steps=2)
    assert await nested.arun(1) == (11, 12)

    @node
    def require_two(a: int, b: int) -> str:
        return f"{a}+{b}"

    one_step_compiled = loop(require_two, max_steps=1).compile()
    assert not one_step_compiled.loop_repeat_modes
    assert await Runtime().arun(one_step_compiled, 2, 3) == "2+3"

    runs = 0

    @node(discard_output=True)
    def tick() -> None:
        nonlocal runs
        runs += 1

    assert await loop(tick, until=lambda _v: False, max_steps=3).arun() is None
    assert runs == 3

    probed: list[tuple[bool, Any]] = []

    async def probe(ctx: Any) -> str:
        probed.append((ctx.has_pipe, ctx.pipe))
        return "probed"

    rt = Runtime(extensions={"probe": probe})
    assert (
        await rt.arun(
            loop(tick, until=lambda _v: True, max_steps=3)
            >> extension("probe", "early")
        )
        == "probed"
    )
    assert probed[-1] == (False, None)
    assert (
        await rt.arun(
            loop(tick, until=lambda _v: False, max_steps=2)
            >> extension("probe", "full")
        )
        == "probed"
    )
    assert probed[-1] == (False, None)


def test_lexical_out_scoping_reuse_ambiguity_and_void_rejections() -> None:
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

    @node(discard_output=True)
    def void_fn(x: int = 0) -> None:
        del x

    @node
    def consumer(x: Any = None) -> Any:
        return x

    sub = add_one >> join_ref(ref=add_one.output)
    rt = Runtime()

    route_flow = choose >> {"x": sub(1), "y": sub(2)}
    assert rt.run(route_flow, "x") == 22
    assert rt.run(route_flow, "y") == 33
    assert rt.run(parallel(sub, sub), 3) == (44, 44)
    assert rt.run(sub | add_one, 4) == 55
    assert rt.run(fail_then | sub, 4) == 55
    assert rt.run(alias("first", sub) >> alias("second", sub), 1) == 253

    with pytest.raises(FlowDefinitionError, match="outside this workflow"):
        join_ref(ref=add_one.output).compile()
    with pytest.raises(FlowDefinitionError, match="Ambiguous .output"):
        (sub >> sub).compile()
    with pytest.raises(FlowDefinitionError, match="Ambiguous .output"):
        (parallel(add_one, add_one) >> join_ref(ref=add_one.output)).compile()
    with pytest.raises(
        FlowDefinitionError, match="has not run yet or belongs to a different branch"
    ):
        (safe(add_one) >> join_ref(ref=add_one.output)).compile()

    for bad_void_expr in (
        void_fn,
        void_fn(1),
        alias("nv", void_fn),
        alias("nv_bind", void_fn(1)),
        alias("outer", alias("inner", void_fn(1))),
    ):
        with pytest.raises(FlowDefinitionError, match="discard_output node"):
            _ = bad_void_expr.output

    with pytest.raises(FlowDefinitionError, match="pipe_out='empty'"):
        _ = extension("k", "e", pipe_out="empty").output
    with pytest.raises(FlowDefinitionError, match="pipe_out='empty'"):
        _ = alias("ne", extension("k", "e", pipe_out="empty")).output

    for empty_named in (
        alias("empty_seq", add_one >> void_fn),
        alias("empty_route", add_one >> {1: void_fn, 2: void_fn}),
        alias("empty_loop", loop(void_fn, max_steps=2)),
        (add_one >> void_fn)(1),
    ):
        with pytest.raises(
            FlowDefinitionError,
            match="has not run yet or belongs to a different branch",
        ):
            (empty_named >> consumer(x=empty_named.output)).compile()

    bound_empty_seq = (add_one >> void_fn)(1)
    assert rt.run(bound_empty_seq >> consumer(x=add_one.output)) == 2


def test_bind_rejects_nested_output_ref_and_error_in_containers() -> None:
    @node
    def step_a(x: int) -> int:
        return x + 1

    @node
    def step_b(x: int) -> int:
        return x * 2

    @node
    def consume(val: Any) -> Any:
        return val

    assert Runtime().run(step_a >> consume(val=step_a.output), 3) == 4
    assert isinstance(
        Runtime().run((step_a >> step_b) | consume(val=CAUGHT_ERROR), "bad"),
        ErrorRecord,
    )

    bad_payloads: list[Any] = [
        [step_a.output, step_b.output],
        (1, step_a.output),
        {"bad": step_a.output},
        {step_a.output: "k"},
        {step_a.output},
        frozenset({step_a.output}),
        FrozenMap({"nested": [step_a.output]}),
        [CAUGHT_ERROR],
        {"err": (CAUGHT_ERROR,)},
        {CAUGHT_ERROR: 1},
        frozenset({CAUGHT_ERROR}),
        FrozenMap({"err": CAUGHT_ERROR}),
    ]
    for payload in bad_payloads:
        with pytest.raises(FlowDefinitionError, match="not nested inside containers"):
            consume(val=payload)
        with pytest.raises(FlowDefinitionError, match="not nested inside containers"):
            consume(payload)

    cyclic: list[Any] = []
    cyclic.append(cyclic)
    assert isinstance(consume(val=cyclic), Flow)


def test_void_node_and_empty_ext_produce_empty_pipe() -> None:
    @node(discard_output=True)
    def void_branch() -> str:
        return "ignored"

    probed: list[tuple[bool, Any]] = []

    async def probe(ctx: Any) -> str:
        probed.append((ctx.has_pipe, ctx.pipe))
        return "ok"

    async def empty_ext(_ctx: Any) -> str:
        return "ignored"

    rt = Runtime(extensions={"probe": probe, "empty": empty_ext})
    assert rt.run(void_branch) is None
    assert rt.run(safe(void_branch)).unwrap() is None
    assert rt.run(void_branch >> extension("probe", "p1")) == "ok"
    assert probed[-1] == (False, None)
    assert (
        rt.run(extension("empty", "e1", pipe_out="empty") >> extension("probe", "p2"))
        == "ok"
    )
    assert probed[-1] == (False, None)


def test_maybe_empty_pipe_propagation_across_route_catch_and_loop() -> None:
    @node
    def pick(k: str) -> str:
        return k

    @node(discard_output=True)
    def void_branch() -> str:
        return "ignored"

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

    @node(discard_output=True)
    def void_fallback(ok: bool = True) -> None:
        del ok

    rt = Runtime()
    mixed_route = pick >> {"v": void_branch, "r": real_branch}
    mixed_catch = fail_or_real | void_fallback
    for mixed in (mixed_route, mixed_catch):
        with pytest.raises(FlowDefinitionError, match="may produce no output"):
            (mixed >> required_consumer).compile()
        with pytest.raises(FlowDefinitionError, match=r"each\(\) requires"):
            (mixed >> [optional_consumer, ...]).compile()
        with pytest.raises(FlowDefinitionError, match=r"route\(\) requires"):
            (mixed >> {"real": zero_consumer}).compile()

        assert (
            PipeMode.SINGLE
            in (mixed >> optional_consumer).compile().pipe_modes.values()
        )
        assert (
            PipeMode.DISCARD in (mixed >> zero_consumer).compile().pipe_modes.values()
        )
        assert (
            PipeMode.SINGLE in (mixed >> varargs_consumer).compile().pipe_modes.values()
        )

    assert rt.run(mixed_route >> optional_consumer, "v") == "DEF"
    assert rt.run(mixed_route >> optional_consumer, "r") == "real"
    assert rt.run(mixed_route >> zero_consumer, "v") == "ZERO"
    assert rt.run(mixed_route >> zero_consumer, "r") == "ZERO"
    assert rt.run(mixed_route >> varargs_consumer, "v") == ()
    assert rt.run(mixed_route >> varargs_consumer, "r") == ("real",)
    assert rt.run(mixed_catch >> optional_consumer, False) == "DEF"
    assert rt.run(mixed_catch >> optional_consumer, True) == "real"

    with pytest.raises(FlowDefinitionError, match="may produce no output"):
        loop(mixed_route, max_steps=2).compile()
    with pytest.raises(FlowDefinitionError, match=r"each\(\) requires"):
        loop(
            each(optional_consumer) >> (real_branch | void_branch), max_steps=2
        ).compile()
    with pytest.raises(FlowDefinitionError, match=r"route\(\) requires"):
        loop(route({1: void_branch, 2: real_branch}), max_steps=2).compile()

    @node
    def opt_pick(k: str = "r") -> str:
        return k

    assert (
        rt.run(loop(opt_pick >> {"v": void_branch, "r": real_branch}, max_steps=2), "v")
        == "real"
    )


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

    @node
    def zero_arg() -> str:
        return "discarded"

    rt = Runtime()
    assert (
        PipeMode.SINGLE
        in (parallel(inc, dbl) >> summarize).compile().pipe_modes.values()
    )
    assert rt.run(parallel(inc, dbl) >> summarize, 3) == ((4, 6), "default")
    assert rt.run(parallel(inc, dbl, sqr) >> summarize, 3) == ((4, 6, 9), "default")

    assert (
        PipeMode.UNPACK_PARALLEL
        in (parallel(inc, dbl) >> merge).compile().pipe_modes.values()
    )
    assert rt.run(parallel(inc, dbl) >> merge, 3) == (4, 6, "ok")
    with pytest.raises(FlowDefinitionError, match=r"cannot accept parallel\(3\)"):
        (parallel(inc, dbl, sqr) >> merge).compile()

    assert (
        PipeMode.UNPACK_PARALLEL
        in (parallel(inc, dbl) >> collect).compile().pipe_modes.values()
    )
    assert rt.run(parallel(inc) >> collect, 3) == (4,)
    assert rt.run(parallel(inc, dbl) >> collect, 3) == (4, 6)
    assert rt.run(parallel(inc, dbl, sqr) >> collect, 3) == (4, 6, 9)

    assert rt.run(parallel(inc, dbl) >> opt_varargs, 3) == ((4, 6), "default", ())
    assert rt.run(parallel(inc, dbl) >> opt_one_varargs, 3) == ((4, 6), ())
    assert rt.run(parallel(inc, dbl) >> prebound_opt_varargs("hdr"), 3) == (
        "hdr",
        (4, 6),
        "default",
        (),
    )
    assert rt.run(parallel(inc, dbl) >> first_and_rest, 3) == ((4, 6), ())
    assert (
        PipeMode.DISCARD
        in (parallel(inc, dbl) >> zero_arg).compile().pipe_modes.values()
    )
    assert rt.run(parallel(inc, dbl) >> zero_arg, 3) == "discarded"


def test_route_and_catch_par_arity_merging() -> None:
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
    same_par_route = (
        pick >> {"a": parallel(inc, dbl), "b": parallel(dbl, inc)} >> merge_two
    ).compile()
    assert PipeMode.UNPACK_PARALLEL in same_par_route.pipe_modes.values()
    assert rt.run(same_par_route, "a") == 22
    assert rt.run(same_par_route, "b") == 22

    hetero_route = pick >> {"a": parallel(inc, dbl), "b": parallel(inc, dbl, sqr)}
    with pytest.raises(FlowDefinitionError, match="upstream produces a single value"):
        (hetero_route >> merge_two).compile()
    assert rt.run(hetero_route >> accept_tuple, "a") == (2, 2)
    assert rt.run(hetero_route >> accept_tuple, "b") == (2, 2, 1)

    same_par_catch = (
        (parallel(maybe_fail, dbl) | parallel(dbl, inc)) >> merge_two
    ).compile()
    assert PipeMode.UNPACK_PARALLEL in same_par_catch.pipe_modes.values()
    assert rt.run(same_par_catch, 2) == 24
    assert rt.run(same_par_catch, -1) == -20

    hetero_catch = parallel(maybe_fail, dbl) | parallel(inc, dbl, sqr)
    with pytest.raises(FlowDefinitionError, match="upstream produces a single value"):
        (hetero_catch >> merge_two).compile()
    assert rt.run(hetero_catch >> accept_tuple, -1) == (0, -2, 1)


def test_entry_catch_and_loop_discard_zero_or_optional_kw_handlers() -> None:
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
    def fail_err_kw(err: int) -> int:
        raise ValueError(f"boom-kw:{err}")

    @node
    def fb_zero() -> str:
        return "zero"

    @node
    def fb_backup() -> str:
        return "backup"

    @node
    def fb_err(err: ErrorRecord, *, tag: str = "default") -> str:
        return f"{tag}:{err.message}"

    @node
    def fb_err_kwonly(*, err: ErrorRecord) -> str:
        return f"kwonly:{err.message}"

    @node
    def fb_err_posonly(err: ErrorRecord, /) -> str:
        return f"posonly:{err.message}"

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
    assert rt.run(fail | fb_zero, 5) == "zero"
    assert rt.run(fail | fb_zero | fb_backup, 5) == "zero"
    assert rt.run(fail | fb_err(err=CAUGHT_ERROR), 5) == "default:boom:5"
    assert rt.run(fail | fb_err(err=CAUGHT_ERROR), x=5) == "default:boom:5"
    assert rt.run(fail_err_kw | fb_err(err=CAUGHT_ERROR), err=5) == "default:boom-kw:5"
    assert rt.run(fail | fb_err_kwonly(err=CAUGHT_ERROR), 5) == "kwonly:boom:5"
    assert rt.run(fail | fb_err_posonly(CAUGHT_ERROR), 5) == "posonly:boom:5"
    assert rt.run(fail | health, 5) == "ok"
    assert rt.run(fail | fb_ab(a=1), 5) == (1, 0)
    assert rt.run(loop(fail | fb_zero, max_steps=3), 1) == "zero"

    assert rt.run(fail | fb_opt, 5) == 5
    assert rt.run(fail_kw | fb_req_kw, env="prod") == "prod"
    assert rt.run(fail_b | fb_ab_req(a=1), b=2) == (1, 2)
    assert rt.run(fail | fb_varargs, 5) == (5,)
    assert rt.run(fail_kw | fb_varkw, env="staging") == {"env": "staging"}


def test_entry_par_discards_args_while_direct_and_safe_reject_extra_args() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def fmt(text: str) -> str:
        return f"[{text}]"

    @node
    def fb_zero() -> str:
        return "zero"

    @node
    def health(*, verbose: bool = False) -> str:
        return "ok-v" if verbose else "ok"

    @node
    def fb_ab(a: int, b: int = 0) -> tuple[int, int]:
        return (a, b)

    rt = Runtime()
    par_flow = parallel(inc, fb_zero)
    assert PipeMode.DISCARD in par_flow.compile().pipe_modes.values()
    assert rt.run(par_flow, 5) == (6, "zero")
    assert rt.run(parallel(inc, fb_zero >> fmt), 5) == (6, "[zero]")
    assert rt.run(parallel(inc, health), 5) == (6, "ok")
    assert rt.run(parallel(inc, fb_ab(a=1)), 5) == (6, (1, 0))

    with pytest.raises(InputValidationError, match="Invalid arguments for node"):
        rt.run(fb_zero, 5)
    safe_bad = rt.run(safe(fb_zero), 5)
    assert not safe_bad.ok and safe_bad.error is not None
    assert safe_bad.error.matches(InputValidationError)


def test_positional_only_with_var_kwargs_wiring() -> None:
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
    assert rt.run(parallel(inc, inc) >> posonly_pair_kw(x=99), 1) == (2, 2, {"x": 99})
    with pytest.raises(FlowDefinitionError, match="Invalid arguments for node"):
        (inc >> posonly_no_kw(x=99)).compile()


@dataclass
class _DomainQuery:
    step: Any
    label: str = "q"


def test_dynamic_subflow_recursion_guard_and_no_duck_typing_hijack() -> None:
    @node
    def leaf(x: int) -> int:
        return x * 3

    @node
    def router(x: int) -> Flow[int]:
        return leaf(x + 1)

    @node
    def infinite_subflow(depth: int) -> Flow[int]:
        return infinite_subflow(depth + 1)

    assert router.run(4) == 15
    with pytest.raises(RecursionError, match="exceeded depth"):
        infinite_subflow.run(0)

    compiled = leaf.compile()
    query = _DomainQuery(step=leaf)

    @node
    def return_compiled() -> CompiledFlow:
        return compiled

    @node
    def return_query() -> _DomainQuery:
        return query

    @node
    def return_query_bad_type() -> int:
        return query  # type: ignore[return-value]

    rt = Runtime()
    assert rt.run(return_compiled) is compiled
    assert rt.run(return_query) is query
    with pytest.raises(OutputValidationError):
        rt.run(return_query_bad_type)
    with pytest.raises(FlowDefinitionError, match="Expected Flow or CompiledFlow"):
        rt.run(query)  # type: ignore[arg-type]


def test_compiler_static_wiring_guards_and_compiled_metadata() -> None:
    @node
    def need_kw(x: int, *, flag: bool) -> int:
        return x if flag else -x

    @node
    def two_pos(a: int, b: int) -> int:
        return a + b

    @node
    def zero_arg() -> int:
        return 1

    @node(discard_output=True)
    def void_step(x: int) -> None:
        del x

    @node(tags={"cpu", "io"})
    def one_arg(x: int) -> int:
        return x

    @node
    def accept_tuple(t: tuple[int, int]) -> int:
        return t[0] + t[1]

    @node
    def three_args(a: int, b: int, c: int) -> int:
        return a + b + c

    compiled_tagged = (one_arg >> zero_arg).compile()
    assert compiled_tagged.tags == frozenset({"cpu", "io"})
    assert isinstance(compiled_tagged.node_specs, FrozenMap)
    assert isinstance(compiled_tagged.pipe_modes, FrozenMap)

    with pytest.raises(FlowDefinitionError, match="keyword-only"):
        (one_arg >> need_kw).compile()
    with pytest.raises(
        FlowDefinitionError,
        match="cannot receive upstream input for 'b' because an earlier parameter",
    ):
        (one_arg >> two_pos(a=1)).compile()
    with pytest.raises(FlowDefinitionError, match="Invalid arguments for node"):
        one_arg(unknown_kw=1).compile()
    with pytest.raises(FlowDefinitionError, match="Duplicate keyword"):
        two_pos(a=1)(a=2).compile()
    with pytest.raises(FlowDefinitionError, match="has no upstream output"):
        (void_step >> one_arg).compile()
    with pytest.raises(FlowDefinitionError, match=r"each\(\) requires"):
        (void_step >> [one_arg, ...]).compile()
    with pytest.raises(FlowDefinitionError, match=r"route\(\) requires"):
        (void_step >> {1: one_arg}).compile()
    with pytest.raises(
        FlowDefinitionError, match=r"Cannot pre-fill arguments directly on route\(\)"
    ):
        each(one_arg)(1).compile()
    with pytest.raises(
        FlowDefinitionError, match=r"Cannot pre-fill arguments directly on route\(\)"
    ):
        (one_arg | zero_arg)(10).compile()
    with pytest.raises(
        FlowDefinitionError, match=r"Cannot pre-fill arguments directly on route\(\)"
    ):
        (one_arg >> (one_arg | zero_arg)(10)).compile()
    with pytest.raises(FlowDefinitionError, match=r"cannot accept parallel\(2\)"):
        ([one_arg, one_arg] >> three_args).compile()
    with pytest.raises(FlowDefinitionError, match="upstream produces a single value"):
        (one_arg >> two_pos).compile()
    with pytest.raises(FlowDefinitionError, match="error fallback handler"):
        one_arg(CAUGHT_ERROR).compile()

    assert loop(two_pos(b=1), max_steps=2).compile().loop_repeat_modes
    assert loop([one_arg, one_arg] >> accept_tuple, max_steps=2).compile()
    assert loop(one_arg | {ValueError: one_arg, ...: one_arg}, max_steps=2).compile()
    assert loop(one_arg | {ValueError: one_arg}, max_steps=2).compile()
    assert loop(safe(one_arg) >> zero_arg, max_steps=2).compile()
    assert loop(alias("alias", one_arg), max_steps=2).compile()
    assert loop(extension("k", "e", children=[one_arg]), max_steps=2).compile()
    assert loop(
        extension("k", "e", children=[zero_arg], child_pipe="empty"), max_steps=2
    ).compile()
    with pytest.raises(FlowDefinitionError, match=r"extension\(\)"):
        extension("k", "e", children=[one_arg])(1).compile()
    with pytest.raises(FlowDefinitionError, match=r"each\(\) requires"):
        loop([one_arg, ...] >> void_step, max_steps=2).compile()

    @node(id="same.id", name="a")
    def d1(x: int) -> int:
        return x

    @node(id="same.id", name="b")
    def d2(x: int) -> int:
        return x

    assert (d1 >> d1).compile()
    with pytest.raises(FlowDefinitionError, match="pass explicit id= to @node"):
        (d1 >> d2).compile()


def test_newcomer_error_messages_and_runtime_guards() -> None:
    from streamlet import RetryPolicy

    @node
    def echo(item: Any) -> Any:
        return item

    rt = Runtime()
    for raw_args in ("ORD-7", b"raw", bytearray(b"raw")):
        with pytest.raises(TypeError, match=r"args must be a sequence of arguments"):
            rt.run_with(echo, args=raw_args)

    with pytest.raises(
        InputValidationError,
        match=r"rejects str/bytes/Mapping.*wrap it in a list",
    ):
        rt.run(each(echo), "hello")
    with pytest.raises(
        InputValidationError,
        match=r"rejects str/bytes/Mapping.*dict keys",
    ):
        rt.run(each(echo), {"a": 1})
    with pytest.raises(InputValidationError, match=r"each\(\) requires an iterable"):
        rt.run(each(echo), 123)

    small_route = route({"a": echo("A"), "b": echo("B")})
    with pytest.raises(
        RoutingError,
        match=r"available keys: 'a', 'b'; add a branch or pass default=\.\.\.",
    ):
        rt.run(small_route, "z")

    large_route = route({f"k{i}": echo(i) for i in range(10)})
    with pytest.raises(RoutingError, match=r"'k0'.*'k7', \.\.\.; add a branch"):
        rt.run(large_route, "missing")

    with pytest.raises(
        ValueError,
        match=r"hint: wrap a single class as \(ConnectionError,\)",
    ):
        RetryPolicy(retry_on=ConnectionError)  # type: ignore[arg-type]

    with pytest.raises(
        FlowDefinitionError,
        match=r"Cannot read \.output directly from parallel\(\)",
    ):
        _ = parallel(echo, echo).output


async def test_flow_run_with_result_helpers_and_compiled_cache_serialization() -> None:
    @node
    def read_ctx(x: int) -> dict[str, Any]:
        ctx = current_context()
        return {
            "x": x,
            "res": ctx.resource("prefix"),
            "run_id": ctx.run_id,
            "meta": dict(ctx.metadata),
        }

    rt = Runtime(resources={"prefix": "PROD"})
    flow = read_ctx

    # Flow.compile() weak-cache reuse + pickle/cloudpickle/deepcopy safety
    compiled1 = flow.compile()
    compiled2 = flow.compile()
    assert compiled2 == compiled1 and compiled2.pipe_modes is compiled1.pipe_modes
    picklable = wf.double_value >> wf.double_value
    p1 = picklable.compile()
    p2 = picklable.compile()
    assert p2 == p1 and p2.pipe_modes is p1.pipe_modes
    for cloned in (
        copy.deepcopy(flow),
        pickle.loads(pickle.dumps(picklable)),
        loads(dumps(flow)),
    ):
        c1 = cloned.compile()
        c2 = cloned.compile()
        assert c2 == c1 and c2.pipe_modes is c1.pipe_modes
    assert await pickle.loads(pickle.dumps(picklable)).arun(2) == 8

    # Flow.run_with / Flow.arun_with reuse active Runtime inside `with rt:`
    def _sync_run_with() -> dict[str, Any]:
        with rt:
            return flow.run_with(
                args=(7,),
                run_id="r-sync",
                metadata={"env": "staging"},
                flow_timeout=5.0,
            )

    assert await anyio.to_thread.run_sync(_sync_run_with) == {
        "x": 7,
        "res": "PROD",
        "run_id": "r-sync",
        "meta": {"env": "staging"},
    }
    with rt:
        async_out = await flow.arun_with(
            args=(8,),
            run_id="r-async",
            metadata={"env": "prod"},
            flow_timeout=5.0,
        )
    assert async_out == {
        "x": 8,
        "res": "PROD",
        "run_id": "r-async",
        "meta": {"env": "prod"},
    }

    # Result.unwrap_or & Result.unwrap_error
    ok_val = Result.success(42)
    ok_none: Result[None] = Result.success(None)
    fail_res: Result[int] = Result.failure(ErrorRecord.from_exception(ValueError("x")))
    assert ok_val.unwrap_or(0) == 42
    assert ok_none.unwrap_or("fallback") is None
    assert fail_res.unwrap_or(-1) == -1
    assert fail_res.unwrap_error().matches(ValueError)
    with pytest.raises(ValueError, match="Cannot call unwrap_error"):
        ok_val.unwrap_error()


def test_compact_flow_repr_all_11_steps_and_broken_repr_bound_arg() -> None:
    @node
    def a(x: int) -> int:
        return x

    @node
    def b(x: int) -> int:
        return x

    @node
    def c(x: int) -> int:
        return x

    class _ExplodingRepr:
        def __repr__(self) -> str:
            raise RuntimeError("repr exploded")

    assert a.format_expr() == "a"
    assert repr(a(_ExplodingRepr())) == "Flow(a(...))"
    assert repr(a(1)) == "Flow(a(...))"
    assert repr(a >> b(1)) == "Flow(a >> b(...))"
    assert repr((a >> b)(1)) == "Flow((a >> b)(...))"
    assert repr((a | b)(1)) == "Flow((a | b)(...))"
    assert repr(a >> b >> c) == "Flow(a >> b >> c)"
    assert repr(parallel(a, b)) == "Flow(parallel(a, b))"
    assert repr(each(a)) == "Flow(each(a))"
    assert repr(each(a, concurrency=4)) == "Flow(each(a, concurrency=4))"
    assert repr(route({"k": a})) == "Flow(route({'k': a}))"
    assert repr(route({"k": a}, default=b)) == "Flow(route({'k': a, ...: b}))"
    assert repr(a | b) == "Flow(a | b)"
    assert (
        repr((a >> b) | {(ValueError, KeyError): c, ...: b})
        == "Flow((a >> b) | {(ValueError, KeyError): c, ...: b})"
    )
    assert repr(a | {ValueError: b}) == "Flow(a | {ValueError: b})"
    assert repr((a | b) >> c) == "Flow((a | b) >> c)"
    assert repr(safe(a)) == "Flow(safe(a))"
    assert repr(loop(a, max_steps=3)) == "Flow(loop(a, max_steps=3))"
    assert (
        repr(loop(a, until=lambda x: x > 0, max_steps=5))
        == "Flow(loop(a, until=..., max_steps=5))"
    )
    assert repr(alias("s", a)) == "Flow(alias('s', a))"
    assert repr(extension("hitl", "wait")) == "Flow(extension('hitl', 'wait'))"


def test_newcomer_plain_callable_and_output_ref_error_messages() -> None:
    def plain_fn(x: int) -> int:
        return x + 1

    @node
    def ok_node(x: int) -> int:
        return x

    @node
    def consumer(x: int, ref: int) -> int:
        return x + ref

    # Missing @node hints in DSL composition and Runtime.run
    with pytest.raises(FlowDefinitionError, match=r"plain callable 'plain_fn'.*@node"):
        _ = ok_node >> plain_fn  # type: ignore[operator]
    with pytest.raises(FlowDefinitionError, match=r"plain callable 'plain_fn'.*@node"):
        Runtime().run(plain_fn, 1)  # type: ignore[arg-type]

    # .output error messages name target node and reference path
    ext = alias("ext_node", ok_node)
    with pytest.raises(
        FlowDefinitionError,
        match=r"alias 'ext_node' at '/s1/\$kw\[ref\]': node is outside this workflow",
    ):
        (ok_node >> consumer(ref=ext.output)).compile()

    ext_out = extension("k", "c1")
    with pytest.raises(
        FlowDefinitionError,
        match=r"extension k:'c1' at '/s0/\$kw\[ref\]': node has not run yet",
    ):
        (consumer(ref=ext_out.output) >> ext_out).compile()

    bound_target = ok_node(1)
    with pytest.raises(
        FlowDefinitionError,
        match=r"bound node 'ok_node' at '/s0/\$kw\[ref\]': node has not run yet",
    ):
        (consumer(ref=bound_target.output) >> bound_target).compile()

    with pytest.raises(
        FlowDefinitionError,
        match=r"Ambiguous \.output for node 'ok_node' at '/s2/\$kw\[ref\]'",
    ):
        (ok_node >> ok_node >> consumer(ref=ok_node.output)).compile()


def test_route_isolates_exploding_repr_in_errors_and_flow_repr() -> None:
    class _BadRepr:
        def __repr__(self) -> str:
            raise RuntimeError("repr exploded")

    @node
    def emit(label: str) -> str:
        return label

    bad_branch_key = _BadRepr()
    bad_input_key = _BadRepr()

    flow_with_bad_key = route({bad_branch_key: emit("A")})
    rendered = repr(flow_with_bad_key)
    assert "<_BadRepr repr failed>" in rendered
    assert flow_with_bad_key.compile()

    with pytest.raises(RoutingError, match=r"<_BadRepr repr failed>") as err_info:
        Runtime().run(route({"a": emit("A")}), bad_input_key)
    assert err_info.value.node_path == "/$route"

    with pytest.raises(RoutingError, match=r"<_BadRepr repr failed>"):
        Runtime().run(flow_with_bad_key, "other")
