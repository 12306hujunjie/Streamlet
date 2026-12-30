"""User usecase tests: workflow composition, 6-node DSL wiring, and data flow."""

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
    ErrorRecord,
    Flow,
    FlowDefinitionError,
    Node,
    RetryPolicy,
    Runtime,
    current_context,
    each,
    loop,
    node,
    parallel,
    route,
)
from streamlet.compiler import CompiledFlow, PipeMode
from streamlet.exceptions import (
    InputValidationError,
    OutputValidationError,
    RoutingError,
    UnexpectedAwaitableError,
)
from streamlet.serializers import dumps, loads
from tests import _worker_fixtures as wf


def _emit_label(label: str) -> Node[[], str]:
    @node(name=f"emit_{label}")
    def _leaf() -> str:
        return label

    return _leaf


def test_node_decorator_supports_sync_async_callable_and_staticmethod() -> None:
    @node
    def sync_fn(x: int) -> int:
        return x + 1

    @node(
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
    assert sync_fn.name == "sync_fn" and sync_fn.tags == frozenset()
    assert sync_fn.retry is None and sync_fn.timeout is None
    assert async_fn.name == "async_step" and async_fn.tags == frozenset({"io"})
    assert async_fn.retry == RetryPolicy(max_attempts=2) and async_fn.timeout == 5.0
    assert (sync_fn >> async_fn >> async_obj).run(3) == 18
    assert sync_fn.run(3) == 4
    assert sync_fn == sync_fn and (sync_fn == 123) is False
    assert repr(sync_fn) == "Node('sync_fn')"
    assert repr(async_fn) == "Node('async_step')"
    assert "Flow(" in repr(sync_fn >> async_fn)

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
    with pytest.raises(FlowDefinitionError, match="not a Flow/Node"):
        node(sync_fn.fn, fallback=sync_fn)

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


def test_dsl_operators_coercion_errors_and_with_name_reuse() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def add(a: int, b: int) -> int:
        return a + b

    @node
    def record_path(x: int) -> tuple[int, str]:
        return x, current_context().node.path

    assert ([inc, inc] >> add).run(2) == 6
    assert (2 * inc).run(1) == 3
    assert (inc * 2).run(1) == 3

    # Reuse the same base @node with distinct display names via .with_name()
    p1 = record_path.with_name("stage_a")
    p2 = record_path.with_name("stage_b")
    out_a, out_b = parallel(p1, p2).run(5)
    assert out_a == (5, "/p0/@stage_a")
    assert out_b == (5, "/p1/@stage_b")

    with pytest.raises(FlowDefinitionError):
        _ = inc >> []
    with pytest.raises(FlowDefinitionError):
        _ = inc >> [..., ...]
    with pytest.raises(FlowDefinitionError):
        _ = inc >> [inc, inc, ...]
    with pytest.raises(FlowDefinitionError):
        _ = inc >> 123  # type: ignore[operator]
    with pytest.raises(FlowDefinitionError):
        _ = inc * 0
    with pytest.raises(FlowDefinitionError):
        parallel()
    with pytest.raises(TypeError):
        inc(1)  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = inc | inc  # type: ignore[operator]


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

    composed = meta_node >> meta_node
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

    rt = Runtime()
    flow_int = identity >> {
        1: _emit_label("one"),
        2: _emit_label("two"),
        ...: _emit_label("default"),
    }
    flow_bool = identity >> {True: _emit_label("true"), False: _emit_label("false")}
    assert rt.run(flow_int, 1) == "one"
    assert rt.run(flow_int, 2) == "two"
    assert rt.run(flow_int, 99) == "default"
    assert rt.run(flow_int, None) == "default"
    assert rt.run(flow_bool, True) == "true"
    assert rt.run(flow_bool, False) == "false"

    r_default = route(
        {"a": _emit_label("A"), "b": _emit_label("B")}, default=_emit_label("DEF")
    )
    assert r_default.run("a") == "A"
    assert r_default.run("z") == "DEF"
    assert (identity >> r_default).run("b") == "B"
    assert route({}, default=_emit_label("only-def")).run("anything") == "only-def"
    with pytest.raises(FlowDefinitionError, match="str, int, bool, or Enum"):
        _ = identity >> {None: _emit_label("none")}

    strict_route = route({"vip": _emit_label("VIP")})
    assert strict_route.run("vip") == "VIP"
    assert loop(route({"go": _emit_label("go")}), max_steps=2).run("go") == "go"
    with pytest.raises(RoutingError, match="no branch matching") as route_err:
        (identity >> {"a": _emit_label("A")}).run("z")
    assert route_err.value.node_path == "/s1/$route"
    assert strict_route.compile()


def test_route_combinator_rejects_invalid_definitions() -> None:
    with pytest.raises(
        FlowDefinitionError,
        match=r"Cannot specify both '\.\.\.' branch and default= in route\(\)",
    ):
        route({"a": _emit_label("A"), ...: _emit_label("E")}, default=_emit_label("D"))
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

    mapped = each(inc, concurrency=2)
    assert (mapped >> sum_list).run([1, 2, 3]) == 9
    assert each(inc).run([]) == []
    assert loop(each(inc), max_steps=2).run([1, 2]) == [3, 4]
    assert each([inc, inc]).run([1, 2]) == [(2, 2), (3, 3)]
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


def test_void_and_maybe_empty_pipe_propagation_across_route_and_loop() -> None:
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

    rt = Runtime()
    assert rt.run(void_branch) is None
    assert rt.run(void_branch >> optional_consumer) == "DEF"

    mixed_route = pick >> {"v": void_branch, "r": real_branch}
    with pytest.raises(FlowDefinitionError, match="may produce no output"):
        (mixed_route >> required_consumer).compile()
    with pytest.raises(FlowDefinitionError, match=r"each\(\) requires"):
        (mixed_route >> [optional_consumer, ...]).compile()
    with pytest.raises(FlowDefinitionError, match=r"route\(\) requires"):
        (mixed_route >> {"real": zero_consumer}).compile()

    assert (
        PipeMode.SINGLE
        in (mixed_route >> optional_consumer).compile().pipe_modes.values()
    )
    assert (
        PipeMode.DISCARD in (mixed_route >> zero_consumer).compile().pipe_modes.values()
    )
    assert (
        PipeMode.SINGLE
        in (mixed_route >> varargs_consumer).compile().pipe_modes.values()
    )

    assert rt.run(mixed_route >> optional_consumer, "v") == "DEF"
    assert rt.run(mixed_route >> optional_consumer, "r") == "real"
    assert rt.run(mixed_route >> zero_consumer, "v") == "ZERO"
    assert rt.run(mixed_route >> zero_consumer, "r") == "ZERO"
    assert rt.run(mixed_route >> varargs_consumer, "v") == ()
    assert rt.run(mixed_route >> varargs_consumer, "r") == ("real",)

    with pytest.raises(FlowDefinitionError, match="may produce no output"):
        loop(mixed_route, max_steps=2).compile()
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
    assert rt.run(parallel(inc, dbl) >> first_and_rest, 3) == ((4, 6), ())
    assert (
        PipeMode.DISCARD
        in (parallel(inc, dbl) >> zero_arg).compile().pipe_modes.values()
    )
    assert rt.run(parallel(inc, dbl) >> zero_arg, 3) == "discarded"


def test_route_par_arity_merging_and_entry_par_arg_discard() -> None:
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
    def zero_fn() -> str:
        return "zero"

    @node
    def fmt(text: str) -> str:
        return f"[{text}]"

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

    par_flow = parallel(inc, zero_fn)
    assert PipeMode.DISCARD in par_flow.compile().pipe_modes.values()
    assert rt.run(par_flow, 5) == (6, "zero")
    assert rt.run(parallel(inc, zero_fn >> fmt), 5) == (6, "[zero]")

    with pytest.raises(InputValidationError, match="Invalid arguments for node"):
        rt.run(zero_fn, 5)


@dataclass
class _DomainQuery:
    step: Any
    label: str = "q"


def test_dynamic_subflow_recursion_guard_and_no_duck_typing_hijack() -> None:
    @node
    def leaf() -> int:
        x = int(current_context().state.get_sync("x", 0))
        return x * 3

    @node
    def router(x: int) -> Flow[int]:
        current_context().state.set_sync("x", x + 1)
        return leaf

    @node
    def infinite_subflow() -> Flow[int]:
        return infinite_subflow

    assert router.run(4) == 15
    with pytest.raises(RecursionError, match="exceeded depth"):
        infinite_subflow.run()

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
    with pytest.raises(FlowDefinitionError, match="has no upstream output"):
        (void_step >> one_arg).compile()
    with pytest.raises(FlowDefinitionError, match=r"each\(\) requires"):
        (void_step >> [one_arg, ...]).compile()
    with pytest.raises(FlowDefinitionError, match=r"route\(\) requires"):
        (void_step >> {1: one_arg}).compile()
    with pytest.raises(FlowDefinitionError, match=r"cannot accept parallel\(2\)"):
        ([one_arg, one_arg] >> three_args).compile()
    with pytest.raises(FlowDefinitionError, match="upstream produces a single value"):
        (one_arg >> two_pos).compile()

    assert loop(one_arg, max_steps=2).compile().loop_repeat_modes
    assert loop([one_arg, one_arg] >> accept_tuple, max_steps=2).compile()
    assert loop(one_arg.with_name("step_l"), max_steps=2).compile()
    assert loop(one_arg.with_fallback(lambda: 0), max_steps=2).compile()
    with pytest.raises(FlowDefinitionError, match=r"each\(\) requires"):
        loop([one_arg, ...] >> void_step, max_steps=2).compile()

    def _make_adder(delta: int, *, label: str | None = None) -> Node[[int], int]:
        @node(name=label)
        def _add(x: int) -> int:
            return x + delta

        return _add

    a1, a2 = _make_adder(1), _make_adder(2)
    same_name_flow = a1 >> a2
    compiled_closures = same_name_flow.compile()
    assert set(compiled_closures.node_specs) == {("s0", "@_add"), ("s1", "@_add")}
    assert compiled_closures.node_specs[("s0", "@_add")] is a1.spec
    assert compiled_closures.node_specs[("s1", "@_add")] is a2.spec
    assert same_name_flow.run(10) == 13

    named_closures = _make_adder(3, label="plus3") >> _make_adder(4, label="plus4")
    assert named_closures.run(10) == 17

    reused_fb = a1.with_name("s1") >> a1.with_name("s2").with_fallback(lambda: 0)
    compiled_reused = reused_fb.compile()
    assert set(compiled_reused.node_specs) == {("s0", "@s1"), ("s1", "@s2")}
    assert compiled_reused.node_specs[("s0", "@s1")].fallback is None
    assert compiled_reused.node_specs[("s1", "@s2")].fallback is not None


def test_newcomer_error_messages_and_runtime_guards() -> None:
    @node
    def echo(item: Any) -> Any:
        return item

    def plain_fn(x: int) -> int:
        return x + 1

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

    small_route = route({"a": _emit_label("A"), "b": _emit_label("B")})
    with pytest.raises(
        RoutingError,
        match=r"available keys: 'a', 'b'; add a branch or pass default=\.\.\.",
    ):
        rt.run(small_route, "z")

    large_route = route({f"k{i}": _emit_label(str(i)) for i in range(10)})
    with pytest.raises(RoutingError, match=r"'k0'.*'k7', \.\.\.; add a branch"):
        rt.run(large_route, "missing")

    with pytest.raises(
        ValueError,
        match=r"hint: wrap a single class as \(ConnectionError,\)",
    ):
        RetryPolicy(retry_on=ConnectionError)  # type: ignore[arg-type]

    with pytest.raises(FlowDefinitionError, match=r"plain callable 'plain_fn'.*@node"):
        _ = echo >> plain_fn  # type: ignore[operator]
    with pytest.raises(FlowDefinitionError, match=r"plain callable 'plain_fn'.*@node"):
        rt.run(plain_fn, 1)  # type: ignore[arg-type]


async def test_flow_run_with_and_compiled_cache_serialization() -> None:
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

    def _sync_run_with() -> dict[str, Any]:
        with rt:
            return flow.run_with(
                args=(7,),
                run_id="r-sync",
                metadata={"env": "staging"},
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
        )
    assert async_out == {
        "x": 8,
        "res": "PROD",
        "run_id": "r-async",
        "meta": {"env": "prod"},
    }


def test_compact_flow_repr_all_6_nodes_and_exploding_route_key() -> None:
    @node
    def a(x: int) -> int:
        return x

    @node
    def b(x: int) -> int:
        return x

    @node
    def c(x: int) -> int:
        return x

    a_fb = a.with_fallback(lambda err: err.attempts)
    a_named = a.with_name("step_a")

    assert a.format_expr() == "a"
    assert a_named.format_expr() == "step_a"
    assert a_fb.format_expr() == "a(fallback=...)"
    assert repr(a_named) == "Node('step_a')"
    assert repr(a_fb) == "Node('a', fallback=...)"
    assert repr(a >> b >> c) == "Flow(a >> b >> c)"
    assert repr(a_fb >> b) == "Flow(a(fallback=...) >> b)"
    assert repr(parallel(a, b)) == "Flow(parallel(a, b))"
    assert repr(each(a)) == "Flow(each(a))"
    assert repr(each(a, concurrency=4)) == "Flow(each(a, concurrency=4))"
    assert repr(route({"k": a})) == "Flow(route({'k': a}))"
    assert repr(route({"k": a}, default=b)) == "Flow(route({'k': a, ...: b}))"
    assert repr(loop(a, max_steps=3)) == "Flow(loop(a, max_steps=3))"
    assert (
        repr(loop(a, until=lambda x: x > 0, max_steps=5))
        == "Flow(loop(a, until=..., max_steps=5))"
    )

    class _BadRepr:
        def __repr__(self) -> str:
            raise RuntimeError("repr exploded")

    with pytest.raises(FlowDefinitionError, match="str, int, bool, or Enum"):
        route({_BadRepr(): _emit_label("A")})

    with pytest.raises(RoutingError, match=r"<_BadRepr repr failed>") as err_info:
        Runtime().run(route({"a": _emit_label("A")}), _BadRepr())
    assert err_info.value.node_path == "/$route"
    _ = ErrorRecord.from_exception(ValueError("x"))
