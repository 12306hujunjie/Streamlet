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

from streamlet import (
    ErrorRecord,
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
from streamlet.exceptions import (
    InputValidationError,
    LoopExhaustedError,
    OutputValidationError,
    RoutingError,
)
from streamlet.nodes import Route, structure_hash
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

    with pytest.raises(FlowDefinitionError, match="returned awaitable"):
        bad_sync.run()


@pytest.mark.parametrize("builtin_fn", [int, str, range, dict, getattr, next])
def test_node_decorator_rejects_uninspectable_builtins(builtin_fn: object) -> None:
    with pytest.raises(FlowDefinitionError) as dec_exc:
        node(builtin_fn)  # type: ignore[call-overload]
    assert dec_exc.value.node_name == builtin_fn.__name__  # type: ignore[attr-defined]


def test_dsl_explicit_combinators_guards_and_with_name_reuse() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def add(a: int, b: int) -> int:
        return a + b

    @node
    def record_path(x: int) -> tuple[int, str]:
        return x, current_context().node.path

    assert (parallel(inc, inc) >> add).run(2) == 6
    assert loop(inc, max_steps=2).run(1) == 3

    p1 = record_path.with_name("stage_a")
    p2 = record_path.with_name("stage_b")
    out_a, out_b = parallel(p1, p2).run(5)
    assert out_a == (5, "/p0/@stage_a")
    assert out_b == (5, "/p1/@stage_b")

    with pytest.raises(FlowDefinitionError, match="Expected Flow"):
        _ = inc >> [inc, inc]  # type: ignore[operator]
    with pytest.raises(FlowDefinitionError, match="Expected Flow"):
        _ = inc >> {"a": inc}  # type: ignore[operator]
    with pytest.raises(FlowDefinitionError, match="Expected Flow"):
        _ = inc >> 123  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = inc * 2  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = 2 * inc  # type: ignore[operator]
    with pytest.raises(FlowDefinitionError):
        parallel()  # type: ignore[call-overload]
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
    assert {composed, meta_node} == {composed, meta_node}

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
    flow_int = identity >> route(
        {
            1: _emit_label("one"),
            2: _emit_label("two"),
            ...: _emit_label("default"),
        }
    )
    flow_bool = identity >> route(
        {True: _emit_label("true"), False: _emit_label("false")}
    )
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
        route({None: _emit_label("none")})

    strict_route = route({"vip": _emit_label("VIP")})
    assert strict_route.run("vip") == "VIP"
    assert loop(route({"go": _emit_label("go")}), max_steps=2).run("go") == "go"
    with pytest.raises(RoutingError, match="no branch matching") as route_err:
        (identity >> route({"a": _emit_label("A")})).run("z")
    assert route_err.value.node_path == "/s1/$route"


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
    each_par = each(parallel(inc, inc)).run([1, 2])
    assert each_par == [(2, 2), (3, 3)]
    assert all(type(item) is tuple for item in each_par)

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


async def test_zero_compiler_single_and_tuple_wiring_boundaries() -> None:
    @node
    def src(x: int) -> int:
        return x + 1

    @node
    def zero_arg() -> str:
        return "ignored"

    @node
    def one_arg(x: int) -> int:
        return x * 10

    @node
    def with_default(x: int = 99, y: int = 1) -> tuple[int, int]:
        return (x, y)

    @node
    def varargs(*xs: Any) -> tuple[Any, ...]:
        return xs

    @node
    def kw_catchall(**kwargs: Any) -> dict[str, Any]:
        return kwargs

    @node
    def req_two(a: int, b: int) -> int:
        return a + b

    @node
    def req_kwonly(x: int, *, flag: bool) -> tuple[int, bool]:
        return (x, flag)

    @node
    def opt_kwonly(x: int, *, flag: bool = True) -> tuple[int, bool]:
        return (x, flag)

    @node
    def only_opt_kwonly(*, flag: bool = True) -> bool:
        return flag

    @node
    def returns_native_tuple(x: int) -> tuple[int, int]:
        return (x, x + 1)

    @node
    def take_pair(pair: tuple[int, int]) -> tuple[type[Any], tuple[int, int]]:
        return (type(pair), pair)

    rt = Runtime()
    assert await rt.arun(src >> zero_arg, 5) == "ignored"
    assert await rt.arun(src >> one_arg, 5) == 60
    assert await rt.arun(src >> with_default, 5) == (6, 1)
    assert await rt.arun(src >> varargs, 5) == (6,)
    assert await rt.arun(src >> kw_catchall, 5) == {}
    assert await rt.arun(src >> opt_kwonly, 5) == (6, True)
    assert await rt.arun(src >> only_opt_kwonly, 5) is True

    # Native tuple returned by a plain node is NEVER unpacked
    t_type, t_val = await rt.arun(returns_native_tuple >> take_pair, 5)
    assert t_type is tuple and t_val == (5, 6)
    with pytest.raises(FlowDefinitionError, match="single value"):
        await rt.arun(returns_native_tuple >> req_two, 5)
    with pytest.raises(FlowDefinitionError, match="single value"):
        await rt.arun(src >> req_two, 5)
    with pytest.raises(FlowDefinitionError, match="keyword-only"):
        await rt.arun(src >> req_kwonly, 5)


async def test_zero_compiler_parallel_unpacking_and_unwrap_boundaries() -> None:
    @node
    def br_a(x: int) -> int:
        return x + 1

    @node
    def br_b(x: int) -> int:
        return x * 2

    @node
    def br_c(x: int) -> int:
        return x * x

    @node
    def merge(a: int, b: int, tag: str = "ok") -> tuple[int, int, str]:
        return (a, b, tag)

    @node
    def take_pair(pair: tuple[int, int]) -> tuple[type[Any], tuple[int, int]]:
        return (type(pair), pair)

    @node
    def with_default(x: Any = 99, y: int = 1) -> tuple[Any, int]:
        return (x, y)

    @node
    def varargs(*xs: Any) -> tuple[Any, ...]:
        return xs

    @node
    def one_pos_varargs(first: Any, *rest: Any) -> tuple[Any, tuple[Any, ...]]:
        return (first, rest)

    @node
    def two_pos_varargs(a: int, b: int, *rest: Any) -> tuple[int, int, tuple[Any, ...]]:
        return (a, b, rest)

    @node
    def zero_arg() -> str:
        return "zero"

    @node
    def upper(s: str) -> str:
        return s.upper()

    @node
    def only_opt_kwonly(*, flag: bool = True) -> bool:
        return flag

    rt = Runtime()
    assert await rt.arun(parallel(br_a, br_b) >> merge, 5) == (6, 10, "ok")
    p_type, p_val = await rt.arun(parallel(br_a, br_b) >> take_pair, 5)
    assert p_type is tuple and p_val == (6, 10)
    assert await rt.arun(parallel(br_a, br_b) >> varargs, 5) == (6, 10)
    assert await rt.arun(parallel(br_a, br_b) >> with_default, 5) == ((6, 10), 1)
    assert await rt.arun(parallel(br_a, br_b) >> one_pos_varargs, 5) == ((6, 10), ())
    assert await rt.arun(parallel(br_a, br_b) >> two_pos_varargs, 5) == (6, 10, ())
    assert await rt.arun(parallel(br_a, br_b) >> zero_arg, 5) == "zero"
    assert await rt.arun(parallel(br_a, br_b) >> (merge >> varargs), 5) == (
        (6, 10, "ok"),
    )
    nested_p = await rt.arun(parallel(parallel(br_a, br_b), br_a), 5)
    assert type(nested_p) is tuple and type(nested_p[0]) is tuple
    assert nested_p == ((6, 10), 6)
    assert await rt.arun(parallel(br_a, br_b) >> each(br_b), 5) == [12, 20]
    with pytest.raises(FlowDefinitionError, match=r"cannot accept parallel\(3\)"):
        await rt.arun(parallel(br_a, br_b, br_c) >> merge, 5)

    # Entry parallel 0-arg branch ignores entry args; optional kwonly does not
    assert await rt.arun(parallel(zero_arg, br_a), 5) == ("zero", 6)
    assert await rt.arun(parallel(zero_arg >> upper, br_a), 5) == ("ZERO", 6)
    with pytest.raises(InputValidationError, match="Invalid arguments"):
        await rt.arun(parallel(only_opt_kwonly, br_a), 5)
    with pytest.raises(InputValidationError, match="Invalid arguments"):
        await rt.arun(zero_arg, 5)


async def test_zero_compiler_route_no_pipe_and_loop_parallel_boundaries() -> None:
    @node
    def key_gen(x: int) -> str:
        return "k1" if x > 0 else "k2"

    @node
    def const1() -> int:
        return 10

    @node
    def const2() -> int:
        return 20

    @node
    def req_one(x: int) -> int:
        return x * 2

    @node
    def with_default(x: int = 99) -> int:
        return x

    @node
    def add_two(a: int, b: int) -> int:
        return a + b

    @node
    def step_l(x: int, y: int) -> int:
        return x + y

    @node
    def step_r(x: int, y: int) -> int:
        return y + 1

    @node
    def multi_entry(a: int, b: int = 10) -> int:
        return a + b

    rt = Runtime()
    # Route matched branch receives NO_PIPE; parallel branch unpacks downstream
    assert await rt.arun(key_gen >> route({"k1": with_default}), 1) == 99
    with pytest.raises(FlowDefinitionError, match="no upstream output"):
        await rt.arun(key_gen >> route({"k1": req_one}), 1)
    assert (
        await rt.arun(
            key_gen >> route({"k1": parallel(const1, const2), "k2": const1}) >> add_two,
            1,
        )
        == 30
    )
    with pytest.raises(FlowDefinitionError, match="single value"):
        await rt.arun(
            key_gen >> route({"k1": parallel(const1, const2), "k2": const1}) >> add_two,
            0,
        )
    with pytest.raises(RoutingError):
        await rt.arun(parallel(const1, const2) >> route({"a": const1}))
    assert (
        await rt.arun(
            parallel(const1, const2) >> route({"a": const1}, default=with_default)
        )
        == 99
    )

    # Loop iter 0 uses entry args, iter 1+ uses previous output; until gets native tuple
    assert await rt.arun(loop(multi_entry, max_steps=3), 2, 5) == 27
    until_seen: list[tuple[type[Any], Any]] = []

    async def stop_when(val: Any) -> bool:
        await asyncio.sleep(0)
        until_seen.append((type(val), val))
        return bool(val[0] >= 20)

    loop_par = loop(parallel(step_l, step_r), until=stop_when, max_steps=5)
    out_lp = await rt.arun(loop_par, 3, 7)
    assert out_lp == (27, 10) and type(out_lp) is tuple
    assert until_seen == [(tuple, (10, 8)), (tuple, (18, 9)), (tuple, (27, 10))]
    assert await rt.arun(loop_par >> add_two, 3, 7) == 37
    assert await rt.arun(parallel(const1, const2) >> loop(add_two, max_steps=1)) == 30
    with pytest.raises(FlowDefinitionError, match="single value"):
        await rt.arun(parallel(const1, const2) >> loop(add_two, max_steps=2))


@dataclass
class _DomainQuery:
    step: Any
    label: str = "q"


def test_no_duck_typing_flow_hijack_and_same_name_closures() -> None:
    @node
    def leaf(x: int) -> int:
        return x * 3

    query = _DomainQuery(step=leaf)

    @node
    def return_query() -> _DomainQuery:
        return query

    @node
    def return_query_bad_type() -> int:
        return query  # type: ignore[return-value]

    rt = Runtime()
    assert rt.run(return_query) is query
    with pytest.raises(OutputValidationError):
        rt.run(return_query_bad_type)
    with pytest.raises(FlowDefinitionError, match="Expected Flow"):
        rt.run(query)  # type: ignore[arg-type]

    def _make_adder(delta: int, *, label: str | None = None) -> Node[[int], int]:
        @node(name=label)
        def _add(x: int) -> int:
            return x + delta

        return _add

    assert (_make_adder(1) >> _make_adder(2)).run(10) == 13
    assert (_make_adder(3, label="plus3") >> _make_adder(4, label="plus4")).run(
        10
    ) == 17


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


async def test_flow_run_with_and_cached_hash_serialization() -> None:
    @node
    def read_ctx(x: int) -> dict[str, Any]:
        ctx = current_context()
        return {
            "x": x,
            "run_id": ctx.run_id,
            "meta": dict(ctx.metadata),
        }

    rt = Runtime()
    picklable = wf.double_value >> wf.double_value
    h1 = structure_hash(picklable)
    for cloned in (
        copy.deepcopy(picklable),
        pickle.loads(pickle.dumps(picklable)),
        loads(dumps(picklable)),
    ):
        assert structure_hash(cloned) == h1
    assert await pickle.loads(pickle.dumps(picklable)).arun(2) == 8

    def _sync_run_with() -> dict[str, Any]:
        with rt:
            return read_ctx.run_with(
                args=(7,),
                run_id="r-sync",
                metadata={"env": "staging"},
            )

    assert await anyio.to_thread.run_sync(_sync_run_with) == {
        "x": 7,
        "run_id": "r-sync",
        "meta": {"env": "staging"},
    }
    with rt:
        async_out = await read_ctx.arun_with(
            args=(8,),
            run_id="r-async",
            metadata={"env": "prod"},
        )
    assert async_out == {
        "x": 8,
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


async def test_route_key_passthrough_async_each_parallel_and_bool_int_isolation() -> (
    None
):
    @node
    async def fetch_order(order_id: str) -> dict[str, Any]:
        await anyio.sleep(0.005 if order_id.startswith("VIP") else 0.001)
        return {"id": order_id, "tier": "vip" if order_id.startswith("VIP") else "std"}

    @node
    def handle_vip(order: dict[str, Any]) -> str:
        return f"vip:{order['id']}"

    @node
    def handle_std(order: dict[str, Any]) -> str:
        return f"std:{order['id']}"

    order_flow = fetch_order >> route(
        {"vip": handle_vip, "std": handle_std},
        key=lambda order: order["tier"],
    )
    rt = Runtime()
    batch = await rt.arun(
        each(order_flow, concurrency=4), ["VIP-1", "ORD-2", "VIP-3", "ORD-4"]
    )
    assert batch == ["vip:VIP-1", "std:ORD-2", "vip:VIP-3", "std:ORD-4"]

    async def async_key(order: dict[str, Any]) -> str:
        forced = await current_context().state.get("force_tier")
        return str(forced) if forced else str(order["tier"])

    @node
    async def seed_force(oid: str) -> str:
        await current_context().state.set("force_tier", "vip")
        return oid

    assert (
        await rt.arun(
            seed_force
            >> fetch_order
            >> route({"vip": handle_vip, "std": handle_std}, key=async_key),
            "ORD-9",
        )
        == "vip:ORD-9"
    )

    @node
    def a_plus(x: int) -> int:
        return x + 1

    @node
    def b_mul(x: int) -> int:
        return x * 10

    @node
    def merge_two(a: int, b: int) -> str:
        return f"{a}+{b}"

    @node
    def skip_zero() -> str:
        return "skipped"

    par_route = parallel(a_plus, b_mul) >> route(
        {"big": merge_two, "small": skip_zero},
        key=lambda pair: "big" if pair[1] >= 50 else "small",
    )
    assert await rt.arun(par_route, 5) == "6+50"
    assert await rt.arun(par_route, 2) == "skipped"
    entry_rt = route({"vip": handle_vip, "skip": skip_zero}, key=lambda d: d["tier"])
    assert await rt.arun(entry_rt, {"id": "E1", "tier": "vip"}) == "vip:E1"
    assert await rt.arun(entry_rt, {"id": "E2", "tier": "skip"}) == "skipped"

    bool_only = route({True: _emit_label("T"), False: _emit_label("F")})
    assert await rt.arun(bool_only, True) == "T"
    with pytest.raises(RoutingError):
        await rt.arun(bool_only, 1)
    mixed: Route[str] = Route(
        branches=((True, _emit_label("BOOL")), (1, _emit_label("INT")))
    )
    assert await rt.arun(mixed, True) == "BOOL" and await rt.arun(mixed, 1) == "INT"
    assert "key=..." in repr(route({"a": skip_zero}, key=str))
    assert structure_hash(route({"a": skip_zero}, key=str)) != structure_hash(
        route({"a": skip_zero})
    )
    with pytest.raises(FlowDefinitionError, match="Route key selector"):
        route({"a": skip_zero}, key="not-callable")  # type: ignore[arg-type]


async def test_node_with_options_and_loop_on_exhausted_context() -> None:
    @node(
        tags="cpu", retry=2, timeout=5.0, metadata={"tier": "std"}, fallback=lambda: -1
    )
    def base_step(x: int) -> int:
        return x * 2

    assert base_step.with_options() is base_step
    tuned = base_step.with_options(
        name="fast_step",
        tags={"gpu", "fast"},
        retry=None,
        timeout=1.5,
        metadata={"tier": "fast"},
    )
    assert tuned.name == "fast_step" and tuned.tags == frozenset({"gpu", "fast"})
    assert tuned.retry is None and tuned.timeout == 1.5
    assert tuned.metadata["tier"] == "fast" and tuned.fallback is base_step.fallback
    assert base_step.with_options(retry=4).retry == RetryPolicy(max_attempts=4)
    assert dict(base_step.with_options(metadata=None).metadata) == {}

    @node
    def inc(x: int) -> int:
        return x + 1

    rt = Runtime()
    seen_paths: list[str] = []

    async def async_until(v: int) -> bool:
        ctx = current_context()
        seen_paths.append(ctx.node.path)
        target = await ctx.state.get("target", 3)
        return v >= int(target)

    @node
    async def seed_target(x: int) -> int:
        await current_context().state.set("target", 4)
        return x

    assert (
        await rt.arun(
            seed_target
            >> loop(inc, until=async_until, max_steps=10, on_exhausted="raise"),
            1,
        )
        == 4
    )
    assert seen_paths == ["/s1/i0/$loop", "/s1/i1/$loop", "/s1/i2/$loop"]

    exhaust_flow = loop(
        inc,
        until=lambda v: v >= 100 and current_context().run_id == "r-ex",
        max_steps=3,
        on_exhausted="raise",
    )
    assert "on_exhausted='raise'" in repr(exhaust_flow)
    assert structure_hash(exhaust_flow) != structure_hash(
        loop(inc, until=lambda v: v >= 100, max_steps=3, on_exhausted="return")
    )
    with pytest.raises(LoopExhaustedError, match="max_steps=3") as loop_err:
        await rt.arun_with(exhaust_flow, args=(0,), run_id="r-ex")
    assert loop_err.value.max_steps == 3 and loop_err.value.last_value == 3
    assert loop_err.value.node_path == "/$loop"

    with pytest.raises(FlowDefinitionError, match="requires an 'until' predicate"):
        loop(inc, max_steps=3, on_exhausted="raise")
    with pytest.raises(FlowDefinitionError, match="on_exhausted must be"):
        loop(inc, until=bool, max_steps=3, on_exhausted="skip")  # type: ignore[arg-type]
