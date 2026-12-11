"""Tests for Flow DAG DSL operators, execution modes, loops, and Mermaid output."""

from __future__ import annotations

import asyncio
import inspect
import pickle
import time
from typing import Any

import pytest

from streamlet import Engine, Flow, GraphSpec, Result, WiringError, loop, node
from streamlet.ir import ParallelVertex
from tests.conftest import (
    Order,
    add_ten,
    async_add_ten,
    async_double,
    double,
    to_string,
)


def test_sequential_flattening_and_node_reuse() -> None:
    flow_a = double >> add_ten >> to_string
    flow_b = add_ten >> double >> to_string

    assert flow_a(5) == "result:20"
    assert flow_b(5) == "result:30"
    assert flow_a.run(3) == "result:16"
    assert asyncio.run(flow_a.arun(3)) == "result:16"
    assert "Flow(name=" in repr(flow_a)


async def test_mixed_sync_async_sequential_and_adaptive_call() -> None:
    flow = double >> async_add_ten >> async_double >> to_string

    coro = flow(4)
    assert inspect.iscoroutine(coro)
    assert await coro == "result:36"
    assert await flow.arun(4) == "result:36"

    with pytest.raises(RuntimeError, match="await engine.arun"):
        flow.run(4)


async def test_homogeneous_and_heterogeneous_parallel_branches() -> None:
    @node
    async def branch_a(x: int) -> int:
        await asyncio.sleep(0.05)
        return x + 1

    @node
    async def branch_b(x: int) -> int:
        await asyncio.sleep(0.05)
        return x + 2

    @node
    def sync_branch(x: int) -> str:
        time.sleep(0.05)
        return f"v={x}"

    @node
    def sum_all(items: list[int]) -> int:
        return sum(items)

    @node
    def merge_hetero(branch_a: int, sync_branch: str) -> str:
        return f"{sync_branch}:{branch_a}"

    homo_flow = double >> [branch_a, branch_b] >> sum_all
    start = time.monotonic()
    assert await homo_flow.arun(10) == (21 + 22)
    # Concurrent branches must finish well under sequential 0.1s
    assert time.monotonic() - start < 0.09

    mixed_flow = double >> [branch_a, sync_branch] >> merge_hetero
    start = time.monotonic()
    assert await mixed_flow.arun(5) == "v=10:11"
    assert time.monotonic() - start < 0.09


def test_asymmetric_parallel_subflows_and_rrshift() -> None:
    @node
    def left_a(x: int) -> int:
        return x + 1

    @node
    def left_b(x: int) -> int:
        return x * 10

    @node
    def right_c(y: int) -> int:
        return y - 3

    @node
    def combine(items: list[int]) -> tuple[int, int]:
        return items[0], items[1]

    # [a >> b, c] >> combine exercises Flow.__rrshift__ and asymmetric sub-flows
    flow = [left_a >> left_b, right_c] >> combine
    assert flow(x=4, y=10) == (50, 7)

    # list >> Node.__rrshift__
    flow_node_rhs = [async_double, async_add_ten] >> combine
    assert flow_node_rhs(x=6) == (12, 16)

    with pytest.raises(WiringError, match="cannot be empty"):
        _ = [] >> combine


def test_conditional_routing_cross_layer_domain_and_post_join() -> None:
    @node
    def create_order(order_id: str, amount: float, tier: str) -> Order:
        return Order(order_id=order_id, amount=amount, tier=tier)

    @node
    def classify(order: Order) -> str:
        return order.tier

    @node
    def apply_vip(order: Order) -> float:
        return round(order.amount * 0.8, 2)

    @node
    def mark_vip(discounted: float) -> str:
        return f"vip:{discounted}"

    @node
    def apply_std(order: Order) -> str:
        return f"std:{order.amount}"

    @node
    def finalize(order: Order, label: str) -> str:
        return f"{order.order_id}->{label}"

    # Multi-step branch sub-flow + default ellipsis branch + post-branch join
    flow = (
        create_order
        >> classify
        >> {
            "vip": apply_vip >> mark_vip,
            ...: apply_std,
        }
        >> finalize
    )

    assert flow(order_id="O1", amount=100.0, tier="vip") == "O1->vip:80.0"
    assert flow(order_id="O2", amount=50.0, tier="regular") == "O2->std:50.0"


def test_conditional_routing_errors() -> None:
    @node
    def route_key(flag: str) -> str:
        return flag

    @node
    def handle_ok() -> str:
        return "ok"

    no_default = route_key >> {"yes": handle_ok}
    assert no_default("yes") == "ok"
    with pytest.raises(LookupError, match="No route matched key 'no'"):
        no_default("no")

    with pytest.raises(WiringError, match="cannot be empty"):
        _ = route_key >> {}

    with pytest.raises(WiringError, match="requires an upstream step"):
        _ = {"yes": handle_ok} >> route_key


def test_repeat_multiplication_and_bounded_loop() -> None:
    @node
    def inc(n: int) -> int:
        return n + 1

    @node
    def scale(n: int) -> int:
        return n * 2

    @node
    async def done_at_ten(val: int) -> bool:
        return val >= 10

    assert (inc * 4)(1) == 5
    assert (4 * inc)(1) == 5

    multi_step_loop = loop(inc >> scale, max_steps=5, until=lambda v: v >= 10)
    # iter 1: (1+1)*2 = 4; iter 2: (4+1)*2 = 10 -> stops early
    assert multi_step_loop(1) == 10

    node_until_loop = loop(inc >> scale, max_steps=5, until=done_at_ten)
    assert node_until_loop(1) == 10

    chained_loop = inc >> loop(scale, max_steps=3) >> to_string
    # 1 -> inc -> 2 -> scale*3 -> 16 -> "result:16"
    assert chained_loop(1) == "result:16"

    with pytest.raises(ValueError, match="repeat count must be >= 1"):
        _ = inc * 0
    with pytest.raises(TypeError, match="repeat count must be an int"):
        _ = inc * True  # type: ignore[operator]
    with pytest.raises(ValueError, match="max_steps must be >= 1"):
        loop(inc, max_steps=0)
    with pytest.raises(TypeError, match="until must be"):
        loop(inc, max_steps=2, until=123)  # type: ignore[arg-type]


async def test_try_isolation_vs_fail_fast_sibling_cancellation() -> None:
    cancelled = asyncio.Event()
    started = asyncio.Event()

    @node
    async def boom() -> int:
        await started.wait()
        raise ValueError("branch exploded")

    @node
    async def slow_sibling() -> int:
        started.set()
        try:
            await asyncio.sleep(5.0)
            return 100
        except asyncio.CancelledError:
            cancelled.set()
            raise

    @node
    async def ok_sibling() -> int:
        await asyncio.sleep(0.01)
        return 42

    @node
    def summarize(
        boom: Result[int], ok_sibling: int
    ) -> tuple[bool, Exception | None, int]:
        return boom.ok, boom.error, ok_sibling

    # With .try_(), failure is isolated into Result and sibling succeeds
    isolated = [boom.try_(), ok_sibling] >> summarize
    started.set()
    ok_flag, err, sibling_val = await isolated.arun()
    assert ok_flag is False
    assert isinstance(err, ValueError)
    assert sibling_val == 42

    # Without .try_(), fail-fast cancels slow sibling immediately
    started.clear()
    cancelled.clear()
    fail_fast = double >> [boom, slow_sibling]
    with pytest.raises(ValueError, match="branch exploded"):
        await fail_fast.arun(1)
    assert cancelled.is_set()

    # Multi-node Flow.try_() isolates failure across the whole sub-flow
    multi_try = (double >> boom).try_()
    res = await multi_try.arun(3)
    assert isinstance(res, Result)
    assert res.ok is False
    assert isinstance(res.error, ValueError)

    # Multi-node Flow.try_() success path and ParallelVertex.try_() failure isolation
    multi_ok = (double >> add_ten).try_()
    assert (await multi_ok.arun(5)).unwrap() == 20
    par_try = (double >> [boom, ok_sibling]).try_()
    assert (await par_try.arun(2)).ok is False


def test_flow_bind_mermaid_and_pickle_guard() -> None:
    @node(tags=["cpu", "fp16"])
    def step_a(x: int, factor: int) -> int:
        return x * factor

    @node
    def check(val: int) -> str:
        return "high" if val > 10 else "low"

    @node
    def hi() -> str:
        return "H"

    @node
    def lo() -> str:
        return "L"

    @node
    def join(hi: Result[str] | None = None, lo: str | None = None) -> str:
        return hi.unwrap() if hi is not None else (lo or "")

    base = step_a >> check >> {"high": hi.try_(), ...: lo}
    bound = base.bind(factor=3)
    extended = bound >> join

    assert list(inspect.signature(bound).parameters) == ["x"]
    assert extended(5) == "H"
    assert extended(2) == "L"
    # Unbound base still accepts factor (branch returns Result[str] from hi.try_())
    base_res = base(x=2, factor=10)
    assert isinstance(base_res, Result)
    assert base_res.unwrap() == "H"

    with pytest.raises(WiringError, match="unknown parameter"):
        base.bind(missing=1)

    parallel_mermaid = (step_a >> [hi, lo]).to_mermaid()
    assert parallel_mermaid.startswith("flowchart TD")
    assert "subgraph" in parallel_mermaid
    assert '["parallel"]' in parallel_mermaid

    branch_mermaid = extended.to_mermaid()
    assert branch_mermaid.startswith("flowchart TD")
    assert "@cpu @fp16" in branch_mermaid
    assert "try" in branch_mermaid
    assert "|\"'high'\"|" in branch_mermaid
    assert '|"default"|' in branch_mermaid

    loop_mermaid = (double * 3).to_mermaid()
    assert "loop max 3" in loop_mermaid

    with pytest.raises(TypeError, match="not pickle-serializable"):
        pickle.dumps(extended)


async def test_flow_operators_and_edge_cases() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def to_txt(x: int) -> str:
        return f"v={x}"

    @node
    def merge_pair(inc: int, to_txt: str) -> str:
        return f"{inc}:{to_txt}"

    # Flow * n and n * Flow
    chain_flow = inc >> double
    assert await (chain_flow * 2)(1) == 10  # ((1+1)*2+1)*2
    assert await (2 * chain_flow)(1) == 10

    # [a, b] >> Flow (Flow.__rrshift__)
    right_flow = merge_pair >> node(lambda s: f"[{s}]", name="wrap")
    assert await ([inc, to_txt] >> right_flow).arun(3) == "[4:v=3]"

    # Single-vertex Flow.try_() and heterogeneous parallel Flow.try_()
    assert (await inc._to_flow().try_()(5)).unwrap() == 6
    hetero_try = (inc >> [double, to_txt]).try_()
    hetero_res = await hetero_try.arun(4)
    assert isinstance(hetero_res, Result)
    assert hetero_res.ok is True

    # Invalid pipe target & invalid loop max_steps type
    with pytest.raises(TypeError, match="Expected Node, Flow, or list"):
        _ = inc >> 42  # type: ignore[operator]
    with pytest.raises(TypeError, match="max_steps must be an int"):
        loop(inc, max_steps=True)  # type: ignore[arg-type]


def test_domain_loop_carry_over_and_multinode_try_piping() -> None:
    from pydantic import BaseModel

    class LoopState(BaseModel):
        n: int

    @node
    def init_state(start: int = 1) -> LoopState:
        return LoopState(n=start)

    @node
    def inc_state(state: LoopState) -> LoopState:
        return LoopState(n=state.n + 1)

    # Fix #3: upstream Domain producer >> loop(step) carries over updated State
    looped = init_state >> loop(inc_state, max_steps=3)
    assert looped(1) == LoopState(n=4)

    early = init_state >> loop(inc_state, max_steps=5, until=lambda s: s.n >= 3)
    assert early(1) == LoopState(n=3)

    # Fix #5: multi-node (a >> b).try_() >> c preserves Result[T] across _pipe_graphs
    @node
    def step_pos(x: int) -> int:
        return x + 1

    @node
    def may_bomb(x: int) -> int:
        if x < 0:
            raise ValueError("negative")
        return x * 10

    @node
    def format_res(res: Result[int]) -> str:
        return f"ok:{res.unwrap()}" if res.ok else f"err:{res.error}"

    piped_try = (step_pos >> may_bomb).try_() >> format_res
    assert piped_try(2) == "ok:30"
    assert piped_try(-5) == "err:negative"


def test_opus_review_regressions_s1_s2_s3_t4() -> None:
    from streamlet import Engine

    # S1: Flow.bind() and .with_engine() propagate across composition
    @node
    def src(x: int) -> int:
        return x * 2

    @node
    def a2(x: int) -> int:
        return x + 1

    @node
    def b_with_k(a2: int, k: int = 5) -> int:
        return a2 * k

    bound_tail = (a2 >> b_with_k).bind(k=100)
    assert (src >> bound_tail)(5) == 1100  # (5*2 + 1) * 100
    assert bound_tail(5) == 600
    assert loop(bound_tail, max_steps=1)(5) == 600
    assert list(inspect.signature(loop(bound_tail, max_steps=1)).parameters) == ["x"]

    custom_eng = Engine(max_steps=50)
    other_eng = Engine(max_steps=50)
    composed_eng_flow = src >> bound_tail.with_engine(custom_eng)
    assert composed_eng_flow.engine is custom_eng
    with pytest.raises(WiringError, match="different Engine instances"):
        _ = src.with_engine(custom_eng) >> bound_tail.with_engine(other_eng)

    # S2: loop carry-over does not clobber flow input for downstream nodes
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def g_after_loop(v: int, x: int = 100) -> tuple[int, int]:
        return v, x

    assert (loop(inc, max_steps=3) >> g_after_loop)(x=1) == (4, 1)

    # S3: Flow.try_() isolates failures on loop() and * n flows
    @node
    def boom(x: int) -> int:
        raise ValueError(f"boom:{x}")

    loop_try = loop(boom, max_steps=2).try_()
    res_loop = loop_try(1)
    assert isinstance(res_loop, Result) and res_loop.ok is False
    assert isinstance(res_loop.error, ValueError)

    mul_try = (boom * 2).try_()
    res_mul = mul_try(1)
    assert isinstance(res_mul, Result) and res_mul.ok is False

    # T4: unhashable route key raises explicit LookupError
    @node
    def emit_list_key() -> list[int]:
        return [1, 2]

    @node
    def fallback_ok() -> str:
        return "ok"

    unhashable_route = emit_list_key >> {"a": fallback_ok}
    with pytest.raises(LookupError, match="Unhashable route key"):
        unhashable_route()


def test_opus_review_regression_s7_flow_bind_on_loop_carry_input() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def add_k(x: int, k: int) -> int:
        return x + k

    @node
    def g(v: int, x: int = 100) -> tuple[int, int]:
        return v, x

    @node
    def seed() -> str:
        return "unrelated-carrier"

    bound_single = loop(inc, max_steps=3).bind(x=1)
    assert list(inspect.signature(bound_single).parameters) == []
    assert bound_single() == loop(inc, max_steps=3)(x=1) == 4

    assert loop(inc >> inc, max_steps=2).bind(x=1)() == 5
    assert (loop(inc, max_steps=3) >> g).bind(x=1)() == (4, 1)
    assert (seed >> loop(inc, max_steps=3).bind(x=1))() == 4
    assert loop(add_k.bind(k=10), max_steps=3).bind(x=1)() == 31
    assert loop(loop(inc, max_steps=2), max_steps=3).bind(x=1)() == 7

    # Node-level bind keeps constant x=1 across every iteration
    assert loop(inc.bind(x=1), max_steps=3)() == 2


def test_step1_map_bind_self_contained_and_isolation() -> None:
    @node
    def sq(x: int) -> int:
        return x * x

    @node
    def total(vals: list[int]) -> int:
        return sum(vals)

    @node
    def step1(x: int) -> int:
        return x + 1

    @node
    def step2(step1: int, k: int) -> int:
        return step1 * k

    bound_sq = sq.map().bind(x=[1, 2, 3])
    assert list(inspect.signature(bound_sq).parameters) == []
    assert bound_sq() == [1, 4, 9]

    bound_total = (sq.map() >> total).bind(x=[1, 2, 3])
    assert list(inspect.signature(bound_total).parameters) == []
    assert bound_total() == 14

    bound_subflow_map = (step1 >> step2).map(over="x").bind(x=[1, 2], k=10)
    assert list(inspect.signature(bound_subflow_map).parameters) == []
    assert bound_subflow_map() == [20, 30]

    # Downstream x: int stays independently hoisted after bound mapped sequence
    @node
    def add_x_named(sq: list[int], x: int) -> int:
        return sum(sq) + x

    @node
    def add_x_default(vals: list[int], x: int = 0) -> int:
        return sum(vals) + x

    chained_named = sq.map().bind(x=[1, 2, 3]) >> add_x_named
    assert list(inspect.signature(chained_named).parameters) == ["x"]
    assert chained_named(10) == 24

    chained_default = sq.map().bind(x=[1, 2, 3]) >> add_x_default
    assert list(inspect.signature(chained_default).parameters) == ["x"]
    assert chained_default(10) == 24

    # Non-iterable bound sequence raises TypeError at execution
    with pytest.raises(TypeError, match="requires an Iterable"):
        sq.map().bind(x=123)()


def test_step1_loop_routing_parallel_entry_and_nested_binds() -> None:
    from pydantic import BaseModel

    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def dec(x: int) -> int:
        return x - 1

    @node
    def on_four() -> str:
        return "four"

    @node
    def on_other(inc: int) -> str:
        return f"other:{inc}"

    # Bug A: conditional routing immediately after loop() and * n
    routed_loop = loop(inc, max_steps=3) >> {4: on_four, ...: on_other}
    routed_mul = (inc * 3) >> {4: on_four, ...: on_other}
    assert routed_loop(1) == "four"
    assert routed_loop(5) == "other:8"
    assert routed_mul(1) == "four"
    assert routed_mul(5) == "other:8"

    # Bug B: parallel-entry loop carry-over
    @node
    def left(x: int) -> int:
        return x + 1

    @node
    def right(x: int) -> int:
        return x * 2

    @node
    def combine(left: int, right: int) -> int:
        return left + right

    @node
    def seed_one() -> int:
        return 1

    par_loop = ([left, right] >> combine) * 2
    assert par_loop(1) == 13
    assert par_loop.bind(x=1)() == 13
    assert (seed_one >> par_loop)() == 13

    # Bug C: loop with inner conditional router + Domain router inside loop
    @node
    def step_router(x: int) -> str:
        return "even" if x % 2 == 0 else "odd"

    routed_body_loop = loop(step_router >> {"even": inc, "odd": dec}, max_steps=3)
    assert routed_body_loop(x=2) == 3
    assert routed_body_loop.bind(x=2)() == 3

    class LoopDomain(BaseModel):
        n: int

    @node
    def dom_router(state: LoopDomain) -> str:
        return "low" if state.n < 2 else "high"

    @node
    def dom_up(state: LoopDomain) -> LoopDomain:
        return LoopDomain(n=state.n + 2)

    @node
    def dom_down(state: LoopDomain) -> LoopDomain:
        return LoopDomain(n=state.n - 1)

    dom_loop = loop(dom_router >> {"low": dom_up, "high": dom_down}, max_steps=2)
    assert dom_loop(LoopDomain(n=1)) == LoopDomain(n=2)
    assert dom_loop.bind(state=LoopDomain(n=1))() == LoopDomain(n=2)

    # Nested loop bind semantics: outer bind carries across outer steps;
    # closed inner 0-arg bind repeats identically each outer step
    assert (loop(inc, max_steps=2) * 3).bind(x=1)() == 7
    assert (loop(inc, max_steps=2).bind(x=1) * 3)() == 3


def test_l1_loop_carry_order_independence_and_disambiguation() -> None:
    @node
    def add_xk(x: int, k: int) -> int:
        return x + k

    @node
    def add_kx(k: int, x: int) -> int:
        return x + k

    for fn in (add_xk, add_kx):
        with pytest.raises(WiringError, match="Ambiguous loop carry"):
            loop(fn, max_steps=3)(x=1, k=10)

        with pytest.raises(WiringError, match="Ambiguous loop carry"):
            loop(fn, max_steps=3).bind(x=1, k=10)

        # Disambiguating constant k first makes both parameter orders work identically
        assert loop(fn, max_steps=3).bind(k=10)(1) == 31
        assert loop(fn, max_steps=3).bind(k=10).bind(x=1)() == 31

    # Required-param narrowing & PipeSource priority over default parameter
    @node
    def step_with_default(step_size: int = 1, *, x: int) -> int:
        return x + step_size

    @node
    def seed_one() -> int:
        return 1

    assert loop(step_with_default, max_steps=3)(x=1) == 4
    assert (seed_one >> loop(step_with_default, max_steps=3))() == 4

    # Two optional params without disambiguation raise WiringError; binding one works
    @node
    def both_opt(a: int = 1, b: int = 2) -> int:
        return a + b

    with pytest.raises(WiringError, match="Ambiguous loop carry"):
        loop(both_opt, max_steps=2)()
    assert loop(both_opt, max_steps=2).bind(b=10)(1) == 21

    # Ambiguous ParallelVertex entry carry raises WiringError until disambiguated
    @node
    def left_a(a: int) -> int:
        return a + 1

    @node
    def right_b(b: int) -> int:
        return b * 2

    @node
    def merge_ab(left_a: int, right_b: int) -> int:
        return left_a + right_b

    par_ambig = ([left_a, right_b] >> merge_ab) * 2
    with pytest.raises(WiringError, match="Ambiguous loop carry"):
        par_ambig(a=1, b=10)
    assert par_ambig.bind(b=10)(1) == 43  # iter1: (1+1)+20=22; iter2: (22+1)+20=43


def _par(*steps: Any, name: str = "parallel") -> Flow[Any]:
    bgs = tuple(s.graph if isinstance(s, Flow) else s._to_flow().graph for s in steps)
    return Flow.from_graph(
        GraphSpec({"p1": ParallelVertex("p1", bgs)}, (), "p1", ("p1",), name)
    )


@node
def _inc(x: int) -> int:
    return x + 1


@node
def _boom(x: int) -> int:
    if x < 0:
        raise ValueError(f"neg:{x}")
    return x * 10


@node
def _mk_ord(x: int, oid: str = "o1") -> Order:
    return Order(order_id=oid, amount=float(x))


def test_scope_try_compositions_node_names_and_nested_try() -> None:
    def_ord, mk_b = Order(order_id="def", amount=7.0), _mk_ord.bind(oid="o2")

    @node
    def fmt(res: Result[Any]) -> str:
        v = res.unwrap() if res.ok else res.error
        return f"{'ok' if res.ok else 'err'}:{res.node_name}:{v}"

    @node
    def rec_list(res: Result[list[int]]) -> str:
        v = res.unwrap() if res.ok else res.error
        return f"{'ok' if res.ok else 'err'}:{res.node_name}:{v}"

    @node
    def read_ord(cs: Result[Any], o: Order = def_ord) -> tuple[bool, float]:
        return cs.ok, o.amount

    bg = _boom._to_flow().graph
    cs_g = GraphSpec(
        bg.vertices, bg.transitions, bg.entry_id, bg.output_vertex_ids, "cs"
    )
    stry = Flow.from_graph(cs_g).try_()
    assert "[try]" in stry.to_mermaid() and (stry >> fmt)(3) == "ok:cs:30"
    assert (double >> stry >> fmt)(-1) == "err:cs:neg:-2"
    assert ([stry, _mk_ord.bind(oid="p")] >> read_ord)(-1) == (False, -1.0)
    assert ((double >> _boom).try_() >> fmt)(-2) == "err:double>>_boom:neg:-4"
    assert ((double >> _boom).try_() >> fmt)(2) == "ok:double>>_boom:40"

    rmap = _boom.map().try_() >> rec_list
    assert rmap([2, -1]) == "err:_boom:neg:-1"
    assert (_inc.map() >> rmap)([1, -4]) == "err:_boom:neg:-3"
    assert asyncio.run(rmap.arun([2, 4])) == "ok:_boom:[20, 40]"
    f_rmap = (double >> _boom).map().try_() >> rec_list
    assert f_rmap([1, -2]) == "err:double>>_boom:neg:-4"

    phg = _par(double, add_ten, name="hg").try_() >> rec_list
    phet = _par(double, to_string, name="het").try_() >> fmt
    assert (_par(add_ten, _boom).try_() >> rec_list)(-1) == "err:parallel:neg:-1"
    assert asyncio.run(phg.arun(5)) == "ok:hg:[10, 15]"
    with pytest.raises(WiringError, match="Cannot pipe output"):
        _ = _par(double, add_ten).try_() >> add_ten
    assert (_par(to_string, _boom).try_() >> fmt)(-2) == "err:parallel:neg:-2"
    assert asyncio.run(phet.arun(4)) == "ok:het:result:4"

    @node
    def use_hetero_ord(res: Result[Order]) -> float:
        return res.unwrap().amount

    @node
    def use_homo_ord(res: Result[list[Order]]) -> list[float]:
        return [o.amount for o in res.unwrap()]

    assert (_par(to_string, _mk_ord).try_() >> use_hetero_ord)(15) == 15.0
    assert (_par(_mk_ord, mk_b).try_() >> use_homo_ord)(4) == [4.0, 4.0]
    p_fail = _par(_mk_ord.bind(x=99), _boom.bind(x=-1))
    p_ok = _par(_mk_ord.bind(x=99), double.bind(x=2))
    assert (mk_b.bind(x=1) >> p_fail.try_() >> read_ord)() == (False, 1.0)
    assert (p_ok.try_() >> read_ord)() == (True, 7.0)
    assert loop(_boom, max_steps=2).try_()(-1).node_name == "loop(_boom*2)"

    for nested in (_boom.try_()._to_flow().try_(), _boom._to_flow().try_().try_()):
        assert (nested >> fmt)(-1).startswith("ok:")
        assert isinstance(Engine().run(nested, -1).unwrap().error, ValueError)
        assert Engine().run(nested, 3).unwrap().unwrap() == 30


def test_scope_bind_lexical_scoping_and_loop_disambiguation() -> None:
    zero_ord = Order(order_id="d", amount=0.0)
    bound_ord = Order(order_id="b", amount=10.0)

    @node
    def add_outer_x(val: int, x: int = 0) -> int:
        return val + x

    base = _inc >> double
    assert base.bind() is base and (add_ten.bind(x=90) >> base.bind(x=2))() == 6
    piped_after = base.bind(x=2) >> add_outer_x
    assert list(inspect.signature(piped_after).parameters) == ["x"]
    assert piped_after(10) == 16

    outer_k, inner_k = node(lambda: 999, name="k"), node(lambda: 40, name="k")

    @node
    def use_k(v: Any = 0, *, k: int) -> tuple[Any, int]:
        return v, k

    assert (outer_k >> use_k._to_flow().bind(k=10) >> use_k)() == ((999, 10), 999)
    assert (outer_k >> (use_k >> inner_k >> use_k).bind(k=10))()[1] == 40

    @node
    def read_cfg(cfg: Order) -> float:
        return cfg.amount

    @node
    def inner_ord(v: float) -> Order:
        return Order(order_id="in", amount=v + 5.0)

    @node
    def check_ord(v: float, o: Order = zero_ord) -> tuple[float, float]:
        return v, o.amount

    bread = read_cfg._to_flow().bind(cfg=bound_ord)
    assert (bread >> check_ord)() == (10.0, 0.0)
    assert (_mk_ord.bind(x=999) >> bread >> check_ord)() == (10.0, 999.0)
    idom = (read_cfg >> inner_ord >> read_cfg).bind(cfg=bound_ord)
    assert (_mk_ord.bind(x=999) >> idom)() == 15.0

    @node
    def add_xk(x: int, k: int) -> int:
        if x < 0:
            raise ValueError("neg")
        return x + k

    with pytest.raises(WiringError, match="Ambiguous loop carry"):
        loop(add_xk, max_steps=3).bind(x=1, k=10)
    assert loop(add_xk, max_steps=3).bind(k=10).bind(x=1)() == 31
    t_bound = (loop(add_xk, max_steps=3).try_()).bind(k=10)
    assert t_bound(1).unwrap() == 31 and t_bound.bind(x=1)().unwrap() == 31
    assert t_bound(-5).ok is False
    assert (loop(_inc, max_steps=2) * 3).bind(x=1)() == 7
    assert (loop(_inc, max_steps=2).bind(x=1) * 3)() == 3
    ploop = add_ten >> (_inc * 2)
    assert ploop.run(0) == 12 and ploop.try_().run(0).unwrap() == 12
    assert ploop.bind(x=0).run() == 12


def test_mutable_bind_and_default_deep_isolation() -> None:
    from typing import NamedTuple

    from pydantic import BaseModel

    class Bag(BaseModel):
        items: list[int] = []

    class PairNT(NamedTuple):
        tags: list[str]

    shared, def_dict, def_bag, def_list = ["init"], {"s": 1}, Bag(), []
    opt_bag, raw_nt, def_tup = Bag(items=[5]), PairNT(tags=["seed"]), (["t"], 1)

    @node
    def push_tag(buf: list[str], tag: str = "a") -> list[str]:
        buf.append(tag)
        return list(buf)

    @node
    def push_defs(
        x: int,
        buf: list[int] = def_list,
        bag: Bag = def_bag,
        d: dict[str, int] = def_dict,
    ) -> Bag:
        buf.append(x)
        bag.items.append(x)
        d["s"] += x
        return Bag(items=[*buf, *bag.items, d["s"]])

    @node
    def mut_nt(
        p: PairNT, tag: str = "a", t: tuple[list[str], int] = def_tup
    ) -> list[str]:
        p.tags.append(tag)
        t[0].append(tag)
        return [*p.tags, *t[0]]

    par_list = _par(push_tag, push_tag.bind(tag="b")).bind(buf=shared)
    assert par_list() == [["init", "a"], ["init", "b"]]
    assert asyncio.run(par_list.arun()) == [["init", "a"], ["init", "b"]]
    assert loop(push_tag, max_steps=2).bind(buf=shared)() == ["init", "a", "a"]
    assert push_tag.bind(buf=shared)() == ["init", "a"] and shared == ["init"]
    assert push_defs(1).items == [1, 1, 2]
    assert asyncio.run(push_defs._to_flow().arun(2)).items == [2, 2, 3]
    assert def_list == [] and def_bag.items == [] and def_dict == {"s": 1}
    par_nt = _par(mut_nt, mut_nt.bind(tag="b")).bind(p=raw_nt)
    assert par_nt() == [["seed", "a", "t", "a"], ["seed", "b", "t", "b"]]
    assert raw_nt.tags == ["seed"] and def_tup == (["t"], 1)

    @node
    def join_opt(b: Bag = opt_bag) -> list[int]:
        b.items.append(1)
        return list(b.items)

    @node
    def sub_def() -> Flow[Bag]:
        return push_defs.bind(x=9)._to_flow()

    arms_b = {"result:1": push_defs.bind(x=5), ...: to_string.bind(x=0)}
    opt_flow = to_string >> arms_b >> join_opt
    assert opt_flow(0) == [5, 1] and opt_flow(1) == [5, 5, 6, 1]
    assert opt_bag.items == [5] and sub_def.run().items == [9, 9, 10]


def test_codex_fixes_varargs_bind_predicates_generics_and_domain_joins() -> None:
    import collections.abc
    import typing

    from streamlet.wiring import is_type_compatible

    @node
    def fmt_kw(x: int, *args: int, **kw: Any) -> dict[str, Any]:
        kw.setdefault("meta", []).append(x)
        return {"x": x, "args": args, "kw": dict(kw)}

    tpl_meta = [0]
    bkw = fmt_kw.bind(tag="hi", kw="nk", args="na", meta=tpl_meta)
    assert bkw(1, 2)["args"] == (2,) and (double >> bkw)(4)["x"] == 8
    assert bkw.run(3)["kw"] == {"tag": "hi", "kw": "nk", "args": "na", "meta": [0, 3]}
    assert [d["x"] for d in bkw.map()([5, 6])] == [5, 6] and tpl_meta == [0]
    with pytest.raises(TypeError, match="multiple values for bound keyword"):
        bkw(1, tag="override")

    l_list, l_dict = getattr(typing, "List"), getattr(typing, "Dict")  # noqa: B009
    for s, t in (
        (l_list[int], l_list),
        (l_dict[str, int], l_dict),
        (list[int], collections.abc.Sequence),
        (list[int], collections.abc.Iterable),
        (dict[str, int], collections.abc.Mapping),
    ):
        assert is_type_compatible(s, t)
    for s, t in ((list[int], list[str]), (list[int], dict), (bool, int)):
        assert not is_type_compatible(s, t)

    @node
    async def pred(val: int, /, lim: int, seen: list[int], lt: bool = False) -> bool:
        seen.append(val)
        return len(seen) == 1 and (val < lim if lt else val >= lim)

    seen_p: list[int] = []
    assert (
        asyncio.run(
            loop(_inc, max_steps=9, until=pred.bind(lim=3, seen=seen_p)).arun(0)
        )
        == 3
    )
    assert (
        loop(_inc, max_steps=9, until=_inc >> node(lambda v: v >= 5, name="g5"))(0) == 4
    )
    bg = _inc._to_flow().graph
    cyc_g = bg.with_back_edge(
        bg.entry_id, bg.entry_id, when=pred.bind(lim=3, seen=seen_p, lt=True)
    )
    assert Engine().run(cyc_g, 0) == 3 and seen_p == []

    def_dom, seed0 = Order(order_id="d", amount=1.0), Order(order_id="c", amount=0.0)

    @node
    def nop_void() -> None:
        return None

    @node
    def finish_join(x: int, dom: Order = def_dom) -> float:
        return x + dom.amount

    joined = (
        to_string
        >> {"result:5": _mk_ord.bind(x=10, oid="a"), ...: nop_void}
        >> finish_join
    )
    assert list(inspect.signature(joined).parameters) == ["x"]
    assert joined(5) == 15.0 and joined(-5) == -4.0

    @node
    def classify(s: Order) -> str:
        return "even" if int(s.amount) % 2 == 0 else "odd"

    @node
    def bump_ord(s: Order, delta: float = 1.0) -> Order:
        return Order(order_id=s.order_id, amount=s.amount + delta)

    arms = {"even": bump_ord, "odd": bump_ord.bind(delta=2.0)}
    rbody = classify >> arms >> bump_ord.bind(delta=0.0)
    rloop, rg = loop(rbody, max_steps=3), rbody.graph
    assert rloop(seed0).amount == 5.0 and rloop.bind(s=seed0)().amount == 5.0
    rcyc = rg.with_back_edge(
        rg.output_vertex_ids[0], rg.entry_id, when=lambda s: s.amount < 5
    )
    assert Engine().run(rcyc, seed0).amount == 5.0

    @node
    def consume_par(s: Order, to_string: str) -> str:
        return f"{to_string}:{int(s.amount)}"

    assert (
        _mk_ord.bind(x=1) >> [classify >> arms, to_string.bind(x=1)] >> consume_par
    )() == "result:1:3"
