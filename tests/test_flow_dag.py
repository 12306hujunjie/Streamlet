"""Tests for Flow DAG DSL operators, execution modes, loops, and Mermaid output."""

from __future__ import annotations

import asyncio
import inspect
import pickle
import time

import pytest

from streamlet import Result, WiringError, loop, node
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
