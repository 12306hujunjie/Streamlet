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


def test_map_try_and_parallel_try_pipe_to_recover() -> None:
    @node
    def boom(x: int) -> int:
        if x < 0:
            raise ValueError(f"neg:{x}")
        return x * 10

    @node
    def make_items(flag: str) -> list[int]:
        return [2, -3] if flag == "fail" else [2, 4]

    @node
    def recover_list(res: Result[list[int]]) -> str:
        if res.ok:
            return f"ok:{res.unwrap()}"
        assert isinstance(res.error, ValueError)
        return f"err:{res.node_name}:{res.error}"

    @node
    def recover_wrong(res: Result[str]) -> str:
        return res.unwrap()

    @node
    def recover_any(res: Result[Any]) -> str:
        if res.ok:
            return f"ok:{res.node_name}:{res.unwrap()}"
        assert isinstance(res.error, RuntimeError)
        return f"err:{res.node_name}:{res.error}"

    # 1. boom.map().try_() >> recover (direct, upstream-piped, and Flow.map().try_())
    direct_map_try = boom.map().try_() >> recover_list
    assert direct_map_try([2, -1]) == "err:boom:neg:-1"
    assert direct_map_try([2, 4]) == "ok:[20, 40]"
    assert asyncio.run(direct_map_try.arun([2, -1])) == "err:boom:neg:-1"
    assert asyncio.run(direct_map_try.arun([2, 4])) == "ok:[20, 40]"

    piped_map_try = make_items >> boom.map().try_() >> recover_list
    assert piped_map_try("fail") == "err:boom:neg:-3"
    assert piped_map_try("ok") == "ok:[20, 40]"

    flow_map_try = (double >> boom).map().try_() >> recover_list
    assert flow_map_try([1, -2]) == "err:double>>boom:neg:-4"
    assert flow_map_try([1, 2]) == "ok:[20, 40]"

    # 2. Homogeneous ParallelVertex.try_() >> recover_list
    @node
    def ok_a(x: int) -> int:
        return x + 1

    @node
    def ok_b(x: int) -> int:
        return x * 10

    @node
    def boom_b(x: int) -> int:
        raise ValueError(f"boom_b:{x}")

    def _parallel_flow(*branches: Any, name: str = "par") -> Flow[Any]:
        return Flow.from_graph(
            GraphSpec(
                vertices={
                    "p1": ParallelVertex(
                        id="p1",
                        branches=tuple(
                            b.graph if isinstance(b, Flow) else b._to_flow().graph
                            for b in branches
                        ),
                    )
                },
                transitions=(),
                entry_id="p1",
                output_vertex_ids=("p1",),
                name=name,
            )
        )

    homo_err = _parallel_flow(ok_a, boom_b).try_() >> recover_list
    homo_ok = _parallel_flow(ok_a, ok_b).try_() >> recover_list
    assert homo_err(5) == "err:parallel:boom_b:5"
    assert homo_ok(5) == "ok:[6, 50]"
    assert asyncio.run(homo_err.arun(5)) == "err:parallel:boom_b:5"
    assert asyncio.run(homo_ok.arun(5)) == "ok:[6, 50]"

    with pytest.raises(WiringError, match="Cannot pipe output"):
        _ = _parallel_flow(ok_a, ok_b).try_() >> recover_wrong

    # 3. Heterogeneous ParallelVertex.try_() >> recover_any
    @node
    def ok_int(x: int) -> int:
        return x + 2

    @node
    def ok_str(x: int) -> str:
        return f"str:{x * 3}"

    @node
    def boom_str(x: int) -> str:
        raise RuntimeError(f"boom_str:{x}")

    hetero_err = _parallel_flow(ok_int, boom_str).try_() >> recover_any
    hetero_ok = _parallel_flow(ok_int, ok_str).try_() >> recover_any
    assert hetero_err(4) == "err:parallel:boom_str:4"
    assert hetero_ok(4) == "ok:parallel:str:12"
    assert asyncio.run(hetero_err.arun(4)) == "err:parallel:boom_str:4"
    assert asyncio.run(hetero_ok.arun(4)) == "ok:parallel:str:12"


def test_bound_predicates_on_loop_and_back_edge() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def until_limit(val: int, limit: int, seen: list[int]) -> bool:
        seen.append(val)
        return len(seen) == 1 and val >= limit

    @node
    async def async_until_limit(val: int, /, limit: int, seen: list[int]) -> bool:
        seen.append(val)
        return len(seen) == 1 and val >= limit

    @node
    def while_below(val: int, limit: int, seen: list[int]) -> bool:
        seen.append(val)
        return len(seen) == 1 and val < limit

    tpl_until: list[int] = []
    loop_flow = loop(inc, max_steps=10, until=until_limit.bind(limit=3, seen=tpl_until))
    assert loop_flow(0) == 3
    assert loop_flow.run(0) == 3
    assert asyncio.run(loop_flow.arun(1)) == 3
    assert tpl_until == []

    tpl_async_until: list[int] = []
    async_loop_flow = loop(
        inc, max_steps=10, until=async_until_limit.bind(limit=4, seen=tpl_async_until)
    )
    assert asyncio.run(async_loop_flow.arun(0)) == 4
    assert tpl_async_until == []

    tpl_when: list[int] = []
    base = inc._to_flow().graph
    cyclic = base.with_back_edge(
        base.entry_id,
        base.entry_id,
        when=while_below.bind(limit=3, seen=tpl_when),
    )
    assert Engine().run(cyclic, 0) == 3
    assert asyncio.run(Engine().arun(cyclic, 0)) == 3
    assert tpl_when == []


def test_mutable_bind_and_default_parameter_isolation() -> None:
    from pydantic import BaseModel

    @node
    def append_a(buf: list[str]) -> list[str]:
        buf.append("a")
        return list(buf)

    @node
    def append_b(buf: list[str]) -> list[str]:
        buf.append("b")
        return list(buf)

    @node
    def collect(items: list[list[str]]) -> list[list[str]]:
        return items

    # 1. Parallel branches isolate mutable .bind(buf=...) and Flow.bind(buf=...)
    shared = ["init"]
    par_node_bound = [append_a.bind(buf=shared), append_b.bind(buf=shared)] >> collect
    assert par_node_bound() == [["init", "a"], ["init", "b"]]
    assert asyncio.run(par_node_bound.arun()) == [["init", "a"], ["init", "b"]]
    assert shared == ["init"]

    par_flow_bound = ([append_a, append_b] >> collect).bind(buf=shared)
    assert par_flow_bound() == [["init", "a"], ["init", "b"]]
    assert asyncio.run(par_flow_bound.arun()) == [["init", "a"], ["init", "b"]]
    assert shared == ["init"]

    # 2. Repeated flow.run() and direct node.bind()() isolate mutable values
    bound_node = append_a.bind(buf=shared)
    assert bound_node() == ["init", "a"]
    assert bound_node() == ["init", "a"]
    assert asyncio.run(bound_node.arun()) == ["init", "a"]
    bound_flow = bound_node._to_flow()
    assert bound_flow.run() == ["init", "a"]
    assert bound_flow.run() == ["init", "a"]
    assert shared == ["init"]

    # 3. Repeated loop(...).bind(...) runs (both carry param and non-carry constant)
    @node
    def push_len(buf: list[int]) -> list[int]:
        buf.append(len(buf))
        return list(buf)

    tpl_carry = [10]
    carry_loop = loop(push_len, max_steps=2).bind(buf=tpl_carry)
    assert carry_loop() == [10, 1, 2]
    assert carry_loop() == [10, 1, 2]
    assert asyncio.run(carry_loop.arun()) == [10, 1, 2]
    assert tpl_carry == [10]

    @node
    def step_with_buf(x: int, buf: dict[str, list[int]]) -> int:
        buf["seen"].append(x)
        return x + len(buf["seen"])

    tpl_dict = {"seen": [99]}
    const_loop = loop(step_with_buf, max_steps=2).bind(x=0, buf=tpl_dict)
    assert const_loop() == 4  # iter1: seen=[99,0]->2; iter2: seen=[99,2]->4
    assert const_loop() == 4
    assert asyncio.run(const_loop.arun()) == 4
    assert tpl_dict == {"seen": [99]}

    # 4. Hoisted default parameter isolation in Engine.arun / Flow.run
    tpl_hoist_default = [1]

    @node
    def mutate_hoist_default(items: list[int] = tpl_hoist_default) -> list[int]:
        items.append(99)
        return list(items)

    hoist_flow = mutate_hoist_default._to_flow()
    assert hoist_flow.run() == [1, 99]
    assert asyncio.run(hoist_flow.arun()) == [1, 99]
    assert tpl_hoist_default == [1]

    # 5. OptionalScopeSource default isolation (partial conditional branch + Domain)
    tpl_opt_tags = ["base"]

    class OptNote(BaseModel):
        tags: list[str]

    tpl_opt_domain = OptNote(tags=["dom"])

    @node
    def decide(flag: str) -> str:
        return flag

    @node
    def emit_opt_tags() -> list[str]:
        return ["branch"]

    @node
    def emit_opt_note() -> OptNote:
        return OptNote(tags=["taken"])

    @node
    def skip_branch() -> str:
        return "skip"

    @node
    def join_opt_tags(emit_opt_tags: list[str] = tpl_opt_tags) -> list[str]:
        emit_opt_tags.append("joined")
        return list(emit_opt_tags)

    @node
    def join_opt_note(note: OptNote = tpl_opt_domain) -> list[str]:
        note.tags.append("after")
        return list(note.tags)

    opt_named_flow = decide >> {"yes": emit_opt_tags, ...: skip_branch} >> join_opt_tags
    assert opt_named_flow("no") == ["base", "joined"]
    assert asyncio.run(opt_named_flow.arun("no")) == ["base", "joined"]
    assert opt_named_flow("yes") == ["branch", "joined"]
    assert tpl_opt_tags == ["base"]

    opt_dom_flow = decide >> {"yes": emit_opt_note, ...: skip_branch} >> join_opt_note
    assert opt_dom_flow("no") == ["dom", "after"]
    assert asyncio.run(opt_dom_flow.arun("no")) == ["dom", "after"]
    assert opt_dom_flow("yes") == ["taken", "after"]
    assert tpl_opt_domain == OptNote(tags=["dom"])

    # 6. Dynamic subflow default isolation
    tpl_sub_default = [5]

    @node
    def inner_mut_default(buf: list[int] = tpl_sub_default) -> int:
        buf.append(1)
        return sum(buf)

    @node
    def subflow_with_default() -> Flow[int]:
        return inner_mut_default._to_flow()

    assert subflow_with_default.run() == 6
    assert asyncio.run(subflow_with_default.arun()) == 6
    assert tpl_sub_default == [5]


def test_map_vertex_as_loop_and_back_edge_entry() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def double_all(items: list[int]) -> list[int]:
        return [i * 2 for i in items]

    @node
    def add_k(x: int, k: int) -> int:
        return x + k

    # LoopVertex with MapVertex entry: unbound, outer-bound, and closed inner-bound
    assert (inc.map() * 2)([1, 2]) == [3, 4]
    assert asyncio.run((inc.map() * 2).arun([1, 2])) == [3, 4]
    assert ((inc.map()) * 2).bind(x=[1, 2])() == [3, 4]
    assert loop(inc.map(), max_steps=2).bind(x=[1, 2])() == [3, 4]
    assert ((inc.map().bind(x=[1, 2])) * 2)() == [2, 3]
    assert asyncio.run(((inc.map().bind(x=[1, 2])) * 2).arun()) == [2, 3]

    # Multi-step loop starting at MapVertex
    assert ((inc.map() >> double_all) * 2)([1, 2]) == [10, 14]
    assert asyncio.run(
        ((add_k.map(over="x") >> double_all) * 2).bind(k=3).arun([1, 2])
    ) == [22, 26]

    # BackEdgeTransition targeting MapVertex entry (single-vertex and multi-vertex)
    g_single = inc.map().graph
    cyc_single = g_single.with_back_edge(
        g_single.entry_id,
        g_single.entry_id,
        when=lambda vals: vals[0] < 4,
    )
    assert Engine().run(cyc_single, [1, 2]) == [4, 5]
    assert asyncio.run(Engine().arun(cyc_single, [1, 2])) == [4, 5]

    g_multi = (inc.map() >> double_all).graph
    cyc_multi = g_multi.with_back_edge(
        g_multi.output_vertex_ids[0],
        g_multi.entry_id,
        when=lambda vals: vals[0] < 10,
    )
    assert Engine().run(cyc_multi, [1, 2]) == [10, 14]
    assert asyncio.run(Engine().arun(cyc_multi, [1, 2])) == [10, 14]


def test_bound_var_kwargs_propagation_and_collision_guard() -> None:
    @node
    def fmt_kw(x: int, **kw: Any) -> str:
        kw["meta"].append(x)
        tags = ",".join(f"{k}={v}" for k, v in sorted(kw.items()) if k != "meta")
        return f"{x}:{tags}:{kw['meta']}"

    @node
    async def async_fmt_kw(x: int, **kw: Any) -> str:
        return f"async:{x}:{kw['tag']}"

    tpl_meta = [0]
    bound = fmt_kw.bind(tag="hi", meta=tpl_meta)

    # Extra **kwargs preserved across Node(), run(), arun(), Flow, and MapVertex
    assert bound(1) == "1:tag=hi:[0, 1]"
    assert bound.run(2) == "2:tag=hi:[0, 2]"
    assert asyncio.run(bound.arun(3)) == "3:tag=hi:[0, 3]"
    assert (double >> bound)(4) == "8:tag=hi:[0, 8]"
    assert asyncio.run((double >> bound).arun(4)) == "8:tag=hi:[0, 8]"
    assert bound.map()([5, 6]) == ["5:tag=hi:[0, 5]", "6:tag=hi:[0, 6]"]
    assert tpl_meta == [0]

    async_bound = async_fmt_kw.bind(tag="gpu")
    assert async_bound.run(7) == "async:7:gpu"
    assert asyncio.run(async_bound.arun(7)) == "async:7:gpu"

    # Runtime **kwargs colliding with bound kwargs raises TypeError
    with pytest.raises(TypeError, match="multiple values for bound keyword"):
        bound(1, tag="override")

    fully_bound = fmt_kw.bind(x=9, tag="hi", meta=tpl_meta)
    assert fully_bound() == "9:tag=hi:[0, 9]"
    with pytest.raises(TypeError, match="multiple values for bound keyword"):
        fully_bound(x=10)


def test_mutable_defaults_basemodel_and_tuple_isolation() -> None:
    from typing import NamedTuple

    from pydantic import BaseModel

    class Bag(BaseModel):
        items: list[int] = []

    class PairNT(NamedTuple):
        tags: list[str]
        count: int

    default_bag = Bag()
    default_list: list[int] = []

    @node
    def push_list_default(
        x: int, scale: int = 1, buf: list[int] = default_list
    ) -> list[int]:
        buf.append(x * scale)
        return list(buf)

    @node
    def push_bag_default(x: int, bag: Bag = default_bag) -> list[int]:
        bag.items.append(x)
        return list(bag.items)

    # Direct Node(), bound Node(), Flow.run(), and Flow.arun() isolate mutable defaults
    assert push_list_default(1) == [1]
    assert push_list_default(2) == [2]
    scaled_push = push_list_default.bind(scale=10)
    assert scaled_push(3) == [30]
    assert scaled_push(4) == [40]
    assert push_list_default._to_flow().run(5) == [5]
    assert asyncio.run(push_list_default._to_flow().arun(6)) == [6]
    assert default_list == []

    assert push_bag_default(1) == [1]
    assert push_bag_default(2) == [2]
    assert push_bag_default._to_flow().run(3) == [3]
    assert asyncio.run(push_bag_default._to_flow().arun(4)) == [4]
    assert default_bag.items == []

    # tuple and NamedTuple mutables isolated across parallel branches and .bind()
    @node
    def mut_tup_a(pair: tuple[list[str], int]) -> list[str]:
        pair[0].append("a")
        return list(pair[0])

    @node
    def mut_tup_b(pair: tuple[list[str], int]) -> list[str]:
        pair[0].append("b")
        return list(pair[0])

    @node
    def mut_nt_a(pair: PairNT) -> list[str]:
        pair.tags.append("a")
        return list(pair.tags)

    @node
    def mut_nt_b(pair: PairNT) -> list[str]:
        pair.tags.append("b")
        return list(pair.tags)

    @node
    def emit_nt() -> PairNT:
        return PairNT(tags=["upstream"], count=1)

    @node
    def collect_pairs(items: list[list[str]]) -> list[list[str]]:
        return items

    raw_tuple = (["seed"], 1)
    tup_par = [mut_tup_a, mut_tup_b] >> collect_pairs
    assert tup_par(raw_tuple) == [["seed", "a"], ["seed", "b"]]
    assert tup_par.bind(pair=raw_tuple)() == [["seed", "a"], ["seed", "b"]]
    assert tup_par.bind(pair=raw_tuple)() == [["seed", "a"], ["seed", "b"]]
    assert raw_tuple == (["seed"], 1)

    raw_nt = PairNT(tags=["seed"], count=2)
    nt_par = [mut_nt_a, mut_nt_b] >> collect_pairs
    assert nt_par(raw_nt) == [["seed", "a"], ["seed", "b"]]
    assert nt_par.bind(pair=raw_nt)() == [["seed", "a"], ["seed", "b"]]
    assert (emit_nt >> [mut_nt_a, mut_nt_b] >> collect_pairs)() == [
        ["upstream", "a"],
        ["upstream", "b"],
    ]
    assert raw_nt.tags == ["seed"]


def test_loop_non_entry_carry_over() -> None:
    from pydantic import BaseModel

    class CounterState(BaseModel):
        s: int

    class InternalTag(BaseModel):
        delta: int

    @node
    def emit_marker() -> str:
        return "m"

    @node
    def refine_counter(state: CounterState, emit_marker: str) -> CounterState:
        return CounterState(s=state.s + len(emit_marker))

    @node
    def refine_int(x: int, emit_marker: str) -> int:
        return x + len(emit_marker)

    @node
    def make_internal() -> InternalTag:
        return InternalTag(delta=2)

    @node
    def refine_with_internal(state: CounterState, tag: InternalTag) -> CounterState:
        return CounterState(s=state.s + tag.delta)

    # Non-entry Domain carry-over under * n, .bind(), and loop(..., until=...)
    dom_mul = (emit_marker >> refine_counter) * 3
    assert dom_mul(CounterState(s=0)) == CounterState(s=3)
    assert dom_mul.bind(state=CounterState(s=10))() == CounterState(s=13)
    assert loop(
        emit_marker >> refine_counter,
        max_steps=5,
        until=lambda c: c.s >= 2,
    )(CounterState(s=0)) == CounterState(s=2)

    # Non-entry hoisted carrier carry-over
    int_mul = (emit_marker >> refine_int) * 3
    assert int_mul(10) == 13
    assert int_mul.bind(x=20)() == 23

    # Internal Domain producer inside loop body is excluded from external carry lookup
    with_internal = (make_internal >> refine_with_internal) * 3
    assert with_internal(CounterState(s=1)) == CounterState(s=7)


def test_try_mode_graph_piping_and_domain_void_conditional_join() -> None:
    from pydantic import BaseModel

    @node
    def may_fail_double(v: int) -> int:
        if v < 0:
            raise ValueError(f"neg:{v}")
        return v * 2

    @node
    def format_try(res: Result[int]) -> str:
        return f"ok:{res.unwrap()}" if res.ok else f"err:{res.error}"

    @node
    def add_one(x: int) -> int:
        return x + 1

    @node
    def merge_try_and_plain(tg: Result[int], add_one: int) -> tuple[str, int]:
        label = f"ok:{tg.unwrap()}" if tg.ok else f"err:{tg.error}"
        return label, add_one

    base_g = may_fail_double._to_flow().graph
    try_g = GraphSpec(
        vertices=base_g.vertices,
        transitions=base_g.transitions,
        entry_id=base_g.entry_id,
        output_vertex_ids=base_g.output_vertex_ids,
        name="tg",
        try_mode=True,
    )

    # [P1-6]: GraphSpec(..., try_mode=True) preserved across >> and inside [...]
    left_piped = Flow.from_graph(try_g) >> format_try
    assert left_piped(3) == "ok:6"
    assert left_piped(-2) == "err:neg:-2"

    right_piped = double >> Flow.from_graph(try_g) >> format_try
    assert right_piped(3) == "ok:12"
    assert right_piped(-1) == "err:neg:-2"

    in_parallel = [Flow.from_graph(try_g), add_one] >> merge_try_and_plain
    assert in_parallel(v=4, x=10) == ("ok:8", 11)
    assert in_parallel(v=-3, x=10) == ("err:neg:-3", 11)

    # [P1-8]: Domain | None conditional join hoists downstream carrier cleanly
    class BranchDomain(BaseModel):
        v: int

    default_dom = BranchDomain(v=1)

    @node
    def choose_arm(x: int) -> str:
        return "a" if x > 0 else "b"

    @node
    def mk_domain() -> BranchDomain:
        return BranchDomain(v=10)

    @node
    def nop_void() -> None:
        return None

    @node
    def finish_join(x: int, dom: BranchDomain = default_dom) -> int:
        return x + dom.v

    joined_flow = choose_arm >> {"a": mk_domain, "b": nop_void} >> finish_join
    assert list(inspect.signature(joined_flow).parameters) == ["x"]
    assert joined_flow(5) == 15
    assert joined_flow(-5) == -4


def test_bind_varargs_varkwargs_names_and_parallel_try_domain_isolation() -> None:
    from pydantic import BaseModel

    # [WaveB-P1-3]: Node.bind(kw=..., args=...) matching *args / **kw param names
    @node
    def var_fn(x: int, *args: int, **kw: Any) -> dict[str, Any]:
        return {"x": x, "args": args, "kw": kw}

    bound_var = var_fn.bind(kw="hi", args="yo")
    expected_single = {"x": 1, "args": (), "kw": {"kw": "hi", "args": "yo"}}
    assert bound_var.run(1) == expected_single
    assert asyncio.run(bound_var.arun(1)) == expected_single
    assert bound_var(1, 2, 3) == {
        "x": 1,
        "args": (2, 3),
        "kw": {"kw": "hi", "args": "yo"},
    }
    assert (double >> bound_var)(4) == {
        "x": 8,
        "args": (),
        "kw": {"kw": "hi", "args": "yo"},
    }

    # [WaveB-P1-5]: ParallelVertex.try_() registers Result[Domain] & isolates branches
    class ItemScore(BaseModel):
        s: int

    class PolicyState(BaseModel):
        v: int

    default_policy = PolicyState(v=7)

    @node
    def mk_str(x: int) -> str:
        return f"s:{x}"

    @node
    def mk_score_a(x: int) -> ItemScore:
        return ItemScore(s=x * 3)

    @node
    def mk_score_b(x: int) -> ItemScore:
        return ItemScore(s=x + 2)

    @node
    def marker() -> str:
        return "m"

    @node
    def use_hetero_res(res: Result[ItemScore], marker: str) -> str:
        return f"{marker}:{res.unwrap().s}"

    @node
    def use_homo_res(res: Result[list[ItemScore]], marker: str) -> str:
        return f"{marker}:{[item.s for item in res.unwrap()]}"

    def _par(*branches: Any, name: str = "par") -> Flow[Any]:
        return Flow.from_graph(
            GraphSpec(
                vertices={
                    "p1": ParallelVertex(
                        id="p1",
                        branches=tuple(b._to_flow().graph for b in branches),
                    )
                },
                transitions=(),
                entry_id="p1",
                output_vertex_ids=("p1",),
                name=name,
            )
        )

    hetero_dom = _par(mk_str, mk_score_a).try_() >> marker >> use_hetero_res
    assert list(inspect.signature(hetero_dom).parameters) == ["x"]
    assert hetero_dom(5) == "m:15"

    homo_dom = _par(mk_score_a, mk_score_b).try_() >> marker >> use_homo_res
    assert list(inspect.signature(homo_dom).parameters) == ["x"]
    assert homo_dom(4) == "m:[12, 6]"

    @node
    def seed_policy() -> PolicyState:
        return PolicyState(v=1)

    @node
    def mutate_policy() -> PolicyState:
        return PolicyState(v=999)

    @node
    def fail_branch() -> int:
        raise RuntimeError("branch-boom")

    @node
    def ok_branch() -> int:
        return 42

    @node
    def read_seeded(res: Result[Any], p: PolicyState) -> tuple[bool, int]:
        return res.ok, p.v

    @node
    def read_unseeded(
        res: Result[Any],
        p: PolicyState = default_policy,
        mutate_policy: PolicyState | None = None,
    ) -> tuple[bool, int, PolicyState | None]:
        return res.ok, p.v, mutate_policy

    par_fail = _par(mutate_policy, fail_branch, name="pf")
    par_ok = _par(mutate_policy, ok_branch, name="pok")

    assert (seed_policy >> par_fail.try_() >> read_seeded)() == (False, 1)

    unseeded_fail = par_fail.try_() >> read_unseeded
    unseeded_ok = par_ok.try_() >> read_unseeded
    assert list(inspect.signature(unseeded_fail).parameters) == ["p", "mutate_policy"]
    assert unseeded_fail() == (False, 7, None)
    assert unseeded_ok() == (True, 7, None)


def test_route_join_domain_refinement_inside_loop_and_double_try_graph() -> None:
    from pydantic import BaseModel

    # #117 Section 3: route-join Domain refinement inside loop updates slot each step
    class CycleState(BaseModel):
        n: int

    @node
    def classify_state(state: CycleState) -> str:
        return "even" if state.n % 2 == 0 else "odd"

    @node
    def bump_even(state: CycleState) -> CycleState:
        return CycleState(n=state.n + 1)

    @node
    def bump_odd(state: CycleState) -> CycleState:
        return CycleState(n=state.n + 2)

    @node
    def relay_state(state: CycleState) -> CycleState:
        return state

    routed_loop = loop(
        classify_state >> {"even": bump_even, "odd": bump_odd} >> relay_state,
        max_steps=3,
    )
    assert routed_loop(CycleState(n=0)) == CycleState(n=5)
    assert routed_loop.bind(state=CycleState(n=0))() == CycleState(n=5)

    # [WaveB-P2-1]: double try_mode (GraphSpec(try_mode=True) wrapping single fn.try_())
    @node
    def may_err(x: int) -> int:
        if x < 0:
            raise ValueError("inner-boom")
        return x * 2

    @node
    def id_outer(res: Result[Result[int]]) -> Result[Result[int]]:
        return res

    bg = may_err.try_()._to_flow().graph
    double_try_g = GraphSpec(
        vertices=bg.vertices,
        transitions=bg.transitions,
        entry_id=bg.entry_id,
        output_vertex_ids=bg.output_vertex_ids,
        name="dtg",
        try_mode=True,
    )

    direct_err = Engine().run(double_try_g, -1)
    piped_err = (Flow.from_graph(double_try_g) >> id_outer).run(-1)
    for out in (direct_err, piped_err):
        assert isinstance(out, Result) and out.ok is True
        inner = out.unwrap()
        assert isinstance(inner, Result) and inner.ok is False
        assert isinstance(inner.error, ValueError)

    direct_ok = Engine().run(double_try_g, 3)
    piped_ok = (Flow.from_graph(double_try_g) >> id_outer).run(3)
    assert direct_ok.unwrap().unwrap() == 6
    assert piped_ok.unwrap().unwrap() == 6
