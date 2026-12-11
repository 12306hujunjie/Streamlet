"""Build-time and runtime closed-loop wiring compiler tests."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Any, Literal, NamedTuple, NewType, TypedDict

import pytest

from streamlet import Result, WiringError, node
from streamlet.wiring import is_domain_type
from tests.conftest import Audit, Invoice, Order

UserId = NewType("UserId", str)


class StatusEnum(Enum):
    OPEN = "open"
    CLOSED = "closed"


class PointNT(NamedTuple):
    x: int
    y: int


class PayloadTD(TypedDict):
    id: str


class CustomEntity:
    def __init__(self, value: int) -> None:
        self.value = value


def test_is_domain_type_classification() -> None:
    # Domain types
    assert is_domain_type(Order) is True
    assert is_domain_type(Invoice) is True
    assert is_domain_type(PayloadTD) is True
    assert is_domain_type(StatusEnum) is True
    assert is_domain_type(PointNT) is True
    assert is_domain_type(UserId) is True
    assert is_domain_type(CustomEntity) is True
    assert is_domain_type(Annotated[Order, "domain-meta"]) is True
    assert is_domain_type(Order | None) is True
    assert is_domain_type(list[Order]) is True
    assert is_domain_type(Result[Order]) is True

    # Carrier / built-in types
    for carrier in (
        Any,
        object,
        bool,
        int,
        float,
        str,
        bytes,
        dict,
        list,
        tuple,
        set,
        None,
        type(None),
        str | None,
        list[str],
        dict[str, int],
        Sequence[int],
        Literal["a", "b"],
        Annotated[str, "carrier-meta"],
        Result[str],
    ):
        assert is_domain_type(carrier) is False, f"expected carrier: {carrier!r}"


def test_carrier_cross_step_safety_and_named_matching() -> None:
    @node
    def tagger() -> str:
        return "vip"

    @node
    def make_order(amount: float) -> Order:
        return Order(order_id="auto", amount=amount)

    @node
    def ship_unnamed(order: Order, order_id: str) -> str:
        return f"{order_id}:{order.amount}"

    @node
    def ship_named(order: Order, tagger: str) -> str:
        return f"{tagger}:{order.amount}"

    # Cross-step carrier `"vip": str` must NOT overwrite `order_id: str`
    flow_unnamed = [tagger, make_order] >> ship_unnamed
    assert list(inspect.signature(flow_unnamed).parameters) == ["amount", "order_id"]
    assert flow_unnamed(amount=99.5, order_id="ORD-42") == "ORD-42:99.5"

    # Explicit parameter name == producer name resolves carrier cleanly
    flow_named = [tagger, make_order] >> ship_named
    assert list(inspect.signature(flow_named).parameters) == ["amount"]
    assert flow_named(amount=99.5) == "vip:99.5"


def test_carrier_mismatch_and_bool_int_safety_at_build_time() -> None:
    @node
    def produce_str() -> str:
        return "123"

    @node
    def produce_bool() -> bool:
        return True

    @node
    def consume_int(count: int) -> int:
        return count + 1

    @node(name="x")
    def produce_named_str() -> str:
        return "abc"

    @node
    def consume_named_int(x: int) -> int:
        return x

    with pytest.raises(WiringError, match="Cannot pipe output"):
        _ = produce_str >> consume_int

    with pytest.raises(WiringError, match="Cannot pipe output"):
        _ = produce_bool >> consume_int

    with pytest.raises(WiringError, match="expects .*int.*outputs .*str"):
        _ = produce_named_str >> consume_named_int


def test_unique_domain_matching_refinement_and_ambiguity() -> None:
    @node
    def create_order(order_id: str, amount: float) -> Order:
        return Order(order_id=order_id, amount=amount)

    @node
    def enrich_order(order: Order) -> Order:
        return Order(order_id=order.order_id, amount=order.amount + 10.0, tier="gold")

    @node
    def make_invoice(order: Order) -> Invoice:
        return Invoice(order_id=order.order_id, total=order.amount)

    @node
    def summarize(order: Order, invoice: Invoice) -> str:
        return f"{order.order_id}/{order.tier}/{invoice.total}"

    # State refinement replaces earlier Order producer with refined Order
    flow = create_order >> enrich_order >> make_invoice >> summarize
    assert flow(order_id="A1", amount=25.0) == "A1/gold/35.0"

    @node
    def order_left() -> Order:
        return Order(order_id="L", amount=1.0)

    @node
    def order_right() -> Order:
        return Order(order_id="R", amount=2.0)

    @node
    def ambiguous_consumer(order: Order) -> str:
        return order.order_id

    @node
    def named_consumer(order_left: Order, order_right: Order) -> str:
        return f"{order_left.order_id}+{order_right.order_id}"

    with pytest.raises(WiringError, match="Ambiguous Domain type"):
        _ = [order_left, order_right] >> ambiguous_consumer

    disambiguated = [order_left, order_right] >> named_consumer
    assert disambiguated() == "L+R"


def test_conditional_ssa_intersection_and_partial_branch_rules() -> None:
    @node
    def decide(flag: str) -> str:
        return flag

    @node
    def emit_audit_a() -> Audit:
        return Audit(passed=True, note="a")

    @node
    def emit_audit_b() -> Audit:
        return Audit(passed=False, note="b")

    @node
    def no_audit() -> str:
        return "skipped"

    @node
    def require_audit(audit: Audit) -> str:
        return f"audit:{audit.note}"

    @node
    def optional_audit(audit: Audit | None = None) -> str:
        return f"audit:{audit.note}" if audit is not None else "audit:none"

    # Guaranteed on ALL branches -> requires no default
    guaranteed_flow = decide >> {"a": emit_audit_a, ...: emit_audit_b} >> require_audit
    assert guaranteed_flow("a") == "audit:a"
    assert guaranteed_flow("other") == "audit:b"

    # Partial branch output without default -> build-time WiringError
    with pytest.raises(WiringError, match="must have a default value"):
        _ = decide >> {"a": emit_audit_a, ...: no_audit} >> require_audit

    # Partial branch output with default -> compiles and gets None when untaken
    partial_flow = decide >> {"a": emit_audit_a, ...: no_audit} >> optional_audit
    assert partial_flow("a") == "audit:a"
    assert partial_flow("other") == "audit:none"


def test_conditional_partial_named_output_and_disabled_pipe() -> None:
    @node
    def choose(flag: str) -> str:
        return flag

    @node
    def named_hit() -> str:
        return "hit-val"

    @node
    def fallback(extra: str) -> str:
        return f"fb:{extra}"

    @node
    def bad_join(named_hit: str) -> str:
        return named_hit

    @node
    def good_join(named_hit: str | None = None, fallback: str | None = None) -> str:
        if named_hit is not None:
            return named_hit
        return fallback or "untaken"

    with pytest.raises(WiringError, match="must provide a default"):
        _ = choose >> {"go": named_hit, ...: fallback} >> bad_join

    # Branch entry has allow_pipe=False, so `choose`'s str does not leak into `extra`
    flow = choose >> {"go": named_hit, ...: fallback} >> good_join
    assert list(inspect.signature(flow).parameters) == ["flag", "extra"]
    assert flow(flag="go", extra="unused") == "hit-val"
    assert flow(flag="miss", extra="ctx") == "fb:ctx"


async def test_parallel_branch_input_isolation() -> None:
    @dataclass
    class Bag:
        items: list[int]

    @node
    def make_bag() -> Bag:
        return Bag(items=[1])

    @node
    def mutate_dict(payload: dict[str, Any]) -> str:
        payload["mutated"] = True
        payload.setdefault("tags", []).append("dirty")
        return "mutated"

    @node
    def read_dict(payload: dict[str, Any]) -> tuple[bool, list[str]]:
        return ("mutated" in payload, list(payload.get("tags", [])))

    @node
    def mutate_bag(bag: Bag) -> int:
        bag.items.append(999)
        return len(bag.items)

    @node
    def read_bag(bag: Bag) -> list[int]:
        return list(bag.items)

    @node
    def collect_dict(
        mutate_dict: str, read_dict: tuple[bool, list[str]]
    ) -> tuple[str, bool, list[str]]:
        return mutate_dict, read_dict[0], read_dict[1]

    @node
    def collect_bag(mutate_bag: int, read_bag: list[int]) -> tuple[int, list[int]]:
        return mutate_bag, read_bag

    original: dict[str, Any] = {"tags": ["clean"]}
    dict_flow = [mutate_dict, read_dict] >> collect_dict
    tag, was_mutated, observed_tags = await dict_flow.arun(original)
    assert tag == "mutated"
    assert was_mutated is False
    assert observed_tags == ["clean"]
    assert original == {"tags": ["clean"]}

    bag_flow = make_bag >> [mutate_bag, read_bag] >> collect_bag
    mutated_len, clean_items = await bag_flow.arun()
    assert mutated_len == 2
    assert clean_items == [1]


def test_synthesized_signature_positional_keyword_and_conflicts() -> None:
    @dataclass
    class Endpoint:
        url: str

    @node
    def step1(host: str, port: int = 8080) -> Endpoint:
        return Endpoint(url=f"{host}:{port}")

    @node
    def step2(endpoint: Endpoint, scheme: str) -> str:
        return f"{scheme}://{endpoint.url}"

    @node
    def conflict_int(shared: int) -> int:
        return shared

    @node
    def conflict_str(shared: str) -> str:
        return shared

    @node
    def conflict_default_a(k: int = 1) -> int:
        return k

    @node
    def conflict_default_b(k: int = 2) -> int:
        return k

    @node
    def combine_pair(a: int, b: int) -> int:
        return a + b

    flow = step1 >> step2
    sig = inspect.signature(flow)
    # Required hoisted params come before optional hoisted params
    assert list(sig.parameters) == ["host", "scheme", "port"]
    assert sig.return_annotation is str

    # Positional binding follows synthesized signature order
    assert flow("localhost", "https") == "https://localhost:8080"
    # Mixed positional & keyword binding
    assert flow("api.local", scheme="http", port=9000) == "http://api.local:9000"

    with pytest.raises(TypeError):
        flow("only_host")

    with pytest.raises(WiringError, match="Conflicting hoisted parameter types"):
        _ = [conflict_int, conflict_str] >> step1

    with pytest.raises(WiringError, match="Conflicting default values"):
        _ = [conflict_default_a, conflict_default_b] >> combine_pair


def test_result_validation_and_subtype_and_tuple_sequence_wiring() -> None:
    @node
    def make_tuple() -> tuple[int, ...]:
        return (1, 2, 3)

    @node
    def make_fixed_tuple() -> tuple[int, int]:
        return (4, 5)

    @node
    def make_mixed_tuple() -> tuple[int, str]:
        return (6, "x")

    @node
    def add_one(x: int) -> int:
        return x + 1

    @node
    def stringify_union(item: int | str) -> str:
        return str(item)

    assert (make_tuple >> add_one.map())() == [2, 3, 4]
    assert (make_fixed_tuple >> add_one.map())() == [5, 6]
    assert (make_mixed_tuple >> stringify_union.map())() == ["6", "x"]

    @node
    def validate_result(res: Result[int]) -> int:
        return res.unwrap()

    assert validate_result(Result(ok=True, value="42")) == 42  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="failed without an exception"):
        Result(ok=False, value=None, error=None, node_name="x").unwrap()


def test_subtype_matching_conditional_hetero_output_and_incompatible_named() -> None:
    class VipOrder(Order):
        level: int = 1

    @node
    def make_vip() -> VipOrder:
        return VipOrder(order_id="V1", amount=10.0, level=2)

    @node
    def consume_base(order: Order) -> str:
        return order.order_id

    assert (make_vip >> consume_base)() == "V1"

    @node
    def branch_flag(flag: str) -> str:
        return flag

    @node
    def ret_int() -> int:
        return 1

    @node
    def ret_str() -> str:
        return "one"

    @node(name="shared_out")
    def shared_int() -> int:
        return 7

    @node(name="shared_out")
    def shared_str() -> str:
        return "seven"

    @node
    def consume_shared(shared_out: int) -> int:
        return shared_out

    # Conditional returning different types yields int | str
    hetero_branch = branch_flag >> {"a": ret_int, ...: ret_str}
    assert hetero_branch("a") == 1
    assert hetero_branch("b") == "one"

    # Incompatible named producer across parallel branches becomes ambiguous
    with pytest.raises(WiringError, match="Ambiguous producer name 'shared_out'"):
        _ = [shared_int, shared_str] >> consume_shared

    @node
    def expect_res(res: Result[int]) -> int:
        return res.unwrap()

    assert expect_res(Result(ok=True, value=77)) == 77


async def test_wiring_type_compatibility_map_errors_and_conditional_named_joins() -> (
    None
):
    from collections.abc import AsyncIterator, Mapping

    # Union / Sequence / raw list / Mapping subtype compatibility
    @node
    def make_int_for_union() -> int:
        return 5

    @node
    def accept_wide(val: int | str | float) -> str:
        return str(val)

    @node
    def make_int_list() -> list[int]:
        return [1, 2]

    @node
    def accept_seq(items: Sequence[int]) -> int:
        return sum(items)

    @node
    def accept_raw_list(items: list) -> int:
        return len(items)

    @node
    def make_dict() -> dict[str, int]:
        return {"a": 1}

    @node
    def accept_mapping(m: Mapping[str, int]) -> int:
        return m["a"]

    assert await (make_int_for_union >> accept_wide).arun() == "5"
    assert await (make_int_list >> accept_seq).arun() == 3
    assert await (make_int_list >> accept_raw_list).arun() == 2
    assert await (make_dict >> accept_mapping).arun() == 1

    # Map wiring edge cases: incompatible element, 0 unbound params, multi-param auto
    @node
    def no_params() -> int:
        return 1

    @node
    def needs_str(s: str) -> str:
        return s

    @node
    def over_mismatch(item: str, factor: int) -> str:
        return f"{item}:{factor}"

    @node
    def auto_pick_compat(item: int, label: str = "ok") -> str:
        return f"{label}:{item}"

    @node
    def auto_pick_req(item: int, opt: int = 1) -> int:
        return item + opt

    @node
    def emit_order() -> Order:
        return Order(order_id="O9", amount=10.0)

    @node
    def map_with_domain(item: int, order: Order) -> str:
        return f"{order.order_id}:{item}"

    assert await (make_int_list >> auto_pick_compat.map()).arun() == ["ok:1", "ok:2"]
    assert await (make_int_list >> auto_pick_req.map()).arun() == [2, 3]
    assert await (emit_order >> make_int_list >> map_with_domain.map()).arun() == [
        "O9:1",
        "O9:2",
    ]

    with pytest.raises(WiringError, match="no unbound parameter"):
        _ = make_int_list >> no_params.map()
    with pytest.raises(WiringError, match="incompatible with upstream element type"):
        _ = make_int_list >> needs_str.map()
    with pytest.raises(WiringError, match="incompatible with upstream element type"):
        _ = make_int_list >> over_mismatch.map(over="item")

    @node
    def two_strs(a: str, b: bytes) -> str:
        return a

    with pytest.raises(WiringError, match="no parameter compatible"):
        _ = make_int_list >> two_strs.map()

    # Conditional branches producing same named producer with same vs incompatible types
    @node
    def choose(flag: str) -> str:
        return flag

    @node(name="branch_res")
    def branch_int_a() -> Annotated[int, "tag-a"]:
        return 10

    @node(name="branch_res")
    def branch_int_b() -> Annotated[int, "tag-b"]:
        return 20

    @node(name="branch_res")
    def branch_str_c() -> str:
        return "bad"

    @node
    def use_branch_res(branch_res: int) -> int:
        return branch_res * 2

    @node
    def ret_none() -> None:
        return None

    same_named = choose >> {"a": branch_int_a, ...: branch_int_b} >> use_branch_res
    assert await same_named.arun("a") == 20
    assert await same_named.arun("x") == 40

    with pytest.raises(WiringError, match="Ambiguous producer name 'branch_res'"):
        _ = choose >> {"a": branch_int_a, ...: branch_str_c} >> use_branch_res

    void_branch = choose >> {"a": branch_int_a, ...: ret_none}
    assert await void_branch.arun("a") == 10
    assert await void_branch.arun("b") is None

    # Bare list and empty tuple in .map()
    @node
    def make_bare_list() -> list:
        return [10, 20]

    @node
    def add_one_int(x: int) -> int:
        return x + 1

    assert await (make_bare_list >> add_one_int.map()).arun() == [11, 21]

    # Single defaulted param receives upstream pipe
    @node
    def accept_default_int(x: int = 0) -> int:
        return x + 100

    assert await (no_params >> accept_default_int).arun() == 101

    # Unparameterized Flow and sync-def AsyncIterator inspection
    from streamlet import Flow

    @node
    def bare_subflow() -> Flow:
        return make_int_list._to_flow()

    @node
    def sync_async_stream() -> AsyncIterator[str]:
        async def _g() -> AsyncIterator[str]:
            yield "hi"

        return _g()

    assert bare_subflow.spec.output.is_subflow is True
    assert sync_async_stream.spec.kind == "async_stream"


def test_wiring_regressions_union_widening_carrier_hoist_and_result_validation() -> (
    None
):
    from streamlet import ValidationInputException

    # Fix #1: Union -> wider Union compatibility
    @node
    def make_union() -> int | str:
        return "hi"

    @node
    def accept_wider(val: int | str | float) -> str:
        return f"wide:{val}"

    assert (make_union >> accept_wider)() == "wide:hi"

    # Fix #2: ProducerNameSource consuming last_output doesn't double-bind 2nd Carrier
    @node
    def step1(host: str, port: int = 8080) -> str:
        return f"{host}:{port}"

    @node
    def step2(step1: str, scheme: str) -> str:
        return f"{scheme}://{step1}"

    hoist_flow = step1 >> step2
    assert list(inspect.signature(hoist_flow).parameters) == [
        "host",
        "scheme",
        "port",
    ]
    assert hoist_flow("api.local", "https") == "https://api.local:8080"

    # Fix #7: Result[T] and list[Result[T]] active Pydantic validation & coercion
    @node
    def consume_result(res: Result[int]) -> int:
        return res.unwrap()

    @node
    def consume_results(items: list[Result[int]]) -> list[int]:
        return [r.unwrap() for r in items]

    coerced = consume_result(Result(ok=True, value="42"))  # type: ignore[arg-type]
    assert coerced == 42 and type(coerced) is int

    assert consume_results(
        [Result(ok=True, value="1"), Result(ok=True, value="2")]  # type: ignore[list-item]
    ) == [1, 2]

    with pytest.raises(ValidationInputException):
        consume_result("not_a_result")  # type: ignore[arg-type]


def test_required_hoisted_param_not_made_optional_by_downstream_default() -> None:
    from streamlet import loop

    # T5: loop(inc) requires x; g's default x=100 must NOT make x optional on flow
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def g(v: int, x: int = 100) -> tuple[int, int]:
        return v, x

    flow = loop(inc, max_steps=2) >> g
    param = inspect.signature(flow).parameters["x"]
    assert param.default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        flow()
    assert flow(x=1) == (3, 1)
