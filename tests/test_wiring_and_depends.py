"""Tests for 3-rule wiring, Depends Mode 1, parallel unpack/agg, and FlowGraph."""

from __future__ import annotations

import inspect
import typing
from collections.abc import Sequence
from dataclasses import FrozenInstanceError
from typing import Annotated, Any, NamedTuple

import pytest
from pydantic import Field

from streamlet import (
    Depends,
    Engine,
    Flow,
    NodeValidationError,
    WiringError,
    loop,
    node,
    safe,
)
from streamlet.plugins import ArtifactRef, GraphNode
from tests.conftest import StrictKeyedStore, UserProfile


class _PairNT(NamedTuple):
    a: int
    b: int


def test_no_magic_domain_matching_or_param_name_matching_or_global_hoisting() -> None:
    @node
    def tagger() -> str:
        return "vip"

    @node
    def emit_profile(user_id: int) -> UserProfile:
        return UserProfile(user_id=user_id, name="ada")

    @node
    def consume_two(profile: UserProfile, tagger: str) -> str:
        return f"{tagger}:{profile.name}"

    # No param.name == func_name magic and no global cross-step hoisting:
    # `after_profile` has 2 required params (`profile`, `tagger`), so piping fails
    @node
    def after_profile(profile: UserProfile, tagger: str, extra: int = 5) -> str:
        return f"{tagger}:{profile.name}:{extra}"

    with pytest.raises(WiringError, match="2 unsatisfied required"):
        _ = tagger >> emit_profile >> after_profile

    bound_after = emit_profile >> after_profile(tagger="manual")
    assert list(inspect.signature(bound_after).parameters) == ["user_id"]
    assert bound_after.run(user_id=1) == "manual:ada:5"

    # With 2-branch parallel output, consume_two unpacks positionally by arity
    unpacked = [emit_profile, tagger] >> consume_two
    assert list(inspect.signature(unpacked).parameters) == ["user_id"]
    assert unpacked.run(user_id=1) == "vip:ada"


def test_three_way_typing_boundary_compile_vs_runtime() -> None:
    @node
    def emit_str() -> str:
        return "not-an-int"

    @node
    def take_int(count: int) -> int:
        return count + 1

    @node
    def emit_user_dict() -> dict[str, Any]:
        return {"user_id": 1, "name": "grace"}

    @node
    def take_user_model(user: UserProfile) -> Any:
        return user

    # M4.5: wiring.py does pure arity wiring (no PEP-484 subtype checker);
    # ValidationMiddleware enforces runtime validation and dict -> BaseModel coercion!
    coerced_flow = emit_user_dict >> take_user_model
    res_default = Engine(use_defaults=True).run(coerced_flow)
    assert isinstance(res_default, UserProfile)
    assert res_default.name == "grace"

    res_raw = Engine(use_defaults=False).run(coerced_flow)
    assert res_raw == {"user_id": 1, "name": "grace"}
    assert type(res_raw) is dict

    bad_flow = emit_str >> take_int
    with pytest.raises(NodeValidationError) as exc_info:
        Engine(use_defaults=True).run(bad_flow)
    assert exc_info.value.phase == "input"


async def test_depends_mode1_guaranteed_conditional_override_and_caching() -> None:
    calls = 0

    @node
    def load_config(env: str = "prod") -> str:
        nonlocal calls
        calls += 1
        return f"cfg:{env}"

    @node
    def step_a(x: int = 4) -> int:
        return x + 1

    step_a_bound = step_a(x=4)

    @node
    def step_b(
        val: int,
        cfg: Annotated[str, Field(min_length=3), Depends(load_config)],
        bonus: Annotated[int, Depends(step_a_bound), Field(gt=0)],
    ) -> str:
        return f"{cfg}:{val}:{bonus}"

    # Guaranteed upstream executed once and cached in node_artifacts
    store = StrictKeyedStore(wrap_ref=True)
    flow = load_config >> step_a_bound >> step_b
    res_ref = await Engine(store=store).arun(flow, env="dev")
    assert isinstance(res_ref, ArtifactRef)
    assert store.lookup_raw(res_ref) == "cfg:dev:5:5"
    assert calls == 1

    # step(k=v) overrides Depends (Rule 1 > Rule 2)
    @node
    def up() -> int:
        return 100

    @node
    def consumer(x: int, dep: Annotated[int, Depends(up)] = 0) -> int:
        return x + dep

    assert await (up >> consumer(dep=1)).arun() == 101

    @node
    def start_none() -> None:
        return None

    @node
    def void_consumer(dep: Annotated[int, Depends(up)] = 0) -> int:
        return dep + 5

    assert await (up >> start_none >> void_consumer).arun() == 105
    assert await (up >> start_none >> void_consumer(dep=1)).arun() == 6

    # Direct Engine.arun(node_obj, ...) accepts explicit dep override
    assert await Engine().arun(void_consumer, dep=3) == 8

    # Conditional branch upstream with default falls back cleanly when skipped
    @node
    def decide(flag: bool) -> bool:
        return flag

    @node
    def opt_branch() -> str:
        return "branch_val"

    @node
    def other_branch() -> str:
        return "other"

    @node
    def join_cond(
        _ignored: str,
        branch: Annotated[str, Depends(opt_branch)] = "fallback",
    ) -> str:
        return branch

    cond_flow = decide >> {True: opt_branch, False: other_branch} >> join_cond
    assert await cond_flow.arun(flag=True) == "branch_val"
    assert await cond_flow.arun(flag=False) == "fallback"

    # Conditional branch upstream WITHOUT default raises build-time WiringError
    @node
    def join_cond_req(
        _ignored: str,
        branch: Annotated[str, Depends(opt_branch)],
    ) -> str:
        return branch

    with pytest.raises(WiringError, match="default"):
        _ = decide >> {True: opt_branch, False: other_branch} >> join_cond_req

    # Two-stage Depends: right side evaluated first, resolved on outer `>>`
    @node
    def use_up(dep: Annotated[int, Depends(up)]) -> int:
        return dep + 1

    deferred_safe = safe(use_up)
    resolved = up >> deferred_safe
    assert (await resolved.arun()).value == 101

    # Running unresolved deferred Depends fails BEFORE step 0
    ran_before_fail = False

    @node
    def side_effect() -> int:
        nonlocal ran_before_fail
        ran_before_fail = True
        return 1

    unresolved = side_effect >> safe(use_up)
    with pytest.raises(WiringError, match="Depends"):
        await unresolved.arun()
    assert ran_before_fail is False

    # Dynamic subflow returning unresolved Depends also fails before step 0
    @node
    def make_bad_sub() -> Flow[Any]:
        return safe(use_up)

    with pytest.raises(WiringError, match="Depends"):
        await Engine().arun(make_bad_sub)

    # Depends(subflow) stores unwrapped output T
    @node
    def inner_val() -> int:
        return 7

    @node
    def id_int(v: int) -> int:
        return v

    @node
    def sub_producer() -> Flow[int]:
        return inner_val >> id_int

    @node
    def after_sub(v: int, sv: Annotated[int, Depends(sub_producer)]) -> tuple[int, int]:
        return (v, sv)

    assert await (sub_producer >> after_sub).arun() == (7, 7)


def test_depends_errors_and_hashing() -> None:
    @node
    def a() -> int:
        return 1

    @node
    def b() -> int:
        return 2

    # Depends uses eq=False -> identity hash safe in Annotated / lru_cache
    d1 = Depends(a)
    d2 = Depends(a)
    assert d1 == d1
    assert d1 != d2
    assert d1 is not d2
    assert isinstance(hash(d1), int)
    assert hash(d1) == hash(d1)

    # Invalid Depends target (non-Node) raises WiringError during wiring compilation
    @node
    def bad_dep_target(x: Annotated[int, Depends("not_a_node")]) -> int:
        return x

    with pytest.raises(WiringError, match="must reference a @node"):
        (a >> bad_dep_target).run()

    # Duplicate Depends markers on single parameter
    with pytest.raises(WiringError, match="Multiple Depends"):

        @node
        def dup_dep(x: Annotated[int, Depends(a), Depends(b)]) -> int:
            return x

    # Nested Depends inside Union / containers rejected cleanly
    with pytest.raises(WiringError, match="outermost Annotated"):

        @node
        def nested_union(x: Annotated[int, Depends(a)] | None = None) -> int:
            return x or 0

    with pytest.raises(WiringError, match="outermost Annotated"):

        @node
        def nested_list(x: list[Annotated[int, Depends(a)]]) -> int:
            return len(x)

    # Sibling / downstream / duplicate-upstream ambiguity errors
    @node
    def needs_b(x: Annotated[int, Depends(b)]) -> int:
        return x

    @node
    def needs_a(x: Annotated[int, Depends(a)]) -> int:
        return x

    @node
    def join_three(t: tuple[int, int, int]) -> int:
        return sum(t)

    # Sibling branch cannot depend on another parallel branch
    with pytest.raises(WiringError, match="Depends"):
        ([a, needs_a, b] >> join_three).run()

    # Duplicate upstream `a` in parallel branches creates ambiguity
    with pytest.raises(WiringError, match="Ambiguous Depends"):
        ([a, a] >> needs_a).run()

    # Downstream dependency (not yet executed) fails before step 0
    with pytest.raises(WiringError, match="Depends"):
        (needs_b >> b).run()

    # Unresolved Depends inside loop/map body fails
    with pytest.raises(WiringError, match="Depends"):
        loop(needs_b, max_steps=1).run()

    @node
    def emit_list() -> list[int]:
        return [1]

    @node
    def map_needs_b(item: int, bv: Annotated[int, Depends(b)]) -> int:
        return item + bv

    with pytest.raises(WiringError, match="Depends"):
        (emit_list >> [map_needs_b, ...]).run()


def test_parallel_unpacking_aggregation_and_step_list_validation() -> None:
    @node
    def n_int() -> int:
        return 10

    @node
    def n_str() -> str:
        return "hi"

    @node
    def unpack_two(a: int, b: str) -> str:
        return f"{b}:{a}"

    @node
    def agg_list(items: list[Any]) -> list[Any]:
        return items

    @node
    def agg_seq(items: Sequence[Any]) -> list[Any]:
        return list(items)

    @node
    def agg_typing_list(items: typing.List[Any]) -> list[Any]:  # noqa: UP006
        return items

    @node
    def agg_tuple_fixed(items: tuple[int, str]) -> tuple[int, str]:
        return items

    @node
    def agg_tuple_var(items: tuple[Any, ...]) -> tuple[Any, ...]:
        return items

    @node
    def agg_bare_tuple(items: tuple) -> tuple[Any, ...]:  # type: ignore[type-arg]
        return items

    @node
    def agg_typing_tuple(items: typing.Tuple[Any, ...]) -> tuple[Any, ...]:  # noqa: UP006
        return items

    @node
    def zero_req() -> str:
        return "ok"

    @node
    def three_req(a: int, b: int, c: int) -> int:
        return a + b + c

    # Terminal [a, b] ALWAYS returns tuple
    term = [n_int, n_str] >> zero_req
    assert term.run() == "ok"
    assert isinstance((n_int >> [n_int, n_str]).run(), tuple)
    assert (n_int >> [n_int, n_str]).run() == (10, "hi")

    # Positional unpack beats container aggregation
    assert ([n_int, n_str] >> unpack_two).run() == "hi:10"

    # Container shape aggregation
    assert ([n_int, n_str] >> agg_list).run() == [10, "hi"]
    assert ([n_int, n_str] >> agg_seq).run() == [10, "hi"]
    assert ([n_int, n_str] >> agg_typing_list).run() == [10, "hi"]
    assert ([n_int, n_str] >> agg_tuple_fixed).run() == (10, "hi")
    assert ([n_int, n_str] >> agg_tuple_var).run() == (10, "hi")
    assert ([n_int, n_str] >> agg_bare_tuple).run() == (10, "hi")
    assert ([n_int, n_str] >> agg_typing_tuple).run() == (10, "hi")

    # Single-param non-container or wrong arity raises WiringError
    with pytest.raises(WiringError):
        _ = [n_int, n_str] >> three_req

    # Empty step list, bad ellipsis placement, NamedTuple rejection
    with pytest.raises(WiringError, match="cannot be empty"):
        _ = n_int >> []
    with pytest.raises(WiringError, match="ellipsis"):
        _ = n_int >> [..., n_int]
    with pytest.raises(WiringError, match="ellipsis"):
        _ = n_int >> [n_int, n_str, ...]
    with pytest.raises(TypeError, match="Expected Node, Flow, or Sequence"):
        _ = n_int >> _PairNT(1, 2)
    with pytest.raises(TypeError, match="Expected Node, Flow, or Sequence"):
        _ = n_int >> "not_a_step"


def test_signature_ordering_parallel_conflicts_and_loop_required_preservation() -> None:
    @node
    def step1(host: str, port: int = 8080) -> str:
        return f"{host}:{port}"

    @node
    def step2(url: str, scheme: str) -> str:
        return f"{scheme}://{url}"

    # No global hoisting: unbound downstream required param raises WiringError
    with pytest.raises(WiringError, match="2 unsatisfied required"):
        _ = step1 >> step2

    flow = step1 >> step2(scheme="https")
    sig = inspect.signature(flow)
    assert list(sig.parameters) == ["host", "port"]
    assert flow.run("localhost") == "https://localhost:8080"
    assert flow.run("api.local", port=9000) == "https://api.local:9000"

    # Parallel entry signature places required params before optional params
    @node
    def p_opt(port: int = 8080) -> int:
        return port

    @node
    def p_req(host: str) -> str:
        return host

    @node
    def join_ep(port: int, host: str) -> str:
        return f"{host}:{port}"

    ep_flow = [p_opt, p_req] >> join_ep
    assert list(inspect.signature(ep_flow).parameters) == ["host", "port"]
    assert ep_flow.run("localhost") == "localhost:8080"

    # Conflicting parallel entry parameter default values raise WiringError
    @node
    def def_a(k: int = 1) -> int:
        return k

    @node
    def def_b(k: int = 2) -> int:
        return k

    @node
    def combine(a: int, b: int) -> int:
        return a + b

    with pytest.raises(WiringError, match="Conflicting default"):
        _ = [def_a, def_b] >> combine

    # Downstream default must NOT turn loop's required entry param optional
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def take_pair(v: int, x: int = 100) -> tuple[int, int]:
        return (v, x)

    loop_flow = loop(inc, max_steps=2) >> take_pair
    sig_x = inspect.signature(loop_flow).parameters["x"]
    assert sig_x.default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        loop_flow.run()
    # Downstream take_pair keeps its own default x=100 (no global hoisting)
    assert loop_flow.run(x=1) == (3, 100)


def test_wiring_edge_cases_unions_empty_tuple_map_errors_and_loop_carry() -> None:
    @node
    def n1() -> int:
        return 1

    @node
    def n2() -> str:
        return "a"

    @node
    def opt_pair(a: int = 1, b: str = "x") -> tuple[int, str]:
        return (a, b)

    @node
    def agg_union(items: list[Any] | tuple[int, str]) -> Any:
        return items

    @node
    def agg_obj(items: object) -> Any:
        return items

    @node
    def non_container(x: int) -> int:
        return x

    @node
    def empty_tuple_tgt(t: tuple[()]) -> tuple[()]:
        return t

    # Parallel -> optional pair unpack, union/object aggregate, non-container error
    assert ([n1, n2] >> opt_pair).run() == (1, "a")
    assert ([n1, n2] >> agg_union).run() == (1, "a")
    assert ([n1, n2] >> agg_obj).run() == (1, "a")
    with pytest.raises(WiringError, match="cannot accept 2 parallel outputs"):
        _ = [n1, n2] >> non_container
    with pytest.raises(WiringError, match="cannot accept 2 parallel outputs"):
        _ = [n1, n2] >> empty_tuple_tgt

    # Union exception annotation & duplicate/ambiguous map/fallback checks
    @node
    def fail_val(x: int = 1) -> int:
        raise ValueError(str(x))

    @node
    def catch_union(err: ValueError | KeyError) -> str:
        return type(err).__name__

    assert (fail_val | catch_union).run() == "ValueError"

    # Unhashable route output annotations still merge cleanly
    @node
    def choose(k: int) -> int:
        return k

    @node
    def ret_unhash_a() -> Annotated[int, {"tag": "a"}]:
        return 1

    @node
    def ret_unhash_b() -> Annotated[str, {"tag": "b"}]:
        return "b"

    unhash_route = choose >> {1: ret_unhash_a, ...: ret_unhash_b}
    assert unhash_route.run(1) == 1
    assert unhash_route.run(2) == "b"

    # Map body error cases: 0/2 required params, extra req on piped map, fallback map
    @node
    def zero_param() -> int:
        return 0

    @node
    def two_req(a: int, b: int) -> int:
        return a + b

    @node
    def emit_list() -> list[int]:
        return [1, 2]

    with pytest.raises(WiringError, match="single target parameter"):
        _ = emit_list >> [zero_param, ...]
    with pytest.raises(WiringError, match="single target parameter"):
        _ = emit_list >> [two_req, ...]

    @node
    def fail_no_items() -> list[int]:
        raise ValueError("nope")

    @node
    def map_opt_item(x: int = 5) -> int:
        return x * 2

    with pytest.raises(WiringError, match="cannot be satisfied from primary"):
        _ = fail_no_items | [map_opt_item, ...]

    # Sealed Depends inside safe / fallback primary / loop body
    @node
    def secret_up() -> int:
        return 1

    @node
    def use_secret(val: int, dep: Annotated[int, Depends(secret_up)]) -> int:
        return val + dep

    @node
    def use_secret_only(dep: Annotated[int, Depends(secret_up)]) -> int:
        return dep

    with pytest.raises(WiringError, match="sealed"):
        _ = safe(secret_up) >> use_secret
    with pytest.raises(WiringError, match="primary branch"):
        _ = secret_up | use_secret_only
    with pytest.raises(WiringError, match="sealed"):
        _ = safe(use_secret_only >> secret_up)

    # Parallel route join preserves parallel arity
    same_par_route = choose >> {1: [n1, n2], ...: [n1, n2]} >> opt_pair
    assert same_par_route.run(1) == (1, "a")
    assert same_par_route.run(2) == (1, "a")

    # Non-exception union arm & None-only annotation are not treated as err params
    @node
    def fail_with_x(x: int = 10) -> int:
        raise ValueError(str(x))

    @node
    def fb_mixed_union(err: ValueError | int = 99) -> int | ValueError:
        return err

    @node
    def fb_none_only(x: None = None) -> str:
        return f"none:{x}"

    assert (fail_with_x | fb_mixed_union).run() == 99
    assert (fail_with_x | fb_none_only).run() == "none:None"

    # Loop until predicate arity errors & optional/zero-param predicates
    @node
    def opt_until(flag: bool = True) -> bool:
        return flag

    @node
    def zero_until() -> bool:
        return True

    @node
    def two_req_until(a: int, b: int) -> bool:
        return a == b

    with pytest.raises(WiringError, match="at most 1 required"):
        _ = loop(n1, until=two_req_until, max_steps=2)
    assert loop(n1, until=opt_until, max_steps=2).run() == 1
    assert loop(n1, until=zero_until, max_steps=2).run() == 1

    # Loop body with >1 carry candidate raises WiringError
    with pytest.raises(WiringError, match="at most 1 carry-over"):
        _ = loop(two_req, max_steps=2)

    # Loop over map and parallel (covers _carry_from_map and _carry_from_parallel)
    @node
    def inc_item(x: int) -> int:
        return x + 1

    assert loop([inc_item, ...], max_steps=2).run(x=[1, 2]) == [3, 4]
    assert loop([map_opt_item, ...], max_steps=1).run(x=[3]) == [6]

    @node
    def p_inc(x: int = 1) -> int:
        return x + 1

    @node
    def p_inc_y(y: int = 1) -> int:
        return y + 1

    # Distinct-name parallel loop body raises WiringError; same-name & 1-input succeed
    with pytest.raises(WiringError, match="at most 1 carry-over"):
        _ = loop([p_inc, p_inc_y], max_steps=1)
    assert loop([p_inc, p_inc], max_steps=1).run() == (2, 2)
    assert loop([n1, p_inc], max_steps=1).run() == (1, 2)

    # Bound-copy Depends hint guides users to save bound node
    @node
    def base_up(v: int = 1) -> int:
        return v

    @node
    def needs_unbound(dep: Annotated[int, Depends(base_up)]) -> int:
        return dep

    with pytest.raises(WiringError, match="save the bound node"):
        (base_up(v=5) >> needs_unbound).run()

    # Mixed route (parallel branch vs single branch) joins cleanly as single pipe
    mixed_route = choose >> {1: [n1, n2], ...: n1} >> (node(lambda val: val))
    assert mixed_route.run(1) == (1, "a")
    assert mixed_route.run(2) == 1

    # Positional-only parameter preserved in Flow.__signature__ and invoked properly
    @node
    def pos_only_fn(a: int, /, b: int = 2) -> int:
        return a + b

    assert list(inspect.signature(pos_only_fn >> non_container).parameters) == [
        "a",
        "b",
    ]
    assert (pos_only_fn >> non_container).run(3, b=4) == 7

    # Duplicate Depends inside safe([use_a, use_a]) resolves once via node_artifacts
    @node
    def use_n1(dep: Annotated[int, Depends(n1)]) -> int:
        return dep + 10

    assert (n1 >> [use_n1, use_n1] >> two_req).run() == 22

    # Route branch returning None mixed with value -> downstream still receives pipe
    @node
    def ret_none() -> None:
        return None

    # safe(node(lambda x: x)) covers empty return annotation Result[Any]
    assert safe(node(lambda x: x)).run(x=9).value == 9

    # Parallel empty-return branch + route void default
    assert (choose >> {1: n1, ...: ret_none}).run(2) is None

    # Duplicate Depends error inside non-entry branch & non-exception err: Any
    @node
    def takes_any(err: Any = "fallback_any") -> Any:
        return err

    assert (fail_with_x | takes_any).run() == "fallback_any"

    # Parallel conflicting required vs optional & conflicting param kind
    @node
    def takes_k_opt(k: int = 1) -> int:
        return k

    @node
    def takes_k_req(k: int) -> int:
        return k

    @node
    def takes_k_kwonly(*, k: int) -> int:
        return k

    merged_req = [takes_k_opt, takes_k_req] >> two_req
    assert inspect.signature(merged_req).parameters["k"].default is (
        inspect.Parameter.empty
    )
    assert merged_req.run(k=4) == 8

    merged_kw = [takes_k_req, takes_k_kwonly] >> two_req
    assert merged_kw.run(k=4) == 8

    @node
    def emit_int_only(x: int = 1) -> int:
        return x

    @node
    def ret_str_only(x: int = 1) -> str:
        return str(x)

    assert ([emit_int_only, ret_str_only] >> opt_pair).run(x=7) == (7, "7")

    # Parallel with conflicting types on same entry parameter name
    @node
    def takes_v_int(v: int) -> int:
        return v

    @node
    def takes_v_str(v: str) -> int:
        return len(v)

    with pytest.raises(NodeValidationError) as conflict_err:
        ([takes_v_int, takes_v_str] >> two_req).run(v=1)
    assert conflict_err.value.phase == "input"

    # Same-key optional defaults match cleanly on parallel merge
    @node
    def opt_k_one(k: int = 5) -> int:
        return k

    assert ([opt_k_one, opt_k_one] >> two_req).run() == 10

    # Route joining int and None merges to pipe type int | None
    @node
    def opt_single(x: int | None = 9) -> int | None:
        return x

    mixed_void_route = choose >> {1: n1, ...: ret_none} >> opt_single
    assert mixed_void_route.run(1) == 1
    assert mixed_void_route.run(2) is None

    # Fallback default on unannotated lambda node
    assert (fail_with_x | node(lambda x=77: x)).run() == 77


def test_flow_graph_structure_and_node_kinds() -> None:
    @node(tags="gpu")
    def start(x: int) -> int:
        return x

    @node
    def branch_a(x: int = 1) -> int:
        return x + 1

    @node
    def branch_b(dep: Annotated[int, Depends(start)] = 0) -> int:
        return dep + 2

    @node
    def mapper(item: int) -> int:
        return item * 2

    @node
    def emit_list() -> list[int]:
        return [1, 2]

    @node
    def fallback(err: Exception) -> int:
        del err
        return -1

    @node
    def sub() -> Flow[int]:
        return start(x=1)

    composed = (
        start
        >> {1: safe(branch_a | fallback), ...: branch_b}
        >> emit_list
        >> [mapper, ...]
        >> loop(mapper, max_steps=1)
        >> sub
    )
    graph = composed.graph
    node_kinds = {n.kind for n in graph.nodes}
    assert {"task", "scope", "fallback", "map", "loop", "subflow"} <= node_kinds
    edge_kinds = {e.kind for e in graph.edges}
    assert {"route", "default", "fallback", "depends", "next"} <= edge_kinds
    for gnode in graph.nodes:
        assert isinstance(gnode, GraphNode)
        with pytest.raises(FrozenInstanceError):
            gnode.name = "x"  # type: ignore[misc]
    mermaid = composed.to_mermaid()
    assert "@gpu" in mermaid
    assert "try" in mermaid
    assert "[[" in mermaid
