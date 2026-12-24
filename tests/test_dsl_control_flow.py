"""Tests for DSL control flow, subflows, and M4.5 fallback regression matrix."""

from __future__ import annotations

import asyncio
import types
from dataclasses import dataclass
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from streamlet import (
    Engine,
    Flow,
    MaxStepsError,
    NodeValidationError,
    Result,
    RetryPolicy,
    WiringError,
    loop,
    node,
    safe,
)
from streamlet.plugins import ArtifactRef, TaskStatus
from tests.conftest import RecordingObserver, StrictKeyedStore, TrackingStore


class _CustomBaseExit(BaseException):
    pass


class _GenericExc(Exception):
    __class_getitem__ = classmethod(types.GenericAlias)


class _ResultPayload(BaseModel):
    n: int


class _ResultEnvelope(BaseModel):
    res: Result[_ResultPayload]


@dataclass
class _ResultBox:
    res: Result[_ResultPayload]


@dataclass
class _RevalidatingResultBox:
    __pydantic_config__ = ConfigDict(revalidate_instances="always")
    res: Result[_ResultPayload]


async def test_parallel_concurrency_barrier_fail_fast_and_zero_deepcopy() -> None:
    a_ready = asyncio.Event()
    b_ready = asyncio.Event()

    @node
    async def branch_a(x: int) -> int:
        a_ready.set()
        await b_ready.wait()
        return x + 1

    @node
    async def branch_b(x: int) -> int:
        b_ready.set()
        await a_ready.wait()
        return x * 2

    @node
    def combine(a: int, b: int) -> tuple[int, int]:
        return (a, b)

    assert await ([branch_a, branch_b] >> combine).arun(5) == (6, 10)

    # Zero implicit deepcopy: unpicklable/lock-bearing object passes cleanly by ref
    @dataclass
    class _SharedBox:
        items: list[int]

    box = _SharedBox(items=[1])

    @node
    def read_id(b: _SharedBox) -> int:
        return id(b)

    ids = await ([read_id, read_id] >> combine).arun(box)
    assert ids == (id(box), id(box))

    # Fail-fast sibling cancellation
    started = asyncio.Event()
    cancelled = asyncio.Event()

    @node
    async def slow_sibling() -> int:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return 0

    @node
    async def fast_boom() -> int:
        await started.wait()
        raise ValueError("sibling failed")

    @node
    def start_none() -> None:
        return None

    with pytest.raises(ValueError, match="sibling failed"):
        await Engine().arun(start_none >> [slow_sibling, fast_boom])
    assert cancelled.is_set()

    # Sibling raising secondary Exception during cleanup attaches note / logs cleanly
    clean_started = asyncio.Event()

    @node
    async def cleanup_error_sibling() -> int:
        clean_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as cancel_exc:
            raise RuntimeError("cleanup boom") from cancel_exc
        return 0

    @node
    async def fast_boom_after_clean() -> int:
        await clean_started.wait()
        raise ValueError("primary failure")

    with pytest.raises(ValueError, match="primary failure"):
        await Engine().arun(
            start_none >> [cleanup_error_sibling, fast_boom_after_clean]
        )

    # Nested parallel output materialization inside safe()
    @node
    def emit_one() -> int:
        return 1

    nested_par = safe([emit_one, [emit_one, emit_one]])
    assert (await Engine().arun(nested_par)).value == (1, (1, 1))


async def test_conditional_routing_none_key_skipped_isolation_and_errors() -> None:
    @node
    def choose(key: Any) -> Any:
        return key

    @node
    def hit_none() -> str:
        return "none_branch"

    @node
    def hit_one(extra: str = "inner_def") -> str:
        return f"one:{extra}"

    @node
    def hit_default() -> str:
        return "default_branch"

    @node
    def join(val: str) -> str:
        return f"joined:{val}"

    obs = RecordingObserver()
    eng = Engine(observers=[obs])
    route_flow = choose >> {None: hit_none, 1: hit_one, ...: hit_default} >> join

    assert await eng.arun(route_flow, key=None) == "joined:none_branch"
    assert set(obs.skipped_names()) == {"hit_one", "hit_default"}
    # Default route hit when key does not match explicit cases
    assert await eng.arun(route_flow, key="unknown") == "joined:default_branch"

    # Chained route -> route with parallel branch skipped
    @node
    def choose_inner(val: int = 10) -> int:
        return val

    nested_route = choose >> {
        1: choose_inner >> {10: hit_one, ...: hit_default},
        ...: [hit_none, hit_default],
    }
    obs_nested = RecordingObserver()
    assert await Engine(observers=[obs_nested]).arun(nested_route, key=1) == (
        "one:inner_def"
    )
    assert "hit_none" in obs_nested.skipped_names()

    # Single-case route taking the sole branch emits zero SKIPPED events
    obs_single = RecordingObserver()
    assert (
        await Engine(observers=[obs_single]).arun(choose >> {1: hit_one}, key=1)
        == "one:inner_def"
    )
    assert obs_single.skipped_names() == []

    # Missing key without default raises WiringError
    no_default = choose >> {1: hit_one}
    with pytest.raises(WiringError, match="did not match any case"):
        await Engine().arun(no_default, key=2)

    # Unhashable key raises WiringError
    with pytest.raises(WiringError, match="unhashable"):
        await Engine().arun(no_default, key=[1, 2])

    # Empty dict & standalone dict rejected at build time
    with pytest.raises(WiringError, match="cannot be empty"):
        _ = choose >> {}
    with pytest.raises(WiringError, match="requires an upstream step"):
        _ = safe({1: hit_one})  # type: ignore[arg-type]

    # Route clears frame_inputs so outer caller arg does NOT leak into branch default
    @node
    def emit_key(key: int, extra: str = "outer_def") -> int:
        del extra
        return key

    @node
    def fail_outer(key: int, extra: str = "outer_def") -> int:
        raise ValueError(f"{key}:{extra}")

    @node
    def fb_outer(extra: str = "fb_def") -> str:
        return f"fb:{extra}"

    routed_isolated = emit_key >> {1: hit_one, ...: hit_default}
    assert await routed_isolated.arun(key=1, extra="outer_val") == "one:inner_def"
    assert await (fail_outer | fb_outer).arun(key=1, extra="outer_val") == (
        "fb:outer_val"
    )


async def test_dynamic_map_edge_cases_entry_bindings_nested_and_over_10k_items() -> (
    None
):
    @node
    def emit_gen(n: int) -> Any:
        return (i for i in range(n))

    @node
    def emit_val(v: Any) -> Any:
        return v

    @node
    def double_item(x: int) -> int:
        return x * 2

    @node
    def echo_any(x: Any) -> Any:
        return x

    # 0 items, 1 item, N items from single-pass generator
    assert await (emit_gen >> [double_item, ...]).arun(0) == []
    assert await (emit_gen >> [double_item, ...]).arun(1) == [0]
    assert await (emit_gen >> [double_item, ...]).arun(4) == [0, 2, 4, 6]

    # Falsy items preserved cleanly
    assert await (emit_val >> [echo_any, ...]).arun([None, 0, False, ""]) == [
        None,
        0,
        False,
        "",
    ]

    # Non-mappable runtime inputs rejected with WiringError
    bad_map = emit_val >> [double_item, ...]
    for bad in ("abc", b"abc", bytearray(b"abc"), {"a": 1}, 42, None):
        with pytest.raises(WiringError, match="non-string, non-mapping iterable"):
            await Engine().arun(bad_map, bad)

    # Void pipe into loop([map_body, ...]) raises WiringError at runtime (M4.5)
    @node
    def start_none() -> None:
        return None

    with pytest.raises(WiringError, match="non-string, non-mapping iterable"):
        await Engine().arun(start_none >> loop([double_item, ...], max_steps=2))

    # Broadcast hoisting & MapVertex.entry_bindings isolation (no raw frame leak)
    @node
    def emit_items(outer: int = 500) -> list[int]:
        del outer
        return [1, 2]

    @node
    def fail_pair(item: int, factor: int = 7) -> tuple[int, int]:
        raise ValueError(f"{item}:{factor}")

    @node
    def fb_pair(item: int, factor: int = 99) -> tuple[int, int]:
        return (item, factor)

    assert await (emit_items >> [fail_pair | fb_pair, ...]).arun() == [
        (1, 99),
        (2, 99),
    ]

    # 2D nested map with StrictKeyedStore SSA uniqueness
    @node
    def add_one(x: int) -> int:
        return x + 1

    store = StrictKeyedStore(wrap_ref=True)
    nested_2d = emit_val >> [[add_one, ...], ...]
    nested_ref = await Engine(store=store).arun(nested_2d, [[1, 2], [3]])
    assert store.lookup_raw(nested_ref) == [[2, 3], [4]]

    # >10,000 map items with max_steps=5 MUST NOT trip MaxStepsError (RT/M7 rule)
    big_items = list(range(10_005))

    @node
    def identity(x: int) -> int:
        return x

    res_big = await Engine(use_defaults=False, max_steps=5).arun(
        emit_val >> [identity, ...], big_items
    )
    assert len(res_big) == 10_005
    assert res_big[0] == 0
    assert res_big[-1] == 10_004

    # Parallel outputs piped into dynamic map and into single unannotated param
    @node
    def one() -> int:
        return 1

    @node
    def two() -> int:
        return 2

    assert await ((start_none >> [one, two]) >> [double_item, ...]).arun() == [2, 4]
    assert await ((start_none >> [one, two]) >> echo_any).arun() == (1, 2)


async def test_safe_single_store_put_artifact_ref_and_passthrough() -> None:
    store = StrictKeyedStore(wrap_ref=True)

    @node
    def ok_val(x: int) -> int:
        return x * 3

    # safe() performs a single store.put for the wrapped Result (RT-04)
    res_ref = await Engine(store=store).arun(safe(ok_val), 4)
    assert isinstance(res_ref, ArtifactRef)
    assert store.lookup_raw(res_ref) == Result(ok=True, value=12, node_name="ok_val")
    assert store.put_count == 1

    # safe() dereferences ArtifactRef before wrapping into Result.value
    @node
    def emit_int() -> int:
        return 7

    ref_store = TrackingStore(wrap_ref=True)
    safe_ref = await Engine(store=ref_store).arun(safe(emit_int))
    safe_ref_res = ref_store.external[safe_ref.uri]
    assert safe_ref_res.ok is True
    assert safe_ref_res.value == 7
    assert not isinstance(safe_ref_res.value, ArtifactRef)

    # safe() immediately propagates WiringError, MaxStepsError, and BaseException
    @node
    def raise_wiring() -> int:
        raise WiringError("bad wire")

    @node
    def raise_max() -> int:
        raise MaxStepsError("too many")

    @node
    def raise_base() -> int:
        raise _CustomBaseExit("fatal")

    for bad_node, expected in (
        (raise_wiring, WiringError),
        (raise_max, MaxStepsError),
        (raise_base, _CustomBaseExit),
    ):
        with pytest.raises(expected):
            await Engine().arun(safe(bad_node))

    # store.put failure outside safe() catch block emits FAILED and propagates
    obs = RecordingObserver()
    fail_store = TrackingStore(fail_put_times=1, fail_put_exc=OSError("put boom"))
    with pytest.raises(OSError, match="put boom"):
        await Engine(store=fail_store, observers=[obs]).arun(safe(ok_val), 2)
    assert TaskStatus.FAILED in [e.status for e in obs.events]


async def test_loops_repeat_until_max_steps_void_pipe_and_non_carry_reuse() -> None:
    @node
    def inc(x: int = 10) -> int:
        return x + 1

    @node
    def inc_step(x: int, step: int = 2) -> int:
        return x + step

    @node
    def ge_15(x: int) -> bool:
        return x >= 15

    @node
    async def async_ge_15(x: int) -> bool:
        return x >= 15

    # step * n and n * step
    assert await (inc * 3).arun(x=1) == 4
    assert await (3 * inc).arun(x=1) == 4

    # Validation on loop max_steps and until
    with pytest.raises(ValueError, match="max_steps must be >= 1"):
        loop(inc, max_steps=0)
    with pytest.raises(TypeError, match="until must be"):
        loop(inc, until=123)  # type: ignore[arg-type]

    # Post-body do-while until (callable, async callable, Node, Flow)
    assert await loop(inc, until=lambda v: v >= 13, max_steps=5).arun(x=10) == 13
    assert await loop(inc, until=async_ge_15, max_steps=10).arun(x=10) == 15
    assert await loop(inc, until=ge_15, max_steps=10).arun(x=10) == 15
    assert (
        await loop(inc, until=ge_15 >> node(lambda b: b), max_steps=10).arun(x=10) == 15
    )

    # Sync predicate returning awaitable
    def sync_returns_coro(v: int) -> Any:
        async def _check() -> bool:
            return v >= 12

        return _check()

    assert await loop(inc, until=sync_returns_coro, max_steps=5).arun(x=10) == 12

    # Exhausting max_steps with falsy until raises MaxStepsError
    with pytest.raises(MaxStepsError) as max_info:
        await loop(inc, until=lambda _v: False, max_steps=2).arun(x=10)
    assert max_info.value.max_steps == 2

    # until=None skips extra store.get calls on loop iterations
    store = StrictKeyedStore(wrap_ref=True)
    res_ref = await Engine(store=store).arun(loop(inc_step(step=3), max_steps=3), x=1)
    assert isinstance(res_ref, ArtifactRef)
    assert store.lookup_raw(res_ref) == 10
    # 3 puts + 2 gets (only iter 1 and iter 2 read prior output; final returns ref)
    assert store.put_count == 3
    assert store.get_count == 2

    # Void pipe into loop(inc_opt, 3): single pass, exact nodes/edges, carry-over works
    @node
    def start_none() -> None:
        return None

    @node
    def inc_opt(x: int = 10) -> int:
        return x + 7

    void_loop = start_none >> loop(inc_opt, max_steps=3)
    assert await void_loop.arun() == 31
    assert len(void_loop.graph.nodes) == 3
    assert len({n.id for n in void_loop.graph.nodes}) == 3
    assert len(void_loop.graph.edges) == 2

    # Parallel -> loop does not repeat stale parallel pipe
    @node
    def p1() -> int:
        return 1

    @node
    def p2() -> int:
        return 10

    @node
    def bump_pair(pair: tuple[int, int]) -> tuple[int, int]:
        return (pair[0] * 2, pair[1] + 5)

    assert await ([p1, p2] >> loop(bump_pair, max_steps=3)).arun() == (8, 25)

    # boom | loop(rec_opt) and 1-param rec_req(err) succeed; 2-required-param
    # rec_req_two(x, err) fails eagerly with WiringError without fallback context.
    @node
    def boom() -> int:
        raise ValueError("loop boom")

    @node
    def rec_opt(err: ValueError | None = None) -> str:
        return f"rec:{type(err).__name__}"

    @node
    def rec_req(err: ValueError) -> str:
        return f"req:{err}"

    @node
    def rec_req_two(x: int, err: ValueError) -> str:
        return f"req2:{x}:{err}"

    async def raw_async_until(v: int) -> bool:
        return v >= 13

    assert await loop(inc, until=raw_async_until, max_steps=5).arun(x=10) == 13
    assert await (boom | loop(rec_opt, max_steps=1)).arun() == "rec:ValueError"
    assert await (boom | loop(rec_req, max_steps=1)).arun() == "req:loop boom"
    assert await (boom | loop(rec_req, max_steps=2)).arun() == "req:loop boom"
    with pytest.raises(WiringError):
        _ = boom | loop(rec_req_two, max_steps=1)


async def test_m45_unified_fallback_defaults_and_retry_error_injection() -> None:
    @node
    def call_openai(model: str = "gpt-4o") -> str:
        raise RuntimeError(f"down:{model}")

    @node
    def call_ollama(model: str = "llama3") -> str:
        return model

    assert await (call_openai | call_ollama).arun() == "llama3"
    assert await Engine(use_defaults=False).arun(call_openai | call_ollama) == "llama3"

    @node
    def fail_def(x: int = 10) -> int:
        raise ValueError(f"def:{x}")

    @node
    def fail_mid(x: int = 50) -> int:
        raise ValueError(f"mid:{x}")

    @node
    def fb_def(x: int = 99) -> int:
        return x

    @node
    def fb_req(x: int) -> int:
        return x

    # Omitted keeps fallback's own default; fallback lacking default uses primary's
    assert await (fail_def | fb_def).arun() == 99
    assert await (fail_def | fb_req).arun() == 10
    # ScopeVertex encapsulation boundary (documented BY DESIGN)
    assert (await (fail_def | safe(fail_mid | fb_req)).arun()).value == 50

    # Mixed explicit + omitted across 2 parameters
    @node
    def start_int() -> int:
        return 42

    @node
    def fail_two_x_req_y_opt(x: int, y: int = 10) -> tuple[int, int]:
        raise ValueError(f"{x}:{y}")

    @node
    def fb_two_x_opt_y_req(y: int, x: int = 99) -> tuple[int, int]:
        return (x, y)

    assert await (start_int >> (fail_two_x_req_y_opt | fb_two_x_opt_y_req)).arun() == (
        42,
        10,
    )

    # Explicit None forwarded to both primary and fallback
    @node
    def fail_opt_none(x: int | None = 10) -> int | None:
        raise ValueError(f"{x}")

    @node
    def fb_echo_none(x: int | None = 99) -> int | None:
        return x

    assert await (fail_opt_none | fb_echo_none).arun(x=None) is None

    # RetryExhaustedError.last_exception matches typed err: KeyError
    @node(retry=RetryPolicy(max_attempts=2, initial_delay=0.0))
    def flaky_key() -> str:
        raise KeyError("k")

    @node
    def catch_key(err: KeyError) -> str:
        return f"caught:{type(err).__name__}"

    assert await (flaky_key | catch_key).arun() == "caught:KeyError"

    # Precedence a >> b | c == (a >> b) | c; SKIPPED emitted when primary succeeds
    obs = RecordingObserver()

    @node
    def ok_val() -> int:
        return 1

    assert await Engine(observers=[obs]).arun(ok_val | fb_def) == 1
    assert obs.skipped_names() == ["fb_def"]

    # WiringError, MaxStepsError, and BaseException bypass fallback immediately
    @node
    def raise_wiring() -> int:
        raise WiringError("bad wire")

    @node
    def raise_max() -> int:
        raise MaxStepsError("stop")

    @node
    def raise_base() -> int:
        raise _CustomBaseExit("exit")

    with pytest.raises(WiringError, match="bad wire"):
        await (raise_wiring | fb_def).arun()
    with pytest.raises(MaxStepsError):
        await (raise_max | fb_def).arun()
    with pytest.raises(_CustomBaseExit):
        await (raise_base | fb_def).arun()

    # Dynamic subflow unified fallback default rule (use_defaults=True & False)
    @node
    def make_openai_sub() -> Flow[str]:
        return call_openai | call_ollama

    assert await Engine(use_defaults=True).arun(make_openai_sub) == "llama3"
    assert await Engine(use_defaults=False).arun(make_openai_sub) == "llama3"

    # ArtifactRef boundary store.get == 1 on FallbackVertex
    ref_store = StrictKeyedStore(wrap_ref=True)

    @node
    def emit_42() -> int:
        return 42

    @node
    def fail_req_int(x: int) -> int:
        raise ValueError(f"boom:{x}")

    out_ref = await Engine(store=ref_store).arun(emit_42 >> (fail_req_int | fb_req))
    assert ref_store.lookup_raw(out_ref) == 42
    assert ref_store.get_count == 1


@pytest.mark.parametrize("use_defaults", [True, False])
async def test_m45_iter4_void_pipe_non_task_primaries_and_secondary_p2(
    use_defaults: bool,
) -> None:
    eng = Engine(use_defaults=use_defaults)

    @node
    def start_none() -> None:
        return None

    @node
    def fail_zero_a() -> int:
        raise ValueError("a")

    @node
    def fail_zero_b() -> int:
        raise ValueError("b")

    @node
    def fail_zero_void() -> None:
        raise ValueError("v")

    @node
    def fail_def(x: int = 10) -> int:
        raise ValueError(f"d:{x}")

    @node
    def fail_sub(x: int = 10, y: int = 20) -> int:
        raise ValueError(f"{x}:{y}")

    @node
    def fb_def(x: int = 99) -> int:
        return x

    @node
    def fb_opt_pair(x: int = 99) -> tuple[int, int]:
        return (x, x)

    # auditor_m45_4 Defect 1: non-TaskVertex void-pipe primaries
    cases: list[tuple[Flow[Any], Any]] = [
        ([fail_zero_a, fail_zero_b] | fb_opt_pair, (99, 99)),
        (loop(fail_zero_a, max_steps=1) | fb_def, 99),
        (loop(fail_def, max_steps=1) | fb_def, 99),
        ((fail_sub >> fail_zero_a)(y=2) | fb_def, 99),
        (([fail_zero_a, fail_zero_b] | fail_zero_void) | fb_def, 99),
    ]
    for expr, expected in cases:
        assert await eng.arun(start_none >> expr) == expected
        assert (await eng.arun(start_none >> safe(expr))).value == expected

    # auditor_m45_4 Secondary P2 + challenger_m45_7 BUG-1/2/3
    @node
    def fail_req_none(x: int | None) -> int | None:
        raise ValueError(f"req_none:{x!r}")

    @node
    def fb_echo_none(x: int | None = 99) -> int | None:
        return x

    @node
    def fb_req_none(x: int | None) -> int | None:
        return x

    @node
    def fb_two_opt(x: int | None = 99, y: int = 77) -> tuple[int | None, int]:
        return (x, y)

    @node
    def inc_opt_none(x: int | None = 10) -> int:
        if x is None:
            raise ValueError("none:None")
        return x + 1

    @node
    def fb_err_only_fail(err: ValueError) -> int | None:
        raise RuntimeError(f"err_only:{err}")

    @node
    def fb_no_param_fail() -> int | None:
        raise RuntimeError("no_param")

    @node
    def fb_err_and_echo_none(err: ValueError, x: int | None = 99) -> str:
        return f"err:{type(err).__name__},x:{x!r}"

    @node
    def fb_echo_none_plus(x: int | None = 99, tag: str = "t") -> int | None:
        del tag
        return x

    @node
    def echo_x_only(x: int | None) -> int | None:
        return x

    assert await eng.arun(start_none >> (fail_req_none | fb_two_opt)) == (None, 77)
    res_safe_echo = await eng.arun(start_none >> (fail_req_none | safe(fb_echo_none)))
    assert res_safe_echo.value is None
    assert (
        await eng.arun(start_none >> (fail_req_none | loop(fb_echo_none, max_steps=1)))
        is None
    )
    assert (
        await eng.arun(start_none >> (fail_req_none | loop(fb_echo_none, max_steps=2)))
        is None
    )
    with pytest.raises(ValueError, match="none:None"):
        await eng.arun(start_none >> (fail_req_none | loop(inc_opt_none, max_steps=2)))

    # challenger_m45_7 BUG-1/2/3
    assert (
        await eng.arun(start_none >> (fail_req_none | safe(safe(fb_echo_none))))
    ).value.value is None
    assert (
        await eng.arun(
            start_none >> (fail_req_none | (fb_echo_none_plus >> echo_x_only)(tag="u"))
        )
        is None
    )
    res_err_echo = await eng.arun(
        start_none >> (fail_req_none | safe(fb_err_and_echo_none))
    )
    assert res_err_echo.value == "err:ValueError,x:None"
    assert (
        await eng.arun(
            start_none >> (fail_req_none | loop(fb_err_and_echo_none, max_steps=1))
        )
        == "err:ValueError,x:None"
    )
    assert (
        await eng.arun(
            start_none >> (fail_req_none | (fb_err_only_fail | fb_echo_none))
        )
        is None
    )
    assert (
        await eng.arun(start_none >> (fail_req_none | (fb_err_only_fail | fb_req_none)))
        is None
    )
    assert (
        await eng.arun(
            start_none >> (fail_req_none | (fb_no_param_fail | fb_echo_none))
        )
        is None
    )

    # Left-assoc 3-tier route fallback
    @node
    def choose_one() -> int:
        return 1

    @node
    def fail_mid(x: int = 50) -> int:
        raise ValueError(f"mid:{x}")

    @node
    def fb_req(x: int) -> int:
        return x

    @node
    def ok_zero() -> int:
        return 0

    assert (
        await eng.arun(choose_one >> {1: fail_def | fail_mid | fb_req, ...: ok_zero})
        == 10
    )


@pytest.mark.parametrize("use_defaults", [True, False])
async def test_m45_iter5_iter6_wrapped_fallback_error_isolation(
    use_defaults: bool,
) -> None:
    eng = Engine(use_defaults=use_defaults)

    @node
    def start_int() -> int:
        return 42

    @node
    def start_none() -> None:
        return None

    @node
    def start_list() -> list[int]:
        return [1, 2]

    @node
    def fail_def(x: int = 10) -> int:
        raise ValueError(f"def:{x}")

    @node
    def fail_def_rt(x: int = 10) -> int:
        raise RuntimeError(f"rt:{x}")

    @node
    def fail_ve(x: int) -> int:
        raise ValueError(f"ve:{x}")

    @node
    def fail_rt(x: int) -> int:
        raise RuntimeError(f"rt:{x}")

    @node
    def fail_zero_ve() -> int:
        raise ValueError("zero_ve")

    @node
    def fail_req_none(x: int | None) -> int | None:
        raise ValueError(f"rn:{x!r}")

    @node
    def fail_list_ve(xs: list[int]) -> list[int]:
        raise ValueError(f"lve:{xs}")

    @node
    def fail_list_rt(xs: list[int]) -> list[int]:
        raise RuntimeError(f"lrt:{xs}")

    @node
    def fb_err_ve_ok(err: ValueError) -> str:
        return f"ve:{err!r}"

    @node
    def fb_err_ve_ok_str(err: ValueError) -> str:
        return f"ves:{err}"

    @node
    def fb_err_ve_ok_tag(err: ValueError, tag: str = "t") -> str:
        return f"ve:{tag}:{err}"

    @node
    def fb_err_ve_and_x(err: ValueError, x: int) -> str:
        return f"{x}:{type(err).__name__}"

    @node
    def fb_err_ve_fail_rt(err: ValueError) -> str:
        raise RuntimeError(f"from_ve:{err}")

    @node
    def fb_err_rt_ok(err: RuntimeError) -> str:
        return f"rt:{err}"

    @node
    def fb_err_ve_item(err: ValueError, x: int) -> str:
        return f"{x}:{type(err).__name__}"

    @node
    def fb_item_def(x: int = 99) -> str:
        return f"d:{x}"

    @node
    def fb_def(x: int = 99) -> int:
        return x

    @node
    def fb_zero_fail() -> str:
        raise RuntimeError("inner_rt")

    # auditor_m45_5 / challenger_m45_8 Defect 1 across safe, loop, ScopeVertex, Map
    assert (
        await eng.arun(fail_def | safe(fb_err_ve_ok | fb_def))
    ).value == "ve:ValueError('def:10')"
    assert (
        await eng.arun(
            start_int >> (fail_ve | loop(fb_err_ve_ok | fb_def, max_steps=1))
        )
        == "ve:ValueError('ve:42')"
    )
    assert (
        await eng.arun(start_int >> (fail_ve | (fb_err_ve_ok_tag | fb_def)(tag="z")))
        == "ve:z:ve:42"
    )
    assert await eng.arun(
        start_list >> (fail_list_ve | [fb_err_ve_item | fb_item_def, ...])
    ) == ["1:ValueError", "2:ValueError"]
    res_and_x = await eng.arun(start_int >> (fail_ve | safe(fb_err_ve_and_x | fb_def)))
    assert res_and_x.value == "42:ValueError"
    res_zero_ve = await eng.arun(fail_zero_ve | safe(fb_err_ve_ok | fb_def))
    assert res_zero_ve.value == "ve:ValueError('zero_ve')"
    res_req_none = await eng.arun(
        start_none >> (fail_req_none | safe(fb_err_ve_ok | fb_def))
    )
    assert res_req_none.value == "ve:ValueError('rn:None')"

    # Inner chaining fb_err_ve_fail_rt | fb_err_rt_ok and nested safe(...)
    assert (
        await eng.arun(fail_def | safe(fb_err_ve_fail_rt | fb_err_rt_ok))
    ).value == "rt:from_ve:def:10"
    assert (
        await eng.arun(fail_def | safe(fb_err_ve_fail_rt | safe(fb_err_rt_ok | fb_def)))
    ).value.value == "rt:from_ve:def:10"

    # RuntimeError MUST NOT be swallowed by inner ValueError filter
    obs = RecordingObserver()
    obs_eng = Engine(use_defaults=use_defaults, observers=[obs])
    for non_matching in (
        fail_def_rt | safe(fb_err_ve_ok | fb_def),
        start_int >> (fail_rt | loop(fb_err_ve_ok | fb_def, max_steps=1)),
        start_int >> (fail_rt | (fb_err_ve_ok_tag | fb_def)(tag="z")),
        start_list >> (fail_list_rt | [fb_err_ve_item | fb_item_def, ...]),
    ):
        with pytest.raises(RuntimeError):
            await obs_eng.arun(non_matching)
    assert "fb_err_ve_ok" in obs.skipped_names()
    assert "fb_def" in obs.skipped_names()

    # Inner fallback MUST NOT leak outer ValueError
    res_rt = await eng.arun(fail_def | safe(fb_zero_fail | fb_err_rt_ok))
    assert res_rt.value == "rt:inner_rt"

    res_no_leak = await eng.arun(fail_def | safe(fb_zero_fail | fb_err_ve_ok_str))
    assert res_no_leak.ok is False
    assert isinstance(res_no_leak.error, RuntimeError)
    assert str(res_no_leak.error) == "inner_rt"

    # Duplicate err across parallel branches inside fallback raises WiringError
    with pytest.raises(WiringError, match="multiple exception-typed"):
        _ = fail_def | [fb_err_ve_ok | fb_def, fb_err_rt_ok]


async def test_dynamic_subflow_errors_and_max_steps_counting() -> None:
    @node
    def needs_arg(x: int) -> int:
        return x

    @node
    def id_int(x: int) -> int:
        return x

    @node
    def make_unbound_sub() -> Flow[int]:
        return needs_arg >> id_int

    @node
    def make_non_flow() -> Flow[int]:
        return "oops"  # type: ignore[return-value]

    @node
    def recurse_sub(depth: int = 0) -> Flow[int]:
        return recurse_sub(depth=depth + 1) >> id_int

    with pytest.raises(WiringError, match="unbound entry parameter"):
        await Engine().arun(make_unbound_sub)

    with pytest.raises(NodeValidationError) as exc_info:
        await Engine().arun(make_non_flow)
    assert exc_info.value.phase == "output"

    with pytest.raises(MaxStepsError):
        await Engine(max_steps=4).arun(recurse_sub)


def test_result_nested_validation_in_basemodel_dataclass_and_list() -> None:
    @node
    def accept_env(env: _ResultEnvelope) -> _ResultEnvelope:
        return env

    @node
    def accept_box(box: _ResultBox) -> _ResultBox:
        return box

    @node
    def accept_rbox(box: _RevalidatingResultBox) -> _RevalidatingResultBox:
        return box

    @node
    def accept_list(
        items: list[Result[_ResultPayload]],
    ) -> list[Result[_ResultPayload]]:
        return items

    ok_env = _ResultEnvelope(res=Result(ok=True, value=_ResultPayload(n=1)))
    assert accept_env.run(ok_env) == ok_env
    assert accept_box.run({"res": {"ok": True, "value": {"n": 2}}}) == _ResultBox(
        res=Result(ok=True, value=_ResultPayload(n=2))
    )
    assert accept_list.run([{"ok": True, "value": {"n": 3}}]) == [
        Result(ok=True, value=_ResultPayload(n=3))
    ]

    with pytest.raises(NodeValidationError) as env_err:
        accept_env.run({"res": {"ok": True, "value": {"n": "bad"}}})
    assert env_err.value.phase == "input"

    with pytest.raises(NodeValidationError) as box_err:
        accept_box.run({"res": {"ok": True, "value": {"n": "bad"}}})
    assert box_err.value.phase == "input"

    with pytest.raises(NodeValidationError) as box_res_err:
        accept_box.run({"res": Result(ok=True, value="bad")})
    assert box_res_err.value.phase == "input"

    # Outer dataclass without revalidate_instances follows its own config
    stale_box = _ResultBox(res=Result(ok=True, value="bad"))  # type: ignore[arg-type]
    assert accept_box.run(stale_box) == stale_box

    # Outer dataclass with revalidate_instances="always" rejects bad inner Result.value
    with pytest.raises(NodeValidationError) as rbox_err:
        accept_rbox.run(_RevalidatingResultBox(res=Result(ok=True, value="bad")))  # type: ignore[arg-type]
    assert rbox_err.value.phase == "input"

    with pytest.raises(NodeValidationError) as list_err:
        accept_list.run([Result(ok=True, value="bad")])  # type: ignore[list-item]
    assert list_err.value.phase == "input"


def test_flow_err_rule1_precedence_and_right_assoc_nested_fallback() -> None:
    @node
    def primary_fail() -> str:
        raise RuntimeError("boom")

    @node
    def primary_ok() -> str:
        return "ok"

    @node
    def fb_step(k: int, err: ValueError) -> str:
        return f"{k}:{err}"

    @node
    def id_str(s: str) -> str:
        return s

    # Rule 1 Flow(err=...) beats fallback error injection
    preset_flow = primary_fail | (fb_step >> id_str)(k=10, err=ValueError("preset"))
    assert preset_flow.run() == "10:preset"
    assert (primary_ok | (fb_step >> id_str)(k=10, err=ValueError("preset"))).run() == (
        "ok"
    )
    # Nested outer binding preserves Rule 1 precedence
    nested_preset = primary_fail | (fb_step >> id_str)(k=10)(err=ValueError("preset"))
    assert nested_preset.run() == "10:preset"

    # Unbound err still receives primary failure exception
    @node
    def primary_val_fail() -> str:
        raise ValueError("actual")

    assert (primary_val_fail | (fb_step >> id_str)(k=10)).run() == "10:actual"

    # Right-associative nested fallback preserves inner primary default
    @node
    def a_zero() -> int:
        raise RuntimeError("a")

    @node
    def a_def(x: int = 10) -> int:
        raise RuntimeError(f"a:{x}")

    @node
    def b_def(x: int = 10) -> int:
        raise ValueError(f"b:{x}")

    @node
    def b_mid(x: int = 50) -> int:
        raise ValueError(f"b:{x}")

    @node
    def b_req(x: int) -> int:
        raise ValueError(f"br:{x}")

    @node
    def b_zero() -> int:
        raise ValueError("bz")

    @node
    def b_rename(y: int) -> int:
        raise ValueError(f"by:{y}")

    @node
    def c_req(x: int) -> int:
        return x

    @node
    def c_req_y(y: int) -> int:
        return y

    @node
    def c_def(x: int = 99) -> int:
        return x

    @node
    def c_zero() -> int:
        return 77

    assert (a_zero | (b_def | c_req)).run() == 10
    assert (a_zero | (b_def | c_def)).run() == 99
    assert (a_def | (b_mid | c_req)).run() == 10
    assert ((a_def | b_mid) | c_req).run() == 10
    assert (a_def | (b_zero | c_def)).run(x=42) == 42
    assert (a_def | (b_rename | c_req_y)).run(x=42) == 42
    safe_nested = (a_zero | (safe(b_def) | c_req)).run()
    assert isinstance(safe_nested, Result)
    assert safe_nested.ok is False
    assert isinstance(safe_nested.error, ValueError)
    assert str(safe_nested.error) == "b:10"
    assert safe_nested.node_name == "b_def"
    assert (a_zero | (b_def | (b_mid | c_req))).run() == 10
    assert (a_zero | (b_def | c_req_y)).run() == 10
    with pytest.raises(WiringError, match="cannot be satisfied"):
        _ = a_zero | (b_req | c_zero)


def test_parallel_fanout_loop_carry_over_and_immutability_guards() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    def dec(x: int) -> int:
        return x - 1

    @node
    def dec_y(y: int) -> int:
        return y - 1

    @node
    def dec_y_opt(y: int = 0) -> int:
        return y - 1

    @node
    def const_two() -> int:
        return 2

    @node
    def sum_pair(a: int, b: int) -> int:
        return a + b

    @node
    def seed() -> int:
        return 5

    @node
    def p1() -> int:
        return 1

    @node
    def p2() -> int:
        return 2

    # Same-name unpiped parallel fan-out carries single merged entry param
    same_name_loop = ([inc, dec] >> sum_pair) * 2
    assert same_name_loop.run(x=5) == 20

    # Distinct-name required unpiped parallel loop fails eagerly (Option 1)
    with pytest.raises(WiringError, match="at most 1 carry-over"):
        _ = ([inc, dec_y] >> sum_pair) * 2

    # Multi-required unpack target after parallel pipe still rejected
    with pytest.raises(WiringError, match="at most 1 carry-over"):
        _ = [p1, p2] >> loop(sum_pair, max_steps=2)

    # uses_pipe=True feeds current_art to every branch on iteration >= 1
    assert (seed >> loop([inc, dec] >> sum_pair, max_steps=2)).run() == 20
    # dec_y_opt receives current_art=10 on iter 1 (not default 0, which would yield 10)
    assert (seed >> loop([inc, dec_y_opt] >> sum_pair, max_steps=2)).run() == 20
    # iter 0: 2 + (5-1) = 6; iter 1: 2 + (6-1) = 7 (default 0 would yield 1)
    assert (seed >> loop([const_two, dec_y_opt] >> sum_pair, max_steps=2)).run() == 7

    # Read-only Flow.name & immutable NodeSpec.bound_kwargs (MappingProxyType)
    with pytest.raises(AttributeError):
        same_name_loop.name = "mutated"  # type: ignore[misc]
    bound = inc(x=3)
    with pytest.raises(TypeError):
        bound.spec.bound_kwargs["x"] = 999  # type: ignore[index]
    assert bound.run() == 3 + 1


def test_r1b_nested_fallback_defaults_and_reserved_bound_err() -> None:
    @node
    def a_zero() -> int:
        raise RuntimeError("a")

    @node
    def a_def_x5(x: int = 5) -> int:
        raise RuntimeError(f"a:{x}")

    @node
    def b_def_x10(x: int = 10) -> int:
        raise ValueError(f"b:{x}")

    @node
    def c_mid_x20(x: int = 20) -> int:
        raise RuntimeError(f"c:{x}")

    @node
    def d_req_x(x: int) -> int:
        return x

    @node
    def af_xs(xs: list[int]) -> list[int]:
        raise ValueError(f"xs:{xs}")

    @node
    def map_fail(xs: int, scale: int = 10) -> int:
        raise RuntimeError(f"{xs}:{scale}")

    @node
    def c_req_scale(scale: int) -> int:
        return scale

    # Bug 1: unmatched defaults survive loop, map, and left-inside-right fallback
    assert (a_zero | (loop(b_def_x10, max_steps=1) | d_req_x)).run() == 10
    assert (af_xs | ([map_fail, ...] | c_req_scale)).run(xs=[1, 2]) == 10
    assert (a_zero | ((b_def_x10 | c_mid_x20) | d_req_x)).run() == 10
    assert (a_def_x5 | ((b_def_x10 | c_mid_x20) | d_req_x)).run() == 5

    # Bug 2: Rule 1 Flow(err=...) beats fallback error injection inside loop and map
    @node
    def primary_fail() -> str:
        raise RuntimeError("boom")

    @node
    def fb_p1(err: ValueError | None = None) -> str:
        return f"p1:{err}"

    @node
    def primary_fail_xs(xs: list[int]) -> list[str]:
        raise RuntimeError(f"xs:{xs}")

    @node
    def fb_item(xs: int, err: ValueError | None = None) -> str:
        return f"{xs}:{err}"

    @node
    def id_list(items: list[str]) -> list[str]:
        return items

    assert (
        primary_fail | (loop(fb_p1, max_steps=1))(err=ValueError("preset"))
    ).run() == "p1:preset"
    assert (primary_fail | (loop(fb_p1, max_steps=1))(err=None)).run() == "p1:None"
    assert (
        primary_fail_xs | ([fb_item, ...] >> id_list)(err=ValueError("preset"))
    ).run(xs=[1, 2]) == ["1:preset", "2:preset"]
    assert (primary_fail_xs | ([fb_item, ...] >> id_list)(err=None)).run(xs=[1, 2]) == [
        "1:None",
        "2:None",
    ]


def test_py310_generic_alias_fallback_and_retry_guards() -> None:
    @node
    def fail_items(items: list[int]) -> int:
        raise ValueError(f"bad:{len(items)}")

    @node
    def recover_with_items_and_err(items: list[int], err: ValueError) -> str:
        return f"{items}:{err}"

    @node
    def recover_items_only(items: list[int]) -> str:
        return f"items:{items}"

    assert (fail_items | recover_with_items_and_err).run(items=[1, 2]) == (
        "[1, 2]:bad:2"
    )
    assert (fail_items | recover_items_only).run(items=[3, 4]) == "items:[3, 4]"

    @node
    def fail_payload(err: Any) -> str:
        raise ValueError("boom")

    @node
    def recover_generic_exc(err: _GenericExc[int]) -> str:
        return f"payload:{err}"

    @node
    def recover_generic_exc_union(err: _GenericExc[int] | ValueError) -> str:
        return f"union:{err}"

    no_val_engine = Engine(use_defaults=False)
    assert (
        no_val_engine.run(fail_payload | recover_generic_exc, err="raw")
        == "payload:raw"
    )
    assert (
        no_val_engine.run(fail_payload | recover_generic_exc_union, err="raw")
        == "union:raw"
    )

    bad_retry: Any = (list[int],)
    with pytest.raises(
        TypeError, match="retry_on must contain only Exception subclasses"
    ):
        RetryPolicy(retry_on=bad_retry)

    bad_generic_exc: Any = (_GenericExc[int],)
    with pytest.raises(
        TypeError, match="retry_on must contain only Exception subclasses"
    ):
        RetryPolicy(retry_on=bad_generic_exc)
