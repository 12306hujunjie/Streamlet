"""Contract tests for Streamlet v3 static compiler and portability validator."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import pytest

from streamlet.ast import (
    PATH_CATCH_TRY,
    PATH_FLOW_RESULT,
    PATH_ROUTE_DECISION,
    PATH_ROUTE_DEFAULT,
    PATH_SAFE,
    PATH_SUBFLOW,
    Bind,
    Catch,
    Error,
    Expr,
    Loop,
    Map,
    Named,
    NodeExpr,
    NodeSpec,
    OutputRef,
    Par,
    RetryPolicy,
    Route,
    Safe,
    Seq,
    Wait,
    format_step_path,
    loop_segment,
    map_segment,
    node_segment,
    route_branch_segment,
    seq_segment,
    wait_segment,
)
from streamlet.exceptions import ReplayDeterminismError, WiringError
from streamlet.spi import (
    BackendCapabilities,
    NextFn,
    NodeCall,
    NodeOutcome,
    NodeStatus,
    StepRecord,
)
from streamlet.validator import (
    PATH_LOOP_WILDCARD,
    PATH_MAP_WILDCARD,
    PipeMode,
    check_backend_capabilities,
    compile_flow,
    to_static_path,
    validate_executed_prefix,
    validate_portable,
)

FORBIDDEN_SANDBOX_MODULES = (
    "pydantic",
    "pydantic_core",
    "anyio",
    "tenacity",
    "threading",
    "uuid",
    "random",
    "logging",
    "asyncio",
)


# ---------------------------------------------------------------------------
# Module-level helper callables (portable)
# ---------------------------------------------------------------------------


def _fn_zero() -> int:
    return 1


def _fn_one(x: int) -> int:
    return x + 1


def _fn_two(x: int, y: int) -> int:
    return x + y


def _fn_two_opt_second(x: int, y: int = 10) -> int:
    return x + y


def _fn_default(x: int = 0) -> int:
    return x


def _fn_kw_only_opt(*, msg: str = "done") -> str:
    return msg


def _fn_kw_only_req(x: int, *, flag: bool) -> int:
    return x if flag else -x


def _fn_varargs(*args: Any) -> tuple[Any, ...]:
    return args


def _fn_varkw(**kwargs: Any) -> dict[str, Any]:
    return kwargs


def _fn_four(a: int, b: int, c: int = 0, d: int = 0) -> int:
    return a + b + c + d


def _fn_accepts_x(x: int = 0) -> int:
    return x


def _fn_accepts_x_and_y(x: int = 0, y: int = 0) -> int:
    return x + y


def _until_done(val: Any) -> bool:
    return bool(val)


class _PortableCallable:
    def __call__(self, x: int) -> int:
        return x


class _PortablePredicate:
    def __call__(self, val: Any) -> bool:
        return bool(val)


class _ReplaySafeMiddleware:
    replay_safe: bool = True

    async def __call__(self, call: NodeCall, call_next: NextFn) -> NodeOutcome:
        return await call_next(call)


class _UnsafeMiddleware:
    replay_safe: bool = False

    async def __call__(self, call: NodeCall, call_next: NextFn) -> NodeOutcome:
        return await call_next(call)


def _node(
    node_id: str,
    name: str,
    fn: Any = _fn_one,
    *,
    retry: RetryPolicy | None = None,
    timeout_s: float | None = None,
    void: bool = False,
    spawns: tuple[Expr, ...] = (),
) -> NodeExpr:
    return NodeExpr(
        spec=NodeSpec(
            id=node_id,
            name=name,
            fn=fn,
            is_async=False,
            retry=retry,
            timeout_s=timeout_s,
            void=void,
            spawns=spawns,
        )
    )


# ---------------------------------------------------------------------------
# 1. Path Normalization
# ---------------------------------------------------------------------------


def test_to_static_path_normalizes_dynamic_map_and_loop_segments() -> None:
    raw = (
        seq_segment(0),
        map_segment(3),
        loop_segment(12),
        "m",
        "i",
        "map_literal",
        "init",
        node_segment("step"),
    )
    assert to_static_path(raw) == (
        "s0",
        PATH_MAP_WILDCARD,
        PATH_LOOP_WILDCARD,
        "m",
        "i",
        "map_literal",
        "init",
        "@step",
    )


# ---------------------------------------------------------------------------
# 2. Arity Wiring, Pipe Clearing & Par Unpacking
# ---------------------------------------------------------------------------


def test_compile_flow_single_par_discard_and_arity_errors() -> None:
    src = _node("pkg:src", "src", _fn_one)
    one = _node("pkg:one", "one", _fn_one)
    two = _node("pkg:two", "two", _fn_two)
    zero = _node("pkg:zero", "zero", _fn_zero)
    kw_opt = _node("pkg:kw_opt", "kw_opt", _fn_kw_only_opt)
    varargs = _node("pkg:varargs", "varargs", _fn_varargs)
    varkw = _node("pkg:varkw", "varkw", _fn_varkw)
    opt2 = _node("pkg:opt2", "opt2", _fn_two_opt_second)

    # Single pipe -> SINGLE, DISCARD (0-arg, kw-only, **kwargs), *args.
    seq_single = Seq(steps=(src, one, zero, kw_opt, varkw, varargs))
    compiled_single = compile_flow(seq_single)
    assert compiled_single.pipe_modes[("s0", "@src")] is PipeMode.NONE
    assert compiled_single.pipe_modes[("s1", "@one")] is PipeMode.SINGLE
    assert compiled_single.pipe_modes[("s2", "@zero")] is PipeMode.DISCARD
    assert compiled_single.pipe_modes[("s3", "@kw_opt")] is PipeMode.DISCARD
    assert compiled_single.pipe_modes[("s4", "@varkw")] is PipeMode.DISCARD
    assert compiled_single.pipe_modes[("s5", "@varargs")] is PipeMode.SINGLE

    # Par(2) -> UNPACK_PAR (2-arg & *args), SINGLE (1-arg tuple), DISCARD (0-arg).
    par2 = Par(branches=(src, one))
    assert (
        compile_flow(Seq(steps=(par2, two))).pipe_modes[("s1", "@two")]
        is PipeMode.UNPACK_PAR
    )
    assert (
        compile_flow(Seq(steps=(par2, varargs))).pipe_modes[("s1", "@varargs")]
        is PipeMode.UNPACK_PAR
    )
    assert (
        compile_flow(Seq(steps=(par2, one))).pipe_modes[("s1", "@one")]
        is PipeMode.SINGLE
    )
    assert (
        compile_flow(Seq(steps=(par2, zero))).pipe_modes[("s1", "@zero")]
        is PipeMode.DISCARD
    )

    # Keyword-bound first positional param with optional second param -> DISCARD.
    bound_opt = Bind(expr=opt2, kwargs={"x": 5})
    assert (
        compile_flow(Seq(steps=(src, bound_opt))).pipe_modes[("s1", "@opt2")]
        is PipeMode.DISCARD
    )

    # Mismatched arities raise WiringError.
    with pytest.raises(WiringError, match="cannot accept single piped value"):
        compile_flow(Seq(steps=(src, two)))

    par3 = Par(branches=(src, one, zero))
    with pytest.raises(WiringError, match="cannot accept Par output of arity 3"):
        compile_flow(Seq(steps=(par3, two)))

    # Unbound required keyword-only parameter raises WiringError.
    kw_req = _node("pkg:kw_req", "kw_req", _fn_kw_only_req)
    with pytest.raises(WiringError, match="unbound keyword-only parameter 'flag'"):
        compile_flow(Seq(steps=(src, kw_req)))
    # Binding the required keyword-only parameter succeeds.
    assert (
        compile_flow(
            Seq(steps=(src, Bind(expr=kw_req, kwargs={"flag": True})))
        ).pipe_modes[("s1", "@kw_req")]
        is PipeMode.SINGLE
    )

    # Keyword-binding first positional param blocks required second positional param.
    with pytest.raises(WiringError, match="cannot be filled positionally"):
        compile_flow(Seq(steps=(src, Bind(expr=two, kwargs={"x": 1}))))


def test_void_route_catch_safe_wait_and_loop_pipe_semantics() -> None:
    src = _node("pkg:src", "src", _fn_one)
    void_n = _node("pkg:void", "void", _fn_one, void=True)
    void_zero = _node("pkg:void_zero", "void_zero", _fn_zero, void=True)
    zero = _node("pkg:zero", "zero", _fn_zero)
    default_n = _node("pkg:default", "default", _fn_default)
    req = _node("pkg:req", "req", _fn_one)
    two = _node("pkg:two", "two", _fn_two)

    # @node(void=True) clears pipe: 0-arg/default ok; req-arg/Map/Route fail.
    compiled_void = compile_flow(Seq(steps=(void_n, zero, void_zero, default_n)))
    assert compiled_void.pipe_modes[("s1", "@zero")] is PipeMode.NONE
    assert compiled_void.pipe_modes[("s3", "@default")] is PipeMode.NONE

    with pytest.raises(WiringError, match="upstream cleared the pipeline"):
        compile_flow(Seq(steps=(void_n, req)))
    with pytest.raises(WiringError, match="Map requires an iterable input"):
        compile_flow(Seq(steps=(void_n, Map(body=req))))
    with pytest.raises(WiringError, match="Route requires a route key"):
        compile_flow(Seq(steps=(void_n, Route(branches=(("a", zero),)))))

    # Route consumes route key and clears pipe for its branches.
    with pytest.raises(WiringError, match="upstream cleared the pipeline"):
        compile_flow(Seq(steps=(src, Route(branches=(("a", req),)))))

    # Route output merging: all-empty -> empty, all-Par(2) -> Par(2), mixed -> single.
    route_no_def = Route(branches=(("a", zero),))
    assert (
        compile_flow(Seq(steps=(src, route_no_def, req))).pipe_modes[("s2", "@req")]
        is PipeMode.SINGLE
    )
    route_all_void = Route(branches=(("a", void_zero),), default=void_zero)
    assert (
        compile_flow(Seq(steps=(src, route_all_void, default_n))).pipe_modes[
            ("s2", "@default")
        ]
        is PipeMode.NONE
    )
    route_all_par = Route(
        branches=(("a", Par(branches=(zero, zero))),),
        default=Par(branches=(zero, zero)),
    )
    assert (
        compile_flow(Seq(steps=(src, route_all_par, two))).pipe_modes[("s2", "@two")]
        is PipeMode.UNPACK_PAR
    )
    route_mixed = Route(
        branches=(("a", Par(branches=(zero, zero))),),
        default=zero,
    )
    assert (
        compile_flow(Seq(steps=(src, route_mixed, req))).pipe_modes[("s2", "@req")]
        is PipeMode.SINGLE
    )

    # Safe always outputs SINGLE (Result[T]) even around void node.
    assert (
        compile_flow(Seq(steps=(Safe(expr=void_zero), req))).pipe_modes[("s1", "@req")]
        is PipeMode.SINGLE
    )

    # Wait: NONE at entry or after void, DISCARD after producing step, outputs SINGLE.
    w_entry = Wait(key="entry")
    assert compile_flow(w_entry).pipe_modes[(wait_segment("entry"),)] is PipeMode.NONE
    w_after_void = Wait(key="after_void")
    assert (
        compile_flow(Seq(steps=(void_zero, w_after_void))).pipe_modes[
            ("s1", wait_segment("after_void"))
        ]
        is PipeMode.NONE
    )
    w_after_src = Wait(key="after_src")
    compiled_wait = compile_flow(Seq(steps=(src, w_after_src, req)))
    assert (
        compiled_wait.pipe_modes[("s1", wait_segment("after_src"))] is PipeMode.DISCARD
    )
    assert compiled_wait.pipe_modes[("s2", "@req")] is PipeMode.SINGLE

    # Loop: max_steps=1 has no repeat modes; max_steps>1 validates entry layer only.
    loop_once = Loop(body=req, max_steps=1)
    assert compile_flow(loop_once).loop_repeat_modes == {}

    loop_multi = Loop(
        body=Seq(
            steps=(
                Catch(primary=req, handlers=((ValueError, zero),)),
                Route(branches=(("ok", zero),), default=Wait(key="tick")),
            )
        ),
        max_steps=3,
    )
    compiled_loop = compile_flow(loop_multi)
    assert (
        compiled_loop.pipe_modes[(PATH_LOOP_WILDCARD, "s0", PATH_CATCH_TRY, "@req")]
        is PipeMode.NONE
    )
    assert (
        compiled_loop.loop_repeat_modes[
            (PATH_LOOP_WILDCARD, "s0", PATH_CATCH_TRY, "@req")
        ]
        is PipeMode.SINGLE
    )
    # Non-entry steps inside Loop Seq do NOT leak into loop_repeat_modes.
    assert (
        PATH_LOOP_WILDCARD,
        "s1",
        PATH_ROUTE_DEFAULT,
        wait_segment("tick"),
    ) not in compiled_loop.loop_repeat_modes

    # Entry-layer Wait, Map, Route, Safe, and nested Loop inside Loop(max_steps > 1).
    compiled_wait_loop = compile_flow(Loop(body=Wait(key="tick"), max_steps=2))
    assert (
        compiled_wait_loop.loop_repeat_modes[(PATH_LOOP_WILDCARD, wait_segment("tick"))]
        is PipeMode.DISCARD
    )
    compile_flow(Loop(body=Map(body=req), max_steps=2))
    compile_flow(Loop(body=Route(branches=(("ok", zero),)), max_steps=2))
    compile_flow(Loop(body=Safe(expr=req), max_steps=2))
    opt2 = _node("pkg:opt2_loop", "opt2_loop", _fn_two_opt_second)
    nested_par_loop = compile_flow(
        Loop(
            body=Seq(
                steps=(
                    Par(branches=(req, req)),
                    Loop(body=opt2, max_steps=2),
                )
            ),
            max_steps=2,
        )
    )
    # Inner Loop's iter-0 pipe_mode stays UNPACK_PAR (not overwritten by outer repeat).
    assert (
        nested_par_loop.pipe_modes[
            (PATH_LOOP_WILDCARD, "s1", PATH_LOOP_WILDCARD, "@opt2_loop")
        ]
        is PipeMode.UNPACK_PAR
    )
    assert (
        nested_par_loop.loop_repeat_modes[
            (PATH_LOOP_WILDCARD, "s1", PATH_LOOP_WILDCARD, "@opt2_loop")
        ]
        is PipeMode.SINGLE
    )

    # Void loop body requiring positional input fails on repeat iteration.
    with pytest.raises(WiringError, match="upstream cleared the pipeline"):
        compile_flow(Loop(body=void_n, max_steps=2))


# ---------------------------------------------------------------------------
# 3. Lexical .out Resolution, Scope Depth & retained_expr_ids
# ---------------------------------------------------------------------------


def test_out_ref_resolution_penetration_disambiguation_and_retained_ids() -> None:
    a = _node("pkg:a", "a", _fn_one)
    unused = _node("pkg:unused", "unused", _fn_one)
    consumer = _node("pkg:consumer", "consumer", _fn_two)

    # Upstream NodeExpr.out in Seq + GC of unreferenced outputs.
    flow_basic = Seq(
        steps=(
            a,
            unused,
            Bind(expr=consumer, kwargs={"y": OutputRef(target=a)}),
        )
    )
    compiled_basic = compile_flow(flow_basic)
    assert compiled_basic.retained_expr_ids == frozenset({id(a)})
    ref_a = compiled_basic.resolved_refs[id(a)]
    assert ref_a.scope_depth == 0
    assert ref_a.rel_path == ("s0", "@a")

    # Bare NodeExpr.out penetrates unique Bind(node), and Bind.out resolves too.
    bound_a = Bind(expr=a, kwargs={"x": 10})
    consumer_b = _node("pkg:cb", "cb", _fn_two)
    flow_penetrate = Seq(
        steps=(
            bound_a,
            Bind(expr=consumer, kwargs={"y": OutputRef(target=a)}),
            Bind(expr=consumer_b, kwargs={"y": OutputRef(target=bound_a)}),
        )
    )
    compiled_pen = compile_flow(flow_penetrate)
    assert compiled_pen.retained_expr_ids == frozenset({id(a), id(bound_a)})
    assert compiled_pen.resolved_refs[id(a)].rel_path == ("s0", "@a")
    assert compiled_pen.resolved_refs[id(bound_a)].rel_path == ("s0",)

    # Ambiguous multiple Bind(node) (duplicate AST node) fails with hint to use named().
    flow_ambiguous = Seq(
        steps=(
            Bind(expr=a, kwargs={"x": 1}),
            Bind(expr=a, kwargs={"x": 2}),
            Bind(expr=consumer, kwargs={"y": OutputRef(target=a)}),
        )
    )
    with pytest.raises(WiringError, match="named\\(\\)"):
        compile_flow(flow_ambiguous)

    # named() disambiguates duplicate AST node occurrences cleanly.
    first_a = Named(alias="first", expr=Bind(expr=a, kwargs={"x": 1}))
    second_a = Named(alias="second", expr=Bind(expr=a, kwargs={"x": 2}))
    flow_named = Seq(
        steps=(
            first_a,
            second_a,
            Bind(expr=consumer, kwargs={"y": OutputRef(target=first_a)}),
        )
    )
    compiled_named = compile_flow(flow_named)
    assert compiled_named.retained_expr_ids == frozenset({id(first_a)})
    assert compiled_named.resolved_refs[id(first_a)].rel_path == ("s0", "n[first]")

    # Par branch output is visible downstream, NOT to a sibling branch.
    b = _node("pkg:b", "b", _fn_one)
    flow_after_par = Seq(
        steps=(
            Par(branches=(a, b)),
            Bind(expr=consumer, kwargs={"y": OutputRef(target=a)}),
        )
    )
    compiled_par = compile_flow(flow_after_par)
    assert compiled_par.resolved_refs[id(a)].rel_path == ("s0", "p0", "@a")

    with pytest.raises(WiringError, match="outside the current lexical scope"):
        compile_flow(Par(branches=(a, Bind(expr=consumer, kwargs={"y": OutputRef(a)}))))


def test_out_ref_nested_map_loop_scopes_and_forbidden_cross_scope() -> None:
    outer = _node("pkg:outer", "outer", _fn_one)
    map_step = _node("pkg:map_step", "map_step", _fn_one)
    loop_step = _node("pkg:loop_step", "loop_step", _fn_one)
    use_all = _node("pkg:use_all", "use_all", _fn_four)
    orphan = _node("pkg:orphan", "orphan", _fn_one)
    consumer = _node("pkg:consumer", "consumer", _fn_two)
    zero = _node("pkg:zero", "zero", _fn_zero)

    # Nested Map -> Loop can reference root (depth 0), Map (1), Loop (2).
    nested = Seq(
        steps=(
            outer,
            Map(
                body=Seq(
                    steps=(
                        map_step,
                        Loop(
                            body=Seq(
                                steps=(
                                    loop_step,
                                    Bind(
                                        expr=use_all,
                                        kwargs={
                                            "b": OutputRef(target=outer),
                                            "c": OutputRef(target=map_step),
                                            "d": OutputRef(target=loop_step),
                                        },
                                    ),
                                )
                            ),
                            max_steps=2,
                        ),
                    )
                )
            ),
        )
    )
    compiled = compile_flow(nested)
    assert compiled.resolved_refs[id(outer)].scope_depth == 0
    assert compiled.resolved_refs[id(outer)].rel_path == ("s0", "@outer")
    assert compiled.resolved_refs[id(map_step)].scope_depth == 1
    assert compiled.resolved_refs[id(map_step)].rel_path == ("s0", "@map_step")
    assert compiled.resolved_refs[id(loop_step)].scope_depth == 2
    assert compiled.resolved_refs[id(loop_step)].rel_path == ("s0", "@loop_step")
    assert compiled.retained_expr_ids == frozenset(
        {id(outer), id(map_step), id(loop_step)}
    )

    # Target not in workflow raises WiringError.
    with pytest.raises(WiringError, match="not part of this workflow"):
        compile_flow(Bind(expr=consumer, kwargs={"y": OutputRef(target=orphan)}))

    # Downstream target in Seq raises WiringError.
    with pytest.raises(WiringError, match="outside the current lexical scope"):
        compile_flow(
            Seq(
                steps=(
                    Bind(expr=consumer, kwargs={"y": OutputRef(target=outer)}),
                    outer,
                )
            )
        )

    # Forbidden .out from outside into Map / Loop / Route / Catch / Safe.
    containers: list[Expr] = [
        Map(body=map_step),
        Loop(body=map_step, max_steps=2),
        Route(branches=(("a", zero),), default=Named(alias="r", expr=zero)),
        Catch(primary=map_step, default=zero),
        Safe(expr=map_step),
    ]
    for container in containers:
        target_inside = (
            container.default
            if isinstance(container, Route) and container.default is not None
            else map_step
        )
        flow = Seq(
            steps=(
                outer,
                container,
                Bind(expr=consumer, kwargs={"y": OutputRef(target=target_inside)}),
            )
        )
        with pytest.raises(WiringError, match="outside the current lexical scope"):
            compile_flow(flow)


# ---------------------------------------------------------------------------
# 4. Bind Entry-Layer Rules & Catch Error Sentinel Scope
# ---------------------------------------------------------------------------


def test_bind_entry_layer_rules_and_nested_binds() -> None:
    a = _node("pkg:a", "a", _fn_accepts_x)
    b = _node("pkg:b", "b", _fn_accepts_x_and_y)
    no_x = _node("pkg:no_x", "no_x", _fn_zero)
    four = _node("pkg:four", "four", _fn_four)

    # [a, b](x=1) succeeds when every branch accepts x, fails when any branch rejects x.
    compile_flow(Bind(expr=Par(branches=(a, b)), kwargs={"x": 1}))
    with pytest.raises(WiringError, match="Invalid argument binding"):
        compile_flow(Bind(expr=Par(branches=(a, no_x)), kwargs={"x": 1}))

    # Duplicate keyword binding across nested Binds fails.
    with pytest.raises(WiringError, match="Duplicate keyword argument binding"):
        compile_flow(
            Bind(expr=Bind(expr=b, kwargs={"x": 1}), kwargs={"x": 2}),
        )

    # Non-overlapping nested Bind merges positional (inner then outer) & kwargs.
    compile_flow(
        Bind(
            expr=Bind(expr=four, args=(1,), kwargs={"c": 3}),
            args=(2,),
            kwargs={"d": 4},
        )
    )

    # Bind penetrates Named, Safe, Seq (first step), Catch (primary), Loop (iter 0).
    compile_flow(Bind(expr=Named(alias="n", expr=a), kwargs={"x": 1}))
    compile_flow(Bind(expr=Safe(expr=a), kwargs={"x": 1}))
    compile_flow(Bind(expr=Seq(steps=(a, b)), kwargs={"x": 1}))
    compile_flow(Bind(expr=Catch(primary=a, default=no_x), kwargs={"x": 1}))
    compile_flow(Bind(expr=Loop(body=a, max_steps=2), kwargs={"x": 1}))

    # Bind cannot target Map, Route, or Wait entry layers.
    for forbidden_target in (
        Map(body=a),
        Route(branches=(("k", no_x),)),
        Wait(key="approve"),
    ):
        with pytest.raises(WiringError, match="Bind cannot bind arguments"):
            compile_flow(Bind(expr=forbidden_target, kwargs={"x": 1}))


def test_catch_error_sentinel_scope() -> None:
    primary = _node("pkg:primary", "primary", _fn_one)
    fb_step1 = _node("pkg:fb1", "fb1", _fn_two)
    fb_step2 = _node("pkg:fb2", "fb2", _fn_two)

    # Valid inside Catch typed handler and multi-step default fallback (pos & kw).
    valid_catch = Catch(
        primary=primary,
        handlers=((ValueError, Bind(expr=fb_step1, args=(Error,))),),
        default=Seq(
            steps=(
                Bind(expr=fb_step1, kwargs={"y": Error}),
                Bind(expr=fb_step2, kwargs={"y": Error}),
            )
        ),
    )
    compile_flow(valid_catch)

    # Invalid outside Catch (root, Catch.primary, after Catch).
    with pytest.raises(WiringError, match="Error sentinel can only be used inside"):
        compile_flow(Bind(expr=fb_step1, kwargs={"y": Error}))

    with pytest.raises(WiringError, match="Error sentinel can only be used inside"):
        compile_flow(
            Catch(
                primary=Bind(expr=fb_step1, kwargs={"y": Error}),
                default=primary,
            )
        )

    with pytest.raises(WiringError, match="Error sentinel can only be used inside"):
        compile_flow(
            Seq(
                steps=(
                    Catch(primary=primary, default=primary),
                    Bind(expr=fb_step1, kwargs={"y": Error}),
                )
            )
        )


# ---------------------------------------------------------------------------
# 5. Scope Assets (spawns, wait_schemas), Capabilities & Portability
# ---------------------------------------------------------------------------


def test_compile_flow_collects_spawns_wait_schemas_and_capabilities() -> None:
    spawned_wait = Wait(key="w1", schema=dict)
    dup_wait = Wait(key="w2", schema=dict)
    none_wait = Wait(key="w3", schema=None)
    spawned_node = _node(
        "pkg:spawned",
        "spawned",
        _fn_one,
        retry=RetryPolicy(max_attempts=2),
        timeout_s=5.0,
    )
    spawned_flow = Seq(steps=(spawned_node, spawned_wait, dup_wait, none_wait))
    # Shared spawned target reachable from two nodes verifies visited deduplication.
    second_spawner = _node("pkg:second", "second", _fn_one, spawns=(spawned_flow,))
    root_node = _node(
        "pkg:root",
        "root",
        _fn_one,
        spawns=(spawned_flow, second_spawner),
    )
    compiled = compile_flow(Seq(steps=(root_node, Wait(key="top", schema=str))))

    assert set(compiled.node_specs) == {"pkg:root"}
    assert set(compiled.all_node_specs) == {"pkg:root", "pkg:second", "pkg:spawned"}
    assert compiled.wait_schemas == (str, dict)
    assert compiled.has_retry is True
    assert compiled.has_timeout is True

    # Capability checks: retry, timeout, event_sourced, replay_safe, cross_process.
    with pytest.raises(WiringError, match="supports_retry=False"):
        check_backend_capabilities(
            compiled, BackendCapabilities(supports_retry=False, supports_timeout=True)
        )
    with pytest.raises(WiringError, match="supports_timeout=False"):
        check_backend_capabilities(
            compiled, BackendCapabilities(supports_retry=True, supports_timeout=False)
        )
    with pytest.raises(WiringError, match="mutually exclusive with Checkpointer"):
        check_backend_capabilities(
            compiled,
            BackendCapabilities(
                supports_retry=True, supports_timeout=True, event_sourced=True
            ),
            has_checkpointer=True,
        )
    with pytest.raises(WiringError, match="replay_safe=False"):
        check_backend_capabilities(
            compiled,
            BackendCapabilities(
                supports_retry=True, supports_timeout=True, event_sourced=True
            ),
            middlewares=(_ReplaySafeMiddleware(), _UnsafeMiddleware()),
        )

    # Passing combinations succeed.
    check_backend_capabilities(
        compiled,
        BackendCapabilities(
            supports_retry=True,
            supports_timeout=True,
            event_sourced=True,
            cross_process=True,
        ),
        middlewares=(_ReplaySafeMiddleware(),),
    )
    check_backend_capabilities(
        compiled,
        BackendCapabilities(supports_retry=True, supports_timeout=True),
        has_checkpointer=True,
    )

    # Local in-process run without checkpointer skips portability check.
    def local_fn(x: int) -> int:
        return x

    local_compiled = compile_flow(_node("pkg:local", "local", local_fn))
    check_backend_capabilities(
        local_compiled,
        BackendCapabilities(cross_process=False),
        has_checkpointer=False,
    )
    # cross_process or has_checkpointer automatically invokes validate_portable().
    with pytest.raises(WiringError, match="local callable"):
        check_backend_capabilities(
            local_compiled, BackendCapabilities(cross_process=True)
        )
    with pytest.raises(WiringError, match="local callable"):
        check_backend_capabilities(
            local_compiled, BackendCapabilities(), has_checkpointer=True
        )


def test_validate_portable_accepts_and_rejects_all_rules() -> None:
    # Portable nodes, callable instances, reused id+fn, and portable Loops.
    portable_a = _node("pkg:a", "a", _fn_one)
    portable_obj = _node("pkg:obj", "obj", _PortableCallable())
    portable_loop = Loop(body=portable_a, max_steps=2, until=_until_done)
    portable_loop_obj = Loop(body=portable_a, max_steps=2, until=_PortablePredicate())
    portable_loop_none = Loop(body=portable_a, max_steps=2, until=None)
    portable_flow = Seq(
        steps=(
            portable_a,
            portable_a,
            portable_obj,
            portable_loop,
            portable_loop_obj,
            portable_loop_none,
        )
    )
    validate_portable(portable_flow)
    validate_portable(compile_flow(portable_flow))

    # __main__ function with explicit non-__main__ id is accepted.
    def _make_main_fn() -> Any:
        def fn(x: int) -> int:
            return x

        fn.__module__ = "__main__"
        fn.__qualname__ = "top_main_fn"
        return fn

    main_fn = _make_main_fn()
    validate_portable(_node("explicit:main_fn", "main_fn", main_fn))

    # __main__ function with auto-derived __main__.* id is rejected.
    with pytest.raises(WiringError, match="defined in '__main__'"):
        validate_portable(_node("__main__.top_main_fn", "main_fn", main_fn))

    # <locals> node rejected.
    def local_step(x: int) -> int:
        return x

    with pytest.raises(WiringError, match="local callable"):
        validate_portable(_node("pkg:local", "local", local_step))

    # <lambda> node rejected (bare <lambda> qualname hits lambda check).
    lam: Any = lambda x: x  # noqa: E731
    lam.__qualname__ = "<lambda>"
    with pytest.raises(WiringError, match="anonymous lambda"):
        validate_portable(_node("pkg:lam", "lam", lam))

    # Duplicate node.id bound to two distinct functions is rejected.
    dup1 = _node("pkg:dup", "dup1", _fn_one)
    dup2 = _node("pkg:dup", "dup2", _fn_default)
    with pytest.raises(WiringError, match="Duplicate node id 'pkg:dup'"):
        validate_portable(Seq(steps=(dup1, dup2)))

    # Anonymous lambda Loop.until rejected.
    lam_pred: Any = lambda v: bool(v)  # noqa: E731
    lam_pred.__qualname__ = "<lambda>"
    with pytest.raises(WiringError, match="anonymous lambda"):
        validate_portable(Loop(body=portable_a, max_steps=2, until=lam_pred))

    # Local Loop.until rejected.
    def local_pred(v: Any) -> bool:
        return bool(v)

    with pytest.raises(WiringError, match="local callable"):
        validate_portable(Loop(body=portable_a, max_steps=2, until=local_pred))

    # __main__ Loop.until rejected.
    with pytest.raises(WiringError, match="defined in '__main__'"):
        validate_portable(Loop(body=portable_a, max_steps=2, until=main_fn))

    # Shared portable spawned target reachable via two paths deduplicates cleanly.
    shared_spawn = _node("pkg:shared", "shared", _fn_one)
    spawner_mid = _node("pkg:mid", "mid", _fn_one, spawns=(shared_spawn,))
    spawner_ok = _node(
        "pkg:spawner_ok", "spawner_ok", _fn_one, spawns=(shared_spawn, spawner_mid)
    )
    validate_portable(spawner_ok)

    # Unportable node inside recursive spawns is rejected.
    bad_spawn = _node("pkg:bad_spawn", "bad_spawn", local_step)
    spawner = _node("pkg:spawner", "spawner", _fn_one, spawns=(bad_spawn,))
    with pytest.raises(WiringError, match="local callable"):
        validate_portable(spawner)


# ---------------------------------------------------------------------------
# 6. Executed Prefix Validation (allow_downstream_changes)
# ---------------------------------------------------------------------------


def test_validate_executed_prefix_accepts_downstream_edits_and_rejects_divergence() -> (
    None
):
    a = _node("pkg:a", "a", _fn_one)
    b = _node("pkg:b", "b", _fn_zero)
    c = _node("pkg:c", "c", _fn_zero)
    d = _node("pkg:d", "d", _fn_one)

    flow_v2 = Seq(
        steps=(
            a,
            Map(body=Loop(body=a, max_steps=3)),
            Route(branches=(("fast", b),), default=c),
            Catch(primary=Wait(key="approve"), default=c),
            Safe(expr=b),
            d,  # newly added downstream node
        )
    )
    compiled_v2 = compile_flow(flow_v2)

    valid_steps = {
        format_step_path((PATH_FLOW_RESULT,)): StepRecord(
            run_id="r1", step_path=format_step_path((PATH_FLOW_RESULT,))
        ),
        format_step_path(("s0", PATH_SUBFLOW, "@dyn")): StepRecord(
            run_id="r1",
            step_path=format_step_path(("s0", PATH_SUBFLOW, "@dyn")),
            node_id="pkg:dyn",
        ),
        format_step_path(("s0", "@a")): StepRecord(
            run_id="r1", step_path="/s0/@a", node_id="pkg:a"
        ),
        format_step_path(("s1", map_segment(2), loop_segment(1), "@a")): StepRecord(
            run_id="r1", step_path="/s1/m2/i1/@a", node_id="pkg:a"
        ),
        format_step_path(("s2", PATH_ROUTE_DECISION)): StepRecord(
            run_id="r1",
            step_path="/s2/$route",
            node_id=None,
            payload=route_branch_segment(0),
        ),
        format_step_path(("s3", PATH_CATCH_TRY)): StepRecord(
            run_id="r1",
            step_path="/s3/try",
            node_id=None,
            status=NodeStatus.FAILED,
        ),
        format_step_path(("s3", PATH_CATCH_TRY, wait_segment("approve"))): StepRecord(
            run_id="r1",
            step_path="/s3/try/wait[approve]",
            node_id=None,
            status=NodeStatus.PAUSED,
        ),
        format_step_path(("s4", PATH_SAFE)): StepRecord(
            run_id="r1",
            step_path="/s4/safe",
            node_id=None,
            status=NodeStatus.FAILED,
        ),
    }
    validate_executed_prefix(compiled_v2, valid_steps)

    # Default route branch (r*) and non-string payload also pass prefix validation.
    for payload in (PATH_ROUTE_DEFAULT, None):
        validate_executed_prefix(
            compiled_v2,
            {
                "/s2/$route": StepRecord(
                    run_id="r1", step_path="/s2/$route", node_id=None, payload=payload
                )
            },
        )

    # Diverged node_id raises ReplayDeterminismError.
    with pytest.raises(ReplayDeterminismError, match="Executed prefix diverged"):
        validate_executed_prefix(
            compiled_v2,
            {"/s0/@a": StepRecord(run_id="r1", step_path="/s0/@a", node_id="pkg:old")},
        )

    # Removed control-flow step raises ReplayDeterminismError.
    with pytest.raises(ReplayDeterminismError, match="does not exist"):
        validate_executed_prefix(
            compiled_v2,
            {"/s9/wait[gone]": StepRecord(run_id="r1", step_path="/s9/wait[gone]")},
        )

    # Removed route branch raises ReplayDeterminismError.
    with pytest.raises(ReplayDeterminismError, match="no longer exists"):
        validate_executed_prefix(
            compiled_v2,
            {
                "/s2/$route": StepRecord(
                    run_id="r1",
                    step_path="/s2/$route",
                    node_id=None,
                    payload="r9",
                )
            },
        )


# ---------------------------------------------------------------------------
# 7. Subprocess Sandbox Purity
# ---------------------------------------------------------------------------


def test_validator_imports_pure_stdlib_in_subprocess() -> None:
    code = (
        "import sys, streamlet.validator; "
        f"forbidden = {list(FORBIDDEN_SANDBOX_MODULES)!r}; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Forbidden modules loaded by validator: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
