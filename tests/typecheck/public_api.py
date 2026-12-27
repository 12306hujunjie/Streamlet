"""Strict mypy type-inference verification for Streamlet v3 public API & SPI."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from typing_extensions import assert_type

from streamlet import (
    Error,
    ErrorRecord,
    Flow,
    Node,
    OutputValidationError,
    Result,
    RetryPolicy,
    RoutingError,
    Runtime,
    StreamletError,
    WiringError,
    current_flow,
    each,
    loop,
    named,
    node,
    par,
    route,
    safe,
)
from streamlet.compiler import CompiledFlow
from streamlet.dsl import ext
from streamlet.ir import EMPTY_MAP
from streamlet.local import (
    LocalExecutor,
    LocalRunner,
    LoggingMiddleware,
    RetryMiddleware,
    TimeoutMiddleware,
    default_middlewares,
)
from streamlet.mermaid import MermaidCompiler, MermaidDirection, render_mermaid
from streamlet.spi import (
    NO_PIPE,
    ChildEvaluator,
    Executor,
    ExtensionContext,
    ExtensionHandler,
    FlowCompiler,
    FlowRunner,
    Middleware,
    NextCall,
    NodeCall,
)
from streamlet.validation import PydanticValidationMiddleware


@node
def inc(x: int) -> int:
    return x + 1


@node
async def to_str(x: int) -> str:
    return str(x)


@node(void=True)
def log_void(x: int) -> str:
    return str(x)


@node
def make_sub(x: int) -> Flow[str]:
    return to_str(x)


async def check_dsl_inference() -> None:
    assert_type(inc.run(1), int)
    assert_type(await inc.arun(1), int)
    assert_type(to_str.run(1), str)
    assert_type(await to_str.arun(1), str)
    assert_type(log_void.run(1), None)
    assert_type(make_sub.run(1), str)
    n_int: Node[[int], int] = inc
    n_str: Node[[int], str] = to_str
    n_void: Node[[int], None] = log_void
    n_sub: Node[[int], str] = make_sub
    del n_int, n_str, n_void, n_sub

    # Single-call node(fn, *, ...) and dynamic void: bool fallback overloads
    def raw_sync(x: int) -> int:
        return x + 1

    async def raw_async(x: int) -> str:
        return str(x)

    def raw_sub(x: int) -> Flow[str]:
        return to_str(x)

    dynamic_flag: bool = False
    n_call_sync: Node[[int], int] = node(raw_sync, name="s", id="custom.s")
    n_call_async: Node[[int], str] = node(raw_async, name="a")
    n_call_sub: Node[[int], str] = node(raw_sub, name="sub")
    n_call_void: Node[[int], None] = node(raw_sync, void=True)
    n_call_dyn: Node[[int], Any] = node(raw_sync, void=dynamic_flag)
    n_dec_dyn: Node[[int], Any] = node(void=dynamic_flag)(raw_sync)
    assert_type(n_call_sync.run(1), int)
    assert_type(n_call_async.run(1), str)
    assert_type(n_call_sub.run(1), str)
    assert_type(n_call_void.run(1), None)
    assert_type(n_call_dyn.run(1), Any)
    assert_type(n_dec_dyn.run(1), Any)

    f_seq = inc >> to_str
    assert_type(f_seq, Flow[str])
    assert_type(f_seq.run(1), str)
    assert_type(await f_seq.arun(1), str)

    rt = Runtime(validate=None)
    assert_type(rt.run(inc, 1), int)
    assert_type(await rt.arun(inc, 1), int)
    assert_type(rt.run(f_seq, 1), str)
    assert_type(await rt.arun(f_seq, 1), str)
    assert_type(rt.execute(f_seq, args=(1,)), str)
    assert_type(await rt.aexecute(inc, args=(1,)), int)
    assert_type(rt.run(log_void, 1), None)
    assert_type(rt.with_(default_executor=None), Runtime)

    compiled = f_seq.compile()
    assert_type(compiled, CompiledFlow)
    assert_type(rt.run(compiled, 1), Any)
    assert_type(await rt.arun(compiled, 1), Any)
    assert_type(rt.execute(compiled, args=(1,)), Any)
    assert_type(await rt.aexecute(compiled, args=(1,)), Any)


async def check_combinator_inference() -> None:
    f_seq = inc >> to_str
    f_named = named("s", inc)
    assert_type(f_named, Flow[int])

    f_safe = safe(to_str)
    assert_type(f_safe, Flow[Result[str]])
    assert_type(f_safe.run(1), Result[str])

    f_loop = loop(inc, until=lambda v: v.bit_length() > 3, max_steps=3)
    assert_type(f_loop, Flow[int])

    # MermaidDirection literal SSOT across Flow.to_mermaid / render_mermaid / Compiler
    direction: MermaidDirection = "TD"
    assert_type(f_seq.to_mermaid(direction=direction), str)
    assert_type(render_mermaid(f_seq, direction="RL"), str)
    assert_type(MermaidCompiler(direction="BT"), MermaidCompiler)

    f_par1 = par(inc)
    assert_type(f_par1, Flow[tuple[int]])
    f_par2 = par(inc, to_str)
    assert_type(f_par2, Flow[tuple[int, str]])
    f_par3 = par(inc, to_str, log_void)
    assert_type(f_par3, Flow[tuple[int, str, None]])
    f_par4 = par(inc, to_str, log_void, make_sub)
    assert_type(f_par4, Flow[tuple[int, str, None, str]])
    f_par5 = par(inc, to_str, log_void, make_sub, inc)
    assert_type(f_par5, Flow[tuple[Any, ...]])
    assert_type(f_par2.run(1), tuple[int, str])

    f_each = each(inc, concurrency=2)
    assert_type(f_each, Flow[list[int]])
    assert_type(f_each.run([1, 2]), list[int])
    assert_type(await f_each.arun([1, 2]), list[int])
    f_each_list = each([inc, to_str], concurrency=2)
    assert_type(f_each_list, Flow[list[Any]])

    f_route = route({"a": inc, "b": inc}, default=inc)
    assert_type(f_route, Flow[int])
    assert_type(f_route.run("a"), int)
    f_route_no_def = route({"a": inc, "b": inc})
    assert_type(f_route_no_def, Flow[int])
    f_route_hetero = route({"a": inc}, default=to_str)
    assert_type(f_route_hetero, Flow[int | str])
    maybe_default: Flow[str] | None = to_str
    f_route_opt_def = route({"a": inc}, default=maybe_default)
    assert_type(f_route_opt_def, Flow[int | str])
    mixed_branches: dict[str, Flow[int | str]] = {"a": inc, "b": to_str}
    f_route_union = route(mixed_branches)
    assert_type(f_route_union, Flow[int | str])
    f_route_list = route({"a": [inc, to_str]})
    assert_type(f_route_list, Flow[Any])

    # Node.run / Node.arun preserve ParamSpec P
    @node
    def kw_node(a: int, *, flag: bool = False) -> str:
        return f"{a}:{flag}"

    assert_type(kw_node.run(1, flag=True), str)
    assert_type(await kw_node.arun(1, flag=True), str)

    f_fb = inc | to_str
    assert_type(f_fb, Flow[int | str])

    _ = ext("hitl", "wait", pipe_out="single", child_pipe="inherit")
    _ = Error
    assert_type(ErrorRecord.from_exception(ValueError("x")), ErrorRecord)
    assert_type(current_flow().node.remaining_timeout(), float | None)
    assert_type(current_flow().node.is_cancelled(), bool)
    _ = RetryPolicy(max_duration_s=5.0)
    _ = OutputValidationError("o")
    _ = RoutingError("r")
    _ = StreamletError("x")
    _ = WiringError("w")


class _MyMiddleware:
    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        assert_type(call.remaining_timeout(), float | None)
        assert_type(call.is_cancelled(), bool)
        return await call_next(call)


class _MyExtHandler:
    async def __call__(self, ctx: ExtensionContext) -> Any:
        assert_type(ctx.active_error, ErrorRecord | None)
        assert_type(ctx.remaining_timeout(), float | None)
        assert_type(ctx.is_cancelled(), bool)
        evaluator: ChildEvaluator = ctx.eval_child
        _ = NO_PIPE
        return await evaluator(0)


class _WrappedRunner:
    def __init__(self, inner: LocalRunner) -> None:
        self._inner = inner

    async def arun(
        self,
        compiled: CompiledFlow,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] = EMPTY_MAP,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] = EMPTY_MAP,
        flow_timeout: float | None = None,
    ) -> Any:
        return await self._inner.arun(
            compiled,
            args,
            kwargs,
            run_id=run_id,
            flow_name=flow_name,
            metadata=metadata,
            flow_timeout=flow_timeout,
        )


def check_spi_conformance() -> None:
    exec_: Executor = LocalExecutor(tags="cpu")
    mw: Middleware = _MyMiddleware()
    log_mw: Middleware = LoggingMiddleware()
    retry_mw: Middleware = RetryMiddleware()
    val_mw: Middleware = PydanticValidationMiddleware()
    to_mw: Middleware = TimeoutMiddleware()
    ext_h: ExtensionHandler = _MyExtHandler()
    compiler: FlowCompiler[str] = MermaidCompiler()

    local = LocalRunner(
        default_executor=LocalExecutor(),
        executors=(exec_,),
        middlewares=default_middlewares(outer=[log_mw, mw]),
        extensions={"custom": ext_h},
    )
    runner: FlowRunner = local
    wrapped: FlowRunner = _WrappedRunner(local)

    rt = Runtime(
        executors=[exec_],
        middlewares=[retry_mw, val_mw, to_mw],
        extensions={"custom": ext_h},
    )
    assert_type(rt.runner, FlowRunner)
    assert_type(rt.with_(validate=False), Runtime)
    rt_custom = Runtime(runner=wrapped)
    assert_type(rt_custom.runner, FlowRunner)
    rt_pos = Runtime(wrapped)
    assert_type(rt_pos.runner, FlowRunner)
    assert_type(rt.with_(runner=wrapped), Runtime)
    del runner, compiler


def check_negative_type_guards() -> None:
    rt = Runtime()
    rt.with_(runner=None)  # type: ignore[call-overload]
    rt.with_(runner=LocalRunner(), concurrency=2)  # type: ignore[call-overload]
    par()  # type: ignore[call-overload]
    inc.to_mermaid(direction="INVALID")  # type: ignore[arg-type]
    render_mermaid(inc, direction="BAD")  # type: ignore[arg-type]
    MermaidCompiler(direction="NOPE")  # type: ignore[arg-type]
    loop(inc, until=lambda v: v.upper())  # type: ignore[attr-defined]
    RetryPolicy(max_duration=1.0)  # type: ignore[call-arg]
    ErrorRecord.from_exception(ValueError("x"), _seen=frozenset())  # type: ignore[call-arg]
    Flow("bad")  # type: ignore[arg-type]
    ctx: ExtensionContext = Any  # type: ignore[assignment]
    _ = ctx.flow_deadline_mono  # type: ignore[attr-defined]
