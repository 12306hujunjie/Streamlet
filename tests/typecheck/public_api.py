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
    Result,
    RetryPolicy,
    Runtime,
    StreamletError,
    WiringError,
    current_flow,
    loop,
    named,
    node,
    par,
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
from streamlet.mermaid import MermaidCompiler
from streamlet.spi import (
    Executor,
    ExtensionContext,
    ExtensionHandler,
    FlowCompiler,
    FlowRunner,
    Middleware,
    NextCall,
    NodeCall,
    ValueResolverFn,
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

    f_seq = inc >> to_str
    assert_type(f_seq, Flow[str])
    assert_type(f_seq.run(1), str)
    assert_type(await f_seq.arun(1), str)

    f_named = named("s", inc)
    assert_type(f_named, Flow[int])

    f_safe = safe(to_str)
    assert_type(f_safe, Flow[Result[str]])
    assert_type(f_safe.run(1), Result[str])

    f_loop = loop(inc, max_steps=3)
    assert_type(f_loop, Flow[int])

    f_par = par(inc, to_str)
    assert_type(f_par, Flow[tuple[Any, ...]])

    f_fb = inc | to_str
    assert_type(f_fb, Flow[int | str])

    compiled = f_seq.compile()
    assert_type(compiled, CompiledFlow)

    _ = ext("hitl", "wait", pipe_out="single", child_pipe="inherit")
    _ = Error
    _ = ErrorRecord
    _ = RetryPolicy()
    _ = StreamletError("x")
    _ = WiringError("w")
    _ = current_flow


class _MyMiddleware:
    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        return await call_next(call)


class _MyExtHandler:
    async def __call__(self, ctx: ExtensionContext) -> Any:
        return await ctx.eval_child(0)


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


async def _resolve(value: Any) -> Any:
    return value


def check_spi_conformance() -> None:
    exec_: Executor = LocalExecutor(tags="cpu")
    mw: Middleware = _MyMiddleware()
    log_mw: Middleware = LoggingMiddleware()
    retry_mw: Middleware = RetryMiddleware()
    val_mw: Middleware = PydanticValidationMiddleware()
    to_mw: Middleware = TimeoutMiddleware()
    ext_h: ExtensionHandler = _MyExtHandler()
    compiler: FlowCompiler[str] = MermaidCompiler()
    resolver_fn: ValueResolverFn = _resolve

    local = LocalRunner(
        default_executor=LocalExecutor(),
        executors=(exec_,),
        middlewares=default_middlewares(outer=[log_mw, mw]),
        extensions={"custom": ext_h},
        resolve_value=resolver_fn,
    )
    runner: FlowRunner = local
    wrapped: FlowRunner = _WrappedRunner(local)

    rt = Runtime(
        executors=[exec_],
        middlewares=[retry_mw, val_mw, to_mw],
        extensions={"custom": ext_h},
        resolve_value=resolver_fn,
    )
    assert_type(rt.runner, FlowRunner)
    assert_type(rt.resolve_value, ValueResolverFn | None)
    assert_type(rt.with_(validate=False), Runtime)
    rt_custom = Runtime(runner=wrapped)
    assert_type(rt_custom.runner, FlowRunner)
    del runner, compiler
