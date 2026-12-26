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
from streamlet.ext.pydantic import PydanticPlugin
from streamlet.plugins import (
    InterpreterRunner,
    LocalExecutor,
    LoggingPlugin,
    MermaidCompiler,
)
from streamlet.spi import (
    ComposableFlowRunner,
    Event,
    Executor,
    ExtensionContext,
    ExtensionHandler,
    FlowCompiler,
    FlowRunner,
    Middleware,
    NextCall,
    NodeCall,
    Observer,
    Plugin,
    RuntimeBuilder,
    RuntimeComponents,
    ValueHandle,
    ValueResolver,
)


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

    compiled = f_seq.compile(portable=True)
    assert_type(compiled, CompiledFlow)

    _ = ext("hitl", "wait", pipe_out="single", child_pipe="inherit")
    _ = Error
    _ = ErrorRecord
    _ = RetryPolicy()
    _ = StreamletError("x")
    _ = WiringError("w")
    _ = current_flow


class _MyHandle:
    __streamlet_handle__: bool = True


class _MyResolver:
    async def resolve(self, value: Any) -> Any:
        return value


class _MyMiddleware:
    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        return await call_next(call)


class _MyObserver:
    def __call__(self, event: Event) -> None:
        del event


class _MyExtHandler:
    async def __call__(self, ctx: ExtensionContext) -> Any:
        return await ctx.eval_child(0)


class _MyPlugin:
    def configure(self, builder: RuntimeBuilder) -> None:
        builder.add_middleware(_MyMiddleware(), stage="attempt")
        builder.add_observer(_MyObserver())
        builder.add_extension("custom", _MyExtHandler())


class _MyComposableRunner:
    def with_components(self, components: RuntimeComponents) -> FlowRunner:
        return InterpreterRunner.from_components(components)

    async def arun(
        self,
        compiled: CompiledFlow,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] = {},
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] = {},
        flow_timeout: float | None = None,
    ) -> Any:
        del compiled, args, kwargs, run_id, flow_name, metadata, flow_timeout
        return None


def check_spi_conformance() -> None:
    exec_: Executor = LocalExecutor(tags="cpu")
    runner: FlowRunner = InterpreterRunner(default_executor=exec_)
    composable: ComposableFlowRunner = _MyComposableRunner()
    compiler: FlowCompiler[str] = MermaidCompiler()
    handle: ValueHandle = _MyHandle()
    resolver: ValueResolver = _MyResolver()
    mw: Middleware = _MyMiddleware()
    obs: Observer = _MyObserver()
    ext_h: ExtensionHandler = _MyExtHandler()
    plugin: Plugin = _MyPlugin()
    pyd_plugin: Plugin = PydanticPlugin()
    log_plugin: Plugin = LoggingPlugin()

    rt = Runtime(
        runner=composable,
        executors=[exec_],
        middlewares=[mw],
        observers=[obs],
        plugins=[plugin, pyd_plugin, log_plugin],
        resolver=resolver,
        extensions={"custom": ext_h},
    )
    assert_type(rt.runner, FlowRunner)
    assert_type(rt.components, RuntimeComponents | None)
    assert_type(rt.resolver, ValueResolver | None)
    del runner, compiler, handle
