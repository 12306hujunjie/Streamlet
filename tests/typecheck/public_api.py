"""Static typing contract checks for the Streamlet v3 public API."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from typing import Any

from pydantic import BaseModel
from typing_extensions import assert_type

import streamlet
from streamlet import (
    UNSET,
    AmbiguousSignalError,
    BackendCapabilities,
    Bind,
    Catch,
    Checkpointer,
    Codec,
    CompiledFlow,
    Error,
    ErrorRecord,
    Event,
    EventSink,
    ExecutionBackend,
    ExecutionHost,
    Expr,
    ExprDescriptor,
    Flow,
    FlowContext,
    FlowFinished,
    FlowPaused,
    FlowPausedSignal,
    FlowResumed,
    FlowStarted,
    FlowStatus,
    FlowTimeoutError,
    InMemoryCheckpointer,
    InputValidationError,
    JsonCodec,
    LocalBackend,
    Loop,
    Map,
    Middleware,
    Named,
    NextFn,
    Node,
    NodeCall,
    NodeContext,
    NodeExpr,
    NodeFinished,
    NodeOutcome,
    NodeQueued,
    NodeRetrying,
    NodeSpec,
    NodeStarted,
    NodeStatus,
    NodeTimeoutError,
    OutputRef,
    OutputValidationError,
    Par,
    PauseToken,
    PipeMode,
    Plugin,
    ReplayDeterminismError,
    ResolvedRef,
    Result,
    RetryExhaustedError,
    RetryPolicy,
    Route,
    RunAlreadyExistsError,
    RunRecord,
    Runtime,
    RuntimeConfigBuilder,
    Safe,
    Seq,
    SignalPaused,
    SignalRequest,
    SignalResult,
    SignalValue,
    StepPath,
    StepRecord,
    StreamletError,
    Wait,
    WaitTimeoutError,
    WiringError,
    WorkerEnv,
    WorkerEnvBuilder,
    WorkerHook,
    check_backend_capabilities,
    compile_flow,
    current_flow,
    current_runtime,
    loop,
    named,
    node,
    par,
    render_mermaid,
    safe,
    topology_digest,
    validate_portable,
    wait,
    walk_expr,
)


class _Approval(BaseModel):
    approved: bool


# 1. Version & top-level constants
assert_type(streamlet.__version__, str)
_sentinel_ref = Error
_unset_ref = UNSET


# 2. @node four overloads + ParamSpec + Node[P, R] <: Flow[R]
@node
def _sync_bare(x: int, label: str, /) -> float:
    return float(x) + len(label)


@node
async def _async_bare(x: int, /) -> str:
    return str(x)


@node(timeout=5.0, retry=RetryPolicy(max_attempts=2), tags=("fast",))
def _sync_param(x: int, /) -> str:
    return str(x)


@node(timeout=5.0, validate=True, meta={"owner": "core"})
async def _async_param(x: int, /) -> int:
    return x + 1


@node(void=True)
def _sync_void(x: int, /) -> int:
    return x


@node(void=True, tags=("audit",))
async def _async_void(x: int, /) -> str:
    return str(x)


@node
def _sync_named(*, flag: bool = True) -> int:
    return int(flag)


assert_type(_sync_bare, Node[[int, str], float])
assert_type(_async_bare, Node[[int], str])
assert_type(_sync_param, Node[[int], str])
assert_type(_async_param, Node[[int], int])
assert_type(_sync_void, Node[[int], None])
assert_type(_async_void, Node[[int], None])
assert_type(_sync_named.fn(flag=False), Any)

# Node is a subtype of Flow
_as_flow: Flow[str] = _async_bare
assert_type(_as_flow.out, OutputRef)
assert_type(_as_flow.to_mermaid(), str)
assert_type(_as_flow.validate(portable=True), CompiledFlow)


# 3. Declarative combinators & operators
_seq_flow = _sync_bare >> _async_bare
assert_type(_seq_flow, Flow[str])

_catch_flow = _async_bare | _sync_param
assert_type(_catch_flow, Flow[str])

_mul_flow = _async_param * 3
assert_type(_mul_flow, Flow[int])
assert_type(3 * _async_param, Flow[int])

_bound_flow = _sync_bare(1, label="x")
assert_type(_bound_flow, Flow[float])

_named_flow = named("step", _async_bare)
assert_type(_named_flow, Flow[str])

_safe_flow = safe(_async_bare)
assert_type(_safe_flow, Flow[Result[str]])

_loop_flow = loop(_async_param, until=lambda v: bool(v), max_steps=5)
assert_type(_loop_flow, Flow[int])

_wait_typed = wait("approve", schema=_Approval, timeout=10.0)
assert_type(_wait_typed, Flow[_Approval])

_wait_any = wait("ping")
assert_type(_wait_any, Flow[Any])

_par_flow = par(_sync_bare, _async_bare)
assert_type(_par_flow, Flow[tuple[Any, ...]])


async def _check_async_calls() -> None:
    assert_type(_sync_bare.run(1), float)
    assert_type(await _async_bare.arun(1), str)
    assert_type(await _sync_void.arun(1), None)
    assert_type(await _wait_typed.arun(), _Approval)
    rt = Runtime(
        backend=LocalBackend(),
        checkpointer=InMemoryCheckpointer(),
        concurrency=4,
        validate=True,
    )
    assert_type(rt, Runtime)
    assert_type(rt.with_(concurrency=None, checkpointer=None), Runtime)
    assert_type(current_runtime(), Runtime)
    assert_type(rt.cancel("run-1"), bool)
    assert_type(await rt.acancel("run-1"), bool)


# 4. Context, AST, Mermaid, Validator & L2 defaults
def _check_kernel_exports() -> None:
    ctx = current_flow()
    assert_type(ctx, FlowContext)
    assert_type(ctx.node, NodeContext)

    codec = JsonCodec(schemas=(_Approval,))
    assert_type(codec, JsonCodec)
    cp = InMemoryCheckpointer()
    assert_type(cp, InMemoryCheckpointer)
    be = LocalBackend()
    assert_type(be, LocalBackend)

    compiled = compile_flow(_async_bare.expr)
    assert_type(compiled, CompiledFlow)
    assert_type(topology_digest(_async_bare.expr), str)
    assert_type(render_mermaid(_async_bare.expr), str)
    assert_type(walk_expr(_async_bare.expr), Iterator[Expr])
    validate_portable(compiled)
    check_backend_capabilities(compiled, BackendCapabilities())


# 5. All 12 framework exceptions + PauseToken + SPI symbols exported cleanly
_EXCS: tuple[type[StreamletError], ...] = (
    StreamletError,
    WiringError,
    InputValidationError,
    OutputValidationError,
    NodeTimeoutError,
    WaitTimeoutError,
    FlowTimeoutError,
    RetryExhaustedError,
    ReplayDeterminismError,
    RunAlreadyExistsError,
    AmbiguousSignalError,
    FlowPausedSignal,
)
_SPI_AND_AST_TYPES: tuple[Any, ...] = (
    PauseToken,
    Bind,
    Catch,
    ExprDescriptor,
    Loop,
    Map,
    Named,
    NodeExpr,
    NodeSpec,
    Par,
    Route,
    Safe,
    Seq,
    Wait,
    PipeMode,
    ResolvedRef,
    Checkpointer,
    Codec,
    ErrorRecord,
    EventSink,
    ExecutionBackend,
    ExecutionHost,
    FlowFinished,
    FlowPaused,
    FlowResumed,
    FlowStarted,
    FlowStatus,
    Middleware,
    NodeCall,
    NodeFinished,
    NodeOutcome,
    NodeQueued,
    NodeRetrying,
    NodeStarted,
    NodeStatus,
    Plugin,
    RunRecord,
    RuntimeConfigBuilder,
    SignalPaused,
    SignalRequest,
    SignalValue,
    StepRecord,
    WorkerEnv,
    WorkerEnvBuilder,
    WorkerHook,
)
_ALIAS_CHECK: tuple[
    type[Any] | Any,
    ...,
] = (
    Event,
    Expr,
    NextFn,
    SignalResult,
    StepPath,
    Callable[..., Awaitable[Any]],
)
