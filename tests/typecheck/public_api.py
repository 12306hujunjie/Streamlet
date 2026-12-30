"""Strict mypy type-inference verification for Streamlet public API & plugins."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from typing_extensions import assert_never, assert_type

from streamlet import (
    CAUGHT_ERROR,
    ErrorRecord,
    Flow,
    FlowDefinitionError,
    InputValidationError,
    Node,
    OutputValidationError,
    Result,
    RetryPolicy,
    RoutingError,
    Runtime,
    StreamletError,
    alias,
    current_context,
    each,
    loop,
    node,
    parallel,
    route,
    safe,
)
from streamlet.compiler import CompiledFlow, PipeMode, ResolvedRef, compile_flow
from streamlet.exceptions import RetryExhaustedError
from streamlet.executors import LocalExecutor, NodeExecutor
from streamlet.flow import extension
from streamlet.nodes import (
    Alias,
    AnyNode,
    Bound,
    Catch,
    Each,
    Extension,
    Loop,
    Parallel,
    Route,
    Safe,
    Sequence,
)
from streamlet.plugins import (
    EMPTY_MAPPING,
    NO_PIPE,
    CheckpointMiddleware,
    ChildEvaluator,
    ExtensionContext,
    ExtensionHandler,
    LoggingMiddleware,
    Middleware,
    NextCall,
    NodeCall,
    NodeState,
    NodeStatus,
    PydanticValidationMiddleware,
    RetryMiddleware,
    RunTrackerMiddleware,
    TimeoutMiddleware,
)
from streamlet.runners import FlowRunner, LocalRunner
from streamlet.runtime import default_middlewares
from streamlet.serializers import (
    CloudPickleSerializer,
    JsonSerializer,
    Serializer,
    dumps,
    loads,
)
from streamlet.storage import MemoryStore, StateStore


@node
def inc(x: int) -> int:
    return x + 1


@node
async def to_str(x: int) -> str:
    return str(x)


@node(discard_output=True)
def log_discard(x: int) -> str:
    return str(x)


@node
def make_sub(x: int) -> Flow[str]:
    return to_str(x)


def check_any_node_exhaustiveness(item: AnyNode) -> str:
    match item:
        case Node():
            return item.name
        case Bound():
            return item.format_expr()
        case Sequence():
            return str(len(item.nodes))
        case Parallel():
            return str(len(item.branches))
        case Each():
            return item.format_expr()
        case Route():
            return item.format_expr()
        case Loop():
            return str(item.max_steps)
        case Safe():
            return item.format_expr()
        case Catch():
            return item.format_expr()
        case Alias():
            return item.alias
        case Extension():
            return item.kind
        case _ as unreachable:
            assert_never(unreachable)


async def check_flow_inference() -> None:
    assert_type(inc.run(1), int)
    assert_type(await inc.arun(1), int)
    assert_type(to_str.run(1), str)
    assert_type(await to_str.arun(1), str)
    assert_type(log_discard.run(1), None)
    assert_type(make_sub.run(1), str)
    n_int: Node[[int], int] = inc
    n_str: Node[[int], str] = to_str
    n_discard: Node[[int], None] = log_discard
    n_sub: Node[[int], str] = make_sub
    del n_int, n_str, n_discard, n_sub

    # Single-call node(fn, *, ...) and dynamic discard_output: bool fallback overloads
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
    n_call_discard: Node[[int], None] = node(raw_sync, discard_output=True)
    n_call_dyn: Node[[int], Any] = node(raw_sync, discard_output=dynamic_flag)
    n_dec_dyn: Node[[int], Any] = node(discard_output=dynamic_flag)(raw_sync)
    assert_type(n_call_sync.run(1), int)
    assert_type(n_call_async.run(1), str)
    assert_type(n_call_sub.run(1), str)
    assert_type(n_call_discard.run(1), None)
    assert_type(n_call_dyn.run(1), Any)
    assert_type(n_dec_dyn.run(1), Any)

    f_seq = inc >> to_str
    assert_type(f_seq, Flow[str])
    assert_type(f_seq.run(1), str)
    assert_type(await f_seq.arun(1), str)
    assert_type(f_seq.run_with(args=(1,), flow_timeout=5.0), str)
    assert_type(await f_seq.arun_with(args=(1,), flow_timeout=5.0), str)

    rt = Runtime(validate=None)
    assert_type(rt.run(inc, 1), int)
    assert_type(await rt.arun(inc, 1), int)
    assert_type(rt.run(f_seq, 1), str)
    assert_type(await rt.arun(f_seq, 1), str)
    assert_type(rt.run_with(f_seq, args=(1,)), str)
    assert_type(await rt.arun_with(inc, args=(1,)), int)
    assert_type(rt.run(log_discard, 1), None)
    assert_type(rt.override(default_executor=None), Runtime)

    c: CompiledFlow = f_seq.compile()
    assert_type(c, CompiledFlow)
    compiled = compile_flow(f_seq)
    assert_type(compiled, CompiledFlow)
    assert_type(compiled.root, AnyNode)
    assert_type(compiled.extension_kinds, frozenset[str])
    _ = check_any_node_exhaustiveness(compiled.root)
    mode: PipeMode = PipeMode.UNPACK_PARALLEL
    assert_type(mode, PipeMode)
    ref = ResolvedRef(target_static_path=("s0",), scope_depth=0, relative_path=("s0",))
    assert_type(ref.relative_path, tuple[str, ...])
    assert_type(rt.run(compiled, 1), Any)
    assert_type(rt.run(c, 1), Any)
    assert_type(await rt.arun(compiled, 1), Any)
    assert_type(rt.run_with(compiled, args=(1,)), Any)
    assert_type(await rt.arun_with(compiled, args=(1,)), Any)
    assert_type(await LocalRunner().arun(f_seq.compile(), (1,)), Any)
    runner_proto: FlowRunner = LocalRunner()
    assert_type(await runner_proto.arun(f_seq.compile(), (1,)), Any)


async def check_combinator_inference() -> None:
    f_alias = alias("s", inc)
    assert_type(f_alias, Flow[int])

    f_safe = safe(to_str)
    assert_type(f_safe, Flow[Result[str]])
    res_str = f_safe.run(1)
    assert_type(res_str, Result[str])
    assert_type(res_str.unwrap_or("fallback"), str)
    assert_type(res_str.unwrap_or(0), str | int)
    assert_type(res_str.unwrap_error(), ErrorRecord)
    res_int = safe(inc).run(1)
    res_obj: Result[object] = res_int
    assert_type(res_int.unwrap_or(0), int)
    assert_type(res_int.unwrap_or("none"), int | str)
    del res_obj

    f_loop = loop(inc, until=lambda v: v.bit_length() > 3, max_steps=3)
    assert_type(f_loop, Flow[int])

    f_par1 = parallel(inc)
    assert_type(f_par1, Flow[tuple[int]])
    f_par2 = parallel(inc, to_str)
    assert_type(f_par2, Flow[tuple[int, str]])
    f_par3 = parallel(inc, to_str, log_discard)
    assert_type(f_par3, Flow[tuple[int, str, None]])
    f_par4 = parallel(inc, to_str, log_discard, make_sub)
    assert_type(f_par4, Flow[tuple[int, str, None, str]])
    f_par5 = parallel(inc, to_str, log_discard, make_sub, inc)
    assert_type(f_par5, Flow[tuple[int, str, None, str, int]])
    f_par6 = parallel(inc, to_str, log_discard, make_sub, inc, to_str)
    assert_type(f_par6, Flow[tuple[int, str, None, str, int, str]])
    f_par7 = parallel(inc, to_str, log_discard, make_sub, inc, to_str, inc)
    assert_type(f_par7, Flow[tuple[Any, ...]])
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
    f_fb_map = inc | {ValueError: to_str}
    assert_type(f_fb_map, Flow[int | str])
    f_route_map = to_str >> {"a": inc, "b": inc}
    assert_type(f_route_map, Flow[int])

    ext_node = extension("hitl", "wait", pipe_out="single", child_pipe="inherit")
    assert_type(ext_node, Extension)
    _ = CAUGHT_ERROR
    assert_type(ErrorRecord.from_exception(ValueError("x")), ErrorRecord)
    assert_type(current_context().node.remaining_timeout(), float | None)
    assert_type(current_context().node.is_cancelled(), bool)
    assert_type(current_context().node.last_error, ErrorRecord | None)
    _ = RetryPolicy(
        delay_seconds=0.1,
        max_delay_seconds=5.0,
        max_total_seconds=10.0,
        retry_if=lambda exc: isinstance(exc, ValueError),
    )
    _ = InputValidationError("i")
    _ = OutputValidationError("o")
    _ = RoutingError("r")
    err_base = StreamletError("x")
    assert_type(err_base.node_path, str | None)
    err_retry = RetryExhaustedError("r")
    assert_type(err_retry.attempt_errors, tuple[str, ...])
    assert_type(err_retry.node_path, str | None)
    _ = FlowDefinitionError("w")


class _MyMiddleware:
    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        assert_type(call.node_path, str)
        assert_type(call.remaining_timeout(), float | None)
        assert_type(call.is_cancelled(), bool)
        assert_type(call.last_error, ErrorRecord | None)
        return await call_next(call)


class _MyExtHandler:
    async def __call__(self, ctx: ExtensionContext) -> Any:
        assert_type(ctx.node, Extension)
        assert_type(ctx.node_path, str)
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
        kwargs: Mapping[str, Any] = EMPTY_MAPPING,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] = EMPTY_MAPPING,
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


class _ZeroInheritStore:
    def __init__(self) -> None:
        self._data: dict[str, dict[str, Any]] = {}

    async def get(self, namespace: str, key: str) -> tuple[bool, Any]:
        bucket = self._data.get(namespace)
        if bucket is None or key not in bucket:
            return (False, None)
        return (True, bucket[key])

    async def set(self, namespace: str, key: str, value: Any) -> None:
        self._data.setdefault(namespace, {})[key] = value

    async def delete(self, namespace: str, key: str) -> None:
        bucket = self._data.get(namespace)
        if bucket is not None:
            bucket.pop(key, None)

    async def list_items(self, namespace: str) -> Mapping[str, Any]:
        return dict(self._data.get(namespace, {}))

    async def clear_namespace(self, namespace: str) -> None:
        self._data.pop(namespace, None)


class _ZeroInheritSerializer:
    def dumps(self, value: Any) -> bytes:
        return dumps(value)

    def loads(self, data: bytes) -> Any:
        return loads(data)


async def check_storage_serializers_and_stateful_plugins() -> None:
    cp_ser: Serializer = CloudPickleSerializer()
    json_ser: Serializer = JsonSerializer(ensure_ascii=False, allow_nan=False)
    custom_ser: Serializer = _ZeroInheritSerializer()
    assert isinstance(cp_ser, Serializer)
    assert isinstance(json_ser, Serializer)
    assert isinstance(custom_ser, Serializer)
    assert_type(cp_ser.dumps({"a": 1}), bytes)
    assert_type(json_ser.dumps({"a": 1}), bytes)
    assert_type(dumps({"a": 1}), bytes)
    assert_type(loads(b""), Any)

    mem_store: StateStore = MemoryStore(max_namespaces=128)
    custom_store: StateStore = _ZeroInheritStore()
    assert isinstance(mem_store, StateStore)
    assert isinstance(custom_store, StateStore)

    tracker = RunTrackerMiddleware(custom_store, record_output=True)
    checkpoint = CheckpointMiddleware(custom_store)
    mw_tracker: Middleware = tracker
    mw_checkpoint: Middleware = checkpoint
    assert_type(tracker.store, StateStore)
    assert_type(checkpoint.store, StateStore)
    states = await tracker.get_run("r1")
    assert_type(states, Mapping[str, NodeState])
    status: NodeStatus = "succeeded"
    assert_type(status, NodeStatus)
    await tracker.clear_run("r1")
    await checkpoint.clear_run("r1")
    del mw_tracker, mw_checkpoint


def check_plugin_conformance() -> None:
    exec_: NodeExecutor = LocalExecutor(tags="cpu")
    exec_gpu: NodeExecutor = LocalExecutor(tags={"gpu"})
    mw: Middleware = _MyMiddleware()
    log_mw: Middleware = LoggingMiddleware()
    retry_mw: Middleware = RetryMiddleware()
    val_mw: Middleware = PydanticValidationMiddleware()
    to_mw: Middleware = TimeoutMiddleware()
    ext_h: ExtensionHandler = _MyExtHandler()

    local = LocalRunner(
        default_executor=LocalExecutor(),
        executors=(exec_, exec_gpu),
        middlewares=default_middlewares(before_retry=[log_mw, mw]),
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
    assert_type(rt.override(validate=False), Runtime)
    rt_custom = Runtime(runner=wrapped)
    assert_type(rt_custom.runner, FlowRunner)
    rt_pos = Runtime(wrapped)
    assert_type(rt_pos.runner, FlowRunner)
    assert_type(rt.override(runner=wrapped), Runtime)
    del runner


def check_negative_type_guards() -> None:
    rt = Runtime()
    rt.override(runner=None)  # type: ignore[call-overload]
    rt.override(runner=LocalRunner(), concurrency=2)  # type: ignore[call-overload]
    parallel()  # type: ignore[call-overload]
    loop(inc, until=lambda v: v.upper())  # type: ignore[attr-defined]
    RetryPolicy(max_duration=1.0)  # type: ignore[call-arg]
    ErrorRecord.from_exception(ValueError("x"), _seen=frozenset())  # type: ignore[call-arg]
    inc.run("bad")  # type: ignore[arg-type]
    ctx: ExtensionContext = Any  # type: ignore[assignment]
    _ = ctx.flow_deadline_mono  # type: ignore[attr-defined]
