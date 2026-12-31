"""Strict mypy type-inference verification for Streamlet public API & plugins."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from typing_extensions import assert_never, assert_type

from streamlet import (
    ErrorRecord,
    Flow,
    FlowDefinitionError,
    InputValidationError,
    Node,
    OutputValidationError,
    RetryPolicy,
    RoutingError,
    RunState,
    Runtime,
    StreamletError,
    current_context,
    each,
    loop,
    node,
    parallel,
    route,
)
from streamlet.events import (
    ControlState,
    EventKind,
    EventSink,
    FlowEvent,
    LoggingEventSink,
    MemoryEventBus,
    NodeState,
    NodeStatus,
    RunSnapshot,
    RunStatus,
    RunTracker,
)
from streamlet.exceptions import (
    LoopExhaustedError,
    NodeTimeoutError,
    RemoteNodeError,
    RetryExhaustedError,
)
from streamlet.executors import (
    LocalExecutor,
    NodeCall,
    NodeExecutor,
    resolve_node_ref,
    run_node_callable,
    run_node_callable_sync,
)
from streamlet.nodes import (
    AnyNode,
    Each,
    Loop,
    Parallel,
    Route,
    Sequence,
    structure_hash,
    walk_nodes,
)
from streamlet.plugins import (
    CheckpointMiddleware,
    FallbackMiddleware,
    Middleware,
    NextCall,
    PydanticValidationMiddleware,
    RetryMiddleware,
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
from streamlet.spec import EMPTY_MAPPING, NodePath, NodeSpec
from streamlet.storage import MemoryStore, StateStore


def _sync_fb_zero() -> int:
    return 0


def _sync_fb_err(err: ErrorRecord) -> str:
    return err.message


async def _async_fb_zero() -> None:
    return None


async def _async_fb_err(err: ErrorRecord) -> ErrorRecord:
    return err


@node
def inc(x: int) -> int:
    return x + 1


@node
async def to_str(x: int) -> str:
    return str(x)


@node
def log_none(x: int) -> None:
    del x


@node(fallback=_sync_fb_err)
def inc_with_str_fb(x: int) -> int:
    return x + 1


@node(fallback=_async_fb_err)
async def async_with_err_fb(x: int) -> int:
    return x + 1


def check_any_node_exhaustiveness(item: AnyNode) -> str:
    match item:
        case Node():
            return item.name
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
        case _ as unreachable:
            assert_never(unreachable)


async def check_flow_inference() -> None:
    assert_type(inc.run(1), int)
    assert_type(await inc.arun(1), int)
    assert_type(to_str.run(1), str)
    assert_type(await to_str.arun(1), str)
    assert_type(log_none.run(1), None)
    n_fb_dec_str: Node[[int], int | str] = inc_with_str_fb
    assert_type(n_fb_dec_str.run(1), int | str)
    n_fb_dec_err: Node[[int], int | ErrorRecord] = async_with_err_fb
    assert_type(await n_fb_dec_err.arun(1), int | ErrorRecord)

    n_named: Node[[int], int] = inc.with_name("inc_v2")
    assert_type(n_named.run(1), int)
    n_opts: Node[[int], int] = inc.with_options(
        name="inc_fast", tags="cpu", retry=2, timeout=1.5, metadata={"k": 1}
    )
    assert_type(n_opts.run(1), int)

    n_fb_zero: Node[[int], int] = inc.with_fallback(_sync_fb_zero)
    assert_type(n_fb_zero.run(1), int)
    n_fb_str: Node[[int], int | str] = inc.with_fallback(_sync_fb_err)
    assert_type(n_fb_str.run(1), int | str)
    n_fb_none: Node[[int], int | None] = inc.with_fallback(_async_fb_zero)
    assert_type(n_fb_none.run(1), int | None)
    n_fb_err: Node[[int], int | ErrorRecord] = inc.with_fallback(_async_fb_err)
    assert_type(n_fb_err.run(1), int | ErrorRecord)
    n_fb_lambda: Node[[int], int | str] = inc.with_fallback(lambda err: err.message)
    assert_type(n_fb_lambda.run(1), int | str)
    n_fb_clear: Node[[int], int] = inc.with_fallback(None)
    assert_type(n_fb_clear.run(1), int)

    def raw_sync(x: int) -> int:
        return x + 1

    async def raw_async(x: int) -> str:
        return str(x)

    n_call_sync: Node[[int], int] = node(raw_sync, name="s")
    assert_type(n_call_sync.tags, frozenset[str])
    assert_type(n_call_sync.retry, RetryPolicy | None)
    assert_type(n_call_sync.timeout, float | None)
    assert_type(n_call_sync.spec.ref, tuple[str, str] | None)
    n_call_async: Node[[int], str] = node(raw_async, name="a")
    n_call_fb: Node[[int], int | str] = node(raw_sync, fallback=_sync_fb_err)
    n_call_afb: Node[[int], str | ErrorRecord] = node(raw_async, fallback=_async_fb_err)
    assert_type(n_call_sync.run(1), int)
    assert_type(n_call_async.run(1), str)
    assert_type(n_call_fb.run(1), int | str)
    assert_type(await n_call_afb.arun(1), str | ErrorRecord)

    f_seq = inc >> to_str
    assert_type(f_seq, Flow[str])
    assert_type(f_seq.run(1), str)
    assert_type(await f_seq.arun(1), str)
    assert_type(f_seq.run_with(args=(1,)), str)
    assert_type(await f_seq.arun_with(args=(1,)), str)

    rt = Runtime(validate=None, store=MemoryStore(), events=MemoryEventBus())
    assert_type(rt.store, StateStore | None)
    assert_type(rt.run(inc, 1), int)
    assert_type(await rt.arun(inc, 1), int)
    assert_type(rt.run(f_seq, 1), str)
    assert_type(await rt.arun(f_seq, 1), str)
    assert_type(rt.run_with(f_seq, args=(1,)), str)
    assert_type(await rt.arun_with(inc, args=(1,)), int)
    assert_type(rt.run(log_none, 1), None)
    assert_type(
        rt.override(default_executor=None, store=None, validate=False, events=None),
        Runtime,
    )

    assert_type(structure_hash(f_seq), str)
    for item in walk_nodes(f_seq):
        _ = check_any_node_exhaustiveness(item)
    assert_type(await LocalRunner().arun(f_seq, (1,)), Any)
    runner_proto: FlowRunner = LocalRunner()
    assert_type(await runner_proto.arun(f_seq, (1,)), Any)
    _path: NodePath = ("s0", "@inc")
    _spec: NodeSpec = inc.spec
    del _path, _spec


async def check_combinator_and_state_inference() -> None:
    f_loop = loop(
        inc, until=lambda v: v.bit_length() > 3, max_steps=3, on_exhausted="raise"
    )
    assert_type(f_loop, Flow[int])

    f_par1 = parallel(inc)
    assert_type(f_par1, Flow[tuple[int]])
    f_par2 = parallel(inc, to_str)
    assert_type(f_par2, Flow[tuple[int, str]])
    f_par3 = parallel(inc, to_str, log_none)
    assert_type(f_par3, Flow[tuple[int, str, None]])
    f_par4 = parallel(inc, to_str, log_none, inc)
    assert_type(f_par4, Flow[tuple[int, str, None, int]])
    f_par5 = parallel(inc, to_str, log_none, inc, to_str)
    assert_type(f_par5, Flow[tuple[int, str, None, int, str]])
    f_par6 = parallel(inc, to_str, log_none, inc, to_str, inc)
    assert_type(f_par6, Flow[tuple[int, str, None, int, str, int]])
    f_par7 = parallel(inc, to_str, log_none, inc, to_str, inc, to_str)
    assert_type(f_par7, Flow[tuple[Any, ...]])
    assert_type(f_par2.run(1), tuple[int, str])

    f_each = each(inc, concurrency=2)
    assert_type(f_each, Flow[list[int]])
    assert_type(f_each.run([1, 2]), list[int])
    assert_type(await f_each.arun([1, 2]), list[int])
    f_each_fb = each(inc.with_fallback(_async_fb_zero))
    assert_type(f_each_fb, Flow[list[int | None]])

    f_route = route({"a": inc, "b": inc}, key=lambda x: str(x), default=inc)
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

    @node
    def kw_node(a: int, *, flag: bool = False) -> str:
        return f"{a}:{flag}"

    assert_type(kw_node.run(1, flag=True), str)
    assert_type(await kw_node.arun(1, flag=True), str)

    err_rec = ErrorRecord.from_exception(ValueError("x"))
    assert_type(err_rec, ErrorRecord)
    assert_type(err_rec.to_exception(), RemoteNodeError)
    assert_type(err_rec.to_exception().record, ErrorRecord)
    assert_type(err_rec.to_dict(), dict[str, Any])
    assert_type(ErrorRecord.from_dict(err_rec.to_dict()), ErrorRecord)
    assert_type(err_rec.attempts, int)
    assert_type(err_rec.exception, BaseException | None)
    nc = current_context().node
    assert_type(nc.name, str)
    assert_type(nc.args, tuple[Any, ...])
    assert_type(nc.kwargs, Mapping[str, Any])
    assert_type(nc.remaining_timeout(), float | None)
    assert_type(nc.is_cancelled(), bool)
    assert_type(nc.last_error, ErrorRecord | None)

    timeout_err = NodeTimeoutError("t", timeout=1.0)
    assert_type(timeout_err.timeout, float | None)
    loop_err = LoopExhaustedError("exhausted", max_steps=5, last_value=10)
    assert_type(loop_err.max_steps, int)
    _ = resolve_node_ref
    _ = run_node_callable
    _ = run_node_callable_sync

    state = current_context().state
    assert_type(state, RunState)
    assert_type(await state.get("k", 0), Any)
    assert_type(await state.set("k", 1), None)
    assert_type(await state.delete("k"), None)
    assert_type(await state.keys(), list[str])
    assert_type(await state.clear(), None)
    assert_type(state.get_sync("k", 0), Any)
    assert_type(state.set_sync("k", 1), None)
    assert_type(state.delete_sync("k"), None)
    assert_type(state.keys_sync(), list[str])
    assert_type(state.clear_sync(), None)

    _ = RetryPolicy(
        delay=0.1,
        max_delay=5.0,
        max_total=10.0,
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
        assert_type(call.latest_attempt, int)
        assert_type(call.remaining_timeout(), float | None)
        assert_type(call.is_cancelled(), bool)
        assert_type(call.mark_cached(), None)
        assert_type(call.last_error, ErrorRecord | None)
        assert_type(call.state, RunState | None)
        assert_type(call.to_dict(), dict[str, Any])
        assert_type(NodeCall.from_dict(call.to_dict()), NodeCall)
        return await call_next(call)


class _WrappedRunner:
    def __init__(self, inner: LocalRunner) -> None:
        self._inner = inner

    async def arun(
        self,
        flow: Flow[Any],
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] = EMPTY_MAPPING,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] = EMPTY_MAPPING,
    ) -> Any:
        return await self._inner.arun(
            flow,
            args,
            kwargs,
            run_id=run_id,
            flow_name=flow_name,
            metadata=metadata,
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


async def check_storage_serializers_events_and_plugins() -> None:
    cp_ser: Serializer = CloudPickleSerializer()
    json_ser: Serializer = JsonSerializer(
        ensure_ascii=False, allow_nan=False, default=str
    )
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

    bus = MemoryEventBus(max_runs=100, max_buffer_size=256)
    tracker = RunTracker(custom_store, record_output=True)
    log_sink = LoggingEventSink("streamlet.typecheck")
    sink_bus: EventSink = bus
    sink_tracker: EventSink = tracker
    sink_log: EventSink = log_sink
    assert_type(bus.get_events("r1"), tuple[FlowEvent, ...])
    async with bus.subscribe("r1", replay=True) as stream:
        async for ev in stream:
            assert_type(ev, FlowEvent)
            assert_type(ev.kind, EventKind)
    assert_type(tracker.store, StateStore | None)
    snap = await tracker.get_run("r1")
    assert_type(snap, RunSnapshot | None)
    snap_explicit = await tracker.get_run("r1", store=custom_store)
    assert_type(snap_explicit, RunSnapshot | None)
    sample_state = NodeState(
        run_id="r1", node_path="/@inc", node_name="inc", status="succeeded", attempt=1
    )
    assert_type(sample_state.to_dict(), dict[str, Any])
    assert_type(NodeState.from_dict(sample_state.to_dict()), NodeState)
    ctrl_state = ControlState(kind="route.decided", node_path="/$route", timestamp=1.0)
    assert_type(ControlState.from_dict(ctrl_state.to_dict()), ControlState)
    sample_snap = RunSnapshot(run_id="r1", flow_name="f", status="succeeded")
    assert_type(RunSnapshot.from_dict(sample_snap.to_dict()), RunSnapshot)
    n_status: NodeStatus = "succeeded"
    r_status: RunStatus = "running"
    assert_type(n_status, NodeStatus)
    assert_type(r_status, RunStatus)
    await tracker.clear_run("r1")
    await tracker.clear_run("r1", store=custom_store)

    checkpoint = CheckpointMiddleware(
        custom_store, version="v1", include_args=True, validate_output=True
    )
    mw_checkpoint: Middleware = checkpoint
    assert_type(checkpoint.store, StateStore | None)
    await checkpoint.clear_run("r1")
    await checkpoint.clear_run("r1", store=custom_store)

    sample_call = NodeCall("r1", "f", "/@inc", inc.spec, args=(1,))
    assert_type(
        await run_node_callable(sample_call, validate=True, enforce_timeout=True), Any
    )
    assert_type(
        run_node_callable_sync(sample_call, validate=True, enforce_timeout=True), Any
    )
    del sink_bus, sink_tracker, sink_log, mw_checkpoint


def check_plugin_conformance() -> None:
    exec_: NodeExecutor = LocalExecutor(tags="cpu")
    exec_gpu: NodeExecutor = LocalExecutor(tags={"gpu"})
    mw: Middleware = _MyMiddleware()
    fb_mw: Middleware = FallbackMiddleware()
    retry_mw: Middleware = RetryMiddleware()
    val_mw: Middleware = PydanticValidationMiddleware()
    to_mw: Middleware = TimeoutMiddleware()

    local = LocalRunner(
        default_executor=LocalExecutor(),
        executors=(exec_, exec_gpu),
        middlewares=default_middlewares(
            outer=[mw],
            before_retry=[mw],
            per_attempt=[mw],
            after_validation=[mw],
        ),
        store=MemoryStore(),
        event_sink=MemoryEventBus(),
    )
    runner: FlowRunner = local
    wrapped: FlowRunner = _WrappedRunner(local)

    rt = Runtime(
        executors=[exec_],
        middlewares=[fb_mw, retry_mw, val_mw, to_mw],
        events=[MemoryEventBus(), RunTracker(), LoggingEventSink()],
    )
    assert_type(rt.runner, FlowRunner)
    assert_type(rt.override(middlewares=default_middlewares(validate=False)), Runtime)
    assert_type(rt.override(validate=False), Runtime)
    rt_custom = Runtime.from_runner(wrapped)
    assert_type(rt_custom.runner, FlowRunner)
    del runner


def check_negative_type_guards() -> None:
    rt = Runtime()
    Runtime(runner=LocalRunner())  # type: ignore[call-arg]
    rt.override(runner=LocalRunner())  # type: ignore[call-arg]
    parallel()  # type: ignore[call-overload]
    loop(inc, until=lambda v: v.upper())  # type: ignore[attr-defined]
    loop(inc, on_exhausted="ignore")  # type: ignore[arg-type]
    RetryPolicy(delay_seconds=0.1)  # type: ignore[call-arg]
    RetryPolicy(max_duration=1.0)  # type: ignore[call-arg]
    ErrorRecord.from_exception(ValueError("x"), _seen=frozenset())  # type: ignore[call-arg]
    inc.run("bad")  # type: ignore[arg-type]
    node(id="legacy")  # type: ignore[call-overload]
    node(discard_output=True)  # type: ignore[call-overload]
