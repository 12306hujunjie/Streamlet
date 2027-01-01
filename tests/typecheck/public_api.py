"""Strict mypy type-inference verification for Streamlet 3.0 public API (45 exports)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from typing_extensions import assert_type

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
from streamlet.context import FlowContext, NodeCall
from streamlet.events import (
    EventKind,
    EventSink,
    FlowEvent,
    NodeState,
    RunSnapshot,
    RunTracker,
)
from streamlet.exceptions import (
    LoopExhaustedError,
    NodeTimeoutError,
    RetryExhaustedError,
)
from streamlet.executors import (
    LocalExecutor,
    NodeExecutor,
    run_node_callable,
)
from streamlet.nodes import (
    Each,
    Loop,
    Parallel,
    Route,
    RouteKey,
    Sequence,
)
from streamlet.plugins import (
    CheckpointMiddleware,
    Middleware,
    NextCall,
)
from streamlet.runtime import current_runtime
from streamlet.spec import NodeSpec, resolve_node_ref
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

    n_opts: Node[[int], int] = inc.with_options(
        name="inc_fast",
        tags="cpu",
        retry=2,
        timeout=1.5,
        validate=False,
        metadata={"k": 1},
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

    n_call_sync: Node[[int], int] = node(raw_sync, name="s", validate=False)
    assert_type(n_call_sync.spec.tags, frozenset[str])
    assert_type(n_call_sync.spec.retry, RetryPolicy | None)
    assert_type(n_call_sync.spec.timeout, float | None)
    assert_type(n_call_sync.spec.validate, bool)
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

    store = MemoryStore()
    tracker = RunTracker(store)
    rt = Runtime(validate=True, store=store, events=[tracker])
    assert_type(rt.store, StateStore)
    assert_type(rt.run(inc, 1), int)
    assert_type(await rt.arun(inc, 1), int)
    assert_type(rt.run(f_seq, 1), str)
    assert_type(await rt.arun(f_seq, 1), str)
    shared = RunState(store, "r1")
    assert_type(rt.run_with(f_seq, args=(1,), state=shared), str)
    assert_type(await rt.arun_with(inc, args=(1,), state=shared), int)
    assert_type(rt.run(log_none, 1), None)
    assert_type(rt.override(validate=False, events=()), Runtime)
    assert_type(current_runtime(), Runtime)

    _seq: Sequence[int] = Sequence((inc,))
    _par: Parallel[tuple[int]] = Parallel((inc,))
    _each: Each[list[int]] = Each(inc)
    _route: Route[int] = Route((("a", inc),))
    _loop: Loop[int] = Loop(inc, max_steps=2)
    _rk: RouteKey = "a"
    _spec: NodeSpec = inc.spec
    del _seq, _par, _each, _route, _loop, _rk, _spec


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
    assert_type(err_rec.to_dict(), dict[str, Any])
    assert_type(err_rec.attempts, int)
    assert_type(err_rec.exception, BaseException | None)

    ctx = current_context()
    assert_type(ctx, FlowContext)
    assert_type(ctx.flow_name, str)
    assert_type(ctx.node_name, str)
    assert_type(ctx.node_path, str)
    assert_type(ctx.attempt, int)
    assert_type(ctx.args, tuple[Any, ...])
    assert_type(ctx.kwargs, Mapping[str, Any])
    assert_type(ctx.remaining_timeout(), float | None)
    assert_type(ctx.is_cancelled(), bool)
    assert_type(ctx.last_error, ErrorRecord | None)

    timeout_err = NodeTimeoutError("t", timeout=1.0)
    assert_type(timeout_err.timeout, float | None)
    loop_err = LoopExhaustedError("exhausted", max_steps=5, last_value=10)
    assert_type(loop_err.max_steps, int)
    _ = resolve_node_ref
    _ = run_node_callable

    state = ctx.state
    assert_type(state, RunState)
    assert_type(state.store, StateStore)
    assert_type(state.run_id, str)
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
        assert_type(call.attempt, int)
        assert_type(call.last_error, ErrorRecord | None)
        assert_type(call.state, RunState)
        assert_type(call.metadata, Mapping[str, Any])
        return await call_next(call)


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


class _ZeroInheritSink:
    async def emit(self, event: FlowEvent) -> None:
        assert_type(event.kind, EventKind)


async def check_storage_events_and_plugins() -> None:
    mem_store: StateStore = MemoryStore(max_namespaces=128)
    custom_store: StateStore = _ZeroInheritStore()
    assert isinstance(mem_store, StateStore)
    assert isinstance(custom_store, StateStore)

    tracker = RunTracker(custom_store, record_output=True)
    sink_tracker: EventSink = tracker
    sink_custom: EventSink = _ZeroInheritSink()
    snap = await tracker.get_run("r1")
    assert_type(snap, RunSnapshot | None)
    sample_state = NodeState(node_path="/@inc", node_name="inc", status="succeeded")
    sample_snap = RunSnapshot(
        run_id="r1", flow_name="f", status="succeeded", nodes={"/@inc": sample_state}
    )
    assert_type(sample_snap.nodes, Mapping[str, NodeState])
    await tracker.clear_run("r1")

    checkpoint = CheckpointMiddleware(custom_store, key_fn=lambda c: c.node_path)
    mw_checkpoint: Middleware = checkpoint
    mw_custom: Middleware = _MyMiddleware()
    exec_: NodeExecutor = LocalExecutor(tags="cpu")

    sample_call = NodeCall(
        "r1", "f", "/@inc", inc.spec, RunState(custom_store, "r1"), args=(1,)
    )
    assert_type(await run_node_callable(sample_call), Any)
    rt = Runtime(
        store=custom_store,
        executors=[exec_],
        middlewares=[mw_checkpoint, mw_custom],
        events=[sink_tracker, sink_custom],
    )
    assert_type(rt.override(validate=False), Runtime)


def check_negative_type_guards() -> None:
    parallel()  # type: ignore[call-overload]
    loop(inc, until=lambda v: v.upper())  # type: ignore[attr-defined]
    loop(inc, on_exhausted="ignore")  # type: ignore[arg-type]
    RetryPolicy(delay_seconds=0.1)  # type: ignore[call-arg]
    RetryPolicy(max_duration=1.0)  # type: ignore[call-arg]
    inc.run("bad")  # type: ignore[arg-type]
    node(id="legacy")  # type: ignore[call-overload]
    node(discard_output=True)  # type: ignore[call-overload]
    RunTracker()  # type: ignore[call-arg]
