"""Default ``anyio``-backed local execution suite: runner, executor, middlewares."""

from __future__ import annotations

import functools
import hashlib
import inspect
import logging
import math
import sys
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Final, TypeAlias, TypeVar

import anyio
import anyio.lowlevel

from streamlet import ir, spi
from streamlet.compiler import CompiledFlow, PipeMode, compile_flow, to_static_path
from streamlet.exceptions import (
    FlowControlSignal,
    FlowTimeoutError,
    InputValidationError,
    NodeTimeoutError,
    RetryExhaustedError,
    RoutingError,
    StreamletError,
    WiringError,
)
from streamlet.ir import EMPTY_MAP, Expr, NodeSpec, RetryPolicy, StepPath
from streamlet.validation import PydanticValidationMiddleware

__all__ = [
    "LocalExecutor",
    "LocalRunner",
    "LoggingMiddleware",
    "RetryMiddleware",
    "TimeoutMiddleware",
    "default_middlewares",
    "toggle_validation_middleware",
]

_T = TypeVar("_T")
_Outputs: TypeAlias = dict[StepPath, Any]
_MAX_SUBFLOW_DEPTH: Final[int] = 64
_UNSET: Final[object] = object()
_ACTIVE_CANCEL_SCOPES: ContextVar[tuple[anyio.CancelScope, ...]] = ContextVar(
    "streamlet_active_cancel_scopes", default=()
)
_BOUNDED_RUNNERS: ContextVar[frozenset[int]] = ContextVar(
    "streamlet_bounded_runners", default=frozenset()
)


@contextmanager
def _with_cancel_scope(scope: anyio.CancelScope) -> Iterator[None]:
    token = _ACTIVE_CANCEL_SCOPES.set((*_ACTIVE_CANCEL_SCOPES.get(), scope))
    try:
        yield
    finally:
        _ACTIVE_CANCEL_SCOPES.reset(token)


@contextmanager
def _guard_bounded_runner(runner_id: int, concurrency: int | None) -> Iterator[None]:
    if concurrency is None:
        yield
        return
    active = _BOUNDED_RUNNERS.get()
    if runner_id in active:
        raise WiringError(
            f"Cannot re-enter bounded Runtime/LocalRunner (concurrency={concurrency})"
        )
    token = _BOUNDED_RUNNERS.set(active | {runner_id})
    try:
        yield
    finally:
        _BOUNDED_RUNNERS.reset(token)


def _current_asyncio_cancelling() -> int:
    # AnyIO only balances Task.cancel() with Task.uncancel() on Python 3.11+,
    # so backported Task.cancelling() on Python 3.10 (e.g. backports.asyncio.runner)
    # stays permanently > 0 after any cancelled CancelScope exits.
    if sys.version_info >= (3, 11):
        asyncio_mod = sys.modules.get("asyncio")
        if asyncio_mod is not None:
            try:
                task = asyncio_mod.current_task()
            except RuntimeError:
                task = None
            cancelling = getattr(task, "cancelling", None)
            if callable(cancelling):
                return int(cancelling())
    return 0


def _is_current_task_cancelled(cancelling_baseline: int = 0) -> bool:
    try:
        if anyio.current_effective_deadline() == -math.inf:
            return True
    except RuntimeError:
        return False
    return _current_asyncio_cancelling() > cancelling_baseline


class _AttemptCancelEvent(threading.Event):
    """Attempt-local cancel event isolated from outer events and post-return state."""

    def __init__(
        self,
        parent: threading.Event | None = None,
        scopes: tuple[anyio.CancelScope, ...] = (),
        deadline_mono: float | None = None,
    ) -> None:
        super().__init__()
        self._parent = parent
        self._scopes = scopes
        self._deadline_mono = deadline_mono
        self._owner_thread = threading.get_ident()
        self._cancelling_at_enter = _current_asyncio_cancelling()
        self._finished = False

    def mark_finished(self) -> None:
        self._finished = True

    def attach_scope(self, scope: anyio.CancelScope) -> None:
        self._scopes = (*self._scopes, scope)

    def _poll_cancelled(self) -> bool:
        if self._parent is not None and self._parent.is_set():
            return True
        if any(scope.cancel_called for scope in self._scopes):
            return True
        if self._deadline_mono is not None and time.monotonic() >= self._deadline_mono:
            return True
        return threading.get_ident() == self._owner_thread and (
            _is_current_task_cancelled(self._cancelling_at_enter)
        )

    def is_set(self) -> bool:
        if super().is_set():
            return True
        if self._finished:
            return False
        if self._poll_cancelled():
            super().set()
            return True
        return False

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        if self._parent is None and not self._scopes and self._deadline_mono is None:
            return super().wait(timeout)
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while True:
            if self.is_set():
                return True
            if deadline is None:
                slice_s = 0.02
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return self.is_set()
                slice_s = min(0.02, remaining)
            if super().wait(slice_s):
                return True


class LocalExecutor:
    """Default in-process :class:`~streamlet.spi.Executor` backed by ``anyio``."""

    def __init__(self, tags: Iterable[str] | str | None = None) -> None:
        self._tags = ir.normalize_tags(tags)

    @property
    def tags(self) -> frozenset[str]:
        """Capability tags advertised by this executor."""
        return self._tags

    async def execute(self, call: spi.NodeCall) -> Any:
        """Execute ``call`` locally with :func:`current_flow` mounted."""
        if call.spec.is_async:
            return await spi.run_node_callable(call)
        return await anyio.to_thread.run_sync(
            spi.run_node_callable_sync,
            call,
            abandon_on_cancel=True,
        )


def _build_flow_timeout_error(
    run_id: str,
    timeout_seconds: float | None,
    *,
    detail: str,
    node_name: str | None,
) -> FlowTimeoutError:
    return FlowTimeoutError(
        f"Flow {run_id!r} exceeded flow_timeout {detail}",
        timeout_seconds=timeout_seconds,
        node_name=node_name,
    )


def _build_timeout_error(call: spi.NodeCall, timeout_s: float) -> Exception:
    flow_deadline = call.flow_deadline_mono
    node_name = call.spec.name
    if flow_deadline is not None and (
        (call.deadline_mono is not None and call.deadline_mono >= flow_deadline)
        or time.monotonic() >= flow_deadline
    ):
        flow_timeout = (
            call.flow_timeout_s if call.flow_timeout_s is not None else timeout_s
        )
        return _build_flow_timeout_error(
            call.run_id,
            flow_timeout,
            detail=f"at {call.step_path!r}",
            node_name=node_name,
        )
    return NodeTimeoutError(
        f"Node {node_name!r} timed out ({timeout_s}s, attempt {call.attempt})",
        timeout_seconds=timeout_s,
        node_name=node_name,
    )


class TimeoutMiddleware:
    """Built-in :class:`~streamlet.spi.Middleware` enforcing per-attempt timeout."""

    async def __call__(self, call: spi.NodeCall, call_next: spi.NextCall) -> Any:
        """Apply ``call.timeout_s`` via ``anyio.fail_after`` and ``cancel_event``."""
        if call.timeout_s is None:
            return await call_next(call)
        timeout_s = ir.validate_positive_finite("timeout_s", call.timeout_s)
        attempt_event = _AttemptCancelEvent(parent=call.cancel_event)
        attempt_call = replace(
            call,
            cancel_event=attempt_event,
            deadline_mono=time.monotonic() + timeout_s,
        )
        try:
            with anyio.fail_after(timeout_s) as scope:
                attempt_event.attach_scope(scope)
                result = await call_next(attempt_call)
        except TimeoutError as exc:
            if not scope.cancelled_caught and not scope.cancel_called:
                raise
            attempt_event.set()
            await anyio.lowlevel.checkpoint()
            raise _build_timeout_error(attempt_call, timeout_s) from exc
        except anyio.get_cancelled_exc_class():
            attempt_event.set()
            raise
        finally:
            attempt_event.mark_finished()
        if scope.cancel_called:
            attempt_event.set()
            await anyio.lowlevel.checkpoint()
            raise _build_timeout_error(attempt_call, timeout_s)
        return result


async def _check_not_cancelled(
    call: spi.NodeCall,
    cancel_event: threading.Event | None = None,
) -> None:
    await anyio.lowlevel.checkpoint()
    effective_event = call.cancel_event if cancel_event is None else cancel_event
    if effective_event is not None and effective_event.is_set():
        raise StreamletError(
            f"Task {call.step_path!r} cancelled",
            node_name=call.spec.name,
            retryable=False,
        )


def _reclamp_attempt_timeout(call: spi.NodeCall) -> spi.NodeCall:
    if call.flow_deadline_mono is None:
        return call
    remaining = call.flow_deadline_mono - time.monotonic()
    if remaining <= 0.0:
        raise _build_flow_timeout_error(
            call.run_id,
            call.flow_timeout_s,
            detail="before retry",
            node_name=call.spec.name,
        )
    effective_timeout = (
        remaining if call.timeout_s is None else min(call.timeout_s, remaining)
    )
    return replace(call, timeout_s=effective_timeout)


def _check_retry_budgets(
    call: spi.NodeCall,
    policy: RetryPolicy,
    attempt: int,
    start_mono: float,
    exc: Exception,
) -> float:
    node_name = call.spec.name
    if attempt >= policy.max_attempts:
        if policy.max_attempts == 1:
            raise exc
        raise RetryExhaustedError(
            f"Node {node_name!r} exhausted {policy.max_attempts} attempts: "
            f"{ir.safe_str(exc)}",
            attempts=policy.max_attempts,
            last_exception=exc,
            node_name=node_name,
        ) from exc
    delay_s = policy.compute_delay(attempt)
    if (
        policy.max_duration is not None
        and (time.monotonic() - start_mono) + delay_s >= policy.max_duration
    ):
        raise RetryExhaustedError(
            f"Node {node_name!r} exceeded max_duration ({policy.max_duration}s)",
            attempts=attempt,
            last_exception=exc,
            node_name=node_name,
        ) from exc
    if (
        call.flow_deadline_mono is not None
        and time.monotonic() + delay_s >= call.flow_deadline_mono
    ):
        raise _build_flow_timeout_error(
            call.run_id,
            call.flow_timeout_s,
            detail="during retry backoff",
            node_name=node_name,
        ) from exc
    return delay_s


class RetryMiddleware:
    """Built-in :class:`~streamlet.spi.Middleware` enforcing ``RetryPolicy``."""

    async def __call__(self, call: spi.NodeCall, call_next: spi.NextCall) -> Any:
        """Retry failing attempts with capped exponential backoff and budget checks."""
        await _check_not_cancelled(call)
        policy = call.retry
        if policy is None:
            return await call_next(call)
        start_mono = time.monotonic()
        attempt = 1
        while True:
            await _check_not_cancelled(call)
            try:
                attempt_call = _reclamp_attempt_timeout(replace(call, attempt=attempt))
                return await call_next(attempt_call)
            except Exception as exc:
                if not policy.should_retry(exc):
                    raise
                delay_s = _check_retry_budgets(call, policy, attempt, start_mono, exc)
                if delay_s > 0.0:
                    await anyio.sleep(delay_s)
                attempt += 1


class LoggingMiddleware:
    """Built-in :class:`~streamlet.spi.Middleware` logging node lifecycle events."""

    def __init__(
        self, logger_name: str = "streamlet", level: int = logging.INFO
    ) -> None:
        self._logger = logging.getLogger(logger_name)
        self._level = level

    async def __call__(self, call: spi.NodeCall, call_next: spi.NextCall) -> Any:
        """Log node start, completion duration, suspension, cancellation, or failure."""
        start_ns = time.perf_counter_ns()
        self._logger.log(
            self._level,
            "Node started: run_id=%s path=%s node=%s attempt=%d",
            call.run_id,
            call.step_path,
            call.spec.name,
            call.attempt,
        )
        try:
            result = await call_next(call)
        except FlowControlSignal:
            duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            self._logger.log(
                self._level,
                "Node suspended: run_id=%s path=%s node=%s attempt=%d ms=%.2f",
                call.run_id,
                call.step_path,
                call.spec.name,
                call.attempt,
                duration_ms,
            )
            raise
        except anyio.get_cancelled_exc_class():
            duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            self._logger.log(
                self._level,
                "Node cancelled: run_id=%s path=%s node=%s attempt=%d ms=%.2f",
                call.run_id,
                call.step_path,
                call.spec.name,
                call.attempt,
                duration_ms,
            )
            raise
        except Exception as exc:
            duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            self._logger.log(
                self._level,
                "Node failed: run_id=%s path=%s node=%s attempt=%d ms=%.2f error=%s",
                call.run_id,
                call.step_path,
                call.spec.name,
                call.attempt,
                duration_ms,
                f"{type(exc).__name__}: {ir.safe_str(exc)}",
            )
            raise
        duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        self._logger.log(
            self._level,
            "Node finished: run_id=%s path=%s node=%s attempt=%d ms=%.2f",
            call.run_id,
            call.step_path,
            call.spec.name,
            call.attempt,
            duration_ms,
        )
        return result


def default_middlewares(
    outer: Sequence[spi.Middleware] = (),
    attempt: Sequence[spi.Middleware] = (),
    *,
    validate: bool = True,
) -> tuple[spi.Middleware, ...]:
    """Build the default explicit onion middleware stack in outer-to-inner order.

    Default order:
    ``(*outer, RetryMiddleware(), *attempt, [PydanticValidationMiddleware()],
    TimeoutMiddleware())``.
    """
    stack: list[spi.Middleware] = [*outer, RetryMiddleware(), *attempt]
    if ir.validate_bool("validate", validate):
        stack.append(PydanticValidationMiddleware())
    stack.append(TimeoutMiddleware())
    return tuple(stack)


def toggle_validation_middleware(
    current: tuple[spi.Middleware, ...], validate: bool
) -> tuple[spi.Middleware, ...]:
    """Return ``current`` with :class:`PydanticValidationMiddleware` toggled."""
    if not ir.validate_bool("validate", validate):
        return tuple(
            mw for mw in current if not isinstance(mw, PydanticValidationMiddleware)
        )
    if any(isinstance(mw, PydanticValidationMiddleware) for mw in current):
        return current
    items = list(current)
    timeout_indices = [
        idx for idx, mw in enumerate(items) if isinstance(mw, TimeoutMiddleware)
    ]
    if timeout_indices:
        items.insert(timeout_indices[0], PydanticValidationMiddleware())
        return tuple(items)
    items.append(PydanticValidationMiddleware())
    return tuple(items)


@dataclass(frozen=True, slots=True)
class _Frame:
    step_path: StepPath
    scope_prefixes: tuple[StepPath, ...]
    active_error: spi.ErrorRecord | None = None
    pipe: Any = spi.NO_PIPE
    entry_args: tuple[Any, ...] = ()
    entry_kwargs: Mapping[str, Any] = EMPTY_MAP
    is_entry: bool = False
    bound_args: tuple[Any, ...] = ()
    bound_kwargs: Mapping[str, Any] = EMPTY_MAP
    repeat_loop_path: StepPath | None = None
    bind_depth: int = 0
    pipe_overridden: bool = False

    def step(self, *segments: str, **updates: Any) -> _Frame:
        return replace(self, step_path=(*self.step_path, *segments), **updates)

    def with_pipe(self, pipe: Any = spi.NO_PIPE, **updates: Any) -> _Frame:
        return _Frame(
            step_path=self.step_path,
            scope_prefixes=self.scope_prefixes,
            active_error=self.active_error,
            pipe=pipe,
            **updates,
        )


@dataclass(slots=True)
class _RunState:
    run_id: str
    flow_name: str
    compiled: CompiledFlow
    topology_digest: str
    metadata: Mapping[str, Any]
    flow_deadline_mono: float | None
    flow_timeout_s: float | None
    chain: spi.NextCall
    subflow_depth: int = 0


def _ensure_protocol(obj: Any, proto: type[Any], label: str) -> Any:
    if not isinstance(obj, proto):
        raise TypeError(f"{label} must implement {proto.__name__}")
    return obj


def _normalize_executors(
    executors: Sequence[spi.Executor],
) -> tuple[spi.Executor, ...]:
    normalized: list[spi.Executor] = []
    for executor in executors:
        _ensure_protocol(executor, spi.Executor, "executor")
        raw_tags = executor.tags
        if not isinstance(raw_tags, (frozenset, set)):
            raise TypeError(
                "executor.tags must be a frozenset[str] or set[str], "
                f"got {type(raw_tags).__name__}"
            )
        if not ir.normalize_tags(raw_tags):
            raise ValueError("Registered executor needs >= 1 tag; use default_executor")
        normalized.append(executor)
    return tuple(normalized)


def _normalize_extensions(
    extensions: Mapping[str, spi.ExtensionHandler] | None,
) -> Mapping[str, spi.ExtensionHandler]:
    frozen = ir.freeze_mapping(extensions, recursive=False)
    if not frozen:
        return EMPTY_MAP
    validated: dict[str, spi.ExtensionHandler] = {}
    for kind, handler in frozen.items():
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("Extension kind must be a non-empty string")
        validated[kind] = _ensure_protocol(handler, spi.ExtensionHandler, "handler")
    return ir.freeze_mapping(validated, recursive=False)


def _derive_subflow_digest(parent_digest: str, subflow_digest: str) -> str:
    payload = f"{parent_digest}\x1f{subflow_digest}".encode()
    return hashlib.sha256(payload).hexdigest()


def _contains_passthrough(exc: BaseException) -> bool:
    return any(
        isinstance(leaf, ir.PASSTHROUGH_ERRORS)
        for leaf in ir.flatten_exception_group(exc)
    )


def _unwrap_task_group_error(exc: BaseException) -> BaseException:
    flattened = ir.flatten_exception_group(exc)
    if any(not isinstance(item, (Exception, FlowControlSignal)) for item in flattened):
        return exc
    for item in flattened:
        if isinstance(item, FlowControlSignal):
            return item
    for item in flattened:
        if isinstance(item, ir.PASSTHROUGH_ERRORS):
            return item
    if len(flattened) == 1:
        return flattened[0]
    return exc


async def _run_parallel_branch(
    branch: Callable[[], Awaitable[_T]],
    index: int,
    results: list[Any],
    limiter: anyio.CapacityLimiter | None,
    cancel_scope: anyio.CancelScope,
) -> None:
    try:
        if limiter is None:
            results[index] = await branch()
        else:
            async with limiter:
                results[index] = await branch()
    except anyio.get_cancelled_exc_class():
        cancel_scope.cancel()
        raise


async def _run_parallel(
    branches: Sequence[Callable[[], Awaitable[_T]]], *, concurrency: int | None
) -> list[_T]:
    total = len(branches)
    if total == 1:
        return [await branches[0]()]

    results: list[Any] = [_UNSET] * total
    limiter = anyio.CapacityLimiter(concurrency) if concurrency is not None else None
    pending_exc: BaseException | None = None
    try:
        async with anyio.create_task_group() as task_group:
            with _with_cancel_scope(task_group.cancel_scope):
                for index in range(total):
                    task_group.start_soon(
                        _run_parallel_branch,
                        branches[index],
                        index,
                        results,
                        limiter,
                        task_group.cancel_scope,
                    )
    except BaseException as exc:
        unwrapped = _unwrap_task_group_error(exc)
        if unwrapped is exc:
            raise
        pending_exc = unwrapped
    if pending_exc is not None:
        raise pending_exc
    if any(item is _UNSET for item in results):
        await anyio.lowlevel.checkpoint()
        raise StreamletError(
            "Parallel branch cancelled unexpectedly",
            retryable=False,
        )
    return results


def _match_route(expr: ir.Route, key: Any, decision_path: str) -> tuple[str, Expr]:
    for index, (branch_key, branch_expr) in enumerate(expr.branches):
        if ir.route_key_equals(branch_key, key):
            return ir.route_branch_segment(index), branch_expr
    if expr.default is not None:
        return ir.PATH_ROUTE_DEFAULT, expr.default
    raise RoutingError(
        f"Route at {decision_path!r} has no branch matching {key!r}",
        step_path=decision_path,
    )


def _leaf_matches_types(
    leaf: BaseException, exc_types: tuple[type[Exception], ...]
) -> bool:
    leaf_record = spi.ErrorRecord.from_exception(leaf)
    if leaf_record.matches(*exc_types):
        return True
    return (
        isinstance(leaf, RetryExhaustedError)
        and leaf_record.cause is not None
        and leaf_record.cause.matches(*exc_types)
    )


def _extract_group_leaves(exc: Exception) -> list[BaseException] | None:
    if ir.exception_group_children(exc) is None:
        return None
    return ir.flatten_exception_group(exc)


def _handler_matches(
    exc: Exception,
    record: spi.ErrorRecord,
    leaves: list[BaseException] | None,
    exc_types: tuple[type[Exception], ...],
) -> bool:
    if record.matches(*exc_types):
        return True
    if (
        isinstance(exc, RetryExhaustedError)
        and record.cause is not None
        and record.cause.matches(*exc_types)
    ):
        return True
    return leaves is not None and all(
        _leaf_matches_types(leaf, exc_types) for leaf in leaves
    )


def _match_catch(
    expr: ir.Catch, exc: Exception, record: spi.ErrorRecord
) -> tuple[str, Expr] | None:
    leaves = _extract_group_leaves(exc)
    for index, (exc_types, handler) in enumerate(expr.handlers):
        if _handler_matches(exc, record, leaves, exc_types):
            return ir.catch_handler_segment(index), handler
    if expr.default is not None:
        return ir.PATH_CATCH_DEFAULT, expr.default
    return None


def _resolve_bound_value(
    value: Any, site: StepPath, frame: _Frame, outputs: _Outputs, state: _RunState
) -> Any:
    if value is ir.Error:
        return frame.active_error
    if isinstance(value, ir.OutputRef):
        ref = state.compiled.resolved_refs[site]
        output_key = (*frame.scope_prefixes[ref.scope_depth], *ref.rel_path)
        return outputs[output_key]
    return value


def _check_override_mode(mode: PipeMode) -> None:
    if mode is PipeMode.NONE:
        raise WiringError(
            "Cannot pass pipe_override into child_pipe='inherit' when upstream "
            "pipe is empty; set child_pipe='single'"
        )
    if mode is PipeMode.UNPACK_PAR:
        raise WiringError(
            "Cannot pass pipe_override into child_pipe='inherit' with Par "
            "unpacking; set child_pipe='single'"
        )


def _build_call_args(
    leaf_static: StepPath, frame: _Frame, state: _RunState
) -> tuple[tuple[Any, ...], Mapping[str, Any]]:
    if frame.is_entry:
        if state.compiled.pipe_modes.get(leaf_static) is PipeMode.DISCARD:
            return frame.bound_args, frame.bound_kwargs
        overlap = sorted(set(frame.bound_kwargs) & set(frame.entry_kwargs))
        if overlap:
            raise WiringError(f"Duplicate entry keyword(s): {', '.join(overlap)}")
        merged_args = (*frame.bound_args, *frame.entry_args)
        merged_kwargs = {**frame.bound_kwargs, **frame.entry_kwargs}
        return merged_args, merged_kwargs
    if frame.pipe is spi.NO_PIPE:
        return frame.bound_args, frame.bound_kwargs
    if frame.repeat_loop_path is not None:
        mode = state.compiled.loop_repeat_modes[(frame.repeat_loop_path, leaf_static)]
    else:
        mode = state.compiled.pipe_modes[leaf_static]
    if frame.pipe_overridden:
        _check_override_mode(mode)
    if mode is PipeMode.SINGLE:
        return (*frame.bound_args, frame.pipe), frame.bound_kwargs
    if mode is PipeMode.UNPACK_PAR:
        return (*frame.bound_args, *frame.pipe), frame.bound_kwargs
    return frame.bound_args, frame.bound_kwargs


def _extract_single_input(frame: _Frame, construct_name: str) -> Any:
    if not frame.is_entry:
        if frame.pipe is spi.NO_PIPE:
            raise WiringError(f"{construct_name} requires an upstream input value")
        return frame.pipe
    if frame.entry_kwargs or len(frame.entry_args) != 1:
        raise WiringError(
            f"{construct_name} at entry expects exactly 1 positional argument"
        )
    return frame.entry_args[0]


def _validate_map_items(value: Any) -> list[Any]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(
        value, Iterable
    ):
        raise InputValidationError(f"Map requires iterable, got {type(value).__name__}")
    return list(value)


def _clamp_timeout(
    node_timeout_s: float | None,
    flow_deadline_mono: float | None,
    flow_timeout_s: float | None,
    run_id: str,
    step_path: str,
    node_name: str,
) -> float | None:
    if flow_deadline_mono is None:
        return node_timeout_s
    remaining = flow_deadline_mono - time.monotonic()
    if remaining <= 0.0:
        raise _build_flow_timeout_error(
            run_id,
            flow_timeout_s,
            detail=f"before {step_path!r}",
            node_name=node_name,
        )
    if node_timeout_s is None:
        return remaining
    return min(node_timeout_s, remaining)


def _unwrap_pipe_sentinel(value: Any) -> Any:
    return None if value is spi.NO_PIPE else value


def _ext_remaining_timeout(flow_deadline: float | None) -> float | None:
    if flow_deadline is None:
        return None
    return max(0.0, flow_deadline - time.monotonic())


def _ext_child_frame(
    expr: ir.ExtExpr,
    parent_frame: _Frame,
    segment: str,
    child_segment: str,
    pipe_override: Any,
) -> _Frame:
    child_path = (*parent_frame.step_path, segment, child_segment)
    child_scopes = (*parent_frame.scope_prefixes, child_path)
    if pipe_override is spi.NO_PIPE:
        if expr.child_pipe == "empty":
            return _Frame(
                step_path=child_path,
                scope_prefixes=child_scopes,
                active_error=parent_frame.active_error,
            )
        if expr.child_pipe == "single":
            if parent_frame.pipe is spi.NO_PIPE:
                raise WiringError(
                    f"ExtExpr {expr.kind}:{expr.name!r} has child_pipe='single' and "
                    "requires an upstream pipe or explicit pipe_override in "
                    "eval_child()"
                )
            return _Frame(
                step_path=child_path,
                scope_prefixes=child_scopes,
                active_error=parent_frame.active_error,
                pipe=parent_frame.pipe,
            )
        return replace(parent_frame, step_path=child_path, scope_prefixes=child_scopes)
    if expr.child_pipe == "empty":
        raise WiringError(
            f"ExtExpr {expr.kind}:{expr.name!r} has child_pipe='empty' and cannot "
            "pass pipe_override to eval_child()"
        )
    if expr.child_pipe == "inherit":
        if parent_frame.is_entry:
            return _Frame(
                step_path=child_path,
                scope_prefixes=child_scopes,
                active_error=parent_frame.active_error,
                pipe=spi.NO_PIPE,
                entry_args=(pipe_override,),
                entry_kwargs=parent_frame.entry_kwargs,
                is_entry=True,
            )
        return _Frame(
            step_path=child_path,
            scope_prefixes=child_scopes,
            active_error=parent_frame.active_error,
            pipe=pipe_override,
            repeat_loop_path=parent_frame.repeat_loop_path,
            pipe_overridden=True,
        )
    return _Frame(
        step_path=child_path,
        scope_prefixes=child_scopes,
        active_error=parent_frame.active_error,
        pipe=pipe_override,
    )


async def _execute_with_cancel(executor: spi.Executor, call: spi.NodeCall) -> Any:
    cancel_event = _AttemptCancelEvent(
        parent=call.cancel_event, scopes=_ACTIVE_CANCEL_SCOPES.get()
    )
    await _check_not_cancelled(call, cancel_event)
    effective_call = replace(call, cancel_event=cancel_event)
    try:
        return await executor.execute(effective_call)
    except anyio.get_cancelled_exc_class():
        cancel_event.set()
        raise
    finally:
        cancel_event.mark_finished()


async def _invoke_middleware(
    middleware: spi.Middleware, call_next: spi.NextCall, call: spi.NodeCall
) -> Any:
    return await middleware(call, call_next)


@dataclass(frozen=True, slots=True)
class LocalRunner:
    """Default :class:`~streamlet.spi.FlowRunner` interpreting IR via ``anyio``."""

    default_executor: spi.Executor = field(default_factory=LocalExecutor)
    executors: tuple[spi.Executor, ...] = ()
    middlewares: tuple[spi.Middleware, ...] = field(default_factory=default_middlewares)
    resources: Mapping[str, Any] = EMPTY_MAP
    extensions: Mapping[str, spi.ExtensionHandler] = EMPTY_MAP
    concurrency: int | None = None
    strict_tags: bool = False

    def __post_init__(self) -> None:
        _ensure_protocol(self.default_executor, spi.Executor, "default_executor")
        normalized_executors = _normalize_executors(self.executors)
        normalized_middlewares = tuple(
            _ensure_protocol(mw, spi.Middleware, "middleware")
            for mw in self.middlewares
        )
        normalized_resources = ir.freeze_mapping(self.resources, recursive=False)
        normalized_extensions = _normalize_extensions(self.extensions)
        validated_concurrency = (
            ir.validate_positive_int("concurrency", self.concurrency)
            if self.concurrency is not None
            else None
        )
        object.__setattr__(self, "executors", normalized_executors)
        object.__setattr__(self, "middlewares", normalized_middlewares)
        object.__setattr__(self, "resources", normalized_resources)
        object.__setattr__(self, "extensions", normalized_extensions)
        object.__setattr__(self, "concurrency", validated_concurrency)
        object.__setattr__(
            self, "strict_tags", ir.validate_bool("strict_tags", self.strict_tags)
        )

    def _select_executor(self, spec: NodeSpec) -> spi.Executor:
        if not spec.tags:
            return self.default_executor
        best_executor: spi.Executor | None = None
        best_slack = -1
        for executor in self.executors:
            exec_tags = executor.tags
            if spec.tags <= exec_tags:
                slack = len(exec_tags) - len(spec.tags)
                if best_executor is None or slack < best_slack:
                    best_executor = executor
                    best_slack = slack
        if best_executor is not None:
            return best_executor
        if self.strict_tags:
            raise WiringError(
                f"No executor matches {sorted(spec.tags)!r}",
                node_name=spec.name,
            )
        return self.default_executor

    def _check_extensions(self, compiled: CompiledFlow) -> None:
        missing = sorted(
            kind for kind in compiled.ext_kinds if kind not in self.extensions
        )
        if missing:
            raise WiringError(f"Missing ExtensionHandler for kind(s): {missing!r}")

    def _build_chain(self, limiter: anyio.CapacityLimiter | None) -> spi.NextCall:
        async def _terminal(call: spi.NodeCall) -> Any:
            executor = self._select_executor(call.spec)
            if limiter is None:
                return await _execute_with_cancel(executor, call)
            await _check_not_cancelled(call)
            async with limiter:
                return await _execute_with_cancel(executor, call)

        if not self.middlewares:
            return _terminal
        return functools.reduce(
            lambda next_call, mw: functools.partial(_invoke_middleware, mw, next_call),
            reversed(self.middlewares),
            _terminal,
        )

    async def arun(
        self,
        compiled: CompiledFlow,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        flow_timeout: float | None = None,
    ) -> Any:
        """Execute ``compiled`` asynchronously and return its final value."""
        if flow_timeout is not None:
            flow_timeout = ir.validate_positive_finite("flow_timeout", flow_timeout)
        self._check_extensions(compiled)
        limiter = (
            anyio.CapacityLimiter(self.concurrency)
            if self.concurrency is not None
            else None
        )
        effective_run_id = run_id or uuid.uuid4().hex
        effective_flow_name = flow_name or ir.default_flow_name(compiled.expr)
        flow_deadline = (
            time.monotonic() + flow_timeout if flow_timeout is not None else None
        )
        state = _RunState(
            run_id=effective_run_id,
            flow_name=effective_flow_name,
            compiled=compiled,
            topology_digest=compiled.topology_digest,
            metadata=ir.freeze_mapping(metadata),
            flow_deadline_mono=flow_deadline,
            flow_timeout_s=flow_timeout,
            chain=self._build_chain(limiter),
        )
        root_frame = _Frame(
            step_path=(),
            scope_prefixes=((),),
            entry_args=tuple(args),
            entry_kwargs=ir.freeze_mapping(kwargs, recursive=False),
            is_entry=True,
        )
        with _guard_bounded_runner(id(self), self.concurrency):
            return await self._eval_root(compiled.expr, root_frame, state, flow_timeout)

    async def _eval_root(
        self,
        expr: Expr,
        root_frame: _Frame,
        state: _RunState,
        flow_timeout: float | None,
    ) -> Any:
        if flow_timeout is None:
            return _unwrap_pipe_sentinel(await self._eval(expr, root_frame, {}, state))
        try:
            with anyio.fail_after(flow_timeout) as scope, _with_cancel_scope(scope):
                raw = await self._eval(expr, root_frame, {}, state)
        except TimeoutError as exc:
            if not scope.cancelled_caught and not scope.cancel_called:
                raise
            await anyio.lowlevel.checkpoint()
            raise _build_flow_timeout_error(
                state.run_id,
                flow_timeout,
                detail=f"({flow_timeout}s)",
                node_name=None,
            ) from exc
        if scope.cancel_called:
            await anyio.lowlevel.checkpoint()
            raise _build_flow_timeout_error(
                state.run_id,
                flow_timeout,
                detail=f"({flow_timeout}s)",
                node_name=None,
            )
        return _unwrap_pipe_sentinel(raw)

    async def _eval(
        self, expr: Expr, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        return await _EVAL_HANDLERS[type(expr)](self, expr, frame, outputs, state)

    async def _eval_node(
        self, expr: ir.NodeExpr, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        spec = expr.spec
        node_path = (*frame.step_path, ir.node_segment(spec.name))
        rendered_path = ir.format_step_path(node_path)
        leaf_static = to_static_path(node_path[len(frame.scope_prefixes[0]) :])
        args, kwargs = _build_call_args(leaf_static, frame, state)
        effective_timeout = _clamp_timeout(
            spec.timeout_s,
            state.flow_deadline_mono,
            state.flow_timeout_s,
            state.run_id,
            rendered_path,
            spec.name,
        )
        call = spi.NodeCall(
            run_id=state.run_id,
            flow_name=state.flow_name,
            step_path=rendered_path,
            spec=spec,
            args=args,
            kwargs=kwargs,
            timeout_s=effective_timeout,
            retry=spec.retry,
            metadata=state.metadata,
            resources=self.resources,
            topology_digest=state.topology_digest,
            flow_deadline_mono=state.flow_deadline_mono,
            flow_timeout_s=state.flow_timeout_s,
        )
        raw = await state.chain(call)
        subflow_expr = ir.extract_subflow_expr(raw)
        result = (
            await self._run_subflow(node_path, subflow_expr, state)
            if subflow_expr is not None
            else raw
        )
        if leaf_static in state.compiled.retained_paths:
            outputs[node_path] = result
        return spi.NO_PIPE if spec.void else result

    async def _run_subflow(
        self, node_path: StepPath, subflow_expr: Expr, state: _RunState
    ) -> Any:
        if state.subflow_depth >= _MAX_SUBFLOW_DEPTH:
            raise RecursionError(
                f"Dynamic subflow exceeded depth ({_MAX_SUBFLOW_DEPTH})"
            )
        compiled_subflow = compile_flow(subflow_expr)
        self._check_extensions(compiled_subflow)
        subflow_path = (*node_path, ir.PATH_SUBFLOW)
        subflow_state = replace(
            state,
            compiled=compiled_subflow,
            topology_digest=_derive_subflow_digest(
                state.topology_digest, compiled_subflow.topology_digest
            ),
            subflow_depth=state.subflow_depth + 1,
        )
        subflow_frame = _Frame(
            step_path=subflow_path,
            scope_prefixes=(subflow_path,),
            is_entry=True,
        )
        raw = await self._eval(compiled_subflow.expr, subflow_frame, {}, subflow_state)
        return _unwrap_pipe_sentinel(raw)

    async def _eval_bind(
        self, expr: ir.Bind, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        bind_static = to_static_path(frame.step_path[len(frame.scope_prefixes[0]) :])
        resolved_args = tuple(
            _resolve_bound_value(
                arg,
                ir.bind_arg_site(bind_static, frame.bind_depth, index),
                frame,
                outputs,
                state,
            )
            for index, arg in enumerate(expr.args)
        )
        resolved_kwargs = {
            key: _resolve_bound_value(
                val,
                ir.bind_kw_site(bind_static, frame.bind_depth, key),
                frame,
                outputs,
                state,
            )
            for key, val in expr.kwargs.items()
        }
        next_bind_depth = frame.bind_depth + 1 if isinstance(expr.expr, ir.Bind) else 0
        child_frame = replace(
            frame,
            bound_args=(*resolved_args, *frame.bound_args),
            bound_kwargs={**resolved_kwargs, **frame.bound_kwargs},
            bind_depth=next_bind_depth,
        )
        result = await self._eval(expr.expr, child_frame, outputs, state)
        if bind_static in state.compiled.retained_paths:
            outputs[frame.step_path] = _unwrap_pipe_sentinel(result)
        return result

    async def _eval_seq(
        self, expr: ir.Seq, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        current_frame = frame
        result: Any = spi.NO_PIPE
        for index, step in enumerate(expr.steps):
            result = await self._eval(
                step, current_frame.step(ir.seq_segment(index)), outputs, state
            )
            current_frame = frame.with_pipe(result)
        return result

    async def _eval_par(
        self, expr: ir.Par, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        branch_outputs = [dict(outputs) for _ in expr.branches]
        branch_tasks = [
            functools.partial(
                self._eval,
                branch,
                frame.step(ir.par_segment(index)),
                branch_outputs[index],
                state,
            )
            for index, branch in enumerate(expr.branches)
        ]
        results = await _run_parallel(branch_tasks, concurrency=self.concurrency)
        for local_outputs in branch_outputs:
            outputs.update(local_outputs)
        return tuple(_unwrap_pipe_sentinel(result) for result in results)

    async def _eval_map(
        self, expr: ir.Map, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        items = _validate_map_items(_extract_single_input(frame, "Map"))
        if not items:
            return []
        concurrency = self.concurrency if expr.concurrency is None else expr.concurrency
        item_tasks: list[Callable[[], Awaitable[Any]]] = []
        for index, item in enumerate(items):
            item_path = (*frame.step_path, ir.map_segment(index))
            item_frame = _Frame(
                step_path=item_path,
                scope_prefixes=(*frame.scope_prefixes, item_path),
                active_error=frame.active_error,
                pipe=item,
            )
            item_tasks.append(
                functools.partial(
                    self._eval, expr.body, item_frame, dict(outputs), state
                )
            )
        results = await _run_parallel(item_tasks, concurrency=concurrency)
        return [_unwrap_pipe_sentinel(result) for result in results]

    async def _eval_route(
        self, expr: ir.Route, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        decision_path = ir.format_step_path((*frame.step_path, ir.PATH_ROUTE_DECISION))
        route_key = _extract_single_input(frame, "Route")
        selected_segment, selected_expr = _match_route(expr, route_key, decision_path)
        next_frame = frame.with_pipe().step(selected_segment)
        return await self._eval(selected_expr, next_frame, dict(outputs), state)

    async def _eval_catch(
        self, expr: ir.Catch, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        try:
            return await self._eval(
                expr.primary,
                frame.step(ir.PATH_CATCH_TRY),
                dict(outputs),
                state,
            )
        except Exception as exc:
            if _contains_passthrough(exc):
                raise
            error_record = spi.ErrorRecord.from_exception(exc)
            matched = _match_catch(expr, exc, error_record)
            if matched is None:
                raise
            segment, fallback_expr = matched
            fallback_frame = replace(
                frame,
                step_path=(*frame.step_path, segment),
                active_error=error_record,
                bound_args=(),
                bound_kwargs=EMPTY_MAP,
                bind_depth=0,
            )
            return await self._eval(fallback_expr, fallback_frame, dict(outputs), state)

    async def _eval_safe(
        self, expr: ir.Safe, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        try:
            value = await self._eval(
                expr.expr, frame.step(ir.PATH_SAFE), dict(outputs), state
            )
        except Exception as exc:
            if _contains_passthrough(exc):
                raise
            return spi.Result.failure(spi.ErrorRecord.from_exception(exc))
        return spi.Result.success(_unwrap_pipe_sentinel(value))

    async def _eval_loop(
        self, expr: ir.Loop, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        loop_static = to_static_path(frame.step_path[len(frame.scope_prefixes[0]) :])
        current_frame = frame
        last_value: Any = spi.NO_PIPE
        for iteration in range(expr.max_steps):
            iter_path = (*frame.step_path, ir.loop_segment(iteration))
            iter_frame = replace(
                current_frame,
                step_path=iter_path,
                scope_prefixes=(*frame.scope_prefixes, iter_path),
            )
            value = await self._eval(expr.body, iter_frame, dict(outputs), state)
            last_value = value
            if expr.until is not None:
                predicate_result = expr.until(_unwrap_pipe_sentinel(value))
                if inspect.isawaitable(predicate_result):
                    predicate_result = await predicate_result
                if predicate_result:
                    return last_value
            current_frame = frame.with_pipe(last_value, repeat_loop_path=loop_static)
        return last_value

    async def _eval_named(
        self, expr: ir.Named, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        segment = ir.named_segment(expr.alias)
        named_path = (*frame.step_path, segment)
        named_static = to_static_path(named_path[len(frame.scope_prefixes[0]) :])
        result = await self._eval(expr.expr, frame.step(segment), outputs, state)
        if named_static in state.compiled.retained_paths:
            outputs[named_path] = _unwrap_pipe_sentinel(result)
        return result

    async def _eval_ext(
        self, expr: ir.ExtExpr, frame: _Frame, outputs: _Outputs, state: _RunState
    ) -> Any:
        handler = self.extensions.get(expr.kind)
        if handler is None:
            raise WiringError(f"No ExtensionHandler registered for kind={expr.kind!r}")
        segment = ir.ext_segment(expr.kind, expr.name)
        ext_path = (*frame.step_path, segment)
        ext_static = to_static_path(ext_path[len(frame.scope_prefixes[0]) :])
        child_counts: dict[int, int] = {}

        async def _eval_child(index: int, pipe_override: Any = spi.NO_PIPE) -> Any:
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or not (0 <= index < len(expr.children))
            ):
                raise IndexError(
                    f"ExtExpr {expr.kind}:{expr.name!r} child index {index!r} "
                    "out of range"
                )
            count = child_counts.get(index, 0) + 1
            child_counts[index] = count
            child_segment = ir.ext_child_segment(index, count)
            child_frame = _ext_child_frame(
                expr, frame, segment, child_segment, pipe_override
            )
            child_result = await self._eval(
                expr.children[index], child_frame, dict(outputs), state
            )
            return _unwrap_pipe_sentinel(child_result)

        flow_deadline = state.flow_deadline_mono
        cancel_event = _AttemptCancelEvent(
            scopes=_ACTIVE_CANCEL_SCOPES.get(),
            deadline_mono=flow_deadline,
        )
        ext_context = spi.ExtensionContext(
            expr=expr,
            step_path=ir.format_step_path(ext_path),
            run_id=state.run_id,
            flow_name=state.flow_name,
            pipe=_unwrap_pipe_sentinel(frame.pipe),
            has_pipe=frame.pipe is not spi.NO_PIPE,
            entry_args=frame.entry_args,
            entry_kwargs=frame.entry_kwargs,
            metadata=state.metadata,
            resources=self.resources,
            eval_child=_eval_child,
            topology_digest=state.topology_digest,
            flow_deadline_mono=flow_deadline,
            active_error=frame.active_error,
            _remaining_timeout=functools.partial(_ext_remaining_timeout, flow_deadline),
            _is_cancelled=cancel_event.is_set,
        )
        try:
            result = await handler(ext_context)
        except anyio.get_cancelled_exc_class():
            cancel_event.set()
            raise
        finally:
            cancel_event.mark_finished()
        if ext_static in state.compiled.retained_paths:
            outputs[ext_path] = result
        return spi.NO_PIPE if expr.pipe_out == "empty" else result


_EvalFn: TypeAlias = Callable[
    [LocalRunner, Any, _Frame, _Outputs, _RunState], Awaitable[Any]
]
_EVAL_HANDLERS: Final[dict[type[Any], _EvalFn]] = {
    ir.NodeExpr: LocalRunner._eval_node,
    ir.Bind: LocalRunner._eval_bind,
    ir.Seq: LocalRunner._eval_seq,
    ir.Par: LocalRunner._eval_par,
    ir.Map: LocalRunner._eval_map,
    ir.Route: LocalRunner._eval_route,
    ir.Catch: LocalRunner._eval_catch,
    ir.Safe: LocalRunner._eval_safe,
    ir.Loop: LocalRunner._eval_loop,
    ir.Named: LocalRunner._eval_named,
    ir.ExtExpr: LocalRunner._eval_ext,
}
