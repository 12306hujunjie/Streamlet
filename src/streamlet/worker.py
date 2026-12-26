"""Unified worker-side step execution bridge for local and remote backends.

This L2 module provides :func:`run_step_fn` and :func:`run_step_fn_sync` as the
single execution entrypoint shared by :class:`~streamlet.local_backend.LocalBackend`
and remote workers (process pools, Ray, Celery, Temporal). It mounts
:func:`~streamlet.context.current_flow`, enters :attr:`~streamlet.spi.WorkerEnv.hooks`,
performs Pydantic input/output validation via :mod:`streamlet.validation`,
enforces ``@node(void=True)`` and sync-awaitable invariants, and detects
dynamically spawned subflows.

This module has strictly zero ``anyio`` dependency.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, NoReturn

from streamlet.ast import (
    Bind,
    Catch,
    Expr,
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
)
from streamlet.context import FlowContext, use_flow_context
from streamlet.spi import Codec, WorkerEnv
from streamlet.validation import validate_call_args, validate_return_value

__all__ = [
    "StepExecutionResult",
    "SyncAwaitableError",
    "extract_subflow_expr",
    "is_subflow_value",
    "run_step_fn",
    "run_step_fn_sync",
]

_EMPTY_STR_MAPPING: Mapping[str, str] = MappingProxyType({})
_EMPTY_WORKER_ENV: Final[WorkerEnv] = WorkerEnv()


class SyncAwaitableError(TypeError):
    """Raised when a synchronous node returns an awaitable or coroutine object.

    Explicitly marked non-retryable so retry policies never retry deterministic
    sync/async declaration mismatches.
    """

    retryable: bool = False


@dataclass(frozen=True, slots=True)
class StepExecutionResult:
    """Result returned by :func:`run_step_fn` and :func:`run_step_fn_sync`.

    Attributes:
        value: Validated output value (``None`` when ``spec.void`` is ``True``),
            or the spawned subflow expression / encoded ``ExprDescriptor``.
        is_subflow: ``True`` when the node produced a dynamic subflow.
    """

    value: Any
    is_subflow: bool = False


def extract_subflow_expr(value: Any) -> Expr | None:
    """Return the underlying :data:`Expr` if ``value`` is a dynamic subflow."""
    if isinstance(
        value,
        (NodeExpr, Bind, Seq, Par, Map, Route, Catch, Safe, Loop, Wait, Named),
    ):
        return value
    inner = getattr(value, "expr", None)
    if isinstance(
        inner,
        (NodeExpr, Bind, Seq, Par, Map, Route, Catch, Safe, Loop, Wait, Named),
    ):
        return inner
    return None


def is_subflow_value(value: Any) -> bool:
    """Return ``True`` if ``value`` is an AST :data:`Expr` or ``Flow`` wrapper."""
    return extract_subflow_expr(value) is not None


def _prepare_context(
    ctx: FlowContext,
    worker_env: WorkerEnv | None,
) -> tuple[FlowContext, WorkerEnv]:
    """Merge ``worker_env.resources`` into ``ctx`` when not already identical."""
    env = worker_env if worker_env is not None else _EMPTY_WORKER_ENV
    if not env.resources or ctx.resources is env.resources:
        return ctx, env
    merged_ctx = FlowContext(
        run_id=ctx.run_id,
        name=ctx.name,
        node=ctx.node,
        metadata=ctx.metadata,
        resources={**ctx.resources, **env.resources},
    )
    return merged_ctx, env


def _reject_sync_awaitable(spec: NodeSpec, raw_result: Any) -> NoReturn:
    """Close unawaited coroutines to avoid warnings and raise non-retryable error."""
    if inspect.iscoroutine(raw_result):
        raw_result.close()
    raise SyncAwaitableError(
        f"Synchronous node {spec.id!r} returned an awaitable "
        f"({type(raw_result).__name__!r}); declare the node with 'async def'"
    )


def _finalize_result(
    spec: NodeSpec,
    raw_result: Any,
    *,
    validate: bool,
    codec: Codec | None,
) -> StepExecutionResult:
    """Handle dynamic subflow detection, output validation, and ``void`` clearing."""
    sub_expr = extract_subflow_expr(raw_result)
    if sub_expr is not None:
        payload: Any = codec.encode_expr(sub_expr) if codec is not None else sub_expr
        return StepExecutionResult(value=payload, is_subflow=True)

    validated = validate_return_value(spec.fn, raw_result) if validate else raw_result
    if spec.void:
        return StepExecutionResult(value=None, is_subflow=False)
    return StepExecutionResult(value=validated, is_subflow=False)


def _prepare_call_args(
    spec: NodeSpec,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    validate: bool,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if validate:
        return validate_call_args(spec.fn, args, kwargs)
    return args, dict(kwargs)


async def run_step_fn(
    spec: NodeSpec,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    ctx: FlowContext,
    *,
    validate: bool = True,
    headers: Mapping[str, str] = _EMPTY_STR_MAPPING,
    worker_env: WorkerEnv | None = None,
    codec: Codec | None = None,
) -> StepExecutionResult:
    """Execute a node specification asynchronously inside a mounted worker scope.

    Supports both ``async def`` and synchronous ``spec.fn`` callables. Mounts
    :func:`~streamlet.context.current_flow`, enters all ``worker_env.hooks``,
    validates inputs (when ``validate=True``), executes ``spec.fn``, rejects
    awaitables returned from synchronous functions, skips output validation for
    dynamic subflows, and validates return annotations before clearing outputs
    for ``@node(void=True)``.

    Args:
        spec: Target :class:`~streamlet.ast.NodeSpec`.
        args: Positional arguments for ``spec.fn``.
        kwargs: Keyword arguments for ``spec.fn``.
        ctx: Per-attempt :class:`~streamlet.context.FlowContext`.
        validate: Whether to run Pydantic input and output validation.
        headers: Propagation headers (for example W3C ``traceparent``).
        worker_env: Optional worker-local resources and hooks.
        codec: Optional :class:`~streamlet.spi.Codec` used by remote workers to
            encode dynamic subflows into :class:`~streamlet.ast.ExprDescriptor`.

    Returns:
        :class:`StepExecutionResult` carrying the final value and ``is_subflow``.

    Raises:
        InputValidationError: If input validation fails.
        OutputValidationError: If output validation fails.
        SyncAwaitableError: If a synchronous node returns an awaitable.
    """
    effective_ctx, effective_env = _prepare_context(ctx, worker_env)
    with ExitStack() as stack:
        stack.enter_context(use_flow_context(effective_ctx))
        for hook in effective_env.hooks:
            stack.enter_context(hook(spec, effective_ctx, headers))

        v_args, v_kwargs = _prepare_call_args(spec, args, kwargs, validate=validate)
        if spec.is_async:
            raw_result = await spec.fn(*v_args, **v_kwargs)
        else:
            raw_result = spec.fn(*v_args, **v_kwargs)
            if inspect.isawaitable(raw_result):
                _reject_sync_awaitable(spec, raw_result)

        return _finalize_result(spec, raw_result, validate=validate, codec=codec)


def run_step_fn_sync(
    spec: NodeSpec,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    ctx: FlowContext,
    *,
    validate: bool = True,
    headers: Mapping[str, str] = _EMPTY_STR_MAPPING,
    worker_env: WorkerEnv | None = None,
    codec: Codec | None = None,
) -> StepExecutionResult:
    """Execute a synchronous node specification inside a mounted worker scope.

    Synchronous mirror of :func:`run_step_fn` used by thread-pool workers and
    synchronous remote workers. Rejects ``spec.is_async=True`` with
    :class:`TypeError`.

    Args:
        spec: Target synchronous :class:`~streamlet.ast.NodeSpec`.
        args: Positional arguments for ``spec.fn``.
        kwargs: Keyword arguments for ``spec.fn``.
        ctx: Per-attempt :class:`~streamlet.context.FlowContext`.
        validate: Whether to run Pydantic input and output validation.
        headers: Propagation headers (for example W3C ``traceparent``).
        worker_env: Optional worker-local resources and hooks.
        codec: Optional :class:`~streamlet.spi.Codec` used by remote workers to
            encode dynamic subflows into :class:`~streamlet.ast.ExprDescriptor`.

    Returns:
        :class:`StepExecutionResult` carrying the final value and ``is_subflow``.

    Raises:
        TypeError: If ``spec.is_async`` is ``True``.
        InputValidationError: If input validation fails.
        OutputValidationError: If output validation fails.
        SyncAwaitableError: If ``spec.fn`` returns an awaitable.
    """
    if spec.is_async:
        raise TypeError(
            f"Async node {spec.id!r} cannot be executed via run_step_fn_sync; "
            "use run_step_fn"
        )
    effective_ctx, effective_env = _prepare_context(ctx, worker_env)
    with ExitStack() as stack:
        stack.enter_context(use_flow_context(effective_ctx))
        for hook in effective_env.hooks:
            stack.enter_context(hook(spec, effective_ctx, headers))

        v_args, v_kwargs = _prepare_call_args(spec, args, kwargs, validate=validate)
        raw_result = spec.fn(*v_args, **v_kwargs)
        if inspect.isawaitable(raw_result):
            _reject_sync_awaitable(spec, raw_result)

        return _finalize_result(spec, raw_result, validate=validate, codec=codec)
