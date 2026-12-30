"""Layer 6a: Built-in node-level fallback middleware."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import anyio
import anyio.lowlevel

from streamlet import _helpers
from streamlet._context import (
    NextCall,
    NodeCall,
    _build_flow_context,
    _check_sync_result,
    _track_attempts,
    use_flow_context,
)
from streamlet.exceptions import (
    ErrorRecord,
    RetryExhaustedError,
    _error_record_from_exception,
)


class FallbackMiddleware:
    """Built-in :class:`~streamlet.plugins.Middleware` invoking ``NodeSpec.fallback``.

    Mounted outermost in ``default_middlewares()`` so retries, timeouts,
    input/output validation failures, and business exceptions all flow into
    ``spec.fallback`` cleanly. Never intercepts ``BaseException`` (including
    cancellation and :class:`~streamlet.exceptions.FlowControlSignal`) or
    :class:`~streamlet.exceptions.FlowDefinitionError`.
    """

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Execute ``call_next`` and invoke ``call.spec.fallback`` on ``Exception``."""
        fallback = call.spec.fallback
        if fallback is None:
            return await call_next(call)
        with _track_attempts(call.attempt) as attempt_box:
            try:
                return await call_next(call)
            except Exception as exc:
                if _helpers.contains_uncatchable_error(exc):
                    raise
                attempts = (
                    exc.attempts
                    if isinstance(exc, RetryExhaustedError) and exc.attempts is not None
                    else attempt_box[0]
                )
                error_record = _error_record_from_exception(
                    ErrorRecord,
                    exc,
                    retryable=None,
                    seen=frozenset(),
                    default_origin=(call.spec.name, call.node_path),
                    attempts=attempts,
                    include_exception=True,
                )
        await anyio.lowlevel.checkpoint()
        return await _invoke_fallback(call, fallback, error_record)


# --- Internal Fallback Invocation Helpers ---


async def _invoke_fallback(
    call: NodeCall,
    fallback: Callable[..., Any],
    error_record: ErrorRecord,
) -> Any:
    target = _helpers.unwrap_callable(fallback)
    arity = _helpers.validate_fallback_arity(target, node_name=call.spec.name)
    fb_args: tuple[Any, ...] = (error_record,) if arity == 1 else ()
    fallback_call = replace(
        call,
        last_error=error_record,
        timeout_seconds=None,
        _deadline_mono=None,
    )
    if _helpers.is_async_callable(target):
        with use_flow_context(_build_flow_context(fallback_call)):
            return await target(*fb_args)
    return await anyio.to_thread.run_sync(
        _run_sync_fallback,
        fallback_call,
        target,
        fb_args,
        abandon_on_cancel=True,
    )


def _run_sync_fallback(
    call: NodeCall,
    fallback: Callable[..., Any],
    fb_args: tuple[Any, ...],
) -> Any:
    with use_flow_context(_build_flow_context(call)):
        return _check_sync_result(
            call.spec, fallback(*fb_args), node_path=call.node_path
        )


__all__ = ["FallbackMiddleware"]
