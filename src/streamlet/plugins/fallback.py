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
    _flatten_exception_group,
)


class FallbackMiddleware:
    """Built-in :class:`~streamlet.plugins.Middleware` invoking ``NodeSpec.fallback``.

    Mounted outermost in ``default_middlewares()`` so retries, timeouts,
    input/output validation failures, and business exceptions all flow into
    ``spec.fallback`` cleanly. Never intercepts ``BaseException`` (including
    cancellation) or :class:`~streamlet.exceptions.FlowDefinitionError`.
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
                if any(
                    isinstance(leaf, _helpers.UNCATCHABLE_ERRORS)
                    for leaf in _flatten_exception_group(exc)
                ):
                    raise
                attempts = (
                    exc.attempts
                    if isinstance(exc, RetryExhaustedError) and exc.attempts is not None
                    else attempt_box[0]
                )
                error_record = _error_record_from_exception(
                    ErrorRecord,
                    exc,
                    seen=frozenset(),
                    default_origin=(call.spec.name, call.node_path),
                    attempts=attempts,
                    include_exception=True,
                )
        await anyio.lowlevel.checkpoint()
        return await _invoke_fallback(call, fallback, error_record)


async def _invoke_fallback(
    call: NodeCall,
    fallback: Callable[..., Any],
    error_record: ErrorRecord,
) -> Any:
    target = _helpers.unwrap_callable(fallback)
    fb_args: tuple[Any, ...] = (error_record,) if call.spec.fallback_arity == 1 else ()
    fallback_call = replace(call, last_error=error_record, timeout=None)
    cancel_event = fallback_call.cancel_event
    if _helpers.is_async_callable(target):
        finished = False
        try:
            with use_flow_context(
                _build_flow_context(fallback_call, is_finished=lambda: finished)
            ):
                return await target(*fb_args)
        except anyio.get_cancelled_exc_class():
            if cancel_event is not None:
                cancel_event.set()
            raise
        finally:
            finished = True
    try:
        return await anyio.to_thread.run_sync(
            _run_sync_fallback,
            fallback_call,
            target,
            fb_args,
            abandon_on_cancel=True,
        )
    except anyio.get_cancelled_exc_class():
        if cancel_event is not None:
            cancel_event.set()
        raise


def _run_sync_fallback(
    call: NodeCall,
    fallback: Callable[..., Any],
    fb_args: tuple[Any, ...],
) -> Any:
    finished = False
    try:
        with use_flow_context(_build_flow_context(call, is_finished=lambda: finished)):
            return _check_sync_result(
                call.spec, fallback(*fb_args), node_path=call.node_path
            )
    finally:
        finished = True


__all__ = ["FallbackMiddleware"]
