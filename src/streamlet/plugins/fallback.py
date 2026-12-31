"""Layer 6a: Built-in node-level fallback middleware."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import anyio.lowlevel

from streamlet import _helpers
from streamlet._context import (
    NextCall,
    NodeCall,
    _emit_event,
    _invoke_with_context,
)
from streamlet._helpers import EMPTY_MAPPING
from streamlet.events.protocol import FlowEvent
from streamlet.exceptions import (
    ErrorRecord,
    RemoteNodeError,
    RetryExhaustedError,
    _error_record_from_exception,
    _flatten_exception_group,
    _record_contains_any,
)


class FallbackMiddleware:
    """Built-in :class:`~streamlet.plugins.Middleware` invoking ``NodeSpec.fallback``.

    Mounted outside ``before_retry`` and :class:`~streamlet.plugins.RetryMiddleware`
    in ``default_middlewares()`` so retries, timeouts, input/output validation
    failures, and business exceptions all flow into ``spec.fallback`` cleanly
    while ``before_retry`` plugins such as :class:`CheckpointMiddleware` never
    cache degraded fallback values. Never intercepts ``BaseException``
    (including cancellation) or :class:`~streamlet.exceptions.FlowDefinitionError`.
    """

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Execute ``call_next`` and invoke ``call.spec.fallback`` on ``Exception``."""
        fallback = call.spec.fallback
        if fallback is None:
            return await call_next(call)
        try:
            return await call_next(call)
        except Exception as exc:
            if any(_is_uncatchable(leaf) for leaf in _flatten_exception_group(exc)):
                raise
            attempts = (
                exc.attempts
                if isinstance(exc, RetryExhaustedError) and exc.attempts is not None
                else call.latest_attempt
            )
            error_record = _error_record_from_exception(
                ErrorRecord,
                exc,
                seen=frozenset(),
                default_origin=(call.spec.name, call.node_path),
                attempts=attempts,
                include_exception=True,
            )
            if call._tracker is not None:
                call._tracker.fallback_used = True
            if call._event_sink is not None:
                event_error = _error_record_from_exception(
                    ErrorRecord,
                    exc,
                    seen=frozenset(),
                    default_origin=(call.spec.name, call.node_path),
                    attempts=attempts,
                    include_exception=False,
                )
                await _emit_event(
                    call._event_sink,
                    FlowEvent(
                        kind="node.fallback",
                        run_id=call.run_id,
                        flow_name=call.flow_name,
                        timestamp=time.time(),
                        node_path=call.node_path,
                        node_name=call.spec.name,
                        attempt=attempts,
                        detail={
                            "started_at": (
                                call._tracker.started_at
                                if call._tracker is not None
                                else None
                            )
                        },
                        error=event_error,
                    ),
                )
        await anyio.lowlevel.checkpoint()
        return await _invoke_fallback(call, fallback, error_record)


def _is_uncatchable(leaf: BaseException) -> bool:
    if isinstance(leaf, _helpers.UNCATCHABLE_ERRORS):
        return True
    return isinstance(leaf, RemoteNodeError) and _record_contains_any(
        leaf.record, _helpers.UNCATCHABLE_ERRORS
    )


async def _invoke_fallback(
    call: NodeCall,
    fallback: Callable[..., Any],
    error_record: ErrorRecord,
) -> Any:
    target = _helpers.unwrap_callable(fallback)
    fb_args: tuple[Any, ...] = (error_record,) if call.spec.fallback_arity == 1 else ()
    # Preserve call._deadline_mono so any outer TimeoutMiddleware still bounds fallback.
    fallback_call = replace(
        call,
        attempt=error_record.attempts,
        last_error=error_record,
        timeout=None,
    )
    return await _invoke_with_context(
        fallback_call,
        target,
        fb_args,
        EMPTY_MAPPING,
        is_async=_helpers.is_async_callable(target),
        frame_path_suffix=_helpers.PATH_FALLBACK_CONTROL,
    )


__all__ = ["FallbackMiddleware"]
