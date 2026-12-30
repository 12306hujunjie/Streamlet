"""Layer 6a: Built-in node lifecycle logging middleware."""

from __future__ import annotations

import logging
import time
from typing import Any

import anyio

from streamlet import _helpers
from streamlet._context import NextCall, NodeCall
from streamlet.exceptions import FlowControlSignal


class LoggingMiddleware:
    """Built-in :class:`~streamlet.plugins.Middleware` logging node lifecycle events."""

    def __init__(
        self, logger_name: str = "streamlet", level: int = logging.INFO
    ) -> None:
        self._logger = logging.getLogger(logger_name)
        self._level = level

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Log node start, completion duration, suspension, cancellation, or failure."""
        if not self._logger.isEnabledFor(self._level):
            return await call_next(call)
        start_ns = time.perf_counter_ns()
        self._logger.log(
            self._level,
            "Node started: run_id=%s path=%s node=%s attempt=%d",
            call.run_id,
            call.node_path,
            call.spec.name,
            call.attempt,
        )
        try:
            result = await call_next(call)
        except FlowControlSignal:
            self._log_outcome("suspended", call, start_ns)
            raise
        except anyio.get_cancelled_exc_class():
            self._log_outcome("cancelled", call, start_ns)
            raise
        except Exception as exc:
            self._log_outcome("failed", call, start_ns, error=exc)
            raise
        self._log_outcome("finished", call, start_ns)
        return result

    def _log_outcome(
        self,
        label: str,
        call: NodeCall,
        start_ns: int,
        error: BaseException | None = None,
    ) -> None:
        duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        if error is None:
            self._logger.log(
                self._level,
                "Node %s: run_id=%s path=%s node=%s attempt=%d ms=%.2f",
                label,
                call.run_id,
                call.node_path,
                call.spec.name,
                call.attempt,
                duration_ms,
            )
            return
        self._logger.log(
            self._level,
            "Node %s: run_id=%s path=%s node=%s attempt=%d ms=%.2f error=%s",
            label,
            call.run_id,
            call.node_path,
            call.spec.name,
            call.attempt,
            duration_ms,
            f"{type(error).__name__}: {_helpers.safe_str(error)}",
        )


__all__ = ["LoggingMiddleware"]
