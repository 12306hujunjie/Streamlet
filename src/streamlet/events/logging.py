"""Layer 2b: Thin stdlib logging EventSink for workflow/control/node events."""

from __future__ import annotations

import logging

from streamlet import _helpers
from streamlet.events.protocol import FlowEvent


class LoggingEventSink:
    """Thin :class:`~streamlet.events.EventSink` forwarding events to ``logging``."""

    __slots__ = ("_logger", "_level")

    def __init__(
        self,
        logger_name: str = "streamlet",
        level: int = logging.INFO,
    ) -> None:
        _helpers.validate_non_empty_str("logger_name", logger_name)
        if isinstance(level, bool) or not isinstance(level, int):
            raise TypeError(f"level must be an int, got {type(level).__name__}")
        self._logger = logging.getLogger(logger_name)
        self._level = level

    async def emit(self, event: FlowEvent) -> None:
        """Emit a compact structured log line for ``event``."""
        if not self._logger.isEnabledFor(self._level):
            return
        parts = [
            f"event={event.kind}",
            f"run_id={event.run_id}",
            f"flow={event.flow_name}",
        ]
        if event.node_path is not None:
            parts.append(f"path={event.node_path}")
        if event.node_name is not None:
            parts.append(f"node={event.node_name}")
        if event.attempt is not None:
            parts.append(f"attempt={event.attempt}")
        if event.duration_ms is not None:
            parts.append(f"ms={event.duration_ms:.2f}")
        if event.error is not None:
            parts.append(f"error={event.error.type_name}: {event.error.message}")
        self._logger.log(self._level, " ".join(parts))


__all__ = ["LoggingEventSink"]
