"""Exception and control-flow signal hierarchy for Streamlet v3 (L0, pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "FlowControlSignal",
    "FlowControlSignalGroup",
    "FlowTimeoutError",
    "InputValidationError",
    "NodeTimeoutError",
    "OutputValidationError",
    "RetryExhaustedError",
    "StreamletError",
    "SyncAwaitableError",
    "WiringError",
]


def _reconstruct_error(
    cls: type[BaseException], message: str, kwargs: dict[str, Any]
) -> BaseException:
    return cls(message, **kwargs)


class FlowControlSignal(BaseException):
    """Non-error control-flow signal (e.g. HITL suspend) bypassing Catch/Safe."""

    def __init__(
        self, message: str = "", *, step_path: str | None = None, payload: Any = None
    ) -> None:
        self.step_path = step_path
        self.payload = payload
        super().__init__(message)

    def _reduce_kwargs(self) -> dict[str, Any]:
        return {"step_path": self.step_path, "payload": self.payload}

    def __reduce__(self) -> tuple[Any, ...]:
        msg = str(self.args[0]) if self.args else ""
        return (_reconstruct_error, (type(self), msg, self._reduce_kwargs()))


class FlowControlSignalGroup(FlowControlSignal):
    """Aggregates multiple concurrent :class:`FlowControlSignal`s from Par/Map."""

    def __init__(
        self,
        message: str = "",
        *,
        signals: Sequence[FlowControlSignal] = (),
        step_path: str | None = None,
        payload: Any = None,
    ) -> None:
        self.signals: tuple[FlowControlSignal, ...] = tuple(signals)
        super().__init__(message, step_path=step_path, payload=payload)

    def _reduce_kwargs(self) -> dict[str, Any]:
        return {**super()._reduce_kwargs(), "signals": self.signals}


class StreamletError(Exception):
    """Base exception for all Streamlet framework errors."""

    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        node_name: str | None = None,
        retryable: bool | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.node_name = node_name
        if retryable is not None:
            self.retryable = retryable
        self.context: dict[str, Any] = dict(context) if context else {}
        super().__init__(message)

    def _reduce_kwargs(self) -> dict[str, Any]:
        return {
            "node_name": self.node_name,
            "retryable": self.retryable,
            "context": self.context,
        }

    def __reduce__(self) -> tuple[Any, ...]:
        msg = str(self.args[0]) if self.args else ""
        return (_reconstruct_error, (type(self), msg, self._reduce_kwargs()))


class WiringError(StreamletError):
    """Static compilation, binding, scoping, or routing wiring error."""


class InputValidationError(StreamletError):
    """Node input validation failure (hard non-retryable)."""


class OutputValidationError(StreamletError):
    """Node output validation failure (retryable only when listed in retry_on)."""


class _TimeoutError(StreamletError, TimeoutError):
    def __init__(
        self,
        message: str,
        *,
        timeout_seconds: float | None = None,
        node_name: str | None = None,
        retryable: bool | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        super().__init__(
            message, node_name=node_name, retryable=retryable, context=context
        )

    def _reduce_kwargs(self) -> dict[str, Any]:
        return {**super()._reduce_kwargs(), "timeout_seconds": self.timeout_seconds}


class NodeTimeoutError(_TimeoutError):
    """Single node attempt exceeded its configured timeout budget."""

    retryable: bool = True


class FlowTimeoutError(_TimeoutError):
    """Entire workflow execution exceeded its configured ``flow_timeout``."""


class RetryExhaustedError(StreamletError):
    """Node failed after exhausting all retry attempts or duration budget."""

    def __init__(
        self,
        message: str,
        *,
        attempts: int | None = None,
        last_exception: Exception | None = None,
        node_name: str | None = None,
        retryable: bool | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.attempts = attempts
        self.last_exception = last_exception
        super().__init__(
            message, node_name=node_name, retryable=retryable, context=context
        )
        if last_exception is not None and self.__cause__ is None:
            self.__cause__ = last_exception

    def _reduce_kwargs(self) -> dict[str, Any]:
        return {
            **super()._reduce_kwargs(),
            "attempts": self.attempts,
            "last_exception": self.last_exception,
        }


class SyncAwaitableError(StreamletError, TypeError):
    """Raised when a synchronous node returns an awaitable or coroutine."""
