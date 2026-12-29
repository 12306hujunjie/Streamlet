"""Layer 0: Framework exception hierarchy and non-error control-flow signal."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class StreamletError(Exception):
    """Base exception for all Streamlet framework errors."""

    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        node_name: str | None = None,
        step_path: str | None = None,
        retryable: bool | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.node_name = node_name
        self.step_path = step_path
        if retryable is not None:
            self.retryable = retryable
        self.context: dict[str, Any] = dict(context) if context else {}
        super().__init__(message)


class FlowDefinitionError(StreamletError):
    """Static compilation, binding, scoping, configuration, or flow definition error."""


class InputValidationError(StreamletError):
    """Node input validation failure (never retried automatically)."""


class OutputValidationError(StreamletError):
    """Node output validation failure (retried only when listed in ``retry_on``)."""


class RoutingError(StreamletError):
    """Runtime route key matched no branch and no default branch was defined."""


class _TimeoutError(StreamletError, TimeoutError):
    def __init__(
        self,
        message: str,
        *,
        timeout_seconds: float | None = None,
        node_name: str | None = None,
        step_path: str | None = None,
        retryable: bool | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        super().__init__(
            message,
            node_name=node_name,
            step_path=step_path,
            retryable=retryable,
            context=context,
        )


class NodeTimeoutError(_TimeoutError):
    """Single node attempt exceeded its configured timeout budget."""

    retryable: bool = True


class FlowTimeoutError(_TimeoutError):
    """Entire workflow execution exceeded its configured ``flow_timeout``."""


class RetryExhaustedError(StreamletError):
    """Node failed after exhausting all retry attempts or total retry budget."""

    def __init__(
        self,
        message: str,
        *,
        attempts: int | None = None,
        last_exception: Exception | None = None,
        attempt_errors: tuple[str, ...] = (),
        node_name: str | None = None,
        step_path: str | None = None,
        retryable: bool | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.attempts = attempts
        self.last_exception = last_exception
        self.attempt_errors = tuple(attempt_errors)
        super().__init__(
            message,
            node_name=node_name,
            step_path=step_path,
            retryable=retryable,
            context=context,
        )
        if last_exception is not None and self.__cause__ is None:
            self.__cause__ = last_exception

    def __setstate__(self, state: Any) -> None:
        super().__setstate__(state)
        if not hasattr(self, "attempt_errors"):
            self.attempt_errors = ()
        if not hasattr(self, "step_path"):
            self.step_path = None
        if self.last_exception is not None and self.__cause__ is None:
            self.__cause__ = self.last_exception


class UnexpectedAwaitableError(StreamletError, TypeError):
    """Raised when a synchronous node returns an awaitable or coroutine."""


class FlowControlSignal(BaseException):
    """Non-error control signal (e.g. human approval suspend) bypassing catch/safe."""

    def __init__(
        self, message: str = "", *, step_path: str | None = None, payload: Any = None
    ) -> None:
        self.step_path = step_path
        self.payload = payload
        super().__init__(message)


__all__ = [
    "StreamletError",
    "FlowDefinitionError",
    "InputValidationError",
    "OutputValidationError",
    "RoutingError",
    "NodeTimeoutError",
    "FlowTimeoutError",
    "RetryExhaustedError",
    "UnexpectedAwaitableError",
    "FlowControlSignal",
]
