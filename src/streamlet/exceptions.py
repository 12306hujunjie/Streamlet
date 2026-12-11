"""Exception hierarchy for Streamlet v2."""

from __future__ import annotations

from typing import Any


class StreamletException(Exception):
    """Base exception for all Streamlet framework errors."""

    retryable: bool = False

    def __init__(
        self,
        message: str,
        node_name: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.node_name = node_name
        self.context: dict[str, Any] = kwargs
        super().__init__(message)


class WiringError(StreamletException):
    """Build-time or resolution-time dataflow wiring error."""

    retryable = False


class ValidationInputException(StreamletException):
    """Input validation failed before executing a node."""

    retryable = False

    def __init__(
        self,
        message: str,
        validation_error: Any = None,
        node_name: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.validation_error = validation_error
        super().__init__(message, node_name, **kwargs)


class ValidationOutputException(StreamletException):
    """Output validation failed after executing a node."""

    retryable = False

    def __init__(
        self,
        message: str,
        validation_error: Any = None,
        node_name: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.validation_error = validation_error
        super().__init__(message, node_name, **kwargs)


class UserBusinessException(StreamletException):
    """Base exception for user business errors with configurable retryability."""

    retryable = True

    def __init__(
        self,
        message: str,
        retryable: bool | None = None,
        node_name: str | None = None,
        **kwargs: Any,
    ) -> None:
        if retryable is not None:
            self.retryable = retryable
        super().__init__(message, node_name, **kwargs)


class NodeTimeoutException(StreamletException):
    """Node execution exceeded its configured timeout budget."""

    retryable = False

    def __init__(
        self,
        message: str,
        node_name: str | None = None,
        timeout_seconds: float | None = None,
        **kwargs: Any,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        super().__init__(message, node_name, **kwargs)


class NodeRetryExhaustedException(StreamletException):
    """Node still failed after exhausting all configured retries."""

    retryable = False

    def __init__(
        self,
        message: str,
        node_name: str | None = None,
        retry_count: int | None = None,
        last_exception: Exception | None = None,
        **kwargs: Any,
    ) -> None:
        self.retry_count = retry_count
        self.last_exception = last_exception
        super().__init__(message, node_name, **kwargs)


class MaxStepsExceededException(StreamletException):
    """Graph execution exceeded configured max_steps or back-edge max_jumps."""

    retryable = False

    def __init__(
        self,
        message: str,
        node_name: str | None = None,
        steps: int | None = None,
        max_steps: int | None = None,
        **kwargs: Any,
    ) -> None:
        self.steps = steps
        self.max_steps = max_steps
        super().__init__(message, node_name, **kwargs)


class NodeExecutionException(StreamletException):
    """Temporary v1 compatibility shim dropped in v2 DSL switch."""

    def __init__(
        self,
        message: str,
        node_name: str | None = None,
        original_exception: Exception | None = None,
        **kwargs: Any,
    ) -> None:
        self.original_exception = original_exception
        super().__init__(message, node_name, **kwargs)


class LoopControlException(StreamletException):
    """Temporary v1 compatibility shim dropped in v2 DSL switch."""
