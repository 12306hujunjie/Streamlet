"""Exception hierarchy for Streamlet v2."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

__all__ = [
    "MaxStepsError",
    "NodeTimeoutError",
    "NodeValidationError",
    "RetryExhaustedError",
    "StreamletError",
    "WiringError",
]


def _reconstruct_streamlet_error(
    cls: type[StreamletError],
    message: str,
    node_name: str | None,
    context: dict[str, Any],
) -> StreamletError:
    return cls(message, node_name=node_name, context=context)


def _reconstruct_validation_error(
    cls: type[NodeValidationError],
    message: str,
    phase: Literal["input", "output"],
    validation_error: Any,
    node_name: str | None,
    context: dict[str, Any],
) -> NodeValidationError:
    return cls(
        message,
        phase=phase,
        validation_error=validation_error,
        node_name=node_name,
        context=context,
    )


def _reconstruct_timeout_error(
    cls: type[NodeTimeoutError],
    message: str,
    node_name: str | None,
    timeout_seconds: float | None,
    context: dict[str, Any],
) -> NodeTimeoutError:
    return cls(
        message,
        node_name=node_name,
        timeout_seconds=timeout_seconds,
        context=context,
    )


def _reconstruct_retry_exhausted_error(
    cls: type[RetryExhaustedError],
    message: str,
    node_name: str | None,
    attempts: int | None,
    last_exception: Exception | None,
    context: dict[str, Any],
) -> RetryExhaustedError:
    return cls(
        message,
        node_name=node_name,
        attempts=attempts,
        last_exception=last_exception,
        context=context,
    )


def _reconstruct_max_steps_error(
    cls: type[MaxStepsError],
    message: str,
    node_name: str | None,
    steps: int | None,
    max_steps: int | None,
    context: dict[str, Any],
) -> MaxStepsError:
    return cls(
        message,
        node_name=node_name,
        steps=steps,
        max_steps=max_steps,
        context=context,
    )


class StreamletError(Exception):
    """Base exception for all Streamlet framework errors.

    Attributes:
        retryable: Whether retries should attempt recovery by default.
        node_name: Optional logical name of the node associated with the error.
        context: Shallow copy of structured diagnostic metadata.
    """

    retryable: bool = False

    def __init__(
        self,
        message: str,
        node_name: str | None = None,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.node_name = node_name
        self.context: dict[str, Any] = dict(context) if context else {}
        super().__init__(message)

    def _message(self) -> str:
        return str(self.args[0]) if self.args else ""

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _reconstruct_streamlet_error,
            (type(self), self._message(), self.node_name, self.context),
        )


class WiringError(StreamletError):
    """Build-time or routing-time dataflow wiring error."""


class NodeValidationError(StreamletError):
    """Pydantic input or output validation failure on a node boundary.

    Attributes:
        phase: Validation boundary that failed (``"input"`` or ``"output"``).
        validation_error: Original validation error instance, when available.
    """

    def __init__(
        self,
        message: str,
        *,
        phase: Literal["input", "output"] = "input",
        validation_error: Any = None,
        node_name: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        if phase not in ("input", "output"):
            raise ValueError(f"phase must be 'input' or 'output', got {phase!r}")
        self.phase: Literal["input", "output"] = phase
        self.validation_error = validation_error
        super().__init__(message, node_name=node_name, context=context)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _reconstruct_validation_error,
            (
                type(self),
                self._message(),
                self.phase,
                self.validation_error,
                self.node_name,
                self.context,
            ),
        )


class NodeTimeoutError(StreamletError, TimeoutError):
    """Node execution exceeded its configured timeout budget.

    Subclasses both :class:`StreamletError` and built-in :class:`TimeoutError`
    so callers may catch either base type.

    Attributes:
        timeout_seconds: Configured timeout budget in seconds, if known.
    """

    def __init__(
        self,
        message: str,
        node_name: str | None = None,
        timeout_seconds: float | None = None,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        super().__init__(message, node_name=node_name, context=context)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _reconstruct_timeout_error,
            (
                type(self),
                self._message(),
                self.node_name,
                self.timeout_seconds,
                self.context,
            ),
        )


class RetryExhaustedError(StreamletError):
    """Node still failed after exhausting all configured retry attempts.

    Attributes:
        attempts: Total number of attempts performed.
        last_exception: Final exception raised on the last attempt, if any.
    """

    def __init__(
        self,
        message: str,
        node_name: str | None = None,
        attempts: int | None = None,
        last_exception: Exception | None = None,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.attempts = attempts
        self.last_exception = last_exception
        super().__init__(message, node_name=node_name, context=context)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _reconstruct_retry_exhausted_error,
            (
                type(self),
                self._message(),
                self.node_name,
                self.attempts,
                self.last_exception,
                self.context,
            ),
        )


class MaxStepsError(StreamletError):
    """Loop or dynamic subflow execution exceeded its configured step limit.

    Attributes:
        steps: Step count observed when the limit was exceeded.
        max_steps: Configured maximum allowed steps.
    """

    def __init__(
        self,
        message: str,
        node_name: str | None = None,
        steps: int | None = None,
        max_steps: int | None = None,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.steps = steps
        self.max_steps = max_steps
        super().__init__(message, node_name=node_name, context=context)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _reconstruct_max_steps_error,
            (
                type(self),
                self._message(),
                self.node_name,
                self.steps,
                self.max_steps,
                self.context,
            ),
        )
