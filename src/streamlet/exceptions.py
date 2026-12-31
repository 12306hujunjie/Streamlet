"""Streamlet exception hierarchy and the JSON-friendly ErrorRecord snapshot."""

from __future__ import annotations

from dataclasses import field
from typing import Annotated, Any, Final, cast

from pydantic import ConfigDict, Field, TypeAdapter
from pydantic.dataclasses import dataclass as pydantic_dataclass


class StreamletError(Exception):
    """Base exception for all Streamlet framework errors."""

    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        node_name: str | None = None,
        node_path: str | None = None,
        retryable: bool | None = None,
    ) -> None:
        self.node_name = node_name
        self.node_path = node_path
        if retryable is not None:
            self.retryable = retryable
        super().__init__(message)


class FlowDefinitionError(StreamletError):
    """Workflow definition, wiring, or configuration error (never retried)."""


class InputValidationError(StreamletError):
    """Node input validation failure (never retried)."""


class OutputValidationError(StreamletError):
    """Node output validation failure (retried only when listed in ``retry_on``)."""


class RoutingError(StreamletError):
    """A route key matched no branch and no default branch was defined."""


class NodeTimeoutError(StreamletError, TimeoutError):
    """A single node attempt exceeded ``@node(timeout=...)`` (retryable)."""

    retryable: bool = True

    def __init__(
        self,
        message: str,
        *,
        timeout: float | None = None,
        node_name: str | None = None,
        node_path: str | None = None,
    ) -> None:
        self.timeout = timeout
        super().__init__(message, node_name=node_name, node_path=node_path)


class RetryExhaustedError(StreamletError):
    """A node failed after exhausting ``max_attempts`` or ``max_total``."""

    def __init__(
        self,
        message: str,
        *,
        attempts: int = 1,
        last_exception: Exception | None = None,
        attempt_errors: tuple[str, ...] = (),
        node_name: str | None = None,
        node_path: str | None = None,
    ) -> None:
        self.attempts = attempts
        self.last_exception = last_exception
        self.attempt_errors = attempt_errors
        super().__init__(message, node_name=node_name, node_path=node_path)


class LoopExhaustedError(StreamletError):
    """``loop(on_exhausted="raise")`` reached ``max_steps`` without ``until``."""

    def __init__(
        self,
        message: str,
        *,
        max_steps: int = 0,
        last_value: Any = None,
        node_path: str | None = None,
    ) -> None:
        self.max_steps = max_steps
        self.last_value = last_value
        super().__init__(message, node_path=node_path)


@pydantic_dataclass(
    frozen=True, slots=True, config=ConfigDict(arbitrary_types_allowed=True)
)
class ErrorRecord:
    """Immutable error snapshot passed to fallbacks, ``ctx.last_error`` and events.

    ``exception`` keeps the live exception in-process and is excluded from
    ``to_dict()`` / ``TypeAdapter(...).dump_python(mode="json")``.
    """

    type_name: str
    message: str
    node_name: str | None = None
    node_path: str | None = None
    attempts: int = 1
    exception: Annotated[BaseException | None, Field(exclude=True)] = field(
        default=None, repr=False, compare=False
    )

    @classmethod
    def from_exception(
        cls,
        exc: BaseException,
        *,
        attempts: int | None = None,
        node_name: str | None = None,
        node_path: str | None = None,
    ) -> ErrorRecord:
        """Capture ``exc`` (valid string node attribution on the exception wins)."""
        exc_type = type(exc)
        raw_attempts: object = (
            exc.attempts
            if attempts is None and isinstance(exc, RetryExhaustedError)
            else attempts
        )
        resolved_attempts = (
            raw_attempts
            if isinstance(raw_attempts, int) and not isinstance(raw_attempts, bool)
            else 1
        )
        return cls(
            type_name=f"{exc_type.__module__}.{exc_type.__qualname__}",
            message=_safe_str(exc),
            node_name=_opt_str(getattr(exc, "node_name", None)) or _opt_str(node_name),
            node_path=_opt_str(getattr(exc, "node_path", None)) or _opt_str(node_path),
            attempts=resolved_attempts,
            exception=exc,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dict (``exception`` is never serialized)."""
        return cast(dict[str, Any], _ERROR_ADAPTER.dump_python(self, mode="json"))


_ERROR_ADAPTER: Final = TypeAdapter(ErrorRecord)


def _opt_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _safe_str(obj: object) -> str:
    try:
        return str(obj)
    except Exception as exc:
        return f"<{type(obj).__name__}: __str__ raised {type(exc).__name__}>"


__all__ = [
    "ErrorRecord",
    "FlowDefinitionError",
    "InputValidationError",
    "LoopExhaustedError",
    "NodeTimeoutError",
    "OutputValidationError",
    "RetryExhaustedError",
    "RoutingError",
    "StreamletError",
]
