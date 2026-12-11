"""Retry configuration and retryability policy."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


def _validate_exception_types(exception_types: tuple[type[Exception], ...]) -> None:
    if not isinstance(exception_types, tuple):
        raise TypeError(
            "exception_types must be a tuple of Exception subclasses, "
            f"got {type(exception_types).__name__}"
        )
    invalid_types = [
        exc_type
        for exc_type in exception_types
        if not isinstance(exc_type, type) or not issubclass(exc_type, Exception)
    ]
    if invalid_types:
        raise TypeError(
            "exception_types must contain only Exception subclasses, "
            f"got {invalid_types!r}"
        )


def _validate_retry_count(retry_count: int) -> None:
    if isinstance(retry_count, bool) or not isinstance(retry_count, int):
        raise TypeError(f"retry_count must be an int, got {type(retry_count).__name__}")
    if retry_count < 1:
        raise ValueError(f"retry_count must be >= 1, got {retry_count}")


def _validate_non_negative_number(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")


@dataclass(frozen=True)
class RetryConfig:
    """Immutable retry policy configuration."""

    retry_count: int = 3
    retry_delay: float = 1.0
    exception_types: tuple[type[Exception], ...] = (Exception,)
    backoff_factor: float = 1.0
    max_delay: float = 60.0

    def __post_init__(self) -> None:
        _validate_retry_count(self.retry_count)
        _validate_non_negative_number("retry_delay", self.retry_delay)
        _validate_non_negative_number("backoff_factor", self.backoff_factor)
        _validate_non_negative_number("max_delay", self.max_delay)
        _validate_exception_types(self.exception_types)

    def should_retry(self, exception: Exception) -> bool:
        """Return whether an exception should trigger another retry attempt."""
        retryable = getattr(exception, "retryable", None)
        if retryable is not None:
            return bool(retryable)
        return isinstance(exception, self.exception_types)

    def get_delay(self, attempt: int) -> float:
        """Compute backoff delay in seconds for the given zero-based attempt."""
        delay = float(self.retry_delay) * (float(self.backoff_factor) ** attempt)
        return min(delay, float(self.max_delay))


def get_func_name(func: Any, fallback_name: str | None = None) -> str:
    """Resolve a human-readable callable name."""
    if hasattr(func, "__name__"):
        return str(func.__name__)
    if hasattr(func, "func") and hasattr(func.func, "__name__"):
        return str(func.func.__name__)
    if hasattr(func, "name"):
        return str(func.name)
    if fallback_name:
        return fallback_name
    return "unknown_function"


def retry_decorator(
    config: RetryConfig,
    node_name: str | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Temporary v1 compatibility shim dropped in v2 DSL switch."""
    del config, node_name

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        return func

    return decorator
