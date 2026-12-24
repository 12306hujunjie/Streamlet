"""Retry policy configuration and Tenacity 9 adapter helpers."""

from __future__ import annotations

import math
import types
from dataclasses import dataclass
from typing import Any

from tenacity import (
    RetryCallState,
    retry_base,
    retry_if_exception,
    wait_combine,
    wait_exponential,
    wait_fixed,
    wait_none,
    wait_random,
)
from tenacity.wait import wait_base

__all__ = [
    "RetryPolicy",
    "validate_non_negative_finite",
    "validate_positive_finite",
    "validate_positive_int",
]


def validate_positive_int(name: str, value: Any) -> int:
    """Validate that ``value`` is a strict integer >= 1 (rejecting ``bool``).

    Args:
        name: Parameter name used in error messages.
        value: Candidate value to validate.

    Returns:
        The validated integer.

    Raises:
        TypeError: If ``value`` is a ``bool`` or not an ``int``.
        ValueError: If ``value`` is less than 1.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _to_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite, got {value!r}") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def validate_non_negative_finite(name: str, value: Any) -> float:
    """Validate that ``value`` is a finite real number >= 0 (rejecting ``bool``).

    Args:
        name: Parameter name used in error messages.
        value: Candidate value to validate.

    Returns:
        The validated finite float.

    Raises:
        TypeError: If ``value`` is a ``bool`` or not an ``int``/``float``.
        ValueError: If ``value`` is NaN, infinite, or negative.
    """
    result = _to_finite_float(name, value)
    if result < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return result


def validate_positive_finite(name: str, value: Any) -> float:
    """Validate that ``value`` is a finite real number > 0 (rejecting ``bool``).

    Args:
        name: Parameter name used in error messages.
        value: Candidate value to validate.

    Returns:
        The validated positive finite float.

    Raises:
        TypeError: If ``value`` is a ``bool`` or not an ``int``/``float``.
        ValueError: If ``value`` is NaN, infinite, or <= 0.
    """
    result = _to_finite_float(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return result


def _validate_backoff(value: Any) -> float:
    result = validate_positive_finite("backoff", value)
    if result < 1.0:
        raise ValueError(f"backoff must be >= 1.0, got {value!r}")
    return result


def _validate_exception_types(exception_types: Any) -> None:
    if not isinstance(exception_types, tuple):
        raise TypeError(
            "retry_on must be a tuple of Exception subclasses, "
            f"got {type(exception_types).__name__}"
        )
    if not exception_types:
        raise ValueError("retry_on must be a non-empty tuple of Exception subclasses")
    invalid_types = [
        exc_type
        for exc_type in exception_types
        if isinstance(exc_type, (bool, types.GenericAlias))
        or not isinstance(exc_type, type)
        or not issubclass(exc_type, Exception)
    ]
    if invalid_types:
        raise TypeError(
            f"retry_on must contain only Exception subclasses, got {invalid_types!r}"
        )


class _CappedWait(wait_base):
    """Wrap a Tenacity wait strategy and clamp its output to ``cap`` seconds."""

    def __init__(self, inner: wait_base, cap: float) -> None:
        self._inner = inner
        self._cap = cap

    def __call__(self, retry_state: RetryCallState) -> float:
        return min(float(self._inner(retry_state)), self._cap)


@dataclass(frozen=True)
class RetryPolicy:
    """Immutable retry policy backed by Tenacity 9.

    Attributes:
        max_attempts: Total number of execution attempts (must be >= 1).
        initial_delay: Base backoff multiplier in seconds (>= 0, finite).
        backoff: Exponential backoff base (>= 1.0, finite).
        max_delay: Upper bound on computed wait time in seconds (>= 0, finite).
        jitter: Maximum uniform random jitter added in seconds (>= 0, finite).
        retry_on: Non-empty tuple of ``Exception`` subclasses eligible for retry.
    """

    max_attempts: int = 3
    initial_delay: float = 0.5
    backoff: float = 2.0
    max_delay: float = 60.0
    jitter: float = 0.0
    retry_on: tuple[type[Exception], ...] = (Exception,)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "max_attempts",
            validate_positive_int("max_attempts", self.max_attempts),
        )
        object.__setattr__(
            self,
            "initial_delay",
            validate_non_negative_finite("initial_delay", self.initial_delay),
        )
        object.__setattr__(self, "backoff", _validate_backoff(self.backoff))
        object.__setattr__(
            self,
            "max_delay",
            validate_non_negative_finite("max_delay", self.max_delay),
        )
        object.__setattr__(
            self, "jitter", validate_non_negative_finite("jitter", self.jitter)
        )
        _validate_exception_types(self.retry_on)

    def should_retry(self, exc: BaseException) -> bool:
        """Return whether ``exc`` is eligible for another retry attempt.

        Non-``Exception`` ``BaseException`` instances (such as
        ``asyncio.CancelledError``) and exceptions with ``retryable is False``
        are never retried.

        Args:
            exc: Raised exception captured by Tenacity.

        Returns:
            ``True`` when another attempt should be scheduled.
        """
        if not isinstance(exc, Exception):
            return False
        if getattr(exc, "retryable", None) is False:
            return False
        return isinstance(exc, self.retry_on)

    def build_wait(self) -> wait_base:
        """Build a capped Tenacity wait strategy matching this policy.

        Short-circuits ``max_delay == 0.0`` and ``initial_delay == 0.0`` to avoid
        Tenacity 9.2.1's ``wait_exponential(multiplier=0.0)`` overflow quirk at
        large attempt numbers, and avoids deprecated ``wait_exponential_jitter``.

        Returns:
            A Tenacity ``wait_base`` strategy strictly bounded by ``max_delay``.
        """
        if self.max_delay == 0.0:
            return wait_none()
        if self.initial_delay == 0.0:
            if self.jitter > 0.0:
                return _CappedWait(wait_random(0, self.jitter), self.max_delay)
            return wait_none()
        if self.backoff == 1.0:
            base: wait_base = wait_fixed(min(self.initial_delay, self.max_delay))
        else:
            base = wait_exponential(
                multiplier=self.initial_delay,
                exp_base=self.backoff,
                max=self.max_delay,
            )
        if self.jitter > 0.0:
            return _CappedWait(
                wait_combine(base, wait_random(0, self.jitter)),
                self.max_delay,
            )
        return base

    def build_retry(self) -> retry_base:
        """Build a Tenacity retry predicate enforcing ``BaseException`` safety.

        Returns:
            A Tenacity ``retry_base`` predicate delegating to :meth:`should_retry`.
        """
        return retry_if_exception(self.should_retry)
