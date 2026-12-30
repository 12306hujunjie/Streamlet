"""Layer 8b (internal): Built-in timeout, retry, and logging middlewares."""

from __future__ import annotations

from collections.abc import Sequence

from streamlet import _helpers, plugins
from streamlet._middlewares.logging import LoggingMiddleware as LoggingMiddleware
from streamlet._middlewares.retry import RetryMiddleware as RetryMiddleware
from streamlet._middlewares.timeout import TimeoutMiddleware as TimeoutMiddleware
from streamlet.validation import PydanticValidationMiddleware


def default_middlewares(
    before_retry: Sequence[plugins.Middleware] = (),
    per_attempt: Sequence[plugins.Middleware] = (),
    *,
    validate: bool = True,
) -> tuple[plugins.Middleware, ...]:
    """Build the default explicit layered middleware stack in outer-to-inner order.

    Default order:
    ``(*before_retry, RetryMiddleware(), *per_attempt,
    [PydanticValidationMiddleware()], TimeoutMiddleware())``.
    """
    stack: list[plugins.Middleware] = [*before_retry, RetryMiddleware(), *per_attempt]
    if _helpers.validate_bool("validate", validate):
        stack.append(PydanticValidationMiddleware())
    stack.append(TimeoutMiddleware())
    return tuple(stack)


def _toggle_validation_middleware(
    current: tuple[plugins.Middleware, ...], validate: bool
) -> tuple[plugins.Middleware, ...]:
    """Return ``current`` with :class:`PydanticValidationMiddleware` toggled."""
    if not _helpers.validate_bool("validate", validate):
        return tuple(
            mw for mw in current if not isinstance(mw, PydanticValidationMiddleware)
        )
    if any(isinstance(mw, PydanticValidationMiddleware) for mw in current):
        return current
    items = list(current)
    timeout_indices = [
        idx for idx, mw in enumerate(items) if isinstance(mw, TimeoutMiddleware)
    ]
    if timeout_indices:
        items.insert(timeout_indices[0], PydanticValidationMiddleware())
        return tuple(items)
    items.append(PydanticValidationMiddleware())
    return tuple(items)
