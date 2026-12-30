"""Layer 0: Framework exception hierarchy, ErrorRecord snapshot, and control signal."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final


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
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.node_name = node_name
        self.node_path = node_path
        if retryable is not None:
            self.retryable = retryable
        self.context: dict[str, Any] = dict(context) if context else {}
        super().__init__(message)


class FlowDefinitionError(StreamletError):
    """Static compilation, configuration, or workflow definition error."""


class InputValidationError(StreamletError):
    """Node input validation failure (never retried automatically)."""


class OutputValidationError(StreamletError):
    """Node output validation failure (retried only when listed in ``retry_on``)."""


class RoutingError(StreamletError):
    """Runtime route key matched no branch and no default branch was defined."""


class NodeTimeoutError(StreamletError, TimeoutError):
    """Single node attempt exceeded its configured timeout budget."""

    retryable: bool = True

    def __init__(
        self,
        message: str,
        *,
        timeout_seconds: float | None = None,
        node_name: str | None = None,
        node_path: str | None = None,
        retryable: bool | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        super().__init__(
            message,
            node_name=node_name,
            node_path=node_path,
            retryable=retryable,
            context=context,
        )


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
        node_path: str | None = None,
        retryable: bool | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.attempts = attempts
        self.last_exception = last_exception
        self.attempt_errors = tuple(attempt_errors)
        super().__init__(
            message,
            node_name=node_name,
            node_path=node_path,
            retryable=retryable,
            context=context,
        )
        if last_exception is not None and self.__cause__ is None:
            self.__cause__ = last_exception

    def __setstate__(self, state: Any) -> None:
        super().__setstate__(state)
        if not hasattr(self, "attempt_errors"):
            self.attempt_errors = ()
        if not hasattr(self, "node_path"):
            self.node_path = None
        if self.last_exception is not None and self.__cause__ is None:
            self.__cause__ = self.last_exception


class UnexpectedAwaitableError(StreamletError, TypeError):
    """Raised when a synchronous node returns an awaitable or coroutine."""


class FlowControlSignal(BaseException):
    """Non-error control signal (e.g. human approval suspend) bypassing fallback."""

    def __init__(
        self, message: str = "", *, node_path: str | None = None, payload: Any = None
    ) -> None:
        self.node_path = node_path
        self.payload = payload
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class ErrorRecord:
    """Immutable, serializable error snapshot shared across fallbacks and plugins."""

    type_name: str
    type_mro: tuple[str, ...]
    message: str
    retryable: bool = False
    cause: ErrorRecord | None = None
    node_name: str | None = None
    node_path: str | None = None
    sub_errors: tuple[ErrorRecord, ...] = ()
    attempts: int = 1
    exception: BaseException | None = field(
        default=None, repr=False, compare=False, hash=False
    )

    def matches(self, *exc_types: type[BaseException]) -> bool:
        """Return ``True`` if this error's class, MRO, or all ``sub_errors`` match."""
        for exc_type in exc_types:
            if not (isinstance(exc_type, type) and issubclass(exc_type, BaseException)):
                raise TypeError(
                    "ErrorRecord.matches() expects BaseException subclasses, "
                    f"got {exc_type!r}"
                )
        if not exc_types:
            return False
        recorded = frozenset((self.type_name, *self.type_mro))
        if any(
            candidate in recorded
            for exc_type in exc_types
            for candidate in _exception_match_candidates(exc_type)
        ):
            return True
        return bool(self.sub_errors) and all(
            sub.matches(*exc_types) for sub in self.sub_errors
        )

    @classmethod
    def from_exception(
        cls,
        exc: BaseException,
        *,
        retryable: bool | None = None,
        attempts: int | None = None,
    ) -> ErrorRecord:
        """Capture a live exception and its cause chain into an :class:`ErrorRecord`."""
        return _error_record_from_exception(
            cls,
            exc,
            retryable=retryable,
            seen=frozenset(),
            attempts=attempts,
            include_exception=True,
        )

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            ErrorRecord,
            (
                self.type_name,
                self.type_mro,
                self.message,
                self.retryable,
                self.cause,
                self.node_name,
                self.node_path,
                self.sub_errors,
                self.attempts,
            ),
        )


# --- Private Exception Analysis & Snapshot Helpers ---


_NEVER_RETRYABLE_ERRORS: Final[tuple[type[BaseException], ...]] = (
    FlowDefinitionError,
    InputValidationError,
    RetryExhaustedError,
    UnexpectedAwaitableError,
)


def _safe_str(obj: Any) -> str:
    try:
        return str(obj)
    except Exception as exc:
        return f"<{type(obj).__name__}: __str__ raised {type(exc).__name__}>"


def _exception_group_children(
    exc: BaseException,
) -> tuple[BaseException, ...] | None:
    sub = getattr(exc, "exceptions", None)
    if (
        isinstance(sub, tuple)
        and sub
        and all(isinstance(item, BaseException) for item in sub)
    ):
        return sub
    return None


def _flatten_exception_group(exc: BaseException) -> list[BaseException]:
    flattened: list[BaseException] = []
    seen: set[int] = set()

    def _walk(current: BaseException) -> None:
        current_id = id(current)
        if current_id in seen:
            return
        seen.add(current_id)
        sub_exceptions = _exception_group_children(current)
        if sub_exceptions is not None:
            for sub in sub_exceptions:
                _walk(sub)
            return
        flattened.append(current)

    _walk(exc)
    return flattened


def _is_explicitly_opted_in(
    exc: StreamletError, retry_on: tuple[type[Exception], ...]
) -> bool:
    return any(
        exc_type is not StreamletError
        and issubclass(exc_type, StreamletError)
        and isinstance(exc, exc_type)
        for exc_type in retry_on
    )


def _is_exception_non_retryable(
    exc: BaseException, retry_on: tuple[type[Exception], ...]
) -> bool:
    if not isinstance(exc, Exception) or isinstance(exc, _NEVER_RETRYABLE_ERRORS):
        return True
    if isinstance(exc, StreamletError) and not exc.retryable:
        return not _is_explicitly_opted_in(exc, retry_on)
    return getattr(exc, "retryable", None) is False


def _contains_non_retryable_exception(
    exc: BaseException,
    retry_on: tuple[type[Exception], ...],
    seen: set[int] | None = None,
) -> bool:
    visited = set() if seen is None else seen
    exc_id = id(exc)
    if exc_id in visited:
        return False
    visited.add(exc_id)
    if _is_exception_non_retryable(exc, retry_on):
        return True
    sub_exceptions = _exception_group_children(exc)
    if sub_exceptions is None:
        return False
    return any(
        _contains_non_retryable_exception(sub, retry_on, visited)
        for sub in sub_exceptions
    )


def _is_exception_retryable(
    exc: BaseException,
    *,
    retry_on: tuple[type[Exception], ...] = (Exception,),
) -> bool:
    return not _contains_non_retryable_exception(exc, retry_on)


def _full_exception_type_name(exc_type: type[BaseException]) -> str:
    return f"{exc_type.__module__}.{exc_type.__qualname__}"


def _exception_match_candidates(exc_type: type[BaseException]) -> tuple[str, ...]:
    qualified = _full_exception_type_name(exc_type)
    if exc_type.__module__ == "builtins":
        return (qualified, exc_type.__qualname__)
    return (qualified,)


def _extract_cause(exc: BaseException) -> BaseException | None:
    cause = exc.__cause__
    if cause is None:
        cause = getattr(exc, "last_exception", None)
    if cause is None and not exc.__suppress_context__:
        cause = exc.__context__
    if cause is None:
        sub_exceptions = _exception_group_children(exc)
        if sub_exceptions is not None:
            cause = sub_exceptions[0]
    return cause if isinstance(cause, BaseException) else None


def _format_exception_message(exc: BaseException) -> str:
    base_msg = _safe_str(exc)
    if _exception_group_children(exc) is None:
        return base_msg
    leaves = _flatten_exception_group(exc)
    parts: list[str] = []
    for leaf in leaves:
        leaf_msg = _safe_str(leaf)
        parts.append(
            f"{type(leaf).__name__}: {leaf_msg}" if leaf_msg else type(leaf).__name__
        )
    summary = "; ".join(parts)
    return f"{base_msg} [{summary}]" if base_msg else f"[{summary}]"


def _resolve_attempts(exc: BaseException, attempts: int | None) -> int:
    if attempts is not None:
        return attempts
    if isinstance(exc, RetryExhaustedError) and exc.attempts is not None:
        return exc.attempts
    return 1


def _error_record_from_exception(
    cls: type[ErrorRecord],
    exc: BaseException,
    *,
    retryable: bool | None,
    seen: frozenset[int],
    default_origin: tuple[str | None, str] | None = None,
    attempts: int | None = None,
    include_exception: bool = True,
) -> ErrorRecord:
    exc_type = type(exc)
    mro = tuple(
        _full_exception_type_name(base)
        for base in exc_type.__mro__
        if issubclass(base, BaseException)
    )
    resolved_retryable = (
        _is_exception_retryable(exc) if retryable is None else retryable
    )
    next_seen = seen | {id(exc)}
    raw_cause = _extract_cause(exc)
    cause_record = (
        _error_record_from_exception(
            cls,
            raw_cause,
            retryable=None,
            seen=next_seen,
            default_origin=default_origin,
            attempts=None,
            include_exception=include_exception,
        )
        if raw_cause is not None and id(raw_cause) not in next_seen
        else None
    )
    raw_node_name = getattr(exc, "node_name", None)
    node_name = (
        raw_node_name
        if isinstance(raw_node_name, str)
        else (default_origin[0] if default_origin is not None else None)
    )
    raw_node_path = getattr(exc, "node_path", None)
    node_path = (
        raw_node_path
        if isinstance(raw_node_path, str)
        else (default_origin[1] if default_origin is not None else None)
    )
    if _exception_group_children(exc) is not None:
        sub_errors = tuple(
            _error_record_from_exception(
                cls,
                leaf,
                retryable=None,
                seen=next_seen,
                default_origin=default_origin,
                attempts=None,
                include_exception=include_exception,
            )
            for leaf in _flatten_exception_group(exc)
            if id(leaf) not in next_seen
        )
    else:
        sub_errors = ()
    return cls(
        type_name=_full_exception_type_name(exc_type),
        type_mro=mro,
        message=_format_exception_message(exc),
        retryable=resolved_retryable,
        cause=cause_record,
        node_name=node_name,
        node_path=node_path,
        sub_errors=sub_errors,
        attempts=_resolve_attempts(exc, attempts),
        exception=exc if include_exception else None,
    )


__all__ = [
    "ErrorRecord",
    "StreamletError",
    "FlowDefinitionError",
    "InputValidationError",
    "OutputValidationError",
    "RoutingError",
    "NodeTimeoutError",
    "RetryExhaustedError",
    "UnexpectedAwaitableError",
    "FlowControlSignal",
]
