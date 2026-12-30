"""Layer 0: Framework exception hierarchy and serializable ErrorRecord snapshot."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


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
    """Workflow definition, wiring, or configuration error."""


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
        timeout: float | None = None,
        node_name: str | None = None,
        node_path: str | None = None,
        retryable: bool | None = None,
    ) -> None:
        self.timeout = timeout
        super().__init__(
            message,
            node_name=node_name,
            node_path=node_path,
            retryable=retryable,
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
    ) -> None:
        self.attempts = attempts
        self.last_exception = last_exception
        self.attempt_errors = tuple(attempt_errors)
        super().__init__(
            message,
            node_name=node_name,
            node_path=node_path,
            retryable=retryable,
        )
        if last_exception is not None and self.__cause__ is None:
            self.__cause__ = last_exception


@dataclass(frozen=True, slots=True)
class ErrorRecord:
    """Immutable, serializable error snapshot shared across fallbacks and plugins."""

    type_name: str
    type_mro: tuple[str, ...]
    message: str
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
        attempts: int | None = None,
    ) -> ErrorRecord:
        """Capture a live exception and its cause chain into an :class:`ErrorRecord`."""
        return _error_record_from_exception(
            cls,
            exc,
            seen=frozenset(),
            attempts=attempts,
            include_exception=True,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this error record into a pure JSON-compatible dictionary."""
        return _error_record_to_dict(self, frozenset())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ErrorRecord:
        """Reconstruct an :class:`ErrorRecord` from a :meth:`to_dict` mapping."""
        return _error_record_from_dict(cls, data)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            ErrorRecord,
            (
                self.type_name,
                self.type_mro,
                self.message,
                self.cause,
                self.node_name,
                self.node_path,
                self.sub_errors,
                self.attempts,
            ),
        )


# --- Private Exception Analysis & Snapshot Helpers ---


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
    parts = [
        f"{type(leaf).__name__}: {msg}"
        if (msg := _safe_str(leaf))
        else type(leaf).__name__
        for leaf in _flatten_exception_group(exc)
    ]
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
    next_seen = seen | {id(exc)}
    raw_cause = _extract_cause(exc)
    cause_record = (
        _error_record_from_exception(
            cls,
            raw_cause,
            seen=next_seen,
            default_origin=default_origin,
            include_exception=include_exception,
        )
        if raw_cause is not None and id(raw_cause) not in next_seen
        else None
    )
    raw_name = getattr(exc, "node_name", None)
    raw_path = getattr(exc, "node_path", None)
    node_name = (
        raw_name
        if isinstance(raw_name, str)
        else (default_origin[0] if default_origin is not None else None)
    )
    node_path = (
        raw_path
        if isinstance(raw_path, str)
        else (default_origin[1] if default_origin is not None else None)
    )
    sub_errors = (
        tuple(
            _error_record_from_exception(
                cls,
                leaf,
                seen=next_seen,
                default_origin=default_origin,
                include_exception=include_exception,
            )
            for leaf in _flatten_exception_group(exc)
            if id(leaf) not in next_seen
        )
        if _exception_group_children(exc) is not None
        else ()
    )
    return cls(
        type_name=_full_exception_type_name(exc_type),
        type_mro=mro,
        message=_format_exception_message(exc),
        cause=cause_record,
        node_name=node_name,
        node_path=node_path,
        sub_errors=sub_errors,
        attempts=_resolve_attempts(exc, attempts),
        exception=exc if include_exception else None,
    )


def _error_record_to_dict(record: ErrorRecord, seen: frozenset[int]) -> dict[str, Any]:
    next_seen = seen | {id(record)}
    return {
        "type_name": record.type_name,
        "type_mro": list(record.type_mro),
        "message": record.message,
        "cause": (
            _error_record_to_dict(record.cause, next_seen)
            if record.cause is not None and id(record.cause) not in next_seen
            else None
        ),
        "node_name": record.node_name,
        "node_path": record.node_path,
        "sub_errors": [
            _error_record_to_dict(sub, next_seen)
            for sub in record.sub_errors
            if id(sub) not in next_seen
        ],
        "attempts": record.attempts,
    }


def _parse_nested(
    cls: type[ErrorRecord], raw: Any, *, field_name: str, seen: frozenset[int]
) -> ErrorRecord:
    if isinstance(raw, cls):
        return raw
    if isinstance(raw, Mapping):
        return _error_record_from_dict(cls, raw, seen)
    raise TypeError(
        f"ErrorRecord.{field_name} must be a Mapping or ErrorRecord, "
        f"got {type(raw).__name__}"
    )


def _error_record_from_dict(
    cls: type[ErrorRecord],
    data: Mapping[str, Any],
    seen: frozenset[int] = frozenset(),
) -> ErrorRecord:
    if not isinstance(data, Mapping):
        raise TypeError(
            f"ErrorRecord.from_dict() expects a Mapping, got {type(data).__name__}"
        )
    data_id = id(data)
    if data_id in seen:
        raise ValueError("Cyclic ErrorRecord mapping")
    next_seen = seen | {data_id}
    type_name = data["type_name"]
    message = data["message"]
    if not isinstance(type_name, str) or not isinstance(message, str):
        raise TypeError("ErrorRecord.type_name and message must be str")
    raw_mro = data["type_mro"]
    if not isinstance(raw_mro, (list, tuple)) or any(
        not isinstance(item, str) for item in raw_mro
    ):
        raise TypeError("ErrorRecord.type_mro must be a list or tuple of str")
    node_name = data.get("node_name")
    node_path = data.get("node_path")
    if (node_name is not None and not isinstance(node_name, str)) or (
        node_path is not None and not isinstance(node_path, str)
    ):
        raise TypeError("ErrorRecord.node_name and node_path must be str or None")
    raw_cause = data.get("cause")
    cause = (
        None
        if raw_cause is None
        else _parse_nested(cls, raw_cause, field_name="cause", seen=next_seen)
    )
    raw_subs = data.get("sub_errors", ())
    if not isinstance(raw_subs, (list, tuple)):
        raise TypeError(
            f"ErrorRecord.sub_errors must be a list or tuple, "
            f"got {type(raw_subs).__name__}"
        )
    sub_errors = tuple(
        _parse_nested(cls, item, field_name="sub_errors", seen=next_seen)
        for item in raw_subs
    )
    attempts = data.get("attempts", 1)
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValueError(f"ErrorRecord.attempts must be an int >= 1, got {attempts!r}")
    return cls(
        type_name=type_name,
        type_mro=tuple(raw_mro),
        message=message,
        cause=cause,
        node_name=node_name,
        node_path=node_path,
        sub_errors=sub_errors,
        attempts=attempts,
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
]
