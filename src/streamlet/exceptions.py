"""Layer 0: Framework exception hierarchy and serializable ErrorRecord snapshot."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any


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


class LoopExhaustedError(StreamletError):
    """Loop reached ``max_steps`` without ``until`` returning truthy."""

    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        max_steps: int,
        last_value: Any = None,
        node_path: str | None = None,
    ) -> None:
        self.max_steps = max_steps
        self.last_value = last_value
        super().__init__(message, node_path=node_path, retryable=False)

    def __reduce__(self) -> tuple[Any, ...]:
        msg = self.args[0] if self.args else ""
        return (
            _reconstruct_loop_exhausted_error,
            (msg, self.max_steps, self.last_value, self.node_path),
        )


def _reconstruct_loop_exhausted_error(
    message: str,
    max_steps: int,
    last_value: Any,
    node_path: str | None,
) -> LoopExhaustedError:
    return LoopExhaustedError(
        message,
        max_steps=max_steps,
        last_value=last_value,
        node_path=node_path,
    )


class RemoteNodeError(StreamletError):
    """Exception wrapping a remote :class:`ErrorRecord` without information loss."""

    def __init__(
        self,
        record: ErrorRecord,
        message: str | None = None,
        *,
        retryable: bool | None = None,
    ) -> None:
        if not isinstance(record, ErrorRecord):
            raise TypeError(
                f"RemoteNodeError expects an ErrorRecord, got {type(record).__name__}"
            )
        self.record = record
        resolved_retryable = (
            _infer_remote_retryable(record) if retryable is None else retryable
        )
        resolved_msg = (
            message
            if message is not None
            else (
                f"[{record.type_name}] {record.message}"
                if record.message
                else f"[{record.type_name}]"
            )
        )
        super().__init__(
            resolved_msg,
            node_name=record.node_name,
            node_path=record.node_path,
            retryable=resolved_retryable,
        )

    def __reduce__(self) -> tuple[Any, ...]:
        msg = self.args[0] if self.args else None
        return (
            _reconstruct_remote_node_error,
            (self.record, msg, self.retryable),
        )


def _reconstruct_remote_node_error(
    record: ErrorRecord,
    message: str | None,
    retryable: bool,
) -> RemoteNodeError:
    return RemoteNodeError(record, message, retryable=retryable)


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

    def to_exception(self) -> RemoteNodeError:
        """Convert this snapshot into a coordinator-ready :class:`RemoteNodeError`."""
        return RemoteNodeError(self)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this error record into a pure JSON-compatible dictionary."""
        return _error_record_to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ErrorRecord:
        """Reconstruct an :class:`ErrorRecord` from a :meth:`to_dict` mapping."""
        if not isinstance(data, Mapping):
            raise TypeError(
                f"ErrorRecord.from_dict() expects a Mapping, got {type(data).__name__}"
            )
        wire = _get_error_wire_adapter().validate_python(data)
        return _wire_to_error_record(cls, wire)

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


_ERROR_WIRE_ADAPTER: Any = None


def _get_error_wire_adapter() -> Any:
    global _ERROR_WIRE_ADAPTER
    if _ERROR_WIRE_ADAPTER is None:
        from pydantic import (
            BaseModel,
            ConfigDict,
            Field,
            TypeAdapter,
            model_validator,
        )

        class _ErrorRecordWire(BaseModel):
            model_config = ConfigDict(strict=True)

            type_name: str
            type_mro: list[str] | tuple[str, ...]
            message: str
            cause: _ErrorRecordWire | None = None
            node_name: str | None = None
            node_path: str | None = None
            sub_errors: list[_ErrorRecordWire] | tuple[_ErrorRecordWire, ...] = ()
            attempts: Annotated[int, Field(ge=1)] = 1

            @model_validator(mode="before")
            @classmethod
            def _coerce_mapping(cls, value: Any) -> Any:
                if isinstance(value, ErrorRecord):
                    return value.to_dict()
                if isinstance(value, Mapping) and type(value) is not dict:
                    return dict(value)
                return value

        _ErrorRecordWire.model_rebuild()
        _ERROR_WIRE_ADAPTER = TypeAdapter(_ErrorRecordWire)
    return _ERROR_WIRE_ADAPTER


def _wire_to_error_record(cls: type[ErrorRecord], wire: Any) -> ErrorRecord:
    return cls(
        type_name=wire.type_name,
        type_mro=tuple(wire.type_mro),
        message=wire.message,
        cause=(
            _wire_to_error_record(cls, wire.cause) if wire.cause is not None else None
        ),
        node_name=wire.node_name,
        node_path=wire.node_path,
        sub_errors=tuple(_wire_to_error_record(cls, sub) for sub in wire.sub_errors),
        attempts=wire.attempts,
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


def _record_contains_any(
    record: ErrorRecord, exc_types: tuple[type[BaseException], ...]
) -> bool:
    if record.matches(*exc_types):
        return True
    return any(_record_contains_any(sub, exc_types) for sub in record.sub_errors)


def _infer_remote_retryable(record: ErrorRecord) -> bool:
    if not record.matches(Exception):
        return False
    if _record_contains_any(
        record,
        (FlowDefinitionError, InputValidationError, RetryExhaustedError),
    ):
        return False
    if record.sub_errors:
        return all(_infer_remote_retryable(sub) for sub in record.sub_errors)
    if record.matches(NodeTimeoutError):
        return True
    return not record.matches(StreamletError)


def _error_record_from_exception(
    cls: type[ErrorRecord],
    exc: BaseException,
    *,
    seen: frozenset[int],
    default_origin: tuple[str | None, str] | None = None,
    attempts: int | None = None,
    include_exception: bool = True,
) -> ErrorRecord:
    if isinstance(exc, RemoteNodeError):
        rec = exc.record
        resolved_name = (
            rec.node_name
            if rec.node_name is not None
            else (default_origin[0] if default_origin is not None else None)
        )
        resolved_path = (
            rec.node_path
            if rec.node_path is not None
            else (default_origin[1] if default_origin is not None else None)
        )
        resolved_attempts = attempts if attempts is not None else rec.attempts
        return cls(
            type_name=rec.type_name,
            type_mro=rec.type_mro,
            message=rec.message,
            cause=rec.cause,
            node_name=resolved_name,
            node_path=resolved_path,
            sub_errors=rec.sub_errors,
            attempts=resolved_attempts,
            exception=exc if include_exception else None,
        )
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


def _error_record_to_dict(record: ErrorRecord) -> dict[str, Any]:
    return {
        "type_name": record.type_name,
        "type_mro": list(record.type_mro),
        "message": record.message,
        "cause": _error_record_to_dict(record.cause)
        if record.cause is not None
        else None,
        "node_name": record.node_name,
        "node_path": record.node_path,
        "sub_errors": [_error_record_to_dict(sub) for sub in record.sub_errors],
        "attempts": record.attempts,
    }


__all__ = [
    "ErrorRecord",
    "StreamletError",
    "FlowDefinitionError",
    "InputValidationError",
    "OutputValidationError",
    "RoutingError",
    "NodeTimeoutError",
    "RetryExhaustedError",
    "LoopExhaustedError",
    "RemoteNodeError",
]
