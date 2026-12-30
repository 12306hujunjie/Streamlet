"""Layer 4a: Immutable outcome and error snapshot records."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar, cast

from streamlet import _helpers
from streamlet.exceptions import StreamletError

_T_co = TypeVar("_T_co", covariant=True)
_U = TypeVar("_U")
_DefaultT = TypeVar("_DefaultT")


# --- Public Error & Result Snapshots ---


@dataclass(frozen=True, slots=True)
class ErrorRecord:
    """Immutable, serializable error snapshot shared across local and remote runs."""

    type_name: str
    type_mro: tuple[str, ...]
    message: str
    retryable: bool = False
    cause: ErrorRecord | None = None
    node_name: str | None = None
    step_path: str | None = None
    sub_errors: tuple[ErrorRecord, ...] = ()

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
    ) -> ErrorRecord:
        """Capture a live exception and its cause chain into an :class:`ErrorRecord`."""
        return _error_record_from_exception(
            cls, exc, retryable=retryable, seen=frozenset()
        )


@dataclass(frozen=True, slots=True)
class Result(Generic[_T_co]):
    """Immutable success-or-failure outcome produced by ``safe()``."""

    ok: bool
    value: _T_co | None = None
    error: ErrorRecord | None = None

    def __post_init__(self) -> None:
        _helpers.validate_bool("ok", self.ok)
        if self.error is not None and not isinstance(self.error, ErrorRecord):
            raise TypeError(
                "Result error must be ErrorRecord or None, "
                f"got {type(self.error).__name__}"
            )
        if self.ok and self.error is not None:
            raise ValueError("Successful Result cannot carry an error")
        if not self.ok and self.error is None:
            raise ValueError("Failed Result must carry an ErrorRecord")
        if not self.ok and self.value is not None:
            raise ValueError("Failed Result cannot carry a value")

    def unwrap(self) -> _T_co:
        """Return ``value`` on success or raise :class:`StreamletError` on failure."""
        if self.error is not None:
            msg = self.error.message
            detail = f"{self.error.type_name}: {msg}" if msg else self.error.type_name
            raise StreamletError(
                detail,
                node_name=self.error.node_name,
                step_path=self.error.step_path,
                retryable=self.error.retryable,
                context={"error": self.error},
            )
        return cast(_T_co, self.value)

    def unwrap_or(self, default: _DefaultT) -> _T_co | _DefaultT:
        """Return ``value`` on success or ``default`` on failure."""
        if not self.ok:
            return default
        return cast(_T_co, self.value)

    def unwrap_error(self) -> ErrorRecord:
        """Return ``error`` on failure or raise ``ValueError`` on success."""
        if self.error is None:
            raise ValueError("Cannot call unwrap_error() on a successful Result")
        return self.error

    @classmethod
    def success(cls, value: _U) -> Result[_U]:
        """Construct a successful :class:`Result`."""
        return Result(ok=True, value=value, error=None)

    @classmethod
    def failure(cls, error: ErrorRecord) -> Result[Any]:
        """Construct a failed :class:`Result`."""
        return Result(ok=False, value=None, error=error)


# --- Private Formatting and Conversion Helpers ---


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
        sub_exceptions = _helpers.exception_group_children(exc)
        if sub_exceptions is not None:
            cause = sub_exceptions[0]
    return cause if isinstance(cause, BaseException) else None


def _format_exception_message(exc: BaseException) -> str:
    base_msg = _helpers.safe_str(exc)
    if _helpers.exception_group_children(exc) is None:
        return base_msg
    leaves = _helpers.flatten_exception_group(exc)
    parts: list[str] = []
    for leaf in leaves:
        leaf_msg = _helpers.safe_str(leaf)
        parts.append(
            f"{type(leaf).__name__}: {leaf_msg}" if leaf_msg else type(leaf).__name__
        )
    summary = "; ".join(parts)
    return f"{base_msg} [{summary}]" if base_msg else f"[{summary}]"


def _error_record_from_exception(
    cls: type[ErrorRecord],
    exc: BaseException,
    *,
    retryable: bool | None,
    seen: frozenset[int],
    origin_lookup: Callable[[BaseException], tuple[str | None, str] | None]
    | None = None,
    default_origin: tuple[str | None, str] | None = None,
) -> ErrorRecord:
    exc_type = type(exc)
    mro = tuple(
        _full_exception_type_name(base)
        for base in exc_type.__mro__
        if issubclass(base, BaseException)
    )
    resolved_retryable = (
        _helpers.is_exception_retryable(exc) if retryable is None else retryable
    )
    next_seen = seen | {id(exc)}
    raw_cause = _extract_cause(exc)
    cause_record = (
        _error_record_from_exception(
            cls,
            raw_cause,
            retryable=None,
            seen=next_seen,
            origin_lookup=origin_lookup,
            default_origin=default_origin,
        )
        if raw_cause is not None and id(raw_cause) not in next_seen
        else None
    )
    origin = origin_lookup(exc) if origin_lookup is not None else None
    fallback = origin if origin is not None else default_origin
    raw_node_name = getattr(exc, "node_name", None)
    node_name = (
        raw_node_name
        if isinstance(raw_node_name, str)
        else (fallback[0] if fallback is not None else None)
    )
    raw_step_path = getattr(exc, "step_path", None)
    step_path = (
        raw_step_path
        if isinstance(raw_step_path, str)
        else (fallback[1] if fallback is not None else None)
    )
    if _helpers.exception_group_children(exc) is not None:
        sub_errors = tuple(
            _error_record_from_exception(
                cls,
                leaf,
                retryable=None,
                seen=next_seen,
                origin_lookup=origin_lookup,
                default_origin=default_origin,
            )
            for leaf in _helpers.flatten_exception_group(exc)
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
        step_path=step_path,
        sub_errors=sub_errors,
    )


__all__ = [
    "ErrorRecord",
    "Result",
]
