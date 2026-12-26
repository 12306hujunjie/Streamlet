"""Core lifecycle enums, sentinels, error records, results, and signal DTOs.

This L1 submodule depends exclusively on the Python standard library and
:mod:`streamlet.exceptions`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Final, Generic, TypeAlias, TypeVar, cast

from streamlet.exceptions import PauseToken, StreamletError

__all__ = [
    "UNSET",
    "ErrorRecord",
    "FlowStatus",
    "NodeStatus",
    "Result",
    "SignalPaused",
    "SignalRequest",
    "SignalResult",
    "SignalValue",
    "UnsetType",
]

_T_co = TypeVar("_T_co", covariant=True)
_U = TypeVar("_U")


def _exc_qualified_name(exc_type: type[BaseException]) -> str:
    """Return the fully qualified class name for an exception type."""
    return f"{exc_type.__module__}.{exc_type.__qualname__}"


def _exc_match_candidates(exc_type: type[BaseException]) -> tuple[str, ...]:
    """Return canonical names matched against ``ErrorRecord.type_name``/``type_mro``."""
    qualified = _exc_qualified_name(exc_type)
    if exc_type.__module__ == "builtins":
        return (qualified, exc_type.__qualname__)
    return (qualified,)


class FlowStatus(str, Enum):
    """Lifecycle states of a workflow run."""

    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class NodeStatus(str, Enum):
    """Lifecycle states of an individual node or wait step."""

    QUEUED = "queued"
    RUNNING = "running"
    RETRYING = "retrying"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"
    PAUSED = "paused"


class UnsetType(Enum):
    """Singleton sentinel enum representing an omitted value."""

    UNSET = "UNSET"

    def __repr__(self) -> str:
        return "UNSET"


UNSET: Final[UnsetType] = UnsetType.UNSET


@dataclass(frozen=True, slots=True)
class ErrorRecord:
    """Immutable, serializable error representation shared across boundaries.

    Used uniformly for ``Catch`` error injection, :class:`Result` failures,
    persisted :class:`RunRecord` / :class:`StepRecord` failures, and retry/event
    notifications across local and distributed backends.

    Attributes:
        type_name: Fully qualified name of the raised exception class.
        type_mro: Tuple of fully qualified exception base class names in MRO order.
        message: Stringified exception message.
        retryable: Whether the error is eligible for retry by default.
        cause: Optional chained causal :class:`ErrorRecord`.
    """

    type_name: str
    type_mro: tuple[str, ...]
    message: str
    retryable: bool = False
    cause: ErrorRecord | None = None

    def matches(self, *exc_types: type[BaseException]) -> bool:
        """Return ``True`` if this record matches any of ``exc_types``.

        Matches against both ``type_name`` and ``type_mro`` so subclass and
        superclass checks behave identically across local and remote runs.

        Args:
            *exc_types: Exception classes to match against.

        Returns:
            ``True`` when at least one class in ``exc_types`` matches this
            error's recorded class or MRO; otherwise ``False``.
        """
        if not exc_types:
            return False
        recorded = frozenset((self.type_name, *self.type_mro))
        return any(
            candidate in recorded
            for exc_type in exc_types
            for candidate in _exc_match_candidates(exc_type)
        )

    @classmethod
    def from_exception(
        cls,
        exc: BaseException,
        *,
        retryable: bool | None = None,
    ) -> ErrorRecord:
        """Construct an immutable :class:`ErrorRecord` from a live exception.

        Args:
            exc: Raised exception instance.
            retryable: Explicit override for retryability. When omitted, reads
                ``exc.retryable`` if present, otherwise defaults to ``True`` for
                ``Exception`` instances and ``False`` for non-``Exception``
                ``BaseException`` subclasses.

        Returns:
            A frozen :class:`ErrorRecord` capturing the MRO and cause chain.
        """
        return cls._from_exception(exc, retryable=retryable, seen=frozenset())

    @classmethod
    def _from_exception(
        cls,
        exc: BaseException,
        *,
        retryable: bool | None,
        seen: frozenset[int],
    ) -> ErrorRecord:
        exc_type = type(exc)
        mro = tuple(
            _exc_qualified_name(base)
            for base in exc_type.__mro__
            if issubclass(base, BaseException)
        )
        if retryable is None:
            attr = getattr(exc, "retryable", None)
            resolved_retryable = (
                bool(attr) if attr is not None else isinstance(exc, Exception)
            )
        else:
            resolved_retryable = retryable

        next_seen = seen | {id(exc)}
        raw_cause = (
            exc.__cause__
            if exc.__cause__ is not None
            else (None if exc.__suppress_context__ else exc.__context__)
        )
        cause_record = (
            cls._from_exception(raw_cause, retryable=None, seen=next_seen)
            if raw_cause is not None and id(raw_cause) not in next_seen
            else None
        )
        return cls(
            type_name=_exc_qualified_name(exc_type),
            type_mro=mro,
            message=str(exc),
            retryable=resolved_retryable,
            cause=cause_record,
        )


@dataclass(frozen=True, slots=True)
class Result(Generic[_T_co]):
    """Immutable success-or-failure outcome produced by ``safe()`` nodes.

    Attributes:
        ok: ``True`` when the wrapped expression succeeded.
        value: Output value when ``ok`` is ``True``; ``None`` on failure.
        error: :class:`ErrorRecord` when ``ok`` is ``False``; ``None`` on success.
    """

    ok: bool
    value: _T_co | None = None
    error: ErrorRecord | None = None

    def __post_init__(self) -> None:
        if self.ok and self.error is not None:
            raise ValueError("Successful Result cannot carry an error")
        if not self.ok and self.error is None:
            raise ValueError("Failed Result must carry an ErrorRecord")
        if not self.ok and self.value is not None:
            raise ValueError("Failed Result cannot carry a value")

    def unwrap(self) -> _T_co:
        """Return the contained value on success or raise :class:`StreamletError`.

        Returns:
            The contained ``value`` when ``ok`` is ``True``.

        Raises:
            StreamletError: When ``ok`` is ``False``, preserving ``retryable``.
        """
        if self.error is not None:
            detail = (
                f"{self.error.type_name}: {self.error.message}"
                if self.error.message
                else self.error.type_name
            )
            raise StreamletError(detail, retryable=self.error.retryable)
        return cast(_T_co, self.value)

    @classmethod
    def success(cls, value: _U) -> Result[_U]:
        """Construct a successful :class:`Result` wrapping ``value``."""
        return Result(ok=True, value=value, error=None)

    @classmethod
    def failure(cls, error: ErrorRecord) -> Result[Any]:
        """Construct a failed :class:`Result` wrapping ``error``."""
        return Result(ok=False, value=None, error=error)


@dataclass(frozen=True, slots=True)
class SignalRequest:
    """Parameters passed to :meth:`ExecutionBackend.wait_signal`.

    Attributes:
        run_id: Active workflow run identifier.
        step_path: Canonical escaped step path of the ``Wait`` node.
        key: Logical signal key declared by the ``Wait`` node.
        schema: Optional schema type used by the backend to validate signals.
        timeout_s: Optional relative timeout declared by the ``Wait`` node.
        deadline_ns: Optional absolute timeout deadline in nanoseconds.
        signal: Supplied signal payload on resume, or :data:`UNSET` when absent.
    """

    run_id: str
    step_path: str
    key: str
    schema: Any = None
    timeout_s: float | None = None
    deadline_ns: int | None = None
    signal: Any = UNSET


@dataclass(frozen=True, slots=True)
class SignalValue:
    """Validated signal payload returned by :meth:`ExecutionBackend.wait_signal`."""

    value: Any


@dataclass(frozen=True, slots=True)
class SignalPaused:
    """Non-destructive pause result returned by :meth:`ExecutionBackend.wait_signal`."""

    token: PauseToken


SignalResult: TypeAlias = SignalValue | SignalPaused
