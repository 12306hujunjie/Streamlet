"""Framework exception hierarchy and pause token for Streamlet v3.

This L0 base module depends exclusively on the Python standard library and has
zero internal imports. All 12 framework exceptions derive from
:class:`StreamletError`, default to ``retryable=False``, and share a unified
``__reduce__`` implementation for lossless pickling across process boundaries.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

__all__ = [
    "AmbiguousSignalError",
    "FlowPausedSignal",
    "FlowTimeoutError",
    "InputValidationError",
    "NodeTimeoutError",
    "OutputValidationError",
    "PauseToken",
    "ReplayDeterminismError",
    "RetryExhaustedError",
    "RunAlreadyExistsError",
    "StreamletError",
    "WaitTimeoutError",
    "WiringError",
]

_ErrorT = TypeVar("_ErrorT", bound="StreamletError")


@dataclass(frozen=True, slots=True)
class PauseToken:
    """Immutable token identifying a paused wait point in a workflow run.

    Attributes:
        step_path: Canonical escaped step path of the paused wait node.
        key: Logical signal key declared by the wait node.
        schema_name: Optional display or qualified name of the expected schema.
        created_at_ns: Creation timestamp in nanoseconds from the backend clock.
        deadline_ns: Optional absolute timeout deadline in nanoseconds.
    """

    step_path: str
    key: str
    schema_name: str | None = None
    created_at_ns: int = 0
    deadline_ns: int | None = None

    def __reduce__(
        self,
    ) -> tuple[
        type[PauseToken],
        tuple[str, str, str | None, int, int | None],
    ]:
        return (
            type(self),
            (
                self.step_path,
                self.key,
                self.schema_name,
                self.created_at_ns,
                self.deadline_ns,
            ),
        )


def _reconstruct_error(
    cls: type[StreamletError],
    args: tuple[Any, ...],
    state: dict[str, Any],
) -> StreamletError:
    """Reconstruct a pickled :class:`StreamletError` preserving custom state."""
    exc = cls.__new__(cls)
    BaseException.__init__(exc, *args)
    exc.__dict__.update(state)
    return exc


class StreamletError(Exception):
    """Base class for all Streamlet framework exceptions.

    Attributes:
        retryable: Whether retry policies may retry this error by default.
            Defaults to ``False`` for all framework exceptions.
    """

    retryable: bool = False

    def __new__(cls: type[_ErrorT], *args: Any, **kwargs: Any) -> _ErrorT:
        """Allocate without forwarding custom kwargs to base ``OSError.__new__``."""
        return super().__new__(cls)

    def __init__(
        self,
        message: str = "",
        *,
        retryable: bool | None = None,
    ) -> None:
        BaseException.__init__(self, message)
        self.retryable = type(self).retryable if retryable is None else retryable

    def __reduce__(
        self,
    ) -> tuple[
        Callable[
            [type[StreamletError], tuple[Any, ...], dict[str, Any]],
            StreamletError,
        ],
        tuple[type[StreamletError], tuple[Any, ...], dict[str, Any]],
    ]:
        return (_reconstruct_error, (type(self), self.args, dict(self.__dict__)))


class WiringError(StreamletError):
    """Raised when static topology, binding, portability, or capability checks fail."""


class InputValidationError(StreamletError):
    """Raised when node input arguments fail schema validation."""


class OutputValidationError(StreamletError):
    """Raised when a node return value fails output schema validation."""


class NodeTimeoutError(StreamletError, TimeoutError):
    """Raised when a single node attempt exceeds its configured timeout."""


class WaitTimeoutError(StreamletError, TimeoutError):
    """Raised when a ``wait`` point exceeds its configured deadline."""


class FlowTimeoutError(StreamletError, TimeoutError):
    """Raised when an entire workflow run exceeds its ``flow_timeout`` deadline."""


class RetryExhaustedError(StreamletError):
    """Raised when a node exhausts its retry attempts or retry duration budget."""


class ReplayDeterminismError(StreamletError):
    """Raised when persisted execution history diverges from workflow topology."""


class RunAlreadyExistsError(StreamletError):
    """Raised when starting a new execution with an already-persisted ``run_id``."""


class AmbiguousSignalError(StreamletError):
    """Raised when a logical signal key matches multiple paused wait points."""


class FlowPausedSignal(StreamletError):
    """Raised at the top level when a workflow run pauses at pending wait points.

    Attributes:
        run_id: Identifier of the paused workflow run.
        tokens: Immutable tuple of pending :class:`PauseToken` instances.
    """

    def __init__(
        self,
        run_id: str,
        tokens: Sequence[PauseToken],
        message: str | None = None,
        *,
        retryable: bool | None = None,
    ) -> None:
        self.run_id = run_id
        self.tokens: tuple[PauseToken, ...] = tuple(tokens)
        if message is None:
            keys = ", ".join(token.key for token in self.tokens)
            message = f"Flow run {run_id!r} paused waiting for: [{keys}]"
        super().__init__(message, retryable=retryable)
