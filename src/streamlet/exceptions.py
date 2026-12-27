"""Exception and control-flow signal hierarchy for Streamlet v3."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = [
    "FlowControlSignal",
    "FlowTimeoutError",
    "InputValidationError",
    "NodeTimeoutError",
    "OutputValidationError",
    "RetryExhaustedError",
    "RoutingError",
    "StreamletError",
    "SyncAwaitableError",
    "WiringError",
]


def _collect_slots(cls: type[BaseException]) -> tuple[str, ...]:
    names: list[str] = []
    seen: set[str] = set()
    for base in cls.__mro__:
        raw_slots = base.__dict__.get("__slots__", ())
        slot_iter = (raw_slots,) if isinstance(raw_slots, str) else raw_slots
        stripped = base.__name__.lstrip("_")
        for slot in slot_iter:
            if slot in ("__dict__", "__weakref__"):
                continue
            attr_name = (
                f"_{stripped}{slot}"
                if stripped and slot.startswith("__") and not slot.endswith("__")
                else slot
            )
            if attr_name not in seen:
                seen.add(attr_name)
                names.append(attr_name)
    return tuple(names)


def _extract_error_state(
    exc: BaseException,
) -> tuple[dict[str, Any], dict[str, Any]]:
    dict_state = dict(getattr(exc, "__dict__", ()))
    slot_state = {
        slot: getattr(exc, slot)
        for slot in _collect_slots(type(exc))
        if hasattr(exc, slot)
    }
    return dict_state, slot_state


def _allocate_exception(
    cls: type[BaseException], args: tuple[Any, ...]
) -> BaseException:
    for base in cls.__mro__:
        if base.__module__ == "builtins" and issubclass(base, BaseException):
            inst: BaseException = base.__new__(cls)
            BaseException.__init__(inst, *args)
            return inst
    inst = BaseException.__new__(cls)
    BaseException.__init__(inst, *args)
    return inst


def _restore_error_state(inst: BaseException, state: Any) -> None:
    if isinstance(state, dict):
        dict_state: Mapping[str, Any] = state
        slot_state: Mapping[str, Any] = {}
    elif isinstance(state, tuple) and len(state) == 2:
        raw_dict, raw_slot = state
        dict_state = raw_dict or {}
        slot_state = raw_slot or {}
    else:
        raise TypeError(f"Unsupported exception state: {type(state).__name__}")
    if dict_state:
        inst.__dict__.update(dict_state)
    for slot, value in slot_state.items():
        setattr(inst, slot, value)
    if (
        isinstance(inst, RetryExhaustedError)
        and inst.last_exception is not None
        and inst.__cause__ is None
    ):
        inst.__cause__ = inst.last_exception


class FlowControlSignal(BaseException):
    """Non-error control-flow signal (e.g. HITL suspend) bypassing Catch/Safe/Retry."""

    def __init__(
        self, message: str = "", *, step_path: str | None = None, payload: Any = None
    ) -> None:
        self.step_path = step_path
        self.payload = payload
        super().__init__(message)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _allocate_exception,
            (type(self), self.args),
            _extract_error_state(self),
        )

    def __setstate__(self, state: Any) -> None:
        _restore_error_state(self, state)


class StreamletError(Exception):
    """Base exception for all Streamlet framework errors."""

    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        node_name: str | None = None,
        retryable: bool | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.node_name = node_name
        if retryable is not None:
            self.retryable = retryable
        self.context: dict[str, Any] = dict(context) if context else {}
        super().__init__(message)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _allocate_exception,
            (type(self), self.args),
            _extract_error_state(self),
        )

    def __setstate__(self, state: Any) -> None:
        _restore_error_state(self, state)


class WiringError(StreamletError):
    """Static compilation, binding, scoping, configuration, or wiring error."""


class RoutingError(StreamletError):
    """Runtime route key matched no branch and no default branch was defined."""

    def __init__(
        self,
        message: str,
        *,
        step_path: str | None = None,
        node_name: str | None = None,
        retryable: bool | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.step_path = step_path
        super().__init__(
            message, node_name=node_name, retryable=retryable, context=context
        )


class InputValidationError(StreamletError):
    """Node input validation failure (hard non-retryable)."""


class OutputValidationError(StreamletError):
    """Node output validation failure (retryable only when listed in retry_on)."""


class _TimeoutError(StreamletError, TimeoutError):
    def __init__(
        self,
        message: str,
        *,
        timeout_seconds: float | None = None,
        node_name: str | None = None,
        retryable: bool | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        super().__init__(
            message, node_name=node_name, retryable=retryable, context=context
        )


class NodeTimeoutError(_TimeoutError):
    """Single node attempt exceeded its configured timeout budget."""

    retryable: bool = True


class FlowTimeoutError(_TimeoutError):
    """Entire workflow execution exceeded its configured ``flow_timeout``."""


class RetryExhaustedError(StreamletError):
    """Node failed after exhausting all retry attempts or duration budget."""

    def __init__(
        self,
        message: str,
        *,
        attempts: int | None = None,
        last_exception: Exception | None = None,
        node_name: str | None = None,
        retryable: bool | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.attempts = attempts
        self.last_exception = last_exception
        super().__init__(
            message, node_name=node_name, retryable=retryable, context=context
        )
        if last_exception is not None and self.__cause__ is None:
            self.__cause__ = last_exception


class SyncAwaitableError(StreamletError, TypeError):
    """Raised when a synchronous node returns an awaitable or coroutine."""
