"""Layer 2a: Structural EventSink protocol, 16 EventKinds, and FlowEvent envelope."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import (
    Annotated,
    Any,
    Final,
    Literal,
    Protocol,
    TypeAlias,
    runtime_checkable,
)

from streamlet import _helpers
from streamlet._helpers import EMPTY_MAPPING
from streamlet.exceptions import ErrorRecord, _safe_str

EventKind: TypeAlias = Literal[
    "flow.started",
    "flow.succeeded",
    "flow.failed",
    "flow.cancelled",
    "route.decided",
    "parallel.started",
    "parallel.finished",
    "each.started",
    "each.finished",
    "loop.step",
    "node.started",
    "node.retrying",
    "node.fallback",
    "node.succeeded",
    "node.failed",
    "node.cancelled",
]

_TERMINAL_FLOW_EVENTS: Final[frozenset[str]] = frozenset(
    {"flow.succeeded", "flow.failed", "flow.cancelled"}
)


def _to_json_value(value: Any, seen: frozenset[int] = frozenset()) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, ErrorRecord):
        return value.to_dict()
    obj_id = id(value)
    if obj_id in seen:
        return "<cyclic>"
    next_seen = seen | {obj_id}
    if isinstance(value, Mapping):
        return {str(k): _to_json_value(v, next_seen) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_json_value(item, next_seen) for item in value]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return _to_json_value(model_dump(mode="json"), next_seen)
        except Exception:
            return _safe_str(value)
    return _safe_str(value)


@dataclass(frozen=True, slots=True)
class FlowEvent:
    """Immutable lifecycle or control-flow event emitted during a workflow run."""

    kind: EventKind
    run_id: str
    flow_name: str
    timestamp: float
    node_path: str | None = None
    node_name: str | None = None
    attempt: int | None = None
    duration_ms: float | None = None
    detail: Mapping[str, Any] = EMPTY_MAPPING
    error: ErrorRecord | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "detail", _helpers.freeze_mapping(self.detail, recursive=False)
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this event into a pure JSON-compatible dictionary."""
        duration = (
            self.duration_ms
            if self.duration_ms is not None and math.isfinite(self.duration_ms)
            else None
        )
        return {
            "kind": self.kind,
            "run_id": self.run_id,
            "flow_name": self.flow_name,
            "timestamp": self.timestamp,
            "node_path": self.node_path,
            "node_name": self.node_name,
            "attempt": self.attempt,
            "duration_ms": duration,
            "detail": _to_json_value(self.detail),
            "error": self.error.to_dict() if self.error is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FlowEvent:
        """Reconstruct a :class:`FlowEvent` from a :meth:`to_dict` mapping."""
        if not isinstance(data, Mapping):
            raise TypeError(
                f"FlowEvent.from_dict() expects a Mapping, got {type(data).__name__}"
            )
        wire = _get_flow_event_wire_adapter().validate_python(data)
        error = ErrorRecord.from_dict(wire.error) if wire.error is not None else None
        return cls(
            kind=wire.kind,
            run_id=wire.run_id,
            flow_name=wire.flow_name,
            timestamp=float(wire.timestamp),
            node_path=wire.node_path,
            node_name=wire.node_name,
            attempt=wire.attempt,
            duration_ms=(
                float(wire.duration_ms) if wire.duration_ms is not None else None
            ),
            detail=_helpers.freeze_mapping(wire.detail, recursive=False),
            error=error,
        )


@runtime_checkable
class EventSink(Protocol):
    """Minimal 1-method structural protocol for consuming workflow events.

    Structural ``Protocol``: no base class inheritance is required. Implement
    any object providing ``async def emit(self, event: FlowEvent) -> None``
    and pass it to ``Runtime(events=...)``.
    """

    async def emit(self, event: FlowEvent) -> None:
        """Consume a single :class:`FlowEvent`."""


# --- Lazy Pydantic Wire Adapter ---


_FLOW_EVENT_ADAPTER: Any = None


def _get_flow_event_wire_adapter() -> Any:
    global _FLOW_EVENT_ADAPTER
    if _FLOW_EVENT_ADAPTER is None:
        from pydantic import (
            BaseModel,
            ConfigDict,
            Field,
            TypeAdapter,
            model_validator,
        )

        class _FlowEventWire(BaseModel):
            model_config = ConfigDict(strict=True)

            kind: EventKind
            run_id: str
            flow_name: str
            timestamp: float | int
            node_path: str | None = None
            node_name: str | None = None
            attempt: Annotated[int | None, Field(ge=1)] = None
            duration_ms: Annotated[float | int | None, Field(ge=0.0)] = None
            detail: dict[str, Any] = Field(default_factory=dict)
            error: dict[str, Any] | None = None

            @model_validator(mode="before")
            @classmethod
            def _coerce_mapping(cls, value: Any) -> Any:
                if isinstance(value, Mapping):
                    out = dict(value)
                    detail = out.get("detail")
                    if isinstance(detail, Mapping) and type(detail) is not dict:
                        out["detail"] = dict(detail)
                    error = out.get("error")
                    if isinstance(error, ErrorRecord):
                        out["error"] = error.to_dict()
                    elif isinstance(error, Mapping) and type(error) is not dict:
                        out["error"] = dict(error)
                    return out
                return value

        _FLOW_EVENT_ADAPTER = TypeAdapter(_FlowEventWire)
    return _FLOW_EVENT_ADAPTER


__all__ = ["EventKind", "EventSink", "FlowEvent"]
