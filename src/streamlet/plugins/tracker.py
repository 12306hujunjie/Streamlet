"""Layer 6a: Opt-in per-node execution state tracker middleware."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Literal, TypeAlias, cast

import anyio

from streamlet import _helpers
from streamlet._context import NextCall, NodeCall, _track_attempts
from streamlet.exceptions import (
    ErrorRecord,
    FlowControlSignal,
    RetryExhaustedError,
    _error_record_from_exception,
)
from streamlet.storage.protocol import StateStore

NodeStatus: TypeAlias = Literal[
    "running", "succeeded", "failed", "suspended", "cancelled"
]

_VALID_NODE_STATUSES: Final[frozenset[str]] = frozenset(
    {"running", "succeeded", "failed", "suspended", "cancelled"}
)


@dataclass(frozen=True, slots=True)
class NodeState:
    """Immutable snapshot of a leaf node's execution status and outcome."""

    run_id: str
    node_path: str
    node_name: str
    status: NodeStatus
    attempt: int
    duration_ms: float | None = None
    output: Any = None
    error: ErrorRecord | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this node state into a pure JSON-compatible dictionary."""
        duration = (
            self.duration_ms
            if self.duration_ms is not None and math.isfinite(self.duration_ms)
            else None
        )
        return {
            "run_id": self.run_id,
            "node_path": self.node_path,
            "node_name": self.node_name,
            "status": self.status,
            "attempt": self.attempt,
            "duration_ms": duration,
            "output": _to_json_value(self.output, frozenset()),
            "error": self.error.to_dict() if self.error is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NodeState:
        """Reconstruct a :class:`NodeState` from a :meth:`to_dict` mapping."""
        return _node_state_from_dict(cls, data)


class RunTrackerMiddleware:
    """Opt-in :class:`~streamlet.plugins.Middleware` recording node lifecycle states.

    Not enabled in ``default_middlewares()``; mount explicitly via
    ``default_middlewares(before_retry=[tracker])`` or
    ``default_middlewares(per_attempt=[tracker])``. Never skips node execution.

    When constructed with ``store=None`` (the default), the middleware shares
    the active :class:`~streamlet.Runtime`'s injected :class:`StateStore`
    under the isolated ``trace:{run_id}`` namespace. States are written via
    :meth:`NodeState.to_dict` so JSON-backed remote stores work out of the box.
    """

    def __init__(
        self,
        store: StateStore | None = None,
        *,
        namespace_prefix: str = "trace",
        record_output: bool = True,
    ) -> None:
        if store is not None and not isinstance(store, StateStore):
            raise TypeError(
                f"store must implement StateStore, got {type(store).__name__}"
            )
        if not isinstance(namespace_prefix, str) or not namespace_prefix.strip():
            raise ValueError("namespace_prefix must be a non-empty string")
        self._store: StateStore | None = store
        self._bound_store: StateStore | None = None
        self._namespace_prefix = namespace_prefix
        self._record_output = _helpers.validate_bool("record_output", record_output)

    @property
    def store(self) -> StateStore | None:
        """Configured or last-bound :class:`~streamlet.storage.StateStore`."""
        return self._store if self._store is not None else self._bound_store

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Record ``running`` before execution and terminal status afterward."""
        target_store = self._resolve_call_store(call)
        namespace = self._namespace(call.run_id)
        key = call.node_path
        await target_store.set(
            namespace,
            key,
            NodeState(
                run_id=call.run_id,
                node_path=call.node_path,
                node_name=call.spec.name,
                status="running",
                attempt=call.attempt,
            ).to_dict(),
        )
        start_ns = time.perf_counter_ns()
        with _track_attempts(call.attempt) as attempt_box:
            try:
                result = await call_next(call)
            except FlowControlSignal:
                await target_store.set(
                    namespace,
                    key,
                    NodeState(
                        run_id=call.run_id,
                        node_path=call.node_path,
                        node_name=call.spec.name,
                        status="suspended",
                        attempt=attempt_box[0],
                        duration_ms=_elapsed_ms(start_ns),
                    ).to_dict(),
                )
                raise
            except anyio.get_cancelled_exc_class():
                await self._record_cancelled(
                    target_store, namespace, key, call, attempt_box[0], start_ns
                )
                raise
            except Exception as exc:
                attempts = (
                    exc.attempts
                    if isinstance(exc, RetryExhaustedError) and exc.attempts is not None
                    else attempt_box[0]
                )
                error_record = _error_record_from_exception(
                    ErrorRecord,
                    exc,
                    retryable=None,
                    seen=frozenset(),
                    default_origin=(call.spec.name, call.node_path),
                    attempts=attempts,
                    include_exception=False,
                )
                await target_store.set(
                    namespace,
                    key,
                    NodeState(
                        run_id=call.run_id,
                        node_path=call.node_path,
                        node_name=call.spec.name,
                        status="failed",
                        attempt=attempts,
                        duration_ms=_elapsed_ms(start_ns),
                        error=error_record,
                    ).to_dict(),
                )
                raise
        await target_store.set(
            namespace,
            key,
            NodeState(
                run_id=call.run_id,
                node_path=call.node_path,
                node_name=call.spec.name,
                status="succeeded",
                attempt=attempt_box[0],
                duration_ms=_elapsed_ms(start_ns),
                output=result if self._record_output else None,
            ).to_dict(),
        )
        return result

    async def get_run(
        self, run_id: str, *, store: StateStore | None = None
    ) -> Mapping[str, NodeState]:
        """Return a read-only mapping of ``node_path -> NodeState`` for ``run_id``."""
        target_store = self._resolve_query_store(store, action="get_run")
        raw = await target_store.list_items(self._namespace(run_id))
        parsed: dict[str, NodeState] = {}
        for key, value in raw.items():
            if isinstance(value, NodeState):
                parsed[key] = value
            elif isinstance(value, Mapping):
                try:
                    parsed[key] = NodeState.from_dict(value)
                except (KeyError, TypeError, ValueError):
                    continue
        return MappingProxyType(parsed)

    async def clear_run(self, run_id: str, *, store: StateStore | None = None) -> None:
        """Delete all tracked states for ``run_id``."""
        target_store = self._resolve_query_store(store, action="clear_run")
        await target_store.clear_namespace(self._namespace(run_id))

    def _namespace(self, run_id: str) -> str:
        return f"{self._namespace_prefix}:{run_id}"

    def _resolve_call_store(self, call: NodeCall) -> StateStore:
        if self._store is not None:
            return self._store
        if call.state is not None:
            store = call.state.store
            self._bound_store = store
            return store
        raise RuntimeError(
            "RunTrackerMiddleware has no StateStore: pass store= to "
            "RunTrackerMiddleware(...) or run via Runtime(store=...)"
        )

    def _resolve_query_store(
        self, store: StateStore | None, *, action: str
    ) -> StateStore:
        if store is not None:
            if not isinstance(store, StateStore):
                raise TypeError(
                    f"store must implement StateStore, got {type(store).__name__}"
                )
            return store
        if self._store is not None:
            return self._store
        if self._bound_store is not None:
            return self._bound_store
        raise RuntimeError(
            f"RunTrackerMiddleware.{action}() has no StateStore bound yet; "
            "run a flow first or pass store=... explicitly"
        )

    async def _record_cancelled(
        self,
        target_store: StateStore,
        namespace: str,
        key: str,
        call: NodeCall,
        attempt: int,
        start_ns: int,
    ) -> None:
        try:
            with anyio.CancelScope(shield=True):
                await target_store.set(
                    namespace,
                    key,
                    NodeState(
                        run_id=call.run_id,
                        node_path=call.node_path,
                        node_name=call.spec.name,
                        status="cancelled",
                        attempt=attempt,
                        duration_ms=_elapsed_ms(start_ns),
                    ).to_dict(),
                )
        except Exception:
            return


# --- Private JSON Conversion & Reconstruction Helpers ---


def _elapsed_ms(start_ns: int) -> float:
    return (time.perf_counter_ns() - start_ns) / 1_000_000.0


def _to_json_value(value: Any, seen: frozenset[int]) -> Any:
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
            return _helpers.safe_str(value)
    return _helpers.safe_str(value)


def _require_str(data: Mapping[str, Any], key: str) -> str:
    value = data[key]
    if not isinstance(value, str):
        raise TypeError(f"NodeState.{key} must be a str, got {type(value).__name__}")
    return value


def _node_state_from_dict(cls: type[NodeState], data: Mapping[str, Any]) -> NodeState:
    if not isinstance(data, Mapping):
        raise TypeError(
            f"NodeState.from_dict() expects a Mapping, got {type(data).__name__}"
        )
    run_id = _require_str(data, "run_id")
    node_path = _require_str(data, "node_path")
    node_name = _require_str(data, "node_name")
    raw_status = _require_str(data, "status")
    if raw_status not in _VALID_NODE_STATUSES:
        raise ValueError(f"Invalid NodeState.status: {raw_status!r}")
    attempt = _helpers.validate_positive_int("attempt", data["attempt"])
    raw_duration = data.get("duration_ms")
    duration_ms = (
        None
        if raw_duration is None
        else _helpers.validate_non_negative_finite("duration_ms", raw_duration)
    )
    raw_error = data.get("error")
    if raw_error is None:
        error: ErrorRecord | None = None
    elif isinstance(raw_error, ErrorRecord):
        error = raw_error
    elif isinstance(raw_error, Mapping):
        error = ErrorRecord.from_dict(raw_error)
    else:
        raise TypeError(
            "NodeState.error must be a Mapping, ErrorRecord, or None, "
            f"got {type(raw_error).__name__}"
        )
    return cls(
        run_id=run_id,
        node_path=node_path,
        node_name=node_name,
        status=cast(NodeStatus, raw_status),
        attempt=attempt,
        duration_ms=duration_ms,
        output=data.get("output"),
        error=error,
    )


__all__ = [
    "NodeState",
    "NodeStatus",
    "RunTrackerMiddleware",
]
