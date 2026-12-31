"""Layer 2b: StateStore-backed RunTracker projecting Flow/Node/Control snapshots."""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Any, Final, Literal, TypeAlias

from streamlet import _helpers
from streamlet._helpers import EMPTY_MAPPING
from streamlet.events.protocol import EventSink, FlowEvent, _to_json_value
from streamlet.exceptions import ErrorRecord
from streamlet.storage.protocol import StateStore, _NamespacePinnable

RunStatus: TypeAlias = Literal["running", "succeeded", "failed", "cancelled"]
NodeStatus: TypeAlias = Literal["running", "succeeded", "failed", "cancelled"]
_ControlKind: TypeAlias = Literal[
    "route.decided",
    "parallel.started",
    "parallel.finished",
    "each.started",
    "each.finished",
    "loop.step",
]

_FLOW_KEY: Final[str] = "$flow"
_CONTROL_PREFIX: Final[str] = "$control:"
_MAX_TRACKED_EXECUTIONS: Final[int] = 10_000

_FLOW_KIND_TO_STATUS: Final[dict[str, RunStatus]] = {
    "flow.started": "running",
    "flow.succeeded": "succeeded",
    "flow.failed": "failed",
    "flow.cancelled": "cancelled",
}

_NODE_TERMINAL_STATUS: Final[dict[str, NodeStatus]] = {
    "node.succeeded": "succeeded",
    "node.failed": "failed",
    "node.cancelled": "cancelled",
}

_CONTROL_KINDS: Final[dict[str, _ControlKind]] = {
    "route.decided": "route.decided",
    "parallel.started": "parallel.started",
    "parallel.finished": "parallel.finished",
    "each.started": "each.started",
    "each.finished": "each.finished",
    "loop.step": "loop.step",
}


@dataclass(frozen=True, slots=True)
class NodeState:
    """Serializable execution snapshot of a single leaf node within a run."""

    run_id: str
    node_path: str
    node_name: str
    status: NodeStatus
    attempt: int = 1
    started_at: float | None = None
    finished_at: float | None = None
    duration_ms: float | None = None
    fallback_used: bool = False
    cached: bool = False
    output: Any = None
    error: ErrorRecord | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this node state into a JSON-compatible dictionary."""
        return {
            "run_id": self.run_id,
            "node_path": self.node_path,
            "node_name": self.node_name,
            "status": self.status,
            "attempt": self.attempt,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "fallback_used": self.fallback_used,
            "cached": self.cached,
            "output": _to_json_value(self.output),
            "error": self.error.to_dict() if self.error is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NodeState:
        """Reconstruct a :class:`NodeState` from a :meth:`to_dict` mapping."""
        if not isinstance(data, Mapping):
            raise TypeError(
                f"NodeState.from_dict() expects a Mapping, got {type(data).__name__}"
            )
        wire = _get_node_state_adapter().validate_python(data)
        error = ErrorRecord.from_dict(wire.error) if wire.error is not None else None
        return cls(
            run_id=wire.run_id,
            node_path=wire.node_path,
            node_name=wire.node_name,
            status=wire.status,
            attempt=wire.attempt,
            started_at=float(wire.started_at) if wire.started_at is not None else None,
            finished_at=(
                float(wire.finished_at) if wire.finished_at is not None else None
            ),
            duration_ms=(
                float(wire.duration_ms) if wire.duration_ms is not None else None
            ),
            fallback_used=wire.fallback_used,
            cached=wire.cached,
            output=wire.output,
            error=error,
        )


@dataclass(frozen=True, slots=True)
class ControlState:
    """Serializable latest state of a control-flow node (route/parallel/each/loop)."""

    kind: _ControlKind
    node_path: str
    timestamp: float
    detail: Mapping[str, Any] = EMPTY_MAPPING

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "detail", _helpers.freeze_mapping(self.detail, recursive=False)
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this control-flow state into a JSON-compatible dictionary."""
        return {
            "kind": self.kind,
            "node_path": self.node_path,
            "timestamp": self.timestamp,
            "detail": _to_json_value(self.detail),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ControlState:
        """Reconstruct a :class:`ControlState` from a :meth:`to_dict` mapping."""
        if not isinstance(data, Mapping):
            raise TypeError(
                f"ControlState.from_dict() expects a Mapping, got {type(data).__name__}"
            )
        wire = _get_control_state_adapter().validate_python(data)
        return cls(
            kind=wire.kind,
            node_path=wire.node_path,
            timestamp=float(wire.timestamp),
            detail=_helpers.freeze_mapping(wire.detail, recursive=False),
        )


@dataclass(frozen=True, slots=True)
class RunSnapshot:
    """Full run-level progress snapshot covering Flow, Nodes, and Controls."""

    run_id: str
    flow_name: str
    status: RunStatus
    started_at: float | None = None
    finished_at: float | None = None
    duration_ms: float | None = None
    output: Any = None
    error: ErrorRecord | None = None
    nodes: Mapping[str, NodeState] = EMPTY_MAPPING
    controls: Mapping[str, ControlState] = EMPTY_MAPPING

    def to_dict(self) -> dict[str, Any]:
        """Serialize this run snapshot into a JSON-compatible dictionary."""
        return {
            "run_id": self.run_id,
            "flow_name": self.flow_name,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "output": _to_json_value(self.output),
            "error": self.error.to_dict() if self.error is not None else None,
            "nodes": {key: state.to_dict() for key, state in self.nodes.items()},
            "controls": {key: state.to_dict() for key, state in self.controls.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunSnapshot:
        """Reconstruct a :class:`RunSnapshot` from a :meth:`to_dict` mapping."""
        if not isinstance(data, Mapping):
            raise TypeError(
                f"RunSnapshot.from_dict() expects a Mapping, got {type(data).__name__}"
            )
        wire = _get_run_snapshot_adapter().validate_python(data)
        error = ErrorRecord.from_dict(wire.error) if wire.error is not None else None
        nodes_map = {k: NodeState.from_dict(v) for k, v in wire.nodes.items()}
        controls_map = {k: ControlState.from_dict(v) for k, v in wire.controls.items()}
        return cls(
            run_id=wire.run_id,
            flow_name=wire.flow_name,
            status=wire.status,
            started_at=float(wire.started_at) if wire.started_at is not None else None,
            finished_at=(
                float(wire.finished_at) if wire.finished_at is not None else None
            ),
            duration_ms=(
                float(wire.duration_ms) if wire.duration_ms is not None else None
            ),
            output=wire.output,
            error=error,
            nodes=MappingProxyType(nodes_map),
            controls=MappingProxyType(controls_map),
        )


class _BoundRunTracker:
    """Per-Runtime immutable EventSink bound to one concrete StateStore."""

    __slots__ = (
        "_store",
        "_namespace_prefix",
        "_record_output",
        "_exec_ids",
        "_owned_runs",
        "_pinned",
        "_lock",
    )

    def __init__(
        self,
        store: StateStore,
        namespace_prefix: str,
        record_output: bool,
        exec_ids: OrderedDict[str, str],
        owned_runs: set[str],
        pinned: set[tuple[int, str]],
        lock: threading.Lock,
    ) -> None:
        self._store = store
        self._namespace_prefix = namespace_prefix
        self._record_output = record_output
        self._exec_ids = exec_ids
        self._owned_runs = owned_runs
        self._pinned = pinned
        self._lock = lock

    async def emit(self, event: FlowEvent) -> None:
        namespace = f"{self._namespace_prefix}:{event.run_id}"
        flow_status = _FLOW_KIND_TO_STATUS.get(event.kind)
        if flow_status is not None:
            await self._handle_flow_event(namespace, event, flow_status)
            return

        with self._lock:
            exec_id = self._exec_ids.get(event.run_id)

        ctrl_kind = _CONTROL_KINDS.get(event.kind)
        if ctrl_kind is not None and event.node_path is not None:
            ctrl = ControlState(
                kind=ctrl_kind,
                node_path=event.node_path,
                timestamp=event.timestamp,
                detail=event.detail,
            )
            payload = ctrl.to_dict()
            if exec_id is not None:
                payload["execution_id"] = exec_id
            await self._store.set(
                namespace, f"{_CONTROL_PREFIX}{event.node_path}", payload
            )
            return

        if event.node_path is None or event.node_name is None:
            return
        state = _build_node_state(event, record_output=self._record_output)
        if state is not None:
            payload = state.to_dict()
            if exec_id is not None:
                payload["execution_id"] = exec_id
            await self._store.set(namespace, event.node_path, payload)

    async def _handle_flow_event(
        self,
        namespace: str,
        event: FlowEvent,
        flow_status: RunStatus,
    ) -> None:
        if event.detail.get("nested"):
            if flow_status == "running":
                await self._sync_nested_exec_id(namespace, event.run_id)
            return

        if flow_status == "running":
            exec_id = uuid.uuid4().hex
            with self._lock:
                self._exec_ids[event.run_id] = exec_id
                self._exec_ids.move_to_end(event.run_id)
                self._owned_runs.add(event.run_id)
                while len(self._exec_ids) > _MAX_TRACKED_EXECUTIONS:
                    evicted_id, _ = self._exec_ids.popitem(last=False)
                    self._owned_runs.discard(evicted_id)
            _pin_if_pinnable(self._store, namespace, self._pinned, self._lock)
            record: dict[str, Any] = {
                "run_id": event.run_id,
                "flow_name": event.flow_name,
                "status": flow_status,
                "started_at": event.timestamp,
                "finished_at": None,
                "duration_ms": event.duration_ms,
                "output": None,
                "error": None,
                "execution_id": exec_id,
            }
            await self._store.set(namespace, _FLOW_KEY, record)
            await self._cleanup_stale_keys(namespace, exec_id)
            return

        with self._lock:
            exec_id_opt = self._exec_ids.pop(event.run_id, None)
            self._owned_runs.discard(event.run_id)
        term_record: dict[str, Any] = {
            "run_id": event.run_id,
            "flow_name": event.flow_name,
            "status": flow_status,
            "started_at": event.detail.get("started_at"),
            "finished_at": event.timestamp,
            "duration_ms": event.duration_ms,
            "output": (
                _to_json_value(event.detail.get("output"))
                if self._record_output and flow_status == "succeeded"
                else None
            ),
            "error": event.error.to_dict() if event.error is not None else None,
        }
        if exec_id_opt is not None:
            term_record["execution_id"] = exec_id_opt
        try:
            await self._store.set(namespace, _FLOW_KEY, term_record)
        finally:
            _unpin_if_pinned(self._store, namespace, self._pinned, self._lock)

    async def _sync_nested_exec_id(self, namespace: str, run_id: str) -> None:
        with self._lock:
            if run_id in self._owned_runs and run_id in self._exec_ids:
                return
        found, flow_raw = await self._store.get(namespace, _FLOW_KEY)
        if not found or not isinstance(flow_raw, Mapping):
            return
        parent_exec_id = flow_raw.get("execution_id")
        if isinstance(parent_exec_id, str) and parent_exec_id:
            with self._lock:
                if run_id not in self._owned_runs:
                    self._exec_ids[run_id] = parent_exec_id
                    self._exec_ids.move_to_end(run_id)
                    while len(self._exec_ids) > _MAX_TRACKED_EXECUTIONS:
                        evicted_id, _ = self._exec_ids.popitem(last=False)
                        self._owned_runs.discard(evicted_id)

    async def _cleanup_stale_keys(self, namespace: str, exec_id: str) -> None:
        existing = await self._store.list_items(namespace)
        for old_key, old_val in existing.items():
            if old_key == _FLOW_KEY:
                continue
            if (
                not isinstance(old_val, Mapping)
                or old_val.get("execution_id") != exec_id
            ):
                await self._store.delete(namespace, old_key)


class RunTracker:
    """Opt-in :class:`~streamlet.events.EventSink` projecting snapshots to StateStore.

    Each event performs an independent single-key blind write (``$flow``,
    ``node_path``, or ``$control:{path}``) with zero read-modify-write races.
    When constructed with ``store=None``, :class:`~streamlet.Runtime`
    automatically binds it to the runtime's configured :class:`StateStore`
    (and rebinds on ``rt.override(store=...)``).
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
        self._store = store
        self._namespace_prefix = _helpers.validate_non_empty_str(
            "namespace_prefix", namespace_prefix
        )
        self._record_output = _helpers.validate_bool("record_output", record_output)
        self._bound_stores: list[StateStore] = []
        self._exec_ids: OrderedDict[str, str] = OrderedDict()
        self._owned_runs: set[str] = set()
        self._pinned: set[tuple[int, str]] = set()
        self._lock = threading.Lock()

    @property
    def store(self) -> StateStore | None:
        """Configured or uniquely bound :class:`~streamlet.storage.StateStore`."""
        if self._store is not None:
            return self._store
        with self._lock:
            if len(self._bound_stores) == 1:
                return self._bound_stores[0]
        return None

    def _bind_store(self, store: StateStore) -> EventSink:
        effective = self._store if self._store is not None else store
        if self._store is None:
            with self._lock:
                if not any(existing is store for existing in self._bound_stores):
                    self._bound_stores.append(store)
        return _BoundRunTracker(
            effective,
            self._namespace_prefix,
            self._record_output,
            self._exec_ids,
            self._owned_runs,
            self._pinned,
            self._lock,
        )

    async def emit(self, event: FlowEvent) -> None:
        """Project ``event`` into the configured or bound :class:`StateStore`."""
        target = self._resolve_query_store(None, action="emit")
        await _BoundRunTracker(
            target,
            self._namespace_prefix,
            self._record_output,
            self._exec_ids,
            self._owned_runs,
            self._pinned,
            self._lock,
        ).emit(event)

    async def get_run(
        self,
        run_id: str,
        *,
        store: StateStore | None = None,
    ) -> RunSnapshot | None:
        """Return the projected :class:`RunSnapshot` for ``run_id``, or ``None``."""
        target = self._resolve_query_store(store, action="get_run")
        raw = await target.list_items(f"{self._namespace_prefix}:{run_id}")
        if not raw:
            return None
        return _assemble_snapshot(run_id, raw)

    async def clear_run(
        self,
        run_id: str,
        *,
        store: StateStore | None = None,
    ) -> None:
        """Delete all tracked records for ``run_id``."""
        target = self._resolve_query_store(store, action="clear_run")
        namespace = f"{self._namespace_prefix}:{run_id}"
        try:
            await target.clear_namespace(namespace)
        finally:
            with self._lock:
                self._exec_ids.pop(run_id, None)
                self._owned_runs.discard(run_id)
            _unpin_if_pinned(target, namespace, self._pinned, self._lock)

    def _resolve_query_store(
        self,
        store: StateStore | None,
        *,
        action: str,
    ) -> StateStore:
        if store is not None:
            if not isinstance(store, StateStore):
                raise TypeError(
                    f"store must implement StateStore, got {type(store).__name__}"
                )
            return store
        if self._store is not None:
            return self._store
        with self._lock:
            if len(self._bound_stores) == 1:
                return self._bound_stores[0]
            if len(self._bound_stores) > 1:
                raise RuntimeError(
                    f"RunTracker.{action}() is bound to {len(self._bound_stores)} "
                    "distinct stores; pass store=... explicitly"
                )
        raise RuntimeError(
            f"RunTracker.{action}() has no StateStore bound; attach to "
            "Runtime(store=..., events=[tracker]) or pass store=... explicitly"
        )


# --- Internal Event Projection & Lazy Wire Adapters ---


def _build_node_state(event: FlowEvent, *, record_output: bool) -> NodeState | None:
    kind = event.kind
    node_path = event.node_path or ""
    node_name = event.node_name or ""
    if kind == "node.started":
        return NodeState(
            run_id=event.run_id,
            node_path=node_path,
            node_name=node_name,
            status="running",
            attempt=event.attempt or 1,
            started_at=event.timestamp,
        )
    if kind == "node.retrying":
        next_attempt = event.detail.get("next_attempt")
        attempt = (
            next_attempt
            if isinstance(next_attempt, int) and not isinstance(next_attempt, bool)
            else (event.attempt or 1) + 1
        )
        return NodeState(
            run_id=event.run_id,
            node_path=node_path,
            node_name=node_name,
            status="running",
            attempt=attempt,
            started_at=_as_optional_float(event.detail.get("started_at")),
            error=event.error,
        )
    if kind == "node.fallback":
        return NodeState(
            run_id=event.run_id,
            node_path=node_path,
            node_name=node_name,
            status="running",
            attempt=event.attempt or 1,
            started_at=_as_optional_float(event.detail.get("started_at")),
            fallback_used=True,
            error=event.error,
        )
    terminal = _NODE_TERMINAL_STATUS.get(kind)
    if terminal is None:
        return None
    return NodeState(
        run_id=event.run_id,
        node_path=node_path,
        node_name=node_name,
        status=terminal,
        attempt=event.attempt or 1,
        started_at=_as_optional_float(event.detail.get("started_at")),
        finished_at=event.timestamp,
        duration_ms=event.duration_ms,
        fallback_used=bool(event.detail.get("fallback_used", False)),
        cached=bool(event.detail.get("cached", False)),
        output=(
            event.detail.get("output")
            if record_output and terminal == "succeeded"
            else None
        ),
        error=event.error,
    )


def _as_optional_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _pin_if_pinnable(
    store: StateStore,
    namespace: str,
    pinned: set[tuple[int, str]],
    lock: threading.Lock,
) -> None:
    if not isinstance(store, _NamespacePinnable):
        return
    key = (id(store), namespace)
    should_pin = False
    with lock:
        if key not in pinned:
            pinned.add(key)
            should_pin = True
    if should_pin:
        store._pin_namespace(namespace)


def _unpin_if_pinned(
    store: StateStore,
    namespace: str,
    pinned: set[tuple[int, str]],
    lock: threading.Lock,
) -> None:
    if not isinstance(store, _NamespacePinnable):
        return
    key = (id(store), namespace)
    should_unpin = False
    with lock:
        if key in pinned:
            pinned.remove(key)
            should_unpin = True
    if should_unpin:
        store._unpin_namespace(namespace)


def _assemble_snapshot(run_id: str, raw: Mapping[str, Any]) -> RunSnapshot:
    flow_raw = raw.get(_FLOW_KEY)
    current_exec_id: str | None = (
        flow_raw.get("execution_id")
        if isinstance(flow_raw, Mapping)
        and isinstance(flow_raw.get("execution_id"), str)
        else None
    )
    nodes_map: dict[str, NodeState] = {}
    controls_map: dict[str, ControlState] = {}
    for key, val in raw.items():
        if key == _FLOW_KEY:
            continue
        if (
            current_exec_id is not None
            and isinstance(val, Mapping)
            and val.get("execution_id") != current_exec_id
        ):
            continue
        if key.startswith(_CONTROL_PREFIX):
            if isinstance(val, ControlState):
                controls_map[key[len(_CONTROL_PREFIX) :]] = val
            elif isinstance(val, Mapping):
                try:
                    controls_map[key[len(_CONTROL_PREFIX) :]] = ControlState.from_dict(
                        val
                    )
                except (TypeError, ValueError):
                    continue
        elif isinstance(val, NodeState):
            nodes_map[key] = val
        elif isinstance(val, Mapping):
            try:
                nodes_map[key] = NodeState.from_dict(val)
            except (TypeError, ValueError):
                continue

    if isinstance(flow_raw, Mapping):
        raw_err = flow_raw.get("error")
        err = ErrorRecord.from_dict(raw_err) if raw_err is not None else None
        raw_status = flow_raw.get("status", "running")
        status: RunStatus = (
            raw_status
            if raw_status in ("running", "succeeded", "failed", "cancelled")
            else "running"
        )
        return RunSnapshot(
            run_id=str(flow_raw.get("run_id", run_id)),
            flow_name=str(flow_raw.get("flow_name", "")),
            status=status,
            started_at=_as_optional_float(flow_raw.get("started_at")),
            finished_at=_as_optional_float(flow_raw.get("finished_at")),
            duration_ms=_as_optional_float(flow_raw.get("duration_ms")),
            output=flow_raw.get("output"),
            error=err,
            nodes=MappingProxyType(nodes_map),
            controls=MappingProxyType(controls_map),
        )
    return RunSnapshot(
        run_id=run_id,
        flow_name="",
        status="running",
        nodes=MappingProxyType(nodes_map),
        controls=MappingProxyType(controls_map),
    )


_NODE_STATE_ADAPTER: Any = None
_CONTROL_STATE_ADAPTER: Any = None
_RUN_SNAPSHOT_ADAPTER: Any = None


def _coerce_wire_mapping(
    value: Any, *, nested_error: bool = True, dict_fields: tuple[str, ...] = ()
) -> Any:
    if not isinstance(value, Mapping):
        return value
    out = dict(value)
    if nested_error:
        raw_err = out.get("error")
        if isinstance(raw_err, ErrorRecord):
            out["error"] = raw_err.to_dict()
        elif isinstance(raw_err, Mapping) and type(raw_err) is not dict:
            out["error"] = dict(raw_err)
    for field_name in dict_fields:
        raw_field = out.get(field_name)
        if isinstance(raw_field, Mapping) and type(raw_field) is not dict:
            out[field_name] = dict(raw_field)
    return out


def _get_node_state_adapter() -> Any:
    global _NODE_STATE_ADAPTER
    if _NODE_STATE_ADAPTER is None:
        from pydantic import (
            BaseModel,
            ConfigDict,
            Field,
            TypeAdapter,
            model_validator,
        )

        class _NodeStateWire(BaseModel):
            model_config = ConfigDict(strict=True)

            run_id: str
            node_path: str
            node_name: str
            status: NodeStatus
            attempt: Annotated[int, Field(ge=1)] = 1
            started_at: float | int | None = None
            finished_at: float | int | None = None
            duration_ms: Annotated[float | int | None, Field(ge=0.0)] = None
            fallback_used: bool = False
            cached: bool = False
            output: Any = None
            error: dict[str, Any] | None = None

            @model_validator(mode="before")
            @classmethod
            def _coerce(cls, value: Any) -> Any:
                return _coerce_wire_mapping(value, nested_error=True)

        _NODE_STATE_ADAPTER = TypeAdapter(_NodeStateWire)
    return _NODE_STATE_ADAPTER


def _get_control_state_adapter() -> Any:
    global _CONTROL_STATE_ADAPTER
    if _CONTROL_STATE_ADAPTER is None:
        from pydantic import (
            BaseModel,
            ConfigDict,
            Field,
            TypeAdapter,
            model_validator,
        )

        class _ControlStateWire(BaseModel):
            model_config = ConfigDict(strict=True)

            kind: _ControlKind
            node_path: str
            timestamp: float | int
            detail: dict[str, Any] = Field(default_factory=dict)

            @model_validator(mode="before")
            @classmethod
            def _coerce(cls, value: Any) -> Any:
                return _coerce_wire_mapping(
                    value, nested_error=False, dict_fields=("detail",)
                )

        _CONTROL_STATE_ADAPTER = TypeAdapter(_ControlStateWire)
    return _CONTROL_STATE_ADAPTER


def _get_run_snapshot_adapter() -> Any:
    global _RUN_SNAPSHOT_ADAPTER
    if _RUN_SNAPSHOT_ADAPTER is None:
        from pydantic import (
            BaseModel,
            ConfigDict,
            Field,
            TypeAdapter,
            model_validator,
        )

        class _RunSnapshotWire(BaseModel):
            model_config = ConfigDict(strict=True)

            run_id: str
            flow_name: str
            status: RunStatus
            started_at: float | int | None = None
            finished_at: float | int | None = None
            duration_ms: Annotated[float | int | None, Field(ge=0.0)] = None
            output: Any = None
            error: dict[str, Any] | None = None
            nodes: dict[str, Any] = Field(default_factory=dict)
            controls: dict[str, Any] = Field(default_factory=dict)

            @model_validator(mode="before")
            @classmethod
            def _coerce(cls, value: Any) -> Any:
                return _coerce_wire_mapping(
                    value, nested_error=True, dict_fields=("nodes", "controls")
                )

        _RUN_SNAPSHOT_ADAPTER = TypeAdapter(_RunSnapshotWire)
    return _RUN_SNAPSHOT_ADAPTER


__all__ = [
    "ControlState",
    "NodeState",
    "NodeStatus",
    "RunSnapshot",
    "RunStatus",
    "RunTracker",
]
