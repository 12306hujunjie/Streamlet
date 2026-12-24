"""Shared models, fakes, stores, workers, observers, and sync helpers for tests."""

from __future__ import annotations

import itertools
import re
import threading
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from streamlet import node
from streamlet.plugins import (
    ArtifactRef,
    FlowGraph,
    TaskContext,
    TaskEvent,
    TaskSpec,
    TaskStatus,
)

SSA_KEY_RE = re.compile(r"^\d+:[^:]+:.+$")


class Order(BaseModel):
    order_id: str
    amount: float
    tier: str = "standard"


class Audit(BaseModel):
    passed: bool
    note: str = ""


class UserProfile(BaseModel):
    user_id: int
    name: str
    role: str = "member"


@dataclass
class Invoice:
    order_id: str
    total: float


@dataclass
class FakeClock:
    """Deterministic manual clock for unit assertions without wall-clock sleep."""

    now: float = 0.0

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now

    def __call__(self) -> float:
        return self.now


class RecordingObserver:
    """Observer capturing lifecycle calls and events in execution order."""

    def __init__(self) -> None:
        self.starts: list[tuple[str, FlowGraph]] = []
        self.events: list[TaskEvent] = []
        self.ends: list[tuple[str, FlowGraph, BaseException | None]] = []

    def on_flow_start(self, run_id: str, graph: FlowGraph) -> None:
        self.starts.append((run_id, graph))

    def on_task_event(self, event: TaskEvent) -> None:
        self.events.append(event)

    def on_flow_end(
        self,
        run_id: str,
        graph: FlowGraph,
        error: BaseException | None = None,
    ) -> None:
        self.ends.append((run_id, graph, error))

    def skipped_names(self) -> list[str]:
        return [e.node_name for e in self.events if e.status == TaskStatus.SKIPPED]

    def statuses_for(self, node_name: str) -> list[TaskStatus]:
        return [e.status for e in self.events if e.node_name == node_name]


class StrictKeyedStore:
    """ArtifactStore asserting unique monotonic SSA keys per run.

    When ``wrap_ref=True``, stores payloads externally and returns ``ArtifactRef``.
    """

    def __init__(self, *, wrap_ref: bool = False) -> None:
        self.wrap_ref = wrap_ref
        self._lock = threading.Lock()
        self._data: dict[tuple[str, str], Any] = {}
        self._run_seqs: dict[str, int] = {}
        self.put_keys: list[tuple[str, str]] = []
        self.get_keys: list[str] = []
        self.get_hints: list[Any] = []
        self.put_hints: list[Any] = []
        self.get_count = 0
        self.put_count = 0

    async def put(
        self,
        value: Any,
        *,
        run_id: str,
        key: str,
        type_hint: Any = Any,
    ) -> Any:
        assert SSA_KEY_RE.match(key), f"Non-SSA store key: {key!r}"
        seq = int(key.split(":", 1)[0])
        with self._lock:
            last_seq = self._run_seqs.get(run_id, 0)
            assert seq > last_seq, (
                f"Non-monotonic SSA seq for run {run_id!r}: {seq} <= {last_seq}"
            )
            self._run_seqs[run_id] = seq
            slot = (run_id, key)
            assert slot not in self._data, (
                f"Duplicate SSA store key collision: {slot!r}"
            )
            self._data[slot] = value
            self.put_keys.append(slot)
            self.put_hints.append(type_hint)
            self.put_count += 1
        if self.wrap_ref:
            return ArtifactRef(
                uri=f"mem://{run_id}/{key}",
                metadata={"run_id": run_id, "key": key},
            )
        return value

    async def get(self, ref_or_value: Any, *, type_hint: Any = Any) -> Any:
        if isinstance(ref_or_value, ArtifactRef):
            run_id = ref_or_value.metadata["run_id"]
            key = ref_or_value.metadata["key"]
            with self._lock:
                self.get_keys.append(key)
                self.get_hints.append(type_hint)
                self.get_count += 1
                return self._data[(run_id, key)]
        with self._lock:
            self.get_hints.append(type_hint)
            self.get_count += 1
        return ref_or_value

    def lookup_raw(self, ref: ArtifactRef) -> Any:
        return self._data[(ref.metadata["run_id"], ref.metadata["key"])]


class TrackingStore:
    """ArtifactStore recording puts/gets with optional failure injection."""

    def __init__(
        self,
        *,
        fail_put_times: int = 0,
        fail_put_exc: Exception | None = None,
        wrap_ref: bool = False,
    ) -> None:
        self.wrap_ref = wrap_ref
        self._fail_put_remaining = fail_put_times
        self._fail_put_exc = fail_put_exc or RuntimeError("store put failed")
        self._seq = itertools.count(1)
        self.puts: list[tuple[str, str, Any, Any]] = []
        self.gets: list[tuple[Any, Any]] = []
        self.external: dict[str, Any] = {}

    async def put(
        self,
        value: Any,
        *,
        run_id: str,
        key: str,
        type_hint: Any = Any,
    ) -> Any:
        self.puts.append((run_id, key, value, type_hint))
        if self._fail_put_remaining > 0:
            self._fail_put_remaining -= 1
            raise self._fail_put_exc
        if self.wrap_ref:
            uri = f"track://{next(self._seq)}/{key}"
            self.external[uri] = value
            return ArtifactRef(uri=uri, metadata={"key": key})
        return value

    async def get(self, ref_or_value: Any, *, type_hint: Any = Any) -> Any:
        self.gets.append((ref_or_value, type_hint))
        if isinstance(ref_or_value, ArtifactRef):
            return self.external[ref_or_value.uri]
        return ref_or_value


@dataclass
class EchoWorker:
    """Worker recording invoked tasks and delegating to an optional handler."""

    worker_tags: frozenset[str] = field(default_factory=frozenset)
    label: str = "echo"
    calls: list[tuple[str, frozenset[str], tuple[Any, ...], dict[str, Any]]] = field(
        default_factory=list
    )
    prefix: str | None = None

    @property
    def tags(self) -> frozenset[str]:
        return self.worker_tags

    async def execute(
        self,
        task: TaskSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ctx: TaskContext,
    ) -> Any:
        self.calls.append((task.name, task.tags, args, kwargs))
        del ctx
        if task.kind == "async":
            res = await task.fn(*args, **kwargs)
        else:
            res = task.fn(*args, **kwargs)
        if self.prefix is not None and isinstance(res, str):
            return f"{self.prefix}:{res}"
        return res


@node
def double(x: int) -> int:
    return x * 2


@node
def add_ten(x: int) -> int:
    return x + 10


@node
def to_string(x: int) -> str:
    return f"result:{x}"


@node
async def async_double(x: int) -> int:
    return x * 2


@node
async def async_add_ten(x: int) -> int:
    return x + 10
