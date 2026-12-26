"""Reference SPI stub adapters verifying SPI completeness without private imports.

This module intentionally imports ONLY Python standard-library modules and
``streamlet.spi`` to prove that zero-copy remote backends (Ray/Dask style) and
event-sourced replay backends (Temporal/DBOS style) require zero private kernel
imports or backdoors.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypeVar

from streamlet.spi import (
    UNSET,
    BackendCapabilities,
    Event,
    ExecutionHost,
    ExprDescriptor,
    NextFn,
    NodeCall,
    NodeOutcome,
    PauseToken,
    Result,
    SignalPaused,
    SignalRequest,
    SignalResult,
    SignalValue,
)

_T = TypeVar("_T")

_AST_NODE_NAMES = frozenset(
    {
        "NodeExpr",
        "Bind",
        "Seq",
        "Par",
        "Map",
        "Route",
        "Catch",
        "Safe",
        "Loop",
        "Wait",
        "Named",
    }
)


@dataclass(frozen=True, slots=True)
class RemoteRef:
    """Opaque handle representing an object stored in a remote object store."""

    ref_id: str
    producer_path: str


def _looks_like_subflow(value: Any) -> bool:
    if isinstance(value, ExprDescriptor):
        return True
    if hasattr(value, "expr"):
        return True
    val_type = type(value)
    return (
        val_type.__module__ == "streamlet.ast" and val_type.__name__ in _AST_NODE_NAMES
    )


async def _run_parallel_fail_fast(
    branches: Sequence[Callable[[], Awaitable[_T]]],
    *,
    concurrency: int | None,
) -> list[_T]:
    """Run branch coroutines concurrently, cancelling siblings on real errors."""
    if not branches:
        return []
    sem = asyncio.Semaphore(concurrency) if concurrency is not None else None

    async def _wrapped(branch: Callable[[], Awaitable[_T]]) -> _T:
        if sem is None:
            return await branch()
        async with sem:
            return await branch()

    tasks = [asyncio.create_task(_wrapped(branch)) for branch in branches]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


class ZeroCopyStubBackend:
    """Ray-style zero-copy reference backend storing values behind ``RemoteRef``.

    Worker execution dereferences input handles locally without triggering
    orchestrator-side :meth:`resolve`. All orchestrator :meth:`resolve` calls
    are recorded in ``resolved_refs`` so tests can prove lazy materialization
    happens strictly at control-flow, persistence, subflow, and exit boundaries.
    """

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}
        self._ref_seq: int = 0
        self._run_seq: int = 0
        self._clock_ns: int = 1_000_000_000
        self.executed_steps: list[str] = []
        self.resolved_refs: list[RemoteRef] = []

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            supports_retry=True,
            supports_timeout=True,
            event_sourced=False,
            blocking_wait=False,
            cross_process=True,
        )

    def _put(self, value: Any, producer_path: str) -> RemoteRef:
        self._ref_seq += 1
        ref_id = f"obj-{self._ref_seq}"
        self._store[ref_id] = value
        return RemoteRef(ref_id=ref_id, producer_path=producer_path)

    def _worker_unwrap(self, value: Any) -> Any:
        """Dereference handles on the worker side without recording resolve()."""
        if isinstance(value, RemoteRef):
            return self._worker_unwrap(self._store[value.ref_id])
        if isinstance(value, tuple):
            return tuple(self._worker_unwrap(item) for item in value)
        if isinstance(value, list):
            return [self._worker_unwrap(item) for item in value]
        if isinstance(value, dict):
            return {k: self._worker_unwrap(v) for k, v in value.items()}
        if isinstance(value, Result) and value.ok:
            return Result.success(self._worker_unwrap(value.value))
        return value

    def _orchestrator_resolve(self, value: Any) -> Any:
        if isinstance(value, RemoteRef):
            self.resolved_refs.append(value)
            return self._orchestrator_resolve(self._store[value.ref_id])
        if isinstance(value, tuple):
            return tuple(self._orchestrator_resolve(item) for item in value)
        if isinstance(value, list):
            return [self._orchestrator_resolve(item) for item in value]
        if isinstance(value, dict):
            return {k: self._orchestrator_resolve(v) for k, v in value.items()}
        if isinstance(value, Result) and value.ok:
            return Result.success(self._orchestrator_resolve(value.value))
        return value

    async def run_node(
        self,
        call: NodeCall,
        host: ExecutionHost,
    ) -> NodeOutcome:
        self.executed_steps.append(call.step_path)
        await host.emit_started(1)
        worker_args = tuple(self._worker_unwrap(arg) for arg in call.args)
        worker_kwargs = {k: self._worker_unwrap(v) for k, v in call.kwargs.items()}
        raw = call.spec.fn(*worker_args, **worker_kwargs)
        result = await raw if call.spec.is_async else raw
        is_subflow = _looks_like_subflow(result)
        ref = self._put(result, call.step_path)
        return NodeOutcome(value=ref, is_subflow=is_subflow, attempt=1)

    async def run_parallel(
        self,
        branches: Sequence[Callable[[], Awaitable[_T]]],
        *,
        concurrency: int | None = None,
    ) -> list[_T]:
        return await _run_parallel_fail_fast(branches, concurrency=concurrency)

    async def resolve(self, value: Any) -> Any:
        return self._orchestrator_resolve(value)

    async def wait_signal(self, req: SignalRequest) -> SignalResult:
        if req.signal is UNSET:
            schema_name = (
                req.schema.__name__
                if isinstance(req.schema, type)
                else (None if req.schema is None else repr(req.schema))
            )
            return SignalPaused(
                PauseToken(
                    step_path=req.step_path,
                    key=req.key,
                    schema_name=schema_name,
                    created_at_ns=self.now_ns(),
                    deadline_ns=req.deadline_ns,
                )
            )
        return SignalValue(req.signal)

    async def shield(self, fn: Callable[[], Awaitable[_T]]) -> _T:
        return await asyncio.shield(fn())

    def now_ns(self) -> int:
        self._clock_ns += 1_000_000
        return self._clock_ns

    def new_run_id(self) -> str:
        self._run_seq += 1
        return f"zc-run-{self._run_seq}"

    def is_replaying(self) -> bool:
        return False


class ReplayStubBackend:
    """Temporal/DBOS-style event-sourced replay reference backend.

    Replays recorded node/signal outcomes from ``replay_history`` while
    reporting ``is_replaying() == True`` until the replay frontier completes,
    muting ``EventSink`` delivery during replay.
    """

    def __init__(
        self,
        *,
        replay_history: Mapping[str, Any] | None = None,
        signals: Mapping[str, Any] | None = None,
    ) -> None:
        self._replay_history: dict[str, Any] = (
            dict(replay_history) if replay_history else {}
        )
        self._remaining_replay: set[str] = set(self._replay_history)
        self._in_replay: bool = bool(self._replay_history)
        self._signals: dict[str, Any] = dict(signals) if signals else {}
        self._run_seq: int = 0
        self._clock_ns: int = 2_000_000_000
        self.clock_reads: int = 0
        self.recorded_history: dict[str, Any] = {}
        self.live_executed_steps: list[str] = []
        self.replayed_steps: list[str] = []
        self.observed_headers: dict[str, Mapping[str, str]] = {}

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            supports_retry=True,
            supports_timeout=True,
            event_sourced=True,
            blocking_wait=True,
            cross_process=True,
        )

    async def run_node(
        self,
        call: NodeCall,
        host: ExecutionHost,
    ) -> NodeOutcome:
        self.observed_headers[call.step_path] = dict(call.headers)
        if call.step_path in self._remaining_replay:
            self._remaining_replay.remove(call.step_path)
            value = self._replay_history[call.step_path]
            self.recorded_history[call.step_path] = value
            self.replayed_steps.append(call.step_path)
            return NodeOutcome(
                value=value,
                is_subflow=_looks_like_subflow(value),
                attempt=1,
            )

        self._in_replay = False
        self.live_executed_steps.append(call.step_path)
        await host.emit_started(1)
        raw = call.spec.fn(*call.args, **call.kwargs)
        result = await raw if call.spec.is_async else raw
        self.recorded_history[call.step_path] = result
        return NodeOutcome(
            value=result,
            is_subflow=_looks_like_subflow(result),
            attempt=1,
        )

    async def run_parallel(
        self,
        branches: Sequence[Callable[[], Awaitable[_T]]],
        *,
        concurrency: int | None = None,
    ) -> list[_T]:
        return await _run_parallel_fail_fast(branches, concurrency=concurrency)

    async def resolve(self, value: Any) -> Any:
        return value

    async def wait_signal(self, req: SignalRequest) -> SignalResult:
        if req.step_path in self._remaining_replay:
            self._remaining_replay.remove(req.step_path)
            value = self._replay_history[req.step_path]
            self.recorded_history[req.step_path] = value
            self.replayed_steps.append(req.step_path)
            return SignalValue(value)

        self._in_replay = False
        if req.signal is not UNSET:
            value = req.signal
        elif req.step_path in self._signals:
            value = self._signals[req.step_path]
        elif req.key in self._signals:
            value = self._signals[req.key]
        else:
            raise KeyError(
                f"ReplayStubBackend has no blocking signal for "
                f"{req.step_path!r} / {req.key!r}"
            )
        self.recorded_history[req.step_path] = value
        return SignalValue(value)

    async def shield(self, fn: Callable[[], Awaitable[_T]]) -> _T:
        return await asyncio.shield(fn())

    def now_ns(self) -> int:
        self.clock_reads += 1
        self._clock_ns += 1_000_000
        return self._clock_ns

    def new_run_id(self) -> str:
        self._run_seq += 1
        return f"replay-run-{self._run_seq}"

    def is_replaying(self) -> bool:
        return self._in_replay


class ReplaySafeHeaderMiddleware:
    """Deterministic middleware permitted under ``event_sourced=True`` backends."""

    def __init__(self, header_key: str, header_value: str) -> None:
        self._header_key = header_key
        self._header_value = header_value
        self.seen_paths: list[str] = []

    @property
    def replay_safe(self) -> bool:
        return True

    async def __call__(self, call: NodeCall, call_next: NextFn) -> NodeOutcome:
        self.seen_paths.append(call.step_path)
        headers = {**call.headers, self._header_key: self._header_value}
        return await call_next(replace(call, headers=headers))


class UnsafeAuditMiddleware:
    """Non-replay-safe middleware rejected on ``event_sourced=True`` backends."""

    @property
    def replay_safe(self) -> bool:
        return False

    async def __call__(self, call: NodeCall, call_next: NextFn) -> NodeOutcome:
        return await call_next(call)


class SpyEventSink:
    """Simple SPI-only event sink capturing all emitted lifecycle events."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def __call__(self, event: Event) -> None:
        self.events.append(event)
