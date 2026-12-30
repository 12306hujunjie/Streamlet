"""Layer 6a: Opt-in per-node execution state tracker middleware."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, TypeAlias

import anyio

from streamlet import _helpers
from streamlet._context import NextCall, NodeCall
from streamlet.exceptions import (
    ErrorRecord,
    FlowControlSignal,
    RetryExhaustedError,
    _error_record_from_exception,
)
from streamlet.storage import MemoryStore, StateStore

NodeStatus: TypeAlias = Literal[
    "running", "succeeded", "failed", "suspended", "cancelled"
]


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


class RunTrackerMiddleware:
    """Opt-in :class:`~streamlet.plugins.Middleware` recording node lifecycle states.

    Not enabled in ``default_middlewares()``; mount explicitly via
    ``default_middlewares(before_retry=[tracker])`` or
    ``default_middlewares(per_attempt=[tracker])``. Never skips node execution.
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
        self._store: StateStore = MemoryStore() if store is None else store
        self._namespace_prefix = namespace_prefix
        self._record_output = _helpers.validate_bool("record_output", record_output)

    @property
    def store(self) -> StateStore:
        """Underlying :class:`~streamlet.storage.StateStore` backend."""
        return self._store

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Record ``running`` before execution and terminal status afterward."""
        namespace = self._namespace(call.run_id)
        key = call.node_path
        await self._store.set(
            namespace,
            key,
            NodeState(
                run_id=call.run_id,
                node_path=call.node_path,
                node_name=call.spec.name,
                status="running",
                attempt=call.attempt,
            ),
        )
        start_ns = time.perf_counter_ns()
        try:
            result = await call_next(call)
        except FlowControlSignal:
            await self._store.set(
                namespace,
                key,
                NodeState(
                    run_id=call.run_id,
                    node_path=call.node_path,
                    node_name=call.spec.name,
                    status="suspended",
                    attempt=call.attempt,
                    duration_ms=_elapsed_ms(start_ns),
                ),
            )
            raise
        except anyio.get_cancelled_exc_class():
            await self._record_cancelled(namespace, key, call, start_ns)
            raise
        except Exception as exc:
            attempts = (
                exc.attempts
                if isinstance(exc, RetryExhaustedError) and exc.attempts is not None
                else call.attempt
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
            await self._store.set(
                namespace,
                key,
                NodeState(
                    run_id=call.run_id,
                    node_path=call.node_path,
                    node_name=call.spec.name,
                    status="failed",
                    attempt=call.attempt,
                    duration_ms=_elapsed_ms(start_ns),
                    error=error_record,
                ),
            )
            raise
        await self._store.set(
            namespace,
            key,
            NodeState(
                run_id=call.run_id,
                node_path=call.node_path,
                node_name=call.spec.name,
                status="succeeded",
                attempt=call.attempt,
                duration_ms=_elapsed_ms(start_ns),
                output=result if self._record_output else None,
            ),
        )
        return result

    async def get_run(self, run_id: str) -> Mapping[str, NodeState]:
        """Return a read-only mapping of ``node_path -> NodeState`` for ``run_id``."""
        raw = await self._store.list_items(self._namespace(run_id))
        return MappingProxyType(
            {key: value for key, value in raw.items() if isinstance(value, NodeState)}
        )

    async def clear_run(self, run_id: str) -> None:
        """Delete all tracked states for ``run_id``."""
        await self._store.clear_namespace(self._namespace(run_id))

    def _namespace(self, run_id: str) -> str:
        return f"{self._namespace_prefix}:{run_id}"

    async def _record_cancelled(
        self, namespace: str, key: str, call: NodeCall, start_ns: int
    ) -> None:
        try:
            with anyio.CancelScope(shield=True):
                await self._store.set(
                    namespace,
                    key,
                    NodeState(
                        run_id=call.run_id,
                        node_path=call.node_path,
                        node_name=call.spec.name,
                        status="cancelled",
                        attempt=call.attempt,
                        duration_ms=_elapsed_ms(start_ns),
                    ),
                )
        except Exception:
            return


def _elapsed_ms(start_ns: int) -> float:
    return (time.perf_counter_ns() - start_ns) / 1_000_000.0


__all__ = [
    "NodeState",
    "NodeStatus",
    "RunTrackerMiddleware",
]
