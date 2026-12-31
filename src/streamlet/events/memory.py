"""Layer 2b: In-memory LRU EventBus with live subscription and late replay."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

import anyio
import anyio.streams.memory

from streamlet import _helpers
from streamlet.events.protocol import _TERMINAL_FLOW_EVENTS, FlowEvent


class MemoryEventBus:
    """In-memory :class:`~streamlet.events.EventSink` with bounded LRU history.

    Supports both point-in-time inspection (:meth:`get_events`) and live
    streaming (:meth:`subscribe`) with seamless catch-up replay for late
    subscribers. When subscribing to a specific ``run_id``, iteration finishes
    automatically once a terminal flow event (``flow.succeeded``,
    ``flow.failed``, or ``flow.cancelled``) is delivered.
    """

    __slots__ = ("_max_runs", "_max_buffer_size", "_history", "_subscribers", "_lock")

    def __init__(
        self,
        *,
        max_runs: int = 1000,
        max_buffer_size: int = 1024,
    ) -> None:
        self._max_runs = _helpers.validate_positive_int("max_runs", max_runs)
        self._max_buffer_size = _helpers.validate_positive_int(
            "max_buffer_size", max_buffer_size
        )
        self._history: OrderedDict[str, list[FlowEvent]] = OrderedDict()
        self._subscribers: list[
            tuple[str | None, anyio.streams.memory.MemoryObjectSendStream[FlowEvent]]
        ] = []
        self._lock = threading.Lock()

    async def emit(self, event: FlowEvent) -> None:
        """Record ``event`` into bounded history and broadcast to subscribers."""
        with self._lock:
            bucket = self._history.get(event.run_id)
            if bucket is None:
                bucket = []
                self._history[event.run_id] = bucket
            else:
                self._history.move_to_end(event.run_id)
            bucket.append(event)
            while len(self._history) > self._max_runs:
                self._history.popitem(last=False)
            targets = [
                stream
                for sub_run_id, stream in self._subscribers
                if sub_run_id is None or sub_run_id == event.run_id
            ]
        for stream in targets:
            with suppress(
                anyio.WouldBlock,
                anyio.ClosedResourceError,
                anyio.BrokenResourceError,
            ):
                stream.send_nowait(event)

    def get_events(self, run_id: str) -> tuple[FlowEvent, ...]:
        """Return all buffered events currently stored for ``run_id``."""
        with self._lock:
            return tuple(self._history.get(run_id, ()))

    def clear_run(self, run_id: str) -> None:
        """Remove buffered history for ``run_id``."""
        with self._lock:
            self._history.pop(run_id, None)

    @asynccontextmanager
    async def subscribe(
        self,
        run_id: str | None = None,
        *,
        replay: bool = True,
    ) -> AsyncIterator[AsyncIterator[FlowEvent]]:
        """Stream events for ``run_id`` (or all runs when ``None``).

        When ``replay=True``, buffered history is yielded first without gaps or
        duplicates before transitioning seamlessly to live events.
        """
        _helpers.validate_bool("replay", replay)
        send_stream, recv_stream = anyio.create_memory_object_stream[FlowEvent](
            max_buffer_size=self._max_buffer_size
        )
        entry = (run_id, send_stream)
        with self._lock:
            if replay and run_id is not None:
                snapshot = tuple(self._history.get(run_id, ()))
            elif replay:
                snapshot = tuple(
                    ev for bucket in self._history.values() for ev in bucket
                )
            else:
                snapshot = ()
            already_done = run_id is not None and any(
                ev.kind in _TERMINAL_FLOW_EVENTS for ev in snapshot
            )
            if not already_done:
                self._subscribers.append(entry)

        async def _iter_events() -> AsyncIterator[FlowEvent]:
            for ev in snapshot:
                yield ev
                if run_id is not None and ev.kind in _TERMINAL_FLOW_EVENTS:
                    return
            async for ev in recv_stream:
                yield ev
                if run_id is not None and ev.kind in _TERMINAL_FLOW_EVENTS:
                    return

        try:
            yield _iter_events()
        finally:
            with self._lock:
                if entry in self._subscribers:
                    self._subscribers.remove(entry)
            send_stream.close()
            recv_stream.close()


__all__ = ["MemoryEventBus"]
