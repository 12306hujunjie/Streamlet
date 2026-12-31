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


def _is_top_level_terminal(event: FlowEvent) -> bool:
    return event.kind in _TERMINAL_FLOW_EVENTS and not bool(
        event.detail.get("nested", False)
    )


def _is_top_level_start(event: FlowEvent) -> bool:
    return event.kind == "flow.started" and not bool(event.detail.get("nested", False))


class _Subscriber:
    __slots__ = ("run_id", "send_stream", "pending_terminal")

    def __init__(
        self,
        run_id: str | None,
        send_stream: anyio.streams.memory.MemoryObjectSendStream[FlowEvent],
    ) -> None:
        self.run_id = run_id
        self.send_stream = send_stream
        self.pending_terminal: FlowEvent | None = None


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
        self._subscribers: list[_Subscriber] = []
        self._lock = threading.Lock()

    async def emit(self, event: FlowEvent) -> None:
        """Record ``event`` into bounded history and broadcast to subscribers."""
        is_terminal = _is_top_level_terminal(event)
        is_start = _is_top_level_start(event)
        with self._lock:
            if is_start:
                self._history[event.run_id] = [event]
                self._history.move_to_end(event.run_id)
            else:
                existing = self._history.get(event.run_id)
                if existing is None:
                    self._history[event.run_id] = [event]
                else:
                    self._history.move_to_end(event.run_id)
                    existing.append(event)
            while len(self._history) > self._max_runs:
                self._history.popitem(last=False)
            targets = [
                sub
                for sub in self._subscribers
                if sub.run_id is None or sub.run_id == event.run_id
            ]
        for sub in targets:
            try:
                sub.send_stream.send_nowait(event)
            except anyio.WouldBlock:
                if is_terminal and sub.run_id == event.run_id:
                    if sub.pending_terminal is None:
                        sub.pending_terminal = event
                    with suppress(
                        anyio.ClosedResourceError,
                        anyio.BrokenResourceError,
                    ):
                        sub.send_stream.close()
            except (anyio.ClosedResourceError, anyio.BrokenResourceError):
                pass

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
        sub = _Subscriber(run_id, send_stream)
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
                _is_top_level_terminal(ev) for ev in snapshot
            )
            if not already_done:
                self._subscribers.append(sub)

        async def _iter_events() -> AsyncIterator[FlowEvent]:
            for ev in snapshot:
                yield ev
                if run_id is not None and _is_top_level_terminal(ev):
                    return
            yielded_terminal = False
            async for ev in recv_stream:
                yield ev
                if run_id is not None and _is_top_level_terminal(ev):
                    yielded_terminal = True
                    return
            if (
                run_id is not None
                and not yielded_terminal
                and sub.pending_terminal is not None
            ):
                yield sub.pending_terminal

        try:
            yield _iter_events()
        finally:
            with self._lock:
                if sub in self._subscribers:
                    self._subscribers.remove(sub)
            send_stream.close()
            recv_stream.close()


__all__ = ["MemoryEventBus"]
