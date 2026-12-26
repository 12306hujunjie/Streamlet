"""Frozen lifecycle event dataclasses emitted to :class:`EventSink` observers.

This L1 submodule depends strictly on the Python standard library,
:mod:`streamlet.exceptions`, and :mod:`streamlet.spi._types`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

from streamlet.exceptions import PauseToken
from streamlet.spi._types import ErrorRecord, FlowStatus, NodeStatus

__all__ = [
    "Event",
    "FlowFinished",
    "FlowPaused",
    "FlowResumed",
    "FlowStarted",
    "NodeFinished",
    "NodeQueued",
    "NodeRetrying",
    "NodeStarted",
]


@dataclass(frozen=True, slots=True)
class FlowStarted:
    """Lifecycle event emitted when a workflow run begins."""

    run_id: str
    timestamp_ns: int
    flow_name: str
    topology_digest: str
    step_path: str = ""
    flow_version: str | None = None


@dataclass(frozen=True, slots=True)
class FlowPaused:
    """Lifecycle event emitted when a workflow run suspends at pending wait points."""

    run_id: str
    timestamp_ns: int
    tokens: tuple[PauseToken, ...]
    step_path: str = ""


@dataclass(frozen=True, slots=True)
class FlowResumed:
    """Lifecycle event emitted when a paused workflow run resumes."""

    run_id: str
    timestamp_ns: int
    signal_keys: tuple[str, ...] = ()
    step_path: str = ""


@dataclass(frozen=True, slots=True)
class FlowFinished:
    """Lifecycle event emitted when a workflow run reaches a terminal status."""

    run_id: str
    timestamp_ns: int
    status: FlowStatus
    error: ErrorRecord | None = None
    duration_ns: int = 0
    step_path: str = ""


@dataclass(frozen=True, slots=True)
class NodeQueued:
    """Lifecycle event emitted when a ``NodeCall`` enters the middleware chain."""

    run_id: str
    timestamp_ns: int
    step_path: str
    node_id: str
    node_name: str


@dataclass(frozen=True, slots=True)
class NodeStarted:
    """Lifecycle event emitted when an execution backend starts a node attempt."""

    run_id: str
    timestamp_ns: int
    step_path: str
    node_id: str
    node_name: str
    attempt: int = 1


@dataclass(frozen=True, slots=True)
class NodeRetrying:
    """Lifecycle event emitted before a backend backs off for another attempt."""

    run_id: str
    timestamp_ns: int
    step_path: str
    node_id: str
    node_name: str
    attempt: int
    error: ErrorRecord
    delay_s: float


@dataclass(frozen=True, slots=True)
class NodeFinished:
    """Lifecycle event emitted when a node or wait step completes a transition."""

    run_id: str
    timestamp_ns: int
    step_path: str
    status: NodeStatus
    node_id: str | None = None
    node_name: str | None = None
    attempt: int = 1
    cached: bool = False
    error: ErrorRecord | None = None
    duration_ns: int = 0


Event: TypeAlias = (
    FlowStarted
    | FlowPaused
    | FlowResumed
    | FlowFinished
    | NodeQueued
    | NodeStarted
    | NodeRetrying
    | NodeFinished
)
