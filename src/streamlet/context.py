"""Read-only per-node execution context accessed via :func:`current_flow`."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from streamlet.ir import EMPTY_MAPPING, freeze_mapping

__all__ = ["FlowContext", "NodeContext", "current_flow", "use_flow_context"]


def _never_cancelled() -> bool:
    return False


def _no_timeout() -> float | None:
    return None


@dataclass(frozen=True, slots=True)
class NodeContext:
    """Read-only per-attempt context for the currently executing node."""

    path: str
    attempt: int = 1
    _remaining_timeout: Callable[[], float | None] = field(
        default=_no_timeout, repr=False, compare=False
    )
    _is_cancelled: Callable[[], bool] = field(
        default=_never_cancelled, repr=False, compare=False
    )

    def remaining_timeout(self) -> float | None:
        """Return remaining seconds for this attempt, or ``None`` if unbounded."""
        return self._remaining_timeout()

    def is_cancelled(self) -> bool:
        """Return ``True`` when cancellation or timeout has been signaled."""
        return self._is_cancelled()

    def __reduce__(self) -> tuple[Any, ...]:
        return (NodeContext, (self.path, self.attempt))


@dataclass(frozen=True, slots=True)
class FlowContext:
    """Read-only workflow execution context exposed by :func:`current_flow`."""

    run_id: str
    name: str
    node: NodeContext
    metadata: Mapping[str, Any] = EMPTY_MAPPING
    _resources: Mapping[str, Any] = field(
        default=EMPTY_MAPPING, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", freeze_mapping(self.metadata))
        object.__setattr__(
            self, "_resources", freeze_mapping(self._resources, recursive=False)
        )

    def resource(self, key: str) -> Any:
        """Look up a configured resource by ``key``, raising ``KeyError`` if absent."""
        return self._resources[key]


_CURRENT_FLOW: ContextVar[FlowContext | None] = ContextVar(
    "streamlet_current_flow", default=None
)


def current_flow() -> FlowContext:
    """Return the active :class:`FlowContext` inside a running ``@node``."""
    ctx = _CURRENT_FLOW.get()
    if ctx is None:
        raise LookupError("current_flow() may only be called inside a running @node")
    return ctx


@contextmanager
def use_flow_context(ctx: FlowContext) -> Iterator[FlowContext]:
    """Mount ``ctx`` as the active :func:`current_flow` for the enclosed block."""
    token = _CURRENT_FLOW.set(ctx)
    try:
        yield ctx
    finally:
        _CURRENT_FLOW.reset(token)
