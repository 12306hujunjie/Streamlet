"""Read-only execution context accessible inside running workflow nodes.

This L1 microkernel module uses only ``contextvars`` and
:class:`types.MappingProxyType` from the Python standard library to provide
isolated, read-only flow and node execution context via :func:`current_flow`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

__all__ = [
    "FlowContext",
    "NodeContext",
    "bind_flow_context",
    "current_flow",
    "reset_flow_context",
    "use_flow_context",
]

_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})


def _no_timeout() -> float | None:
    """Default remaining-timeout provider returning ``None``."""
    return None


def _not_cancelled() -> bool:
    """Default cancellation provider returning ``False``."""
    return False


@dataclass(frozen=True, slots=True)
class NodeContext:
    """Read-only per-attempt context for the currently executing node.

    Attributes:
        path: Canonical escaped step path of the active node.
        attempt: 1-based execution attempt counter.
        remaining_timeout_fn: Callback returning remaining seconds for this
            attempt, or ``None`` if unbounded.
        is_cancelled_fn: Callback returning ``True`` when cooperative
            cancellation has been requested for this attempt.
    """

    path: str
    attempt: int = 1
    remaining_timeout_fn: Callable[[], float | None] = field(
        default=_no_timeout,
        repr=False,
        compare=False,
    )
    is_cancelled_fn: Callable[[], bool] = field(
        default=_not_cancelled,
        repr=False,
        compare=False,
    )

    def remaining_timeout(self) -> float | None:
        """Return remaining timeout in seconds for the current attempt, or ``None``."""
        return self.remaining_timeout_fn()

    def is_cancelled(self) -> bool:
        """Return ``True`` if cooperative cancellation was requested."""
        return self.is_cancelled_fn()


@dataclass(frozen=True, slots=True)
class FlowContext:
    """Read-only workflow execution context exposed by :func:`current_flow`.

    Attributes:
        run_id: Unique identifier of the active workflow run.
        name: Logical name of the active workflow.
        node: Per-attempt execution context for the active node.
        metadata: Read-only run-level metadata mapping.
        resources: Read-only mapping of injected runtime or worker resources.
    """

    run_id: str
    name: str
    node: NodeContext
    metadata: Mapping[str, Any] = _EMPTY_MAPPING
    resources: Mapping[str, Any] = field(
        default=_EMPTY_MAPPING,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, MappingProxyType):
            object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        if not isinstance(self.resources, MappingProxyType):
            object.__setattr__(
                self, "resources", MappingProxyType(dict(self.resources))
            )

    def resource(self, key: str) -> Any:
        """Return the configured resource registered under ``key``.

        Args:
            key: Resource identifier configured on the Runtime or WorkerEnv.

        Returns:
            The resource object registered under ``key``.

        Raises:
            KeyError: If no resource is registered for ``key``.
        """
        if key not in self.resources:
            raise KeyError(f"Resource {key!r} is not configured in FlowContext")
        return self.resources[key]


_CURRENT_FLOW: ContextVar[FlowContext | None] = ContextVar(
    "streamlet_current_flow",
    default=None,
)


def current_flow() -> FlowContext:
    """Return the active :class:`FlowContext` for the current execution scope.

    Returns:
        The bound :class:`FlowContext`.

    Raises:
        LookupError: If invoked outside an active node execution scope.
    """
    ctx = _CURRENT_FLOW.get()
    if ctx is None:
        raise LookupError(
            "No active FlowContext; current_flow() can only be called "
            "inside an executing node."
        )
    return ctx


def bind_flow_context(ctx: FlowContext) -> Token[FlowContext | None]:
    """Bind ``ctx`` into the current contextvar scope and return its reset token."""
    return _CURRENT_FLOW.set(ctx)


def reset_flow_context(token: Token[FlowContext | None]) -> None:
    """Restore the previous flow context from a :func:`bind_flow_context` token."""
    _CURRENT_FLOW.reset(token)


@contextmanager
def use_flow_context(ctx: FlowContext) -> Iterator[FlowContext]:
    """Bind ``ctx`` as the active flow context for the duration of a ``with`` block.

    Args:
        ctx: Flow context to activate.

    Yields:
        The bound :class:`FlowContext`.
    """
    token = bind_flow_context(ctx)
    try:
        yield ctx
    finally:
        reset_flow_context(token)
