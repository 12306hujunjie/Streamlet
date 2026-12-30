"""Layer 7a: Structural FlowRunner protocol for whole-graph execution."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from streamlet._helpers import EMPTY_MAPPING
from streamlet.nodes import CompiledFlow


@runtime_checkable
class FlowRunner(Protocol):
    """Execute an entire compiled workflow.

    Structural ``Protocol``: no base class inheritance is required (optional
    explicit inheritance lets ``mypy``/IDEs verify signatures at definition
    time). Implement as a class and register via ``Runtime(runner=...)``.

    Required method:
        ``async def arun(self, compiled, args=(), kwargs=EMPTY_MAPPING, *,
        run_id=None, flow_name=None, metadata=EMPTY_MAPPING,
        flow_timeout=None) -> Any``

    Note:
        ``@runtime_checkable`` only verifies attribute names at runtime; it
        does not check ``async`` or parameter signatures. Run ``mypy --strict``
        to validate conformance statically.
    """

    async def arun(
        self,
        compiled: CompiledFlow,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] = EMPTY_MAPPING,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] = EMPTY_MAPPING,
        flow_timeout: float | None = None,
    ) -> Any:
        """Execute ``compiled`` asynchronously and return its final value."""


__all__ = ["FlowRunner"]
