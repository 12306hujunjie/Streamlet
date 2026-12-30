"""Layer 5a: Structural NodeExecutor protocol for pluggable node execution."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from streamlet._context import NodeCall


@runtime_checkable
class NodeExecutor(Protocol):
    """Execute leaf node invocations matched by capability ``tags``.

    Structural ``Protocol``: no base class inheritance is required (optional
    explicit inheritance lets ``mypy``/IDEs verify signatures at definition
    time). Implement as a class and register via ``Runtime(executors=...)``
    or ``Runtime(default_executor=...)``.

    Required members:
        - ``tags`` property returning ``frozenset[str]`` (or ``set[str]``).
          Executors registered in ``Runtime(executors=...)`` must advertise a
          non-empty tag set (may include ``"*"`` for wildcard routing over
          tagged nodes); use ``default_executor=`` for an untagged fallback.
        - ``async def execute(self, call: NodeCall) -> Any``

    Note:
        ``@runtime_checkable`` only verifies attribute names at runtime; it
        does not check ``async`` or parameter signatures. Run ``mypy --strict``
        to validate conformance statically.
    """

    @property
    def tags(self) -> frozenset[str]:
        """Capability tags advertised by this executor."""

    async def execute(self, call: NodeCall) -> Any:
        """Execute a single leaf task attempt."""


__all__ = ["NodeExecutor"]
