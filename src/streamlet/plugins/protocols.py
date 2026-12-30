"""Layer 4c: Four structural plugin protocols (no base-class inheritance needed)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from streamlet._helpers import EMPTY_MAPPING
from streamlet.compiler import CompiledFlow
from streamlet.plugins.context import ExtensionContext, NextCall, NodeCall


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


@runtime_checkable
class NodeExecutor(Protocol):
    """Execute leaf node invocations matched by capability ``tags``.

    Structural ``Protocol``: no base class inheritance is required (optional
    explicit inheritance lets ``mypy``/IDEs verify signatures at definition
    time). Implement as a class and register via ``Runtime(executors=[...])``
    or ``Runtime(default_executor=...)``.

    Required members:
        - ``tags`` property returning ``frozenset[str]`` (or ``set[str]``).
          Executors registered in ``Runtime(executors=...)`` must advertise a
          non-empty tag set; use ``default_executor=`` for an untagged fallback.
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


@runtime_checkable
class Middleware(Protocol):
    """Layered interceptor wrapping leaf node execution.

    Structural ``Protocol``: no base class inheritance is required (optional
    explicit inheritance lets ``mypy``/IDEs verify signatures at definition
    time). Implement either as an ``async def mw(call, call_next)`` function
    (recommended when stateless) or as a class defining
    ``async def __call__(self, call: NodeCall, call_next: NextCall) -> Any``.
    Register via ``Runtime(middlewares=default_middlewares(...))`` or
    ``Runtime(middlewares=[...])``.

    Note:
        ``@runtime_checkable`` only verifies attribute names at runtime; it
        does not check ``async`` or parameter signatures. Run ``mypy --strict``
        to validate conformance statically.
    """

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Intercept ``call`` and delegate downstream via ``call_next``."""


@runtime_checkable
class ExtensionHandler(Protocol):
    """Evaluate custom :class:`~streamlet.steps.CustomStep` nodes inside a runner.

    Structural ``Protocol``: no base class inheritance is required (optional
    explicit inheritance lets ``mypy``/IDEs verify signatures at definition
    time). Implement either as an ``async def handler(ctx)`` function
    (recommended when stateless) or as a class defining
    ``async def __call__(self, ctx: ExtensionContext) -> Any``.
    Register via ``Runtime(extensions={kind: handler})``.

    Note:
        ``@runtime_checkable`` only verifies attribute names at runtime; it
        does not check ``async`` or parameter signatures. Run ``mypy --strict``
        to validate conformance statically.
    """

    async def __call__(self, ctx: ExtensionContext) -> Any:
        """Evaluate the custom step described by ``ctx``."""


__all__ = [
    "ExtensionHandler",
    "FlowRunner",
    "Middleware",
    "NodeExecutor",
]
