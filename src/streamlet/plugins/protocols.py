"""Layer 6a: Middleware structural protocol and companion re-exports."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from streamlet._context import NextCall, NodeCall
from streamlet.executors import NodeExecutor as NodeExecutor
from streamlet.serializers import dumps as dumps
from streamlet.serializers import loads as loads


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


__all__ = [
    "Middleware",
    "NodeExecutor",
    "dumps",
    "loads",
]
