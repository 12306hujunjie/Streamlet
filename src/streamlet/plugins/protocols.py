"""Layer 6a: Plugin protocols, ExtensionContext, and serializer re-exports."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from streamlet import _helpers
from streamlet._context import NO_PIPE, NextCall, NodeCall
from streamlet._results import ErrorRecord
from streamlet.executors import NodeExecutor as NodeExecutor
from streamlet.nodes import Extension
from streamlet.serializers import dumps as dumps
from streamlet.serializers import loads as loads

# --- Extension Context & Child Evaluator ---


class ChildEvaluator(Protocol):
    """Protocol for ``ExtensionContext.eval_child`` child-flow evaluation callback."""

    async def __call__(self, index: int, pipe_override: Any = NO_PIPE) -> Any:
        """Evaluate child ``index`` with optional ``pipe_override``."""


@dataclass(frozen=True, slots=True)
class ExtensionContext:
    """Context supplied to an :class:`ExtensionHandler` for an :class:`Extension`."""

    node: Extension
    node_path: str
    run_id: str
    flow_name: str
    pipe: Any
    has_pipe: bool
    entry_args: tuple[Any, ...]
    entry_kwargs: Mapping[str, Any]
    metadata: Mapping[str, Any]
    resources: Mapping[str, Any]
    eval_child: ChildEvaluator = field(repr=False, compare=False)
    structure_hash: str = ""
    active_error: ErrorRecord | None = None
    _remaining_timeout: Callable[[], float | None] | None = field(
        default=None, repr=False, compare=False
    )
    _is_cancelled: Callable[[], bool] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "entry_args", tuple(self.entry_args))
        object.__setattr__(
            self,
            "entry_kwargs",
            _helpers.freeze_mapping(self.entry_kwargs, recursive=False),
        )
        object.__setattr__(self, "metadata", _helpers.freeze_mapping(self.metadata))
        object.__setattr__(
            self,
            "resources",
            _helpers.freeze_mapping(self.resources, recursive=False),
        )

    def remaining_timeout(self) -> float | None:
        """Return remaining workflow timeout in seconds, or ``None`` if unbounded."""
        if self._remaining_timeout is None:
            return None
        return self._remaining_timeout()

    def is_cancelled(self) -> bool:
        """Return ``True`` when an enclosing cancellation or timeout scope fired."""
        if self._is_cancelled is None:
            return False
        return self._is_cancelled()


# --- Plugin Structural Protocols ---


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
    """Evaluate custom :class:`~streamlet.nodes.Extension` nodes inside a runner.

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
        """Evaluate the extension node described by ``ctx``."""


__all__ = [
    "ChildEvaluator",
    "ExtensionContext",
    "ExtensionHandler",
    "Middleware",
    "NodeExecutor",
    "dumps",
    "loads",
]
