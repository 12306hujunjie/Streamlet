"""Layer 6a: Four structural plugin protocols, ExtensionContext, and cloudpickle."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, cast, runtime_checkable

import cloudpickle

from streamlet import _helpers
from streamlet._context import NO_PIPE, NextCall, NodeCall
from streamlet._helpers import EMPTY_MAPPING
from streamlet._results import ErrorRecord
from streamlet.nodes import CompiledFlow, Extension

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


# --- Four Structural Plugin Protocols ---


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
    time). Implement as a class and register via ``Runtime(executors=...)``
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


# --- Serialization Facade ---


def dumps(obj: Any) -> bytes:
    """Serialize ``obj`` (including closures, lambdas, and ``@node`` specs)."""
    return cast(bytes, cloudpickle.dumps(obj))


def loads(data: bytes) -> Any:
    """Deserialize bytes produced by :func:`dumps`."""
    return cloudpickle.loads(data)


__all__ = [
    "ChildEvaluator",
    "ExtensionContext",
    "ExtensionHandler",
    "FlowRunner",
    "Middleware",
    "NodeExecutor",
    "dumps",
    "loads",
]
