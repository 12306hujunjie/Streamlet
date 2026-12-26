"""Frozen AST node types, ``NodeSpec``, ``RetryPolicy``, and signature helper."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, TypeAlias

from streamlet.exceptions import WiringError

__all__ = [
    "Bind",
    "Catch",
    "Error",
    "ErrorSentinel",
    "Expr",
    "ExprDescriptor",
    "Loop",
    "Map",
    "Named",
    "NodeExpr",
    "NodeSpec",
    "OutputRef",
    "Par",
    "RetryPolicy",
    "Route",
    "Safe",
    "Seq",
    "Wait",
    "flatten_seq",
    "inspect_signature",
]

_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})


def inspect_signature(fn: Callable[..., Any]) -> inspect.Signature:
    """Inspect a callable's signature safely across Python 3.10–3.14.

    On Python 3.14+ (PEP 649), uses ``annotationlib.Format.FORWARDREF`` so
    unresolved forward references do not fail signature inspection. Never
    invokes ``typing.get_type_hints()`` or captures call stack frames.

    Args:
        fn: Callable to inspect.

    Returns:
        The inspected :class:`inspect.Signature`.
    """
    if sys.version_info >= (3, 14):
        import annotationlib

        return inspect.signature(
            fn,
            annotation_format=annotationlib.Format.FORWARDREF,
        )
    else:
        return inspect.signature(fn)


def _validate_exc_types(
    exc_types: tuple[type[BaseException], ...],
    *,
    field_name: str,
    error_cls: type[Exception],
) -> None:
    """Verify a non-empty tuple contains only exception classes."""
    if not exc_types:
        raise error_cls(f"{field_name} must not be empty")
    for exc_type in exc_types:
        if not (isinstance(exc_type, type) and issubclass(exc_type, BaseException)):
            raise error_cls(
                f"{field_name} entries must be exception classes, got {exc_type!r}"
            )


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Declarative retry and exponential backoff policy for a node.

    Attributes:
        max_attempts: Maximum total attempts including the initial run (>= 1).
        backoff_s: Initial backoff delay in seconds before the first retry (>= 0).
        backoff_factor: Exponential backoff multiplier (>= 1.0).
        max_backoff_s: Maximum delay cap in seconds between attempts (>= 0).
        max_duration: Optional total duration budget in seconds across all
            attempts and backoff sleeps (> 0).
        retry_on: Exception classes eligible for retry.
        jitter: Fractional jitter ratio in ``[0.0, 1.0]``.
    """

    max_attempts: int = 3
    backoff_s: float = 0.1
    backoff_factor: float = 2.0
    max_backoff_s: float = 30.0
    max_duration: float | None = None
    retry_on: tuple[type[BaseException], ...] = (Exception,)
    jitter: float = 0.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {self.max_attempts}")
        if self.backoff_s < 0:
            raise ValueError(f"backoff_s must be >= 0, got {self.backoff_s}")
        if self.backoff_factor < 1.0:
            raise ValueError(
                f"backoff_factor must be >= 1.0, got {self.backoff_factor}"
            )
        if self.max_backoff_s < 0:
            raise ValueError(f"max_backoff_s must be >= 0, got {self.max_backoff_s}")
        if self.max_duration is not None and self.max_duration <= 0:
            raise ValueError(f"max_duration must be > 0, got {self.max_duration}")
        if not (0.0 <= self.jitter <= 1.0):
            raise ValueError(f"jitter must be within [0.0, 1.0], got {self.jitter}")
        _validate_exc_types(self.retry_on, field_name="retry_on", error_cls=ValueError)


@dataclass(frozen=True, slots=True)
class NodeSpec:
    """Immutable specification of a leaf workflow node.

    Attributes:
        id: Globally unique deterministic identifier for this node.
        name: Display and step-path segment name.
        fn: Underlying Python callable (sync or async).
        is_async: Whether ``fn`` is an async coroutine function.
        retry: Optional retry policy for this node.
        timeout_s: Optional per-attempt timeout in seconds (> 0).
        validate: Optional override for Pydantic input/output validation.
        void: When ``True``, validates return annotation (if any) then clears
            the pipeline output.
        tags: Immutable tag set attached to this node.
        meta: Read-only metadata mapping attached to this node.
        spawns: Declared AST expressions that this node may dynamically spawn.
    """

    id: str
    name: str
    fn: Callable[..., Any]
    is_async: bool
    retry: RetryPolicy | None = None
    timeout_s: float | None = None
    validate: bool | None = None
    void: bool = False
    tags: frozenset[str] = frozenset()
    meta: Mapping[str, Any] = _EMPTY_MAPPING
    spawns: tuple[Expr, ...] = ()

    def __post_init__(self) -> None:
        if not self.id:
            raise WiringError("NodeSpec id must be a non-empty string")
        if not self.name:
            raise WiringError("NodeSpec name must be a non-empty string")
        if self.timeout_s is not None and self.timeout_s <= 0:
            raise WiringError(f"NodeSpec timeout_s must be > 0, got {self.timeout_s}")
        if not isinstance(self.meta, MappingProxyType):
            object.__setattr__(self, "meta", MappingProxyType(dict(self.meta)))


class ErrorSentinel:
    """Singleton placeholder replaced with the active ``ErrorRecord`` in ``Catch``."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "Error"

    def __reduce__(self) -> str:
        return "Error"


Error: Final[ErrorSentinel] = ErrorSentinel()


@dataclass(frozen=True, slots=True)
class ExprDescriptor:
    """Pure-data portable descriptor of a dynamically spawned AST expression.

    Attributes:
        kind: Root AST kind tag (for example ``"node"`` or ``"seq"``).
        payload: JSON-safe nested descriptor payload interpreted by a ``Codec``.
        topology_digest: Deterministic digest of the described expression.
        version: Descriptor schema version (>= 1).
    """

    kind: str
    payload: Any
    topology_digest: str = ""
    version: int = 1

    def __post_init__(self) -> None:
        if not self.kind:
            raise WiringError("ExprDescriptor kind must be a non-empty string")
        if self.version < 1:
            raise WiringError(
                f"ExprDescriptor version must be >= 1, got {self.version}"
            )


@dataclass(frozen=True, slots=True)
class NodeExpr:
    """AST leaf node referencing a :class:`NodeSpec`."""

    spec: NodeSpec


@dataclass(frozen=True, slots=True)
class Bind:
    """AST node binding positional and keyword arguments onto an entry layer."""

    expr: Expr
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = _EMPTY_MAPPING

    def __post_init__(self) -> None:
        if not isinstance(self.kwargs, MappingProxyType):
            object.__setattr__(self, "kwargs", MappingProxyType(dict(self.kwargs)))


@dataclass(frozen=True, slots=True)
class Seq:
    """AST sequential pipeline with automatic associative flattening."""

    steps: tuple[Expr, ...]

    def __post_init__(self) -> None:
        flat: list[Expr] = []
        for step in self.steps:
            if isinstance(step, Seq):
                flat.extend(step.steps)
            else:
                flat.append(step)
        if not flat:
            raise WiringError("Seq requires at least one step")
        object.__setattr__(self, "steps", tuple(flat))


@dataclass(frozen=True, slots=True)
class Par:
    """AST parallel fan-out returning a tuple of branch results."""

    branches: tuple[Expr, ...]

    def __post_init__(self) -> None:
        if not self.branches:
            raise WiringError("Par requires at least one branch")


@dataclass(frozen=True, slots=True)
class Map:
    """AST dynamic fan-out applying ``body`` over an iterable."""

    body: Expr
    concurrency: int | None = None

    def __post_init__(self) -> None:
        if self.concurrency is not None and self.concurrency < 1:
            raise WiringError(f"Map concurrency must be >= 1, got {self.concurrency}")


@dataclass(frozen=True, slots=True)
class Route:
    """AST conditional branch table keyed by upstream pipeline output."""

    branches: tuple[tuple[Any, Expr], ...] = ()
    default: Expr | None = None

    def __post_init__(self) -> None:
        if not self.branches and self.default is None:
            raise WiringError("Route requires at least one branch or a default")


@dataclass(frozen=True, slots=True)
class Catch:
    """AST exception-handling node with typed handlers and optional default fallback."""

    primary: Expr
    handlers: tuple[tuple[type[BaseException], Expr], ...] = ()
    default: Expr | None = None

    def __post_init__(self) -> None:
        if not self.handlers and self.default is None:
            raise WiringError("Catch requires at least one handler or a default")
        if self.handlers:
            exc_types = tuple(exc_type for exc_type, _ in self.handlers)
            _validate_exc_types(
                exc_types, field_name="Catch.handlers", error_cls=WiringError
            )


@dataclass(frozen=True, slots=True)
class Safe:
    """AST node capturing normal returns or exceptions into a ``Result``."""

    expr: Expr


@dataclass(frozen=True, slots=True)
class Loop:
    """AST bounded loop node supporting fixed counts and predicate termination."""

    body: Expr
    max_steps: int
    until: Callable[[Any], bool] | None = None

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise WiringError(f"Loop max_steps must be >= 1, got {self.max_steps}")
        if self.until is not None and not callable(self.until):
            raise WiringError("Loop until predicate must be callable")


@dataclass(frozen=True, slots=True)
class Wait:
    """AST human-in-the-loop or external signal wait point."""

    key: str
    schema: Any | None = None
    timeout_s: float | None = None

    def __post_init__(self) -> None:
        if not self.key:
            raise WiringError("Wait key must be a non-empty string")
        if self.timeout_s is not None and self.timeout_s <= 0:
            raise WiringError(f"Wait timeout_s must be > 0, got {self.timeout_s}")


@dataclass(frozen=True, slots=True)
class Named:
    """AST lexical alias node enabling unambiguous ``.out`` references."""

    alias: str
    expr: Expr

    def __post_init__(self) -> None:
        if not self.alias:
            raise WiringError("Named alias must be a non-empty string")


Expr: TypeAlias = (
    NodeExpr | Bind | Seq | Par | Map | Route | Catch | Safe | Loop | Wait | Named
)


@dataclass(frozen=True, slots=True)
class OutputRef:
    """Lexical reference to the output of a ``NodeExpr``, ``Bind``, or ``Named``."""

    target: Expr

    def __post_init__(self) -> None:
        if not isinstance(self.target, (NodeExpr, Bind, Named)):
            raise WiringError(
                "OutputRef target must be a NodeExpr, Bind, or Named; "
                f"got {type(self.target).__name__}"
            )


def flatten_seq(*exprs: Expr) -> Expr:
    """Compose expressions sequentially with associative flattening.

    Args:
        *exprs: One or more AST expressions to compose in order.

    Returns:
        The sole expression if only one step remains after flattening,
        otherwise a flat :class:`Seq`.

    Raises:
        WiringError: If no expressions are supplied.
    """
    flat: list[Expr] = []
    for expr in exprs:
        if isinstance(expr, Seq):
            flat.extend(expr.steps)
        else:
            flat.append(expr)
    if not flat:
        raise WiringError("Seq requires at least one step")
    if len(flat) == 1:
        return flat[0]
    return Seq(steps=tuple(flat))
