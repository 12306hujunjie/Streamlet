"""Immutable algebraic DAG AST, deterministic step paths, and topology digest.

This L1 microkernel module defines the 11 frozen AST node types,
:class:`NodeSpec`, :class:`RetryPolicy`, :class:`OutputRef`, the
:data:`Error` sentinel, :class:`ExprDescriptor`, bijective percent-encoding
``step_path`` helpers, :func:`topology_digest`, :func:`walk_expr`, and a
Python 3.10–3.14 safe signature inspection helper.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Final, TypeAlias
from urllib.parse import quote, unquote

from streamlet.exceptions import WiringError

__all__ = [
    "PATH_CATCH_DEFAULT",
    "PATH_CATCH_TRY",
    "PATH_FLOW_RESULT",
    "PATH_ROUTE_DECISION",
    "PATH_ROUTE_DEFAULT",
    "PATH_SAFE",
    "PATH_SUBFLOW",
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
    "StepPath",
    "Wait",
    "catch_handler_segment",
    "escape_path_token",
    "flatten_seq",
    "format_step_path",
    "inspect_signature",
    "iter_children",
    "loop_segment",
    "map_segment",
    "named_segment",
    "node_segment",
    "par_segment",
    "parse_step_path",
    "route_branch_segment",
    "seq_segment",
    "topology_digest",
    "unescape_path_token",
    "wait_segment",
    "walk_expr",
]

_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})

StepPath: TypeAlias = tuple[str, ...]

PATH_ROUTE_DECISION: Final[str] = "$route"
PATH_ROUTE_DEFAULT: Final[str] = "r*"
PATH_CATCH_TRY: Final[str] = "try"
PATH_CATCH_DEFAULT: Final[str] = "fb*"
PATH_SAFE: Final[str] = "safe"
PATH_SUBFLOW: Final[str] = "$sub"
PATH_FLOW_RESULT: Final[str] = "$flow_result"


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


def escape_path_token(value: str) -> str:
    """Percent-encode a user identifier into a collision-free step-path token.

    Preserves RFC 3986 unreserved ASCII characters (``A-Z``, ``a-z``, ``0-9``,
    ``-``, ``_``, ``.``, ``~``) and UTF-8 percent-encodes all other characters
    (including ``/``, ``%``, ``[``, ``]``, ``@``, ``$``, whitespace, and
    Unicode). Strictly bijective with :func:`unescape_path_token`.
    """
    return quote(value, safe="-_.~", encoding="utf-8")


def unescape_path_token(token: str) -> str:
    """Decode a percent-encoded token produced by :func:`escape_path_token`."""
    return unquote(token, encoding="utf-8", errors="strict")


def _indexed_segment(prefix: str, index: int) -> str:
    if index < 0:
        raise ValueError(f"Step path index must be >= 0, got {index}")
    return f"{prefix}{index}"


def seq_segment(index: int) -> str:
    """Return the step-path segment for ``Seq`` step ``index`` (``s{index}``)."""
    return _indexed_segment("s", index)


def par_segment(index: int) -> str:
    """Return the step-path segment for ``Par`` branch ``index`` (``p{index}``)."""
    return _indexed_segment("p", index)


def map_segment(index: int) -> str:
    """Return the step-path segment for ``Map`` item ``index`` (``m{index}``)."""
    return _indexed_segment("m", index)


def loop_segment(index: int) -> str:
    """Return the step-path segment for ``Loop`` iteration ``index`` (``i{index}``)."""
    return _indexed_segment("i", index)


def route_branch_segment(index: int) -> str:
    """Return the step-path segment for ``Route`` branch ``index`` (``r{index}``)."""
    return _indexed_segment("r", index)


def catch_handler_segment(index: int) -> str:
    """Return the step-path segment for ``Catch`` handler ``index`` (``fb{index}``)."""
    return _indexed_segment("fb", index)


def named_segment(alias: str) -> str:
    """Return the escaped step-path segment for ``Named`` (``n[{alias}]``)."""
    return f"n[{escape_path_token(alias)}]"


def wait_segment(key: str) -> str:
    """Return the escaped step-path segment for ``Wait`` (``wait[{key}]``)."""
    return f"wait[{escape_path_token(key)}]"


def node_segment(name: str) -> str:
    """Return the escaped step-path segment for ``NodeExpr`` (``@{name}``)."""
    return f"@{escape_path_token(name)}"


def format_step_path(segments: StepPath) -> str:
    """Render an internal ``StepPath`` tuple as a canonical ``/``-delimited string.

    Args:
        segments: Tuple of non-empty ``/``-free path segments.

    Returns:
        Canonical rendered path (``"/"`` when ``segments`` is empty).

    Raises:
        ValueError: If any segment is empty or contains ``"/"``.
    """
    if not segments:
        return "/"
    for segment in segments:
        if not segment or "/" in segment:
            raise ValueError(
                f"Step path segment must be non-empty and '/'-free, got {segment!r}"
            )
    return "/" + "/".join(segments)


def parse_step_path(rendered: str) -> StepPath:
    """Parse a canonical ``/``-delimited step path back into its segment tuple.

    Args:
        rendered: Canonical path produced by :func:`format_step_path`.

    Returns:
        Tuple of path segments (empty tuple for ``"/"``).

    Raises:
        ValueError: If ``rendered`` does not start with ``"/"`` or has empty
            segments.
    """
    if rendered == "/":
        return ()
    if not rendered.startswith("/"):
        raise ValueError(f"Step path must start with '/', got {rendered!r}")
    parts = rendered[1:].split("/")
    if any(not part for part in parts):
        raise ValueError(f"Step path contains an empty segment: {rendered!r}")
    return tuple(parts)


def _children_empty(_expr: Any) -> tuple[Expr, ...]:
    return ()


def _children_bind(expr: Bind) -> tuple[Expr, ...]:
    return (expr.expr,)


def _children_seq(expr: Seq) -> tuple[Expr, ...]:
    return expr.steps


def _children_par(expr: Par) -> tuple[Expr, ...]:
    return expr.branches


def _children_map(expr: Map) -> tuple[Expr, ...]:
    return (expr.body,)


def _children_route(expr: Route) -> tuple[Expr, ...]:
    branches = tuple(branch for _, branch in expr.branches)
    if expr.default is None:
        return branches
    return (*branches, expr.default)


def _children_catch(expr: Catch) -> tuple[Expr, ...]:
    handlers = tuple(handler for _, handler in expr.handlers)
    if expr.default is None:
        return (expr.primary, *handlers)
    return (expr.primary, *handlers, expr.default)


def _children_safe(expr: Safe) -> tuple[Expr, ...]:
    return (expr.expr,)


def _children_loop(expr: Loop) -> tuple[Expr, ...]:
    return (expr.body,)


def _children_named(expr: Named) -> tuple[Expr, ...]:
    return (expr.expr,)


_CHILD_EXTRACTORS: Final[dict[type[Any], Callable[[Any], tuple[Expr, ...]]]] = {
    NodeExpr: _children_empty,
    Bind: _children_bind,
    Seq: _children_seq,
    Par: _children_par,
    Map: _children_map,
    Route: _children_route,
    Catch: _children_catch,
    Safe: _children_safe,
    Loop: _children_loop,
    Wait: _children_empty,
    Named: _children_named,
}


def iter_children(expr: Expr) -> tuple[Expr, ...]:
    """Return the immediate child expressions of ``expr`` in canonical order."""
    return _CHILD_EXTRACTORS[type(expr)](expr)


def walk_expr(expr: Expr) -> Iterator[Expr]:
    """Yield ``expr`` and all descendant AST nodes in pre-order depth-first order."""
    stack: list[Expr] = [expr]
    while stack:
        current = stack.pop()
        yield current
        children = iter_children(current)
        if children:
            stack.extend(reversed(children))


def _canonical_route_key(key: Any) -> Any:
    """Encode a route key into a deterministic JSON-serializable marker."""
    if isinstance(key, Enum):
        enum_type = type(key)
        return [
            "enum",
            f"{enum_type.__module__}.{enum_type.__qualname__}",
            _canonical_route_key(key.value),
        ]
    if key is None or isinstance(key, (bool, int, float, str)):
        return [type(key).__name__, key]
    if isinstance(key, tuple):
        return ["tuple", [_canonical_route_key(item) for item in key]]
    key_type = type(key)
    return ["other", f"{key_type.__module__}.{key_type.__qualname__}", str(key)]


def _canonical_bound_value(value: Any) -> Any:
    """Encode a bound argument structurally without hashing arbitrary values."""
    if value is Error:
        return ["error"]
    if isinstance(value, OutputRef):
        return ["ref", _canonical_expr(value.target)]
    return ["value"]


def _type_marker(obj: Any) -> str | None:
    if obj is None:
        return None
    if isinstance(obj, type):
        return f"{obj.__module__}.{obj.__qualname__}"
    return repr(obj)


def _canonical_node(expr: NodeExpr) -> Any:
    return ["node", expr.spec.id, expr.spec.name, expr.spec.void]


def _canonical_bind(expr: Bind) -> Any:
    args = [_canonical_bound_value(arg) for arg in expr.args]
    kwargs = [
        [key, _canonical_bound_value(expr.kwargs[key])] for key in sorted(expr.kwargs)
    ]
    return ["bind", _canonical_expr(expr.expr), args, kwargs]


def _canonical_seq(expr: Seq) -> Any:
    return ["seq", [_canonical_expr(step) for step in expr.steps]]


def _canonical_par(expr: Par) -> Any:
    return ["par", [_canonical_expr(branch) for branch in expr.branches]]


def _canonical_map(expr: Map) -> Any:
    return ["map", _canonical_expr(expr.body)]


def _canonical_route(expr: Route) -> Any:
    branches = [
        [_canonical_route_key(key), _canonical_expr(branch)]
        for key, branch in expr.branches
    ]
    default = None if expr.default is None else _canonical_expr(expr.default)
    return ["route", branches, default]


def _canonical_catch(expr: Catch) -> Any:
    handlers = [
        [f"{exc.__module__}.{exc.__qualname__}", _canonical_expr(handler)]
        for exc, handler in expr.handlers
    ]
    default = None if expr.default is None else _canonical_expr(expr.default)
    return ["catch", _canonical_expr(expr.primary), handlers, default]


def _canonical_safe(expr: Safe) -> Any:
    return ["safe", _canonical_expr(expr.expr)]


def _callable_marker(fn: Callable[..., Any]) -> str:
    """Return a deterministic qualified name marker for any callable."""
    mod = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if isinstance(mod, str) and isinstance(qualname, str):
        return f"{mod}.{qualname}"
    fn_type = type(fn)
    return f"{fn_type.__module__}.{fn_type.__qualname__}"


def _canonical_loop(expr: Loop) -> Any:
    until_name = None if expr.until is None else _callable_marker(expr.until)
    return ["loop", _canonical_expr(expr.body), expr.max_steps, until_name]


def _canonical_wait(expr: Wait) -> Any:
    return ["wait", expr.key, _type_marker(expr.schema)]


def _canonical_named(expr: Named) -> Any:
    return ["named", expr.alias, _canonical_expr(expr.expr)]


_CANONICALIZERS: Final[dict[type[Any], Callable[[Any], Any]]] = {
    NodeExpr: _canonical_node,
    Bind: _canonical_bind,
    Seq: _canonical_seq,
    Par: _canonical_par,
    Map: _canonical_map,
    Route: _canonical_route,
    Catch: _canonical_catch,
    Safe: _canonical_safe,
    Loop: _canonical_loop,
    Wait: _canonical_wait,
    Named: _canonical_named,
}


def _canonical_expr(expr: Expr) -> Any:
    return _CANONICALIZERS[type(expr)](expr)


def topology_digest(expr: Expr) -> str:
    """Compute a deterministic SHA-256 digest of workflow topology and node IDs.

    Excludes runtime tuning parameters (``retry``, ``timeout_s``, ``tags``,
    ``meta``, ``validate``, ``Map.concurrency``, and ``Wait.timeout_s``) so
    operational tuning does not invalidate in-flight persisted runs.

    Args:
        expr: Root AST expression to digest.

    Returns:
        64-character lowercase hexadecimal SHA-256 digest.
    """
    encoded = json.dumps(
        _canonical_expr(expr),
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
