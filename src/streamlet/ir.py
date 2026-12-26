"""Immutable algebraic Flow IR, deterministic step paths, and topology digest."""

from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import math
import secrets
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, fields
from typing import Any, Final, Literal, TypeAlias, TypeVar, cast
from urllib.parse import quote

from streamlet.exceptions import (
    FlowTimeoutError,
    InputValidationError,
    StreamletError,
    SyncAwaitableError,
    WiringError,
)

__all__ = [
    "EMPTY_MAPPING",
    "EXPR_TYPES",
    "PATH_CATCH_DEFAULT",
    "PATH_CATCH_TRY",
    "PATH_LOOP_WILDCARD",
    "PATH_MAP_WILDCARD",
    "PATH_ROUTE_DECISION",
    "PATH_ROUTE_DEFAULT",
    "PATH_SAFE",
    "PATH_SUBFLOW",
    "Bind",
    "Catch",
    "Error",
    "ErrorSentinel",
    "Expr",
    "ExtExpr",
    "FrozenDict",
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
    "catch_handler_segment",
    "ext_segment",
    "extract_subflow_expr",
    "flatten_seq",
    "format_step_path",
    "freeze_mapping",
    "inspect_signature",
    "iter_children_with_segments",
    "loop_segment",
    "map_segment",
    "named_segment",
    "node_segment",
    "normalize_tags",
    "par_segment",
    "parse_step_path",
    "resolve_callable_ref",
    "route_branch_segment",
    "seq_segment",
    "topology_digest",
    "validate_non_negative_finite",
    "validate_positive_finite",
    "validate_positive_int",
    "walk_expr",
]

_K = TypeVar("_K")
_V = TypeVar("_V")


def _freeze_nested_mappings(value: Any) -> Any:
    if isinstance(value, FrozenDict):
        return value
    if isinstance(value, Mapping):
        return FrozenDict(value)
    return value


def _freeze_ir_value(value: Any) -> Any:
    """Recursively freeze standard mutable containers inside IR config/meta."""
    if isinstance(value, FrozenDict):
        return FrozenDict({key: _freeze_ir_value(val) for key, val in value.items()})
    if isinstance(value, Mapping):
        return FrozenDict({key: _freeze_ir_value(val) for key, val in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_ir_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_ir_value(item) for item in value)
    if isinstance(value, bytearray):
        return bytes(value)
    return value


def _freeze_ir_mapping(mapping: Mapping[Any, Any] | None) -> FrozenDict[Any, Any]:
    """Deeply freeze mappings and nested lists/sets/bytearrays for IR config/meta."""
    if not mapping:
        return EMPTY_MAPPING
    return FrozenDict({key: _freeze_ir_value(val) for key, val in mapping.items()})


def _freeze_for_hash(value: Any) -> Any:
    """Produce a hashable representation preserving Python's ``a == b => hash`` rule."""
    if isinstance(value, Mapping):
        return (
            "__frozendict__",
            frozenset((key, _freeze_for_hash(val)) for key, val in value.items()),
        )
    if isinstance(value, list):
        return ("__list__", tuple(_freeze_for_hash(item) for item in value))
    if isinstance(value, tuple):
        return ("__tuple__", tuple(_freeze_for_hash(item) for item in value))
    if isinstance(value, (set, frozenset)):
        return ("__set__", frozenset(_freeze_for_hash(item) for item in value))
    if isinstance(value, bytearray):
        return bytes(value)
    try:
        hash(value)
    except TypeError:
        return ("__unhashable__",)
    return value


def _reconstruct_frozen_dict(data: dict[Any, Any]) -> FrozenDict[Any, Any]:
    instance: FrozenDict[Any, Any] = FrozenDict.__new__(FrozenDict)
    object.__setattr__(instance, "_data", data)
    return instance


class FrozenDict(Mapping[_K, _V]):
    """Immutable, hashable, pickle-safe read-only mapping.

    By default (``recursive=True``), nested ``Mapping`` values are recursively
    frozen into :class:`FrozenDict` instances at construction time so external
    dict mutations cannot leak in. Pass ``recursive=False`` when only the outer
    mapping container should be read-only while preserving exact user value
    types (such as ``dict`` / ``list`` arguments in ``Bind.kwargs``).
    """

    __slots__ = ("_data",)
    _data: dict[_K, _V]

    def __init__(
        self, data: Mapping[_K, _V] | None = None, *, recursive: bool = True
    ) -> None:
        frozen_items: dict[_K, _V] = {}
        if data:
            if recursive:
                for key, val in data.items():
                    frozen_items[key] = _freeze_nested_mappings(val)
            else:
                frozen_items.update(data)
        object.__setattr__(self, "_data", frozen_items)

    def __getitem__(self, key: _K) -> _V:
        return self._data[key]

    def __iter__(self) -> Iterator[_K]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"FrozenDict({self._data!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, FrozenDict):
            return self._data == other._data
        if isinstance(other, Mapping):
            return self._data == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(
            frozenset((key, _freeze_for_hash(val)) for key, val in self._data.items())
        )

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"FrozenDict is immutable: {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"FrozenDict is immutable: {name!r}")

    def __reduce__(self) -> tuple[Any, ...]:
        return (_reconstruct_frozen_dict, (dict(self._data),))


EMPTY_MAPPING: Final[FrozenDict[Any, Any]] = FrozenDict()
StepPath: TypeAlias = tuple[str, ...]

PATH_ROUTE_DECISION: Final[str] = "$route"
PATH_ROUTE_DEFAULT: Final[str] = "r*"
PATH_CATCH_TRY: Final[str] = "try"
PATH_CATCH_DEFAULT: Final[str] = "fb*"
PATH_SAFE: Final[str] = "safe"
PATH_SUBFLOW: Final[str] = "$sub"
PATH_MAP_WILDCARD: Final[str] = "m*"
PATH_LOOP_WILDCARD: Final[str] = "i*"

_HARD_NON_RETRYABLE: Final[tuple[type[BaseException], ...]] = (
    WiringError,
    InputValidationError,
    FlowTimeoutError,
    SyncAwaitableError,
)


def freeze_mapping(
    mapping: Mapping[Any, Any] | None, *, recursive: bool = True
) -> FrozenDict[Any, Any]:
    """Return an immutable, pickle-safe :class:`FrozenDict` copy of ``mapping``."""
    if not mapping:
        return EMPTY_MAPPING
    if isinstance(mapping, FrozenDict) and not recursive:
        return mapping
    if isinstance(mapping, FrozenDict) and all(
        not isinstance(val, Mapping) or isinstance(val, FrozenDict)
        for val in mapping.values()
    ):
        return mapping
    return FrozenDict(mapping, recursive=recursive)


def _require_non_empty(label: str, value: str) -> None:
    if not value or not value.strip():
        raise WiringError(f"{label} must be a non-empty string")


def validate_positive_int(name: str, value: Any) -> int:
    """Validate that ``value`` is a strict ``int >= 1`` (rejecting ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _validate_finite_float(name: str, value: Any, *, positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        numeric = float(value)
    except OverflowError:
        numeric = math.inf
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and numeric <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if not positive and numeric < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return numeric


def validate_non_negative_finite(name: str, value: Any) -> float:
    """Validate that ``value`` is a finite real number ``>= 0``."""
    return _validate_finite_float(name, value, positive=False)


def validate_positive_finite(name: str, value: Any) -> float:
    """Validate that ``value`` is a finite real number ``> 0``."""
    return _validate_finite_float(name, value, positive=True)


def _parse_tag(item: Any) -> str:
    if not isinstance(item, str):
        raise TypeError(f"each tag must be a str, got {type(item).__name__}")
    if not item.strip():
        raise ValueError("tag cannot be empty or whitespace-only")
    return item


def normalize_tags(tags: Iterable[str] | str | None) -> frozenset[str]:
    """Normalize a tag string or iterable of strings into a ``frozenset[str]``."""
    raw: Any = tags
    if raw is None:
        return frozenset()
    if isinstance(raw, str):
        return frozenset({_parse_tag(raw)})
    if isinstance(raw, (bytes, bytearray)) or not isinstance(raw, Iterable):
        raise TypeError(
            f"tags must be str/Iterable[str]/None, got {type(raw).__name__}"
        )
    return frozenset(_parse_tag(tag) for tag in raw)


def inspect_signature(fn: Callable[..., Any]) -> inspect.Signature:
    """Inspect ``fn``'s signature safely across Python 3.10–3.14."""
    if sys.version_info >= (3, 14):
        import annotationlib

        return inspect.signature(fn, annotation_format=annotationlib.Format.FORWARDREF)
    return inspect.signature(fn)


def _validate_exc_types(
    exc_types: Any, *, field_name: str, error_cls: type[Exception]
) -> None:
    if not isinstance(exc_types, tuple) or not exc_types:
        raise error_cls(f"{field_name} must be a non-empty tuple of Exception classes")
    for exc_type in exc_types:
        if not (isinstance(exc_type, type) and issubclass(exc_type, Exception)):
            raise error_cls(
                f"{field_name} must contain Exception classes: {exc_type!r}"
            )


def resolve_callable_ref(module: str, qualname: str) -> Callable[..., Any]:
    """Import ``(module, qualname)`` and unwrap ``Node.spec.fn`` when shadowed."""
    obj: Any = importlib.import_module(module)
    for attr in qualname.split("."):
        obj = getattr(obj, attr)
    spec = getattr(obj, "spec", None)
    if isinstance(spec, NodeSpec):
        return spec.fn
    if callable(obj):
        return cast(Callable[..., Any], obj)
    raise TypeError(f"Resolved {module}.{qualname} is not callable: {obj!r}")


def _callable_ref_matches(
    callable_ref: tuple[str, str], fn: Callable[..., Any]
) -> bool:
    """Return ``True`` only when ``callable_ref`` still resolves to ``fn`` itself."""
    try:
        resolved = resolve_callable_ref(*callable_ref)
    except Exception:
        return False
    return resolved is fn


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Declarative retry and capped exponential backoff policy."""

    max_attempts: int = 3
    backoff_s: float = 0.1
    backoff_factor: float = 2.0
    max_backoff_s: float = 30.0
    max_duration: float | None = None
    retry_on: tuple[type[Exception], ...] = (Exception,)
    jitter: float = 0.0

    def __post_init__(self) -> None:
        max_attempts = validate_positive_int("max_attempts", self.max_attempts)
        backoff_s = validate_non_negative_finite("backoff_s", self.backoff_s)
        backoff_factor = validate_positive_finite("backoff_factor", self.backoff_factor)
        if backoff_factor < 1.0:
            raise ValueError(f"backoff_factor must be >= 1.0, got {backoff_factor!r}")
        max_backoff_s = validate_non_negative_finite(
            "max_backoff_s", self.max_backoff_s
        )
        max_duration = (
            validate_positive_finite("max_duration", self.max_duration)
            if self.max_duration is not None
            else None
        )
        jitter = validate_non_negative_finite("jitter", self.jitter)
        if jitter > 1.0:
            raise ValueError(f"jitter must be within [0.0, 1.0], got {jitter!r}")
        _validate_exc_types(self.retry_on, field_name="retry_on", error_cls=ValueError)
        object.__setattr__(self, "max_attempts", max_attempts)
        object.__setattr__(self, "backoff_s", backoff_s)
        object.__setattr__(self, "backoff_factor", backoff_factor)
        object.__setattr__(self, "max_backoff_s", max_backoff_s)
        object.__setattr__(self, "max_duration", max_duration)
        object.__setattr__(self, "jitter", jitter)

    def should_retry(self, exc: BaseException) -> bool:
        """Return ``True`` when ``exc`` is eligible for another attempt."""
        if not isinstance(exc, Exception) or isinstance(exc, _HARD_NON_RETRYABLE):
            return False
        if isinstance(exc, StreamletError) and not exc.retryable:
            return any(
                exc_type is not StreamletError
                and issubclass(exc_type, StreamletError)
                and isinstance(exc, exc_type)
                for exc_type in self.retry_on
            )
        if getattr(exc, "retryable", None) is False:
            return False
        return isinstance(exc, self.retry_on)

    def compute_delay(self, attempt: int) -> float:
        """Compute bounded exponential backoff delay in seconds for ``attempt``."""
        if self.max_backoff_s == 0.0 or self.backoff_s == 0.0:
            return 0.0
        try:
            raw_delay = self.backoff_s * (self.backoff_factor ** max(0, attempt - 1))
        except OverflowError:
            raw_delay = self.max_backoff_s
        base_delay = min(raw_delay, self.max_backoff_s)
        if self.jitter > 0.0 and base_delay > 0.0:
            unit = secrets.randbelow(1_000_001) / 1_000_000.0
            scaled = base_delay * (1.0 + self.jitter * (2.0 * unit - 1.0))
            return min(max(0.0, scaled), self.max_backoff_s)
        return base_delay


def _reconstruct_node_spec(state: dict[str, Any]) -> NodeSpec:
    callable_ref = state.get("callable_ref")
    if callable_ref is not None and "fn" not in state:
        state["fn"] = resolve_callable_ref(*callable_ref)
    return NodeSpec(**state)


@dataclass(frozen=True, slots=True)
class NodeSpec:
    """Immutable, pickle-safe specification of a leaf workflow node."""

    id: str
    name: str
    fn: Callable[..., Any]
    is_async: bool
    tags: frozenset[str] = frozenset()
    retry: RetryPolicy | None = None
    timeout_s: float | None = None
    void: bool = False
    meta: Mapping[str, Any] = EMPTY_MAPPING
    callable_ref: tuple[str, str] | None = None

    def __post_init__(self) -> None:
        _require_non_empty("NodeSpec id", self.id)
        _require_non_empty("NodeSpec name", self.name)
        if self.timeout_s is not None:
            validated_timeout = validate_positive_finite("timeout_s", self.timeout_s)
            object.__setattr__(self, "timeout_s", validated_timeout)
        raw_tags: Any = self.tags
        if not isinstance(raw_tags, frozenset):
            object.__setattr__(self, "tags", normalize_tags(raw_tags))
        object.__setattr__(self, "meta", _freeze_ir_mapping(self.meta))

    def __deepcopy__(self, memo: dict[int, Any]) -> NodeSpec:
        copied = NodeSpec(
            id=self.id,
            name=self.name,
            fn=self.fn,
            is_async=self.is_async,
            tags=self.tags,
            retry=copy.deepcopy(self.retry, memo),
            timeout_s=self.timeout_s,
            void=self.void,
            meta=copy.deepcopy(self.meta, memo),
            callable_ref=self.callable_ref,
        )
        memo[id(self)] = copied
        return copied

    def __reduce__(self) -> tuple[Any, ...]:
        state = {
            spec_field.name: getattr(self, spec_field.name)
            for spec_field in fields(self)
        }
        if self.callable_ref is not None and _callable_ref_matches(
            self.callable_ref, self.fn
        ):
            state.pop("fn")
        return (_reconstruct_node_spec, (state,))


class ErrorSentinel:
    """Singleton placeholder replaced with the active ``ErrorRecord`` in ``Catch``."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "Error"

    def __reduce__(self) -> str:
        return "Error"


Error: Final[ErrorSentinel] = ErrorSentinel()


@dataclass(frozen=True, slots=True)
class NodeExpr:
    """AST leaf expression wrapping a :class:`NodeSpec`."""

    spec: NodeSpec


@dataclass(frozen=True, slots=True)
class Bind:
    """AST node binding positional/keyword arguments onto an entry layer."""

    expr: Expr
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = EMPTY_MAPPING

    def __post_init__(self) -> None:
        object.__setattr__(self, "kwargs", freeze_mapping(self.kwargs, recursive=False))


def _flatten_steps(exprs: Iterable[Expr]) -> tuple[Expr, ...]:
    flat = [
        step
        for expr in exprs
        for step in (expr.steps if isinstance(expr, Seq) else (expr,))
    ]
    if not flat:
        raise WiringError("Seq requires at least one step")
    return tuple(flat)


@dataclass(frozen=True, slots=True)
class Seq:
    """AST sequential pipeline with automatic associative flattening."""

    steps: tuple[Expr, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", _flatten_steps(self.steps))


@dataclass(frozen=True, slots=True)
class Par:
    """AST static parallel fan-out returning a tuple of branch outputs."""

    branches: tuple[Expr, ...]

    def __post_init__(self) -> None:
        if not self.branches:
            raise WiringError("Par requires at least one branch")


@dataclass(frozen=True, slots=True)
class Map:
    """AST dynamic parallel fan-out applying ``body`` over an iterable."""

    body: Expr
    concurrency: int | None = None

    def __post_init__(self) -> None:
        if self.concurrency is not None:
            validated = validate_positive_int("concurrency", self.concurrency)
            object.__setattr__(self, "concurrency", validated)


@dataclass(frozen=True, slots=True)
class Route:
    """AST conditional branch table keyed by upstream output."""

    branches: tuple[tuple[Any, Expr], ...] = ()
    default: Expr | None = None

    def __post_init__(self) -> None:
        if not self.branches and self.default is None:
            raise WiringError("Route requires at least one branch or a default")


@dataclass(frozen=True, slots=True)
class Catch:
    """AST exception-handling node with grouped typed handlers and optional default."""

    primary: Expr
    handlers: tuple[tuple[tuple[type[Exception], ...], Expr], ...] = ()
    default: Expr | None = None

    def __post_init__(self) -> None:
        if not self.handlers and self.default is None:
            raise WiringError("Catch requires at least one handler or a default")
        normalized: list[tuple[tuple[type[Exception], ...], Expr]] = []
        for exc_spec, handler in self.handlers:
            exc_types: Any = exc_spec if isinstance(exc_spec, tuple) else (exc_spec,)
            _validate_exc_types(exc_types, field_name="Catch", error_cls=WiringError)
            normalized.append((exc_types, handler))
        object.__setattr__(self, "handlers", tuple(normalized))


@dataclass(frozen=True, slots=True)
class Safe:
    """AST fault-isolation node capturing outcomes into :class:`Result`."""

    expr: Expr


@dataclass(frozen=True, slots=True)
class Loop:
    """AST bounded loop node supporting fixed counts and predicate stopping."""

    body: Expr
    max_steps: int
    until: Callable[[Any], Any] | None = None

    def __post_init__(self) -> None:
        try:
            validated = validate_positive_int("max_steps", self.max_steps)
        except (TypeError, ValueError) as exc:
            raise WiringError(str(exc)) from exc
        object.__setattr__(self, "max_steps", validated)
        if self.until is not None and not callable(self.until):
            raise WiringError("Loop until predicate must be callable")


@dataclass(frozen=True, slots=True)
class Named:
    """AST lexical alias node enabling unambiguous ``.out`` references."""

    alias: str
    expr: Expr

    def __post_init__(self) -> None:
        _require_non_empty("Named alias", self.alias)


@dataclass(frozen=True, slots=True)
class ExtExpr:
    """Open extension AST primitive interpreted by plugins or external compilers."""

    kind: str
    name: str
    config: Mapping[str, Any] = EMPTY_MAPPING
    children: tuple[Expr, ...] = ()
    pipe_out: Literal["single", "empty"] = "single"
    child_pipe: Literal["inherit", "single", "empty"] = "inherit"

    def __post_init__(self) -> None:
        _require_non_empty("ExtExpr kind", self.kind)
        _require_non_empty("ExtExpr name", self.name)
        if self.pipe_out not in ("single", "empty"):
            raise WiringError(f"Invalid ExtExpr pipe_out: {self.pipe_out!r}")
        if self.child_pipe not in ("inherit", "single", "empty"):
            raise WiringError(f"Invalid ExtExpr child_pipe: {self.child_pipe!r}")
        object.__setattr__(self, "config", _freeze_ir_mapping(self.config))


Expr: TypeAlias = (
    NodeExpr | Bind | Seq | Par | Map | Route | Catch | Safe | Loop | Named | ExtExpr
)
EXPR_TYPES: Final[tuple[type[Any], ...]] = (
    NodeExpr,
    Bind,
    Seq,
    Par,
    Map,
    Route,
    Catch,
    Safe,
    Loop,
    Named,
    ExtExpr,
)


def extract_subflow_expr(value: Any) -> Expr | None:
    """Return the underlying :data:`Expr` if ``value`` is a ``Flow`` or ``Expr``."""
    if isinstance(value, EXPR_TYPES):
        return cast(Expr, value)
    inner = getattr(value, "expr", None)
    if isinstance(inner, EXPR_TYPES):
        return cast(Expr, inner)
    return None


@dataclass(frozen=True, slots=True)
class OutputRef:
    """Lexical output reference to a NodeExpr, Bind, Named, or ExtExpr."""

    target: Expr

    def __post_init__(self) -> None:
        if not isinstance(self.target, (NodeExpr, Bind, Named, ExtExpr)):
            raise WiringError(f"Invalid OutputRef target: {type(self.target).__name__}")


def flatten_seq(*exprs: Expr) -> Expr:
    """Compose expressions sequentially with associative flattening."""
    flat = _flatten_steps(exprs)
    if len(flat) == 1:
        return flat[0]
    return Seq(steps=flat)


def _escape_segment(ident: str) -> str:
    return quote(ident, safe="-._~")


def seq_segment(index: int) -> str:
    """Return canonical ``Seq`` segment ``s{index}``."""
    return f"s{index}"


def par_segment(index: int) -> str:
    """Return canonical ``Par`` segment ``p{index}``."""
    return f"p{index}"


def map_segment(index: int) -> str:
    """Return canonical ``Map`` item segment ``m{index}``."""
    return f"m{index}"


def loop_segment(index: int) -> str:
    """Return canonical ``Loop`` iteration segment ``i{index}``."""
    return f"i{index}"


def route_branch_segment(index: int) -> str:
    """Return canonical ``Route`` branch segment ``r{index}``."""
    return f"r{index}"


def catch_handler_segment(index: int) -> str:
    """Return canonical ``Catch`` handler segment ``fb{index}``."""
    return f"fb{index}"


def named_segment(alias: str) -> str:
    """Return bijectively escaped ``Named`` segment ``n[{alias}]``."""
    return f"n[{_escape_segment(alias)}]"


def node_segment(name: str) -> str:
    """Return bijectively escaped leaf node segment ``@{name}``."""
    return f"@{_escape_segment(name)}"


def ext_segment(kind: str, name: str) -> str:
    """Return bijectively escaped ``ExtExpr`` segment ``x[{kind}:{name}]``."""
    return f"x[{_escape_segment(kind)}:{_escape_segment(name)}]"


def format_step_path(segments: StepPath) -> str:
    """Render a canonical ``StepPath`` tuple as a ``/``-prefixed string."""
    if not segments:
        return "/"
    for segment in segments:
        if not segment or "/" in segment:
            raise WiringError(f"Invalid step_path segment: {segment!r}")
    return "/" + "/".join(segments)


def parse_step_path(rendered: str) -> StepPath:
    """Parse a canonical rendered ``step_path`` string back into segments."""
    if not rendered.startswith("/"):
        raise WiringError(f"Invalid step_path (must start with '/'): {rendered!r}")
    if rendered == "/":
        return ()
    parts = rendered[1:].split("/")
    if any(not part for part in parts):
        raise WiringError(f"Invalid step_path with empty segment: {rendered!r}")
    return tuple(parts)


def _route_children(expr: Route) -> list[tuple[StepPath, Expr]]:
    children: list[tuple[StepPath, Expr]] = [
        ((route_branch_segment(index),), branch)
        for index, (_, branch) in enumerate(expr.branches)
    ]
    if expr.default is not None:
        children.append(((PATH_ROUTE_DEFAULT,), expr.default))
    return children


def _catch_children(expr: Catch) -> list[tuple[StepPath, Expr]]:
    children: list[tuple[StepPath, Expr]] = [((PATH_CATCH_TRY,), expr.primary)]
    for index, (_, handler) in enumerate(expr.handlers):
        children.append(((catch_handler_segment(index),), handler))
    if expr.default is not None:
        children.append(((PATH_CATCH_DEFAULT,), expr.default))
    return children


def _ext_children(expr: ExtExpr) -> Iterable[tuple[StepPath, Expr]]:
    segment = ext_segment(expr.kind, expr.name)
    return (
        ((segment, f"c{index}"), child) for index, child in enumerate(expr.children)
    )


_CHILD_SEGMENTS: Final[
    dict[type[Any], Callable[[Any], Iterable[tuple[StepPath, Expr]]]]
] = {
    NodeExpr: lambda _expr: (),
    Bind: lambda expr: (((), expr.expr),),
    Seq: lambda expr: (
        ((seq_segment(index),), step) for index, step in enumerate(expr.steps)
    ),
    Par: lambda expr: (
        ((par_segment(index),), branch) for index, branch in enumerate(expr.branches)
    ),
    Map: lambda expr: (((PATH_MAP_WILDCARD,), expr.body),),
    Route: _route_children,
    Catch: _catch_children,
    Safe: lambda expr: (((PATH_SAFE,), expr.expr),),
    Loop: lambda expr: (((PATH_LOOP_WILDCARD,), expr.body),),
    Named: lambda expr: (((named_segment(expr.alias),), expr.expr),),
    ExtExpr: _ext_children,
}


def iter_children_with_segments(expr: Expr) -> Iterator[tuple[StepPath, Expr]]:
    """Yield ``(relative_segments, child_expr)`` pairs in canonical order."""
    yield from _CHILD_SEGMENTS[type(expr)](expr)


def walk_expr(expr: Expr) -> Iterator[Expr]:
    """Yield every AST node in ``expr`` in deterministic pre-order."""
    yield expr
    for _, child in iter_children_with_segments(expr):
        yield from walk_expr(child)


def _own_target_path(expr: Expr, base: StepPath) -> StepPath | None:
    if isinstance(expr, NodeExpr):
        return (*base, node_segment(expr.spec.name))
    if isinstance(expr, Named):
        return (*base, named_segment(expr.alias))
    if isinstance(expr, ExtExpr):
        return (*base, ext_segment(expr.kind, expr.name))
    if isinstance(expr, Bind):
        return base
    return None


def _index_targets(expr: Expr, base: StepPath, index: dict[int, list[str]]) -> None:
    own_path = _own_target_path(expr, base)
    if own_path is not None:
        index.setdefault(id(expr), []).append(format_step_path(own_path))
    for segments, child in iter_children_with_segments(expr):
        _index_targets(child, (*base, *segments), index)


def _qualified_name(obj: Any) -> str:
    module = getattr(obj, "__module__", None) or type(obj).__module__
    qualname = getattr(obj, "__qualname__", None) or type(obj).__qualname__
    return f"{module}.{qualname}"


def _slot_tag(value: Any, ref_index: Mapping[int, list[str]]) -> str:
    if value is Error:
        return "E"
    if isinstance(value, OutputRef):
        paths = ref_index.get(id(value.target))
        if paths:
            return f"R:{','.join(paths)}"
        return f"R:{type(value.target).__name__}"
    return "V"


def _digest_header(expr: Any, ref_index: Mapping[int, list[str]]) -> str:
    if isinstance(expr, NodeExpr):
        return f"Node({expr.spec.id},{expr.spec.name},{expr.spec.void})"
    if isinstance(expr, Bind):
        arg_tags = [_slot_tag(arg, ref_index) for arg in expr.args]
        kw_tags = [
            f"{key}={_slot_tag(expr.kwargs[key], ref_index)}"
            for key in sorted(expr.kwargs)
        ]
        return f"Bind({arg_tags},{kw_tags})"
    if isinstance(expr, Route):
        keys = [f"{type(key).__qualname__}:{key!r}" for key, _ in expr.branches]
        return f"Route({keys},{expr.default is not None})"
    if isinstance(expr, Catch):
        handlers = [
            ",".join(_qualified_name(exc_type) for exc_type in exc_types)
            for exc_types, _ in expr.handlers
        ]
        return f"Catch({handlers},{expr.default is not None})"
    if isinstance(expr, Loop):
        until_name = _qualified_name(expr.until) if expr.until else "none"
        return f"Loop({expr.max_steps},{until_name})"
    if isinstance(expr, Named):
        return f"Named({expr.alias})"
    if isinstance(expr, ExtExpr):
        return (
            f"Ext({expr.kind},{expr.name},{expr.pipe_out},"
            f"{expr.child_pipe},{len(expr.children)})"
        )
    return type(expr).__name__


def _append_digest_tokens(
    expr: Expr, tokens: list[str], ref_index: Mapping[int, list[str]]
) -> None:
    tokens.append(_digest_header(expr, ref_index))
    for segments, child in iter_children_with_segments(expr):
        tokens.append("/".join(segments))
        _append_digest_tokens(child, tokens, ref_index)


def topology_digest(expr: Expr) -> str:
    """Compute a deterministic SHA-256 hex digest of ``expr``'s structural topology."""
    ref_index: dict[int, list[str]] = {}
    _index_targets(expr, (), ref_index)
    tokens: list[str] = []
    _append_digest_tokens(expr, tokens, ref_index)
    return hashlib.sha256("\x1f".join(tokens).encode("utf-8")).hexdigest()
