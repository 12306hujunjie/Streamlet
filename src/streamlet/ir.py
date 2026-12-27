"""Immutable algebraic Flow IR, deterministic step paths, and topology digest."""

from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import json
import math
import secrets
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from decimal import Decimal
from enum import Enum
from typing import Any, Final, Literal, TypeAlias, cast
from urllib.parse import quote

from immutables import Map as FrozenMap

from streamlet.exceptions import (
    FlowTimeoutError,
    InputValidationError,
    RetryExhaustedError,
    StreamletError,
    SyncAwaitableError,
    WiringError,
)

__all__ = [
    "EMPTY_MAP",
    "EXPR_TYPES",
    "PASSTHROUGH_ERRORS",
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
    "bind_arg_site",
    "bind_kw_site",
    "bind_signature",
    "canonical_route_key",
    "catch_handler_segment",
    "default_flow_name",
    "exception_group_children",
    "ext_child_segment",
    "ext_segment",
    "extract_subflow_expr",
    "flatten_exception_group",
    "flatten_seq",
    "format_route_key",
    "format_step_path",
    "freeze_mapping",
    "inspect_signature",
    "is_exception_retryable",
    "iter_children_with_segments",
    "loop_segment",
    "map_segment",
    "named_segment",
    "node_segment",
    "normalize_tags",
    "par_segment",
    "parse_step_path",
    "route_branch_segment",
    "route_key_equals",
    "safe_str",
    "seq_segment",
    "topology_digest",
    "validate_bool",
    "validate_non_negative_finite",
    "validate_positive_finite",
    "validate_positive_int",
    "walk_expr",
]

EMPTY_MAP: Final[FrozenMap[Any, Any]] = FrozenMap()
StepPath: TypeAlias = tuple[str, ...]

PATH_ROUTE_DECISION: Final[str] = "$route"
PATH_ROUTE_DEFAULT: Final[str] = "r*"
PATH_CATCH_TRY: Final[str] = "try"
PATH_CATCH_DEFAULT: Final[str] = "fb*"
PATH_SAFE: Final[str] = "safe"
PATH_SUBFLOW: Final[str] = "$sub"
PATH_MAP_WILDCARD: Final[str] = "m*"
PATH_LOOP_WILDCARD: Final[str] = "i*"

PASSTHROUGH_ERRORS: Final[tuple[type[Exception], ...]] = (
    WiringError,
    FlowTimeoutError,
)

_HARD_NON_RETRYABLE: Final[tuple[type[BaseException], ...]] = (
    WiringError,
    InputValidationError,
    FlowTimeoutError,
    RetryExhaustedError,
    SyncAwaitableError,
)


def safe_str(obj: Any) -> str:
    """Convert ``obj`` to ``str``, isolating broken ``__str__`` implementations."""
    try:
        return str(obj)
    except Exception as exc:
        return f"<{type(obj).__name__}: __str__ raised {type(exc).__name__}>"


def exception_group_children(
    exc: BaseException,
) -> tuple[BaseException, ...] | None:
    """Return non-empty child exceptions of an exception group, or ``None``."""
    sub = getattr(exc, "exceptions", None)
    if isinstance(sub, tuple) and sub:
        return cast(tuple[BaseException, ...], sub)
    return None


def flatten_exception_group(exc: BaseException) -> list[BaseException]:
    """Flatten nested ``BaseExceptionGroup`` / ``ExceptionGroup`` into leaves."""
    flattened: list[BaseException] = []
    seen: set[int] = set()

    def _walk(current: BaseException) -> None:
        current_id = id(current)
        if current_id in seen:
            return
        seen.add(current_id)
        sub_exceptions = exception_group_children(current)
        if sub_exceptions is not None:
            for sub in sub_exceptions:
                _walk(sub)
            return
        flattened.append(current)

    _walk(exc)
    return flattened


def _freeze_nested_mappings(value: Any) -> Any:
    if isinstance(value, FrozenMap):
        changed = False
        frozen_items: dict[Any, Any] = {}
        for key, val in value.items():
            frozen_val = _freeze_nested_mappings(val)
            if frozen_val is not val:
                changed = True
            frozen_items[key] = frozen_val
        return FrozenMap(frozen_items) if changed else value
    if isinstance(value, Mapping):
        return FrozenMap(
            {key: _freeze_nested_mappings(val) for key, val in value.items()}
        )
    return value


def _freeze_ir_value(value: Any) -> Any:
    """Recursively freeze standard mutable containers inside IR config/meta."""
    if isinstance(value, Mapping):
        return FrozenMap({key: _freeze_ir_value(val) for key, val in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_ir_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_ir_value(item) for item in value)
    if isinstance(value, bytearray):
        return bytes(value)
    return value


def _require_mapping(mapping: Any) -> Mapping[Any, Any] | None:
    if mapping is None:
        return None
    if not isinstance(mapping, Mapping):
        raise TypeError(f"Expected a Mapping, got {type(mapping).__name__}")
    return mapping


def _freeze_ir_mapping(mapping: Mapping[Any, Any] | None) -> FrozenMap[Any, Any]:
    """Deeply freeze mappings and nested lists/sets/bytearrays for IR config/meta."""
    checked = _require_mapping(mapping)
    if not checked:
        return EMPTY_MAP
    return FrozenMap({key: _freeze_ir_value(val) for key, val in checked.items()})


def freeze_mapping(
    mapping: Mapping[Any, Any] | None, *, recursive: bool = True
) -> FrozenMap[Any, Any]:
    """Return an immutable ``immutables.Map`` snapshot of ``mapping``."""
    checked = _require_mapping(mapping)
    if not checked:
        return EMPTY_MAP
    if not recursive:
        return checked if isinstance(checked, FrozenMap) else FrozenMap(checked)
    return cast(FrozenMap[Any, Any], _freeze_nested_mappings(checked))


def _require_non_empty(label: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise WiringError(f"{label} must be a non-empty string")


def validate_bool(name: str, value: Any) -> bool:
    """Validate that ``value`` is strictly a ``bool``."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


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
    return 0.0 if numeric == 0.0 else numeric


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


def inspect_signature(
    fn: Callable[..., Any], *, node_name: str | None = None
) -> inspect.Signature:
    """Inspect ``fn``'s signature safely across Python 3.10–3.14."""
    try:
        if sys.version_info >= (3, 14):
            import annotationlib

            return inspect.signature(
                fn, annotation_format=annotationlib.Format.FORWARDREF
            )
        return inspect.signature(fn)
    except (ValueError, TypeError) as exc:
        label = node_name or getattr(fn, "__qualname__", type(fn).__qualname__)
        raise WiringError(
            f"Cannot inspect signature for {label!r}: {exc}",
            node_name=node_name,
        ) from exc


def bind_signature(
    signature: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    partial: bool = False,
) -> inspect.BoundArguments:
    """Bind ``args``/``kwargs`` to ``signature`` with ``POSITIONAL_ONLY + **kw``."""
    bind_fn = signature.bind_partial if partial else signature.bind
    params = tuple(signature.parameters.values())
    var_kw_name = next(
        (p.name for p in params if p.kind is inspect.Parameter.VAR_KEYWORD),
        None,
    )
    if var_kw_name is None or not kwargs:
        return bind_fn(*args, **kwargs)
    pos_only = {p.name for p in params if p.kind is inspect.Parameter.POSITIONAL_ONLY}
    pos_only_kwargs = {k: v for k, v in kwargs.items() if k in pos_only}
    if not pos_only_kwargs:
        return bind_fn(*args, **kwargs)
    rest_kwargs = {k: v for k, v in kwargs.items() if k not in pos_only}
    bound = bind_fn(*args, **rest_kwargs)
    existing = dict(bound.arguments.get(var_kw_name, ()))
    bound.arguments[var_kw_name] = {
        key: (pos_only_kwargs[key] if key in pos_only_kwargs else existing[key])
        for key in kwargs
        if key in pos_only_kwargs or key in existing
    }
    return bound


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


def _is_explicitly_opted_in(
    exc: StreamletError, retry_on: tuple[type[Exception], ...]
) -> bool:
    return any(
        exc_type is not StreamletError
        and issubclass(exc_type, StreamletError)
        and isinstance(exc, exc_type)
        for exc_type in retry_on
    )


def _is_node_blocked(exc: BaseException, retry_on: tuple[type[Exception], ...]) -> bool:
    if not isinstance(exc, Exception) or isinstance(exc, _HARD_NON_RETRYABLE):
        return True
    if isinstance(exc, StreamletError) and not exc.retryable:
        return not _is_explicitly_opted_in(exc, retry_on)
    return getattr(exc, "retryable", None) is False


def _has_blocked_node(
    exc: BaseException,
    retry_on: tuple[type[Exception], ...],
    seen: set[int] | None = None,
) -> bool:
    visited = set() if seen is None else seen
    exc_id = id(exc)
    if exc_id in visited:
        return False
    visited.add(exc_id)
    if _is_node_blocked(exc, retry_on):
        return True
    sub_exceptions = exception_group_children(exc)
    if sub_exceptions is None:
        return False
    return any(_has_blocked_node(sub, retry_on, visited) for sub in sub_exceptions)


def is_exception_retryable(exc: BaseException) -> bool:
    """Return ``True`` when ``exc`` is retryable under default policy rules."""
    return not _has_blocked_node(exc, (Exception,))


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
        if _has_blocked_node(exc, self.retry_on):
            return False
        if isinstance(exc, self.retry_on):
            return True
        leaves = flatten_exception_group(exc)
        return bool(leaves) and all(isinstance(leaf, self.retry_on) for leaf in leaves)

    def compute_delay(self, attempt: int) -> float:
        """Compute bounded exponential backoff delay in seconds for ``attempt``."""
        attempt = validate_positive_int("attempt", attempt)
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


def _lookup_qualname(module_obj: Any, qualname: str) -> Any:
    current = module_obj
    for part in qualname.split("."):
        current = getattr(current, part)
    return current


def _resolve_node_fn(module: str, qualname: str) -> Callable[..., Any]:
    mod = importlib.import_module(module)
    attr = _lookup_qualname(mod, qualname)
    spec = getattr(attr, "spec", None)
    fn = getattr(spec, "fn", None)
    if not callable(fn):
        raise AttributeError(
            f"Resolved target {module}.{qualname} does not expose a callable .spec.fn"
        )
    return cast(Callable[..., Any], fn)


def _reconstruct_node_spec_by_ref(
    id: str,
    name: str,
    module: str,
    qualname: str,
    is_async: bool,
    tags: frozenset[str],
    retry: RetryPolicy | None,
    timeout_s: float | None,
    void: bool,
    meta: Mapping[str, Any],
) -> NodeSpec:
    return NodeSpec(
        id=id,
        name=name,
        fn=_resolve_node_fn(module, qualname),
        is_async=is_async,
        tags=tags,
        retry=retry,
        timeout_s=timeout_s,
        void=void,
        meta=meta,
    )


def _importable_node_ref(fn: Callable[..., Any]) -> tuple[str, str] | None:
    if not inspect.isfunction(fn):
        return None
    module = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if (
        not isinstance(module, str)
        or not module
        or module == "__main__"
        or not isinstance(qualname, str)
        or not qualname
        or "<locals>" in qualname
    ):
        return None
    mod = sys.modules.get(module)
    if mod is None or getattr(mod, "__spec__", None) is None:
        return None
    try:
        attr = _lookup_qualname(mod, qualname)
        target_fn = getattr(getattr(attr, "spec", None), "fn", None)
    except Exception:
        return None
    if target_fn is fn:
        return (module, qualname)
    return None


@dataclass(frozen=True, slots=True)
class NodeSpec:
    """Immutable specification of a leaf workflow node."""

    id: str
    name: str
    fn: Callable[..., Any]
    is_async: bool
    tags: frozenset[str] = frozenset()
    retry: RetryPolicy | None = None
    timeout_s: float | None = None
    void: bool = False
    meta: Mapping[str, Any] = field(default=EMPTY_MAP, hash=False)

    def __post_init__(self) -> None:
        _require_non_empty("NodeSpec id", self.id)
        _require_non_empty("NodeSpec name", self.name)
        if not callable(self.fn):
            raise WiringError(
                f"NodeSpec fn must be callable, got {type(self.fn).__name__!r}",
                node_name=self.name,
            )
        validate_bool("is_async", self.is_async)
        validate_bool("void", self.void)
        if self.retry is not None and not isinstance(self.retry, RetryPolicy):
            raise TypeError(
                "NodeSpec retry must be RetryPolicy or None, "
                f"got {type(self.retry).__name__}"
            )
        if self.timeout_s is not None:
            validated_timeout = validate_positive_finite("timeout_s", self.timeout_s)
            object.__setattr__(self, "timeout_s", validated_timeout)
        object.__setattr__(self, "tags", normalize_tags(self.tags))
        object.__setattr__(self, "meta", _freeze_ir_mapping(self.meta))

    def __reduce__(self) -> tuple[Any, ...]:
        ref = _importable_node_ref(self.fn)
        if ref is not None:
            module, qualname = ref
            return (
                _reconstruct_node_spec_by_ref,
                (
                    self.id,
                    self.name,
                    module,
                    qualname,
                    self.is_async,
                    self.tags,
                    self.retry,
                    self.timeout_s,
                    self.void,
                    self.meta,
                ),
            )
        return (
            NodeSpec,
            (
                self.id,
                self.name,
                self.fn,
                self.is_async,
                self.tags,
                self.retry,
                self.timeout_s,
                self.void,
                self.meta,
            ),
        )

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
        )
        memo[id(self)] = copied
        return copied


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


def _contains_nested_ir_sentinel(value: Any, seen: set[int]) -> bool:
    if isinstance(value, (OutputRef, ErrorSentinel)):
        return True
    if not isinstance(value, (list, tuple, set, frozenset, Mapping)):
        return False
    obj_id = id(value)
    if obj_id in seen:
        return False
    seen.add(obj_id)
    if isinstance(value, Mapping):
        return any(
            _contains_nested_ir_sentinel(k, seen)
            or _contains_nested_ir_sentinel(v, seen)
            for k, v in value.items()
        )
    return any(_contains_nested_ir_sentinel(item, seen) for item in value)


def _reject_nested_ir_sentinel(value: Any) -> None:
    if isinstance(value, (OutputRef, ErrorSentinel)):
        return
    if isinstance(
        value, (list, tuple, set, frozenset, Mapping)
    ) and _contains_nested_ir_sentinel(value, set()):
        raise WiringError(
            "OutputRef and Error sentinel must be passed directly as node "
            "arguments, not nested inside containers"
        )


@dataclass(frozen=True, slots=True)
class Bind:
    """AST node binding positional/keyword arguments onto an entry layer.

    ``args`` and ``kwargs`` preserve exact caller argument types (including
    mutable or unhashable objects such as ``list``, ``dict``, or locks) while
    remaining excluded from ``__hash__`` so ``Bind`` is always safely hashable.
    """

    expr: Expr
    args: tuple[Any, ...] = field(default=(), hash=False)
    kwargs: Mapping[str, Any] = field(default=EMPTY_MAP, hash=False)

    def __post_init__(self) -> None:
        args_tuple = tuple(self.args)
        frozen_kwargs = freeze_mapping(self.kwargs, recursive=False)
        for arg in args_tuple:
            _reject_nested_ir_sentinel(arg)
        for value in frozen_kwargs.values():
            _reject_nested_ir_sentinel(value)
        object.__setattr__(self, "args", args_tuple)
        object.__setattr__(self, "kwargs", frozen_kwargs)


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
        branches = tuple(self.branches)
        if not branches:
            raise WiringError("Par requires at least one branch")
        object.__setattr__(self, "branches", branches)


@dataclass(frozen=True, slots=True)
class Map:
    """AST dynamic parallel fan-out applying ``body`` over an iterable."""

    body: Expr
    concurrency: int | None = None

    def __post_init__(self) -> None:
        if self.concurrency is not None:
            try:
                validated = validate_positive_int("concurrency", self.concurrency)
            except (TypeError, ValueError) as exc:
                raise WiringError(str(exc)) from exc
            object.__setattr__(self, "concurrency", validated)


def _is_nan_scalar(value: Any) -> bool:
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, complex):
        return math.isnan(value.real) or math.isnan(value.imag)
    return isinstance(value, Decimal) and value.is_nan()


def _contains_nan(value: Any, active: frozenset[int] = frozenset()) -> bool:
    if _is_nan_scalar(value):
        return True
    obj_id = id(value)
    if obj_id in active:
        return False
    next_active = active | {obj_id}
    if isinstance(value, (tuple, list, frozenset, set)):
        return any(_contains_nan(item, next_active) for item in value)
    if isinstance(value, Mapping):
        return any(
            _contains_nan(k, next_active) or _contains_nan(v, next_active)
            for k, v in value.items()
        )
    if is_dataclass(value) and not isinstance(value, type):
        return any(
            _contains_nan(getattr(value, dc_field.name), next_active)
            for dc_field in fields(value)
        )
    return False


def _route_seq_equals(
    left: tuple[Any, ...] | list[Any],
    right: tuple[Any, ...] | list[Any],
    active: frozenset[tuple[int, int]],
) -> bool:
    return len(left) == len(right) and all(
        _route_key_equals(lhs, rhs, active)
        for lhs, rhs in zip(left, right, strict=True)
    )


def _route_set_equals(
    left: frozenset[Any] | set[Any],
    right: frozenset[Any] | set[Any],
    active: frozenset[tuple[int, int]],
) -> bool:
    if len(left) != len(right):
        return False
    remaining = list(right)
    for lhs in left:
        match_idx = next(
            (
                idx
                for idx, rhs in enumerate(remaining)
                if _route_key_equals(lhs, rhs, active)
            ),
            None,
        )
        if match_idx is None:
            return False
        remaining.pop(match_idx)
    return True


def _route_mapping_equals(
    left: Mapping[Any, Any],
    right: Mapping[Any, Any],
    active: frozenset[tuple[int, int]],
) -> bool:
    if len(left) != len(right):
        return False
    remaining = list(right.items())
    for lk, lv in left.items():
        match_idx = next(
            (
                idx
                for idx, (rk, rv) in enumerate(remaining)
                if _route_key_equals(lk, rk, active)
                and _route_key_equals(lv, rv, active)
            ),
            None,
        )
        if match_idx is None:
            return False
        remaining.pop(match_idx)
    return True


def _route_dataclass_equals(
    left: Any,
    right: Any,
    active: frozenset[tuple[int, int]],
) -> bool:
    return type(left) is type(right) and all(
        _route_key_equals(getattr(left, f.name), getattr(right, f.name), active)
        for f in fields(left)
        if f.compare
    )


def _route_compound_equals(
    left: Any,
    right: Any,
    active: frozenset[tuple[int, int]],
) -> bool | None:
    if (isinstance(left, tuple) and isinstance(right, tuple)) or (
        isinstance(left, list) and isinstance(right, list)
    ):
        return _route_seq_equals(left, right, active)
    if isinstance(left, (frozenset, set)) and isinstance(right, (frozenset, set)):
        return _route_set_equals(left, right, active)
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return _route_mapping_equals(left, right, active)
    if (
        is_dataclass(left)
        and not isinstance(left, type)
        and is_dataclass(right)
        and not isinstance(right, type)
    ):
        return _route_dataclass_equals(left, right, active)
    return None


def _route_key_equals(
    left: Any,
    right: Any,
    active: frozenset[tuple[int, int]],
) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    pair = (id(left), id(right))
    if pair in active:
        return True
    compound = _route_compound_equals(left, right, active | {pair})
    if compound is not None:
        return compound
    return bool(left == right)


def route_key_equals(left: Any, right: Any) -> bool:
    """Compare ``Route`` keys while distinguishing ``bool`` from ``int`` recursively."""
    return _route_key_equals(left, right, frozenset())


@dataclass(frozen=True, slots=True)
class Route:
    """AST conditional branch table keyed by upstream output."""

    branches: tuple[tuple[Any, Expr], ...] = ()
    default: Expr | None = None

    def __post_init__(self) -> None:
        branches = tuple((key, branch) for key, branch in self.branches)
        if not branches and self.default is None:
            raise WiringError("Route requires at least one branch or a default")
        for key, _ in branches:
            if _contains_nan(key):
                raise WiringError("Route key cannot contain NaN")
        object.__setattr__(self, "branches", branches)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Route):
            return NotImplemented
        return (
            self.default == other.default
            and len(self.branches) == len(other.branches)
            and all(
                route_key_equals(k1, k2) and b1 == b2
                for (k1, b1), (k2, b2) in zip(
                    self.branches, other.branches, strict=True
                )
            )
        )

    def __hash__(self) -> int:
        return hash((tuple(branch for _, branch in self.branches), self.default))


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
            for exc_type in exc_types:
                if issubclass(exc_type, PASSTHROUGH_ERRORS):
                    raise WiringError(
                        f"Catch cannot handle passthrough error {exc_type.__name__}"
                    )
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
    """Open extension AST primitive interpreted by handlers or external compilers."""

    kind: str
    name: str
    config: Mapping[str, Any] = field(default=EMPTY_MAP, hash=False)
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
        object.__setattr__(self, "children", tuple(self.children))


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
    if getattr(type(value), "_is_streamlet_flow", False) is True:
        inner = getattr(value, "expr", None)
        if isinstance(inner, EXPR_TYPES):
            return cast(Expr, inner)
    return None


def default_flow_name(expr: Expr) -> str:
    """Return the default display flow name derived from ``expr``."""
    if isinstance(expr, Named):
        return expr.alias
    if isinstance(expr, NodeExpr):
        return expr.spec.name
    return "flow"


def _unwrap_output_target(expr: Expr) -> Expr:
    current = expr
    while isinstance(current, (Bind, Named)):
        current = current.expr
    return current


@dataclass(frozen=True, slots=True)
class OutputRef:
    """Lexical output reference to a NodeExpr, Bind, Named, or ExtExpr."""

    target: Expr

    def __post_init__(self) -> None:
        if not isinstance(self.target, (NodeExpr, Bind, Named, ExtExpr)):
            raise WiringError(
                f"Invalid OutputRef target {type(self.target).__name__!r}; "
                "wrap with named('alias', flow)"
            )
        underlying = _unwrap_output_target(self.target)
        if isinstance(underlying, NodeExpr) and underlying.spec.void:
            raise WiringError(
                f"Cannot reference .out of void node {underlying.spec.name!r}"
            )
        if isinstance(underlying, ExtExpr) and underlying.pipe_out == "empty":
            raise WiringError(
                "Cannot reference .out of pipe_out='empty' extension "
                f"{underlying.kind}:{underlying.name!r}"
            )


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


def ext_child_segment(index: int, invocation: int = 1) -> str:
    """Return canonical ``ExtExpr`` child segment ``c{index}`` or ``c{index}#{n}``."""
    return f"c{index}" if invocation == 1 else f"c{index}#{invocation}"


def bind_arg_site(base: StepPath, bind_depth: int, index: int) -> StepPath:
    """Return canonical ``resolved_refs`` site key for positional ``Bind`` arg."""
    return (*base, *("$bind",) * bind_depth, f"$arg[{index}]")


def bind_kw_site(base: StepPath, bind_depth: int, key: str) -> StepPath:
    """Return canonical ``resolved_refs`` site key for keyword ``Bind`` arg."""
    return (*base, *("$bind",) * bind_depth, f"$kw[{key}]")


def format_step_path(segments: StepPath) -> str:
    """Render a canonical ``StepPath`` tuple as a ``/``-prefixed string."""
    if not isinstance(segments, tuple):
        raise WiringError(
            f"step_path segments must be a tuple, got {type(segments).__name__}"
        )
    if not segments:
        return "/"
    for segment in segments:
        if not isinstance(segment, str) or not segment or "/" in segment:
            raise WiringError(f"Invalid step_path segment: {segment!r}")
    return "/" + "/".join(segments)


def parse_step_path(rendered: str) -> StepPath:
    """Parse a canonical rendered ``step_path`` string back into segments."""
    if not isinstance(rendered, str) or not rendered.startswith("/"):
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
        ((segment, ext_child_segment(index)), child)
        for index, child in enumerate(expr.children)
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


def _slot_tag(value: Any, ref_index: Mapping[int, list[str]]) -> Any:
    if value is Error:
        return "E"
    if isinstance(value, OutputRef):
        paths = ref_index.get(id(value.target))
        if paths:
            return ["R", paths]
        return ["R?", type(value.target).__name__]
    return "V"


def _encode_digest(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _encode_route_scalar(key: Any) -> tuple[Any, str] | None:
    if key is None:
        return ["None", None], "None"
    key_type = type(key)
    if key_type is bool:
        return ["bool", key], repr(key)
    if key_type is int:
        return ["int", key], repr(key)
    if key_type is float:
        return ["float", repr(key)], repr(key)
    if key_type is str:
        return ["str", key], repr(key)
    if key_type is bytes:
        return ["bytes", key.hex()], repr(key)
    return None


def _encode_route_enum(key: Enum, active: frozenset[int]) -> tuple[Any, str]:
    val_canon, val_label = _encode_route_key(key.value, active)
    canon = ["Enum", _qualified_name(type(key)), key.name, val_canon]
    label = (
        f"{type(key).__name__}.{key.name}"
        if key.name
        else f"{type(key).__name__}({val_label})"
    )
    return canon, label


def _encode_route_sequence(
    key: tuple[Any, ...] | list[Any], active: frozenset[int]
) -> tuple[Any, str]:
    pairs = [_encode_route_key(item, active) for item in key]
    canon = [_qualified_name(type(key)), [c for c, _ in pairs]]
    labels = [lbl for _, lbl in pairs]
    if isinstance(key, tuple):
        label = f"({labels[0]},)" if len(labels) == 1 else f"({', '.join(labels)})"
    else:
        label = f"[{', '.join(labels)}]"
    return canon, label


def _encode_route_set(
    key: set[Any] | frozenset[Any], active: frozenset[int]
) -> tuple[Any, str]:
    encoded = [
        (_encode_digest(c), c, lbl)
        for c, lbl in (_encode_route_key(item, active) for item in key)
    ]
    encoded.sort(key=lambda item: item[0])
    canon = [_qualified_name(type(key)), [c for _, c, _ in encoded]]
    body = ", ".join(lbl for _, _, lbl in encoded)
    if isinstance(key, frozenset):
        label = f"frozenset({{{body}}})" if body else "frozenset()"
    else:
        label = f"{{{body}}}" if body else "set()"
    return canon, label


def _encode_route_mapping(
    key: Mapping[Any, Any], active: frozenset[int]
) -> tuple[Any, str]:
    entries: list[tuple[tuple[str, str], list[Any], str]] = []
    for k, v in key.items():
        kc, kl = _encode_route_key(k, active)
        vc, vl = _encode_route_key(v, active)
        entries.append(
            ((_encode_digest(kc), _encode_digest(vc)), [kc, vc], f"{kl}: {vl}")
        )
    entries.sort(key=lambda item: item[0])
    canon = [_qualified_name(type(key)), [pair for _, pair, _ in entries]]
    body = ", ".join(lbl for _, _, lbl in entries)
    label = f"{{{body}}}" if type(key) is dict else f"{type(key).__name__}({{{body}}})"
    return canon, label


def _encode_route_dataclass(key: Any, active: frozenset[int]) -> tuple[Any, str]:
    field_items = [
        (dc_field.name, _encode_route_key(getattr(key, dc_field.name), active))
        for dc_field in fields(key)
    ]
    canon = [
        "dataclass",
        _qualified_name(type(key)),
        [[name, c] for name, (c, _) in field_items],
    ]
    body = ", ".join(f"{name}={lbl}" for name, (_, lbl) in field_items)
    return canon, f"{type(key).__name__}({body})"


def _encode_route_compound(key: Any, active: frozenset[int]) -> tuple[Any, str] | None:
    if isinstance(key, (tuple, list)):
        return _encode_route_sequence(key, active)
    if isinstance(key, (frozenset, set)):
        return _encode_route_set(key, active)
    if isinstance(key, Mapping):
        return _encode_route_mapping(key, active)
    if is_dataclass(key) and not isinstance(key, type):
        return _encode_route_dataclass(key, active)
    return None


def _encode_route_key(key: Any, active: frozenset[int]) -> tuple[Any, str]:
    if isinstance(key, Enum):
        return _encode_route_enum(key, active)
    scalar = _encode_route_scalar(key)
    if scalar is not None:
        return scalar
    if inspect.isfunction(key) or inspect.ismethod(key) or isinstance(key, type):
        qname = _qualified_name(key)
        return ["callable", _qualified_name(type(key)), qname], qname
    obj_id = id(key)
    if obj_id in active:
        return ["cycle", _qualified_name(type(key))], "<cycle>"
    compound = _encode_route_compound(key, active | {obj_id})
    if compound is not None:
        return compound
    return [_qualified_name(type(key)), repr(key)], repr(key)


def canonical_route_key(key: Any) -> Any:
    """Return a hash-seed-independent canonical JSON representation of a route key."""
    return _encode_route_key(key, frozenset())[0]


def format_route_key(key: Any) -> str:
    """Return a deterministic human-readable label for a route key."""
    return _encode_route_key(key, frozenset())[1]


def _digest_bind(expr: Bind, ref_index: Mapping[int, list[str]]) -> list[Any]:
    arg_tags = [_slot_tag(arg, ref_index) for arg in expr.args]
    kw_tags = [
        [key, _slot_tag(expr.kwargs[key], ref_index)] for key in sorted(expr.kwargs)
    ]
    return ["Bind", arg_tags, kw_tags]


def _digest_route(expr: Route, _ref_index: Mapping[int, list[str]]) -> list[Any]:
    keys = [canonical_route_key(key) for key, _ in expr.branches]
    return ["Route", len(expr.branches), keys, expr.default is not None]


def _digest_catch(expr: Catch, _ref_index: Mapping[int, list[str]]) -> list[Any]:
    handlers = [
        [_qualified_name(exc_type) for exc_type in exc_types]
        for exc_types, _ in expr.handlers
    ]
    return ["Catch", len(expr.handlers), handlers, expr.default is not None]


_DIGEST_BUILDERS: Final[
    dict[type[Any], Callable[[Any, Mapping[int, list[str]]], list[Any]]]
] = {
    NodeExpr: lambda expr, _: ["Node", expr.spec.id, expr.spec.name, expr.spec.void],
    Bind: _digest_bind,
    Seq: lambda expr, _: ["Seq", len(expr.steps)],
    Par: lambda expr, _: ["Par", len(expr.branches)],
    Map: lambda _expr, _: ["Map"],
    Route: _digest_route,
    Catch: _digest_catch,
    Safe: lambda _expr, _: ["Safe"],
    Loop: lambda expr, _: [
        "Loop",
        expr.max_steps,
        _qualified_name(expr.until) if expr.until else None,
    ],
    Named: lambda expr, _: ["Named", expr.alias],
    ExtExpr: lambda expr, _: [
        "Ext",
        expr.kind,
        expr.name,
        expr.pipe_out,
        expr.child_pipe,
        len(expr.children),
    ],
}


def _append_digest_tokens(
    expr: Expr, tokens: list[str], ref_index: Mapping[int, list[str]]
) -> None:
    tokens.append("(")
    tokens.append(_encode_digest(_DIGEST_BUILDERS[type(expr)](expr, ref_index)))
    for segments, child in iter_children_with_segments(expr):
        tokens.append(_encode_digest(list(segments)))
        _append_digest_tokens(child, tokens, ref_index)
    tokens.append(")")


def topology_digest(expr: Expr) -> str:
    """Compute a deterministic SHA-256 hex digest of ``expr``'s structural topology."""
    ref_index: dict[int, list[str]] = {}
    _index_targets(expr, (), ref_index)
    tokens: list[str] = []
    _append_digest_tokens(expr, tokens, ref_index)
    return hashlib.sha256("\x1f".join(tokens).encode("utf-8")).hexdigest()
