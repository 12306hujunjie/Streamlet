"""Layer 1b: Lightweight pure value specs (RetryPolicy and NodeSpec)."""

from __future__ import annotations

import copy
import functools
import importlib
import inspect
import secrets
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Final, cast

from streamlet import _helpers
from streamlet._helpers import EMPTY_MAPPING, NodePath
from streamlet.exceptions import (
    ErrorRecord,
    FlowDefinitionError,
    InputValidationError,
    NodeTimeoutError,
    RemoteNodeError,
    RetryExhaustedError,
    StreamletError,
    _exception_group_children,
    _flatten_exception_group,
    _infer_remote_retryable,
    _record_contains_any,
)

_POS_KINDS: Final[tuple[object, ...]] = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)

_NEVER_RETRYABLE_ERRORS: Final[tuple[type[BaseException], ...]] = (
    FlowDefinitionError,
    InputValidationError,
    RetryExhaustedError,
)


@dataclass(frozen=True, slots=True)
class _CallArity:
    """Cached positional/keyword arity summary computed once at NodeSpec creation."""

    min_pos: int
    max_pos: int | None
    only_star_args: bool
    required_kwonly: str | None
    has_any_params: bool

    def accepts(self, count: int) -> bool:
        return count >= self.min_pos and (self.max_pos is None or count <= self.max_pos)


def _compute_call_arity(fn: Callable[..., Any], *, node_name: str) -> _CallArity:
    sig = _helpers.inspect_signature(fn, node_name=node_name)
    params = tuple(sig.parameters.values())
    req_kw = next(
        (
            p.name
            for p in params
            if p.kind is inspect.Parameter.KEYWORD_ONLY
            and p.default is inspect.Parameter.empty
        ),
        None,
    )
    pos = [p for p in params if p.kind in _POS_KINDS]
    has_varargs = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
    min_pos = sum(1 for p in pos if p.default is inspect.Parameter.empty)
    max_pos = None if has_varargs else len(pos)
    return _CallArity(
        min_pos=min_pos,
        max_pos=max_pos,
        only_star_args=has_varargs and not pos,
        required_kwonly=req_kw,
        has_any_params=bool(params),
    )


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Declarative retry and capped exponential backoff policy.

    ``retry_if`` further narrows eligibility after ``retry_on`` matching and
    non-retryable exclusion; errors like ``OutputValidationError`` and
    ``RoutingError`` still must be explicitly listed in ``retry_on``.
    """

    max_attempts: int = 3
    delay: float = 0.1
    backoff_factor: float = 2.0
    max_delay: float = 30.0
    max_total: float | None = None
    retry_on: tuple[type[Exception], ...] = (Exception,)
    jitter: float = 0.0
    retry_if: Callable[[BaseException], bool] | None = field(default=None, hash=False)

    def __post_init__(self) -> None:
        max_attempts = _helpers.validate_positive_int("max_attempts", self.max_attempts)
        delay = _helpers.validate_non_negative_finite("delay", self.delay)
        backoff_factor = _helpers.validate_positive_finite(
            "backoff_factor", self.backoff_factor
        )
        if backoff_factor < 1.0:
            raise ValueError(f"backoff_factor must be >= 1.0, got {backoff_factor!r}")
        max_delay = _helpers.validate_non_negative_finite("max_delay", self.max_delay)
        max_total = (
            _helpers.validate_positive_finite("max_total", self.max_total)
            if self.max_total is not None
            else None
        )
        jitter = _helpers.validate_non_negative_finite("jitter", self.jitter)
        if jitter > 1.0:
            raise ValueError(f"jitter must be within [0.0, 1.0], got {jitter!r}")
        _helpers.validate_exception_types(
            self.retry_on, field_name="retry_on", error_cls=ValueError
        )
        if self.retry_if is not None and not callable(self.retry_if):
            raise FlowDefinitionError("RetryPolicy retry_if must be callable")
        object.__setattr__(self, "max_attempts", max_attempts)
        object.__setattr__(self, "delay", delay)
        object.__setattr__(self, "backoff_factor", backoff_factor)
        object.__setattr__(self, "max_delay", max_delay)
        object.__setattr__(self, "max_total", max_total)
        object.__setattr__(self, "jitter", jitter)

    def should_retry(self, exc: BaseException) -> bool:
        """Return ``True`` when ``exc`` is eligible for another attempt."""
        if not _is_exception_retryable(exc, retry_on=self.retry_on):
            return False
        if _exception_group_children(exc) is not None:
            leaves = _flatten_exception_group(exc)
            matches_type = isinstance(exc, self.retry_on) or (
                bool(leaves)
                and all(_matches_retry_on(leaf, self.retry_on) for leaf in leaves)
            )
            if not matches_type:
                return False
            if self.retry_if is None:
                return True
            return bool(leaves) and all(bool(self.retry_if(leaf)) for leaf in leaves)
        if not _matches_retry_on(exc, self.retry_on):
            return False
        return self.retry_if is None or bool(self.retry_if(exc))

    def compute_delay(self, attempt: int) -> float:
        """Compute bounded exponential backoff delay in seconds for ``attempt``."""
        attempt = _helpers.validate_positive_int("attempt", attempt)
        if self.max_delay == 0.0 or self.delay == 0.0:
            return 0.0
        try:
            raw_delay = self.delay * (self.backoff_factor ** max(0, attempt - 1))
        except OverflowError:
            raw_delay = self.max_delay
        base_delay = min(raw_delay, self.max_delay)
        if self.jitter > 0.0 and base_delay > 0.0:
            unit = secrets.randbelow(1_000_001) / 1_000_000.0
            scaled = base_delay * (1.0 + self.jitter * (2.0 * unit - 1.0))
            return min(max(0.0, scaled), self.max_delay)
        return base_delay


@dataclass(frozen=True, slots=True)
class NodeSpec:
    """Immutable specification of a leaf workflow node."""

    name: str
    fn: Callable[..., Any]
    is_async: bool
    tags: frozenset[str] = frozenset()
    retry: RetryPolicy | None = None
    timeout: float | None = None
    metadata: Mapping[str, Any] = field(default=EMPTY_MAPPING, hash=False)
    fallback: Callable[..., Any] | None = field(default=None, hash=False)
    call_arity: _CallArity = field(init=False, repr=False, compare=False, hash=False)
    fallback_arity: int = field(init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        _helpers.require_non_empty_str("NodeSpec name", self.name)
        if isinstance(self.fn, functools.partial):
            raise FlowDefinitionError(
                "functools.partial is not supported; wrap it in a plain function or "
                "pass shared values via ctx.state",
                node_name=self.name,
            )
        if not callable(self.fn):
            raise FlowDefinitionError(
                f"NodeSpec fn must be callable, got {type(self.fn).__name__!r}",
                node_name=self.name,
            )
        _helpers.validate_bool("is_async", self.is_async)
        if self.retry is not None and not isinstance(self.retry, RetryPolicy):
            raise TypeError(
                "NodeSpec retry must be RetryPolicy or None, "
                f"got {type(self.retry).__name__}"
            )
        if self.timeout is not None:
            validated_timeout = _helpers.validate_positive_finite(
                "timeout", self.timeout
            )
            object.__setattr__(self, "timeout", validated_timeout)
        fb_arity = (
            _helpers.validate_fallback_arity(self.fallback, node_name=self.name)
            if self.fallback is not None
            else 0
        )
        normalized_tags = _helpers.normalize_tags(self.tags)
        if "*" in normalized_tags:
            raise FlowDefinitionError(
                "Node tags cannot contain wildcard '*'; declare concrete tags "
                "on nodes and use '*' only on NodeExecutor.tags",
                node_name=self.name,
            )
        object.__setattr__(self, "tags", normalized_tags)
        object.__setattr__(self, "metadata", _helpers.freeze_mapping(self.metadata))
        object.__setattr__(
            self, "call_arity", _compute_call_arity(self.fn, node_name=self.name)
        )
        object.__setattr__(self, "fallback_arity", fb_arity)

    @property
    def ref(self) -> tuple[str, str] | None:
        """Importable ``(module, qualname)`` reference for ``fn``, or ``None``."""
        return _importable_node_ref(self.fn)

    def __reduce__(self) -> tuple[Any, ...]:
        ref = _importable_node_ref(self.fn)
        if ref is not None:
            module, qualname = ref
            state = {
                spec_field.name: getattr(self, spec_field.name)
                for spec_field in fields(self)
                if spec_field.init and spec_field.name != "fn"
            }
            return (_reconstruct_node_spec_by_ref, (module, qualname, state))
        return (
            NodeSpec,
            (
                self.name,
                self.fn,
                self.is_async,
                self.tags,
                self.retry,
                self.timeout,
                self.metadata,
                self.fallback,
            ),
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> NodeSpec:
        copied = NodeSpec(
            name=self.name,
            fn=self.fn,
            is_async=self.is_async,
            tags=self.tags,
            retry=copy.deepcopy(self.retry, memo),
            timeout=self.timeout,
            metadata=copy.deepcopy(self.metadata, memo),
            fallback=copy.deepcopy(self.fallback, memo),
        )
        memo[id(self)] = copied
        return copied


# --- Private Retryability Helpers ---


def _matches_retry_on(
    exc: BaseException, retry_on: tuple[type[Exception], ...]
) -> bool:
    if isinstance(exc, RemoteNodeError):
        return exc.record.matches(*retry_on) or any(
            issubclass(exc_type, RemoteNodeError) for exc_type in retry_on
        )
    return isinstance(exc, retry_on)


def _is_remote_explicitly_opted_in(
    record: ErrorRecord, retry_on: tuple[type[Exception], ...]
) -> bool:
    return any(
        exc_type is not StreamletError
        and issubclass(exc_type, StreamletError)
        and record.matches(exc_type)
        for exc_type in retry_on
    )


def _is_remote_record_non_retryable(
    record: ErrorRecord, retry_on: tuple[type[Exception], ...]
) -> bool:
    if not record.matches(Exception):
        return True
    if _record_contains_any(record, _NEVER_RETRYABLE_ERRORS):
        return True
    if record.sub_errors:
        return any(
            _is_remote_record_non_retryable(sub, retry_on) for sub in record.sub_errors
        )
    if record.matches(NodeTimeoutError):
        return False
    if record.matches(StreamletError):
        return not _is_remote_explicitly_opted_in(record, retry_on)
    return False


def _is_explicitly_opted_in(
    exc: StreamletError, retry_on: tuple[type[Exception], ...]
) -> bool:
    return any(
        exc_type is not StreamletError
        and issubclass(exc_type, StreamletError)
        and isinstance(exc, exc_type)
        for exc_type in retry_on
    )


def _is_exception_non_retryable(
    exc: BaseException, retry_on: tuple[type[Exception], ...]
) -> bool:
    if isinstance(exc, RemoteNodeError):
        if not exc.record.matches(Exception) or _record_contains_any(
            exc.record, _NEVER_RETRYABLE_ERRORS
        ):
            return True
        inferred = _infer_remote_retryable(exc.record)
        if not exc.retryable and inferred:
            return True
        if exc.retryable and not inferred:
            return False
        return _is_remote_record_non_retryable(exc.record, retry_on)
    if not isinstance(exc, Exception) or isinstance(exc, _NEVER_RETRYABLE_ERRORS):
        return True
    if isinstance(exc, StreamletError) and not exc.retryable:
        return not _is_explicitly_opted_in(exc, retry_on)
    return getattr(exc, "retryable", None) is False


def _contains_non_retryable_exception(
    exc: BaseException,
    retry_on: tuple[type[Exception], ...],
    seen: set[int] | None = None,
) -> bool:
    visited = set() if seen is None else seen
    exc_id = id(exc)
    if exc_id in visited:
        return False
    visited.add(exc_id)
    if _is_exception_non_retryable(exc, retry_on):
        return True
    sub_exceptions = _exception_group_children(exc)
    if sub_exceptions is None:
        return False
    return any(
        _contains_non_retryable_exception(sub, retry_on, visited)
        for sub in sub_exceptions
    )


def _is_exception_retryable(
    exc: BaseException,
    *,
    retry_on: tuple[type[Exception], ...] = (Exception,),
) -> bool:
    return not _contains_non_retryable_exception(exc, retry_on)


# --- Public & Private Helpers: Importable Node Reconstruction ---


def _lookup_qualname(module_obj: Any, qualname: str) -> Any:
    current = module_obj
    for part in qualname.split("."):
        current = getattr(current, part)
    return current


def resolve_node_ref(module: str, qualname: str) -> Callable[..., Any]:
    """Import ``module`` and resolve ``qualname`` to its underlying callable.

    If the resolved attribute is a :class:`~streamlet.Node` (exposing a
    callable ``.spec.fn``), its wrapped function is returned automatically;
    otherwise a plain callable attribute is returned directly.
    """
    _helpers.require_non_empty_str("module", module)
    _helpers.require_non_empty_str("qualname", qualname)
    mod = importlib.import_module(module)
    attr = _lookup_qualname(mod, qualname)
    spec = getattr(attr, "spec", None)
    fn = getattr(spec, "fn", None)
    if callable(fn):
        return cast(Callable[..., Any], fn)
    if callable(attr):
        return cast(Callable[..., Any], attr)
    raise AttributeError(
        f"Resolved target {module}.{qualname} is neither a Node nor a callable"
    )


def _reconstruct_node_spec_by_ref(
    module: str,
    qualname: str,
    state: Mapping[str, Any],
) -> NodeSpec:
    return NodeSpec(fn=resolve_node_ref(module, qualname), **state)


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
    if target_fn is fn or attr is fn:
        return (module, qualname)
    return None


__all__ = [
    "EMPTY_MAPPING",
    "NodePath",
    "NodeSpec",
    "RetryPolicy",
    "resolve_node_ref",
]
