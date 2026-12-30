"""Layer 1c: Lightweight pure value specs (RetryPolicy and NodeSpec)."""

from __future__ import annotations

import copy
import importlib
import inspect
import secrets
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from typing import Any, cast

from streamlet import _helpers, _node_path
from streamlet._helpers import EMPTY_MAPPING
from streamlet._node_path import NodePath
from streamlet.exceptions import FlowDefinitionError


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Declarative retry and capped exponential backoff policy.

    ``retry_if`` further narrows eligibility after ``retry_on`` matching and
    non-retryable exclusion; errors like ``OutputValidationError`` and
    ``RoutingError`` still must be explicitly listed in ``retry_on``.
    """

    max_attempts: int = 3
    delay_seconds: float = 0.1
    backoff_factor: float = 2.0
    max_delay_seconds: float = 30.0
    max_total_seconds: float | None = None
    retry_on: tuple[type[Exception], ...] = (Exception,)
    jitter: float = 0.0
    retry_if: Callable[[BaseException], bool] | None = field(default=None, hash=False)

    def __post_init__(self) -> None:
        max_attempts = _helpers.validate_positive_int("max_attempts", self.max_attempts)
        delay_seconds = _helpers.validate_non_negative_finite(
            "delay_seconds", self.delay_seconds
        )
        backoff_factor = _helpers.validate_positive_finite(
            "backoff_factor", self.backoff_factor
        )
        if backoff_factor < 1.0:
            raise ValueError(f"backoff_factor must be >= 1.0, got {backoff_factor!r}")
        max_delay_seconds = _helpers.validate_non_negative_finite(
            "max_delay_seconds", self.max_delay_seconds
        )
        max_total_seconds = (
            _helpers.validate_positive_finite(
                "max_total_seconds", self.max_total_seconds
            )
            if self.max_total_seconds is not None
            else None
        )
        jitter = _helpers.validate_non_negative_finite("jitter", self.jitter)
        if jitter > 1.0:
            raise ValueError(f"jitter must be within [0.0, 1.0], got {jitter!r}")
        _node_path.validate_exception_types(
            self.retry_on, field_name="retry_on", error_cls=ValueError
        )
        if self.retry_if is not None and not callable(self.retry_if):
            raise FlowDefinitionError("RetryPolicy retry_if must be callable")
        object.__setattr__(self, "max_attempts", max_attempts)
        object.__setattr__(self, "delay_seconds", delay_seconds)
        object.__setattr__(self, "backoff_factor", backoff_factor)
        object.__setattr__(self, "max_delay_seconds", max_delay_seconds)
        object.__setattr__(self, "max_total_seconds", max_total_seconds)
        object.__setattr__(self, "jitter", jitter)

    def should_retry(self, exc: BaseException) -> bool:
        """Return ``True`` when ``exc`` is eligible for another attempt."""
        if not _helpers.is_exception_retryable(exc, retry_on=self.retry_on):
            return False
        if _helpers.exception_group_children(exc) is not None:
            leaves = _helpers.flatten_exception_group(exc)
            matches_type = isinstance(exc, self.retry_on) or (
                bool(leaves) and all(isinstance(leaf, self.retry_on) for leaf in leaves)
            )
            if not matches_type:
                return False
            if self.retry_if is None:
                return True
            return bool(leaves) and all(bool(self.retry_if(leaf)) for leaf in leaves)
        if not isinstance(exc, self.retry_on):
            return False
        return self.retry_if is None or bool(self.retry_if(exc))

    def compute_delay(self, attempt: int) -> float:
        """Compute bounded exponential backoff delay in seconds for ``attempt``."""
        attempt = _helpers.validate_positive_int("attempt", attempt)
        if self.max_delay_seconds == 0.0 or self.delay_seconds == 0.0:
            return 0.0
        try:
            raw_delay = self.delay_seconds * (
                self.backoff_factor ** max(0, attempt - 1)
            )
        except OverflowError:
            raw_delay = self.max_delay_seconds
        base_delay = min(raw_delay, self.max_delay_seconds)
        if self.jitter > 0.0 and base_delay > 0.0:
            unit = secrets.randbelow(1_000_001) / 1_000_000.0
            scaled = base_delay * (1.0 + self.jitter * (2.0 * unit - 1.0))
            return min(max(0.0, scaled), self.max_delay_seconds)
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
    discard_output: bool = False
    metadata: Mapping[str, Any] = field(default=EMPTY_MAPPING, hash=False)
    fallback: Callable[..., Any] | None = field(default=None, hash=False)

    def __post_init__(self) -> None:
        _node_path.require_non_empty_str("NodeSpec name", self.name)
        if not callable(self.fn):
            raise FlowDefinitionError(
                f"NodeSpec fn must be callable, got {type(self.fn).__name__!r}",
                node_name=self.name,
            )
        _helpers.validate_bool("is_async", self.is_async)
        _helpers.validate_bool("discard_output", self.discard_output)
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
        if self.fallback is not None:
            _helpers.validate_fallback_arity(self.fallback, node_name=self.name)
        normalized_tags = _helpers.normalize_tags(self.tags)
        if "*" in normalized_tags:
            raise FlowDefinitionError(
                "Node tags cannot contain wildcard '*'; declare concrete tags "
                "on nodes and use '*' only on NodeExecutor.tags",
                node_name=self.name,
            )
        object.__setattr__(self, "tags", normalized_tags)
        object.__setattr__(
            self, "metadata", _node_path.freeze_node_mapping(self.metadata)
        )

    @property
    def ref(self) -> tuple[str, str] | None:
        """Importable ``(module, qualname)`` reference for ``fn``, or ``None``."""
        return _importable_node_ref(self.fn)

    def __reduce__(self) -> tuple[Any, ...]:
        # Serialize importable @node functions by (module, qualname) reference
        # to keep function identity across workers; fall back to by-value for
        # dynamic callables (closures, lambdas, __main__, redefined symbols).
        ref = _importable_node_ref(self.fn)
        if ref is not None:
            module, qualname = ref
            state = {
                spec_field.name: getattr(self, spec_field.name)
                for spec_field in fields(self)
                if spec_field.name != "fn"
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
                self.discard_output,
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
            discard_output=self.discard_output,
            metadata=copy.deepcopy(self.metadata, memo),
            fallback=copy.deepcopy(self.fallback, memo),
        )
        memo[id(self)] = copied
        return copied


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
    _node_path.require_non_empty_str("module", module)
    _node_path.require_non_empty_str("qualname", qualname)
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
    # Top-level @node binds a Node instance on the module rather than the raw
    # function, so plain pickle/cloudpickle cannot look up fn by name. Verify
    # the live module attribute (or its .spec.fn) is still this exact function
    # before serializing by reference; closures, lambdas, __main__, and shadowed
    # or redefined functions safely fall back to by-value pickling.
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
