"""Pure value specs: RetryPolicy, NodeSpec, and importable node references."""

from __future__ import annotations

import importlib
import inspect
import secrets
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, cast

from streamlet._helpers import (
    EMPTY_MAPPING,
    fallback_arity,
    freeze_mapping,
    inspect_signature,
    normalize_tags,
    require_name,
    validate_finite,
    validate_positive_int,
)
from streamlet.exceptions import (
    FlowDefinitionError,
    InputValidationError,
    RetryExhaustedError,
    StreamletError,
)

_NEVER_RETRY: Final = (FlowDefinitionError, InputValidationError, RetryExhaustedError)
_GENERIC_RETRY_ON: Final = (Exception, StreamletError)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Retry with capped exponential backoff; ``max_total`` bounds the whole loop."""

    max_attempts: int = 3
    delay: float = 0.1
    backoff_factor: float = 2.0
    max_delay: float = 30.0
    max_total: float | None = None
    retry_on: tuple[type[Exception], ...] = (Exception,)
    jitter: float = 0.0
    retry_if: Callable[[BaseException], bool] | None = field(default=None, hash=False)

    def __post_init__(self) -> None:
        validate_positive_int("max_attempts", self.max_attempts)
        validate_finite("delay", self.delay, positive=False)
        validate_finite("max_delay", self.max_delay, positive=False)
        if validate_finite("backoff_factor", self.backoff_factor, positive=True) < 1:
            raise ValueError("backoff_factor must be >= 1.0")
        if not 0.0 <= validate_finite("jitter", self.jitter, positive=False) <= 1:
            raise ValueError("jitter must be within [0.0, 1.0]")
        if self.max_total is not None:
            validate_finite("max_total", self.max_total, positive=True)
        if (
            not isinstance(self.retry_on, tuple)
            or not self.retry_on
            or not all(
                isinstance(t, type) and issubclass(t, Exception) for t in self.retry_on
            )
        ):
            raise ValueError("retry_on must be a non-empty tuple of Exception classes")
        if self.retry_if is not None and not callable(self.retry_if):
            raise FlowDefinitionError("RetryPolicy retry_if must be callable")

    def should_retry(self, exc: BaseException) -> bool:
        """Return ``True`` when ``exc`` deserves another attempt.

        Rules: only ``Exception``; never definition/input/exhausted errors; must
        match ``retry_on``; ``exc.retryable is False`` needs an explicit, more
        specific ``retry_on`` entry; finally ``retry_if`` narrows.
        """
        if not isinstance(exc, Exception) or isinstance(exc, _NEVER_RETRY):
            return False
        if not isinstance(exc, self.retry_on):
            return False
        if getattr(exc, "retryable", None) is False and not any(
            t not in _GENERIC_RETRY_ON and isinstance(exc, t) for t in self.retry_on
        ):
            return False
        return self.retry_if is None or bool(self.retry_if(exc))

    def compute_delay(self, attempt: int) -> float:
        """Return the capped backoff (seconds) slept after failed ``attempt``."""
        validate_positive_int("attempt", attempt)
        try:
            base = self.delay * self.backoff_factor ** (attempt - 1)
        except OverflowError:
            base = self.max_delay
        base = min(base, self.max_delay)
        if self.jitter and base:
            unit = secrets.randbelow(2_000_001) / 1_000_000.0 - 1.0
            base *= 1.0 + self.jitter * unit
        result = min(max(base, 0.0), self.max_delay)
        return 0.0 if result == 0.0 else result


@dataclass(frozen=True, slots=True)
class _CallArity:
    min_pos: int
    max_pos: int | None
    only_star_args: bool
    required_kwonly: str | None
    has_any_params: bool

    def accepts(self, count: int) -> bool:
        return count >= self.min_pos and (self.max_pos is None or count <= self.max_pos)


@dataclass(frozen=True, slots=True)
class NodeSpec:
    """Immutable specification of a leaf node (owned by ``Node``)."""

    name: str
    fn: Callable[..., Any]
    is_async: bool
    tags: frozenset[str] = frozenset()
    retry: RetryPolicy | None = None
    timeout: float | None = None
    validate: bool = True
    metadata: Mapping[str, Any] = field(default=EMPTY_MAPPING, hash=False)
    fallback: Callable[..., Any] | None = field(default=None, hash=False)
    call_arity: _CallArity = field(init=False, repr=False, compare=False, hash=False)
    fallback_arity: int = field(init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        require_name("NodeSpec name", self.name)
        if not callable(self.fn):
            raise FlowDefinitionError(
                "NodeSpec fn must be callable", node_name=self.name
            )
        if self.retry is not None and not isinstance(self.retry, RetryPolicy):
            raise TypeError(
                "NodeSpec retry must be RetryPolicy or None, "
                f"got {type(self.retry).__name__}"
            )
        if self.timeout is not None:
            validate_finite("timeout", self.timeout, positive=True)
        fb_arity = (
            0
            if self.fallback is None
            else fallback_arity(self.fallback, node_name=self.name)
        )
        object.__setattr__(self, "tags", normalize_tags(self.tags))
        object.__setattr__(self, "metadata", freeze_mapping(self.metadata))
        object.__setattr__(self, "call_arity", _arity(self.fn, self.name))
        object.__setattr__(self, "fallback_arity", fb_arity)

    @property
    def ref(self) -> tuple[str, str] | None:
        """Importable ``(module, qualname)`` for ``fn`` (``None`` if not importable)."""
        fn = self.fn
        module = getattr(fn, "__module__", None)
        qualname = getattr(fn, "__qualname__", None)
        if not inspect.isfunction(fn) or not module or module == "__main__":
            return None
        mod = sys.modules.get(module)
        if (
            mod is None
            or getattr(mod, "__spec__", None) is None
            or not isinstance(qualname, str)
            or not qualname
        ):
            return None
        try:
            attr = _lookup(mod, qualname)
        except Exception:
            return None
        return (module, qualname) if fn in (attr, getattr(attr, "fn", None)) else None


def resolve_node_ref(module: str, qualname: str) -> Callable[..., Any]:
    """Import ``module.qualname``; a ``Node`` attribute resolves to its ``.fn``."""
    require_name("module", module)
    require_name("qualname", qualname)
    attr = _lookup(importlib.import_module(module), qualname)
    fn = getattr(getattr(attr, "spec", None), "fn", attr)
    if not callable(fn):
        raise AttributeError(f"{module}.{qualname} is neither a Node nor a callable")
    return cast(Callable[..., Any], fn)


def _lookup(obj: Any, qualname: str) -> Any:
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _arity(fn: Callable[..., Any], name: str) -> _CallArity:
    params = tuple(inspect_signature(fn, node_name=name).parameters.values())
    empty = inspect.Parameter.empty
    pos = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    star = any(p.kind is p.VAR_POSITIONAL for p in params)
    return _CallArity(
        min_pos=sum(p.default is empty for p in pos),
        max_pos=None if star else len(pos),
        only_star_args=star and not pos,
        required_kwonly=next(
            (p.name for p in params if p.kind is p.KEYWORD_ONLY and p.default is empty),
            None,
        ),
        has_any_params=bool(params),
    )


__all__ = ["NodeSpec", "RetryPolicy", "resolve_node_ref"]
