"""Layer 2: Immutable workflow step models, retry policy, step paths, and hashing."""

from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import secrets
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal, TypeAlias, cast
from urllib.parse import quote

from streamlet._helpers import (
    EMPTY_MAPPING,
    UNCATCHABLE_ERRORS,
    _contains_non_retryable_exception,
    assert_all_step_types_covered,
    flatten_exception_group,
    freeze_mapping,
    freeze_step_mapping,
    normalize_tags,
    require_non_empty_str,
    validate_bool,
    validate_exception_types,
    validate_non_negative_finite,
    validate_positive_finite,
    validate_positive_int,
)
from streamlet._route_key import (
    contains_nan,
    encode_json,
    normalize_route_key,
    qualified_name,
    route_key_equals,
)
from streamlet.exceptions import FlowDefinitionError

__all__ = [
    "CAUGHT_ERROR",
    "EMPTY_MAPPING",
    "STEP_TYPES",
    "AliasStep",
    "BoundStep",
    "CatchStep",
    "CustomStep",
    "EachStep",
    "ErrorSentinel",
    "FlowStep",
    "LoopStep",
    "NodeSpec",
    "NodeStep",
    "OutputRef",
    "ParallelStep",
    "RetryPolicy",
    "RouteStep",
    "SafeStep",
    "SequenceStep",
    "StepPath",
    "default_flow_name",
    "extract_subflow_step",
    "format_step_path",
    "freeze_mapping",
    "iter_children_with_segments",
    "parse_step_path",
    "structure_hash",
    "walk_steps",
]

StepPath: TypeAlias = tuple[str, ...]


# --- Leaf Node Specification & Retry Policy ---


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Declarative retry and capped exponential backoff policy."""

    max_attempts: int = 3
    delay_seconds: float = 0.1
    backoff_factor: float = 2.0
    max_delay_seconds: float = 30.0
    max_total_seconds: float | None = None
    retry_on: tuple[type[Exception], ...] = (Exception,)
    jitter: float = 0.0

    def __post_init__(self) -> None:
        max_attempts = validate_positive_int("max_attempts", self.max_attempts)
        delay_seconds = validate_non_negative_finite(
            "delay_seconds", self.delay_seconds
        )
        backoff_factor = validate_positive_finite("backoff_factor", self.backoff_factor)
        if backoff_factor < 1.0:
            raise ValueError(f"backoff_factor must be >= 1.0, got {backoff_factor!r}")
        max_delay_seconds = validate_non_negative_finite(
            "max_delay_seconds", self.max_delay_seconds
        )
        max_total_seconds = (
            validate_positive_finite("max_total_seconds", self.max_total_seconds)
            if self.max_total_seconds is not None
            else None
        )
        jitter = validate_non_negative_finite("jitter", self.jitter)
        if jitter > 1.0:
            raise ValueError(f"jitter must be within [0.0, 1.0], got {jitter!r}")
        validate_exception_types(
            self.retry_on, field_name="retry_on", error_cls=ValueError
        )
        object.__setattr__(self, "max_attempts", max_attempts)
        object.__setattr__(self, "delay_seconds", delay_seconds)
        object.__setattr__(self, "backoff_factor", backoff_factor)
        object.__setattr__(self, "max_delay_seconds", max_delay_seconds)
        object.__setattr__(self, "max_total_seconds", max_total_seconds)
        object.__setattr__(self, "jitter", jitter)

    def should_retry(self, exc: BaseException) -> bool:
        """Return ``True`` when ``exc`` is eligible for another attempt."""
        if _contains_non_retryable_exception(exc, self.retry_on):
            return False
        if isinstance(exc, self.retry_on):
            return True
        leaves = flatten_exception_group(exc)
        return bool(leaves) and all(isinstance(leaf, self.retry_on) for leaf in leaves)

    def compute_delay(self, attempt: int) -> float:
        """Compute bounded exponential backoff delay in seconds for ``attempt``."""
        attempt = validate_positive_int("attempt", attempt)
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

    id: str
    name: str
    fn: Callable[..., Any]
    is_async: bool
    tags: frozenset[str] = frozenset()
    retry: RetryPolicy | None = None
    timeout_seconds: float | None = None
    discard_output: bool = False
    metadata: Mapping[str, Any] = field(default=EMPTY_MAPPING, hash=False)

    def __post_init__(self) -> None:
        require_non_empty_str("NodeSpec id", self.id)
        require_non_empty_str("NodeSpec name", self.name)
        if not callable(self.fn):
            raise FlowDefinitionError(
                f"NodeSpec fn must be callable, got {type(self.fn).__name__!r}",
                node_name=self.name,
            )
        validate_bool("is_async", self.is_async)
        validate_bool("discard_output", self.discard_output)
        if self.retry is not None and not isinstance(self.retry, RetryPolicy):
            raise TypeError(
                "NodeSpec retry must be RetryPolicy or None, "
                f"got {type(self.retry).__name__}"
            )
        if self.timeout_seconds is not None:
            validated_timeout = validate_positive_finite(
                "timeout_seconds", self.timeout_seconds
            )
            object.__setattr__(self, "timeout_seconds", validated_timeout)
        object.__setattr__(self, "tags", normalize_tags(self.tags))
        object.__setattr__(self, "metadata", freeze_step_mapping(self.metadata))

    def __reduce__(self) -> tuple[Any, ...]:
        # Serialize importable @node functions by (module, qualname) reference
        # to keep function identity across workers; fall back to by-value for
        # dynamic callables (closures, lambdas, __main__, redefined symbols).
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
                    self.timeout_seconds,
                    self.discard_output,
                    self.metadata,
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
                self.timeout_seconds,
                self.discard_output,
                self.metadata,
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
            timeout_seconds=self.timeout_seconds,
            discard_output=self.discard_output,
            metadata=copy.deepcopy(self.metadata, memo),
        )
        memo[id(self)] = copied
        return copied


# --- Immutable Flow Step Algebra (11 Step Types) ---


@dataclass(frozen=True, slots=True)
class NodeStep:
    """Leaf step wrapping a :class:`NodeSpec`."""

    spec: NodeSpec


@dataclass(frozen=True, slots=True)
class BoundStep:
    """Step binding positional/keyword arguments onto an entry layer.

    ``args`` and ``kwargs`` preserve exact caller argument types (including
    mutable or unhashable objects such as ``list``, ``dict``, or locks) while
    remaining excluded from ``__hash__`` so ``BoundStep`` is always safely hashable.
    """

    step: FlowStep
    args: tuple[Any, ...] = field(default=(), hash=False)
    kwargs: Mapping[str, Any] = field(default=EMPTY_MAPPING, hash=False)

    def __post_init__(self) -> None:
        args_tuple = tuple(self.args)
        frozen_kwargs = freeze_mapping(self.kwargs, recursive=False)
        for arg in args_tuple:
            _reject_nested_step_sentinel(arg)
        for value in frozen_kwargs.values():
            _reject_nested_step_sentinel(value)
        object.__setattr__(self, "args", args_tuple)
        object.__setattr__(self, "kwargs", frozen_kwargs)


@dataclass(frozen=True, slots=True)
class SequenceStep:
    """Sequential pipeline step with automatic associative flattening."""

    steps: tuple[FlowStep, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", _flatten_steps(self.steps))


@dataclass(frozen=True, slots=True)
class ParallelStep:
    """Static parallel fan-out returning a tuple of branch outputs."""

    branches: tuple[FlowStep, ...]

    def __post_init__(self) -> None:
        branches = tuple(self.branches)
        if not branches:
            raise FlowDefinitionError("ParallelStep requires at least one branch")
        object.__setattr__(self, "branches", branches)


@dataclass(frozen=True, slots=True)
class EachStep:
    """Dynamic parallel fan-out applying ``body`` over each item in an iterable."""

    body: FlowStep
    concurrency: int | None = None

    def __post_init__(self) -> None:
        if self.concurrency is not None:
            try:
                validated = validate_positive_int("concurrency", self.concurrency)
            except (TypeError, ValueError) as exc:
                raise FlowDefinitionError(str(exc)) from exc
            object.__setattr__(self, "concurrency", validated)


@dataclass(frozen=True, slots=True)
class RouteStep:
    """Conditional branch table keyed by upstream output."""

    branches: tuple[tuple[Any, FlowStep], ...] = ()
    default: FlowStep | None = None

    def __post_init__(self) -> None:
        branches = tuple((key, branch) for key, branch in self.branches)
        if not branches and self.default is None:
            raise FlowDefinitionError(
                "RouteStep requires at least one branch or a default"
            )
        for key, _ in branches:
            if contains_nan(key):
                raise FlowDefinitionError("RouteStep key cannot contain NaN")
        object.__setattr__(self, "branches", branches)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RouteStep):
            return NotImplemented
        return (
            self.default == other.default
            and len(self.branches) == len(other.branches)
            and all(
                route_key_equals(left_key, right_key) and left_branch == right_branch
                for (left_key, left_branch), (right_key, right_branch) in zip(
                    self.branches, other.branches, strict=True
                )
            )
        )

    def __hash__(self) -> int:
        return hash((tuple(branch for _, branch in self.branches), self.default))


@dataclass(frozen=True, slots=True)
class CatchStep:
    """Exception-handling step with grouped typed handlers and optional default."""

    primary: FlowStep
    handlers: tuple[tuple[tuple[type[Exception], ...], FlowStep], ...] = ()
    default: FlowStep | None = None

    def __post_init__(self) -> None:
        if not self.handlers and self.default is None:
            raise FlowDefinitionError(
                "CatchStep requires at least one handler or a default"
            )
        normalized: list[tuple[tuple[type[Exception], ...], FlowStep]] = []
        for exc_spec, handler in self.handlers:
            exc_types: Any = exc_spec if isinstance(exc_spec, tuple) else (exc_spec,)
            validate_exception_types(
                exc_types, field_name="CatchStep", error_cls=FlowDefinitionError
            )
            for exc_type in exc_types:
                if issubclass(exc_type, UNCATCHABLE_ERRORS):
                    raise FlowDefinitionError(
                        f"CatchStep cannot handle uncatchable error {exc_type.__name__}"
                    )
            normalized.append((exc_types, handler))
        object.__setattr__(self, "handlers", tuple(normalized))


@dataclass(frozen=True, slots=True)
class SafeStep:
    """Fault-isolation step capturing outcomes into :class:`Result`."""

    step: FlowStep


@dataclass(frozen=True, slots=True)
class LoopStep:
    """Bounded loop step supporting fixed counts and predicate stopping."""

    body: FlowStep
    max_steps: int
    until: Callable[[Any], Any] | None = None

    def __post_init__(self) -> None:
        try:
            validated = validate_positive_int("max_steps", self.max_steps)
        except (TypeError, ValueError) as exc:
            raise FlowDefinitionError(str(exc)) from exc
        object.__setattr__(self, "max_steps", validated)
        if self.until is not None and not callable(self.until):
            raise FlowDefinitionError("LoopStep until predicate must be callable")


@dataclass(frozen=True, slots=True)
class AliasStep:
    """Lexical alias step enabling unambiguous ``.output`` references."""

    alias: str
    step: FlowStep

    def __post_init__(self) -> None:
        require_non_empty_str("AliasStep alias", self.alias)


@dataclass(frozen=True, slots=True)
class CustomStep:
    """Open extension step interpreted by custom ``ExtensionHandler`` plugins."""

    kind: str
    name: str
    config: Mapping[str, Any] = field(default=EMPTY_MAPPING, hash=False)
    children: tuple[FlowStep, ...] = ()
    pipe_out: Literal["single", "empty"] = "single"
    child_pipe: Literal["inherit", "single", "empty"] = "inherit"

    def __post_init__(self) -> None:
        require_non_empty_str("CustomStep kind", self.kind)
        require_non_empty_str("CustomStep name", self.name)
        if self.pipe_out not in ("single", "empty"):
            raise FlowDefinitionError(f"Invalid CustomStep pipe_out: {self.pipe_out!r}")
        if self.child_pipe not in ("inherit", "single", "empty"):
            raise FlowDefinitionError(
                f"Invalid CustomStep child_pipe: {self.child_pipe!r}"
            )
        object.__setattr__(self, "config", freeze_step_mapping(self.config))
        object.__setattr__(self, "children", tuple(self.children))


FlowStep: TypeAlias = (
    NodeStep
    | BoundStep
    | SequenceStep
    | ParallelStep
    | EachStep
    | RouteStep
    | CatchStep
    | SafeStep
    | LoopStep
    | AliasStep
    | CustomStep
)

STEP_TYPES: Final[tuple[type[Any], ...]] = (
    NodeStep,
    BoundStep,
    SequenceStep,
    ParallelStep,
    EachStep,
    RouteStep,
    CatchStep,
    SafeStep,
    LoopStep,
    AliasStep,
    CustomStep,
)


# --- Sentinels & Output References ---


class ErrorSentinel:
    """Singleton placeholder replaced with the active ``ErrorRecord`` in catch."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "CAUGHT_ERROR"

    def __reduce__(self) -> str:
        return "CAUGHT_ERROR"


CAUGHT_ERROR: Final[ErrorSentinel] = ErrorSentinel()


@dataclass(frozen=True, slots=True)
class OutputRef:
    """Lexical output reference to a NodeStep, BoundStep, AliasStep, or CustomStep."""

    target: FlowStep

    def __post_init__(self) -> None:
        if not isinstance(self.target, (NodeStep, BoundStep, AliasStep, CustomStep)):
            raise FlowDefinitionError(
                f"Invalid OutputRef target {type(self.target).__name__!r}; "
                "wrap with alias('name', flow)"
            )
        underlying = _unwrap_output_target(self.target)
        if isinstance(underlying, NodeStep) and underlying.spec.discard_output:
            raise FlowDefinitionError(
                f"Cannot reference .output of discard_output node "
                f"{underlying.spec.name!r}"
            )
        if isinstance(underlying, CustomStep) and underlying.pipe_out == "empty":
            raise FlowDefinitionError(
                "Cannot reference .output of pipe_out='empty' custom step "
                f"{underlying.kind}:{underlying.name!r}"
            )


# --- Public Hashing, Path Formatting & Tree Traversal Utilities ---


def structure_hash(step: FlowStep) -> str:
    """Compute a deterministic SHA-256 hex hash of ``step``'s workflow structure."""
    output_paths_by_id: dict[int, list[str]] = {}
    _collect_output_paths(step, (), output_paths_by_id)
    tokens: list[str] = []
    _append_hash_tokens(step, tokens, output_paths_by_id)
    return hashlib.sha256("\x1f".join(tokens).encode("utf-8")).hexdigest()


def format_step_path(segments: StepPath) -> str:
    """Render a canonical ``StepPath`` tuple as a ``/``-prefixed string."""
    if not isinstance(segments, tuple):
        raise FlowDefinitionError(
            f"step_path segments must be a tuple, got {type(segments).__name__}"
        )
    if not segments:
        return "/"
    for segment in segments:
        if not isinstance(segment, str) or not segment or "/" in segment:
            raise FlowDefinitionError(f"Invalid step_path segment: {segment!r}")
    return "/" + "/".join(segments)


def parse_step_path(rendered: str) -> StepPath:
    """Parse a canonical rendered ``step_path`` string back into segments."""
    if not isinstance(rendered, str) or not rendered.startswith("/"):
        raise FlowDefinitionError(
            f"Invalid step_path (must start with '/'): {rendered!r}"
        )
    if rendered == "/":
        return ()
    parts = rendered[1:].split("/")
    if any(not part for part in parts):
        raise FlowDefinitionError(f"Invalid step_path with empty segment: {rendered!r}")
    return tuple(parts)


def iter_children_with_segments(step: FlowStep) -> Iterator[tuple[StepPath, FlowStep]]:
    """Yield ``(relative_segments, child_step)`` pairs in canonical order."""
    yield from _CHILD_SEGMENTS[type(step)](step)


def walk_steps(step: FlowStep) -> Iterator[FlowStep]:
    """Yield every step node in ``step`` in deterministic pre-order."""
    yield step
    for _, child in iter_children_with_segments(step):
        yield from walk_steps(child)


def default_flow_name(step: FlowStep) -> str:
    """Return the default display flow name derived from ``step``."""
    if isinstance(step, AliasStep):
        return step.alias
    if isinstance(step, NodeStep):
        return step.spec.name
    return "flow"


def extract_subflow_step(value: Any) -> FlowStep | None:
    """Return the underlying :data:`FlowStep` if ``value`` is a ``Flow`` or step."""
    if isinstance(value, STEP_TYPES):
        return cast(FlowStep, value)
    if getattr(type(value), "_is_streamlet_flow", False) is True:
        inner = getattr(value, "step", None)
        if isinstance(inner, STEP_TYPES):
            return cast(FlowStep, inner)
    return None


# --- Internal Step-Path Constants & Builders ---


PATH_ROUTE_DECISION: Final[str] = "$route"
PATH_ROUTE_DEFAULT: Final[str] = "r*"
PATH_CATCH_TRY: Final[str] = "try"
PATH_CATCH_DEFAULT: Final[str] = "fb*"
PATH_SAFE: Final[str] = "safe"
PATH_SUBFLOW: Final[str] = "$sub"
PATH_EACH_WILDCARD: Final[str] = "m*"
PATH_LOOP_WILDCARD: Final[str] = "i*"


def flatten_sequence(*steps: FlowStep) -> FlowStep:
    """Compose steps sequentially with associative flattening."""
    flat = _flatten_steps(steps)
    if len(flat) == 1:
        return flat[0]
    return SequenceStep(steps=flat)


def sequence_segment(index: int) -> str:
    """Return canonical ``SequenceStep`` segment ``s{index}``."""
    return f"s{index}"


def parallel_segment(index: int) -> str:
    """Return canonical ``ParallelStep`` segment ``p{index}``."""
    return f"p{index}"


def each_segment(index: int) -> str:
    """Return canonical ``EachStep`` item segment ``m{index}``."""
    return f"m{index}"


def loop_segment(index: int) -> str:
    """Return canonical ``LoopStep`` iteration segment ``i{index}``."""
    return f"i{index}"


def route_branch_segment(index: int) -> str:
    """Return canonical ``RouteStep`` branch segment ``r{index}``."""
    return f"r{index}"


def catch_handler_segment(index: int) -> str:
    """Return canonical ``CatchStep`` handler segment ``fb{index}``."""
    return f"fb{index}"


def alias_segment(alias: str) -> str:
    """Return bijectively escaped ``AliasStep`` segment ``n[{alias}]``."""
    return f"n[{_escape_segment(alias)}]"


def node_segment(name: str) -> str:
    """Return bijectively escaped leaf node segment ``@{name}``."""
    return f"@{_escape_segment(name)}"


def custom_segment(kind: str, name: str) -> str:
    """Return bijectively escaped ``CustomStep`` segment ``x[{kind}:{name}]``."""
    return f"x[{_escape_segment(kind)}:{_escape_segment(name)}]"


def custom_child_segment(index: int, invocation: int = 1) -> str:
    """Return canonical ``CustomStep`` child segment ``c{i}`` or ``c{i}#{n}``."""
    return f"c{index}" if invocation == 1 else f"c{index}#{invocation}"


def bound_arg_path(base: StepPath, bind_depth: int, index: int) -> StepPath:
    """Return canonical ``resolved_refs`` key for positional ``BoundStep`` arg."""
    return (*base, *("$bind",) * bind_depth, f"$arg[{index}]")


def bound_kwarg_path(base: StepPath, bind_depth: int, key: str) -> StepPath:
    """Return canonical ``resolved_refs`` key for keyword ``BoundStep`` arg."""
    return (*base, *("$bind",) * bind_depth, f"$kw[{key}]")


# --- Private Helpers: Pickling, Escaping, Traversal, and Hashing ---


def _escape_segment(ident: str) -> str:
    return quote(ident, safe="-._~")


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
    timeout_seconds: float | None,
    discard_output: bool,
    metadata: Mapping[str, Any],
) -> NodeSpec:
    return NodeSpec(
        id=id,
        name=name,
        fn=_resolve_node_fn(module, qualname),
        is_async=is_async,
        tags=tags,
        retry=retry,
        timeout_seconds=timeout_seconds,
        discard_output=discard_output,
        metadata=metadata,
    )


def _importable_node_ref(fn: Callable[..., Any]) -> tuple[str, str] | None:
    # Top-level @node replaces the module attribute with a Node wrapper rather
    # than the raw function, so plain pickle/cloudpickle cannot look up fn by
    # name. Verify the live module attribute's .spec.fn is still this exact
    # function before serializing by reference; closures, lambdas, __main__,
    # and shadowed/redefined functions safely fall back to by-value pickling.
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


def _contains_nested_step_sentinel(value: Any, seen: set[int]) -> bool:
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
            _contains_nested_step_sentinel(entry_key, seen)
            or _contains_nested_step_sentinel(entry_val, seen)
            for entry_key, entry_val in value.items()
        )
    return any(_contains_nested_step_sentinel(item, seen) for item in value)


def _reject_nested_step_sentinel(value: Any) -> None:
    if isinstance(value, (OutputRef, ErrorSentinel)):
        return
    if isinstance(
        value, (list, tuple, set, frozenset, Mapping)
    ) and _contains_nested_step_sentinel(value, set()):
        raise FlowDefinitionError(
            "OutputRef and CAUGHT_ERROR must be passed directly as node "
            "arguments, not nested inside containers"
        )


def _flatten_steps(steps: Iterable[FlowStep]) -> tuple[FlowStep, ...]:
    flat = [
        inner
        for item in steps
        for inner in (item.steps if isinstance(item, SequenceStep) else (item,))
    ]
    if not flat:
        raise FlowDefinitionError("SequenceStep requires at least one step")
    return tuple(flat)


def _unwrap_output_target(step: FlowStep) -> FlowStep:
    current = step
    while isinstance(current, (BoundStep, AliasStep)):
        current = current.step
    return current


def _route_children(step: RouteStep) -> list[tuple[StepPath, FlowStep]]:
    children: list[tuple[StepPath, FlowStep]] = [
        ((route_branch_segment(index),), branch)
        for index, (_, branch) in enumerate(step.branches)
    ]
    if step.default is not None:
        children.append(((PATH_ROUTE_DEFAULT,), step.default))
    return children


def _catch_children(step: CatchStep) -> list[tuple[StepPath, FlowStep]]:
    children: list[tuple[StepPath, FlowStep]] = [((PATH_CATCH_TRY,), step.primary)]
    for index, (_, handler) in enumerate(step.handlers):
        children.append(((catch_handler_segment(index),), handler))
    if step.default is not None:
        children.append(((PATH_CATCH_DEFAULT,), step.default))
    return children


def _custom_children(step: CustomStep) -> Iterable[tuple[StepPath, FlowStep]]:
    segment = custom_segment(step.kind, step.name)
    return (
        ((segment, custom_child_segment(index)), child)
        for index, child in enumerate(step.children)
    )


_CHILD_SEGMENTS: Final[
    dict[type[Any], Callable[[Any], Iterable[tuple[StepPath, FlowStep]]]]
] = {
    NodeStep: lambda _step: (),
    BoundStep: lambda step: (((), step.step),),
    SequenceStep: lambda step: (
        ((sequence_segment(index),), item) for index, item in enumerate(step.steps)
    ),
    ParallelStep: lambda step: (
        ((parallel_segment(index),), branch)
        for index, branch in enumerate(step.branches)
    ),
    EachStep: lambda step: (((PATH_EACH_WILDCARD,), step.body),),
    RouteStep: _route_children,
    CatchStep: _catch_children,
    SafeStep: lambda step: (((PATH_SAFE,), step.step),),
    LoopStep: lambda step: (((PATH_LOOP_WILDCARD,), step.body),),
    AliasStep: lambda step: (((alias_segment(step.alias),), step.step),),
    CustomStep: _custom_children,
}
assert_all_step_types_covered(_CHILD_SEGMENTS, STEP_TYPES, "steps._CHILD_SEGMENTS")


def _step_output_path(step: FlowStep, base: StepPath) -> StepPath | None:
    if isinstance(step, NodeStep):
        return (*base, node_segment(step.spec.name))
    if isinstance(step, AliasStep):
        return (*base, alias_segment(step.alias))
    if isinstance(step, CustomStep):
        return (*base, custom_segment(step.kind, step.name))
    if isinstance(step, BoundStep):
        return base
    return None


def _collect_output_paths(
    step: FlowStep, base: StepPath, index: dict[int, list[str]]
) -> None:
    own_path = _step_output_path(step, base)
    if own_path is not None:
        index.setdefault(id(step), []).append(format_step_path(own_path))
    for segments, child in iter_children_with_segments(step):
        _collect_output_paths(child, (*base, *segments), index)


def _describe_bound_arg(value: Any, output_paths: Mapping[int, list[str]]) -> Any:
    if value is CAUGHT_ERROR:
        return "E"
    if isinstance(value, OutputRef):
        paths = output_paths.get(id(value.target))
        if paths:
            return ["R", paths]
        return ["R?", type(value.target).__name__]
    return "V"


def _hash_bound_step(
    step: BoundStep, output_paths: Mapping[int, list[str]]
) -> list[Any]:
    arg_tags = [_describe_bound_arg(arg, output_paths) for arg in step.args]
    kw_tags = [
        [key, _describe_bound_arg(step.kwargs[key], output_paths)]
        for key in sorted(step.kwargs)
    ]
    return ["BoundStep", arg_tags, kw_tags]


def _hash_route_step(
    step: RouteStep, _output_paths: Mapping[int, list[str]]
) -> list[Any]:
    keys = [normalize_route_key(key) for key, _ in step.branches]
    return ["RouteStep", len(step.branches), keys, step.default is not None]


def _hash_catch_step(
    step: CatchStep, _output_paths: Mapping[int, list[str]]
) -> list[Any]:
    handlers = [
        [qualified_name(exc_type) for exc_type in exc_types]
        for exc_types, _ in step.handlers
    ]
    return ["CatchStep", len(step.handlers), handlers, step.default is not None]


_HASH_BUILDERS: Final[
    dict[type[Any], Callable[[Any, Mapping[int, list[str]]], list[Any]]]
] = {
    NodeStep: lambda step, _: [
        "NodeStep",
        step.spec.id,
        step.spec.name,
        step.spec.discard_output,
    ],
    BoundStep: _hash_bound_step,
    SequenceStep: lambda step, _: ["SequenceStep", len(step.steps)],
    ParallelStep: lambda step, _: ["ParallelStep", len(step.branches)],
    EachStep: lambda _step, _: ["EachStep"],
    RouteStep: _hash_route_step,
    CatchStep: _hash_catch_step,
    SafeStep: lambda _step, _: ["SafeStep"],
    LoopStep: lambda step, _: [
        "LoopStep",
        step.max_steps,
        qualified_name(step.until) if step.until else None,
    ],
    AliasStep: lambda step, _: ["AliasStep", step.alias],
    CustomStep: lambda step, _: [
        "CustomStep",
        step.kind,
        step.name,
        step.pipe_out,
        step.child_pipe,
        len(step.children),
    ],
}
assert_all_step_types_covered(_HASH_BUILDERS, STEP_TYPES, "steps._HASH_BUILDERS")


def _append_hash_tokens(
    step: FlowStep, tokens: list[str], output_paths: Mapping[int, list[str]]
) -> None:
    tokens.append("(")
    tokens.append(encode_json(_HASH_BUILDERS[type(step)](step, output_paths)))
    for segments, child in iter_children_with_segments(step):
        tokens.append(encode_json(list(segments)))
        _append_hash_tokens(child, tokens, output_paths)
    tokens.append(")")
