"""Pure declaration Intermediate Representation (IR) and typing helpers."""

from __future__ import annotations

import builtins
import collections.abc
import functools
import inspect
import itertools
import logging
import sys
import types
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import (
    Annotated,
    Any,
    ClassVar,
    ForwardRef,
    Generic,
    Literal,
    Protocol,
    TypeAlias,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    runtime_checkable,
)

from pydantic import (
    ConfigDict,
    PydanticSchemaGenerationError,
    PydanticUndefinedAnnotation,
    PydanticUserError,
    TypeAdapter,
)
from pydantic_core import SchemaError, core_schema

from . import exceptions as _streamlet_exc
from .exceptions import WiringError
from .retry import RetryPolicy

__all__ = [
    "CallKind",
    "Depends",
    "FallbackVertex",
    "FlowGraph",
    "GraphEdge",
    "GraphEdgeKind",
    "GraphNode",
    "GraphNodeKind",
    "GraphSpec",
    "LoopVertex",
    "MapVertex",
    "NextTransition",
    "NodeSpec",
    "ParallelVertex",
    "PortSpec",
    "Result",
    "RouteTransition",
    "ScopeVertex",
    "TaskVertex",
    "Transition",
    "Vertex",
    "build_node_signature",
    "build_port_spec",
    "build_type_adapter",
    "get_func_name",
    "inspect_callable",
    "is_subflow_annotation",
    "is_union_origin",
    "merge_bound_call",
    "next_node_uid",
    "next_vertex_id",
    "normalize_tags",
    "register_flow_type",
    "strip_depends_metadata",
    "unwrap_annotated",
    "wrap_result_annotation",
]

logger = logging.getLogger(__name__)

T = TypeVar("T")
CallKind: TypeAlias = Literal["sync", "async"]
GraphNodeKind: TypeAlias = Literal[
    "task",
    "scope",
    "parallel",
    "map",
    "loop",
    "fallback",
    "subflow",
]
GraphEdgeKind: TypeAlias = Literal[
    "next",
    "route",
    "default",
    "loop",
    "fallback",
    "depends",
]

_VERTEX_COUNTER = itertools.count(1)
_NODE_UID_COUNTER = itertools.count(1)
_UNION_ORIGINS: tuple[Any, ...] = (Union, getattr(types, "UnionType", Union))
_NON_SEQUENCE_TYPES: tuple[type[Any], ...] = (
    str,
    bytes,
    bytearray,
    collections.abc.Mapping,
)
_VAR_PARAM_KINDS: tuple[inspect._ParameterKind, ...] = (
    inspect.Parameter.VAR_POSITIONAL,
    inspect.Parameter.VAR_KEYWORD,
)
_SKIP_ADAPTER_ERRORS: tuple[type[Exception], ...] = (
    PydanticSchemaGenerationError,
    PydanticUndefinedAnnotation,
    SchemaError,
    NameError,
    TypeError,
)
_SKIP_ADAPTER_RETRY_ERRORS: tuple[type[Exception], ...] = (
    PydanticUserError,
    *_SKIP_ADAPTER_ERRORS,
)
_REGISTERED_FLOW_TYPES: tuple[type[Any], ...] = ()


def next_vertex_id(prefix: str = "v") -> str:
    """Allocate a process-unique vertex identifier."""
    return f"{prefix}{next(_VERTEX_COUNTER)}"


def next_node_uid() -> int:
    """Allocate a process-unique monotonically increasing node identifier."""
    return next(_NODE_UID_COUNTER)


def get_func_name(func: Any, fallback_name: str | None = None) -> str:
    """Resolve a human-readable callable name.

    Args:
        func: Callable or wrapped object to inspect.
        fallback_name: Optional fallback when no non-empty name is found.

    Returns:
        Best available string name for ``func``.
    """
    raw_name = getattr(func, "__name__", None)
    if isinstance(raw_name, str) and raw_name:
        return raw_name
    alt_name = getattr(func, "name", None)
    if isinstance(alt_name, str) and alt_name:
        return alt_name
    if fallback_name:
        return fallback_name
    return "unknown_function"


def normalize_tags(tags: Iterable[str] | str | None) -> frozenset[str]:
    """Normalize a tag string or iterable of tag strings into a frozenset.

    Rejects non-strings, ``bytes``, ``bytearray``, empty strings, and
    whitespace-only strings while preserving the exact non-empty tag strings
    (no automatic ``.strip()``).

    Args:
        tags: Raw tag input.

    Returns:
        Normalized immutable set of tags.

    Raises:
        TypeError: If ``tags`` or any element is not a valid ``str``.
        ValueError: If any tag is empty or whitespace-only.
    """
    raw: Any = tags
    if raw is None:
        return frozenset()
    if isinstance(raw, str):
        if not raw.strip():
            raise ValueError("tag cannot be empty or whitespace-only")
        return frozenset({raw})
    if isinstance(raw, (bytes, bytearray)) or not isinstance(raw, Iterable):
        raise TypeError(
            f"tags must be a str, Iterable[str], or None, got {type(raw).__name__}"
        )
    normalized: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise TypeError(f"each tag must be a str, got {type(item).__name__}")
        if not item.strip():
            raise ValueError("tag cannot be empty or whitespace-only")
        normalized.append(item)
    return frozenset(normalized)


@dataclass(frozen=True, eq=False)
class Depends:
    """Explicit upstream node dependency marker for ``typing.Annotated``.

    Uses identity equality and hashing (``eq=False``) so ``Annotated[T,
    Depends(node)]`` remains safely hashable inside ``functools.lru_cache``.
    Dependency target validity is checked during wiring compilation.

    Attributes:
        node: Referenced upstream node object.
    """

    node: Any


@dataclass(frozen=True)
class GraphNode:
    """Deeply immutable public node snapshot in a compiled :class:`FlowGraph`."""

    id: str
    name: str
    kind: GraphNodeKind
    tags: frozenset[str] = field(default_factory=frozenset)
    retry: RetryPolicy | None = None
    timeout: float | None = None
    parent_id: str | None = None
    try_mode: bool = False


@dataclass(frozen=True)
class GraphEdge:
    """Deeply immutable public directed edge in a compiled :class:`FlowGraph`."""

    source: str
    target: str
    kind: GraphEdgeKind = "next"
    label: str | None = None


@dataclass(frozen=True)
class FlowGraph:
    """Deeply immutable read-only snapshot of a compiled workflow DAG."""

    name: str | None
    entry_id: str
    output_ids: tuple[str, ...]
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]


@runtime_checkable
class _NodeLike(Protocol):
    """Internal structural protocol satisfied by ``Node`` instances."""

    spec: NodeSpec

    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the node synchronously."""
        ...

    def arun(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the node asynchronously."""
        ...


@runtime_checkable
class _FlowLike(Protocol):
    """Internal structural protocol satisfied by ``Flow`` instances."""

    _graph_spec: GraphSpec

    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the flow synchronously."""
        ...

    def arun(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the flow asynchronously."""
        ...


def register_flow_type(flow_cls: type[Any]) -> None:
    """Register a concrete ``Flow`` class for exact subflow annotation detection.

    Raises:
        TypeError: If ``flow_cls`` is not a subclass-checkable class or is a
            non-runtime-checkable ``Protocol``.
    """
    global _REGISTERED_FLOW_TYPES
    if not isinstance(flow_cls, type):
        raise TypeError(
            f"register_flow_type expects a class, got {type(flow_cls).__name__}"
        )
    if getattr(flow_cls, "_is_protocol", False) and not getattr(
        flow_cls, "_is_runtime_protocol", False
    ):
        raise TypeError(
            "register_flow_type does not accept non-runtime-checkable Protocol "
            f"{flow_cls.__name__!r}"
        )
    try:
        issubclass(flow_cls, flow_cls)
    except TypeError as exc:
        raise TypeError(
            f"register_flow_type requires a subclass-checkable class, got {flow_cls!r}"
        ) from exc
    if flow_cls not in _REGISTERED_FLOW_TYPES:
        _REGISTERED_FLOW_TYPES = (*_REGISTERED_FLOW_TYPES, flow_cls)


def is_union_origin(origin: Any) -> bool:
    """Return ``True`` if ``origin`` represents ``typing.Union`` or ``UnionType``."""
    return origin in _UNION_ORIGINS


def unwrap_annotated(tp: Any) -> Any:
    """Strip outermost ``Annotated[...]`` wrappers."""
    while get_origin(tp) is Annotated:
        args = get_args(tp)
        tp = args[0]
    return tp


def strip_depends_metadata(annotation: Any) -> Any:
    """Remove :class:`Depends` metadata entries while keeping other annotations.

    Preserves Pydantic constraint metadata such as ``Field(gt=0)``.

    Args:
        annotation: Raw parameter or return type annotation.

    Returns:
        Annotation with any top-level ``Depends`` metadata stripped.
    """
    if get_origin(annotation) is not Annotated:
        return annotation
    args = get_args(annotation)
    inner = args[0]
    remaining = tuple(meta for meta in args[1:] if not isinstance(meta, Depends))
    if not remaining:
        return inner
    annotated_args = (inner, *remaining)
    return cast("Any", Annotated)[annotated_args]


def _contains_depends(tp: Any, seen: set[int] | None = None) -> bool:
    if isinstance(tp, Depends):
        return True
    if (
        tp is inspect.Parameter.empty
        or tp is Any
        or tp is None
        or isinstance(tp, (str, ForwardRef))
        or (not isinstance(tp, types.GenericAlias) and isinstance(tp, type))
    ):
        return False
    visited = seen if seen is not None else set()
    obj_id = id(tp)
    if obj_id in visited:
        return False
    visited.add(obj_id)
    children: Iterable[Any] = tp if isinstance(tp, list) else get_args(tp)
    return any(_contains_depends(child, visited) for child in children)


def _extract_depends(annotation: Any) -> Depends | None:
    if get_origin(annotation) is not Annotated:
        if _contains_depends(annotation):
            raise WiringError(
                "Depends() must be placed on the outermost Annotated[...] annotation "
                "(e.g. Annotated[T | None, Depends(node)]), got nested Depends in "
                f"{annotation!r}"
            )
        return None
    args = get_args(annotation)
    inner = args[0]
    if _contains_depends(inner):
        raise WiringError(
            "Depends() must be placed on the outermost Annotated[...] annotation "
            "(e.g. Annotated[T | None, Depends(node)]), got nested Depends in "
            f"{annotation!r}"
        )
    deps = [meta for meta in args[1:] if isinstance(meta, Depends)]
    if len(deps) > 1:
        raise WiringError(
            "Multiple Depends() markers are not supported on a single parameter: "
            f"{annotation!r}"
        )
    return deps[0] if deps else None


def is_subflow_annotation(tp: Any) -> tuple[bool, Any]:
    """Return ``(True, inner_output_type)`` when ``tp`` denotes ``Flow``/``Flow[T]``."""
    if not _REGISTERED_FLOW_TYPES:
        return False, inspect.Parameter.empty
    base = unwrap_annotated(tp)
    if _safe_issubclass(base, _REGISTERED_FLOW_TYPES):
        return True, Any
    origin = get_origin(base)
    if _safe_issubclass(origin, _REGISTERED_FLOW_TYPES):
        args = get_args(base)
        return True, args[0] if args else Any
    return False, inspect.Parameter.empty


def _safe_issubclass(sub: Any, sup: Any) -> bool:
    if isinstance(sub, types.GenericAlias) or not isinstance(sub, type):
        return False
    if isinstance(sup, tuple):
        return any(_safe_issubclass(sub, item) for item in sup)
    if isinstance(sup, types.GenericAlias) or not isinstance(sup, type):
        return False
    try:
        return issubclass(sub, sup)
    except TypeError:
        return False


def _deserialize_exception(raw: Any) -> Exception:
    """Reconstruct an Exception from a ``{'type': ..., 'message': ...}`` mapping.

    Uses a strict allowlist over ``streamlet.exceptions`` and ``builtins`` with
    no dynamic imports. ``NodeValidationError`` lacks required structured
    context in the minimal JSON payload and degrades lossily to ``RuntimeError``.
    """
    if isinstance(raw, Exception):
        return raw
    tname, msg = (
        (raw.get("type"), raw.get("message"))
        if isinstance(raw, Mapping)
        else (None, None)
    )
    if not (isinstance(tname, str) and isinstance(msg, str)):
        raise ValueError(
            f"Expected an Exception or {{'type', 'message'}} dict, got {raw!r}"
        )
    if tname == "NodeValidationError":
        return RuntimeError(f"{tname}: {msg}")
    cls = getattr(_streamlet_exc, tname, None) or getattr(builtins, tname, None)
    if not (isinstance(cls, type) and issubclass(cls, Exception)):
        return RuntimeError(f"{tname}: {msg}")
    try:
        return cls(msg)
    except Exception:
        return RuntimeError(f"{tname}: {msg}")


def _serialize_exception(exc: Exception) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc)}


class _ExceptionPydanticAnnotation:
    """Pydantic core-schema annotation for allowlisted Exception JSON round-trips."""

    @classmethod
    def __get_pydantic_core_schema__(
        cls,
        _source_type: Any,
        _handler: Any,
    ) -> core_schema.CoreSchema:
        dict_to_exc = core_schema.no_info_after_validator_function(
            _deserialize_exception,
            core_schema.typed_dict_schema(
                {
                    "type": core_schema.typed_dict_field(core_schema.str_schema()),
                    "message": core_schema.typed_dict_field(core_schema.str_schema()),
                }
            ),
        )
        return core_schema.json_or_python_schema(
            json_schema=dict_to_exc,
            python_schema=core_schema.union_schema(
                [
                    core_schema.is_instance_schema(Exception),
                    dict_to_exc,
                ]
            ),
            serialization=core_schema.plain_serializer_function_ser_schema(
                _serialize_exception,
                info_arg=False,
                return_schema=core_schema.dict_schema(
                    core_schema.str_schema(), core_schema.str_schema()
                ),
                when_used="json",
            ),
        )


_SerializableException: TypeAlias = Annotated[Exception, _ExceptionPydanticAnnotation]


@dataclass(frozen=True)
class Result(Generic[T]):
    """Fault-isolation container produced by ``safe()``.

    Attributes:
        ok: ``True`` when the wrapped step succeeded.
        value: Step return value when ``ok`` is ``True``.
        error: Captured exception when ``ok`` is ``False``.
        node_name: Optional logical name of the wrapped step.
    """

    __pydantic_config__: ClassVar[ConfigDict] = ConfigDict(
        arbitrary_types_allowed=True,
        revalidate_instances="always",
    )

    ok: bool
    value: T | None = None
    error: _SerializableException | None = None
    node_name: str | None = None

    def unwrap(self) -> T:
        """Return the inner value when ok, otherwise raise the captured error."""
        if self.ok:
            return cast("T", self.value)
        if self.error is not None:
            raise self.error
        raise RuntimeError(
            f"Result from node {self.node_name!r} failed without an exception"
        )


def _skip_adapter_warning(annotation: Any, exc: BaseException) -> None:
    logger.warning(
        "Skipping Pydantic validation for annotation %r: %s",
        annotation,
        exc,
    )


def _is_unadaptable_annotation(annotation: Any) -> bool:
    return (
        annotation is inspect.Parameter.empty
        or annotation is Any
        or isinstance(annotation, str)
    )


def _build_type_adapter_uncached(annotation: Any) -> TypeAdapter[Any] | None:
    config = ConfigDict(arbitrary_types_allowed=True)
    try:
        ta: TypeAdapter[Any] = TypeAdapter(annotation, config=config)
    except PydanticUserError as exc:
        if exc.code != "type-adapter-config-unused":
            _skip_adapter_warning(annotation, exc)
            return None
        try:
            ta = TypeAdapter(annotation)
        except _SKIP_ADAPTER_RETRY_ERRORS as retry_exc:
            _skip_adapter_warning(annotation, retry_exc)
            return None
    except _SKIP_ADAPTER_ERRORS as exc:
        _skip_adapter_warning(annotation, exc)
        return None

    if not getattr(ta, "pydantic_complete", True):
        logger.warning(
            "Skipping Pydantic validation for incomplete annotation %r",
            annotation,
        )
        return None
    return ta


@functools.lru_cache(maxsize=1024)
def _build_type_adapter_cached(annotation: Any) -> TypeAdapter[Any] | None:
    return _build_type_adapter_uncached(annotation)


def build_type_adapter(annotation: Any) -> TypeAdapter[Any] | None:
    """Safely build and cache a Pydantic ``TypeAdapter``, or return ``None``.

    Strips :class:`Depends` metadata before cache lookup while preserving
    Pydantic constraints such as ``Field(...)``. Unhashable annotations bypass
    the cache safely. Non-schemable or incomplete annotations log a warning and
    return ``None``.

    Args:
        annotation: Raw type annotation to compile.

    Returns:
        Cached ``TypeAdapter`` instance, or ``None`` if validation is skipped.
    """
    if _is_unadaptable_annotation(annotation):
        return None
    is_sub, _ = is_subflow_annotation(annotation)
    if is_sub:
        return None
    cleaned = strip_depends_metadata(annotation)
    if _is_unadaptable_annotation(cleaned):
        return None
    try:
        hash(cleaned)
    except TypeError:
        return _build_type_adapter_uncached(cleaned)
    return _build_type_adapter_cached(cleaned)


@dataclass(frozen=True)
class PortSpec:
    """Pure typed parameter or return port declaration."""

    name: str
    annotation: Any = inspect.Parameter.empty
    default: Any = inspect.Parameter.empty
    has_default: bool = False
    is_subflow: bool = False
    subflow_output_type: Any = inspect.Parameter.empty
    param_kind: inspect._ParameterKind = inspect.Parameter.POSITIONAL_OR_KEYWORD
    depends: Depends | None = None


@dataclass(frozen=True)
class NodeSpec:
    """Immutable declaration of a ``@node``-wrapped callable."""

    name: str
    fn: Callable[..., Any]
    qualname: str
    kind: CallKind
    params: tuple[PortSpec, ...]
    output: PortSpec
    tags: frozenset[str] = frozenset()
    retry: RetryPolicy | None = None
    timeout: float | None = None
    bound_kwargs: Mapping[str, Any] = field(
        default_factory=lambda: types.MappingProxyType({})
    )
    try_mode: bool = False
    uid: int = field(default_factory=next_node_uid)

    def __post_init__(self) -> None:
        if not isinstance(self.bound_kwargs, types.MappingProxyType):
            object.__setattr__(
                self, "bound_kwargs", types.MappingProxyType(dict(self.bound_kwargs))
            )


def build_node_signature(
    spec: NodeSpec,
    *,
    exclude_bound: bool = False,
) -> inspect.Signature:
    """Build an ``inspect.Signature`` from a :class:`NodeSpec`."""
    params = [
        inspect.Parameter(
            name=p.name,
            kind=p.param_kind,
            default=p.default if p.has_default else inspect.Parameter.empty,
            annotation=p.annotation,
        )
        for p in spec.params
        if not (
            exclude_bound
            and p.param_kind not in _VAR_PARAM_KINDS
            and p.name in spec.bound_kwargs
        )
    ]
    return inspect.Signature(
        parameters=params,
        return_annotation=spec.output.annotation,
    )


def _check_var_kw_overlap(
    spec: NodeSpec,
    user_kw: Mapping[str, Any],
) -> None:
    overlap = sorted(set(user_kw) & set(spec.bound_kwargs))
    if overlap:
        raise TypeError(
            f"{spec.name}() got multiple values for bound keyword "
            f"argument(s): {overlap!r}"
        )


def merge_bound_call(
    spec: NodeSpec,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Merge ``spec.bound_kwargs`` into runtime ``(args, kwargs)`` via stdlib bind.

    Args:
        spec: Target node specification containing ``bound_kwargs``.
        args: Runtime positional arguments.
        kwargs: Runtime keyword arguments.

    Returns:
        Merged ``(positional_args, keyword_args)`` ready to invoke ``spec.fn``.

    Raises:
        TypeError: If runtime arguments conflict with bound keyword arguments.
    """
    if not spec.bound_kwargs:
        return args, kwargs
    bound = build_node_signature(spec, exclude_bound=True).bind(*args, **kwargs)
    bound.apply_defaults()
    regular = {p.name for p in spec.params if p.param_kind not in _VAR_PARAM_KINDS}
    var_kw_name = next(
        (p.name for p in spec.params if p.param_kind == inspect.Parameter.VAR_KEYWORD),
        None,
    )
    if var_kw_name is not None:
        _check_var_kw_overlap(spec, bound.arguments[var_kw_name])
    full_bound = build_node_signature(spec).bind_partial()
    for p in spec.params:
        if p.name in regular and p.name in spec.bound_kwargs:
            full_bound.arguments[p.name] = spec.bound_kwargs[p.name]
        elif p.name in bound.arguments:
            full_bound.arguments[p.name] = bound.arguments[p.name]
    extra_kw = {k: v for k, v in spec.bound_kwargs.items() if k not in regular}
    if var_kw_name is not None and extra_kw:
        full_bound.arguments[var_kw_name] = {
            **full_bound.arguments[var_kw_name],
            **extra_kw,
        }
        return full_bound.args, full_bound.kwargs
    return full_bound.args, {**full_bound.kwargs, **extra_kw}


def build_port_spec(
    name: str,
    annotation: Any,
    *,
    default: Any = inspect.Parameter.empty,
    param_kind: inspect._ParameterKind = inspect.Parameter.POSITIONAL_OR_KEYWORD,
) -> PortSpec:
    """Construct a pure :class:`PortSpec` from an annotation and default."""
    is_subflow, subflow_out = is_subflow_annotation(annotation)
    depends = _extract_depends(annotation)
    return PortSpec(
        name=name,
        annotation=annotation,
        default=default,
        has_default=default is not inspect.Parameter.empty,
        is_subflow=is_subflow,
        subflow_output_type=subflow_out,
        param_kind=param_kind,
        depends=depends,
    )


def _get_raw_annotations(fn: Callable[..., Any]) -> dict[str, Any]:
    if sys.version_info >= (3, 14):
        import annotationlib

        raw = annotationlib.get_annotations(fn, format=annotationlib.Format.FORWARDREF)
        return dict(raw) if isinstance(raw, Mapping) else {}
    else:
        raw_legacy = getattr(fn, "__annotations__", None)
        return dict(raw_legacy) if isinstance(raw_legacy, Mapping) else {}


def _get_signature(fn: Callable[..., Any]) -> inspect.Signature:
    if sys.version_info >= (3, 14):
        import annotationlib

        return inspect.signature(fn, annotation_format=annotationlib.Format.FORWARDREF)
    else:
        return inspect.signature(fn)


def _is_unresolved_annotation(ann: Any) -> bool:
    return isinstance(ann, (str, ForwardRef))


def _get_fn_globalns(fn: Callable[..., Any]) -> dict[str, Any]:
    try:
        unwrapped = inspect.unwrap(fn)
    except Exception:
        unwrapped = fn
    fn_globals = getattr(unwrapped, "__globals__", None)
    if isinstance(fn_globals, Mapping):
        return dict(fn_globals)
    module_name = getattr(unwrapped, "__module__", None)
    mod = sys.modules.get(module_name) if isinstance(module_name, str) else None
    return dict(vars(mod)) if mod is not None else {}


def _resolve_hints_with_fallback(
    target: Callable[..., Any],
    *,
    globalns: dict[str, Any] | None = None,
    localns: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    try:
        return get_type_hints(
            target, globalns=globalns, localns=localns, include_extras=True
        )
    except (NameError, TypeError, AttributeError):
        if localns is None:
            return None
    try:
        return get_type_hints(target, globalns=globalns, include_extras=True)
    except (NameError, TypeError, AttributeError):
        return None


def _safe_get_type_hints(
    fn: Callable[..., Any],
    caller_locals: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve postponed/deferred annotations safely across Python 3.10–3.14."""
    localns = dict(caller_locals) if caller_locals else None
    full = _resolve_hints_with_fallback(fn, localns=localns)
    if full is not None:
        return full

    raw_annotations = _get_raw_annotations(fn)
    if not raw_annotations:
        return {}

    def _holder() -> None:
        pass

    globalns = _get_fn_globalns(fn)
    resolved: dict[str, Any] = {}
    for key, val in raw_annotations.items():
        if not isinstance(val, (str, ForwardRef)):
            resolved[key] = val
            continue
        _holder.__annotations__ = {key: val}
        entry = _resolve_hints_with_fallback(
            _holder, globalns=globalns, localns=localns
        )
        if entry is not None and key in entry:
            resolved[key] = entry[key]
    return resolved


def inspect_callable(
    fn: Callable[..., Any],
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: RetryPolicy | None = None,
    timeout: float | None = None,
    bound_kwargs: dict[str, Any] | None = None,
    try_mode: bool = False,
    caller_locals: Mapping[str, Any] | None = None,
) -> NodeSpec:
    """Build a :class:`NodeSpec` by inspecting a Python callable."""
    node_name = name or get_func_name(fn, "unnamed_node")
    qualname = getattr(fn, "__qualname__", node_name)
    normalized_tags = normalize_tags(tags)
    sig = _get_signature(fn)
    hints = _safe_get_type_hints(fn, caller_locals=caller_locals)

    params: list[PortSpec] = []
    for p_name, param in sig.parameters.items():
        ann = hints.get(p_name, param.annotation)
        if _is_unresolved_annotation(ann):
            ann = inspect.Parameter.empty
        params.append(
            build_port_spec(
                p_name,
                ann,
                default=param.default,
                param_kind=param.kind,
            )
        )

    ret_ann = hints.get("return", sig.return_annotation)
    if _is_unresolved_annotation(ret_ann):
        ret_ann = inspect.Parameter.empty
    output = build_port_spec("return", ret_ann)
    kind: CallKind = "async" if inspect.iscoroutinefunction(fn) else "sync"

    return NodeSpec(
        name=node_name,
        fn=fn,
        qualname=qualname,
        kind=kind,
        params=tuple(params),
        output=output,
        tags=normalized_tags,
        retry=retry,
        timeout=timeout,
        bound_kwargs=dict(bound_kwargs or {}),
        try_mode=try_mode,
    )


@dataclass(frozen=True)
class TaskVertex:
    """Single executable node vertex (regular callable or dynamic subflow factory)."""

    id: str
    spec: NodeSpec


@dataclass(frozen=True)
class ScopeVertex:
    """Nested graph scope handling bound inputs and/or ``safe()`` isolation."""

    id: str
    body: GraphSpec
    try_mode: bool = False
    bound_inputs: dict[str, Any] = field(default_factory=dict)
    name: str | None = None


@dataclass(frozen=True)
class ParallelVertex:
    """Concurrent fan-out vertex across independent branch graphs."""

    id: str
    branches: tuple[GraphSpec, ...]


@dataclass(frozen=True)
class MapVertex:
    """Dynamic N-way parallel map vertex executing ``body`` over each element."""

    id: str
    body: GraphSpec
    name: str | None = None


@dataclass(frozen=True)
class LoopVertex:
    """Bounded iterative vertex executing ``body`` up to ``max_steps`` times."""

    id: str
    body: GraphSpec
    max_steps: int
    until: Callable[[Any], Any] | NodeSpec | _FlowLike | None = None


@dataclass(frozen=True)
class FallbackVertex:
    """Exception fallback vertex executing ``fallback`` if ``primary`` fails."""

    id: str
    primary: GraphSpec
    fallback: GraphSpec
    name: str | None = None


Vertex: TypeAlias = (
    TaskVertex | ScopeVertex | ParallelVertex | MapVertex | LoopVertex | FallbackVertex
)


@dataclass(frozen=True)
class NextTransition:
    """Unconditional sequential edge."""

    from_id: str
    to_id: str


@dataclass(frozen=True)
class RouteTransition:
    """Conditional routing edge keyed by upstream output."""

    from_id: str
    cases: dict[Any, str]
    default_id: str | None
    branch_vertex_ids: dict[Any, tuple[str, ...]] = field(default_factory=dict)
    default_vertex_ids: tuple[str, ...] = ()


Transition: TypeAlias = NextTransition | RouteTransition


@dataclass(frozen=True)
class GraphSpec:
    """Pure declarative control/dataflow graph IR."""

    vertices: dict[str, Vertex]
    transitions: tuple[Transition, ...]
    entry_id: str
    output_vertex_ids: tuple[str, ...]
    name: str | None = None


def wrap_result_annotation(inner: Any) -> Any:
    """Wrap an annotation in ``Result[inner]`` for ``safe()`` outputs."""
    if inner is inspect.Parameter.empty:
        return Result[Any]
    return cast("Any", Result)[inner]
