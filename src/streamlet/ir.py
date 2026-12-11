"""Pure declaration Intermediate Representation (IR) for Streamlet v2."""

from __future__ import annotations

import builtins
import collections.abc
import dataclasses
import inspect
import itertools
import types
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Annotated,
    Any,
    Generic,
    Literal,
    TypeAlias,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    PydanticSchemaGenerationError,
    PydanticUndefinedAnnotation,
    PydanticUserError,
    TypeAdapter,
)
from pydantic_core import core_schema

from . import exceptions as _streamlet_exc
from .exceptions import WiringError
from .retry import RetryConfig, get_func_name

T = TypeVar("T")
CallKind = Literal["sync", "async", "sync_stream", "async_stream"]

_VERTEX_COUNTER = itertools.count(1)


def next_vertex_id(prefix: str = "v") -> str:
    """Allocate a process-unique vertex identifier."""
    return f"{prefix}{next(_VERTEX_COUNTER)}"


def normalize_tags(tags: Iterable[str] | str | None) -> frozenset[str]:
    """Normalize a tag string or iterable of tag strings into a frozenset."""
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


_ASYNC_STREAM_ORIGINS: tuple[Any, ...] = (
    collections.abc.AsyncIterator,
    collections.abc.AsyncGenerator,
    collections.abc.AsyncIterable,
)
_SYNC_STREAM_ORIGINS: tuple[Any, ...] = (
    collections.abc.Iterator,
    collections.abc.Generator,
)
_ALL_STREAM_ORIGINS: tuple[Any, ...] = _ASYNC_STREAM_ORIGINS + _SYNC_STREAM_ORIGINS

_CARRIER_BUILTINS: tuple[type[Any], ...] = (
    object,
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    bytearray,
    memoryview,
    range,
    slice,
    dict,
    list,
    tuple,
    set,
    frozenset,
    type(None),
    type,
)

_CARRIER_ABCS: tuple[Any, ...] = (
    collections.abc.Sequence,
    collections.abc.MutableSequence,
    collections.abc.Mapping,
    collections.abc.MutableMapping,
    collections.abc.Set,
    collections.abc.MutableSet,
    collections.abc.Collection,
    collections.abc.Iterable,
    collections.abc.Iterator,
    collections.abc.Generator,
    collections.abc.AsyncIterator,
    collections.abc.AsyncGenerator,
    collections.abc.AsyncIterable,
    collections.abc.Callable,
)

_CONTAINER_ORIGINS: tuple[Any, ...] = (
    list,
    tuple,
    set,
    frozenset,
    dict,
    collections.abc.Sequence,
    collections.abc.MutableSequence,
    collections.abc.Mapping,
    collections.abc.MutableMapping,
    collections.abc.Set,
    collections.abc.MutableSet,
    collections.abc.Collection,
    collections.abc.Iterable,
    collections.abc.Iterator,
    collections.abc.Generator,
    collections.abc.AsyncIterator,
    collections.abc.AsyncGenerator,
    collections.abc.AsyncIterable,
)

_UNION_ORIGINS: tuple[Any, ...] = (Union, getattr(types, "UnionType", Union))


def is_union_origin(origin: Any) -> bool:
    """Return True if `origin` represents typing.Union or PEP 604 UnionType."""
    return origin in _UNION_ORIGINS


def unwrap_annotated(tp: Any) -> Any:
    """Strip outermost Annotated[...] wrappers."""
    while get_origin(tp) is Annotated:
        args = get_args(tp)
        if not args:
            break
        tp = args[0]
    return tp


def is_subflow_annotation(tp: Any) -> tuple[bool, Any]:
    """Return (True, inner_output_type) when tp represents Flow or Flow[OutT]."""
    base = unwrap_annotated(tp)
    if getattr(base, "__streamlet_flow__", False):
        return True, Any
    origin = get_origin(base)
    if origin is not None and getattr(origin, "__streamlet_flow__", False):
        args = get_args(base)
        return True, args[0] if args else Any
    return False, inspect.Parameter.empty


def is_stream_annotation(tp: Any) -> bool:
    """Return True if tp denotes a synchronous or asynchronous stream."""
    base = unwrap_annotated(tp)
    origin = get_origin(base)
    candidate = origin if origin is not None else base
    return candidate in _ALL_STREAM_ORIGINS


def is_async_stream_annotation(tp: Any) -> bool:
    """Return True if tp denotes an async stream annotation."""
    base = unwrap_annotated(tp)
    origin = get_origin(base)
    candidate = origin if origin is not None else base
    return candidate in _ASYNC_STREAM_ORIGINS


def _is_namedtuple_type(tp: Any) -> bool:
    return (
        isinstance(tp, type)
        and issubclass(tp, tuple)
        and hasattr(tp, "_fields")
        and isinstance(tp._fields, tuple)
    )


def _is_typeddict_type(tp: Any) -> bool:
    is_td = getattr(typing, "is_typeddict", None)
    if is_td is not None and bool(is_td(tp)):
        return True
    return isinstance(tp, type) and hasattr(tp, "__required_keys__")


def is_domain_type(tp: Any) -> bool:
    """Distinguish semantic Domain types from built-in Carrier/container types."""
    if tp in (inspect.Parameter.empty, Any, object, None, type(None), Ellipsis):
        return False
    if isinstance(tp, str):
        return False

    base = unwrap_annotated(tp)
    if base in (inspect.Parameter.empty, Any, object, None, type(None), Ellipsis):
        return False

    origin = get_origin(base)
    if origin in _UNION_ORIGINS:
        return any(
            is_domain_type(arg) for arg in get_args(base) if arg is not type(None)
        )

    if origin in (Literal, collections.abc.Callable, typing.ClassVar, typing.Final):
        return False
    param_spec = getattr(typing, "ParamSpec", None)
    if isinstance(base, TypeVar) or (
        param_spec is not None and getattr(base, "__class__", None) is param_spec
    ):
        return False

    # NewType instances expose __supertype__
    if hasattr(base, "__supertype__"):
        return True

    # Specific structured domain types must precede generic collection checks
    if isinstance(base, type):
        if issubclass(base, BaseModel):
            return True
        if dataclasses.is_dataclass(base):
            return True
        if _is_typeddict_type(base):
            return True
        if issubclass(base, Enum):
            return True
        if _is_namedtuple_type(base):
            return True

    if getattr(base, "__streamlet_flow__", False) or (
        origin is not None and getattr(origin, "__streamlet_flow__", False)
    ):
        return False

    if base is Result or origin is Result:
        args = get_args(base)
        return any(is_domain_type(arg) for arg in args)

    if origin in _CONTAINER_ORIGINS:
        args = get_args(base)
        return any(is_domain_type(arg) for arg in args if arg is not Ellipsis)

    if base in _CARRIER_ABCS or origin in _CARRIER_ABCS:
        return False

    if isinstance(base, type):
        if base in _CARRIER_BUILTINS:
            return False
        return True

    return False


def _deserialize_exception(raw: Any) -> Exception:
    """Reconstruct an Exception from a `{'type': ..., 'message': ...}` mapping."""
    if isinstance(raw, Exception):
        return raw
    if isinstance(raw, Mapping):
        tname = raw.get("type")
        msg = raw.get("message")
        if isinstance(tname, str) and isinstance(msg, str):
            cls = getattr(_streamlet_exc, tname, None) or getattr(builtins, tname, None)
            if isinstance(cls, type) and issubclass(cls, Exception):
                try:
                    return cls(msg)
                except Exception:
                    return RuntimeError(f"{tname}: {msg}")
            return RuntimeError(f"{tname}: {msg}")
    raise ValueError(
        f"Expected an Exception or {{'type', 'message'}} dict, got {raw!r}"
    )


def _serialize_exception(exc: Exception) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc)}


class _ExceptionPydanticAnnotation:
    """Pydantic core-schema annotation for Exception JSON round-trips."""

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
    """Fault-isolation container produced by `.try_()`."""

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


def _contains_result(tp: Any) -> bool:
    if tp in (inspect.Parameter.empty, Any, None) or isinstance(tp, str):
        return False
    base = unwrap_annotated(tp)
    if base is Result or get_origin(base) is Result:
        return True
    return any(_contains_result(arg) for arg in get_args(base))


def build_type_adapter(annotation: Any) -> TypeAdapter[Any] | None:
    """Safely build a Pydantic TypeAdapter, returning None for non-schemable types."""
    if annotation in (inspect.Parameter.empty, Any):
        return None
    if isinstance(annotation, str):
        return None
    if is_stream_annotation(annotation):
        return None
    is_sub, _ = is_subflow_annotation(annotation)
    if is_sub:
        return None

    config = (
        ConfigDict(arbitrary_types_allowed=True, revalidate_instances="always")
        if _contains_result(annotation)
        else ConfigDict(arbitrary_types_allowed=True)
    )
    try:
        return TypeAdapter(annotation, config=config)
    except PydanticUserError as exc:
        if exc.code == "type-adapter-config-unused":
            try:
                return TypeAdapter(annotation)
            except (
                PydanticUserError,
                PydanticSchemaGenerationError,
                PydanticUndefinedAnnotation,
                NameError,
            ):
                return None
        return None
    except (
        PydanticSchemaGenerationError,
        PydanticUndefinedAnnotation,
        NameError,
        TypeError,
    ):
        return None


@dataclass(frozen=True)
class PortSpec:
    """Typed parameter or return port declaration."""

    name: str
    annotation: Any = inspect.Parameter.empty
    default: Any = inspect.Parameter.empty
    has_default: bool = False
    is_domain: bool = False
    is_stream: bool = False
    is_subflow: bool = False
    subflow_output_type: Any = inspect.Parameter.empty
    adapter: TypeAdapter[Any] | None = None
    param_kind: inspect._ParameterKind = inspect.Parameter.POSITIONAL_OR_KEYWORD


@dataclass(frozen=True)
class NodeSpec:
    """Immutable declaration of a `@node`-wrapped callable."""

    name: str
    fn: Callable[..., Any]
    qualname: str
    kind: CallKind
    params: tuple[PortSpec, ...]
    output: PortSpec
    tags: frozenset[str] = frozenset()
    retry: RetryConfig | None = None
    timeout: float | None = None
    bound_kwargs: dict[str, Any] = field(default_factory=dict)
    try_mode: bool = False


def build_node_signature(
    spec: NodeSpec,
    *,
    exclude_bound: bool = False,
) -> inspect.Signature:
    """Build an `inspect.Signature` from a `NodeSpec`."""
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
            and p.param_kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            and p.name in spec.bound_kwargs
        )
    ]
    return inspect.Signature(
        parameters=params,
        return_annotation=spec.output.annotation,
    )


def merge_bound_call(
    spec: NodeSpec,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    isolate: Callable[[Any], Any] | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Merge `spec.bound_kwargs` into runtime `(args, kwargs)` preserving ParamKind."""
    if not spec.bound_kwargs:
        return args, kwargs
    unbound_sig = build_node_signature(spec, exclude_bound=True)
    bound = unbound_sig.bind(*args, **kwargs)
    explicit_args = set(bound.arguments)
    bound.apply_defaults()
    merged_kwargs: dict[str, Any] = {}
    pos_args: list[Any] = []
    has_var_pos = any(
        p.param_kind == inspect.Parameter.VAR_POSITIONAL for p in spec.params
    )
    seen_var_pos = False
    regular_param_names = {
        p.name
        for p in spec.params
        if p.param_kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }

    for p in spec.params:
        is_var = p.param_kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        )
        if not is_var and p.name in spec.bound_kwargs:
            val = spec.bound_kwargs[p.name]
            if isolate is not None:
                val = isolate(val)
        else:
            val = bound.arguments[p.name]
            if p.name not in explicit_args and isolate is not None:
                val = isolate(val)
        if p.param_kind == inspect.Parameter.POSITIONAL_ONLY:
            pos_args.append(val)
        elif p.param_kind == inspect.Parameter.VAR_POSITIONAL:
            seen_var_pos = True
            pos_args.extend(val)
        elif p.param_kind == inspect.Parameter.VAR_KEYWORD:
            overlap = set(val) & set(spec.bound_kwargs)
            if overlap:
                raise TypeError(
                    f"{spec.name}() got multiple values for bound keyword "
                    f"argument(s): {sorted(overlap)!r}"
                )
            merged_kwargs.update(val)
        elif has_var_pos and not seen_var_pos:
            pos_args.append(val)
        else:
            merged_kwargs[p.name] = val

    for k, v in spec.bound_kwargs.items():
        if k not in regular_param_names:
            merged_kwargs[k] = isolate(v) if isolate is not None else v

    return tuple(pos_args), merged_kwargs


def build_port_spec(
    name: str,
    annotation: Any,
    *,
    default: Any = inspect.Parameter.empty,
    param_kind: inspect._ParameterKind = inspect.Parameter.POSITIONAL_OR_KEYWORD,
) -> PortSpec:
    """Construct a PortSpec from an inspected annotation and default."""
    is_subflow, subflow_out = is_subflow_annotation(annotation)
    is_stream = is_stream_annotation(annotation)
    domain_target = subflow_out if is_subflow else annotation
    return PortSpec(
        name=name,
        annotation=annotation,
        default=default,
        has_default=default is not inspect.Parameter.empty,
        is_domain=is_domain_type(domain_target),
        is_stream=is_stream,
        is_subflow=is_subflow,
        subflow_output_type=subflow_out,
        adapter=build_type_adapter(annotation),
        param_kind=param_kind,
    )


def _safe_get_type_hints(
    fn: Callable[..., Any],
    caller_locals: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve postponed/string annotations safely without crashing on local types."""
    try:
        return get_type_hints(fn, include_extras=True)
    except (NameError, TypeError, AttributeError):
        if caller_locals:
            try:
                return get_type_hints(
                    fn,
                    localns=dict(caller_locals),
                    include_extras=True,
                )
            except (NameError, TypeError, AttributeError):
                pass
    # Fallback: resolve individual identifier strings from globals/caller_locals
    raw_annotations = getattr(fn, "__annotations__", None)
    if not isinstance(raw_annotations, dict):
        return {}
    ns: dict[str, Any] = {}
    fn_globals = getattr(fn, "__globals__", None)
    if isinstance(fn_globals, dict):
        ns.update(fn_globals)
    if caller_locals:
        ns.update(caller_locals)
    resolved: dict[str, Any] = {}
    for key, val in raw_annotations.items():
        if not isinstance(val, str):
            resolved[key] = val
        elif val in ns:
            resolved[key] = ns[val]
    return resolved


def inspect_callable(
    fn: Callable[..., Any],
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: RetryConfig | None = None,
    timeout: float | None = None,
    bound_kwargs: dict[str, Any] | None = None,
    try_mode: bool = False,
    caller_locals: Mapping[str, Any] | None = None,
) -> NodeSpec:
    """Build a NodeSpec by inspecting a Python callable."""
    node_name = name or get_func_name(fn, "unnamed_node")
    qualname = getattr(fn, "__qualname__", node_name)
    normalized_tags = normalize_tags(tags)
    sig = inspect.signature(fn)
    hints = _safe_get_type_hints(fn, caller_locals=caller_locals)

    params: list[PortSpec] = []
    for p_name, param in sig.parameters.items():
        ann = hints.get(p_name, param.annotation)
        if isinstance(ann, str):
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
    if isinstance(ret_ann, str):
        ret_ann = inspect.Parameter.empty
    output = build_port_spec("return", ret_ann)

    is_async_gen = inspect.isasyncgenfunction(fn)
    is_gen = inspect.isgeneratorfunction(fn)
    is_coro = inspect.iscoroutinefunction(fn)

    if is_async_gen:
        kind: CallKind = "async_stream"
        output = dataclasses.replace(output, is_stream=True, adapter=None)
    elif is_gen:
        kind = "sync_stream"
        output = dataclasses.replace(output, is_stream=True, adapter=None)
    elif output.is_stream:
        kind = (
            "async_stream"
            if (is_coro or is_async_stream_annotation(output.annotation))
            else "sync_stream"
        )
    elif is_coro:
        kind = "async"
    else:
        kind = "sync"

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
    """Single executable node vertex (regular callable or dynamic `-> Flow` factory)."""

    id: str
    spec: NodeSpec


@dataclass(frozen=True)
class ScopeVertex:
    """Nested graph scope handling `.bind()` inputs and/or `.try_()` fault isolation."""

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
    """Dynamic N-way parallel map vertex executing `body` over each element."""

    id: str
    body: GraphSpec
    over: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class LoopVertex:
    """Bounded iterative vertex executing `body` up to `max_steps` times."""

    id: str
    body: GraphSpec
    max_steps: int
    until: Callable[[Any], Any] | NodeSpec | None = None


Vertex = TaskVertex | ScopeVertex | ParallelVertex | MapVertex | LoopVertex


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


@dataclass(frozen=True)
class BackEdgeTransition:
    """Reserved cyclic back-edge transition for explicit iterative graphs."""

    from_id: str
    to_id: str
    when: Callable[[Any], Any] | None = None
    max_jumps: int = 100


Transition = NextTransition | RouteTransition | BackEdgeTransition


def _escape_label(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ")


def _vertex_label(vertex: Vertex) -> str:
    if isinstance(vertex, ParallelVertex):
        return "parallel"
    if isinstance(vertex, LoopVertex):
        return f"loop max {vertex.max_steps}"
    if isinstance(vertex, ScopeVertex):
        base = vertex.name or vertex.body.name or "scope"
        return _escape_label(f"{base} [try]" if vertex.try_mode else base)
    if isinstance(vertex, MapVertex):
        return _escape_label(f"map:{vertex.name or vertex.body.name or 'map'}")
    base = vertex.spec.name
    markers: list[str] = []
    if vertex.spec.tags:
        markers.extend(f"@{t}" for t in sorted(vertex.spec.tags))
    if vertex.spec.try_mode:
        markers.append("try")
    if markers:
        base = f"{base} [{' '.join(markers)}]"
    return _escape_label(base)


@dataclass(frozen=True)
class GraphSpec:
    """Pure declarative control/dataflow graph IR."""

    vertices: dict[str, Vertex]
    transitions: tuple[Transition, ...]
    entry_id: str
    output_vertex_ids: tuple[str, ...]
    name: str | None = None

    def with_back_edge(
        self,
        from_id: str,
        to_id: str,
        *,
        when: Callable[[Any], Any] | None = None,
        max_jumps: int = 100,
    ) -> GraphSpec:
        """Return a new GraphSpec with an explicit cyclic back-edge."""
        if from_id not in self.vertices:
            raise WiringError(
                f"Back-edge source vertex {from_id!r} does not exist in graph"
            )
        if to_id not in self.vertices:
            raise WiringError(
                f"Back-edge target vertex {to_id!r} does not exist in graph"
            )
        if isinstance(max_jumps, bool) or not isinstance(max_jumps, int):
            raise TypeError(f"max_jumps must be an int, got {type(max_jumps).__name__}")
        if max_jumps < 1:
            raise ValueError(f"max_jumps must be >= 1, got {max_jumps}")
        edge = BackEdgeTransition(
            from_id=from_id,
            to_id=to_id,
            when=when,
            max_jumps=max_jumps,
        )
        return GraphSpec(
            vertices=dict(self.vertices),
            transitions=(*self.transitions, edge),
            entry_id=self.entry_id,
            output_vertex_ids=self.output_vertex_ids,
            name=self.name,
        )

    def to_mermaid(self) -> str:
        """Render the graph into valid Mermaid flowchart TD syntax."""
        lines: list[str] = ["flowchart TD"]
        seen_vertices: set[str] = set()
        seen_edges: set[str] = set()

        def _emit_edge(edge_line: str) -> None:
            if edge_line not in seen_edges:
                seen_edges.add(edge_line)
                lines.append(edge_line)

        def _render_vertex(vertex: Vertex, indent: str) -> None:
            if vertex.id in seen_vertices:
                return
            seen_vertices.add(vertex.id)
            if isinstance(vertex, ParallelVertex):
                lines.append(f'{indent}subgraph {vertex.id}["parallel"]')
                lines.append(f"{indent}    direction TB")
                for branch in vertex.branches:
                    _render_graph(branch, indent + "    ")
                lines.append(f"{indent}end")
            elif isinstance(vertex, ScopeVertex):
                lines.append(f'{indent}subgraph {vertex.id}["{_vertex_label(vertex)}"]')
                lines.append(f"{indent}    direction TB")
                _render_graph(vertex.body, indent + "    ")
                lines.append(f"{indent}end")
            elif isinstance(vertex, LoopVertex):
                lines.append(f'{indent}subgraph {vertex.id}["{_vertex_label(vertex)}"]')
                lines.append(f"{indent}    direction TB")
                _render_graph(vertex.body, indent + "    ")
                for out_id in vertex.body.output_vertex_ids:
                    _emit_edge(
                        f'{indent}    {out_id} -.->|"loop max {vertex.max_steps}"| '
                        f"{vertex.body.entry_id}"
                    )
                lines.append(f"{indent}end")
            elif isinstance(vertex, TaskVertex) and vertex.spec.output.is_subflow:
                lines.append(f'{indent}{vertex.id}[["{_vertex_label(vertex)}"]]')
            else:
                lines.append(f'{indent}{vertex.id}["{_vertex_label(vertex)}"]')

        def _render_graph(graph: GraphSpec, indent: str) -> None:
            for vertex in graph.vertices.values():
                _render_vertex(vertex, indent)
            for trans in graph.transitions:
                if isinstance(trans, NextTransition):
                    _emit_edge(f"{indent}{trans.from_id} --> {trans.to_id}")
                elif isinstance(trans, RouteTransition):
                    for key, target_id in trans.cases.items():
                        lbl = _escape_label(repr(key))
                        _emit_edge(f'{indent}{trans.from_id} -->|"{lbl}"| {target_id}')
                    if trans.default_id is not None:
                        _emit_edge(
                            f'{indent}{trans.from_id} -->|"default"| {trans.default_id}'
                        )
                elif isinstance(trans, BackEdgeTransition):
                    _emit_edge(
                        f'{indent}{trans.from_id} -.->|"back max {trans.max_jumps}"| '
                        f"{trans.to_id}"
                    )

        _render_graph(self, "    ")
        return "\n".join(lines)


def wrap_result_annotation(inner: Any) -> Any:
    """Wrap an annotation in Result[inner] for try_mode outputs."""
    if inner is inspect.Parameter.empty:
        return Result[Any]
    return cast("Any", Result)[inner]


def extract_sequence_element_type(tp: Any) -> tuple[bool, Any]:
    """Check whether tp is Sequence/list/tuple/set/iterable and extract element type."""
    if tp in (inspect.Parameter.empty, Any):
        return True, Any
    base = unwrap_annotated(tp)
    if base in (list, tuple, set, frozenset, Sequence, collections.abc.Sequence):
        return True, Any
    origin = get_origin(base)
    if origin in (
        list,
        set,
        frozenset,
        Sequence,
        collections.abc.Sequence,
        collections.abc.MutableSequence,
        collections.abc.Iterable,
        collections.abc.Collection,
    ):
        args = get_args(base)
        return True, args[0] if args else Any
    if origin is tuple:
        args = get_args(base)
        if not args:
            return True, Any
        if len(args) == 2 and args[1] is Ellipsis:
            return True, args[0]
        # Fixed-length homogeneous tuple -> element type, else Union
        unique = tuple(dict.fromkeys(args))
        if len(unique) == 1:
            return True, unique[0]
        return True, Union[unique]  # noqa: UP007
    return False, inspect.Parameter.empty
