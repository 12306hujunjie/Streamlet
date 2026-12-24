"""Deterministic 3-rule wiring compiler and immutable ``FlowGraph`` builder."""

from __future__ import annotations

import collections.abc
import graphlib
import inspect
import types
import typing
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import (
    Any,
    Literal,
    TypeAlias,
    Union,
    cast,
    get_args,
    get_origin,
)

from .exceptions import WiringError
from .ir import (
    Depends,
    FallbackVertex,
    FlowGraph,
    GraphEdge,
    GraphNode,
    GraphNodeKind,
    GraphSpec,
    LoopVertex,
    MapVertex,
    NextTransition,
    NodeSpec,
    ParallelVertex,
    PortSpec,
    RouteTransition,
    ScopeVertex,
    TaskVertex,
    Vertex,
    _extract_depends,
    _FlowLike,
    _NodeLike,
    is_union_origin,
    unwrap_annotated,
    wrap_result_annotation,
)

__all__ = [
    "BindingSource",
    "BoundValueSource",
    "DependsSource",
    "EntryInputSource",
    "FallbackErrorSource",
    "PipeAggregateSource",
    "PipeSource",
    "PipeUnpackSource",
    "UnresolvedDepends",
    "_ExecutionPlan",
    "_FallbackPlan",
    "_LoopPlan",
    "_MapPlan",
    "_ScopePlan",
    "_unwrap_until_spec",
    "compile_wiring",
    "find_vertex_carry_port",
    "resolve_unresolved_depends",
]

_VAR_PARAM_KINDS: tuple[inspect._ParameterKind, ...] = (
    inspect.Parameter.VAR_POSITIONAL,
    inspect.Parameter.VAR_KEYWORD,
)
_LIST_AGG_ORIGINS: tuple[Any, ...] = (
    list,
    collections.abc.Sequence,
    collections.abc.MutableSequence,
    collections.abc.Iterable,
    collections.abc.Collection,
)
_BARE_TYPING_TUPLE: Any = typing.Tuple  # noqa: UP006 - runtime identity vs tuple[()]
_PARAM_KIND_ORDER: dict[inspect._ParameterKind, int] = {
    inspect.Parameter.POSITIONAL_ONLY: 0,
    inspect.Parameter.POSITIONAL_OR_KEYWORD: 1,
    inspect.Parameter.KEYWORD_ONLY: 2,
}


@dataclass(frozen=True)
class BoundValueSource:
    """Rule 1 binding from ``step(k=v)``."""

    value: Any


@dataclass(frozen=True)
class DependsSource:
    """Rule 2 binding from ``Annotated[T, Depends(upstream_node)]``."""

    node_uid: int
    node_name: str
    expected_type: Any
    optional: bool = False


@dataclass(frozen=True)
class PipeSource:
    """Rule 3 binding from a single upstream value or map element."""


@dataclass(frozen=True)
class PipeUnpackSource:
    """Rule 3 binding unpacking one element of a static parallel upstream."""

    index: int


@dataclass(frozen=True)
class PipeAggregateSource:
    """Rule 3 binding aggregating a static parallel upstream into a container."""

    container: Literal["list", "tuple"]


@dataclass(frozen=True)
class FallbackErrorSource:
    """Exception injection binding for a typed ``err`` parameter in ``|``."""

    exception_types: tuple[type[Exception], ...]


@dataclass(frozen=True)
class EntryInputSource:
    """Unbound parameter exposed on the compiled ``Flow.__signature__``."""

    input_name: str
    default: Any = inspect.Parameter.empty


BindingSource: TypeAlias = (
    BoundValueSource
    | DependsSource
    | PipeSource
    | PipeUnpackSource
    | PipeAggregateSource
    | FallbackErrorSource
    | EntryInputSource
)


@dataclass(frozen=True)
class UnresolvedDepends:
    """Deferred ``Depends(node)`` awaiting resolution by an enclosing graph."""

    consumer_name: str
    param_name: str
    target_uid: int
    target_name: str
    expected_type: Any
    has_default: bool
    hint: str = ""


@dataclass(frozen=True)
class _ScopePlan:
    body_plan: _ExecutionPlan
    entry_bindings: dict[str, BindingSource]
    scope_name: str
    terminal_skip_put_id: str | None = None


@dataclass(frozen=True)
class _MapPlan:
    body_plan: _ExecutionPlan
    over_param: str
    map_name: str
    uses_pipe: bool
    entry_bindings: dict[str, BindingSource] = field(default_factory=dict)
    output_type: Any = list[Any]


@dataclass(frozen=True)
class _LoopPlan:
    body_plan: _ExecutionPlan
    carry_port: PortSpec | None
    uses_pipe: bool
    loop_name: str
    until_flow_plan: _ExecutionPlan | None = None
    until_param_name: str | None = None
    entry_bindings: dict[str, BindingSource] = field(default_factory=dict)


@dataclass(frozen=True)
class _FallbackPlan:
    primary_plan: _ExecutionPlan
    fallback_plan: _ExecutionPlan
    fallback_error_types: tuple[type[Exception], ...] | None
    entry_bindings: dict[str, BindingSource] | None = None
    fallback_name: str = "fallback"


@dataclass(frozen=True)
class _ExecutionPlan:
    """Compiled internal execution plan consumed by :class:`Engine`."""

    graph: GraphSpec
    topo_order: tuple[str, ...]
    vertex_wiring: dict[str, dict[str, BindingSource]]
    next_edges: dict[str, str]
    route_edges: dict[str, RouteTransition]
    scope_plans: dict[str, _ScopePlan]
    parallel_plans: dict[str, tuple[_ExecutionPlan, ...]]
    map_plans: dict[str, _MapPlan]
    loop_plans: dict[str, _LoopPlan]
    fallback_plans: dict[str, _FallbackPlan]
    entry_params: tuple[PortSpec, ...]
    signature: inspect.Signature
    output_port: PortSpec
    unresolved_depends: tuple[UnresolvedDepends, ...]


@dataclass(frozen=True)
class _NodeProdState:
    out_type: Any
    guaranteed: bool
    ambiguous: bool
    node_name: str
    fn: Callable[..., Any]
    producer_vertex_ids: tuple[str, ...]


@dataclass
class _ScopeState:
    node_states: dict[int, _NodeProdState] = field(default_factory=dict)
    sealed_uids: dict[int, tuple[str, str]] = field(default_factory=dict)
    has_pipe: bool = False
    pipe_types: tuple[Any, ...] = ()
    is_parallel_pipe: bool = False
    is_entry: bool = True
    fallback_primary_entry: tuple[PortSpec, ...] | None = None
    fallback_error_count: list[int] | None = None
    fallback_error_types_box: list[tuple[type[Exception], ...]] | None = None
    fallback_sealed_primary: dict[int, str] | None = None
    reserved_bound_names: frozenset[str] = field(default_factory=frozenset)
    fallback_unmatched_defaults: list[PortSpec] | None = None

    def clone(self) -> _ScopeState:
        """Create a shallow copy of scope state for isolated compilation."""
        return replace(
            self,
            node_states=dict(self.node_states),
            sealed_uids=dict(self.sealed_uids),
        )

    def without_pipe(self, *, is_entry: bool = False) -> _ScopeState:
        """Clone scope preserving ``Depends`` visibility while clearing pipe data."""
        return replace(
            self.clone(),
            has_pipe=False,
            pipe_types=(),
            is_parallel_pipe=False,
            is_entry=is_entry,
            reserved_bound_names=frozenset(),
            fallback_unmatched_defaults=None,
        )

    def _with_pipe(
        self, pipe_types: tuple[Any, ...], *, is_parallel: bool
    ) -> _ScopeState:
        return replace(
            self.clone(),
            has_pipe=True,
            pipe_types=pipe_types,
            is_parallel_pipe=is_parallel,
            is_entry=False,
            fallback_primary_entry=None,
            fallback_error_count=None,
            fallback_error_types_box=None,
            reserved_bound_names=frozenset(),
            fallback_unmatched_defaults=None,
        )

    def with_single_pipe(self, output_type: Any) -> _ScopeState:
        """Clone scope with a single-output upstream pipe value."""
        return self._with_pipe((output_type,), is_parallel=False)

    def with_parallel_pipe(self, branch_types: tuple[Any, ...]) -> _ScopeState:
        """Clone scope with a static parallel tuple upstream pipe value."""
        return self._with_pipe(branch_types, is_parallel=True)


@dataclass
class _CompileCtx:
    parent_id: str | None
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    vertex_wiring: dict[str, dict[str, BindingSource]] = field(default_factory=dict)
    scope_plans: dict[str, _ScopePlan] = field(default_factory=dict)
    parallel_plans: dict[str, tuple[_ExecutionPlan, ...]] = field(default_factory=dict)
    map_plans: dict[str, _MapPlan] = field(default_factory=dict)
    loop_plans: dict[str, _LoopPlan] = field(default_factory=dict)
    fallback_plans: dict[str, _FallbackPlan] = field(default_factory=dict)
    entry_params: list[PortSpec] = field(default_factory=list)
    unresolved: list[UnresolvedDepends] = field(default_factory=list)


def _dedupe_types(types_seq: Sequence[Any]) -> tuple[Any, ...]:
    try:
        return tuple(dict.fromkeys(types_seq))
    except TypeError:
        unique: list[Any] = []
        for tp in types_seq:
            if not any(existing is tp or existing == tp for existing in unique):
                unique.append(tp)
        return tuple(unique)


def _merge_union_types(types_seq: Sequence[Any]) -> Any:
    if not types_seq:
        return Any
    if any(tp is inspect.Parameter.empty or tp is Any for tp in types_seq):
        return Any
    unique = _dedupe_types(types_seq)
    if len(unique) == 1:
        return unique[0]
    try:
        return cast("Any", Union)[unique]
    except TypeError:
        stripped = _dedupe_types([unwrap_annotated(tp) for tp in unique])
        if len(stripped) == 1:
            return stripped[0]
        try:
            return cast("Any", Union)[stripped]
        except TypeError:
            return Any


def _list_type(elem: Any) -> Any:
    inner = Any if elem is inspect.Parameter.empty else elem
    return cast("Any", list)[inner]


def _tuple_type(elems: Sequence[Any]) -> Any:
    normalized = tuple(Any if e is inspect.Parameter.empty else e for e in elems)
    return cast("Any", tuple)[normalized]


def _sequence_type(elem: Any) -> Any:
    inner = Any if elem is inspect.Parameter.empty else elem
    return cast("Any", collections.abc.Sequence)[inner]


def _pipe_source_type(in_scope: _ScopeState) -> Any:
    if in_scope.is_parallel_pipe:
        return _tuple_type(in_scope.pipe_types)
    if in_scope.pipe_types:
        return in_scope.pipe_types[0]
    return inspect.Parameter.empty


def _is_void_type(tp: Any) -> bool:
    base = unwrap_annotated(tp)
    return base is None or base is type(None)


def _is_empty_or_top(tp: Any) -> bool:
    base = unwrap_annotated(tp)
    return base is inspect.Parameter.empty or base is Any or base is object


def _extract_exception_types(annotation: Any) -> tuple[type[Exception], ...] | None:
    """Return normalized exception subclasses when ``annotation`` types an error."""
    if _is_empty_or_top(annotation):
        return None
    base = unwrap_annotated(annotation)
    if (
        not isinstance(base, types.GenericAlias)
        and isinstance(base, type)
        and issubclass(base, Exception)
    ):
        return (base,)
    if not is_union_origin(get_origin(base)):
        return None
    non_none = [
        arm
        for arm in (unwrap_annotated(raw) for raw in get_args(base))
        if arm is not None and arm is not type(None)
    ]
    if not non_none:
        return None
    if not all(
        not isinstance(arm, types.GenericAlias)
        and isinstance(arm, type)
        and issubclass(arm, Exception)
        for arm in non_none
    ):
        return None
    return tuple(non_none)


def _build_signature(entry_params: Sequence[PortSpec], output_port: PortSpec) -> Any:
    ordered = sorted(
        entry_params,
        key=lambda p: (
            1 if p.param_kind == inspect.Parameter.KEYWORD_ONLY else 0,
            1 if p.has_default else 0,
            _PARAM_KIND_ORDER.get(p.param_kind, 1),
        ),
    )
    params: list[inspect.Parameter] = []
    seen_non_pos_only = False
    for p in ordered:
        kind = p.param_kind
        if kind == inspect.Parameter.POSITIONAL_ONLY and seen_non_pos_only:
            kind = inspect.Parameter.POSITIONAL_OR_KEYWORD
        if kind != inspect.Parameter.POSITIONAL_ONLY:
            seen_non_pos_only = True
        params.append(
            inspect.Parameter(
                name=p.name,
                kind=kind,
                default=p.default if p.has_default else inspect.Parameter.empty,
                annotation=p.annotation,
            )
        )
    return inspect.Signature(
        parameters=params,
        return_annotation=output_port.annotation,
    )


def _narrower_annotation(prev: Any, param: Any) -> Any:
    if _is_empty_or_top(param):
        return prev
    if _is_empty_or_top(prev):
        return param
    if prev == param:
        return prev
    return _merge_union_types([prev, param])


def _merge_entry_params(
    existing: list[PortSpec],
    incoming: Sequence[PortSpec],
    context_label: str,
) -> list[PortSpec]:
    by_name: dict[str, PortSpec] = {p.name: p for p in existing}
    merged: list[PortSpec] = list(existing)
    for param in incoming:
        if param.name not in by_name:
            by_name[param.name] = param
            merged.append(param)
            continue
        prev = by_name[param.name]
        if prev.has_default and param.has_default and prev.default != param.default:
            raise WiringError(
                f"Conflicting default values for entry parameter {param.name!r} "
                f"in {context_label}: {prev.default!r} vs {param.default!r}"
            )
        has_default = prev.has_default and param.has_default
        default = prev.default if has_default else inspect.Parameter.empty
        merged_param = PortSpec(
            name=prev.name,
            annotation=_narrower_annotation(prev.annotation, param.annotation),
            default=default,
            has_default=has_default,
            param_kind=inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        by_name[param.name] = merged_param
        merged = [merged_param if p.name == param.name else p for p in merged]
    return merged


def _validate_depends_target(dep: Depends, consumer_name: str, param_name: str) -> Any:
    target = dep.node
    if not isinstance(target, _NodeLike) or not isinstance(
        getattr(target, "spec", None), NodeSpec
    ):
        raise WiringError(
            f"Depends() on parameter {param_name!r} of node {consumer_name!r} "
            f"must reference a @node object, got {type(target).__name__}"
        )
    return target.spec


def _missing_depends_hint(in_scope: _ScopeState, target_spec: NodeSpec) -> str:
    matches = [
        state.node_name
        for state in in_scope.node_states.values()
        if state.fn is target_spec.fn
    ]
    if not matches:
        return ""
    return (
        f" (found bound/other copy {matches[0]!r} of the same function; "
        "save the bound node and pass Depends(bound_node))"
    )


def _resolve_single_depends(
    ctx: _CompileCtx,
    in_scope: _ScopeState,
    consumer_id: str,
    consumer_name: str,
    param: PortSpec,
    dep: Depends,
) -> DependsSource:
    target_spec = _validate_depends_target(dep, consumer_name, param.name)
    uid = target_spec.uid

    if uid in in_scope.sealed_uids:
        sealed_name, container = in_scope.sealed_uids[uid]
        raise WiringError(
            f"Node {consumer_name!r} cannot Depends({sealed_name!r}) on parameter "
            f"{param.name!r}: produced inside sealed {container!r} scope"
        )
    if (
        in_scope.fallback_sealed_primary is not None
        and uid in in_scope.fallback_sealed_primary
    ):
        raise WiringError(
            f"Fallback node {consumer_name!r} cannot Depends("
            f"{in_scope.fallback_sealed_primary[uid]!r}) from its own primary branch"
        )

    state = in_scope.node_states.get(uid)
    if state is None:
        ctx.unresolved.append(
            UnresolvedDepends(
                consumer_name=consumer_name,
                param_name=param.name,
                target_uid=uid,
                target_name=target_spec.name,
                expected_type=param.annotation,
                has_default=param.has_default,
                hint=_missing_depends_hint(in_scope, target_spec),
            )
        )
        return DependsSource(
            node_uid=uid,
            node_name=target_spec.name,
            expected_type=param.annotation,
            optional=param.has_default,
        )

    if state.ambiguous:
        raise WiringError(
            f"Ambiguous Depends({state.node_name!r}) on parameter {param.name!r} "
            f"of node {consumer_name!r}: upstream node may execute multiple times"
        )
    if not state.guaranteed and not param.has_default:
        raise WiringError(
            f"Conditional Depends({state.node_name!r}) on parameter {param.name!r} "
            f"of node {consumer_name!r} requires a default value"
        )
    for prod_vid in state.producer_vertex_ids:
        ctx.edges.append(
            GraphEdge(
                source=prod_vid,
                target=consumer_id,
                kind="depends",
                label=state.node_name,
            )
        )
    return DependsSource(
        node_uid=uid,
        node_name=state.node_name,
        expected_type=param.annotation,
        optional=not state.guaranteed,
    )


def _resolve_explicit_and_depends(
    ctx: _CompileCtx,
    in_scope: _ScopeState,
    consumer_id: str,
    consumer_name: str,
    params: Sequence[PortSpec],
    bound_kwargs: Mapping[str, Any],
) -> tuple[dict[str, BindingSource], list[PortSpec]]:
    """Apply Rule 1 (explicit binding) and Rule 2 (``Depends``)."""
    bindings: dict[str, BindingSource] = {}
    remaining: list[PortSpec] = []
    for param in params:
        if param.param_kind in _VAR_PARAM_KINDS:
            continue
        if param.name in bound_kwargs:
            bindings[param.name] = BoundValueSource(bound_kwargs[param.name])
            continue
        dep = (
            param.depends
            if param.depends is not None
            else _extract_depends(param.annotation)
        )
        if dep is not None:
            bindings[param.name] = _resolve_single_depends(
                ctx, in_scope, consumer_id, consumer_name, param, dep
            )
            continue
        remaining.append(param)
    return bindings, remaining


def _extract_fallback_error_bindings(
    in_scope: _ScopeState,
    consumer_name: str,
    remaining: list[PortSpec],
) -> tuple[dict[str, BindingSource], list[PortSpec]]:
    if in_scope.fallback_error_count is None:
        return {}, remaining
    bindings: dict[str, BindingSource] = {}
    non_err: list[PortSpec] = []
    for param in remaining:
        if param.name in in_scope.reserved_bound_names:
            non_err.append(param)
            continue
        exc_types = _extract_exception_types(param.annotation)
        if exc_types is None:
            non_err.append(param)
            continue
        in_scope.fallback_error_count[0] += 1
        if in_scope.fallback_error_count[0] > 1:
            raise WiringError(
                f"Fallback {consumer_name!r} defines multiple exception-typed "
                "parameters; at most one is supported"
            )
        if in_scope.fallback_error_types_box is not None:
            in_scope.fallback_error_types_box.append(exc_types)
        bindings[param.name] = FallbackErrorSource(exc_types)
    return bindings, non_err


def _select_fallback_source(
    matched: PortSpec,
    param: PortSpec,
) -> BindingSource:
    if not param.has_default and matched.has_default:
        return EntryInputSource(matched.name, matched.default)
    return EntryInputSource(matched.name)


def _bind_fallback_entry_params(
    primary_entry: Sequence[PortSpec],
    remaining: Sequence[PortSpec],
    consumer_name: str,
    *,
    unmatched_defaults: list[PortSpec] | None = None,
) -> dict[str, BindingSource]:
    primary_by_name = {p.name: p for p in primary_entry}
    bindings: dict[str, BindingSource] = {}
    single_rename = len(primary_entry) == 1 and len(remaining) == 1
    for param in remaining:
        matched = primary_by_name.get(param.name)
        if matched is None and single_rename:
            matched = primary_entry[0]
        if matched is None:
            if param.has_default:
                if unmatched_defaults is not None:
                    unmatched_defaults.append(param)
                continue
            raise WiringError(
                f"Fallback {consumer_name!r} required parameter {param.name!r} "
                "cannot be satisfied from primary entry inputs"
            )
        bindings[param.name] = _select_fallback_source(matched, param)
    return bindings


def _match_tuple_container(
    arity: int, base: Any, origin: Any
) -> Literal["tuple"] | None:
    if base is tuple or base is _BARE_TYPING_TUPLE:
        return "tuple"
    if origin is not tuple:
        return None
    args = get_args(base)
    if args == ((),):
        args = ()
    if not args:
        return "tuple" if arity == 0 else None
    if len(args) == 2 and args[1] is Ellipsis:
        return "tuple"
    return "tuple" if len(args) == arity else None


def _match_aggregate_container(
    arity: int,
    annotation: Any,
) -> Literal["list", "tuple"] | None:
    if _is_empty_or_top(annotation):
        return "tuple"
    base = unwrap_annotated(annotation)
    origin = get_origin(base)
    if is_union_origin(origin):
        matched = [
            kind
            for arm in get_args(base)
            if (kind := _match_aggregate_container(arity, arm)) is not None
        ]
        return "tuple" if "tuple" in matched else (matched[0] if matched else None)
    tuple_match = _match_tuple_container(arity, base, origin)
    if tuple_match is not None:
        return tuple_match
    if base in _LIST_AGG_ORIGINS or origin in _LIST_AGG_ORIGINS:
        return "list"
    return None


def _try_parallel_unpack(
    arity: int,
    req: Sequence[PortSpec],
    opt: Sequence[PortSpec],
) -> dict[str, BindingSource] | None:
    if arity == 0:
        return None
    if len(req) == arity:
        return {param.name: PipeUnpackSource(idx) for idx, param in enumerate(req)}
    if not req and len(opt) == arity:
        return {param.name: PipeUnpackSource(idx) for idx, param in enumerate(opt)}
    return None


def _wire_parallel_pipe(
    in_scope: _ScopeState,
    remaining: Sequence[PortSpec],
    consumer_name: str,
) -> dict[str, BindingSource]:
    arity = len(in_scope.pipe_types)
    req = [p for p in remaining if not p.has_default]
    opt = [p for p in remaining if p.has_default]
    unpacked = _try_parallel_unpack(arity, req, opt)
    if unpacked is not None:
        return unpacked
    single_target = (
        req[0] if len(req) == 1 else (opt[0] if not req and len(opt) == 1 else None)
    )
    if single_target is not None:
        container = _match_aggregate_container(arity, single_target.annotation)
        if container is not None:
            return {single_target.name: PipeAggregateSource(container)}
        raise WiringError(
            f"Node {consumer_name!r} parameter {single_target.name!r} "
            f"({single_target.annotation!r}) cannot accept {arity} parallel outputs"
        )
    if not req:
        return {}
    raise WiringError(
        f"Node {consumer_name!r} expects {len(req)} required parameter(s) "
        f"({[p.name for p in req]!r}) which do not match {arity} "
        "parallel upstream output(s)"
    )


def _wire_single_pipe(
    in_scope: _ScopeState,
    remaining: Sequence[PortSpec],
    consumer_name: str,
) -> dict[str, BindingSource]:
    src_type = (
        in_scope.pipe_types[0] if in_scope.pipe_types else inspect.Parameter.empty
    )
    req = [p for p in remaining if not p.has_default]
    opt = [p for p in remaining if p.has_default]
    if len(req) == 1:
        return {req[0].name: PipeSource()}
    if not req and len(opt) == 1:
        return {} if _is_void_type(src_type) else {opt[0].name: PipeSource()}
    if not req:
        return {}
    raise WiringError(
        f"Node {consumer_name!r} has {len(req)} unsatisfied required parameter(s) "
        f"{[p.name for p in req]!r}; bind them with step(k=v) or Depends(node)"
    )


def _wire_remaining_params(
    ctx: _CompileCtx,
    in_scope: _ScopeState,
    remaining: list[PortSpec],
    consumer_name: str,
) -> dict[str, BindingSource]:
    err_bindings, data_remaining = _extract_fallback_error_bindings(
        in_scope, consumer_name, remaining
    )
    if in_scope.fallback_primary_entry is not None:
        return {
            **err_bindings,
            **_bind_fallback_entry_params(
                in_scope.fallback_primary_entry,
                data_remaining,
                consumer_name,
                unmatched_defaults=in_scope.fallback_unmatched_defaults,
            ),
        }
    if in_scope.has_pipe:
        pipe_bindings = (
            _wire_parallel_pipe(in_scope, data_remaining, consumer_name)
            if in_scope.is_parallel_pipe
            else _wire_single_pipe(in_scope, data_remaining, consumer_name)
        )
        return {**err_bindings, **pipe_bindings}
    if in_scope.is_entry:
        ctx.entry_params = _merge_entry_params(
            ctx.entry_params, data_remaining, consumer_name
        )
        return {
            **err_bindings,
            **{p.name: EntryInputSource(p.name) for p in data_remaining},
        }
    req = [p for p in data_remaining if not p.has_default]
    if req:
        raise WiringError(
            f"Node {consumer_name!r} on a non-pipe branch has unsatisfied required "
            f"parameter(s) {[p.name for p in req]!r}"
        )
    return err_bindings


def _record_task_production(
    out_scope: _ScopeState,
    vertex_id: str,
    spec: NodeSpec,
    out_type: Any,
) -> None:
    prev = out_scope.node_states.get(spec.uid)
    if prev is not None:
        out_scope.node_states[spec.uid] = _NodeProdState(
            out_type=out_type,
            guaranteed=prev.guaranteed,
            ambiguous=True,
            node_name=spec.name,
            fn=spec.fn,
            producer_vertex_ids=(*prev.producer_vertex_ids, vertex_id),
        )
        return
    out_scope.node_states[spec.uid] = _NodeProdState(
        out_type=out_type,
        guaranteed=True,
        ambiguous=False,
        node_name=spec.name,
        fn=spec.fn,
        producer_vertex_ids=(vertex_id,),
    )


def _seal_new_uids(
    pre_scope: _ScopeState,
    body_out_scope: _ScopeState,
    target_scope: _ScopeState,
    container_kind: str,
) -> None:
    target_scope.sealed_uids.update(body_out_scope.sealed_uids)
    for uid, state in body_out_scope.node_states.items():
        if uid not in pre_scope.node_states or (
            body_out_scope.node_states[uid] != pre_scope.node_states[uid]
        ):
            target_scope.sealed_uids[uid] = (state.node_name, container_kind)


def _filter_resolved_unresolved(
    unresolved: Sequence[UnresolvedDepends],
    pre_scope: _ScopeState,
    body_out_scope: _ScopeState,
    container_kind: str,
) -> list[UnresolvedDepends]:
    kept: list[UnresolvedDepends] = []
    for item in unresolved:
        if item.target_uid in body_out_scope.sealed_uids:
            sealed_name, sealed_kind = body_out_scope.sealed_uids[item.target_uid]
            raise WiringError(
                f"Node {item.consumer_name!r} cannot Depends({sealed_name!r}) "
                f"on parameter {item.param_name!r}: produced inside sealed "
                f"{sealed_kind!r} scope"
            )
        if item.target_uid in body_out_scope.node_states and (
            item.target_uid not in pre_scope.node_states
        ):
            raise WiringError(
                f"Node {item.consumer_name!r} cannot Depends({item.target_name!r}) "
                f"on parameter {item.param_name!r}: produced later or in sealed "
                f"{container_kind!r} scope"
            )
        kept.append(item)
    return kept


def _join_exclusive_scopes(
    pre_scope: _ScopeState,
    branch_scopes: Sequence[_ScopeState],
) -> _ScopeState:
    joined = pre_scope.without_pipe(is_entry=False)
    joined.fallback_primary_entry = None
    joined.fallback_error_count = None
    joined.fallback_error_types_box = None
    for bs in branch_scopes:
        joined.sealed_uids.update(bs.sealed_uids)
    all_uids: set[int] = set()
    for bs in branch_scopes:
        all_uids.update(bs.node_states.keys())

    for uid in all_uids:
        states = [bs.node_states[uid] for bs in branch_scopes if uid in bs.node_states]
        if not states:
            continue
        producer_vids = tuple(
            dict.fromkeys(vid for s in states for vid in s.producer_vertex_ids)
        )
        any_ambig = any(s.ambiguous for s in states)
        all_guaranteed = len(states) == len(branch_scopes) and all(
            s.guaranteed for s in states
        )
        joined.node_states[uid] = _NodeProdState(
            out_type=_merge_union_types([s.out_type for s in states]),
            guaranteed=all_guaranteed and not any_ambig,
            ambiguous=any_ambig,
            node_name=states[0].node_name,
            fn=states[0].fn,
            producer_vertex_ids=producer_vids,
        )

    if all(bs.has_pipe for bs in branch_scopes):
        if all(bs.is_parallel_pipe for bs in branch_scopes) and (
            len({len(bs.pipe_types) for bs in branch_scopes}) == 1
        ):
            arity = len(branch_scopes[0].pipe_types)
            joined.has_pipe = True
            joined.is_parallel_pipe = True
            joined.pipe_types = tuple(
                _merge_union_types([bs.pipe_types[i] for bs in branch_scopes])
                for i in range(arity)
            )
        else:
            joined.has_pipe = True
            joined.is_parallel_pipe = False
            joined.pipe_types = (
                _merge_union_types([_pipe_source_type(bs) for bs in branch_scopes]),
            )
    return joined


def _merge_parallel_scopes(
    pre_scope: _ScopeState,
    branch_scopes: Sequence[_ScopeState],
    branch_plans: Sequence[_ExecutionPlan],
) -> _ScopeState:
    merged = pre_scope.without_pipe(is_entry=False)
    produced_by_branch: list[set[int]] = []
    for bs in branch_scopes:
        merged.sealed_uids.update(bs.sealed_uids)
        changed = {
            uid
            for uid, state in bs.node_states.items()
            if uid not in pre_scope.node_states or pre_scope.node_states[uid] != state
        }
        produced_by_branch.append(changed)

    for idx, plan in enumerate(branch_plans):
        for item in plan.unresolved_depends:
            for other_idx, changed in enumerate(produced_by_branch):
                if other_idx != idx and item.target_uid in changed:
                    raise WiringError(
                        f"Parallel sibling node {item.consumer_name!r} cannot "
                        f"Depends({item.target_name!r}) on parameter "
                        f"{item.param_name!r}"
                    )

    all_changed = set().union(*produced_by_branch) if produced_by_branch else set()
    for uid in all_changed:
        owners = [
            branch_scopes[i].node_states[uid]
            for i, changed in enumerate(produced_by_branch)
            if uid in changed
        ]
        producer_vids = tuple(
            dict.fromkeys(vid for s in owners for vid in s.producer_vertex_ids)
        )
        first = owners[0]
        merged.node_states[uid] = _NodeProdState(
            out_type=first.out_type,
            guaranteed=first.guaranteed and len(owners) == 1 and not first.ambiguous,
            ambiguous=len(owners) >= 2 or any(s.ambiguous for s in owners),
            node_name=first.node_name,
            fn=first.fn,
            producer_vertex_ids=producer_vids,
        )
    return merged


def _find_terminal_skip_put_id(body_plan: _ExecutionPlan) -> str | None:
    if len(body_plan.graph.output_vertex_ids) != 1:
        return None
    out_id = body_plan.graph.output_vertex_ids[0]
    vertex = body_plan.graph.vertices.get(out_id)
    return out_id if isinstance(vertex, TaskVertex) else None


def _compile_task_vertex(
    ctx: _CompileCtx,
    vertex: TaskVertex,
    in_scope: _ScopeState,
) -> tuple[_ScopeState, PortSpec]:
    spec = vertex.spec
    kind: GraphNodeKind = "subflow" if spec.output.is_subflow else "task"
    ctx.nodes.append(
        GraphNode(
            id=vertex.id,
            name=spec.name,
            kind=kind,
            tags=spec.tags,
            retry=spec.retry,
            timeout=spec.timeout,
            parent_id=ctx.parent_id,
            try_mode=spec.try_mode,
        )
    )
    bindings, remaining = _resolve_explicit_and_depends(
        ctx, in_scope, vertex.id, spec.name, spec.params, spec.bound_kwargs
    )
    bindings.update(_wire_remaining_params(ctx, in_scope, remaining, spec.name))
    ctx.vertex_wiring[vertex.id] = bindings

    out_type = (
        spec.output.subflow_output_type
        if spec.output.is_subflow
        else spec.output.annotation
    )
    out_scope = in_scope.with_single_pipe(out_type)
    _record_task_production(out_scope, vertex.id, spec, out_type)
    return out_scope, PortSpec(name="return", annotation=out_type)


def _compile_scope_vertex(
    ctx: _CompileCtx,
    vertex: ScopeVertex,
    in_scope: _ScopeState,
) -> tuple[_ScopeState, PortSpec]:
    scope_name = (
        vertex.name or vertex.body.name or ("safe" if vertex.try_mode else "scope")
    )
    ctx.nodes.append(
        GraphNode(
            id=vertex.id,
            name=scope_name,
            kind="scope",
            parent_id=ctx.parent_id,
            try_mode=vertex.try_mode,
        )
    )
    body_in = in_scope.without_pipe(is_entry=True)
    body_in.fallback_primary_entry = None
    body_in.reserved_bound_names = in_scope.reserved_bound_names | frozenset(
        vertex.bound_inputs
    )

    body_graph, body_plan, body_out_scope = _compile_graph_internal(
        vertex.body, body_in, parent_id=vertex.id
    )
    ctx.nodes.extend(body_graph.nodes)
    ctx.edges.extend(body_graph.edges)

    raw_entry = body_plan.entry_params
    raw_names = {p.name for p in raw_entry}
    unknown_bound = sorted(set(vertex.bound_inputs) - raw_names)
    if unknown_bound:
        raise WiringError(
            f"Unknown or already-bound keyword argument(s) {unknown_bound!r} "
            f"for {scope_name!r}"
        )

    bindings, remaining = _resolve_explicit_and_depends(
        ctx, in_scope, vertex.id, scope_name, raw_entry, vertex.bound_inputs
    )
    # Scope bodies already collected fallback error params internally.
    scope_wire_state = in_scope.clone()
    scope_wire_state.fallback_error_count = None
    scope_wire_state.fallback_error_types_box = None
    scope_wire_state.reserved_bound_names = frozenset()
    bindings.update(
        _wire_remaining_params(ctx, scope_wire_state, remaining, scope_name)
    )

    terminal_skip_id = (
        _find_terminal_skip_put_id(body_plan) if vertex.try_mode else None
    )
    ctx.scope_plans[vertex.id] = _ScopePlan(
        body_plan=body_plan,
        entry_bindings=bindings,
        scope_name=scope_name,
        terminal_skip_put_id=terminal_skip_id,
    )

    body_out_ann = body_plan.output_port.annotation
    if vertex.try_mode:
        unresolved = _filter_resolved_unresolved(
            body_plan.unresolved_depends, in_scope, body_out_scope, "safe"
        )
        ctx.unresolved.extend(unresolved)
        out_ann = wrap_result_annotation(body_out_ann)
        out_scope = in_scope.with_single_pipe(out_ann)
        _seal_new_uids(in_scope, body_out_scope, out_scope, "safe")
        return out_scope, PortSpec(name="return", annotation=out_ann)

    ctx.unresolved.extend(body_plan.unresolved_depends)
    out_scope = body_out_scope.clone()
    out_scope.is_entry = False
    out_scope.fallback_primary_entry = None
    return out_scope, body_plan.output_port


def _compile_parallel_vertex(
    ctx: _CompileCtx,
    vertex: ParallelVertex,
    in_scope: _ScopeState,
) -> tuple[_ScopeState, PortSpec]:
    ctx.nodes.append(
        GraphNode(
            id=vertex.id,
            name="parallel",
            kind="parallel",
            parent_id=ctx.parent_id,
        )
    )
    branch_plans: list[_ExecutionPlan] = []
    branch_scopes: list[_ScopeState] = []
    branch_types: list[Any] = []
    merge_entry = (
        in_scope.is_entry
        and not in_scope.has_pipe
        and in_scope.fallback_primary_entry is None
    )
    for branch in vertex.branches:
        b_in = in_scope.clone()
        b_graph, b_plan, b_out = _compile_graph_internal(
            branch, b_in, parent_id=vertex.id
        )
        ctx.nodes.extend(b_graph.nodes)
        ctx.edges.extend(b_graph.edges)
        branch_plans.append(b_plan)
        branch_scopes.append(b_out)
        branch_types.append(b_plan.output_port.annotation)
        if merge_entry:
            ctx.entry_params = _merge_entry_params(
                ctx.entry_params, b_plan.entry_params, "parallel"
            )
        ctx.unresolved.extend(b_plan.unresolved_depends)

    ctx.parallel_plans[vertex.id] = tuple(branch_plans)
    merged = _merge_parallel_scopes(in_scope, branch_scopes, branch_plans)
    out_types = tuple(branch_types)
    out_scope = merged.with_parallel_pipe(out_types)
    return out_scope, PortSpec(name="return", annotation=_tuple_type(out_types))


def _select_map_target_param(
    body_entry: Sequence[PortSpec],
    map_name: str,
) -> PortSpec:
    req = [p for p in body_entry if not p.has_default]
    opt = [p for p in body_entry if p.has_default]
    if len(req) == 1:
        return req[0]
    if not req and len(opt) == 1:
        return opt[0]
    raise WiringError(
        f"Map body {map_name!r} must have a single target parameter "
        f"(got {len(req)} required, {len(opt)} optional)"
    )


def _validate_map_pipe_input(
    body_entry: Sequence[PortSpec],
    target: PortSpec,
    map_name: str,
) -> None:
    extra_req = [p for p in body_entry if not p.has_default and p.name != target.name]
    if extra_req:
        raise WiringError(
            f"Map {map_name!r} body has unsatisfied required parameter(s) "
            f"{[p.name for p in extra_req]!r}"
        )


def _wire_map_input(
    ctx: _CompileCtx,
    in_scope: _ScopeState,
    body_entry: Sequence[PortSpec],
    target: PortSpec,
    map_name: str,
) -> tuple[bool, dict[str, BindingSource]]:
    if in_scope.has_pipe:
        _validate_map_pipe_input(body_entry, target, map_name)
        return True, {}
    seq_ann = _sequence_type(target.annotation)
    exposed = [
        PortSpec(name=target.name, annotation=seq_ann) if p.name == target.name else p
        for p in body_entry
    ]
    if in_scope.fallback_primary_entry is None:
        ctx.entry_params = _merge_entry_params(ctx.entry_params, exposed, map_name)
        return False, {p.name: EntryInputSource(p.name) for p in exposed}
    fb_bindings = _bind_fallback_entry_params(
        in_scope.fallback_primary_entry,
        exposed,
        map_name,
        unmatched_defaults=in_scope.fallback_unmatched_defaults,
    )
    if target.name not in fb_bindings:
        raise WiringError(
            f"Map {map_name!r} input sequence parameter {target.name!r} cannot be "
            "satisfied from primary entry inputs"
        )
    return False, fb_bindings


def _compile_map_vertex(
    ctx: _CompileCtx,
    vertex: MapVertex,
    in_scope: _ScopeState,
) -> tuple[_ScopeState, PortSpec]:
    map_name = vertex.name or vertex.body.name or "map"
    ctx.nodes.append(
        GraphNode(id=vertex.id, name=map_name, kind="map", parent_id=ctx.parent_id)
    )
    if (
        not in_scope.has_pipe
        and not in_scope.is_entry
        and in_scope.fallback_primary_entry is None
    ):
        raise WiringError(
            f"Map {map_name!r} on a non-pipe branch has no input sequence"
        )
    body_in = in_scope.without_pipe(is_entry=True)
    body_in.fallback_primary_entry = None
    body_in.reserved_bound_names = in_scope.reserved_bound_names
    body_graph, body_plan, body_out = _compile_graph_internal(
        vertex.body, body_in, parent_id=vertex.id
    )
    target = _select_map_target_param(body_plan.entry_params, map_name)
    uses_pipe, entry_bindings = _wire_map_input(
        ctx, in_scope, body_plan.entry_params, target, map_name
    )

    ctx.nodes.extend(body_graph.nodes)
    ctx.edges.extend(body_graph.edges)
    unresolved = _filter_resolved_unresolved(
        body_plan.unresolved_depends, in_scope, body_out, "map"
    )
    ctx.unresolved.extend(unresolved)
    out_ann = _list_type(body_plan.output_port.annotation)
    ctx.map_plans[vertex.id] = _MapPlan(
        body_plan=body_plan,
        over_param=target.name,
        map_name=map_name,
        uses_pipe=uses_pipe,
        entry_bindings=entry_bindings,
        output_type=out_ann,
    )
    out_scope = in_scope.with_single_pipe(out_ann)
    _seal_new_uids(in_scope, body_out, out_scope, "map")
    return out_scope, PortSpec(name="return", annotation=out_ann)


def _unwrap_until_spec(until: Any) -> NodeSpec | None:
    """Return the underlying :class:`NodeSpec` for a node predicate, if any."""
    if isinstance(until, NodeSpec):
        return until
    if isinstance(until, _NodeLike) and isinstance(
        getattr(until, "spec", None), NodeSpec
    ):
        return until.spec
    return None


def _wrap_until_graph(vertex_id: str, spec: NodeSpec) -> GraphSpec:
    vid = f"{vertex_id}:until"
    return GraphSpec(
        vertices={vid: TaskVertex(id=vid, spec=spec)},
        entry_id=vid,
        output_vertex_ids=(vid,),
        transitions=(),
        name=spec.name,
    )


def _compile_loop_until(
    ctx: _CompileCtx,
    vertex_id: str,
    until: Any,
    in_scope: _ScopeState,
    loop_name: str,
) -> tuple[_ExecutionPlan | None, str | None]:
    if until is None:
        return None, None
    node_spec = _unwrap_until_spec(until)
    if node_spec is not None:
        until_graph = _wrap_until_graph(vertex_id, node_spec)
    elif isinstance(until, _FlowLike):
        until_graph = until._graph_spec
    else:
        return None, None

    until_in = in_scope.without_pipe(is_entry=True)
    until_in.fallback_primary_entry = None
    until_in.fallback_error_count = None
    until_in.fallback_error_types_box = None
    _, until_plan, _ = _compile_graph_internal(until_graph, until_in, parent_id=None)
    req = [p for p in until_plan.entry_params if not p.has_default]
    if len(req) > 1:
        raise WiringError(
            f"Loop {loop_name!r} 'until' predicate accepts at most 1 required "
            f"parameter, got {len(req)}"
        )
    if len(req) == 1:
        target: PortSpec | None = req[0]
    elif until_plan.entry_params:
        target = until_plan.entry_params[0]
    else:
        target = None
    ctx.unresolved.extend(until_plan.unresolved_depends)
    return until_plan, target.name if target is not None else None


def _is_void_single_pipe(in_scope: _ScopeState) -> bool:
    return (
        in_scope.has_pipe
        and not in_scope.is_parallel_pipe
        and bool(in_scope.pipe_types)
        and _is_void_type(in_scope.pipe_types[0])
    )


def _compile_loop_body(
    vertex: LoopVertex,
    in_scope: _ScopeState,
) -> tuple[bool, FlowGraph, _ExecutionPlan, _ScopeState]:
    entry_vertex = vertex.body.vertices[vertex.body.entry_id]
    needs_void = _is_void_single_pipe(in_scope) and any(
        not p.has_default
        for p in _collect_carry_candidates(
            entry_vertex,
            None,
            frozenset(),
            exclude_exc=in_scope.fallback_error_count is not None,
        )
    )
    uses_pipe = in_scope.has_pipe and (not _is_void_single_pipe(in_scope) or needs_void)
    body_in = in_scope.clone() if uses_pipe else in_scope.without_pipe(is_entry=True)
    if not uses_pipe:
        body_in.fallback_primary_entry = None
        body_in.reserved_bound_names = in_scope.reserved_bound_names
    body_graph, body_plan, body_out = _compile_graph_internal(
        vertex.body, body_in, parent_id=vertex.id
    )
    return uses_pipe, body_graph, body_plan, body_out


def _wire_loop_entry(
    ctx: _CompileCtx,
    in_scope: _ScopeState,
    body_plan: _ExecutionPlan,
    loop_name: str,
    *,
    uses_pipe: bool,
    fb_entry: tuple[PortSpec, ...] | None,
) -> dict[str, BindingSource]:
    if fb_entry is not None:
        return _bind_fallback_entry_params(
            fb_entry,
            body_plan.entry_params,
            loop_name,
            unmatched_defaults=in_scope.fallback_unmatched_defaults,
        )
    if uses_pipe:
        return {}
    if in_scope.is_entry:
        ctx.entry_params = _merge_entry_params(
            ctx.entry_params, body_plan.entry_params, loop_name
        )
        return {p.name: EntryInputSource(p.name) for p in body_plan.entry_params}
    req = [p for p in body_plan.entry_params if not p.has_default]
    if req:
        raise WiringError(
            f"Loop {loop_name!r} on a non-pipe branch has unsatisfied required "
            f"parameter(s) {[p.name for p in req]!r}"
        )
    return {}


def _compile_loop_vertex(
    ctx: _CompileCtx,
    vertex: LoopVertex,
    in_scope: _ScopeState,
) -> tuple[_ScopeState, PortSpec]:
    loop_name = vertex.body.name or "loop"
    ctx.nodes.append(
        GraphNode(id=vertex.id, name=loop_name, kind="loop", parent_id=ctx.parent_id)
    )
    uses_pipe, body_graph, body_plan, body_out = _compile_loop_body(vertex, in_scope)
    fb_entry = None if uses_pipe else in_scope.fallback_primary_entry
    ctx.nodes.extend(body_graph.nodes)
    ctx.edges.extend(body_graph.edges)
    for out_vid in vertex.body.output_vertex_ids:
        ctx.edges.append(
            GraphEdge(
                source=out_vid,
                target=vertex.body.entry_id,
                kind="loop",
                label=f"max={vertex.max_steps}",
            )
        )

    entry_vertex = vertex.body.vertices[vertex.body.entry_id]
    carry_port = (
        _find_pipe_carry_port(entry_vertex, body_plan, frozenset())
        if uses_pipe
        else _unique_carry_port(body_plan.entry_params)
    )
    body_out_ann = body_plan.output_port.annotation

    entry_bindings = _wire_loop_entry(
        ctx,
        in_scope,
        body_plan,
        loop_name,
        uses_pipe=uses_pipe,
        fb_entry=fb_entry,
    )

    unresolved = _filter_resolved_unresolved(
        body_plan.unresolved_depends, in_scope, body_out, "loop"
    )
    ctx.unresolved.extend(unresolved)
    until_plan, until_param = _compile_loop_until(
        ctx, vertex.id, vertex.until, in_scope, loop_name
    )
    ctx.loop_plans[vertex.id] = _LoopPlan(
        body_plan=body_plan,
        carry_port=carry_port,
        uses_pipe=uses_pipe,
        loop_name=loop_name,
        until_flow_plan=until_plan,
        until_param_name=until_param,
        entry_bindings=entry_bindings,
    )
    out_scope = in_scope.with_single_pipe(body_out_ann)
    _seal_new_uids(in_scope, body_out, out_scope, "loop")
    return out_scope, PortSpec(name="return", annotation=body_out_ann)


def _make_fallback_primary_scope(in_scope: _ScopeState) -> _ScopeState:
    p_in = in_scope.without_pipe(is_entry=True)
    p_in.reserved_bound_names = in_scope.reserved_bound_names
    p_in.fallback_unmatched_defaults = (
        [] if in_scope.fallback_primary_entry is not None else None
    )
    return p_in


def _merge_nested_fallback_entry(
    outer_fb_entry: tuple[PortSpec, ...],
    *extra_groups: Sequence[PortSpec],
) -> tuple[PortSpec, ...]:
    seen_names = {p.name for p in outer_fb_entry}
    extra_defaults: list[PortSpec] = []
    for group in extra_groups:
        for param in group:
            if param.has_default and param.name not in seen_names:
                seen_names.add(param.name)
                extra_defaults.append(param)
    return (*outer_fb_entry, *extra_defaults)


def _propagate_unmatched_defaults(
    target: list[PortSpec] | None,
    outer_fb_entry: tuple[PortSpec, ...],
    fb_entry: tuple[PortSpec, ...],
) -> None:
    if target is None:
        return
    seen = {p.name for p in outer_fb_entry} | {p.name for p in target}
    target.extend(p for p in fb_entry if p.name not in seen)


def _make_fallback_branch_scope(
    in_scope: _ScopeState,
    p_out: _ScopeState,
    primary_entry: tuple[PortSpec, ...],
) -> _ScopeState:
    primary_new_uids = {
        uid: state.node_name
        for uid, state in p_out.node_states.items()
        if uid not in in_scope.node_states
    }
    fb_in = in_scope.without_pipe(is_entry=True)
    fb_in.sealed_uids.update(p_out.sealed_uids)
    fb_in.fallback_primary_entry = primary_entry
    fb_in.fallback_error_count = [0]
    fb_in.fallback_error_types_box = []
    fb_in.fallback_sealed_primary = {
        **(in_scope.fallback_sealed_primary or {}),
        **primary_new_uids,
    }
    return fb_in


def _resolve_fallback_output_ann(p_ann: Any, fb_ann: Any) -> Any:
    if (
        p_ann is inspect.Parameter.empty
        or fb_ann is inspect.Parameter.empty
        or p_ann is Any
        or fb_ann is Any
    ):
        return Any
    return p_ann if p_ann == fb_ann else _merge_union_types([p_ann, fb_ann])


def _compile_fallback_vertex(
    ctx: _CompileCtx,
    vertex: FallbackVertex,
    in_scope: _ScopeState,
) -> tuple[_ScopeState, PortSpec]:
    fb_name = vertex.name or vertex.primary.name or "fallback"
    ctx.nodes.append(
        GraphNode(id=vertex.id, name=fb_name, kind="fallback", parent_id=ctx.parent_id)
    )
    p_in = _make_fallback_primary_scope(in_scope)
    p_graph, p_plan, p_out = _compile_graph_internal(
        vertex.primary, p_in, parent_id=vertex.id
    )
    ctx.nodes.extend(p_graph.nodes)
    ctx.edges.extend(p_graph.edges)
    ctx.unresolved.extend(p_plan.unresolved_depends)

    outer_fb_entry = in_scope.fallback_primary_entry
    entry_bindings: dict[str, BindingSource] | None = None
    if outer_fb_entry is None:
        wire_state = in_scope.clone()
        wire_state.fallback_error_count = None
        wire_state.fallback_error_types_box = None
        entry_bindings = _wire_remaining_params(
            ctx, wire_state, list(p_plan.entry_params), fb_name
        )
        fb_entry = p_plan.entry_params
    else:
        fb_entry = _merge_nested_fallback_entry(
            outer_fb_entry,
            p_plan.entry_params,
            p_in.fallback_unmatched_defaults or (),
        )
        _propagate_unmatched_defaults(
            in_scope.fallback_unmatched_defaults, outer_fb_entry, fb_entry
        )

    fb_in = _make_fallback_branch_scope(in_scope, p_out, fb_entry)
    fb_graph, fb_plan, fb_out = _compile_graph_internal(
        vertex.fallback, fb_in, parent_id=vertex.id
    )
    ctx.nodes.extend(fb_graph.nodes)
    ctx.edges.extend(fb_graph.edges)
    ctx.unresolved.extend(fb_plan.unresolved_depends)
    ctx.edges.append(
        GraphEdge(
            source=vertex.primary.entry_id,
            target=vertex.fallback.entry_id,
            kind="fallback",
            label="fallback",
        )
    )

    err_types: tuple[type[Exception], ...] | None = (
        fb_in.fallback_error_types_box[0] if fb_in.fallback_error_types_box else None
    )
    ctx.fallback_plans[vertex.id] = _FallbackPlan(
        primary_plan=p_plan,
        fallback_plan=fb_plan,
        fallback_error_types=err_types,
        entry_bindings=entry_bindings,
        fallback_name=fb_name,
    )

    out_ann = _resolve_fallback_output_ann(
        p_plan.output_port.annotation, fb_plan.output_port.annotation
    )
    joined = _join_exclusive_scopes(in_scope, [p_out, fb_out])
    out_scope = joined if joined.is_parallel_pipe else joined.with_single_pipe(out_ann)
    return out_scope, PortSpec(name="return", annotation=out_ann)


_VERTEX_COMPILERS: dict[
    type[Any],
    Callable[[_CompileCtx, Any, _ScopeState], tuple[_ScopeState, PortSpec]],
] = {
    TaskVertex: _compile_task_vertex,
    ScopeVertex: _compile_scope_vertex,
    ParallelVertex: _compile_parallel_vertex,
    MapVertex: _compile_map_vertex,
    LoopVertex: _compile_loop_vertex,
    FallbackVertex: _compile_fallback_vertex,
}


_CarryFn: TypeAlias = Callable[
    [Any, _ExecutionPlan | None, frozenset[str], bool], tuple[PortSpec, ...]
]


def _collect_carry_candidates(
    vertex: Vertex,
    plan: _ExecutionPlan | None,
    bound_names: frozenset[str],
    *,
    exclude_exc: bool = False,
) -> tuple[PortSpec, ...]:
    handler = _CARRY_PORT_HANDLERS.get(type(vertex))
    return () if handler is None else handler(vertex, plan, bound_names, exclude_exc)


def _child_plan(mapping: Mapping[str, Any], vid: str, attr: str, fallback: Any) -> Any:
    sub = mapping.get(vid)
    return getattr(sub, attr) if sub is not None else fallback


def _carry_from_task(
    vertex: TaskVertex,
    plan: _ExecutionPlan | None,
    bound_names: frozenset[str],
    exclude_exc: bool,
) -> tuple[PortSpec, ...]:
    wiring = plan.vertex_wiring.get(vertex.id, {}) if plan is not None else {}
    fb_err_names = frozenset(
        name for name, src in wiring.items() if isinstance(src, FallbackErrorSource)
    )
    excluded = bound_names | frozenset(vertex.spec.bound_kwargs) | fb_err_names
    return tuple(
        p
        for p in vertex.spec.params
        if p.param_kind not in _VAR_PARAM_KINDS
        and p.name not in excluded
        and p.depends is None
        and _extract_depends(p.annotation) is None
        and not (exclude_exc and _extract_exception_types(p.annotation) is not None)
    )


def _carry_from_parallel(
    vertex: ParallelVertex,
    plan: _ExecutionPlan | None,
    bound_names: frozenset[str],
    exclude_exc: bool,
) -> tuple[PortSpec, ...]:
    branch_plans = plan.parallel_plans.get(vertex.id, ()) if plan is not None else ()
    # Deliberately do NOT deduplicate across parallel branches.
    ports: list[PortSpec] = []
    for idx, branch in enumerate(vertex.branches):
        b_plan = branch_plans[idx] if idx < len(branch_plans) else plan
        b_entry = branch.vertices[branch.entry_id]
        ports.extend(
            _collect_carry_candidates(
                b_entry, b_plan, bound_names, exclude_exc=exclude_exc
            )
        )
    return tuple(ports)


def _carry_from_map(
    vertex: MapVertex,
    plan: _ExecutionPlan | None,
    bound_names: frozenset[str],
    exclude_exc: bool,
) -> tuple[PortSpec, ...]:
    if plan is None:
        return (PortSpec(name="items", annotation=Any),)
    map_plan = plan.map_plans.get(vertex.id)
    if map_plan is not None:
        return tuple(
            PortSpec(name=p.name, annotation=_sequence_type(p.annotation))
            for p in map_plan.body_plan.entry_params
            if p.name == map_plan.over_param and p.name not in bound_names
        )
    return _collect_carry_candidates(
        vertex.body.vertices[vertex.body.entry_id],
        plan,
        bound_names,
        exclude_exc=exclude_exc,
    )


_CARRY_PORT_HANDLERS: dict[type[Any], _CarryFn] = {
    TaskVertex: _carry_from_task,
    ScopeVertex: lambda v, p, b, e: _collect_carry_candidates(
        v.body.vertices[v.body.entry_id],
        _child_plan(p.scope_plans, v.id, "body_plan", p) if p is not None else None,
        b | frozenset(v.bound_inputs),
        exclude_exc=e,
    ),
    ParallelVertex: _carry_from_parallel,
    MapVertex: _carry_from_map,
    LoopVertex: lambda v, p, b, e: _collect_carry_candidates(
        v.body.vertices[v.body.entry_id],
        _child_plan(p.loop_plans, v.id, "body_plan", p) if p is not None else None,
        b,
        exclude_exc=e,
    ),
    FallbackVertex: lambda v, p, b, e: _collect_carry_candidates(
        v.primary.vertices[v.primary.entry_id],
        _child_plan(p.fallback_plans, v.id, "primary_plan", p)
        if p is not None
        else None,
        b,
        exclude_exc=e,
    ),
}


def _unique_carry_port(candidates: Sequence[PortSpec]) -> PortSpec | None:
    req = [p for p in candidates if not p.has_default]
    opt = [p for p in candidates if p.has_default]
    if len(req) == 1:
        return req[0]
    if not req and len(opt) == 1:
        return opt[0]
    if not req and not opt:
        return None
    raise WiringError(
        f"Loop body entry must have at most 1 carry-over parameter, "
        f"got {len(req)} required and {len(opt)} optional: "
        f"{[p.name for p in candidates]!r}"
    )


def _pipe_carry_from_parallel(
    vertex: ParallelVertex,
    plan: _ExecutionPlan,
    bound_names: frozenset[str],
) -> PortSpec | None:
    branch_plans = plan.parallel_plans.get(vertex.id, ())
    sentinel: PortSpec | None = None
    for idx, branch in enumerate(vertex.branches):
        b_plan = branch_plans[idx] if idx < len(branch_plans) else plan
        port = _find_pipe_carry_port(
            branch.vertices[branch.entry_id], b_plan, bound_names
        )
        if sentinel is None and port is not None:
            sentinel = port
    return sentinel


_PIPE_CARRY_HANDLERS: dict[
    type[Any], Callable[[Any, _ExecutionPlan, frozenset[str]], PortSpec | None]
] = {
    ParallelVertex: _pipe_carry_from_parallel,
    ScopeVertex: lambda v, p, b: _find_pipe_carry_port(
        v.body.vertices[v.body.entry_id],
        _child_plan(p.scope_plans, v.id, "body_plan", p),
        b | frozenset(v.bound_inputs),
    ),
    LoopVertex: lambda v, p, b: _find_pipe_carry_port(
        v.body.vertices[v.body.entry_id],
        _child_plan(p.loop_plans, v.id, "body_plan", p),
        b,
    ),
    FallbackVertex: lambda v, p, b: _find_pipe_carry_port(
        v.primary.vertices[v.primary.entry_id],
        _child_plan(p.fallback_plans, v.id, "primary_plan", p),
        b,
    ),
}


def _find_pipe_carry_port(
    vertex: Vertex,
    plan: _ExecutionPlan,
    bound_names: frozenset[str],
) -> PortSpec | None:
    handler = _PIPE_CARRY_HANDLERS.get(type(vertex))
    if handler is not None:
        return handler(vertex, plan, bound_names)
    return find_vertex_carry_port(vertex, plan, bound_names=bound_names)


def find_vertex_carry_port(
    vertex: Vertex,
    plan: _ExecutionPlan,
    *,
    bound_names: frozenset[str] = frozenset(),
) -> PortSpec | None:
    """Find the unique loop carry-over port on ``vertex``, if any.

    Supports all IR vertex kinds including :class:`FallbackVertex`, and never
    deduplicates parallel branch ports by parameter name.

    Args:
        vertex: Entry vertex of a loop body.
        plan: Compiled execution plan for the loop body.
        bound_names: Outer bound parameter names to exclude.

    Returns:
        The unique carry-over :class:`PortSpec`, or ``None`` for 0-input repeats.

    Raises:
        WiringError: If multiple required or ambiguous optional ports remain.
    """
    return _unique_carry_port(_collect_carry_candidates(vertex, plan, bound_names))


def _ensure_no_outgoing_conflict(
    src: str,
    next_edges: dict[str, str],
    route_edges: dict[str, RouteTransition],
) -> None:
    if src in next_edges or src in route_edges:
        raise WiringError(f"Conflicting or duplicate outgoing edge from vertex {src!r}")


def _register_next_transition(
    graph: GraphSpec,
    trans: NextTransition,
    next_edges: dict[str, str],
    route_edges: dict[str, RouteTransition],
    outgoing: dict[str, list[str]],
) -> None:
    _ensure_no_outgoing_conflict(trans.from_id, next_edges, route_edges)
    if trans.to_id not in graph.vertices:
        raise WiringError(f"Next edge references unknown vertex {trans.to_id!r}")
    next_edges[trans.from_id] = trans.to_id
    outgoing.setdefault(trans.from_id, []).append(trans.to_id)


def _register_route_transition(
    graph: GraphSpec,
    trans: RouteTransition,
    next_edges: dict[str, str],
    route_edges: dict[str, RouteTransition],
    outgoing: dict[str, list[str]],
) -> None:
    _ensure_no_outgoing_conflict(trans.from_id, next_edges, route_edges)
    targets = list(trans.cases.values())
    if trans.default_id is not None:
        targets.append(trans.default_id)
    for tgt in targets:
        if tgt not in graph.vertices:
            raise WiringError(f"Route edge references unknown vertex {tgt!r}")
    route_edges[trans.from_id] = trans
    outgoing.setdefault(trans.from_id, []).extend(dict.fromkeys(targets))


def _toposort_reachable(
    entry_id: str,
    outgoing: dict[str, list[str]],
) -> tuple[str, ...]:
    reachable: set[str] = {entry_id}
    queue: deque[str] = deque([entry_id])
    predecessors: dict[str, set[str]] = {entry_id: set()}
    while queue:
        cur = queue.popleft()
        for tgt in outgoing.get(cur, ()):
            predecessors.setdefault(tgt, set()).add(cur)
            if tgt not in reachable:
                reachable.add(tgt)
                queue.append(tgt)
    sorter: graphlib.TopologicalSorter[str] = graphlib.TopologicalSorter(predecessors)
    try:
        return tuple(sorter.static_order())
    except graphlib.CycleError as exc:
        raise WiringError(f"Cycle detected in workflow graph: {exc}") from exc


def _index_forward_dag(
    graph: GraphSpec,
) -> tuple[tuple[str, ...], dict[str, str], dict[str, RouteTransition]]:
    next_edges: dict[str, str] = {}
    route_edges: dict[str, RouteTransition] = {}
    outgoing: dict[str, list[str]] = {}
    for trans in graph.transitions:
        if isinstance(trans, NextTransition):
            _register_next_transition(graph, trans, next_edges, route_edges, outgoing)
        else:
            _register_route_transition(graph, trans, next_edges, route_edges, outgoing)
    if graph.entry_id not in graph.vertices:
        raise WiringError(f"Graph entry vertex {graph.entry_id!r} does not exist")
    return _toposort_reachable(graph.entry_id, outgoing), next_edges, route_edges


def _emit_transition_edges(
    ctx: _CompileCtx,
    vid: str,
    next_edges: dict[str, str],
    route_edges: dict[str, RouteTransition],
) -> None:
    if vid in next_edges:
        ctx.edges.append(GraphEdge(source=vid, target=next_edges[vid], kind="next"))
        return
    route = route_edges.get(vid)
    if route is None:
        return
    for key, tgt in route.cases.items():
        ctx.edges.append(
            GraphEdge(source=vid, target=tgt, kind="route", label=str(key))
        )
    if route.default_id is not None:
        ctx.edges.append(
            GraphEdge(
                source=vid,
                target=route.default_id,
                kind="default",
                label="default",
            )
        )


def _enqueue_outgoing_scopes(
    vid: str,
    out_scope: _ScopeState,
    next_edges: dict[str, str],
    route_edges: dict[str, RouteTransition],
    incoming: dict[str, list[_ScopeState]],
) -> None:
    if vid in next_edges:
        incoming.setdefault(next_edges[vid], []).append(out_scope.clone())
        return
    route = route_edges.get(vid)
    if route is None:
        return
    targets = list(route.cases.values())
    if route.default_id is not None:
        targets.append(route.default_id)
    for tgt in dict.fromkeys(targets):
        incoming.setdefault(tgt, []).append(out_scope.without_pipe(is_entry=False))


def _compile_graph_internal(
    graph: GraphSpec,
    initial_scope: _ScopeState,
    *,
    parent_id: str | None,
) -> tuple[FlowGraph, _ExecutionPlan, _ScopeState]:
    topo_order, next_edges, route_edges = _index_forward_dag(graph)
    ctx = _CompileCtx(parent_id=parent_id, nodes=[], edges=[])
    incoming: dict[str, list[_ScopeState]] = {graph.entry_id: [initial_scope.clone()]}
    out_scopes: dict[str, _ScopeState] = {}
    out_ports: dict[str, PortSpec] = {}

    for vid in topo_order:
        vertex = graph.vertices[vid]
        in_list = incoming[vid]
        cur_in = (
            in_list[0]
            if len(in_list) == 1
            else _join_exclusive_scopes(initial_scope, in_list)
        )
        compiler = _VERTEX_COMPILERS.get(type(vertex))
        if compiler is None:
            raise WiringError(f"Unsupported vertex type: {type(vertex).__name__}")
        cur_out, out_port = compiler(ctx, vertex, cur_in)
        out_scopes[vid] = cur_out
        out_ports[vid] = out_port
        _emit_transition_edges(ctx, vid, next_edges, route_edges)
        _enqueue_outgoing_scopes(vid, cur_out, next_edges, route_edges, incoming)

    output_ids = tuple(graph.output_vertex_ids)
    out_scope_list = [out_scopes[vid] for vid in output_ids if vid in out_scopes]
    if len(out_scope_list) == 1:
        final_scope = out_scope_list[0]
    elif out_scope_list:
        final_scope = _join_exclusive_scopes(initial_scope, out_scope_list)
    else:
        final_scope = initial_scope.clone()
    out_ann = _merge_union_types(
        [out_ports[vid].annotation for vid in output_ids if vid in out_ports]
    )
    output_port = PortSpec(name="return", annotation=out_ann)
    entry_params = tuple(ctx.entry_params)
    flow_graph = FlowGraph(
        name=graph.name,
        entry_id=graph.entry_id,
        output_ids=output_ids,
        nodes=tuple(ctx.nodes),
        edges=tuple(ctx.edges),
    )
    plan = _ExecutionPlan(
        graph=graph,
        topo_order=topo_order,
        vertex_wiring=ctx.vertex_wiring,
        next_edges=next_edges,
        route_edges=route_edges,
        scope_plans=ctx.scope_plans,
        parallel_plans=ctx.parallel_plans,
        map_plans=ctx.map_plans,
        loop_plans=ctx.loop_plans,
        fallback_plans=ctx.fallback_plans,
        entry_params=entry_params,
        signature=_build_signature(entry_params, output_port),
        output_port=output_port,
        unresolved_depends=tuple(ctx.unresolved),
    )
    return flow_graph, plan, final_scope


def compile_wiring(graph: GraphSpec) -> tuple[FlowGraph, _ExecutionPlan]:
    """Compile a declarative :class:`GraphSpec` into an immutable graph and plan.

    Args:
        graph: Declarative workflow graph IR.

    Returns:
        A pair ``(flow_graph, execution_plan)`` where ``flow_graph`` is deeply
        immutable and safe for inspection or Mermaid rendering.

    Raises:
        WiringError: On DAG cycles, conflicting edges, invalid ``Depends``
            boundaries, or unsatisfied/incompatible parameters.
    """
    flow_graph, plan, _ = _compile_graph_internal(
        graph, _ScopeState(is_entry=True), parent_id=None
    )
    return flow_graph, plan


def resolve_unresolved_depends(plan: _ExecutionPlan) -> None:
    """Reject any remaining unresolved ``Depends`` before execution step 0.

    Args:
        plan: Compiled execution plan to check.

    Raises:
        WiringError: If any ``Depends(node)`` was never satisfied by an upstream
            node in the DAG.
    """
    if not plan.unresolved_depends:
        return
    first = plan.unresolved_depends[0]
    raise WiringError(
        f"Unresolved Depends({first.target_name!r}) on parameter "
        f"{first.param_name!r} of node {first.consumer_name!r}: upstream node "
        f"is not present in the workflow DAG{first.hint}"
    )
