"""Build-time type-driven wiring compiler for Streamlet v2."""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias, Union, cast, get_args, get_origin

from .exceptions import WiringError
from .ir import (
    BackEdgeTransition,
    GraphSpec,
    LoopVertex,
    MapVertex,
    NextTransition,
    NodeSpec,
    ParallelVertex,
    PortSpec,
    RouteTransition,
    SubflowVertex,
    TaskVertex,
    Vertex,
    build_port_spec,
    extract_sequence_element_type,
    is_domain_type,
    is_union_origin,
    unwrap_annotated,
    wrap_result_annotation,
)

__all__ = [
    "BindingSource",
    "BoundValueSource",
    "DomainSource",
    "HoistedInputSource",
    "OptionalScopeSource",
    "ParamBinding",
    "PipeSource",
    "ProducerNameSource",
    "VertexWiring",
    "WiringPlan",
    "canonical_domain_key",
    "compile_wiring",
    "find_vertex_carry_port",
    "is_domain_type",
    "is_type_compatible",
    "resolve_vertex_output_type",
]


@dataclass(frozen=True)
class BoundValueSource:
    """Resolved from `.bind(param=value)`."""

    value: Any


@dataclass(frozen=True)
class PipeSource:
    """Resolved from the immediate upstream vertex output."""


@dataclass(frozen=True)
class DomainSource:
    """Resolved uniquely from an upstream Domain type producer."""

    producer_name: str
    domain_type: Any


@dataclass(frozen=True)
class ProducerNameSource:
    """Resolved explicitly by `param.name == producer_name`."""

    producer_name: str


@dataclass(frozen=True)
class HoistedInputSource:
    """Unresolved parameter hoisted into the compiled Flow signature."""

    input_name: str


@dataclass(frozen=True)
class OptionalScopeSource:
    """Conditionally produced upstream; falls back to parameter default."""

    domain_type: Any | None
    producer_name: str | None


BindingSource: TypeAlias = (
    BoundValueSource
    | PipeSource
    | DomainSource
    | ProducerNameSource
    | HoistedInputSource
    | OptionalScopeSource
)


@dataclass(frozen=True)
class ParamBinding:
    """Binding decision for a single callable parameter."""

    param: PortSpec
    source: BindingSource


@dataclass(frozen=True)
class VertexWiring:
    """Compiled wiring instructions for one vertex."""

    bindings: tuple[ParamBinding, ...] = ()
    mapped_param: PortSpec | None = None
    mapped_from_hoisted: str | None = None
    parallel_mode: Literal["homogeneous", "heterogeneous"] | None = None
    parallel_output_type: Any = inspect.Parameter.empty
    deferred_error: WiringError | None = None


@dataclass(frozen=True)
class WiringPlan:
    """Complete build-time wiring plan for a GraphSpec."""

    vertex_wiring: dict[str, VertexWiring]
    hoisted_params: tuple[PortSpec, ...]
    signature: inspect.Signature
    output_type: Any
    output_is_domain: bool
    output_port: PortSpec
    parallel_plans: dict[str, tuple[WiringPlan, ...]] = field(default_factory=dict)
    loop_plans: dict[str, WiringPlan] = field(default_factory=dict)
    loop_carry_param: dict[str, str | None] = field(default_factory=dict)
    loop_carry_port: dict[str, PortSpec | None] = field(default_factory=dict)
    loop_ambiguous_carry: dict[str, tuple[str, ...]] = field(default_factory=dict)
    map_body_plans: dict[str, WiringPlan] = field(default_factory=dict)
    deferred_error: WiringError | None = None


@dataclass(frozen=True)
class _ProducerSlot:
    producer_name: str
    output_type: Any
    is_domain: bool
    try_mode: bool


class _ScopeState:
    """Tracks active Domain producers, named producers, and immediate pipe output."""

    def __init__(
        self,
        *,
        domain_producers: dict[Any, list[_ProducerSlot]] | None = None,
        partial_domain_types: dict[Any, list[_ProducerSlot]] | None = None,
        named_producers: dict[str, _ProducerSlot | None] | None = None,
        partial_named_producers: dict[str, _ProducerSlot] | None = None,
        last_output: _ProducerSlot | None = None,
    ) -> None:
        self.domain_producers: dict[Any, list[_ProducerSlot]] = (
            {k: list(v) for k, v in domain_producers.items()}
            if domain_producers
            else {}
        )
        self.partial_domain_types: dict[Any, list[_ProducerSlot]] = (
            {k: list(v) for k, v in partial_domain_types.items()}
            if partial_domain_types
            else {}
        )
        self.named_producers: dict[str, _ProducerSlot | None] = (
            dict(named_producers) if named_producers else {}
        )
        self.partial_named_producers: dict[str, _ProducerSlot] = (
            dict(partial_named_producers) if partial_named_producers else {}
        )
        self.last_output: _ProducerSlot | None = last_output

    def clone(self) -> _ScopeState:
        return _ScopeState(
            domain_producers=self.domain_producers,
            partial_domain_types=self.partial_domain_types,
            named_producers=self.named_producers,
            partial_named_producers=self.partial_named_producers,
            last_output=self.last_output,
        )

    def register_output(
        self,
        slot: _ProducerSlot,
        *,
        consumed_domain_types: Iterable[Any] = (),
    ) -> None:
        self.named_producers[slot.producer_name] = slot
        self.partial_named_producers.pop(slot.producer_name, None)
        self.last_output = slot

        if not slot.is_domain:
            return

        out_key = canonical_domain_key(slot.output_type)
        # If this node consumed the same Domain type it outputs, refine/replace it.
        if any(
            canonical_domain_key(c) == out_key
            or is_type_compatible(slot.output_type, c)
            for c in consumed_domain_types
        ):
            self.domain_producers[out_key] = [slot]
        else:
            existing = self.domain_producers.get(out_key, [])
            if not any(p.producer_name == slot.producer_name for p in existing):
                existing.append(slot)
            self.domain_producers[out_key] = existing
        self.partial_domain_types.pop(out_key, None)


def canonical_domain_key(tp: Any) -> Any:
    """Unwrap Annotated and single-arm Optional wrappers to the canonical Domain key."""
    base = unwrap_annotated(tp)
    origin = get_origin(base)
    if is_union_origin(origin):
        non_none = [a for a in get_args(base) if a is not type(None)]
        if len(non_none) == 1:
            return unwrap_annotated(non_none[0])
    return base


def _is_void_type(tp: Any) -> bool:
    return tp in (None, type(None))


def is_type_compatible(source_type: Any, target_type: Any) -> bool:
    """Return True when a value of `source_type` satisfies `target_type`."""
    if source_type is inspect.Parameter.empty or target_type is inspect.Parameter.empty:
        return True
    if source_type is Any or target_type is Any or target_type is object:
        return True

    src = unwrap_annotated(source_type)
    tgt = unwrap_annotated(target_type)
    if src is Any or tgt is Any or tgt is object:
        return True
    if src == tgt:
        return True

    src_origin = get_origin(src)
    tgt_origin = get_origin(tgt)

    if is_union_origin(src_origin):
        return all(is_type_compatible(arm, tgt) for arm in get_args(src))
    if is_union_origin(tgt_origin):
        return any(is_type_compatible(src, arm) for arm in get_args(tgt))

    if src_origin is not None and tgt_origin is not None:
        if src_origin != tgt_origin:
            if not (
                isinstance(src_origin, type)
                and isinstance(tgt_origin, type)
                and issubclass(src_origin, tgt_origin)
            ):
                return False
        src_args = get_args(src)
        tgt_args = get_args(tgt)
        if not tgt_args:
            return True
        if len(src_args) != len(tgt_args):
            return False
        return all(
            is_type_compatible(sa, ta)
            for sa, ta in zip(src_args, tgt_args, strict=True)
        )

    if src_origin is not None and tgt_origin is None and isinstance(tgt, type):
        if isinstance(src_origin, type) and issubclass(src_origin, tgt):
            return True
        return False

    if (
        src_origin is None
        and tgt_origin is None
        and isinstance(src, type)
        and isinstance(tgt, type)
    ):
        if src is bool and tgt is int:
            return False
        return issubclass(src, tgt)

    return False


def _effective_node_output(spec: NodeSpec, try_mode: bool) -> tuple[Any, bool]:
    if spec.output.is_subflow:
        base_out = spec.output.subflow_output_type
    else:
        base_out = spec.output.annotation
    eff_try = try_mode or spec.try_mode
    eff_type = wrap_result_annotation(base_out) if eff_try else base_out
    return eff_type, is_domain_type(eff_type)


def _find_matching_domain_key(
    target_type: Any,
    pool: dict[Any, list[_ProducerSlot]],
) -> tuple[Any | None, list[_ProducerSlot]]:
    key = canonical_domain_key(target_type)
    if key in pool:
        return key, pool[key]
    matches: list[tuple[Any, list[_ProducerSlot]]] = []
    for k, slots in pool.items():
        if slots and is_type_compatible(slots[0].output_type, target_type):
            matches.append((k, slots))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        combined: list[_ProducerSlot] = []
        for _, slots in matches:
            combined.extend(slots)
        return matches[0][0], combined
    return None, []


class _HoistRegistry:
    """Collects hoisted unresolved parameters in topological order."""

    def __init__(self) -> None:
        self.params: dict[str, PortSpec] = {}

    def add(self, port: PortSpec) -> BindingSource:
        existing = self.params.get(port.name)
        if existing is not None:
            if not (
                is_type_compatible(existing.annotation, port.annotation)
                or is_type_compatible(port.annotation, existing.annotation)
            ):
                raise WiringError(
                    f"Conflicting hoisted parameter types for {port.name!r}: "
                    f"{existing.annotation!r} vs {port.annotation!r}"
                )
            if (
                existing.has_default
                and port.has_default
                and existing.default != port.default
            ):
                raise WiringError(
                    f"Conflicting default values for hoisted parameter {port.name!r}"
                )
            # Keep the hoisted parameter required if ANY consumer lacks a default.
            if existing.has_default and not port.has_default:
                self.params[port.name] = port
        else:
            self.params[port.name] = port
        return HoistedInputSource(port.name)

    def build_signature(
        self, return_annotation: Any
    ) -> tuple[tuple[PortSpec, ...], inspect.Signature]:
        required: list[PortSpec] = []
        optional: list[PortSpec] = []
        for port in self.params.values():
            if port.has_default:
                optional.append(port)
            else:
                required.append(port)
        ordered = tuple(required + optional)
        sig_params = [
            inspect.Parameter(
                name=p.name,
                kind=inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=p.default if p.has_default else inspect.Parameter.empty,
                annotation=p.annotation,
            )
            for p in ordered
        ]
        return ordered, inspect.Signature(
            parameters=sig_params,
            return_annotation=return_annotation,
        )


def _resolve_node_params(
    spec: NodeSpec,
    scope: _ScopeState,
    hoist: _HoistRegistry,
    *,
    allow_pipe: bool,
    loop_initial_names: frozenset[str] = frozenset(),
    is_loop_entry: bool = False,
) -> tuple[VertexWiring, set[Any]]:
    """Resolve parameters of a TaskVertex / SubflowVertex against scope."""
    regular_params = [
        p
        for p in spec.params
        if p.param_kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]

    preliminary: dict[str, BindingSource] = {}
    consumed_domains: set[Any] = set()
    consumed_last_output = False
    unresolved_indices: list[int] = []

    for idx, p in enumerate(regular_params):
        # Level 1: explicit .bind() or loop-entry initial_kwargs
        if p.name in spec.bound_kwargs:
            preliminary[p.name] = BoundValueSource(spec.bound_kwargs[p.name])
            continue
        if is_loop_entry and p.name in loop_initial_names:
            preliminary[p.name] = HoistedInputSource(p.name)
            continue

        # Level 2: explicit producer name match (`param.name == producer_name`)
        if p.name in scope.named_producers:
            slot = scope.named_producers[p.name]
            if slot is None:
                raise WiringError(
                    f"Ambiguous producer name {p.name!r} referenced by node "
                    f"{spec.name!r}",
                    node_name=spec.name,
                )
            if not is_type_compatible(slot.output_type, p.annotation):
                raise WiringError(
                    f"Parameter {p.name!r} on node {spec.name!r} expects "
                    f"{p.annotation!r}, but upstream producer {p.name!r} outputs "
                    f"{slot.output_type!r}",
                    node_name=spec.name,
                )
            preliminary[p.name] = ProducerNameSource(p.name)
            if (
                scope.last_output is not None
                and slot.producer_name == scope.last_output.producer_name
            ):
                consumed_last_output = True
            if slot.is_domain:
                consumed_domains.add(canonical_domain_key(slot.output_type))
            continue

        if p.name in scope.partial_named_producers:
            slot = scope.partial_named_producers[p.name]
            if not is_type_compatible(slot.output_type, p.annotation):
                raise WiringError(
                    f"Parameter {p.name!r} on node {spec.name!r} expects "
                    f"{p.annotation!r}, but conditional producer {p.name!r} outputs "
                    f"{slot.output_type!r}",
                    node_name=spec.name,
                )
            if not p.has_default:
                raise WiringError(
                    f"Parameter {p.name!r} on node {spec.name!r} depends on "
                    f"conditional branch output {p.name!r} and must provide a default",
                    node_name=spec.name,
                )
            preliminary[p.name] = OptionalScopeSource(
                domain_type=None,
                producer_name=p.name,
            )
            continue

        # Level 3: unique Domain type matching (multi-producer ambiguity -> WiringError)
        if p.is_domain:
            d_key, slots = _find_matching_domain_key(
                p.annotation, scope.domain_producers
            )
            if len(slots) > 1:
                names = ", ".join(s.producer_name for s in slots)
                raise WiringError(
                    f"Ambiguous Domain type {p.annotation!r} for parameter "
                    f"{p.name!r} on node {spec.name!r} (producers: {names}); "
                    "disambiguate by naming the parameter after the producer",
                    node_name=spec.name,
                )
            if len(slots) == 1:
                slot = slots[0]
                preliminary[p.name] = DomainSource(
                    producer_name=slot.producer_name,
                    domain_type=slot.output_type,
                )
                if (
                    scope.last_output is not None
                    and slot.producer_name == scope.last_output.producer_name
                ):
                    consumed_last_output = True
                consumed_domains.add(d_key)
                continue

            p_key, p_slots = _find_matching_domain_key(
                p.annotation, scope.partial_domain_types
            )
            if p_slots:
                if not p.has_default:
                    raise WiringError(
                        f"Parameter {p.name!r} ({p.annotation!r}) on node "
                        f"{spec.name!r} is only guaranteed on some conditional "
                        "branches and must have a default value",
                        node_name=spec.name,
                    )
                preliminary[p.name] = OptionalScopeSource(
                    domain_type=p_key,
                    producer_name=None,
                )
                continue

        unresolved_indices.append(idx)

    # Level 4: immediate 1-arg pipe compatibility
    if (
        allow_pipe
        and scope.last_output is not None
        and not consumed_last_output
        and unresolved_indices
    ):
        required_unresolved = [
            i for i in unresolved_indices if not regular_params[i].has_default
        ]
        target_idx: int | None = None
        if len(required_unresolved) == 1:
            target_idx = required_unresolved[0]
        elif len(unresolved_indices) == 1:
            target_idx = unresolved_indices[0]

        if target_idx is not None:
            target_param = regular_params[target_idx]
            last = scope.last_output
            if is_type_compatible(last.output_type, target_param.annotation):
                preliminary[target_param.name] = PipeSource()
                unresolved_indices.remove(target_idx)
                if last.is_domain:
                    consumed_domains.add(canonical_domain_key(last.output_type))
            elif (
                not last.is_domain
                and not _is_void_type(last.output_type)
                and last.output_type is not inspect.Parameter.empty
            ):
                raise WiringError(
                    f"Cannot pipe output of {last.producer_name!r} "
                    f"({last.output_type!r}) into parameter {target_param.name!r} "
                    f"({target_param.annotation!r}) of node {spec.name!r}",
                    node_name=spec.name,
                )

    # Level 5: resolve against loop initial_kwargs or hoist onto Flow signature
    for idx in unresolved_indices:
        p = regular_params[idx]
        if p.name in loop_initial_names:
            preliminary[p.name] = HoistedInputSource(p.name)
        else:
            preliminary[p.name] = hoist.add(p)

    regular_names = {p.name for p in regular_params}
    ordered_bindings = tuple(
        [ParamBinding(param=p, source=preliminary[p.name]) for p in regular_params]
        + [
            ParamBinding(
                param=build_port_spec(extra_k, Any),
                source=BoundValueSource(extra_v),
            )
            for extra_k, extra_v in spec.bound_kwargs.items()
            if extra_k not in regular_names
        ]
    )
    return VertexWiring(bindings=ordered_bindings), consumed_domains


def _resolve_map_vertex(
    vertex: MapVertex,
    scope: _ScopeState,
    hoist: _HoistRegistry,
    *,
    allow_pipe: bool,
    loop_initial_names: frozenset[str] = frozenset(),
    is_loop_entry: bool = False,
) -> tuple[VertexWiring, _ProducerSlot]:
    spec = vertex.spec
    regular_params = [
        p
        for p in spec.params
        if p.param_kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]

    if vertex.has_bound_sequence:
        has_upstream = False
        elem_type: Any = Any
    elif allow_pipe and scope.last_output is not None:
        has_upstream = True
        is_seq, elem_type = extract_sequence_element_type(scope.last_output.output_type)
        if not is_seq:
            raise WiringError(
                f".map() on node {spec.name!r} requires an upstream Sequence/list, "
                f"got {scope.last_output.output_type!r}",
                node_name=spec.name,
            )
    else:
        has_upstream = False
        elem_type = Any

    bound_or_scoped: dict[str, BindingSource] = {}
    loop_initial_candidates: list[PortSpec] = []
    remaining: list[PortSpec] = []

    for p in regular_params:
        if p.name in spec.bound_kwargs:
            bound_or_scoped[p.name] = BoundValueSource(spec.bound_kwargs[p.name])
            continue
        if p.name == vertex.over:
            remaining.append(p)
            continue
        if is_loop_entry and p.name in loop_initial_names:
            bound_or_scoped[p.name] = HoistedInputSource(p.name)
            loop_initial_candidates.append(p)
            continue
        if p.name in scope.named_producers:
            slot = scope.named_producers[p.name]
            if slot is None:
                raise WiringError(
                    f"Ambiguous producer name {p.name!r} referenced by mapped "
                    f"node {spec.name!r}",
                    node_name=spec.name,
                )
            if is_type_compatible(slot.output_type, p.annotation):
                bound_or_scoped[p.name] = ProducerNameSource(p.name)
                continue
        if p.is_domain:
            _, slots = _find_matching_domain_key(p.annotation, scope.domain_producers)
            if len(slots) == 1:
                bound_or_scoped[p.name] = DomainSource(
                    producer_name=slots[0].producer_name,
                    domain_type=slots[0].output_type,
                )
                continue
        if p.name in loop_initial_names:
            bound_or_scoped[p.name] = HoistedInputSource(p.name)
            loop_initial_candidates.append(p)
            continue
        remaining.append(p)

    if loop_initial_candidates and (
        not remaining
        or (
            not has_upstream
            and not vertex.has_bound_sequence
            and all(p.has_default for p in remaining)
            and any(not p.has_default for p in loop_initial_candidates)
        )
    ):
        remaining = loop_initial_candidates

    mapped_param: PortSpec | None = None
    deferred_error: WiringError | None = None
    if vertex.over is not None:
        for p in remaining:
            if p.name == vertex.over:
                mapped_param = p
                break
        if mapped_param is None:
            raise WiringError(
                f".map(over={vertex.over!r}) parameter not found or already bound "
                f"on node {spec.name!r}",
                node_name=spec.name,
            )
        if has_upstream and not is_type_compatible(elem_type, mapped_param.annotation):
            raise WiringError(
                f".map(over={vertex.over!r}) expects {mapped_param.annotation!r}, "
                f"incompatible with upstream element type {elem_type!r}",
                node_name=spec.name,
            )
    else:
        if not remaining:
            raise WiringError(
                f".map() on node {spec.name!r} found no unbound parameter to map over",
                node_name=spec.name,
            )
        if len(remaining) == 1:
            candidate = remaining[0]
            if has_upstream and not is_type_compatible(elem_type, candidate.annotation):
                raise WiringError(
                    f".map() parameter {candidate.name!r} "
                    f"({candidate.annotation!r}) on node {spec.name!r} is "
                    f"incompatible with upstream element type {elem_type!r}",
                    node_name=spec.name,
                )
            mapped_param = candidate
        else:
            compat = [
                p
                for p in remaining
                if not has_upstream or is_type_compatible(elem_type, p.annotation)
            ]
            if len(compat) == 1:
                mapped_param = compat[0]
            elif len(compat) > 1:
                req_compat = [p for p in compat if not p.has_default]
                if len(req_compat) == 1:
                    mapped_param = req_compat[0]
                else:
                    err = WiringError(
                        f".map() on node {spec.name!r} has multiple compatible "
                        "parameters; specify `over='param_name'`",
                        node_name=spec.name,
                    )
                    if has_upstream:
                        raise err
                    deferred_error = err
                    mapped_param = req_compat[0] if req_compat else compat[0]
            else:
                raise WiringError(
                    f".map() on node {spec.name!r} has no parameter compatible with "
                    f"element type {elem_type!r}",
                    node_name=spec.name,
                )

    mapped_from_hoisted: str | None = None
    bindings: list[ParamBinding] = []
    for p in regular_params:
        if p.name == mapped_param.name:
            if vertex.has_bound_sequence:
                bindings.append(
                    ParamBinding(
                        param=p, source=BoundValueSource(vertex.bound_sequence)
                    )
                )
            elif has_upstream:
                bindings.append(ParamBinding(param=p, source=PipeSource()))
            else:
                if p.name not in loop_initial_names:
                    seq_ann: Any = (
                        cast("Any", Sequence)[p.annotation]
                        if p.annotation not in (inspect.Parameter.empty, Any)
                        else Sequence[Any]
                    )
                    seq_port = build_port_spec(p.name, seq_ann)
                    hoist.add(seq_port)
                mapped_from_hoisted = p.name
                bindings.append(ParamBinding(param=p, source=PipeSource()))
        elif p.name in bound_or_scoped:
            bindings.append(ParamBinding(param=p, source=bound_or_scoped[p.name]))
        else:
            bindings.append(ParamBinding(param=p, source=hoist.add(p)))

    regular_names = {p.name for p in regular_params}
    for extra_k, extra_v in spec.bound_kwargs.items():
        if extra_k not in regular_names:
            bindings.append(
                ParamBinding(
                    param=build_port_spec(extra_k, Any),
                    source=BoundValueSource(extra_v),
                )
            )

    item_out, _ = _effective_node_output(spec, try_mode=False)
    list_ann: Any = (
        cast("Any", list)[item_out]
        if item_out not in (inspect.Parameter.empty, Any)
        else list[Any]
    )
    agg_ann = wrap_result_annotation(list_ann) if vertex.try_mode else list_ann
    slot = _ProducerSlot(
        producer_name=spec.name,
        output_type=agg_ann,
        is_domain=is_domain_type(agg_ann),
        try_mode=vertex.try_mode,
    )
    return (
        VertexWiring(
            bindings=tuple(bindings),
            mapped_param=mapped_param,
            mapped_from_hoisted=mapped_from_hoisted,
            deferred_error=deferred_error,
        ),
        slot,
    )


def _join_branch_scopes(
    pre_scope: _ScopeState,
    branch_scopes: list[_ScopeState],
) -> _ScopeState:
    """Compute SSA join across branches (intersection guaranteed, diff partial)."""
    if not branch_scopes:
        return pre_scope.clone()

    joined = pre_scope.clone()

    all_domain_keys: set[Any] = set()
    for sc in branch_scopes:
        all_domain_keys.update(sc.domain_producers.keys())

    new_domain_producers: dict[Any, list[_ProducerSlot]] = {}
    new_partial_domains: dict[Any, list[_ProducerSlot]] = dict(
        pre_scope.partial_domain_types
    )

    for key in all_domain_keys:
        present_in_all = all(
            key in sc.domain_producers and bool(sc.domain_producers[key])
            for sc in branch_scopes
        )
        if present_in_all:
            first_slots = branch_scopes[0].domain_producers[key]
            if all(sc.domain_producers[key] == first_slots for sc in branch_scopes):
                new_domain_producers[key] = list(first_slots)
            else:
                rep = first_slots[0]
                new_domain_producers[key] = [
                    _ProducerSlot(
                        producer_name=rep.producer_name,
                        output_type=rep.output_type,
                        is_domain=True,
                        try_mode=any(
                            s.try_mode
                            for sc in branch_scopes
                            for s in sc.domain_producers[key]
                        ),
                    )
                ]
            new_partial_domains.pop(key, None)
        else:
            collected: list[_ProducerSlot] = []
            for sc in branch_scopes:
                collected.extend(sc.domain_producers.get(key, ()))
            if collected:
                new_partial_domains[key] = collected

    joined.domain_producers = new_domain_producers
    joined.partial_domain_types = new_partial_domains

    all_names: set[str] = set()
    for sc in branch_scopes:
        all_names.update(sc.named_producers.keys())

    new_named: dict[str, _ProducerSlot | None] = {}
    new_partial_named: dict[str, _ProducerSlot] = dict(
        pre_scope.partial_named_producers
    )
    for name in all_names:
        in_all = all(name in sc.named_producers for sc in branch_scopes)
        if in_all:
            first_slot = branch_scopes[0].named_producers[name]
            if any(sc.named_producers[name] is None for sc in branch_scopes):
                new_named[name] = None
            elif all(sc.named_producers[name] == first_slot for sc in branch_scopes):
                new_named[name] = first_slot
            elif first_slot is not None and all(
                sc.named_producers[name] is not None
                and is_type_compatible(
                    sc.named_producers[name].output_type,  # type: ignore[union-attr]
                    first_slot.output_type,
                )
                and is_type_compatible(
                    first_slot.output_type,
                    sc.named_producers[name].output_type,  # type: ignore[union-attr]
                )
                for sc in branch_scopes
            ):
                new_named[name] = first_slot
            else:
                new_named[name] = None
            new_partial_named.pop(name, None)
        else:
            sample = next(
                sc.named_producers[name]
                for sc in branch_scopes
                if name in sc.named_producers and sc.named_producers[name] is not None
            )
            if sample is not None:
                new_partial_named[name] = sample

    joined.named_producers = new_named
    joined.partial_named_producers = new_partial_named

    branch_outputs = [sc.last_output for sc in branch_scopes]
    if all(out is not None for out in branch_outputs):
        concrete = [out for out in branch_outputs if out is not None]
        first = concrete[0]
        if all(
            is_type_compatible(o.output_type, first.output_type)
            and is_type_compatible(first.output_type, o.output_type)
            for o in concrete
        ):
            joined.last_output = _ProducerSlot(
                producer_name=first.producer_name,
                output_type=first.output_type,
                is_domain=first.is_domain,
                try_mode=any(o.try_mode for o in concrete),
            )
        else:
            types = tuple(dict.fromkeys(o.output_type for o in concrete))
            if any(t is inspect.Parameter.empty or t is Any for t in types):
                joined_type: Any = Any
            else:
                joined_type = Union[types]  # noqa: UP007
            joined.last_output = _ProducerSlot(
                producer_name=first.producer_name,
                output_type=joined_type,
                is_domain=is_domain_type(joined_type),
                try_mode=any(o.try_mode for o in concrete),
            )
    else:
        joined.last_output = None

    return joined


def _merge_parallel_scopes(
    pre_scope: _ScopeState,
    branch_scopes: list[_ScopeState],
    vertex: ParallelVertex,
) -> tuple[_ScopeState, Literal["homogeneous", "heterogeneous"], Any]:
    """Merge parallel branch outputs into scope and detect homogeneous list[T]."""
    merged = pre_scope.clone()
    if not vertex.try_mode:
        pre_domain_names = {
            k: {s.producer_name for s in slots}
            for k, slots in pre_scope.domain_producers.items()
        }
        pre_named_keys = set(pre_scope.named_producers.keys())

        for sc in branch_scopes:
            for key, slots in sc.domain_producers.items():
                pre_names = pre_domain_names.get(key, set())
                new_slots = [s for s in slots if s.producer_name not in pre_names]
                if not new_slots:
                    continue
                target = merged.domain_producers.setdefault(key, [])
                for ns in new_slots:
                    if not any(t.producer_name == ns.producer_name for t in target):
                        target.append(ns)
                if len(new_slots) == 1 and len(target) > 1:
                    touched_branches = sum(
                        1
                        for bsc in branch_scopes
                        if any(
                            s.producer_name not in pre_names
                            for s in bsc.domain_producers.get(key, ())
                        )
                    )
                    if touched_branches == 1:
                        merged.domain_producers[key] = list(new_slots)

            for name, slot in sc.named_producers.items():
                if name in pre_named_keys and slot == pre_scope.named_producers.get(
                    name
                ):
                    continue
                if name in merged.named_producers and name not in pre_named_keys:
                    merged.named_producers[name] = None
                else:
                    merged.named_producers[name] = slot

    branch_outs = [sc.last_output for sc in branch_scopes]
    non_none = [o for o in branch_outs if o is not None]
    if len(non_none) == len(branch_scopes) and len(non_none) > 0:
        first_tp = non_none[0].output_type
        is_homogeneous = (
            not _is_void_type(first_tp)
            and first_tp is not inspect.Parameter.empty
            and all(
                o.output_type is not inspect.Parameter.empty
                and is_type_compatible(o.output_type, first_tp)
                and is_type_compatible(first_tp, o.output_type)
                for o in non_none[1:]
            )
        )
        if is_homogeneous:
            agg_type: Any = (
                cast("Any", list)[first_tp] if first_tp is not Any else list[Any]
            )
            if vertex.try_mode:
                agg_type = wrap_result_annotation(agg_type)
            slot = _ProducerSlot(
                producer_name=f"parallel_{vertex.id}",
                output_type=agg_type,
                is_domain=is_domain_type(agg_type),
                try_mode=vertex.try_mode,
            )
            if vertex.try_mode:
                merged.register_output(slot)
            else:
                merged.last_output = slot
            return merged, "homogeneous", agg_type

    if vertex.try_mode:
        last_tp = (
            branch_scopes[-1].last_output.output_type
            if (branch_scopes and branch_scopes[-1].last_output is not None)
            else Any
        )
        if last_tp is inspect.Parameter.empty:
            last_tp = Any
        try_type: Any = wrap_result_annotation(last_tp)
        merged.register_output(
            _ProducerSlot(
                producer_name=f"parallel_{vertex.id}",
                output_type=try_type,
                is_domain=is_domain_type(try_type),
                try_mode=True,
            )
        )
        return merged, "heterogeneous", try_type

    merged.last_output = None
    return merged, "heterogeneous", inspect.Parameter.empty


def _eff_binding_port(v: Vertex, vw: VertexWiring, b: ParamBinding) -> PortSpec:
    if (
        isinstance(v, MapVertex)
        and not v.has_bound_sequence
        and vw.mapped_param is not None
        and b.param.name == vw.mapped_param.name
    ):
        seq_ann: Any = (
            cast("Any", Sequence)[b.param.annotation]
            if b.param.annotation not in (inspect.Parameter.empty, Any)
            else Sequence[Any]
        )
        return build_port_spec(
            b.param.name,
            seq_ann,
            default=b.param.default,
            param_kind=b.param.param_kind,
        )
    return b.param


def _vertex_has_incompatible_pipe(
    graph: GraphSpec,
    plan: WiringPlan,
    vertex_id: str,
    exit_type: Any,
) -> bool:
    v = graph.vertices.get(vertex_id)
    if v is None:
        return False
    if isinstance(v, (TaskVertex, SubflowVertex, MapVertex)):
        vw = plan.vertex_wiring.get(vertex_id)
        if vw is None:
            return False
        for b in vw.bindings:
            if isinstance(b.source, PipeSource):
                eff_port = _eff_binding_port(v, vw, b)
                return not is_type_compatible(exit_type, eff_port.annotation)
        return False
    if isinstance(v, LoopVertex):
        lp = plan.loop_plans.get(vertex_id)
        return lp is not None and _vertex_has_incompatible_pipe(
            v.body, lp, v.body.entry_id, exit_type
        )
    return any(
        _vertex_has_incompatible_pipe(branch, bp, branch.entry_id, exit_type)
        for branch, bp in zip(
            v.branches,
            plan.parallel_plans.get(vertex_id, ()),
            strict=True,
        )
    )


def _collect_graph_producer_names(graph: GraphSpec) -> set[str]:
    names: set[str] = set()
    for vid, v in graph.vertices.items():
        if isinstance(v, (TaskVertex, SubflowVertex, MapVertex)):
            names.add(v.spec.name)
        elif isinstance(v, ParallelVertex):
            names.add(f"parallel_{vid}")
            for branch in v.branches:
                if branch.try_mode:
                    names.add(branch.name or "flow")
                else:
                    names.update(_collect_graph_producer_names(branch))
        elif isinstance(v, LoopVertex):
            if v.try_mode:
                names.add(v.body.name or "loop")
            else:
                names.update(_collect_graph_producer_names(v.body))
    return names


def _collect_external_carry_candidates(
    graph: GraphSpec,
    plan: WiringPlan,
    internal_producers: set[str],
    *,
    skip_vid: str | None = None,
) -> dict[str, PortSpec]:
    candidates: dict[str, PortSpec] = {}

    def _record(port: PortSpec) -> None:
        existing = candidates.get(port.name)
        if existing is None or (existing.has_default and not port.has_default):
            candidates[port.name] = port

    for vid, v in graph.vertices.items():
        if vid == skip_vid:
            continue
        if isinstance(v, (TaskVertex, SubflowVertex, MapVertex)):
            vw = plan.vertex_wiring.get(vid)
            if vw is None:
                continue
            for b in vw.bindings:
                is_mapped_hoisted = (
                    isinstance(v, MapVertex)
                    and not v.has_bound_sequence
                    and vw.mapped_from_hoisted is not None
                    and vw.mapped_param is not None
                    and b.param.name == vw.mapped_param.name
                )
                is_external_domain = (
                    isinstance(b.source, DomainSource)
                    and b.source.producer_name not in internal_producers
                )
                if (
                    isinstance(b.source, HoistedInputSource)
                    or is_external_domain
                    or is_mapped_hoisted
                ):
                    _record(_eff_binding_port(v, vw, b))
        elif isinstance(v, ParallelVertex):
            for branch, bp in zip(
                v.branches,
                plan.parallel_plans.get(vid, ()),
                strict=True,
            ):
                for port in _collect_external_carry_candidates(
                    branch,
                    bp,
                    internal_producers,
                ).values():
                    _record(port)
        elif isinstance(v, LoopVertex):
            lp = plan.loop_plans.get(vid)
            if lp is not None:
                for port in _collect_external_carry_candidates(
                    v.body,
                    lp,
                    internal_producers,
                ).values():
                    if port.name not in v.initial_kwargs:
                        _record(port)
    return candidates


def resolve_vertex_output_type(
    graph: GraphSpec,
    plan: WiringPlan,
    vertex_id: str,
) -> Any:
    """Resolve the compiled output annotation of `vertex_id` within `graph`."""
    v = graph.vertices.get(vertex_id)
    if v is None:
        return inspect.Parameter.empty
    if isinstance(v, (TaskVertex, SubflowVertex)):
        return _effective_node_output(v.spec, v.try_mode)[0]
    if isinstance(v, MapVertex):
        item_out, _ = _effective_node_output(v.spec, try_mode=False)
        list_ann: Any = (
            cast("Any", list)[item_out]
            if item_out not in (inspect.Parameter.empty, Any)
            else list[Any]
        )
        return wrap_result_annotation(list_ann) if v.try_mode else list_ann
    if isinstance(v, ParallelVertex):
        vw = plan.vertex_wiring.get(vertex_id)
        if vw is not None and vw.parallel_output_type is not inspect.Parameter.empty:
            return vw.parallel_output_type
        bplans = plan.parallel_plans.get(vertex_id, ())
        return bplans[-1].output_type if bplans else Any
    lp = plan.loop_plans.get(vertex_id)
    body_out = lp.output_type if lp is not None else Any
    return wrap_result_annotation(body_out) if v.try_mode else body_out


def find_vertex_carry_port(
    graph: GraphSpec,
    plan: WiringPlan,
    target_id: str,
    exit_type: Any,
    *,
    allow_non_entry_fallback: bool = False,
) -> tuple[PortSpec | None, tuple[str, ...]]:
    """Locate the unique carry-over port on `target_id` without order sensitivity."""
    if exit_type is not inspect.Parameter.empty and _is_void_type(exit_type):
        return None, ()
    target_v = graph.vertices.get(target_id)
    if target_v is None:
        return None, ()

    if isinstance(target_v, (TaskVertex, SubflowVertex, MapVertex)):
        vw = plan.vertex_wiring.get(target_v.id)
        if vw is None:
            return None, ()
        for b in vw.bindings:
            if isinstance(b.source, PipeSource):
                eff_port = _eff_binding_port(target_v, vw, b)
                if is_type_compatible(exit_type, eff_port.annotation):
                    return eff_port, ()
                return None, ()
        compat = [
            eff
            for b in vw.bindings
            if isinstance(b.source, (DomainSource, HoistedInputSource))
            and is_type_compatible(
                exit_type,
                (eff := _eff_binding_port(target_v, vw, b)).annotation,
            )
        ]
        if compat:
            if len(compat) == 1:
                return compat[0], ()
            req = [p for p in compat if not p.has_default]
            if len(req) == 1:
                return req[0], ()
            cands = req if len(req) > 1 else compat
            return None, tuple(p.name for p in cands)
    elif isinstance(target_v, LoopVertex):
        inner_ambig = plan.loop_ambiguous_carry.get(target_v.id)
        if inner_ambig:
            return None, inner_ambig
        inner_port = plan.loop_carry_port.get(target_v.id)
        if (
            inner_port is not None
            and inner_port.name not in target_v.initial_kwargs
            and is_type_compatible(exit_type, inner_port.annotation)
        ):
            return inner_port, ()
        if _vertex_has_incompatible_pipe(graph, plan, target_id, exit_type):
            return None, ()
    else:
        ports: dict[str, PortSpec] = {}
        for branch, bp in zip(
            target_v.branches,
            plan.parallel_plans.get(target_v.id, ()),
            strict=True,
        ):
            found, ambig = find_vertex_carry_port(
                branch,
                bp,
                branch.entry_id,
                exit_type,
                allow_non_entry_fallback=allow_non_entry_fallback,
            )
            if ambig:
                return None, ambig
            if found is not None:
                ports.setdefault(found.name, found)
        if len(ports) == 1:
            return next(iter(ports.values())), ()
        if len(ports) > 1:
            return None, tuple(ports.keys())
        if _vertex_has_incompatible_pipe(graph, plan, target_id, exit_type):
            return None, ()

    if not allow_non_entry_fallback:
        return None, ()

    internal_producers = _collect_graph_producer_names(graph)
    ext_candidates = _collect_external_carry_candidates(
        graph,
        plan,
        internal_producers,
        skip_vid=target_id,
    )
    ext_compat = [
        port
        for port in ext_candidates.values()
        if is_type_compatible(exit_type, port.annotation)
    ]
    if not ext_compat:
        return None, ()
    if len(ext_compat) == 1:
        return ext_compat[0], ()
    ext_req = [port for port in ext_compat if not port.has_default]
    if len(ext_req) == 1:
        return ext_req[0], ()
    ext_cands = ext_req if len(ext_req) > 1 else ext_compat
    return None, tuple(port.name for port in ext_cands)


def _find_entry_carry_port(
    graph: GraphSpec,
    plan: WiringPlan,
    exit_type: Any,
) -> tuple[PortSpec | None, tuple[str, ...]]:
    """Locate the unique loop carry-over port without depending on parameter order."""
    return find_vertex_carry_port(
        graph,
        plan,
        graph.entry_id,
        exit_type,
        allow_non_entry_fallback=True,
    )


def _compile_subgraph(
    graph: GraphSpec,
    initial_scope: _ScopeState,
    hoist: _HoistRegistry,
    *,
    allow_entry_pipe: bool,
    loop_initial_names: frozenset[str] = frozenset(),
    is_loop_entry: bool = False,
) -> tuple[WiringPlan, _ScopeState]:
    """Compile wiring over `graph` starting from `initial_scope`."""
    vertex_wiring: dict[str, VertexWiring] = {}
    parallel_plans: dict[str, tuple[WiringPlan, ...]] = {}
    loop_plans: dict[str, WiringPlan] = {}
    loop_carry_param: dict[str, str | None] = {}
    loop_carry_port: dict[str, PortSpec | None] = {}
    loop_ambiguous_carry: dict[str, tuple[str, ...]] = {}
    map_body_plans: dict[str, WiringPlan] = {}

    eff_initial = loop_initial_names | frozenset(graph.bound_inputs)
    back_target_ids = {
        t.to_id for t in graph.transitions if isinstance(t, BackEdgeTransition)
    }

    next_edges: dict[str, list[str]] = {}
    route_edges: dict[str, RouteTransition] = {}

    for trans in graph.transitions:
        if isinstance(trans, NextTransition):
            next_edges.setdefault(trans.from_id, []).append(trans.to_id)
        elif isinstance(trans, RouteTransition):
            route_edges[trans.from_id] = trans
        elif isinstance(trans, BackEdgeTransition):
            pass

    exit_scopes: dict[str, _ScopeState] = {}
    in_degree: dict[str, int] = dict.fromkeys(graph.vertices, 0)
    for trans in graph.transitions:
        if isinstance(trans, NextTransition) and trans.to_id in in_degree:
            in_degree[trans.to_id] += 1
        elif isinstance(trans, RouteTransition):
            for tid in trans.cases.values():
                if tid in in_degree:
                    in_degree[tid] += 1
            if trans.default_id and trans.default_id in in_degree:
                in_degree[trans.default_id] += 1

    visited: set[str] = set()
    state_by_vertex: dict[str, tuple[_ScopeState, bool]] = {
        graph.entry_id: (initial_scope.clone(), allow_entry_pipe)
    }
    incoming_scopes: dict[str, list[_ScopeState]] = {}

    queue: list[str] = [graph.entry_id]
    while queue:
        vid = queue.pop(0)
        if vid in visited or vid not in graph.vertices:
            continue
        visited.add(vid)
        vertex = graph.vertices[vid]
        in_scope, can_pipe = state_by_vertex[vid]
        vid_is_loop_entry = (is_loop_entry and vid == graph.entry_id) or (
            bool(graph.bound_inputs) and vid in back_target_ids and not can_pipe
        )

        out_scope = in_scope.clone()
        if isinstance(vertex, (TaskVertex, SubflowVertex)):
            vw, consumed = _resolve_node_params(
                vertex.spec,
                out_scope,
                hoist,
                allow_pipe=can_pipe,
                loop_initial_names=eff_initial,
                is_loop_entry=vid_is_loop_entry,
            )
            vertex_wiring[vid] = vw
            eff_type, eff_domain = _effective_node_output(vertex.spec, vertex.try_mode)
            out_scope.register_output(
                _ProducerSlot(
                    producer_name=vertex.spec.name,
                    output_type=eff_type,
                    is_domain=eff_domain,
                    try_mode=vertex.try_mode or vertex.spec.try_mode,
                ),
                consumed_domain_types=consumed,
            )
        elif isinstance(vertex, MapVertex):
            vw, map_slot = _resolve_map_vertex(
                vertex,
                out_scope,
                hoist,
                allow_pipe=can_pipe,
                loop_initial_names=eff_initial,
                is_loop_entry=vid_is_loop_entry,
            )
            vertex_wiring[vid] = vw
            if vertex.body_graph is not None:
                map_body_plans[vid] = compile_wiring(vertex.body_graph)
            out_scope.register_output(map_slot)
        elif isinstance(vertex, ParallelVertex):
            b_plans: list[WiringPlan] = []
            b_exits: list[_ScopeState] = []
            for branch in vertex.branches:
                bp, be = _compile_subgraph(
                    branch,
                    in_scope.clone(),
                    hoist,
                    allow_entry_pipe=can_pipe,
                    loop_initial_names=eff_initial,
                    is_loop_entry=vid_is_loop_entry,
                )
                b_plans.append(bp)
                b_exits.append(be)
            parallel_plans[vid] = tuple(b_plans)
            out_scope, p_mode, p_type = _merge_parallel_scopes(
                in_scope, b_exits, vertex
            )
            vertex_wiring[vid] = VertexWiring(
                parallel_mode=p_mode,
                parallel_output_type=p_type,
            )
        elif isinstance(vertex, LoopVertex):
            merged_initial = eff_initial | frozenset(vertex.initial_kwargs)
            body_plan, body_exit = _compile_subgraph(
                vertex.body,
                in_scope.clone(),
                hoist,
                allow_entry_pipe=can_pipe,
                loop_initial_names=merged_initial,
                is_loop_entry=bool(vertex.initial_kwargs)
                or (bool(merged_initial) and not can_pipe),
            )
            loop_plans[vid] = body_plan
            if body_exit.last_output is None or (
                body_exit.last_output.output_type is not inspect.Parameter.empty
                and _is_void_type(body_exit.last_output.output_type)
            ):
                carry_port: PortSpec | None = None
                ambig: tuple[str, ...] = ()
            else:
                carry_port, ambig = _find_entry_carry_port(
                    vertex.body, body_plan, body_exit.last_output.output_type
                )
            loop_carry_port[vid] = carry_port
            loop_carry_param[vid] = carry_port.name if carry_port is not None else None
            loop_ambiguous_carry[vid] = ambig
            if ambig:
                vertex_wiring[vid] = VertexWiring(
                    deferred_error=WiringError(
                        f"Ambiguous loop carry-over between parameters "
                        f"{list(ambig)!r} on loop {vertex.body.name or vertex.id!r}; "
                        "bind constant parameter(s) with .bind(...) so only one "
                        "carry parameter remains"
                    )
                )
            if vertex.try_mode:
                out_scope = in_scope.clone()
                body_out = (
                    body_exit.last_output.output_type
                    if body_exit.last_output is not None
                    else inspect.Parameter.empty
                )
                wrapped = wrap_result_annotation(body_out)
                out_scope.register_output(
                    _ProducerSlot(
                        producer_name=vertex.body.name or "loop",
                        output_type=wrapped,
                        is_domain=is_domain_type(wrapped),
                        try_mode=True,
                    )
                )
            else:
                out_scope = body_exit

        exit_scopes[vid] = out_scope

        if vid in route_edges:
            rtrans = route_edges[vid]
            for b_entry in (
                *rtrans.cases.values(),
                *((rtrans.default_id,) if rtrans.default_id is not None else ()),
            ):
                if b_entry in graph.vertices:
                    incoming_scopes.setdefault(b_entry, []).append(out_scope)
                    req = max(1, in_degree.get(b_entry, 1))
                    if len(incoming_scopes[b_entry]) >= req:
                        scopes = incoming_scopes[b_entry]
                        merged_in = (
                            scopes[0].clone()
                            if len(scopes) == 1
                            else _join_branch_scopes(out_scope, scopes)
                        )
                        state_by_vertex[b_entry] = (merged_in, False)
                        queue.append(b_entry)
        else:
            for nxt in next_edges.get(vid, ()):
                incoming_scopes.setdefault(nxt, []).append(out_scope)
                if len(incoming_scopes[nxt]) >= max(1, in_degree.get(nxt, 1)):
                    scopes = incoming_scopes[nxt]
                    merged_in = (
                        scopes[0].clone()
                        if len(scopes) == 1
                        else _join_branch_scopes(scopes[0], scopes)
                    )
                    state_by_vertex[nxt] = (merged_in, True)
                    queue.append(nxt)

    final_scopes = [
        exit_scopes[oid] for oid in graph.output_vertex_ids if oid in exit_scopes
    ]
    if len(final_scopes) == 1:
        final_scope = final_scopes[0]
    elif final_scopes:
        final_scope = _join_branch_scopes(initial_scope, final_scopes)
    else:
        final_scope = initial_scope.clone()

    out_type = (
        final_scope.last_output.output_type
        if final_scope.last_output is not None
        else inspect.Parameter.empty
    )
    if graph.try_mode:
        out_type = wrap_result_annotation(out_type)
        try_scope = initial_scope.clone()
        try_scope.register_output(
            _ProducerSlot(
                producer_name=graph.name or "flow",
                output_type=out_type,
                is_domain=is_domain_type(out_type),
                try_mode=True,
            )
        )
        final_scope = try_scope
    ordered_hoisted, signature = hoist.build_signature(out_type)

    deferred_error = next(
        (vw.deferred_error for vw in vertex_wiring.values() if vw.deferred_error),
        None,
    )
    if deferred_error is None:
        deferred_error = next(
            (
                bp.deferred_error
                for bps in parallel_plans.values()
                for bp in bps
                if bp.deferred_error
            ),
            None,
        )
    if deferred_error is None:
        deferred_error = next(
            (lp.deferred_error for lp in loop_plans.values() if lp.deferred_error),
            None,
        )
    if deferred_error is None:
        deferred_error = next(
            (mp.deferred_error for mp in map_body_plans.values() if mp.deferred_error),
            None,
        )

    plan = WiringPlan(
        vertex_wiring=vertex_wiring,
        hoisted_params=ordered_hoisted,
        signature=signature,
        output_type=out_type,
        output_is_domain=is_domain_type(out_type),
        output_port=build_port_spec("return", out_type),
        parallel_plans=parallel_plans,
        loop_plans=loop_plans,
        loop_carry_param=loop_carry_param,
        loop_carry_port=loop_carry_port,
        loop_ambiguous_carry=loop_ambiguous_carry,
        map_body_plans=map_body_plans,
        deferred_error=deferred_error,
    )
    return plan, final_scope


def compile_wiring(graph: GraphSpec) -> WiringPlan:
    """Compile and validate dataflow wiring for `graph` at build time."""
    hoist = _HoistRegistry()
    plan, _ = _compile_subgraph(
        graph,
        _ScopeState(),
        hoist,
        allow_entry_pipe=False,
    )
    return plan
