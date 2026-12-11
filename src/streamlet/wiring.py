"""Build-time type-driven wiring compiler for Streamlet v2."""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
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
    ScopeVertex,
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
    "is_domain_type",
    "is_type_compatible",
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
    scope_plans: dict[str, WiringPlan] = field(default_factory=dict)
    parallel_plans: dict[str, tuple[WiringPlan, ...]] = field(default_factory=dict)
    loop_plans: dict[str, WiringPlan] = field(default_factory=dict)
    loop_carry_param: dict[str, str | None] = field(default_factory=dict)
    loop_carry_port: dict[str, PortSpec | None] = field(default_factory=dict)
    loop_ambiguous_carry: dict[str, tuple[str, ...]] = field(default_factory=dict)
    map_body_plans: dict[str, WiringPlan] = field(default_factory=dict)
    bound_names: frozenset[str] = frozenset()
    deferred_error: WiringError | None = None


@dataclass(frozen=True)
class _ProducerSlot:
    producer_name: str
    output_type: Any
    is_domain: bool
    try_mode: bool
    depth: int = 0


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
        depth: int = 0,
        bound_depth: dict[str, int] | None = None,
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
        self.depth: int = depth
        self.bound_depth: dict[str, int] = dict(bound_depth) if bound_depth else {}

    def clone(self) -> _ScopeState:
        return _ScopeState(
            domain_producers=self.domain_producers,
            partial_domain_types=self.partial_domain_types,
            named_producers=self.named_producers,
            partial_named_producers=self.partial_named_producers,
            last_output=self.last_output,
            depth=self.depth,
            bound_depth=self.bound_depth,
        )

    def is_slot_visible_for(self, param_name: str, slot: _ProducerSlot) -> bool:
        min_depth = self.bound_depth.get(param_name)
        return min_depth is None or slot.depth >= min_depth

    def register_output(
        self,
        slot: _ProducerSlot,
        *,
        consumed_domain_types: Iterable[Any] = (),
    ) -> None:
        slot = replace(slot, depth=self.depth)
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


def _effective_node_output(spec: NodeSpec) -> tuple[Any, bool]:
    base_out = (
        spec.output.subflow_output_type
        if spec.output.is_subflow
        else spec.output.annotation
    )
    eff_type = wrap_result_annotation(base_out) if spec.try_mode else base_out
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
) -> tuple[VertexWiring, set[Any]]:
    """Resolve parameters of a TaskVertex against scope."""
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
        # Level 1: explicit .bind() on Node
        if p.name in spec.bound_kwargs:
            preliminary[p.name] = BoundValueSource(spec.bound_kwargs[p.name])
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
            if scope.is_slot_visible_for(p.name, slot):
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
            if scope.is_slot_visible_for(p.name, slot):
                if not is_type_compatible(slot.output_type, p.annotation):
                    raise WiringError(
                        f"Parameter {p.name!r} on node {spec.name!r} expects "
                        f"{p.annotation!r}, but conditional producer {p.name!r} "
                        f"outputs {slot.output_type!r}",
                        node_name=spec.name,
                    )
                if not p.has_default:
                    raise WiringError(
                        f"Parameter {p.name!r} on node {spec.name!r} depends on "
                        f"conditional branch output {p.name!r} and must provide "
                        "a default",
                        node_name=spec.name,
                    )
                preliminary[p.name] = OptionalScopeSource(
                    domain_type=None,
                    producer_name=p.name,
                )
                continue

        # Level 3: unique Domain type matching (multi-producer ambiguity -> WiringError)
        if p.is_domain:
            d_key, raw_slots = _find_matching_domain_key(
                p.annotation, scope.domain_producers
            )
            slots = [s for s in raw_slots if scope.is_slot_visible_for(p.name, s)]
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

            p_key, raw_p_slots = _find_matching_domain_key(
                p.annotation, scope.partial_domain_types
            )
            p_slots = [s for s in raw_p_slots if scope.is_slot_visible_for(p.name, s)]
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
        pipe_indices = [
            i
            for i in unresolved_indices
            if scope.is_slot_visible_for(regular_params[i].name, scope.last_output)
        ]
        required_pipe = [i for i in pipe_indices if not regular_params[i].has_default]
        target_idx: int | None = None
        if len(required_pipe) == 1:
            target_idx = required_pipe[0]
        elif len(pipe_indices) == 1:
            target_idx = pipe_indices[0]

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

    # Level 5: hoist onto Flow signature
    for idx in unresolved_indices:
        p = regular_params[idx]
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
    bound_names: frozenset[str] = frozenset(),
) -> tuple[VertexWiring, _ProducerSlot, WiringPlan]:
    body_plan, _ = _compile_subgraph(
        vertex.body,
        _ScopeState(),
        _HoistRegistry(),
        allow_entry_pipe=False,
        bound_names=bound_names,
    )
    map_name = vertex.name or vertex.body.name or "map"

    if allow_pipe and scope.last_output is not None:
        has_upstream = True
        is_seq, elem_type = extract_sequence_element_type(scope.last_output.output_type)
        if not is_seq:
            raise WiringError(
                f".map() on node {map_name!r} requires an upstream Sequence/list, "
                f"got {scope.last_output.output_type!r}",
                node_name=map_name,
            )
    else:
        has_upstream = False
        elem_type = Any

    scoped_bindings: dict[str, BindingSource] = {}
    remaining: list[PortSpec] = []

    for p in body_plan.hoisted_params:
        if p.name == vertex.over:
            remaining.append(p)
            continue
        if p.name in scope.named_producers:
            slot = scope.named_producers[p.name]
            if slot is None:
                raise WiringError(
                    f"Ambiguous producer name {p.name!r} referenced by mapped "
                    f"node {map_name!r}",
                    node_name=map_name,
                )
            if scope.is_slot_visible_for(p.name, slot) and is_type_compatible(
                slot.output_type, p.annotation
            ):
                scoped_bindings[p.name] = ProducerNameSource(p.name)
                continue
        if p.name in scope.partial_named_producers:
            slot = scope.partial_named_producers[p.name]
            if (
                scope.is_slot_visible_for(p.name, slot)
                and is_type_compatible(slot.output_type, p.annotation)
                and p.has_default
            ):
                scoped_bindings[p.name] = OptionalScopeSource(
                    domain_type=None, producer_name=p.name
                )
                continue
        if p.is_domain:
            _, raw_slots = _find_matching_domain_key(
                p.annotation, scope.domain_producers
            )
            slots = [s for s in raw_slots if scope.is_slot_visible_for(p.name, s)]
            if len(slots) == 1:
                scoped_bindings[p.name] = DomainSource(
                    producer_name=slots[0].producer_name,
                    domain_type=slots[0].output_type,
                )
                continue
            p_key, raw_p_slots = _find_matching_domain_key(
                p.annotation, scope.partial_domain_types
            )
            p_slots = [s for s in raw_p_slots if scope.is_slot_visible_for(p.name, s)]
            if p_slots and p.has_default:
                scoped_bindings[p.name] = OptionalScopeSource(
                    domain_type=p_key, producer_name=None
                )
                continue
        remaining.append(p)

    mapped_param: PortSpec | None = None
    deferred_error: WiringError | None = None
    if vertex.over is not None:
        mapped_param = next((p for p in remaining if p.name == vertex.over), None)
        if mapped_param is None:
            raise WiringError(
                f".map(over={vertex.over!r}) parameter not found or already bound "
                f"on node {map_name!r}",
                node_name=map_name,
            )
        if has_upstream and not is_type_compatible(elem_type, mapped_param.annotation):
            raise WiringError(
                f".map(over={vertex.over!r}) expects {mapped_param.annotation!r}, "
                f"incompatible with upstream element type {elem_type!r}",
                node_name=map_name,
            )
    else:
        if not remaining:
            raise WiringError(
                f".map() on node {map_name!r} found no unbound parameter to map over",
                node_name=map_name,
            )
        if len(remaining) == 1:
            candidate = remaining[0]
            if has_upstream and not is_type_compatible(elem_type, candidate.annotation):
                raise WiringError(
                    f".map() parameter {candidate.name!r} "
                    f"({candidate.annotation!r}) on node {map_name!r} is "
                    f"incompatible with upstream element type {elem_type!r}",
                    node_name=map_name,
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
                        f".map() on node {map_name!r} has multiple compatible "
                        "parameters; specify `over='param_name'`",
                        node_name=map_name,
                    )
                    if has_upstream:
                        raise err
                    deferred_error = err
                    mapped_param = req_compat[0] if req_compat else compat[0]
            else:
                raise WiringError(
                    f".map() on node {map_name!r} has no parameter compatible with "
                    f"element type {elem_type!r}",
                    node_name=map_name,
                )

    mapped_from_hoisted: str | None = None
    bindings: list[ParamBinding] = []
    for p in body_plan.hoisted_params:
        if p.name == mapped_param.name:
            if not has_upstream:
                seq_ann: Any = (
                    cast("Any", Sequence)[p.annotation]
                    if p.annotation not in (inspect.Parameter.empty, Any)
                    else Sequence[Any]
                )
                hoist.add(build_port_spec(p.name, seq_ann))
                mapped_from_hoisted = p.name
            bindings.append(ParamBinding(param=p, source=PipeSource()))
        elif p.name in scoped_bindings:
            bindings.append(ParamBinding(param=p, source=scoped_bindings[p.name]))
        else:
            bindings.append(ParamBinding(param=p, source=hoist.add(p)))

    item_out = body_plan.output_type
    list_ann: Any = (
        cast("Any", list)[item_out]
        if item_out not in (inspect.Parameter.empty, Any)
        else list[Any]
    )
    out_slot = _ProducerSlot(
        producer_name=map_name,
        output_type=list_ann,
        is_domain=is_domain_type(list_ann),
        try_mode=False,
    )
    return (
        VertexWiring(
            bindings=tuple(bindings),
            mapped_param=mapped_param,
            mapped_from_hoisted=mapped_from_hoisted,
            deferred_error=deferred_error,
        ),
        out_slot,
        body_plan,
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
                        depth=max(
                            s.depth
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
                depth=max(o.depth for o in concrete),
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
                depth=max(o.depth for o in concrete),
            )
    else:
        joined.last_output = None

    return joined


def _merge_parallel_scopes(
    pre_scope: _ScopeState,
    branch_scopes: list[_ScopeState],
) -> tuple[_ScopeState, Literal["homogeneous", "heterogeneous"], Any]:
    """Merge parallel branch outputs into scope and detect homogeneous list[T]."""
    merged = pre_scope.clone()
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
            if name in pre_named_keys and slot == pre_scope.named_producers.get(name):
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
            merged.last_output = _ProducerSlot(
                producer_name="parallel",
                output_type=agg_type,
                is_domain=is_domain_type(agg_type),
                try_mode=False,
                depth=pre_scope.depth,
            )
            return merged, "homogeneous", agg_type

    merged.last_output = None
    tail_type = (
        branch_outs[-1].output_type
        if (branch_outs and branch_outs[-1] is not None)
        else inspect.Parameter.empty
    )
    return merged, "heterogeneous", tail_type


def _eff_binding_port(v: Vertex, vw: VertexWiring, b: ParamBinding) -> PortSpec:
    if (
        isinstance(v, MapVertex)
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


def find_vertex_carry_port(
    graph: GraphSpec,
    plan: WiringPlan,
    target_id: str,
    exit_type: Any,
    *,
    bound_names: frozenset[str] = frozenset(),
) -> tuple[PortSpec | None, tuple[str, ...]]:
    """Locate the unique entry carry-over port on `target_id` without order bias."""
    if exit_type is not inspect.Parameter.empty and _is_void_type(exit_type):
        return None, ()
    target_v = graph.vertices.get(target_id)
    if target_v is None:
        return None, ()

    if isinstance(target_v, (TaskVertex, MapVertex)):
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
        if len(compat) > 1 and bound_names:
            unbound = [p for p in compat if p.name not in bound_names]
            if unbound:
                compat = unbound
        if not compat:
            return None, ()
        if len(compat) == 1:
            return compat[0], ()
        req = [p for p in compat if not p.has_default]
        if len(req) == 1:
            return req[0], ()
        cands = req if len(req) > 1 else compat
        return None, tuple(p.name for p in cands)

    if isinstance(target_v, ScopeVertex):
        scope_plan = plan.scope_plans.get(target_v.id)
        if scope_plan is None:
            return None, ()
        found, ambig = find_vertex_carry_port(
            target_v.body,
            scope_plan,
            target_v.body.entry_id,
            exit_type,
            bound_names=scope_plan.bound_names,
        )
        if ambig:
            rem = tuple(a for a in ambig if a not in target_v.bound_inputs)
            return (None, ()) if not rem else (None, ambig)
        if found is not None and found.name in target_v.bound_inputs:
            return None, ()
        return found, ()

    if isinstance(target_v, LoopVertex):
        inner_ambig = plan.loop_ambiguous_carry.get(target_v.id)
        if inner_ambig:
            return None, inner_ambig
        inner_port = plan.loop_carry_port.get(target_v.id)
        if inner_port is not None and is_type_compatible(
            exit_type, inner_port.annotation
        ):
            return inner_port, ()
        return None, ()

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
            bound_names=bound_names,
        )
        if ambig:
            return None, ambig
        if found is not None:
            ports.setdefault(found.name, found)
    if len(ports) > 1 and bound_names:
        unbound_ports = {k: v for k, v in ports.items() if k not in bound_names}
        if unbound_ports:
            ports = unbound_ports
    if len(ports) == 1:
        return next(iter(ports.values())), ()
    if len(ports) > 1:
        return None, tuple(ports.keys())
    return None, ()


def _compile_subgraph(
    graph: GraphSpec,
    initial_scope: _ScopeState,
    hoist: _HoistRegistry,
    *,
    allow_entry_pipe: bool,
    bound_names: frozenset[str] = frozenset(),
) -> tuple[WiringPlan, _ScopeState]:
    """Compile wiring over `graph` starting from `initial_scope`."""
    vertex_wiring: dict[str, VertexWiring] = {}
    scope_plans: dict[str, WiringPlan] = {}
    parallel_plans: dict[str, tuple[WiringPlan, ...]] = {}
    loop_plans: dict[str, WiringPlan] = {}
    loop_carry_param: dict[str, str | None] = {}
    loop_carry_port: dict[str, PortSpec | None] = {}
    loop_ambiguous_carry: dict[str, tuple[str, ...]] = {}
    map_body_plans: dict[str, WiringPlan] = {}

    next_edges: dict[str, list[str]] = {}
    route_edges: dict[str, RouteTransition] = {}
    for trans in graph.transitions:
        if isinstance(trans, NextTransition):
            next_edges.setdefault(trans.from_id, []).append(trans.to_id)
        elif isinstance(trans, RouteTransition):
            route_edges[trans.from_id] = trans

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

        out_scope = in_scope.clone()
        if isinstance(vertex, TaskVertex):
            vw, consumed = _resolve_node_params(
                vertex.spec,
                out_scope,
                hoist,
                allow_pipe=can_pipe,
            )
            vertex_wiring[vid] = vw
            eff_type, eff_domain = _effective_node_output(vertex.spec)
            out_scope.register_output(
                _ProducerSlot(
                    producer_name=vertex.spec.name,
                    output_type=eff_type,
                    is_domain=eff_domain,
                    try_mode=vertex.spec.try_mode,
                ),
                consumed_domain_types=consumed,
            )
        elif isinstance(vertex, ScopeVertex):
            inner_hoist = _HoistRegistry()
            inner_bound = (
                frozenset(vertex.bound_inputs) if vertex.bound_inputs else bound_names
            )
            body_in = in_scope.clone()
            if vertex.bound_inputs:
                body_in.depth += 1
                for k in vertex.bound_inputs:
                    body_in.bound_depth[k] = body_in.depth
            body_plan, body_exit = _compile_subgraph(
                vertex.body,
                body_in,
                inner_hoist,
                allow_entry_pipe=can_pipe,
                bound_names=inner_bound,
            )
            scope_plans[vid] = body_plan
            for hp in body_plan.hoisted_params:
                if hp.name not in vertex.bound_inputs:
                    hoist.add(hp)
            if vertex.try_mode:
                out_scope = in_scope.clone()
                wrapped = wrap_result_annotation(body_plan.output_type)
                out_scope.register_output(
                    _ProducerSlot(
                        producer_name=vertex.name or vertex.body.name or "flow",
                        output_type=wrapped,
                        is_domain=is_domain_type(wrapped),
                        try_mode=True,
                    )
                )
            else:
                out_scope = body_exit
                out_scope.depth = in_scope.depth
                out_scope.bound_depth = dict(in_scope.bound_depth)
        elif isinstance(vertex, MapVertex):
            vw, map_slot, body_plan = _resolve_map_vertex(
                vertex,
                out_scope,
                hoist,
                allow_pipe=can_pipe,
                bound_names=bound_names,
            )
            vertex_wiring[vid] = vw
            map_body_plans[vid] = body_plan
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
                    bound_names=bound_names,
                )
                b_plans.append(bp)
                b_exits.append(be)
            parallel_plans[vid] = tuple(b_plans)
            out_scope, p_mode, p_type = _merge_parallel_scopes(in_scope, b_exits)
            vertex_wiring[vid] = VertexWiring(
                parallel_mode=p_mode,
                parallel_output_type=p_type,
            )
        elif isinstance(vertex, LoopVertex):
            body_plan, body_exit = _compile_subgraph(
                vertex.body,
                in_scope.clone(),
                hoist,
                allow_entry_pipe=can_pipe,
                bound_names=bound_names,
            )
            loop_plans[vid] = body_plan
            if body_exit.last_output is None or (
                body_exit.last_output.output_type is not inspect.Parameter.empty
                and _is_void_type(body_exit.last_output.output_type)
            ):
                carry_port: PortSpec | None = None
                ambig: tuple[str, ...] = ()
            else:
                carry_port, ambig = find_vertex_carry_port(
                    vertex.body,
                    body_plan,
                    vertex.body.entry_id,
                    body_exit.last_output.output_type,
                    bound_names=bound_names,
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

    if final_scope.last_output is not None:
        out_type = final_scope.last_output.output_type
    elif len(graph.output_vertex_ids) == 1:
        last_vw = vertex_wiring.get(graph.output_vertex_ids[0])
        out_type = (
            last_vw.parallel_output_type
            if last_vw is not None and last_vw.parallel_mode == "heterogeneous"
            else inspect.Parameter.empty
        )
    else:
        out_type = inspect.Parameter.empty
    ordered_hoisted, signature = hoist.build_signature(out_type)

    subplans: tuple[WiringPlan, ...] = (
        *scope_plans.values(),
        *(bp for bps in parallel_plans.values() for bp in bps),
        *loop_plans.values(),
        *map_body_plans.values(),
    )
    deferred_error = next(
        (vw.deferred_error for vw in vertex_wiring.values() if vw.deferred_error),
        None,
    )
    if deferred_error is None:
        deferred_error = next(
            (sp.deferred_error for sp in subplans if sp.deferred_error),
            None,
        )

    plan = WiringPlan(
        vertex_wiring=vertex_wiring,
        hoisted_params=ordered_hoisted,
        signature=signature,
        output_type=out_type,
        output_is_domain=is_domain_type(out_type),
        output_port=build_port_spec("return", out_type),
        scope_plans=scope_plans,
        parallel_plans=parallel_plans,
        loop_plans=loop_plans,
        loop_carry_param=loop_carry_param,
        loop_carry_port=loop_carry_port,
        loop_ambiguous_carry=loop_ambiguous_carry,
        map_body_plans=map_body_plans,
        bound_names=bound_names,
        deferred_error=deferred_error,
    )
    if plan.deferred_error is None:
        for trans in graph.transitions:
            if not isinstance(trans, BackEdgeTransition):
                continue
            src_scope = exit_scopes.get(trans.from_id)
            src_out = (
                src_scope.last_output.output_type
                if src_scope is not None and src_scope.last_output is not None
                else inspect.Parameter.empty
            )
            _, ambig = find_vertex_carry_port(
                graph,
                plan,
                trans.to_id,
                src_out,
                bound_names=bound_names,
            )
            if ambig:
                plan = replace(
                    plan,
                    deferred_error=WiringError(
                        f"Ambiguous back-edge carry-over between parameters "
                        f"{list(ambig)!r} on vertex {trans.to_id!r}; bind constant "
                        "parameter(s) first"
                    ),
                )
                break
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
