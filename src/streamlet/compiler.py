"""Layer 5: Static flow compiler validating wiring, .output refs, and pipe modes."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Final, Literal, NoReturn, TypeAlias

from streamlet import _helpers, _node_path, nodes
from streamlet._helpers import EMPTY_MAPPING
from streamlet._node_path import to_static_path as to_static_path
from streamlet.exceptions import FlowDefinitionError
from streamlet.nodes import AnyNode, Flow
from streamlet.spec import NodePath, NodeSpec

# --- Public Compilation Artifacts & Entry Points ---


class PipeMode(str, Enum):
    """Static wiring mode resolved for each non-entry leaf invocation."""

    NONE = "none"
    SINGLE = "single"
    UNPACK_PARALLEL = "unpack_parallel"
    DISCARD = "discard"


@dataclass(frozen=True, slots=True)
class ResolvedRef:
    """Process-independent location for an ``OutputRef``."""

    target_static_path: NodePath
    scope_depth: int
    relative_path: NodePath


@dataclass(frozen=True, slots=True)
class CompiledFlow:
    """Frozen, serializable compilation artifact consumed by runners.

    ``resolved_refs`` maps each bound argument path to its :class:`ResolvedRef`.
    """

    root: AnyNode
    structure_hash: str
    node_specs: Mapping[str, NodeSpec]
    pipe_modes: Mapping[NodePath, PipeMode]
    loop_repeat_modes: Mapping[tuple[NodePath, NodePath], PipeMode]
    resolved_refs: Mapping[NodePath, ResolvedRef]
    saved_output_paths: frozenset[NodePath]
    extension_kinds: frozenset[str]

    @property
    def tags(self) -> frozenset[str]:
        """Union of all capability tags declared across compiled node specs."""
        return frozenset(tag for spec in self.node_specs.values() for tag in spec.tags)


@dataclass(frozen=True, slots=True)
class _CachedPlan:
    """Compiled flow plan detached from ``root`` for zero-leak weak caching."""

    structure_hash: str
    node_specs: Mapping[str, NodeSpec]
    pipe_modes: Mapping[NodePath, PipeMode]
    loop_repeat_modes: Mapping[tuple[NodePath, NodePath], PipeMode]
    resolved_refs: Mapping[NodePath, ResolvedRef]
    saved_output_paths: frozenset[NodePath]
    extension_kinds: frozenset[str]

    def materialize(self, root: AnyNode) -> CompiledFlow:
        return CompiledFlow(
            root=root,
            structure_hash=self.structure_hash,
            node_specs=self.node_specs,
            pipe_modes=self.pipe_modes,
            loop_repeat_modes=self.loop_repeat_modes,
            resolved_refs=self.resolved_refs,
            saved_output_paths=self.saved_output_paths,
            extension_kinds=self.extension_kinds,
        )


def compile_flow(flow: Flow[Any]) -> CompiledFlow:
    """Statically validate and compile ``flow`` into a frozen :class:`CompiledFlow`."""
    root = nodes._as_node(flow)
    return _compile_plan(root).materialize(root)


def _compile_plan(root: AnyNode) -> _CachedPlan:
    node_ids = frozenset(id(item) for item in nodes.walk_nodes(root))
    state = _CompileState(node_ids=node_ids)
    root_ctx = _CompileContext(
        static_path=(),
        relative_path=(),
        scope_depth=0,
        is_entry=True,
        pipe=_PIPE_EMPTY,
        pending_bind=_NO_BIND,
        visible_outputs={},
        in_catch_fallback=False,
    )
    _compile_any_node(root, root_ctx, state)
    saved_output_paths = frozenset(
        ref.target_static_path for ref in state.resolved_refs.values()
    )
    return _CachedPlan(
        structure_hash=nodes.structure_hash(root),
        node_specs=_helpers.freeze_mapping(state.node_specs),
        pipe_modes=_helpers.freeze_mapping(state.pipe_modes),
        loop_repeat_modes=_helpers.freeze_mapping(state.loop_repeat_modes),
        resolved_refs=_helpers.freeze_mapping(state.resolved_refs),
        saved_output_paths=saved_output_paths,
        extension_kinds=frozenset(state.extension_kinds),
    )


# --- Internal Compiler State & Value Objects ---


@dataclass(frozen=True, slots=True)
class _PipeShape:
    kind: Literal["empty", "single", "parallel"]
    branch_count: int = 0
    maybe_empty: bool = False


_PIPE_EMPTY: Final[_PipeShape] = _PipeShape(kind="empty", branch_count=0)
_PIPE_SINGLE: Final[_PipeShape] = _PipeShape(kind="single", branch_count=1)
_PIPE_MAYBE_SINGLE: Final[_PipeShape] = _PipeShape(
    kind="single", branch_count=1, maybe_empty=True
)


@dataclass(frozen=True, slots=True)
class _PendingBind:
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = EMPTY_MAPPING

    @property
    def is_empty(self) -> bool:
        return not self.args and not self.kwargs


_NO_BIND: Final[_PendingBind] = _PendingBind()


@dataclass(frozen=True, slots=True)
class _ParamArity:
    min_positional: int
    max_positional: int | None
    only_star_args: bool = False

    def accepts(self, arg_count: int) -> bool:
        return arg_count >= self.min_positional and (
            self.max_positional is None or arg_count <= self.max_positional
        )


@dataclass(frozen=True, slots=True)
class _UnboundParams:
    unbound: tuple[inspect.Parameter, ...]
    blocked_required: tuple[inspect.Parameter, ...]
    missing_kwonly: tuple[inspect.Parameter, ...]
    blocked: bool


class _DuplicateOutputTarget:
    __slots__ = ()


_DUPLICATE_TARGET: Final[_DuplicateOutputTarget] = _DuplicateOutputTarget()
_OutputScopeEntry: TypeAlias = ResolvedRef | _DuplicateOutputTarget


@dataclass(frozen=True, slots=True)
class _CompileContext:
    static_path: NodePath
    relative_path: NodePath
    scope_depth: int
    is_entry: bool
    pipe: _PipeShape
    pending_bind: _PendingBind
    visible_outputs: Mapping[int, _OutputScopeEntry]
    in_catch_fallback: bool
    allow_ignoring_entry_args: bool = False
    bind_depth: int = 0

    def enter(self, *segments: str, **updates: Any) -> _CompileContext:
        return replace(
            self,
            static_path=(*self.static_path, *segments),
            relative_path=(*self.relative_path, *segments),
            bind_depth=0,
            **updates,
        )


@dataclass(slots=True)
class _CompileState:
    node_ids: frozenset[int]
    node_specs: dict[str, NodeSpec] = field(default_factory=dict)
    pipe_modes: dict[NodePath, PipeMode] = field(default_factory=dict)
    loop_repeat_modes: dict[tuple[NodePath, NodePath], PipeMode] = field(
        default_factory=dict
    )
    resolved_refs: dict[NodePath, ResolvedRef] = field(default_factory=dict)
    extension_kinds: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _CompileResult:
    output: _PipeShape
    exported: Mapping[int, _OutputScopeEntry]


@dataclass(frozen=True, slots=True)
class _LoopRepeatSpec:
    pipe: _PipeShape
    loop_path: NodePath
    out_modes: dict[tuple[NodePath, NodePath], PipeMode]


# --- Exhaustive Node Compilers ---


def _assert_never(value: NoReturn) -> NoReturn:
    raise FlowDefinitionError(f"Unsupported workflow node: {type(value).__name__!r}")


def _compile_any_node(
    node: AnyNode, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    match node:
        case nodes.Node():
            return _compile_leaf(node, ctx, state)
        case nodes.Bound():
            return _compile_bound(node, ctx, state)
        case nodes.Sequence():
            return _compile_sequence(node, ctx, state)
        case nodes.Parallel():
            return _compile_parallel(node, ctx, state)
        case nodes.Each():
            return _compile_each(node, ctx, state)
        case nodes.Route():
            return _compile_route(node, ctx, state)
        case nodes.Catch():
            return _compile_catch(node, ctx, state)
        case nodes.Safe():
            return _compile_safe(node, ctx, state)
        case nodes.Loop():
            return _compile_loop(node, ctx, state)
        case nodes.Alias():
            return _compile_alias(node, ctx, state)
        case nodes.Extension():
            return _compile_extension(node, ctx, state)
        case _ as unreachable:
            _assert_never(unreachable)


def _compile_leaf(
    node: nodes.Node[Any, Any], ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    spec = node.spec
    segment = _node_path.node_segment(spec.name)
    leaf_static = (*ctx.static_path, segment)
    leaf_relative = (*ctx.relative_path, segment)
    signature = _helpers.inspect_signature(spec.fn, node_name=spec.name)
    if ctx.is_entry:
        _validate_partial_bind(signature, spec, ctx.pending_bind)
        mode = (
            PipeMode.DISCARD
            if ctx.allow_ignoring_entry_args
            and _all_params_bound(signature, ctx.pending_bind)
            else PipeMode.NONE
        )
    else:
        arity = _compute_remaining_args(signature, spec, ctx.pending_bind)
        mode = _select_pipe_mode(spec, ctx.pipe, arity)
    _register_spec(spec, state)
    state.pipe_modes[leaf_static] = mode
    output_shape = _PIPE_EMPTY if spec.discard_output else _PIPE_SINGLE
    target = ResolvedRef(
        target_static_path=leaf_static,
        scope_depth=ctx.scope_depth,
        relative_path=leaf_relative,
    )
    return _export_output_target(node, output_shape, target)


def _compile_bound(
    node: nodes.Bound[Any], ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    for index, arg in enumerate(node.args):
        _check_bound_value(
            arg,
            _node_path.bound_arg_path(ctx.static_path, ctx.bind_depth, index),
            ctx,
            state,
        )
    for key, value in node.kwargs.items():
        _check_bound_value(
            value,
            _node_path.bound_kwarg_path(ctx.static_path, ctx.bind_depth, key),
            ctx,
            state,
        )
    inner_ctx = replace(
        ctx,
        pending_bind=_merge_bind(ctx.pending_bind, node),
        bind_depth=ctx.bind_depth + 1,
    )
    result = _compile_any_node(nodes._as_node(node.target), inner_ctx, state)
    target = ResolvedRef(
        target_static_path=ctx.static_path,
        scope_depth=ctx.scope_depth,
        relative_path=ctx.relative_path,
    )
    return _export_output_target(node, result.output, target, result.exported)


def _compile_sequence(
    node: nodes.Sequence[Any], ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    visible_outputs: dict[int, _OutputScopeEntry] = dict(ctx.visible_outputs)
    exported: dict[int, _OutputScopeEntry] = {}
    pipe = ctx.pipe
    for index, child in enumerate(node.nodes):
        child_ctx = ctx.enter(
            _node_path.sequence_segment(index),
            is_entry=ctx.is_entry if index == 0 else False,
            pipe=pipe,
            pending_bind=ctx.pending_bind if index == 0 else _NO_BIND,
            visible_outputs=visible_outputs,
        )
        result = _compile_any_node(nodes._as_node(child), child_ctx, state)
        _merge_visible_outputs(visible_outputs, result.exported)
        _merge_visible_outputs(exported, result.exported)
        pipe = result.output
    return _CompileResult(output=pipe, exported=exported)


def _compile_parallel(
    node: nodes.Parallel[Any], ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    exported: dict[int, _OutputScopeEntry] = {}
    for index, branch in enumerate(node.branches):
        branch_result = _compile_any_node(
            nodes._as_node(branch),
            ctx.enter(
                _node_path.parallel_segment(index), allow_ignoring_entry_args=True
            ),
            state,
        )
        _merge_visible_outputs(exported, branch_result.exported)
    return _CompileResult(
        output=_PipeShape(kind="parallel", branch_count=len(node.branches)),
        exported=exported,
    )


def _compile_each(
    node: nodes.Each[Any], ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _require_no_bind(node, ctx.pending_bind)
    if not ctx.is_entry:
        _require_non_empty_pipe(ctx.pipe, "each()", "an iterable input")
    body_ctx = _CompileContext(
        static_path=(*ctx.static_path, _node_path.PATH_EACH_WILDCARD),
        relative_path=(),
        scope_depth=ctx.scope_depth + 1,
        is_entry=False,
        pipe=_PIPE_SINGLE,
        pending_bind=_NO_BIND,
        visible_outputs=ctx.visible_outputs,
        in_catch_fallback=ctx.in_catch_fallback,
    )
    _compile_any_node(nodes._as_node(node.body), body_ctx, state)
    return _CompileResult(output=_PIPE_SINGLE, exported={})


def _compile_route(
    node: nodes.Route[Any], ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _require_no_bind(node, ctx.pending_bind)
    if not ctx.is_entry:
        _require_non_empty_pipe(ctx.pipe, "route()", "a route key")
    branch_base = replace(
        ctx,
        is_entry=False,
        pipe=_PIPE_EMPTY,
        pending_bind=_NO_BIND,
        bind_depth=0,
    )
    outputs = [
        _compile_any_node(
            nodes._as_node(branch),
            branch_base.enter(_node_path.route_branch_segment(index)),
            state,
        ).output
        for index, (_, branch) in enumerate(node.branches)
    ]
    if node.default is not None:
        default_res = _compile_any_node(
            nodes._as_node(node.default),
            branch_base.enter(_node_path.PATH_ROUTE_DEFAULT),
            state,
        )
        outputs.append(default_res.output)
    return _CompileResult(output=_merge_outputs(outputs), exported={})


def _compile_catch(
    node: nodes.Catch[Any], ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _require_no_bind(node, ctx.pending_bind)
    primary_res = _compile_any_node(
        nodes._as_node(node.primary), ctx.enter(_node_path.PATH_CATCH_TRY), state
    )
    outputs = [primary_res.output]
    fallback_ctx = replace(
        ctx,
        pending_bind=_NO_BIND,
        in_catch_fallback=True,
        allow_ignoring_entry_args=True,
        bind_depth=0,
    )
    for index, (_, handler) in enumerate(node.handlers):
        handler_res = _compile_any_node(
            nodes._as_node(handler),
            fallback_ctx.enter(_node_path.catch_handler_segment(index)),
            state,
        )
        outputs.append(handler_res.output)
    if node.default is not None:
        default_res = _compile_any_node(
            nodes._as_node(node.default),
            fallback_ctx.enter(_node_path.PATH_CATCH_DEFAULT),
            state,
        )
        outputs.append(default_res.output)
    return _CompileResult(output=_merge_outputs(outputs), exported={})


def _compile_safe(
    node: nodes.Safe[Any], ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _compile_any_node(
        nodes._as_node(node.target), ctx.enter(_node_path.PATH_SAFE), state
    )
    return _CompileResult(output=_PIPE_SINGLE, exported={})


def _compile_loop(
    node: nodes.Loop[Any], ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    loop_body_path = (*ctx.static_path, _node_path.PATH_LOOP_WILDCARD)
    iter0_ctx = replace(
        ctx,
        static_path=loop_body_path,
        relative_path=(),
        scope_depth=ctx.scope_depth + 1,
        bind_depth=0,
    )
    body_node = nodes._as_node(node.body)
    iter0_result = _compile_any_node(body_node, iter0_ctx, state)
    if node.max_steps > 1:
        repeat = _LoopRepeatSpec(
            pipe=iter0_result.output,
            loop_path=ctx.static_path,
            out_modes=state.loop_repeat_modes,
        )
        _check_loop_entry_frontier(body_node, loop_body_path, _NO_BIND, repeat)
    return _CompileResult(output=iter0_result.output, exported={})


def _compile_alias(
    node: nodes.Alias[Any], ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    segment = _node_path.alias_segment(node.alias)
    result = _compile_any_node(nodes._as_node(node.target), ctx.enter(segment), state)
    target = ResolvedRef(
        target_static_path=(*ctx.static_path, segment),
        scope_depth=ctx.scope_depth,
        relative_path=(*ctx.relative_path, segment),
    )
    return _export_output_target(node, result.output, target)


def _compile_extension(
    node: nodes.Extension, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _require_no_bind(node, ctx.pending_bind)
    segment = _node_path.extension_segment(node.kind, node.name)
    state.extension_kinds.add(node.kind)
    child_overrides: dict[str, Any] = {"pending_bind": _NO_BIND}
    if node.child_pipe != "inherit":
        child_overrides["is_entry"] = False
        child_overrides["pipe"] = (
            _PIPE_SINGLE if node.child_pipe == "single" else _PIPE_EMPTY
        )
    for index, child in enumerate(node.children):
        child_ctx = replace(
            ctx,
            static_path=(
                *ctx.static_path,
                segment,
                _node_path.extension_child_segment(index),
            ),
            relative_path=(),
            scope_depth=ctx.scope_depth + 1,
            bind_depth=0,
            **child_overrides,
        )
        _compile_any_node(nodes._as_node(child), child_ctx, state)
    output_shape = _PIPE_EMPTY if node.pipe_out == "empty" else _PIPE_SINGLE
    target = ResolvedRef(
        target_static_path=(*ctx.static_path, segment),
        scope_depth=ctx.scope_depth,
        relative_path=(*ctx.relative_path, segment),
    )
    return _export_output_target(node, output_shape, target)


# --- Bottom Helpers: Parameter-Count Checking & Loop Frontier Recheck ---


_POSITIONAL_KINDS: Final[tuple[object, ...]] = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


def _validate_partial_bind(
    signature: inspect.Signature, spec: NodeSpec, bind: _PendingBind
) -> None:
    try:
        _helpers.bind_signature(signature, bind.args, bind.kwargs, partial=True)
    except TypeError as exc:
        raise FlowDefinitionError(
            f"Invalid arguments for node {spec.name!r}: {exc}", node_name=spec.name
        ) from exc


def _inspect_unbound_params(
    params: list[inspect.Parameter], bind: _PendingBind
) -> _UnboundParams:
    positional = [param for param in params if param.kind in _POSITIONAL_KINDS]
    unbound_params: list[inspect.Parameter] = []
    blocked_required: list[inspect.Parameter] = []
    blocked = False
    for param in positional[len(bind.args) :]:
        if (
            param.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
            and param.name in bind.kwargs
        ):
            blocked = True
        elif blocked:
            if param.default is inspect.Parameter.empty:
                blocked_required.append(param)
        else:
            unbound_params.append(param)
    missing_kwonly = [
        param
        for param in params
        if param.kind is inspect.Parameter.KEYWORD_ONLY
        and param.default is inspect.Parameter.empty
        and param.name not in bind.kwargs
    ]
    return _UnboundParams(
        unbound=tuple(unbound_params),
        blocked_required=tuple(blocked_required),
        missing_kwonly=tuple(missing_kwonly),
        blocked=blocked,
    )


def _all_params_bound(signature: inspect.Signature, bind: _PendingBind) -> bool:
    params = list(signature.parameters.values())
    if any(
        param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for param in params
    ):
        return False
    inspected = _inspect_unbound_params(params, bind)
    return (
        not inspected.unbound
        and not inspected.blocked_required
        and not inspected.missing_kwonly
    )


def _compute_remaining_args(
    signature: inspect.Signature, spec: NodeSpec, bind: _PendingBind
) -> _ParamArity:
    _validate_partial_bind(signature, spec, bind)
    params = list(signature.parameters.values())
    inspected = _inspect_unbound_params(params, bind)
    if inspected.missing_kwonly:
        raise FlowDefinitionError(
            f"Node {spec.name!r} is missing required keyword-only argument "
            f"{inspected.missing_kwonly[0].name!r}",
            node_name=spec.name,
        )
    if inspected.blocked_required:
        param_name = inspected.blocked_required[0].name
        raise FlowDefinitionError(
            f"Node {spec.name!r} cannot receive upstream input for {param_name!r} "
            "because an earlier parameter was pre-filled by keyword; pass earlier "
            f"arguments positionally or pass {param_name}=... explicitly",
            node_name=spec.name,
        )
    has_varargs = any(
        param.kind is inspect.Parameter.VAR_POSITIONAL for param in params
    )
    min_positional = sum(
        1 for param in inspected.unbound if param.default is inspect.Parameter.empty
    )
    max_positional = (
        None if (has_varargs and not inspected.blocked) else len(inspected.unbound)
    )
    only_star_args = has_varargs and not inspected.blocked and not inspected.unbound
    return _ParamArity(
        min_positional=min_positional,
        max_positional=max_positional,
        only_star_args=only_star_args,
    )


def _select_pipe_mode(spec: NodeSpec, pipe: _PipeShape, arity: _ParamArity) -> PipeMode:
    if pipe.kind == "empty":
        if arity.min_positional > 0:
            raise FlowDefinitionError(
                f"Node {spec.name!r} requires {arity.min_positional} arg(s), but "
                "has no upstream output; pass data via alias() + .output or "
                "pre-fill with node(k=v)",
                node_name=spec.name,
            )
        return PipeMode.NONE
    if pipe.maybe_empty:
        if arity.min_positional > 0:
            raise FlowDefinitionError(
                f"Node {spec.name!r} requires {arity.min_positional} arg(s), but "
                "an upstream branch may produce no output; pass data via "
                "alias() + .output or pre-fill with node(k=v)",
                node_name=spec.name,
            )
        return PipeMode.DISCARD if arity.max_positional == 0 else PipeMode.SINGLE
    if arity.max_positional == 0:
        return PipeMode.DISCARD
    if pipe.kind == "parallel":
        if arity.min_positional == pipe.branch_count or arity.only_star_args:
            return PipeMode.UNPACK_PARALLEL
        if arity.accepts(1):
            return PipeMode.SINGLE
        raise FlowDefinitionError(
            f"Node {spec.name!r} cannot accept parallel({pipe.branch_count}): "
            f"requires {arity.min_positional} positional arg(s) "
            f"(expected {pipe.branch_count} to unpack, or 1 to receive the tuple)",
            node_name=spec.name,
        )
    if arity.accepts(1):
        return PipeMode.SINGLE
    raise FlowDefinitionError(
        f"Node {spec.name!r} requires {arity.min_positional} positional arg(s), "
        "but upstream produces a single value; pass extra arguments via "
        "alias() + .output or pre-fill with node(k=v)",
        node_name=spec.name,
    )


def _merge_outputs(outputs: list[_PipeShape]) -> _PipeShape:
    if not outputs or all(shape.kind == "empty" for shape in outputs):
        return _PIPE_EMPTY
    has_empty = any(shape.kind == "empty" or shape.maybe_empty for shape in outputs)
    if (
        not has_empty
        and all(shape.kind == "parallel" for shape in outputs)
        and len({shape.branch_count for shape in outputs}) == 1
    ):
        return outputs[0]
    return _PIPE_MAYBE_SINGLE if has_empty else _PIPE_SINGLE


def _merge_visible_outputs(
    target: dict[int, _OutputScopeEntry], incoming: Mapping[int, _OutputScopeEntry]
) -> None:
    for key, entry in incoming.items():
        target[key] = _DUPLICATE_TARGET if key in target else entry


def _describe_output_target(target: Flow[Any]) -> str:
    if isinstance(target, nodes.Node):
        return f"node {target.spec.name!r}"
    if isinstance(target, nodes.Alias):
        return f"alias {target.alias!r}"
    if isinstance(target, nodes.Extension):
        return f"extension {target.kind}:{target.name!r}"
    if isinstance(target, nodes.Bound):
        return f"bound {_describe_output_target(target.target)}"
    return type(target).__name__


def _check_bound_value(
    value: Any, site: NodePath, ctx: _CompileContext, state: _CompileState
) -> None:
    if value is nodes.CAUGHT_ERROR:
        if not ctx.in_catch_fallback:
            raise FlowDefinitionError(
                "CAUGHT_ERROR is only valid inside an error fallback handler "
                "(primary | fallback)"
            )
        return
    if not isinstance(value, nodes.OutputRef):
        return
    target_id = id(value.target)
    target_label = _describe_output_target(value.target)
    site_path = _node_path.format_node_path(site)
    if target_id not in state.node_ids:
        raise FlowDefinitionError(
            f"Cannot reference .output of {target_label} at {site_path!r}: "
            "node is outside this workflow"
        )
    target_entry = ctx.visible_outputs.get(target_id)
    if target_entry is None:
        raise FlowDefinitionError(
            f"Cannot reference .output of {target_label} at {site_path!r}: "
            "node has not run yet or belongs to a different branch"
        )
    if isinstance(target_entry, _DuplicateOutputTarget):
        raise FlowDefinitionError(
            f"Ambiguous .output for {target_label} at {site_path!r}: "
            "this node appears multiple times in the flow; "
            "wrap each with alias('name', node)"
        )
    state.resolved_refs[site] = target_entry


def _merge_bind(outer: _PendingBind, inner: nodes.Bound[Any]) -> _PendingBind:
    overlap = sorted(set(outer.kwargs) & set(inner.kwargs))
    if overlap:
        raise FlowDefinitionError(
            f"Duplicate keyword in nested binding: {', '.join(overlap)}"
        )
    return _PendingBind(
        args=(*inner.args, *outer.args),
        kwargs=_helpers.freeze_mapping(
            {**inner.kwargs, **outer.kwargs}, recursive=False
        ),
    )


def _require_no_bind(node: Flow[Any], pending_bind: _PendingBind) -> None:
    if not pending_bind.is_empty:
        del node
        raise FlowDefinitionError(
            "Cannot pre-fill arguments directly on route() / each() / fallback / "
            "extension(); pre-fill an inner node instead"
        )


def _require_non_empty_pipe(pipe: _PipeShape, label: str, needed: str) -> None:
    if pipe.kind == "empty":
        raise FlowDefinitionError(
            f"{label} requires {needed}, but has no upstream output "
            "(upstream node discarded or cleared output)"
        )
    if pipe.maybe_empty:
        raise FlowDefinitionError(
            f"{label} requires {needed}, but an upstream branch may produce no output"
        )


def _register_spec(spec: NodeSpec, state: _CompileState) -> None:
    existing = state.node_specs.get(spec.id)
    if existing is not None and existing != spec:
        raise FlowDefinitionError(
            f"Duplicate node id {spec.id!r} used by distinct NodeSpecs; "
            "pass explicit id= to @node(...)",
            node_name=spec.name,
        )
    state.node_specs[spec.id] = spec


def _export_output_target(
    node: Flow[Any],
    output: _PipeShape,
    target: ResolvedRef,
    inherited: Mapping[int, _OutputScopeEntry] = EMPTY_MAPPING,
) -> _CompileResult:
    if output.kind == "empty":
        return _CompileResult(output=output, exported=inherited)
    exported = {**inherited, id(node): target} if inherited else {id(node): target}
    return _CompileResult(output=output, exported=exported)


# --- Loop Next-Iteration Entry Validation ---


def _check_loop_leaf(
    node: nodes.Node[Any, Any],
    static_path: NodePath,
    pending_bind: _PendingBind,
    repeat: _LoopRepeatSpec,
) -> None:
    spec = node.spec
    leaf_static = (*static_path, _node_path.node_segment(spec.name))
    arity = _compute_remaining_args(
        _helpers.inspect_signature(spec.fn, node_name=spec.name),
        spec,
        pending_bind,
    )
    repeat.out_modes[(repeat.loop_path, leaf_static)] = _select_pipe_mode(
        spec, repeat.pipe, arity
    )


def _check_loop_parallel(
    node: nodes.Parallel[Any],
    static_path: NodePath,
    pending_bind: _PendingBind,
    repeat: _LoopRepeatSpec,
) -> None:
    for index, branch in enumerate(node.branches):
        _check_loop_entry_frontier(
            nodes._as_node(branch),
            (*static_path, _node_path.parallel_segment(index)),
            pending_bind,
            repeat,
        )


def _check_loop_catch(
    node: nodes.Catch[Any],
    static_path: NodePath,
    pending_bind: _PendingBind,
    repeat: _LoopRepeatSpec,
) -> None:
    _require_no_bind(node, pending_bind)
    _check_loop_entry_frontier(
        nodes._as_node(node.primary),
        (*static_path, _node_path.PATH_CATCH_TRY),
        _NO_BIND,
        repeat,
    )
    for index, (_, handler) in enumerate(node.handlers):
        _check_loop_entry_frontier(
            nodes._as_node(handler),
            (*static_path, _node_path.catch_handler_segment(index)),
            _NO_BIND,
            repeat,
        )
    if node.default is not None:
        _check_loop_entry_frontier(
            nodes._as_node(node.default),
            (*static_path, _node_path.PATH_CATCH_DEFAULT),
            _NO_BIND,
            repeat,
        )


def _check_loop_extension(
    node: nodes.Extension,
    static_path: NodePath,
    pending_bind: _PendingBind,
    repeat: _LoopRepeatSpec,
) -> None:
    _require_no_bind(node, pending_bind)
    if node.child_pipe == "inherit":
        segment = _node_path.extension_segment(node.kind, node.name)
        for index, child in enumerate(node.children):
            _check_loop_entry_frontier(
                nodes._as_node(child),
                (*static_path, segment, _node_path.extension_child_segment(index)),
                _NO_BIND,
                repeat,
            )


def _check_loop_entry_frontier(
    node: AnyNode,
    static_path: NodePath,
    pending_bind: _PendingBind,
    repeat: _LoopRepeatSpec,
) -> None:
    match node:
        case nodes.Node():
            _check_loop_leaf(node, static_path, pending_bind, repeat)
        case nodes.Bound():
            _check_loop_entry_frontier(
                nodes._as_node(node.target),
                static_path,
                _merge_bind(pending_bind, node),
                repeat,
            )
        case nodes.Sequence():
            _check_loop_entry_frontier(
                nodes._as_node(node.nodes[0]),
                (*static_path, _node_path.sequence_segment(0)),
                pending_bind,
                repeat,
            )
        case nodes.Parallel():
            _check_loop_parallel(node, static_path, pending_bind, repeat)
        case nodes.Each():
            _require_no_bind(node, pending_bind)
            _require_non_empty_pipe(repeat.pipe, "each()", "an iterable input")
        case nodes.Route():
            _require_no_bind(node, pending_bind)
            _require_non_empty_pipe(repeat.pipe, "route()", "a route key")
        case nodes.Catch():
            _check_loop_catch(node, static_path, pending_bind, repeat)
        case nodes.Safe():
            _check_loop_entry_frontier(
                nodes._as_node(node.target),
                (*static_path, _node_path.PATH_SAFE),
                pending_bind,
                repeat,
            )
        case nodes.Loop():
            _check_loop_entry_frontier(
                nodes._as_node(node.body),
                (*static_path, _node_path.PATH_LOOP_WILDCARD),
                pending_bind,
                repeat,
            )
        case nodes.Alias():
            _check_loop_entry_frontier(
                nodes._as_node(node.target),
                (*static_path, _node_path.alias_segment(node.alias)),
                pending_bind,
                repeat,
            )
        case nodes.Extension():
            _check_loop_extension(node, static_path, pending_bind, repeat)
        case _ as unreachable:
            _assert_never(unreachable)


__all__ = [
    "CompiledFlow",
    "PipeMode",
    "ResolvedRef",
    "compile_flow",
    "to_static_path",
]
