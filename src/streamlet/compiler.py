"""Layer 5: Static flow compiler validating wiring and pipe modes."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal, NoReturn

from streamlet import _helpers, _node_path, nodes
from streamlet._node_path import to_static_path as to_static_path
from streamlet.exceptions import FlowDefinitionError
from streamlet.nodes import AnyNode, Flow
from streamlet.nodes import CompiledFlow as CompiledFlow
from streamlet.nodes import PipeMode as PipeMode
from streamlet.nodes.tree import _as_node
from streamlet.spec import NodePath, NodeSpec

# --- Public Compilation Entry Points & Detached Cache Plan ---


@dataclass(frozen=True, slots=True)
class _CachedPlan:
    """Pure-value compiled plan detached from ``root``, ``NodeSpec``, and callables."""

    structure_hash: str
    pipe_modes: Mapping[NodePath, PipeMode]
    loop_repeat_modes: Mapping[tuple[NodePath, NodePath], PipeMode]

    def materialize(self, root: AnyNode) -> CompiledFlow:
        return CompiledFlow(
            root=root,
            structure_hash=self.structure_hash,
            node_specs=_collect_node_specs(root),
            pipe_modes=self.pipe_modes,
            loop_repeat_modes=self.loop_repeat_modes,
        )


def _collect_node_specs(root: AnyNode) -> Mapping[str, NodeSpec]:
    specs: dict[str, NodeSpec] = {}
    for item in nodes.walk_nodes(root):
        if isinstance(item, nodes.Node):
            specs[item.spec.id] = item.spec
    return _helpers.freeze_mapping(specs)


def compile_flow(flow: Flow[Any]) -> CompiledFlow:
    """Statically validate and compile ``flow`` into a frozen :class:`CompiledFlow`."""
    root = _as_node(flow)
    return _compile_plan(root).materialize(root)


def _compile_plan(root: AnyNode) -> _CachedPlan:
    state = _CompileState()
    root_ctx = _CompileContext(
        static_path=(),
        is_entry=True,
        pipe=_PIPE_EMPTY,
    )
    _compile_any_node(root, root_ctx, state)
    return _CachedPlan(
        structure_hash=nodes.structure_hash(root),
        pipe_modes=_helpers.freeze_mapping(state.pipe_modes),
        loop_repeat_modes=_helpers.freeze_mapping(state.loop_repeat_modes),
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
class _ParamArity:
    min_positional: int
    max_positional: int | None
    only_star_args: bool = False

    def accepts(self, arg_count: int) -> bool:
        return arg_count >= self.min_positional and (
            self.max_positional is None or arg_count <= self.max_positional
        )


@dataclass(frozen=True, slots=True)
class _CompileContext:
    static_path: NodePath
    is_entry: bool
    pipe: _PipeShape
    allow_ignoring_entry_args: bool = False

    def enter(self, *segments: str, **updates: Any) -> _CompileContext:
        return replace(
            self,
            static_path=(*self.static_path, *segments),
            **updates,
        )


@dataclass(slots=True)
class _CompileState:
    node_specs: dict[str, NodeSpec] = field(default_factory=dict)
    pipe_modes: dict[NodePath, PipeMode] = field(default_factory=dict)
    loop_repeat_modes: dict[tuple[NodePath, NodePath], PipeMode] = field(
        default_factory=dict
    )


@dataclass(frozen=True, slots=True)
class _LoopRepeatSpec:
    pipe: _PipeShape
    loop_path: NodePath
    out_modes: dict[tuple[NodePath, NodePath], PipeMode]


# --- Exhaustive 6-Node Compilers ---


def _assert_never(value: NoReturn) -> NoReturn:
    raise FlowDefinitionError(f"Unsupported workflow node: {type(value).__name__!r}")


def _compile_any_node(
    node: AnyNode, ctx: _CompileContext, state: _CompileState
) -> _PipeShape:
    match node:
        case nodes.Node():
            return _compile_leaf(node, ctx, state)
        case nodes.Sequence():
            return _compile_sequence(node, ctx, state)
        case nodes.Parallel():
            return _compile_parallel(node, ctx, state)
        case nodes.Each():
            return _compile_each(node, ctx, state)
        case nodes.Route():
            return _compile_route(node, ctx, state)
        case nodes.Loop():
            return _compile_loop(node, ctx, state)
        case _ as unreachable:
            _assert_never(unreachable)


def _compile_leaf(
    node: nodes.Node[Any, Any], ctx: _CompileContext, state: _CompileState
) -> _PipeShape:
    spec = node.spec
    leaf_static = (*ctx.static_path, _node_path.node_segment(spec.name))
    signature = _helpers.inspect_signature(spec.fn, node_name=spec.name)
    if ctx.is_entry:
        mode = (
            PipeMode.DISCARD
            if ctx.allow_ignoring_entry_args and _has_no_params(signature)
            else PipeMode.NONE
        )
    else:
        arity = _compute_param_arity(signature, spec)
        mode = _select_pipe_mode(spec, ctx.pipe, arity)
    _register_spec(spec, state)
    state.pipe_modes[leaf_static] = mode
    return _PIPE_EMPTY if spec.discard_output else _PIPE_SINGLE


def _compile_sequence(
    node: nodes.Sequence[Any], ctx: _CompileContext, state: _CompileState
) -> _PipeShape:
    pipe = ctx.pipe
    for index, child in enumerate(node.nodes):
        child_ctx = ctx.enter(
            _node_path.sequence_segment(index),
            is_entry=ctx.is_entry if index == 0 else False,
            pipe=pipe,
        )
        pipe = _compile_any_node(_as_node(child), child_ctx, state)
    return pipe


def _compile_parallel(
    node: nodes.Parallel[Any], ctx: _CompileContext, state: _CompileState
) -> _PipeShape:
    for index, branch in enumerate(node.branches):
        _compile_any_node(
            _as_node(branch),
            ctx.enter(
                _node_path.parallel_segment(index), allow_ignoring_entry_args=True
            ),
            state,
        )
    return _PipeShape(kind="parallel", branch_count=len(node.branches))


def _compile_each(
    node: nodes.Each[Any], ctx: _CompileContext, state: _CompileState
) -> _PipeShape:
    if not ctx.is_entry:
        _require_non_empty_pipe(ctx.pipe, "each()", "an iterable input")
    body_ctx = _CompileContext(
        static_path=(*ctx.static_path, _node_path.PATH_EACH_WILDCARD),
        is_entry=False,
        pipe=_PIPE_SINGLE,
    )
    _compile_any_node(_as_node(node.body), body_ctx, state)
    return _PIPE_SINGLE


def _compile_route(
    node: nodes.Route[Any], ctx: _CompileContext, state: _CompileState
) -> _PipeShape:
    if not ctx.is_entry:
        _require_non_empty_pipe(ctx.pipe, "route()", "a route key")
    branch_base = replace(ctx, is_entry=False, pipe=_PIPE_EMPTY)
    outputs = [
        _compile_any_node(
            _as_node(branch),
            branch_base.enter(_node_path.route_branch_segment(index)),
            state,
        )
        for index, (_, branch) in enumerate(node.branches)
    ]
    if node.default is not None:
        outputs.append(
            _compile_any_node(
                _as_node(node.default),
                branch_base.enter(_node_path.PATH_ROUTE_DEFAULT),
                state,
            )
        )
    return _merge_outputs(outputs)


def _compile_loop(
    node: nodes.Loop[Any], ctx: _CompileContext, state: _CompileState
) -> _PipeShape:
    loop_body_path = (*ctx.static_path, _node_path.PATH_LOOP_WILDCARD)
    iter0_ctx = replace(ctx, static_path=loop_body_path)
    body_node = _as_node(node.body)
    iter0_output = _compile_any_node(body_node, iter0_ctx, state)
    if node.max_steps > 1:
        repeat = _LoopRepeatSpec(
            pipe=iter0_output,
            loop_path=ctx.static_path,
            out_modes=state.loop_repeat_modes,
        )
        _check_loop_entry_frontier(body_node, loop_body_path, repeat)
    return iter0_output


# --- Bottom Helpers: Parameter-Count Checking & Loop Frontier Recheck ---


_POSITIONAL_KINDS: Final[tuple[object, ...]] = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


def _has_no_params(signature: inspect.Signature) -> bool:
    return not signature.parameters


def _compute_param_arity(signature: inspect.Signature, spec: NodeSpec) -> _ParamArity:
    params = tuple(signature.parameters.values())
    missing_kwonly = [
        param.name
        for param in params
        if param.kind is inspect.Parameter.KEYWORD_ONLY
        and param.default is inspect.Parameter.empty
    ]
    if missing_kwonly:
        raise FlowDefinitionError(
            f"Node {spec.name!r} is missing required keyword-only argument "
            f"{missing_kwonly[0]!r}; provide a default or pass data via ctx.state",
            node_name=spec.name,
        )
    positional = [param for param in params if param.kind in _POSITIONAL_KINDS]
    has_varargs = any(
        param.kind is inspect.Parameter.VAR_POSITIONAL for param in params
    )
    min_positional = sum(
        1 for param in positional if param.default is inspect.Parameter.empty
    )
    max_positional = None if has_varargs else len(positional)
    only_star_args = has_varargs and not positional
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
                "has no upstream output; share cross-step data via ctx.state",
                node_name=spec.name,
            )
        return PipeMode.NONE
    if pipe.maybe_empty:
        if arity.min_positional > 0:
            raise FlowDefinitionError(
                f"Node {spec.name!r} requires {arity.min_positional} arg(s), but "
                "an upstream branch may produce no output; share cross-step data "
                "via ctx.state",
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
        "but upstream produces a single value; pass extra data via ctx.state",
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


def _specs_compatible(first: NodeSpec, second: NodeSpec) -> bool:
    return first == second or replace(first, name="x", fallback=None) == replace(
        second, name="x", fallback=None
    )


def _register_spec(spec: NodeSpec, state: _CompileState) -> None:
    existing = state.node_specs.get(spec.id)
    if existing is not None and not _specs_compatible(existing, spec):
        raise FlowDefinitionError(
            f"Duplicate node id {spec.id!r} used by distinct NodeSpecs; "
            "pass explicit id= to @node(...)",
            node_name=spec.name,
        )
    state.node_specs[spec.id] = spec


# --- Loop Next-Iteration Entry Validation ---


def _check_loop_leaf(
    node: nodes.Node[Any, Any],
    static_path: NodePath,
    repeat: _LoopRepeatSpec,
) -> None:
    spec = node.spec
    leaf_static = (*static_path, _node_path.node_segment(spec.name))
    arity = _compute_param_arity(
        _helpers.inspect_signature(spec.fn, node_name=spec.name),
        spec,
    )
    repeat.out_modes[(repeat.loop_path, leaf_static)] = _select_pipe_mode(
        spec, repeat.pipe, arity
    )


def _check_loop_entry_frontier(
    node: AnyNode,
    static_path: NodePath,
    repeat: _LoopRepeatSpec,
) -> None:
    match node:
        case nodes.Node():
            _check_loop_leaf(node, static_path, repeat)
        case nodes.Sequence():
            _check_loop_entry_frontier(
                _as_node(node.nodes[0]),
                (*static_path, _node_path.sequence_segment(0)),
                repeat,
            )
        case nodes.Parallel():
            for index, branch in enumerate(node.branches):
                _check_loop_entry_frontier(
                    _as_node(branch),
                    (*static_path, _node_path.parallel_segment(index)),
                    repeat,
                )
        case nodes.Each():
            _require_non_empty_pipe(repeat.pipe, "each()", "an iterable input")
        case nodes.Route():
            _require_non_empty_pipe(repeat.pipe, "route()", "a route key")
        case nodes.Loop():
            _check_loop_entry_frontier(
                _as_node(node.body),
                (*static_path, _node_path.PATH_LOOP_WILDCARD),
                repeat,
            )
        case _ as unreachable:
            _assert_never(unreachable)


__all__ = [
    "CompiledFlow",
    "PipeMode",
    "compile_flow",
    "to_static_path",
]
