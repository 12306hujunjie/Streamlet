"""Layer 3: Static flow compiler validating wiring, .output refs, and pipe modes."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Final, Literal, TypeAlias

from streamlet import _helpers, _step_ops, steps
from streamlet._helpers import EMPTY_MAPPING
from streamlet.exceptions import FlowDefinitionError
from streamlet.steps import FlowStep, NodeSpec, StepPath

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

    target_static_path: StepPath
    scope_depth: int
    relative_path: StepPath


@dataclass(frozen=True, slots=True)
class CompiledFlow:
    """Frozen, serializable compilation artifact consumed by runners.

    ``resolved_refs`` maps each bound argument path to its :class:`ResolvedRef`.
    """

    step: FlowStep
    structure_hash: str
    node_specs: Mapping[str, NodeSpec]
    pipe_modes: Mapping[StepPath, PipeMode]
    loop_repeat_modes: Mapping[tuple[StepPath, StepPath], PipeMode]
    resolved_refs: Mapping[StepPath, ResolvedRef]
    saved_output_paths: frozenset[StepPath]
    custom_kinds: frozenset[str]

    @property
    def tags(self) -> frozenset[str]:
        """Union of all capability tags declared across compiled node specs."""
        return frozenset(tag for spec in self.node_specs.values() for tag in spec.tags)


def compile_flow(step: FlowStep) -> CompiledFlow:
    """Statically validate and compile ``step`` into a frozen :class:`CompiledFlow`."""
    step_ids = frozenset(id(item) for item in steps.walk_steps(step))
    state = _CompileState(step_ids=step_ids)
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
    _compile_step(step, root_ctx, state)
    saved_output_paths = frozenset(
        ref.target_static_path for ref in state.resolved_refs.values()
    )
    return CompiledFlow(
        step=step,
        structure_hash=steps.structure_hash(step),
        node_specs=_helpers.freeze_mapping(state.node_specs),
        pipe_modes=_helpers.freeze_mapping(state.pipe_modes),
        loop_repeat_modes=_helpers.freeze_mapping(state.loop_repeat_modes),
        resolved_refs=_helpers.freeze_mapping(state.resolved_refs),
        saved_output_paths=saved_output_paths,
        custom_kinds=frozenset(state.custom_kinds),
    )


def to_static_path(path: StepPath) -> StepPath:
    """Normalize dynamic ``m{i}`` / ``i{i}`` / ``c{i}#{n}`` segments to static form."""
    return tuple(_normalize_segment(segment) for segment in path)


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
    static_path: StepPath
    relative_path: StepPath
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
    step_ids: frozenset[int]
    node_specs: dict[str, NodeSpec] = field(default_factory=dict)
    pipe_modes: dict[StepPath, PipeMode] = field(default_factory=dict)
    loop_repeat_modes: dict[tuple[StepPath, StepPath], PipeMode] = field(
        default_factory=dict
    )
    resolved_refs: dict[StepPath, ResolvedRef] = field(default_factory=dict)
    custom_kinds: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _CompileResult:
    output: _PipeShape
    exported: Mapping[int, _OutputScopeEntry]


@dataclass(frozen=True, slots=True)
class _LoopRepeatSpec:
    pipe: _PipeShape
    loop_path: StepPath
    out_modes: dict[tuple[StepPath, StepPath], PipeMode]


# --- Step Compilers ---


def _compile_step(
    step: FlowStep, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    return _STEP_COMPILERS[type(step)](step, ctx, state)


def _compile_node(
    step: steps.NodeStep, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    spec = step.spec
    segment = _step_ops.node_segment(spec.name)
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
    return _export_output_target(step, output_shape, target)


def _compile_bind(
    step: steps.BoundStep, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    for index, arg in enumerate(step.args):
        _check_bound_value(
            arg,
            _step_ops.bound_arg_path(ctx.static_path, ctx.bind_depth, index),
            ctx,
            state,
        )
    for key, value in step.kwargs.items():
        _check_bound_value(
            value,
            _step_ops.bound_kwarg_path(ctx.static_path, ctx.bind_depth, key),
            ctx,
            state,
        )
    inner_ctx = replace(
        ctx,
        pending_bind=_merge_bind(ctx.pending_bind, step),
        bind_depth=ctx.bind_depth + 1,
    )
    result = _compile_step(step.step, inner_ctx, state)
    target = ResolvedRef(
        target_static_path=ctx.static_path,
        scope_depth=ctx.scope_depth,
        relative_path=ctx.relative_path,
    )
    return _export_output_target(step, result.output, target, result.exported)


def _compile_sequence(
    step: steps.SequenceStep, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    visible_outputs: dict[int, _OutputScopeEntry] = dict(ctx.visible_outputs)
    exported: dict[int, _OutputScopeEntry] = {}
    pipe = ctx.pipe
    for index, child in enumerate(step.steps):
        child_ctx = ctx.enter(
            _step_ops.sequence_segment(index),
            is_entry=ctx.is_entry if index == 0 else False,
            pipe=pipe,
            pending_bind=ctx.pending_bind if index == 0 else _NO_BIND,
            visible_outputs=visible_outputs,
        )
        result = _compile_step(child, child_ctx, state)
        _merge_visible_outputs(visible_outputs, result.exported)
        _merge_visible_outputs(exported, result.exported)
        pipe = result.output
    return _CompileResult(output=pipe, exported=exported)


def _compile_parallel(
    step: steps.ParallelStep, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    exported: dict[int, _OutputScopeEntry] = {}
    for index, branch in enumerate(step.branches):
        branch_result = _compile_step(
            branch,
            ctx.enter(
                _step_ops.parallel_segment(index), allow_ignoring_entry_args=True
            ),
            state,
        )
        _merge_visible_outputs(exported, branch_result.exported)
    return _CompileResult(
        output=_PipeShape(kind="parallel", branch_count=len(step.branches)),
        exported=exported,
    )


def _compile_each(
    step: steps.EachStep, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _require_no_bind(step, ctx.pending_bind)
    if not ctx.is_entry:
        _require_non_empty_pipe(ctx.pipe, "each()", "an iterable input")
    body_ctx = _CompileContext(
        static_path=(*ctx.static_path, _step_ops.PATH_EACH_WILDCARD),
        relative_path=(),
        scope_depth=ctx.scope_depth + 1,
        is_entry=False,
        pipe=_PIPE_SINGLE,
        pending_bind=_NO_BIND,
        visible_outputs=ctx.visible_outputs,
        in_catch_fallback=ctx.in_catch_fallback,
    )
    _compile_step(step.body, body_ctx, state)
    return _CompileResult(output=_PIPE_SINGLE, exported={})


def _compile_route(
    step: steps.RouteStep, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _require_no_bind(step, ctx.pending_bind)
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
        _compile_step(
            branch, branch_base.enter(_step_ops.route_branch_segment(index)), state
        ).output
        for index, (_, branch) in enumerate(step.branches)
    ]
    if step.default is not None:
        default_res = _compile_step(
            step.default, branch_base.enter(_step_ops.PATH_ROUTE_DEFAULT), state
        )
        outputs.append(default_res.output)
    return _CompileResult(output=_merge_outputs(outputs), exported={})


def _compile_catch(
    step: steps.CatchStep, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _require_no_bind(step, ctx.pending_bind)
    primary_res = _compile_step(
        step.primary, ctx.enter(_step_ops.PATH_CATCH_TRY), state
    )
    outputs = [primary_res.output]
    fallback_ctx = replace(
        ctx,
        pending_bind=_NO_BIND,
        in_catch_fallback=True,
        allow_ignoring_entry_args=True,
        bind_depth=0,
    )
    for index, (_, handler) in enumerate(step.handlers):
        handler_res = _compile_step(
            handler, fallback_ctx.enter(_step_ops.catch_handler_segment(index)), state
        )
        outputs.append(handler_res.output)
    if step.default is not None:
        default_res = _compile_step(
            step.default, fallback_ctx.enter(_step_ops.PATH_CATCH_DEFAULT), state
        )
        outputs.append(default_res.output)
    return _CompileResult(output=_merge_outputs(outputs), exported={})


def _compile_safe(
    step: steps.SafeStep, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _compile_step(step.step, ctx.enter(_step_ops.PATH_SAFE), state)
    return _CompileResult(output=_PIPE_SINGLE, exported={})


def _compile_loop(
    step: steps.LoopStep, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    loop_body_path = (*ctx.static_path, _step_ops.PATH_LOOP_WILDCARD)
    iter0_ctx = replace(
        ctx,
        static_path=loop_body_path,
        relative_path=(),
        scope_depth=ctx.scope_depth + 1,
        bind_depth=0,
    )
    iter0_result = _compile_step(step.body, iter0_ctx, state)
    if step.max_steps > 1:
        repeat = _LoopRepeatSpec(
            pipe=iter0_result.output,
            loop_path=ctx.static_path,
            out_modes=state.loop_repeat_modes,
        )
        _check_loop_entry_frontier(step.body, loop_body_path, _NO_BIND, repeat)
    return _CompileResult(output=iter0_result.output, exported={})


def _compile_alias(
    step: steps.AliasStep, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    segment = _step_ops.alias_segment(step.alias)
    result = _compile_step(step.step, ctx.enter(segment), state)
    target = ResolvedRef(
        target_static_path=(*ctx.static_path, segment),
        scope_depth=ctx.scope_depth,
        relative_path=(*ctx.relative_path, segment),
    )
    return _export_output_target(step, result.output, target)


def _compile_custom(
    step: steps.CustomStep, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _require_no_bind(step, ctx.pending_bind)
    segment = _step_ops.custom_segment(step.kind, step.name)
    state.custom_kinds.add(step.kind)
    child_overrides: dict[str, Any] = {"pending_bind": _NO_BIND}
    if step.child_pipe != "inherit":
        child_overrides["is_entry"] = False
        child_overrides["pipe"] = (
            _PIPE_SINGLE if step.child_pipe == "single" else _PIPE_EMPTY
        )
    for index, child in enumerate(step.children):
        child_ctx = replace(
            ctx,
            static_path=(
                *ctx.static_path,
                segment,
                _step_ops.custom_child_segment(index),
            ),
            relative_path=(),
            scope_depth=ctx.scope_depth + 1,
            bind_depth=0,
            **child_overrides,
        )
        _compile_step(child, child_ctx, state)
    output_shape = _PIPE_EMPTY if step.pipe_out == "empty" else _PIPE_SINGLE
    target = ResolvedRef(
        target_static_path=(*ctx.static_path, segment),
        scope_depth=ctx.scope_depth,
        relative_path=(*ctx.relative_path, segment),
    )
    return _export_output_target(step, output_shape, target)


_CompilerFn: TypeAlias = Callable[[Any, _CompileContext, _CompileState], _CompileResult]
_STEP_COMPILERS: Final[dict[type[Any], _CompilerFn]] = {
    steps.NodeStep: _compile_node,
    steps.BoundStep: _compile_bind,
    steps.SequenceStep: _compile_sequence,
    steps.ParallelStep: _compile_parallel,
    steps.EachStep: _compile_each,
    steps.RouteStep: _compile_route,
    steps.CatchStep: _compile_catch,
    steps.SafeStep: _compile_safe,
    steps.LoopStep: _compile_loop,
    steps.AliasStep: _compile_alias,
    steps.CustomStep: _compile_custom,
}
_helpers.assert_all_step_types_covered(
    _STEP_COMPILERS, steps.STEP_TYPES, "compiler._STEP_COMPILERS"
)


# --- Bottom Helpers: Parameter-Count Checking, Path Normalization & Loop Recheck ---


_POSITIONAL_KINDS: Final[tuple[inspect._ParameterKind, ...]] = (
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
                "pre-fill with step(k=v)",
                node_name=spec.name,
            )
        return PipeMode.NONE
    if pipe.maybe_empty:
        if arity.min_positional > 0:
            raise FlowDefinitionError(
                f"Node {spec.name!r} requires {arity.min_positional} arg(s), but "
                "an upstream branch may produce no output; pass data via "
                "alias() + .output or pre-fill with step(k=v)",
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
        "alias() + .output or pre-fill with step(k=v)",
        node_name=spec.name,
    )


def _is_ascii_digits(text: str) -> bool:
    return bool(text) and text.isascii() and text.isdigit()


def _normalize_segment(segment: str) -> str:
    if len(segment) > 1 and _is_ascii_digits(segment[1:]):
        if segment[0] == "m":
            return _step_ops.PATH_EACH_WILDCARD
        if segment[0] == "i":
            return _step_ops.PATH_LOOP_WILDCARD
    if segment.startswith("c") and "#" in segment:
        base, _, count = segment.partition("#")
        if len(base) > 1 and _is_ascii_digits(base[1:]) and _is_ascii_digits(count):
            return base
    return segment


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


def _describe_output_target(target: FlowStep) -> str:
    if isinstance(target, steps.NodeStep):
        return f"node {target.spec.name!r}"
    if isinstance(target, steps.AliasStep):
        return f"alias {target.alias!r}"
    if isinstance(target, steps.CustomStep):
        return f"custom step {target.kind}:{target.name!r}"
    if isinstance(target, steps.BoundStep):
        return f"bound {_describe_output_target(target.step)}"
    return type(target).__name__


def _check_bound_value(
    value: Any, site: StepPath, ctx: _CompileContext, state: _CompileState
) -> None:
    if value is steps.CAUGHT_ERROR:
        if not ctx.in_catch_fallback:
            raise FlowDefinitionError(
                "CAUGHT_ERROR is only valid inside an error fallback handler "
                "(primary | fallback)"
            )
        return
    if not isinstance(value, steps.OutputRef):
        return
    target_id = id(value.target)
    target_label = _describe_output_target(value.target)
    site_path = _step_ops.format_step_path(site)
    if target_id not in state.step_ids:
        raise FlowDefinitionError(
            f"Cannot reference .output of {target_label} at {site_path!r}: "
            "step is outside this workflow"
        )
    target_entry = ctx.visible_outputs.get(target_id)
    if target_entry is None:
        raise FlowDefinitionError(
            f"Cannot reference .output of {target_label} at {site_path!r}: "
            "step has not run yet or belongs to a different branch"
        )
    if isinstance(target_entry, _DuplicateOutputTarget):
        raise FlowDefinitionError(
            f"Ambiguous .output for {target_label} at {site_path!r}: "
            "this step appears multiple times in the flow; "
            "wrap each with alias('name', step)"
        )
    state.resolved_refs[site] = target_entry


def _merge_bind(outer: _PendingBind, inner: steps.BoundStep) -> _PendingBind:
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


def _require_no_bind(step: FlowStep, pending_bind: _PendingBind) -> None:
    if not pending_bind.is_empty:
        del step
        raise FlowDefinitionError(
            "Cannot pre-fill arguments directly on route() / each() / fallback; "
            "pre-fill an inner step instead"
        )


def _require_non_empty_pipe(pipe: _PipeShape, label: str, needed: str) -> None:
    if pipe.kind == "empty":
        raise FlowDefinitionError(
            f"{label} requires {needed}, but has no upstream output "
            "(upstream step discarded or cleared output)"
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
    step: FlowStep,
    output: _PipeShape,
    target: ResolvedRef,
    inherited: Mapping[int, _OutputScopeEntry] = EMPTY_MAPPING,
) -> _CompileResult:
    if output.kind == "empty":
        return _CompileResult(output=output, exported=inherited)
    exported = {**inherited, id(step): target} if inherited else {id(step): target}
    return _CompileResult(output=output, exported=exported)


# --- Loop Next-Iteration Entry Validation ---


def _check_loop_catch(
    step: steps.CatchStep,
    static_path: StepPath,
    pending_bind: _PendingBind,
    repeat: _LoopRepeatSpec,
) -> None:
    _require_no_bind(step, pending_bind)
    _check_loop_entry_frontier(
        step.primary, (*static_path, _step_ops.PATH_CATCH_TRY), _NO_BIND, repeat
    )
    for index, (_, handler) in enumerate(step.handlers):
        _check_loop_entry_frontier(
            handler,
            (*static_path, _step_ops.catch_handler_segment(index)),
            _NO_BIND,
            repeat,
        )
    if step.default is not None:
        _check_loop_entry_frontier(
            step.default,
            (*static_path, _step_ops.PATH_CATCH_DEFAULT),
            _NO_BIND,
            repeat,
        )


def _check_loop_entry_frontier(
    step: FlowStep,
    static_path: StepPath,
    pending_bind: _PendingBind,
    repeat: _LoopRepeatSpec,
) -> None:
    match step:
        case steps.NodeStep(spec=spec):
            leaf_static = (*static_path, _step_ops.node_segment(spec.name))
            arity = _compute_remaining_args(
                _helpers.inspect_signature(spec.fn, node_name=spec.name),
                spec,
                pending_bind,
            )
            repeat.out_modes[(repeat.loop_path, leaf_static)] = _select_pipe_mode(
                spec, repeat.pipe, arity
            )
        case steps.BoundStep():
            _check_loop_entry_frontier(
                step.step, static_path, _merge_bind(pending_bind, step), repeat
            )
        case steps.SequenceStep():
            _check_loop_entry_frontier(
                step.steps[0],
                (*static_path, _step_ops.sequence_segment(0)),
                pending_bind,
                repeat,
            )
        case steps.ParallelStep():
            for index, branch in enumerate(step.branches):
                _check_loop_entry_frontier(
                    branch,
                    (*static_path, _step_ops.parallel_segment(index)),
                    pending_bind,
                    repeat,
                )
        case steps.EachStep():
            _require_no_bind(step, pending_bind)
            _require_non_empty_pipe(repeat.pipe, "each()", "an iterable input")
        case steps.RouteStep():
            _require_no_bind(step, pending_bind)
            _require_non_empty_pipe(repeat.pipe, "route()", "a route key")
        case steps.CatchStep():
            _check_loop_catch(step, static_path, pending_bind, repeat)
        case steps.SafeStep():
            _check_loop_entry_frontier(
                step.step, (*static_path, _step_ops.PATH_SAFE), pending_bind, repeat
            )
        case steps.LoopStep():
            _check_loop_entry_frontier(
                step.body,
                (*static_path, _step_ops.PATH_LOOP_WILDCARD),
                pending_bind,
                repeat,
            )
        case steps.AliasStep():
            _check_loop_entry_frontier(
                step.step,
                (*static_path, _step_ops.alias_segment(step.alias)),
                pending_bind,
                repeat,
            )
        case steps.CustomStep():
            _require_no_bind(step, pending_bind)
            if step.child_pipe == "inherit":
                segment = _step_ops.custom_segment(step.kind, step.name)
                for index, child in enumerate(step.children):
                    _check_loop_entry_frontier(
                        child,
                        (*static_path, segment, _step_ops.custom_child_segment(index)),
                        _NO_BIND,
                        repeat,
                    )


__all__ = [
    "CompiledFlow",
    "PipeMode",
    "ResolvedRef",
    "compile_flow",
    "to_static_path",
]
