"""Zero-reflection static Flow IR compiler."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Final, Literal, TypeAlias

from streamlet import ir
from streamlet._primitives import (
    EMPTY_MAP,
    bind_signature,
    ensure_exhaustive,
    freeze_mapping,
    inspect_signature,
)
from streamlet.exceptions import WiringError
from streamlet.ir import Expr, NodeSpec, StepPath

__all__ = [
    "CompiledFlow",
    "PipeMode",
    "ResolvedRef",
    "compile_flow",
    "to_static_path",
]


# --- Public Compilation Artifacts ---


class PipeMode(str, Enum):
    """Static wiring mode resolved for each non-entry leaf invocation."""

    NONE = "none"
    SINGLE = "single"
    UNPACK_PAR = "unpack_par"
    DISCARD = "discard"


@dataclass(frozen=True, slots=True)
class ResolvedRef:
    """Process-independent lexical address for an :class:`~streamlet.ir.OutputRef`."""

    target_static_path: StepPath
    scope_depth: int
    rel_path: StepPath


@dataclass(frozen=True, slots=True)
class CompiledFlow:
    """Frozen, serializable compilation artifact consumed by runners and compilers.

    ``resolved_refs`` is keyed by canonical bind-site paths constructed via
    :func:`~streamlet.ir.bind_arg_site` and :func:`~streamlet.ir.bind_kw_site`
    (``(*bind_static_path, *("$bind",) * bind_depth, "$arg[i]" | "$kw[k]")``).
    """

    expr: Expr
    topology_digest: str
    node_specs: Mapping[str, NodeSpec]
    pipe_modes: Mapping[StepPath, PipeMode]
    loop_repeat_modes: Mapping[tuple[StepPath, StepPath], PipeMode]
    resolved_refs: Mapping[StepPath, ResolvedRef]
    retained_paths: frozenset[StepPath]
    ext_kinds: frozenset[str]

    @property
    def tags(self) -> frozenset[str]:
        """Union of all capability tags declared across compiled node specs."""
        return frozenset(tag for spec in self.node_specs.values() for tag in spec.tags)


# --- Internal Compiler State & Path Normalization ---


@dataclass(frozen=True, slots=True)
class _PipeShape:
    kind: Literal["empty", "single", "par"]
    arity: int = 0
    maybe_empty: bool = False


_PIPE_EMPTY: Final[_PipeShape] = _PipeShape(kind="empty", arity=0)
_PIPE_SINGLE: Final[_PipeShape] = _PipeShape(kind="single", arity=1)
_PIPE_MAYBE_SINGLE: Final[_PipeShape] = _PipeShape(
    kind="single", arity=1, maybe_empty=True
)


@dataclass(frozen=True, slots=True)
class _PendingBind:
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = EMPTY_MAP

    @property
    def is_empty(self) -> bool:
        return not self.args and not self.kwargs


_NO_BIND: Final[_PendingBind] = _PendingBind()


@dataclass(frozen=True, slots=True)
class _Binding:
    target_static_path: StepPath
    scope_depth: int
    rel_path: StepPath


class _AmbiguousBinding:
    __slots__ = ()


_AMBIGUOUS: Final[_AmbiguousBinding] = _AmbiguousBinding()
_VisibleEntry: TypeAlias = _Binding | _AmbiguousBinding


def _merge_visible(
    target: dict[int, _VisibleEntry], incoming: Mapping[int, _VisibleEntry]
) -> None:
    for key, entry in incoming.items():
        target[key] = _AMBIGUOUS if key in target else entry


@dataclass(frozen=True, slots=True)
class _CompileContext:
    static_path: StepPath
    rel_path: StepPath
    scope_depth: int
    is_entry: bool
    pipe: _PipeShape
    pending_bind: _PendingBind
    visible: Mapping[int, _VisibleEntry]
    in_catch_fallback: bool
    allow_entry_discard: bool = False
    bind_depth: int = 0

    def step(self, *segments: str, **updates: Any) -> _CompileContext:
        return replace(
            self,
            static_path=(*self.static_path, *segments),
            rel_path=(*self.rel_path, *segments),
            bind_depth=0,
            **updates,
        )


@dataclass(slots=True)
class _CompileState:
    expr_ids: frozenset[int]
    node_specs: dict[str, NodeSpec] = field(default_factory=dict)
    pipe_modes: dict[StepPath, PipeMode] = field(default_factory=dict)
    loop_repeat_modes: dict[tuple[StepPath, StepPath], PipeMode] = field(
        default_factory=dict
    )
    resolved_refs: dict[StepPath, ResolvedRef] = field(default_factory=dict)
    ext_kinds: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _CompileResult:
    output: _PipeShape
    exported: Mapping[int, _VisibleEntry]


def _is_ascii_digits(text: str) -> bool:
    return bool(text) and text.isascii() and text.isdigit()


def _normalize_segment(segment: str) -> str:
    if len(segment) > 1 and _is_ascii_digits(segment[1:]):
        if segment[0] == "m":
            return ir.PATH_MAP_WILDCARD
        if segment[0] == "i":
            return ir.PATH_LOOP_WILDCARD
    if segment.startswith("c") and "#" in segment:
        base, _, count = segment.partition("#")
        if len(base) > 1 and _is_ascii_digits(base[1:]) and _is_ascii_digits(count):
            return base
    return segment


def to_static_path(path: StepPath) -> StepPath:
    """Normalize dynamic ``m{i}`` / ``i{i}`` / ``c{i}#{n}`` segments to static form."""
    return tuple(_normalize_segment(segment) for segment in path)


def _merge_outputs(outputs: list[_PipeShape]) -> _PipeShape:
    if not outputs or all(shape.kind == "empty" for shape in outputs):
        return _PIPE_EMPTY
    has_empty = any(shape.kind == "empty" or shape.maybe_empty for shape in outputs)
    if (
        not has_empty
        and all(shape.kind == "par" for shape in outputs)
        and len({shape.arity for shape in outputs}) == 1
    ):
        return outputs[0]
    return _PIPE_MAYBE_SINGLE if has_empty else _PIPE_SINGLE


# --- Signature & Arity Analysis ---


_POSITIONAL_KINDS: Final[tuple[inspect._ParameterKind, ...]] = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


def _validate_partial_bind(
    signature: inspect.Signature, spec: NodeSpec, bind: _PendingBind
) -> None:
    try:
        bind_signature(signature, bind.args, bind.kwargs, partial=True)
    except TypeError as exc:
        raise WiringError(
            f"Invalid binding for {spec.id!r}: {exc}", node_name=spec.name
        ) from exc


def _missing_required_kwonly(
    params: list[inspect.Parameter], bind: _PendingBind
) -> list[inspect.Parameter]:
    return [
        param
        for param in params
        if param.kind is inspect.Parameter.KEYWORD_ONLY
        and param.default is inspect.Parameter.empty
        and param.name not in bind.kwargs
    ]


def _check_required_kwonly(
    params: list[inspect.Parameter], spec: NodeSpec, bind: _PendingBind
) -> None:
    missing = _missing_required_kwonly(params, bind)
    if missing:
        raise WiringError(
            f"Node {spec.id!r} missing kwonly {missing[0].name!r}",
            node_name=spec.name,
        )


def _analyze_positional(
    params: list[inspect.Parameter], bind: _PendingBind
) -> tuple[list[inspect.Parameter], list[inspect.Parameter], bool]:
    positional = [param for param in params if param.kind in _POSITIONAL_KINDS]
    free: list[inspect.Parameter] = []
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
            free.append(param)
    return free, blocked_required, blocked


def _find_free_positional(
    params: list[inspect.Parameter], spec: NodeSpec, bind: _PendingBind
) -> tuple[list[inspect.Parameter], bool]:
    free, blocked_required, blocked = _analyze_positional(params, bind)
    if blocked_required:
        raise WiringError(
            f"Node {spec.id!r} param {blocked_required[0].name!r} blocked by kwarg",
            node_name=spec.name,
        )
    return free, blocked


def _has_no_free_params(signature: inspect.Signature, bind: _PendingBind) -> bool:
    params = list(signature.parameters.values())
    if any(
        param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for param in params
    ):
        return False
    free, blocked_required, _ = _analyze_positional(params, bind)
    return (
        not free and not blocked_required and not _missing_required_kwonly(params, bind)
    )


def _remaining_arity(
    signature: inspect.Signature, spec: NodeSpec, bind: _PendingBind
) -> tuple[int, int | None, bool]:
    _validate_partial_bind(signature, spec, bind)
    params = list(signature.parameters.values())
    _check_required_kwonly(params, spec, bind)
    free_params, blocked = _find_free_positional(params, spec, bind)
    has_varargs = any(
        param.kind is inspect.Parameter.VAR_POSITIONAL for param in params
    )
    min_positional = sum(
        1 for param in free_params if param.default is inspect.Parameter.empty
    )
    max_positional = None if (has_varargs and not blocked) else len(free_params)
    pure_varargs = has_varargs and not blocked and not free_params
    return min_positional, max_positional, pure_varargs


def _arity_fits(arity: int, min_pos: int, max_pos: int | None) -> bool:
    return arity >= min_pos and (max_pos is None or arity <= max_pos)


def _select_pipe_mode(
    spec: NodeSpec,
    pipe: _PipeShape,
    min_pos: int,
    max_pos: int | None,
    pure_varargs: bool = False,
) -> PipeMode:
    if pipe.kind == "empty":
        if min_pos > 0:
            raise WiringError(
                f"Node {spec.id!r} needs {min_pos} arg(s); empty pipe",
                node_name=spec.name,
            )
        return PipeMode.NONE
    if pipe.maybe_empty:
        if min_pos > 0:
            raise WiringError(
                f"Node {spec.id!r} needs {min_pos} arg(s); upstream pipe may be empty",
                node_name=spec.name,
            )
        return PipeMode.DISCARD if max_pos == 0 else PipeMode.SINGLE
    if max_pos == 0:
        return PipeMode.DISCARD
    if pipe.kind == "par":
        if min_pos == pipe.arity or pure_varargs:
            return PipeMode.UNPACK_PAR
        if _arity_fits(1, min_pos, max_pos):
            return PipeMode.SINGLE
        raise WiringError(
            f"Node {spec.id!r} rejects Par({pipe.arity})",
            node_name=spec.name,
        )
    if _arity_fits(1, min_pos, max_pos):
        return PipeMode.SINGLE
    raise WiringError(
        f"Node {spec.id!r} needs >= {min_pos} args for single pipe",
        node_name=spec.name,
    )


def _check_bound_value(
    value: Any, site: StepPath, ctx: _CompileContext, state: _CompileState
) -> None:
    if value is ir.Error:
        if not ctx.in_catch_fallback:
            raise WiringError("Error sentinel is only valid inside a Catch handler")
        return
    if not isinstance(value, ir.OutputRef):
        return
    target_id = id(value.target)
    if target_id not in state.expr_ids:
        raise WiringError(
            "Cannot reference .out of an expression outside this workflow"
        )
    binding = ctx.visible.get(target_id)
    if binding is None:
        raise WiringError("Cannot reference .out outside current lexical scope")
    if isinstance(binding, _AmbiguousBinding):
        raise WiringError("Ambiguous .out in current lexical scope; wrap with named()")
    state.resolved_refs[site] = ResolvedRef(
        target_static_path=binding.target_static_path,
        scope_depth=binding.scope_depth,
        rel_path=binding.rel_path,
    )


def _merge_bind(outer: _PendingBind, inner: ir.Bind) -> _PendingBind:
    overlap = sorted(set(outer.kwargs) & set(inner.kwargs))
    if overlap:
        raise WiringError(f"Duplicate keyword in nested Bind: {', '.join(overlap)}")
    return _PendingBind(
        args=(*inner.args, *outer.args),
        kwargs=freeze_mapping({**inner.kwargs, **outer.kwargs}, recursive=False),
    )


def _require_no_bind(expr: Expr, pending_bind: _PendingBind) -> None:
    if not pending_bind.is_empty:
        raise WiringError(f"Bind cannot bind onto {type(expr).__name__} entry layer")


def _register_spec(spec: NodeSpec, state: _CompileState) -> None:
    existing = state.node_specs.get(spec.id)
    if existing is not None and existing != spec:
        raise WiringError(
            f"Duplicate node id {spec.id!r} used by distinct NodeSpecs; "
            "pass explicit id= to @node(...)",
            node_name=spec.name,
        )
    state.node_specs[spec.id] = spec


def _export_binding(
    expr: Expr,
    output: _PipeShape,
    binding: _Binding,
    inherited: Mapping[int, _VisibleEntry] = EMPTY_MAP,
) -> _CompileResult:
    if output.kind == "empty":
        return _CompileResult(output=output, exported=inherited)
    exported = {**inherited, id(expr): binding} if inherited else {id(expr): binding}
    return _CompileResult(output=output, exported=exported)


# --- Expression Compilers ---


def _compile_node(
    expr: ir.NodeExpr, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    spec = expr.spec
    segment = ir.node_segment(spec.name)
    leaf_static = (*ctx.static_path, segment)
    leaf_rel = (*ctx.rel_path, segment)
    signature = inspect_signature(spec.fn, node_name=spec.name)
    if ctx.is_entry:
        _validate_partial_bind(signature, spec, ctx.pending_bind)
        mode = (
            PipeMode.DISCARD
            if ctx.allow_entry_discard
            and _has_no_free_params(signature, ctx.pending_bind)
            else PipeMode.NONE
        )
    else:
        min_pos, max_pos, pure_varargs = _remaining_arity(
            signature, spec, ctx.pending_bind
        )
        mode = _select_pipe_mode(spec, ctx.pipe, min_pos, max_pos, pure_varargs)
    _register_spec(spec, state)
    state.pipe_modes[leaf_static] = mode
    output_shape = _PIPE_EMPTY if spec.void else _PIPE_SINGLE
    binding = _Binding(
        target_static_path=leaf_static,
        scope_depth=ctx.scope_depth,
        rel_path=leaf_rel,
    )
    return _export_binding(expr, output_shape, binding)


def _compile_bind(
    expr: ir.Bind, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    for index, arg in enumerate(expr.args):
        _check_bound_value(
            arg, ir.bind_arg_site(ctx.static_path, ctx.bind_depth, index), ctx, state
        )
    for key, value in expr.kwargs.items():
        _check_bound_value(
            value, ir.bind_kw_site(ctx.static_path, ctx.bind_depth, key), ctx, state
        )
    inner_ctx = replace(
        ctx,
        pending_bind=_merge_bind(ctx.pending_bind, expr),
        bind_depth=ctx.bind_depth + 1,
    )
    result = _compile_expr(expr.expr, inner_ctx, state)
    binding = _Binding(
        target_static_path=ctx.static_path,
        scope_depth=ctx.scope_depth,
        rel_path=ctx.rel_path,
    )
    return _export_binding(expr, result.output, binding, result.exported)


def _compile_seq(
    expr: ir.Seq, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    visible: dict[int, _VisibleEntry] = dict(ctx.visible)
    exported: dict[int, _VisibleEntry] = {}
    pipe = ctx.pipe
    for index, step in enumerate(expr.steps):
        step_ctx = ctx.step(
            ir.seq_segment(index),
            is_entry=ctx.is_entry if index == 0 else False,
            pipe=pipe,
            pending_bind=ctx.pending_bind if index == 0 else _NO_BIND,
            visible=visible,
        )
        result = _compile_expr(step, step_ctx, state)
        _merge_visible(visible, result.exported)
        _merge_visible(exported, result.exported)
        pipe = result.output
    return _CompileResult(output=pipe, exported=exported)


def _compile_par(
    expr: ir.Par, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    exported: dict[int, _VisibleEntry] = {}
    for index, branch in enumerate(expr.branches):
        branch_result = _compile_expr(
            branch,
            ctx.step(ir.par_segment(index), allow_entry_discard=True),
            state,
        )
        _merge_visible(exported, branch_result.exported)
    return _CompileResult(
        output=_PipeShape(kind="par", arity=len(expr.branches)),
        exported=exported,
    )


def _require_non_empty_pipe(pipe: _PipeShape, label: str, needed: str) -> None:
    if pipe.kind == "empty":
        raise WiringError(f"{label} requires {needed}, but upstream cleared pipe")
    if pipe.maybe_empty:
        raise WiringError(f"{label} requires {needed}, but upstream pipe may be empty")


def _compile_map(
    expr: ir.Map, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _require_no_bind(expr, ctx.pending_bind)
    if not ctx.is_entry:
        _require_non_empty_pipe(ctx.pipe, "Map", "an iterable input")
    body_ctx = _CompileContext(
        static_path=(*ctx.static_path, ir.PATH_MAP_WILDCARD),
        rel_path=(),
        scope_depth=ctx.scope_depth + 1,
        is_entry=False,
        pipe=_PIPE_SINGLE,
        pending_bind=_NO_BIND,
        visible=ctx.visible,
        in_catch_fallback=ctx.in_catch_fallback,
    )
    _compile_expr(expr.body, body_ctx, state)
    return _CompileResult(output=_PIPE_SINGLE, exported={})


def _compile_route(
    expr: ir.Route, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _require_no_bind(expr, ctx.pending_bind)
    if not ctx.is_entry:
        _require_non_empty_pipe(ctx.pipe, "Route", "a route key")
    branch_base = replace(
        ctx,
        is_entry=False,
        pipe=_PIPE_EMPTY,
        pending_bind=_NO_BIND,
        bind_depth=0,
    )
    outputs = [
        _compile_expr(
            branch, branch_base.step(ir.route_branch_segment(index)), state
        ).output
        for index, (_, branch) in enumerate(expr.branches)
    ]
    if expr.default is not None:
        default_res = _compile_expr(
            expr.default, branch_base.step(ir.PATH_ROUTE_DEFAULT), state
        )
        outputs.append(default_res.output)
    return _CompileResult(output=_merge_outputs(outputs), exported={})


def _compile_catch(
    expr: ir.Catch, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _require_no_bind(expr, ctx.pending_bind)
    primary_res = _compile_expr(expr.primary, ctx.step(ir.PATH_CATCH_TRY), state)
    outputs = [primary_res.output]
    fallback_ctx = replace(
        ctx,
        pending_bind=_NO_BIND,
        in_catch_fallback=True,
        allow_entry_discard=True,
        bind_depth=0,
    )
    for index, (_, handler) in enumerate(expr.handlers):
        handler_res = _compile_expr(
            handler, fallback_ctx.step(ir.catch_handler_segment(index)), state
        )
        outputs.append(handler_res.output)
    if expr.default is not None:
        default_res = _compile_expr(
            expr.default, fallback_ctx.step(ir.PATH_CATCH_DEFAULT), state
        )
        outputs.append(default_res.output)
    return _CompileResult(output=_merge_outputs(outputs), exported={})


def _compile_safe(
    expr: ir.Safe, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _compile_expr(expr.expr, ctx.step(ir.PATH_SAFE), state)
    return _CompileResult(output=_PIPE_SINGLE, exported={})


def _compile_loop(
    expr: ir.Loop, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    loop_body_path = (*ctx.static_path, ir.PATH_LOOP_WILDCARD)
    iter0_ctx = replace(
        ctx,
        static_path=loop_body_path,
        rel_path=(),
        scope_depth=ctx.scope_depth + 1,
        bind_depth=0,
    )
    iter0_result = _compile_expr(expr.body, iter0_ctx, state)
    if expr.max_steps > 1:
        _compile_loop_repeat_entry(
            expr.body,
            loop_body_path,
            iter0_result.output,
            _NO_BIND,
            ctx.static_path,
            state.loop_repeat_modes,
        )
    return _CompileResult(output=iter0_result.output, exported={})


def _compile_named(
    expr: ir.Named, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    segment = ir.named_segment(expr.alias)
    result = _compile_expr(expr.expr, ctx.step(segment), state)
    binding = _Binding(
        target_static_path=(*ctx.static_path, segment),
        scope_depth=ctx.scope_depth,
        rel_path=(*ctx.rel_path, segment),
    )
    return _export_binding(expr, result.output, binding)


def _compile_ext(
    expr: ir.ExtExpr, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _require_no_bind(expr, ctx.pending_bind)
    segment = ir.ext_segment(expr.kind, expr.name)
    state.ext_kinds.add(expr.kind)
    child_overrides: dict[str, Any] = {"pending_bind": _NO_BIND}
    if expr.child_pipe != "inherit":
        child_overrides["is_entry"] = False
        child_overrides["pipe"] = (
            _PIPE_SINGLE if expr.child_pipe == "single" else _PIPE_EMPTY
        )
    for index, child in enumerate(expr.children):
        child_ctx = replace(
            ctx,
            static_path=(*ctx.static_path, segment, ir.ext_child_segment(index)),
            rel_path=(),
            scope_depth=ctx.scope_depth + 1,
            bind_depth=0,
            **child_overrides,
        )
        _compile_expr(child, child_ctx, state)
    output_shape = _PIPE_EMPTY if expr.pipe_out == "empty" else _PIPE_SINGLE
    binding = _Binding(
        target_static_path=(*ctx.static_path, segment),
        scope_depth=ctx.scope_depth,
        rel_path=(*ctx.rel_path, segment),
    )
    return _export_binding(expr, output_shape, binding)


_CompilerFn: TypeAlias = Callable[[Any, _CompileContext, _CompileState], _CompileResult]
_COMPILERS: Final[dict[type[Any], _CompilerFn]] = {
    ir.NodeExpr: _compile_node,
    ir.Bind: _compile_bind,
    ir.Seq: _compile_seq,
    ir.Par: _compile_par,
    ir.Map: _compile_map,
    ir.Route: _compile_route,
    ir.Catch: _compile_catch,
    ir.Safe: _compile_safe,
    ir.Loop: _compile_loop,
    ir.Named: _compile_named,
    ir.ExtExpr: _compile_ext,
}
ensure_exhaustive(_COMPILERS, ir.EXPR_TYPES, "compiler._COMPILERS")


def _compile_expr(
    expr: Expr, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    return _COMPILERS[type(expr)](expr, ctx, state)


# --- Loop Repeat-Iteration Analysis ---


def _repeat_entry_node(
    expr: ir.NodeExpr,
    static_path: StepPath,
    pipe: _PipeShape,
    pending_bind: _PendingBind,
    loop_path: StepPath,
    out_modes: dict[tuple[StepPath, StepPath], PipeMode],
) -> None:
    spec = expr.spec
    leaf_static = (*static_path, ir.node_segment(spec.name))
    min_pos, max_pos, pure_varargs = _remaining_arity(
        inspect_signature(spec.fn, node_name=spec.name), spec, pending_bind
    )
    out_modes[(loop_path, leaf_static)] = _select_pipe_mode(
        spec, pipe, min_pos, max_pos, pure_varargs
    )


def _repeat_entry_par(
    expr: ir.Par,
    static_path: StepPath,
    pipe: _PipeShape,
    pending_bind: _PendingBind,
    loop_path: StepPath,
    out_modes: dict[tuple[StepPath, StepPath], PipeMode],
) -> None:
    for index, branch in enumerate(expr.branches):
        _compile_loop_repeat_entry(
            branch,
            (*static_path, ir.par_segment(index)),
            pipe,
            pending_bind,
            loop_path,
            out_modes,
        )


def _repeat_entry_catch(
    expr: ir.Catch,
    static_path: StepPath,
    pipe: _PipeShape,
    pending_bind: _PendingBind,
    loop_path: StepPath,
    out_modes: dict[tuple[StepPath, StepPath], PipeMode],
) -> None:
    _require_no_bind(expr, pending_bind)
    _compile_loop_repeat_entry(
        expr.primary,
        (*static_path, ir.PATH_CATCH_TRY),
        pipe,
        _NO_BIND,
        loop_path,
        out_modes,
    )
    for index, (_, handler) in enumerate(expr.handlers):
        _compile_loop_repeat_entry(
            handler,
            (*static_path, ir.catch_handler_segment(index)),
            pipe,
            _NO_BIND,
            loop_path,
            out_modes,
        )
    if expr.default is not None:
        _compile_loop_repeat_entry(
            expr.default,
            (*static_path, ir.PATH_CATCH_DEFAULT),
            pipe,
            _NO_BIND,
            loop_path,
            out_modes,
        )


def _repeat_entry_require_input(
    expr: Expr,
    _static_path: StepPath,
    pipe: _PipeShape,
    pending_bind: _PendingBind,
    _loop_path: StepPath,
    _out_modes: dict[tuple[StepPath, StepPath], PipeMode],
) -> None:
    _require_no_bind(expr, pending_bind)
    label = "Map" if isinstance(expr, ir.Map) else "Route"
    needed = "an iterable input" if isinstance(expr, ir.Map) else "a route key"
    _require_non_empty_pipe(pipe, label, needed)


def _repeat_entry_ext(
    expr: ir.ExtExpr,
    static_path: StepPath,
    pipe: _PipeShape,
    pending_bind: _PendingBind,
    loop_path: StepPath,
    out_modes: dict[tuple[StepPath, StepPath], PipeMode],
) -> None:
    _require_no_bind(expr, pending_bind)
    if expr.child_pipe != "inherit":
        return
    segment = ir.ext_segment(expr.kind, expr.name)
    for index, child in enumerate(expr.children):
        _compile_loop_repeat_entry(
            child,
            (*static_path, segment, ir.ext_child_segment(index)),
            pipe,
            _NO_BIND,
            loop_path,
            out_modes,
        )


_RepeatEntryFn: TypeAlias = Callable[
    [
        Any,
        StepPath,
        _PipeShape,
        _PendingBind,
        StepPath,
        dict[tuple[StepPath, StepPath], PipeMode],
    ],
    None,
]
_REPEAT_ENTRY_HANDLERS: Final[dict[type[Any], _RepeatEntryFn]] = {
    ir.NodeExpr: _repeat_entry_node,
    ir.Bind: lambda expr, path, pipe, bind, loop_path, out: _compile_loop_repeat_entry(
        expr.expr, path, pipe, _merge_bind(bind, expr), loop_path, out
    ),
    ir.Seq: lambda expr, path, pipe, bind, loop_path, out: _compile_loop_repeat_entry(
        expr.steps[0], (*path, ir.seq_segment(0)), pipe, bind, loop_path, out
    ),
    ir.Par: _repeat_entry_par,
    ir.Map: _repeat_entry_require_input,
    ir.Route: _repeat_entry_require_input,
    ir.Catch: _repeat_entry_catch,
    ir.Safe: lambda expr, path, pipe, bind, loop_path, out: _compile_loop_repeat_entry(
        expr.expr, (*path, ir.PATH_SAFE), pipe, bind, loop_path, out
    ),
    ir.Loop: lambda expr, path, pipe, bind, loop_path, out: _compile_loop_repeat_entry(
        expr.body, (*path, ir.PATH_LOOP_WILDCARD), pipe, bind, loop_path, out
    ),
    ir.Named: lambda expr, path, pipe, bind, loop_path, out: _compile_loop_repeat_entry(
        expr.expr, (*path, ir.named_segment(expr.alias)), pipe, bind, loop_path, out
    ),
    ir.ExtExpr: _repeat_entry_ext,
}
ensure_exhaustive(
    _REPEAT_ENTRY_HANDLERS, ir.EXPR_TYPES, "compiler._REPEAT_ENTRY_HANDLERS"
)


def _compile_loop_repeat_entry(
    expr: Expr,
    static_path: StepPath,
    pipe: _PipeShape,
    pending_bind: _PendingBind,
    loop_path: StepPath,
    out_modes: dict[tuple[StepPath, StepPath], PipeMode],
) -> None:
    _REPEAT_ENTRY_HANDLERS[type(expr)](
        expr, static_path, pipe, pending_bind, loop_path, out_modes
    )


# --- Entry Point ---


def compile_flow(expr: Expr) -> CompiledFlow:
    """Statically validate and compile ``expr`` into a frozen :class:`CompiledFlow`."""
    expr_ids = frozenset(id(node) for node in ir.walk_expr(expr))
    state = _CompileState(expr_ids=expr_ids)
    root_ctx = _CompileContext(
        static_path=(),
        rel_path=(),
        scope_depth=0,
        is_entry=True,
        pipe=_PIPE_EMPTY,
        pending_bind=_NO_BIND,
        visible={},
        in_catch_fallback=False,
    )
    _compile_expr(expr, root_ctx, state)
    retained_paths = frozenset(
        ref.target_static_path for ref in state.resolved_refs.values()
    )
    return CompiledFlow(
        expr=expr,
        topology_digest=ir.topology_digest(expr),
        node_specs=freeze_mapping(state.node_specs),
        pipe_modes=freeze_mapping(state.pipe_modes),
        loop_repeat_modes=freeze_mapping(state.loop_repeat_modes),
        resolved_refs=freeze_mapping(state.resolved_refs),
        retained_paths=retained_paths,
        ext_kinds=frozenset(state.ext_kinds),
    )
