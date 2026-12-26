"""Zero-reflection static Flow IR compiler and portability checker."""

from __future__ import annotations

import inspect
import pickle  # nosec B403
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Final, Literal, TypeAlias

from streamlet import ir
from streamlet.exceptions import WiringError
from streamlet.ir import Expr, NodeSpec, StepPath

__all__ = [
    "CompiledFlow",
    "PipeMode",
    "ResolvedRef",
    "compile_flow",
    "to_static_path",
    "validate_portable",
]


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
    """Frozen, pickle-safe compilation artifact consumed by runners and compilers."""

    expr: Expr
    topology_digest: str
    node_specs: Mapping[str, NodeSpec]
    pipe_modes: Mapping[StepPath, PipeMode]
    loop_repeat_modes: Mapping[tuple[StepPath, StepPath], PipeMode]
    resolved_refs: Mapping[StepPath, ResolvedRef]
    retained_paths: frozenset[StepPath]
    entry_paths: frozenset[StepPath]
    ext_kinds: frozenset[str]
    tags: frozenset[str]


@dataclass(frozen=True, slots=True)
class _PipeShape:
    kind: Literal["empty", "single", "par"]
    arity: int = 0


_PIPE_EMPTY: Final[_PipeShape] = _PipeShape(kind="empty", arity=0)
_PIPE_SINGLE: Final[_PipeShape] = _PipeShape(kind="single", arity=1)


@dataclass(frozen=True, slots=True)
class _PendingBind:
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = ir.EMPTY_MAPPING

    @property
    def is_empty(self) -> bool:
        return not self.args and not self.kwargs


_NO_BIND: Final[_PendingBind] = _PendingBind()


@dataclass(frozen=True, slots=True)
class _Binding:
    target_static_path: StepPath
    scope_depth: int
    rel_path: StepPath


@dataclass(frozen=True, slots=True)
class _CompileContext:
    static_path: StepPath
    rel_path: StepPath
    scope_depth: int
    is_entry: bool
    pipe: _PipeShape
    pending_bind: _PendingBind
    visible: Mapping[int, _Binding]
    in_catch_fallback: bool
    repeat_loop_path: StepPath | None = None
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
    expr_counts: dict[int, int]
    node_specs: dict[str, NodeSpec] = field(default_factory=dict)
    pipe_modes: dict[StepPath, PipeMode] = field(default_factory=dict)
    loop_repeat_modes: dict[tuple[StepPath, StepPath], PipeMode] = field(
        default_factory=dict
    )
    resolved_refs: dict[StepPath, ResolvedRef] = field(default_factory=dict)
    entry_paths: set[StepPath] = field(default_factory=set)
    ext_kinds: set[str] = field(default_factory=set)
    tags: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _CompileResult:
    output: _PipeShape
    exported: Mapping[int, _Binding]


def _normalize_segment(segment: str) -> str:
    if len(segment) > 1 and segment[1:].isdigit():
        if segment[0] == "m":
            return ir.PATH_MAP_WILDCARD
        if segment[0] == "i":
            return ir.PATH_LOOP_WILDCARD
    return segment


def to_static_path(path: StepPath) -> StepPath:
    """Normalize dynamic ``m{i}`` / ``i{i}`` segments into ``m*`` / ``i*`` wildcards."""
    return tuple(_normalize_segment(segment) for segment in path)


def _merge_outputs(outputs: list[_PipeShape]) -> _PipeShape:
    if not outputs or all(shape.kind == "empty" for shape in outputs):
        return _PIPE_EMPTY
    if (
        all(shape.kind == "par" for shape in outputs)
        and len({shape.arity for shape in outputs}) == 1
    ):
        return outputs[0]
    return _PIPE_SINGLE


_POSITIONAL_KINDS: Final[tuple[inspect._ParameterKind, ...]] = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


def _validate_partial_bind(
    signature: inspect.Signature, spec: NodeSpec, bind: _PendingBind
) -> None:
    try:
        signature.bind_partial(*bind.args, **bind.kwargs)
    except TypeError as exc:
        raise WiringError(
            f"Invalid binding for {spec.id!r}: {exc}", node_name=spec.name
        ) from exc


def _check_required_kwonly(
    params: list[inspect.Parameter], spec: NodeSpec, bind: _PendingBind
) -> None:
    for param in params:
        if (
            param.kind is inspect.Parameter.KEYWORD_ONLY
            and param.default is inspect.Parameter.empty
            and param.name not in bind.kwargs
        ):
            raise WiringError(
                f"Node {spec.id!r} missing kwonly {param.name!r}",
                node_name=spec.name,
            )


def _find_free_positional(
    params: list[inspect.Parameter], spec: NodeSpec, bind: _PendingBind
) -> tuple[list[inspect.Parameter], bool]:
    positional = [param for param in params if param.kind in _POSITIONAL_KINDS]
    free: list[inspect.Parameter] = []
    blocked = False
    for param in positional[len(bind.args) :]:
        if param.name in bind.kwargs:
            blocked = True
        elif blocked:
            if param.default is inspect.Parameter.empty:
                raise WiringError(
                    f"Node {spec.id!r} param {param.name!r} blocked by kwarg",
                    node_name=spec.name,
                )
        else:
            free.append(param)
    return free, blocked


def _remaining_arity(
    signature: inspect.Signature, spec: NodeSpec, bind: _PendingBind
) -> tuple[int, int | None]:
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
    return min_positional, max_positional


def _arity_fits(arity: int, min_pos: int, max_pos: int | None) -> bool:
    return arity >= min_pos and (max_pos is None or arity <= max_pos)


def _select_pipe_mode(
    spec: NodeSpec, pipe: _PipeShape, min_pos: int, max_pos: int | None
) -> PipeMode:
    if pipe.kind == "empty":
        if min_pos > 0:
            raise WiringError(
                f"Node {spec.id!r} needs {min_pos} arg(s); empty pipe",
                node_name=spec.name,
            )
        return PipeMode.NONE
    if max_pos == 0:
        return PipeMode.DISCARD
    if pipe.kind == "par":
        if _arity_fits(pipe.arity, min_pos, max_pos):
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
    occurrences = state.expr_counts.get(target_id, 0)
    if occurrences == 0:
        raise WiringError(
            "Cannot reference .out of an expression outside this workflow"
        )
    if occurrences > 1:
        raise WiringError(
            f"Ambiguous .out ({occurrences} occurrences); wrap with named()"
        )
    binding = ctx.visible.get(target_id)
    if binding is None:
        raise WiringError("Cannot reference .out outside current lexical scope")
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
        kwargs=ir.freeze_mapping({**inner.kwargs, **outer.kwargs}, recursive=False),
    )


def _require_no_bind(expr: Expr, ctx: _CompileContext) -> None:
    if not ctx.pending_bind.is_empty:
        raise WiringError(f"Bind cannot bind onto {type(expr).__name__} entry layer")


def _register_spec(spec: NodeSpec, state: _CompileState) -> None:
    existing = state.node_specs.get(spec.id)
    if existing is not None and existing != spec:
        raise WiringError(
            f"Duplicate node id {spec.id!r} used by distinct NodeSpecs",
            node_name=spec.name,
        )
    state.node_specs[spec.id] = spec
    state.tags.update(spec.tags)


def _compile_node(
    expr: ir.NodeExpr, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    spec = expr.spec
    segment = ir.node_segment(spec.name)
    leaf_static = (*ctx.static_path, segment)
    leaf_rel = (*ctx.rel_path, segment)
    signature = ir.inspect_signature(spec.fn)
    if ctx.is_entry:
        _validate_partial_bind(signature, spec, ctx.pending_bind)
        mode = PipeMode.NONE
    else:
        min_pos, max_pos = _remaining_arity(signature, spec, ctx.pending_bind)
        mode = _select_pipe_mode(spec, ctx.pipe, min_pos, max_pos)
    if ctx.repeat_loop_path is not None:
        state.loop_repeat_modes[(ctx.repeat_loop_path, leaf_static)] = mode
    else:
        _register_spec(spec, state)
        state.pipe_modes[leaf_static] = mode
        if ctx.is_entry:
            state.entry_paths.add(leaf_static)
    output_shape = _PIPE_EMPTY if spec.void else _PIPE_SINGLE
    binding = _Binding(
        target_static_path=leaf_static,
        scope_depth=ctx.scope_depth,
        rel_path=leaf_rel,
    )
    return _CompileResult(output=output_shape, exported={id(expr): binding})


def _compile_bind(
    expr: ir.Bind, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    if ctx.repeat_loop_path is None:
        prefix = (*ctx.static_path, *("$bind",) * ctx.bind_depth)
        for index, arg in enumerate(expr.args):
            _check_bound_value(arg, (*prefix, f"$arg[{index}]"), ctx, state)
        for key, value in expr.kwargs.items():
            _check_bound_value(value, (*prefix, f"$kw[{key}]"), ctx, state)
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
    return _CompileResult(
        output=result.output,
        exported={**result.exported, id(expr): binding},
    )


def _compile_seq(
    expr: ir.Seq, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    visible = dict(ctx.visible)
    exported: dict[int, _Binding] = {}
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
        visible.update(result.exported)
        exported.update(result.exported)
        pipe = result.output
        if ctx.repeat_loop_path is not None:
            break
    return _CompileResult(output=pipe, exported=exported)


def _compile_par(
    expr: ir.Par, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    exported: dict[int, _Binding] = {}
    for index, branch in enumerate(expr.branches):
        branch_result = _compile_expr(branch, ctx.step(ir.par_segment(index)), state)
        exported.update(branch_result.exported)
    return _CompileResult(
        output=_PipeShape(kind="par", arity=len(expr.branches)),
        exported=exported,
    )


def _compile_map(
    expr: ir.Map, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _require_no_bind(expr, ctx)
    if not ctx.is_entry and ctx.pipe.kind == "empty":
        raise WiringError("Map requires an iterable input, but upstream cleared pipe")
    if ctx.repeat_loop_path is None:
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
    _require_no_bind(expr, ctx)
    if not ctx.is_entry and ctx.pipe.kind == "empty":
        raise WiringError("Route requires a route key, but upstream cleared pipe")
    if ctx.repeat_loop_path is not None:
        return _CompileResult(output=_PIPE_SINGLE, exported={})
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
    _require_no_bind(expr, ctx)
    primary_res = _compile_expr(expr.primary, ctx.step(ir.PATH_CATCH_TRY), state)
    outputs = [primary_res.output]
    fallback_ctx = replace(
        ctx,
        pending_bind=_NO_BIND,
        in_catch_fallback=True,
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
    if expr.max_steps > 1 and ctx.repeat_loop_path is None:
        repeat_ctx = replace(
            iter0_ctx,
            is_entry=False,
            pipe=iter0_result.output,
            pending_bind=_NO_BIND,
            repeat_loop_path=ctx.static_path,
        )
        _compile_expr(expr.body, repeat_ctx, state)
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
    return _CompileResult(
        output=result.output,
        exported={**result.exported, id(expr): binding},
    )


def _compile_ext(
    expr: ir.ExtExpr, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    _require_no_bind(expr, ctx)
    segment = ir.ext_segment(expr.kind, expr.name)
    state.ext_kinds.add(expr.kind)
    child_overrides: dict[str, Any] = {"pending_bind": _NO_BIND}
    if expr.child_pipe != "inherit":
        child_overrides["is_entry"] = False
        child_overrides["pipe"] = (
            _PIPE_SINGLE if expr.child_pipe == "single" else _PIPE_EMPTY
        )
    for index, child in enumerate(expr.children):
        _compile_expr(child, ctx.step(segment, f"c{index}", **child_overrides), state)
    output_shape = _PIPE_EMPTY if expr.pipe_out == "empty" else _PIPE_SINGLE
    binding = _Binding(
        target_static_path=(*ctx.static_path, segment),
        scope_depth=ctx.scope_depth,
        rel_path=(*ctx.rel_path, segment),
    )
    return _CompileResult(output=output_shape, exported={id(expr): binding})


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


def _compile_expr(
    expr: Expr, ctx: _CompileContext, state: _CompileState
) -> _CompileResult:
    return _COMPILERS[type(expr)](expr, ctx, state)


def compile_flow(expr: Expr) -> CompiledFlow:
    """Statically validate and compile ``expr`` into a frozen :class:`CompiledFlow`."""
    expr_counts: dict[int, int] = {}
    for node in ir.walk_expr(expr):
        expr_counts[id(node)] = expr_counts.get(id(node), 0) + 1
    state = _CompileState(expr_counts=expr_counts)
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
        node_specs=ir.freeze_mapping(state.node_specs),
        pipe_modes=ir.freeze_mapping(state.pipe_modes),
        loop_repeat_modes=ir.freeze_mapping(state.loop_repeat_modes),
        resolved_refs=ir.freeze_mapping(state.resolved_refs),
        retained_paths=retained_paths,
        entry_paths=frozenset(state.entry_paths),
        ext_kinds=frozenset(state.ext_kinds),
        tags=frozenset(state.tags),
    )


def _callable_origin(fn: Callable[..., Any]) -> tuple[str, str]:
    module = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if isinstance(module, str) and isinstance(qualname, str):
        return module, qualname
    fn_type = type(fn)
    return fn_type.__module__, fn_type.__qualname__


def _check_portable_exceptions(
    exc_types: tuple[type[BaseException], ...],
    label: str,
    node_name: str | None = None,
) -> None:
    for exc_type in exc_types:
        if "<locals>" in exc_type.__qualname__:
            raise WiringError(
                f"{label} uses local exception {exc_type.__qualname__!r}",
                node_name=node_name,
            )


def _check_pickleable(
    fn: Callable[..., Any],
    label: str,
    node_name: str | None = None,
) -> None:
    if inspect.ismethod(fn) and not isinstance(fn.__self__, type):
        raise WiringError(
            f"{label} uses bound instance method {fn!r}", node_name=node_name
        )
    if inspect.isfunction(fn) or inspect.isbuiltin(fn):
        return
    try:
        pickle.dumps(fn)
    except Exception as exc:
        raise WiringError(
            f"{label} is not pickleable: {exc}", node_name=node_name
        ) from exc


def _validate_portable_node(
    spec: NodeSpec, seen: dict[str, Callable[..., Any]]
) -> None:
    if spec.id in seen and seen[spec.id] is not spec.fn:
        raise WiringError(f"Duplicate node id {spec.id!r}", node_name=spec.name)
    seen[spec.id] = spec.fn
    _check_pickleable(spec.fn, f"Node {spec.id!r}", spec.name)
    module, qualname = _callable_origin(spec.fn)
    if "<locals>" in qualname or "<lambda>" in qualname:
        raise WiringError(
            f"Node {spec.id!r} uses non-portable {qualname!r}",
            node_name=spec.name,
        )
    if module == "__main__" and spec.id.startswith("__main__."):
        raise WiringError(
            f"Node {spec.id!r} in '__main__' needs id=",
            node_name=spec.name,
        )
    if spec.retry is not None:
        _check_portable_exceptions(
            spec.retry.retry_on, f"Node {spec.id!r} retry_on", spec.name
        )


def validate_portable(target: Expr | CompiledFlow) -> None:
    """Verify that ``target`` is safe for cross-process / distributed execution."""
    root = target.expr if isinstance(target, CompiledFlow) else target
    seen: dict[str, Callable[..., Any]] = {}
    for node in ir.walk_expr(root):
        if isinstance(node, ir.NodeExpr):
            _validate_portable_node(node.spec, seen)
        elif isinstance(node, ir.Loop) and node.until is not None:
            _check_pickleable(node.until, "Loop until predicate")
            module, qualname = _callable_origin(node.until)
            if "<lambda>" in qualname or "<locals>" in qualname or module == "__main__":
                raise WiringError(
                    f"Loop until predicate {module}.{qualname} is not portable"
                )
        elif isinstance(node, ir.Catch):
            for exc_types, _ in node.handlers:
                _check_portable_exceptions(exc_types, "Catch handler")
