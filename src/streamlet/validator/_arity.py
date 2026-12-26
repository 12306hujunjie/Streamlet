"""Signature arity resolution, ``Bind`` validation, and ``.out`` scope checks."""

from __future__ import annotations

import inspect
from types import MappingProxyType
from typing import Any

from streamlet.ast import Bind, Error, Expr, NodeSpec, OutputRef
from streamlet.exceptions import WiringError
from streamlet.validator._models import (
    CompileCtx,
    CompileState,
    PendingBind,
    PipeMode,
    PipeShape,
    ResolvedRef,
)

__all__ = [
    "check_bound_value",
    "compute_remaining_arity",
    "merge_pending_bind",
    "require_no_bind",
    "select_pipe_mode",
    "validate_partial_bind",
]


def validate_partial_bind(
    sig: inspect.Signature,
    spec: NodeSpec,
    bind: PendingBind,
) -> None:
    """Validate that ``bind`` arguments match ``spec``'s signature partially."""
    try:
        sig.bind_partial(*bind.args, **bind.kwargs)
    except TypeError as exc:
        raise WiringError(
            f"Invalid argument binding for node {spec.id!r}: {exc}"
        ) from exc


def compute_remaining_arity(
    sig: inspect.Signature,
    spec: NodeSpec,
    bind: PendingBind,
) -> tuple[int, int | None]:
    """Return ``(min_pos, max_pos)`` remaining positional arguments for ``spec``."""
    validate_partial_bind(sig, spec, bind)
    params = list(sig.parameters.values())
    pos_params = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_var_pos = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)

    for p in params:
        if (
            p.kind is inspect.Parameter.KEYWORD_ONLY
            and p.default is inspect.Parameter.empty
            and p.name not in bind.kwargs
        ):
            raise WiringError(
                f"Node {spec.id!r} requires unbound keyword-only parameter {p.name!r}"
            )

    rem_pos = pos_params[len(bind.args) :]
    free_pos: list[inspect.Parameter] = []
    blocked = False
    for p in rem_pos:
        if p.name in bind.kwargs:
            blocked = True
        elif blocked:
            if p.default is inspect.Parameter.empty:
                raise WiringError(
                    f"Node {spec.id!r} parameter {p.name!r} cannot be filled "
                    "positionally after a preceding keyword-bound parameter"
                )
        else:
            free_pos.append(p)

    min_pos = sum(1 for p in free_pos if p.default is inspect.Parameter.empty)
    max_pos = None if (has_var_pos and not blocked) else len(free_pos)
    return min_pos, max_pos


def _accepts_arity(arity: int, min_pos: int, max_pos: int | None) -> bool:
    return arity >= min_pos and (max_pos is None or arity <= max_pos)


def select_pipe_mode(
    spec: NodeSpec,
    pipe: PipeShape,
    min_pos: int,
    max_pos: int | None,
) -> PipeMode:
    """Resolve the static :class:`PipeMode` for a non-entry node invocation."""
    if pipe.kind == "empty":
        if min_pos > 0:
            raise WiringError(
                f"Node {spec.id!r} requires at least {min_pos} positional "
                "argument(s), but upstream cleared the pipeline"
            )
        return PipeMode.NONE

    if max_pos == 0:
        return PipeMode.DISCARD

    if pipe.kind == "par":
        if _accepts_arity(pipe.arity, min_pos, max_pos):
            return PipeMode.UNPACK_PAR
        if _accepts_arity(1, min_pos, max_pos):
            return PipeMode.SINGLE
        raise WiringError(
            f"Node {spec.id!r} cannot accept Par output of arity {pipe.arity} "
            f"(accepts {min_pos}..{max_pos} positional argument(s))"
        )

    if _accepts_arity(1, min_pos, max_pos):
        return PipeMode.SINGLE
    raise WiringError(
        f"Node {spec.id!r} cannot accept single piped value "
        f"(requires at least {min_pos} positional argument(s))"
    )


def check_bound_value(
    value: Any,
    ctx: CompileCtx,
    state: CompileState,
) -> None:
    """Validate ``Error`` sentinel placement and lexical ``OutputRef`` scoping."""
    if value is Error:
        if not ctx.in_catch_fallback:
            raise WiringError(
                "Error sentinel can only be used inside a Catch handler or fallback"
            )
        return
    if not isinstance(value, OutputRef):
        return
    target = value.target
    target_id = id(target)
    occurrences = state.expr_counts.get(target_id, 0)
    if occurrences == 0:
        raise WiringError(
            "Cannot reference .out of an expression that is not part of this workflow"
        )
    if occurrences > 1:
        raise WiringError(
            "Ambiguous .out reference: target AST node appears "
            f"{occurrences} times in this workflow; wrap occurrences with "
            "named() to disambiguate"
        )
    binding = ctx.visible.get(target_id)
    if binding is None:
        raise WiringError(
            "Cannot reference .out of a target outside the current lexical scope "
            "(target may be downstream, in a sibling branch, or inside "
            "Map/Loop/Route/Catch/Safe)"
        )
    state.resolved_refs[target_id] = ResolvedRef(
        target_expr_id=target_id,
        scope_depth=binding.scope_depth,
        rel_path=binding.rel_path,
    )


def merge_pending_bind(outer: PendingBind, inner: Bind) -> PendingBind:
    """Merge nested ``Bind`` arguments, rejecting duplicate keyword parameters."""
    overlap = sorted(set(outer.kwargs) & set(inner.kwargs))
    if overlap:
        raise WiringError(
            f"Duplicate keyword argument binding in nested Bind: {', '.join(overlap)}"
        )
    return PendingBind(
        args=(*inner.args, *outer.args),
        kwargs=MappingProxyType({**inner.kwargs, **outer.kwargs}),
    )


def require_no_bind(expr: Expr, ctx: CompileCtx) -> None:
    """Reject non-empty ``Bind`` wrappers over non-bindable control constructs."""
    if not ctx.pending_bind.is_empty:
        raise WiringError(
            f"Bind cannot bind arguments onto {type(expr).__name__} entry layer"
        )
