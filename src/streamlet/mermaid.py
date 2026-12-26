"""Mermaid flowchart renderer for Streamlet v3 AST expressions.

This L1 microkernel module depends only on ``streamlet.ast`` and the Python
standard library. Node identifiers are derived deterministically from canonical
``step_path`` values so diagrams stay stable across runs and processes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final, TypeAlias

from streamlet.ast import (
    PATH_CATCH_DEFAULT,
    PATH_CATCH_TRY,
    PATH_ROUTE_DECISION,
    PATH_ROUTE_DEFAULT,
    PATH_SAFE,
    Bind,
    Catch,
    Expr,
    Loop,
    Map,
    Named,
    NodeExpr,
    OutputRef,
    Par,
    Route,
    Safe,
    Seq,
    StepPath,
    Wait,
    catch_handler_segment,
    format_step_path,
    loop_segment,
    map_segment,
    named_segment,
    node_segment,
    par_segment,
    route_branch_segment,
    seq_segment,
    wait_segment,
)

__all__ = ["render_mermaid"]

_VALID_DIRECTIONS: Final[frozenset[str]] = frozenset({"LR", "RL", "TB", "TD", "BT"})

_Endpoints = tuple[tuple[str, ...], tuple[str, ...]]


def _escape_label(text: str) -> str:
    """Escape text for safe inclusion inside quoted Mermaid labels."""
    escaped = text.replace("&", "&amp;")
    escaped = escaped.replace('"', "&quot;")
    escaped = escaped.replace("<", "&lt;")
    escaped = escaped.replace(">", "&gt;")
    return escaped.replace("\r", " ").replace("\n", " ")


def _mermaid_id(path: StepPath, suffix: str = "") -> str:
    """Derive a deterministic, keyword-safe Mermaid node ID from ``step_path``."""
    canonical = format_step_path(path)
    key = canonical if not suffix else f"{canonical}#{suffix}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return f"n_{digest}"


@dataclass(slots=True)
class _RenderState:
    """Mutable rendering accumulator scoped to a single :func:`render_mermaid` call."""

    lines: list[str]
    indent: int = 1
    expr_exits: dict[int, tuple[str, ...]] = field(default_factory=dict)
    deferred_refs: list[tuple[Expr, tuple[str, ...], str]] = field(default_factory=list)

    def emit(self, line: str) -> None:
        """Append an indented Mermaid statement."""
        prefix = "    " * self.indent
        self.lines.append(f"{prefix}{line}")

    def connect(
        self,
        sources: tuple[str, ...],
        targets: tuple[str, ...],
        *,
        label: str | None = None,
        dashed: bool = False,
    ) -> None:
        """Emit edges from every source node ID to every target node ID."""
        arrow = "-.->" if dashed else "-->"
        edge = arrow if label is None else f'{arrow}|"{_escape_label(label)}"|'
        for src in sources:
            for dst in targets:
                self.emit(f"{src} {edge} {dst}")


def _render_node(expr: NodeExpr, path: StepPath, state: _RenderState) -> _Endpoints:
    node_path = (*path, node_segment(expr.spec.name))
    nid = _mermaid_id(node_path)
    label = f"{expr.spec.name} (void)" if expr.spec.void else expr.spec.name
    state.emit(f'{nid}["{_escape_label(label)}"]')
    return (nid,), (nid,)


def _render_bind(expr: Bind, path: StepPath, state: _RenderState) -> _Endpoints:
    entries, exits = _render_expr(expr.expr, path, state)
    for arg in expr.args:
        if isinstance(arg, OutputRef):
            state.deferred_refs.append((arg.target, entries, ".out"))
    for key in sorted(expr.kwargs):
        val = expr.kwargs[key]
        if isinstance(val, OutputRef):
            state.deferred_refs.append((val.target, entries, f"{key}=.out"))
    return entries, exits


def _render_seq(expr: Seq, path: StepPath, state: _RenderState) -> _Endpoints:
    first_entries: tuple[str, ...] = ()
    prev_exits: tuple[str, ...] = ()
    for idx, step in enumerate(expr.steps):
        entries, exits = _render_expr(step, (*path, seq_segment(idx)), state)
        if idx == 0:
            first_entries = entries
        else:
            state.connect(prev_exits, entries)
        prev_exits = exits
    return first_entries, prev_exits


def _render_par(expr: Par, path: StepPath, state: _RenderState) -> _Endpoints:
    fork_id = _mermaid_id(path, "par_fork")
    join_id = _mermaid_id(path, "par_join")
    state.emit(f'{fork_id}(["par"])')
    state.emit(f'{join_id}(["join"])')
    for idx, branch in enumerate(expr.branches):
        entries, exits = _render_expr(branch, (*path, par_segment(idx)), state)
        state.connect((fork_id,), entries)
        state.connect(exits, (join_id,))
    return (fork_id,), (join_id,)


def _render_map(expr: Map, path: StepPath, state: _RenderState) -> _Endpoints:
    sg_id = _mermaid_id(path, "map")
    state.emit(f'subgraph {sg_id}["map"]')
    state.indent += 1
    entries, exits = _render_expr(expr.body, (*path, map_segment(0)), state)
    state.indent -= 1
    state.emit("end")
    return entries, exits


def _render_route(expr: Route, path: StepPath, state: _RenderState) -> _Endpoints:
    dec_id = _mermaid_id((*path, PATH_ROUTE_DECISION))
    state.emit(f'{dec_id}{{"route"}}')
    all_exits: list[str] = []
    for idx, (key, branch) in enumerate(expr.branches):
        entries, exits = _render_expr(branch, (*path, route_branch_segment(idx)), state)
        state.connect((dec_id,), entries, label=str(key))
        all_exits.extend(exits)
    if expr.default is not None:
        entries, exits = _render_expr(expr.default, (*path, PATH_ROUTE_DEFAULT), state)
        state.connect((dec_id,), entries, label="default")
        all_exits.extend(exits)
    return (dec_id,), tuple(all_exits)


def _render_catch(expr: Catch, path: StepPath, state: _RenderState) -> _Endpoints:
    primary_entries, primary_exits = _render_expr(
        expr.primary, (*path, PATH_CATCH_TRY), state
    )
    all_exits = list(primary_exits)
    for idx, (exc_type, handler) in enumerate(expr.handlers):
        entries, exits = _render_expr(
            handler, (*path, catch_handler_segment(idx)), state
        )
        state.connect(primary_exits, entries, label=exc_type.__name__, dashed=True)
        all_exits.extend(exits)
    if expr.default is not None:
        entries, exits = _render_expr(expr.default, (*path, PATH_CATCH_DEFAULT), state)
        state.connect(primary_exits, entries, label="catch *", dashed=True)
        all_exits.extend(exits)
    return primary_entries, tuple(all_exits)


def _render_safe(expr: Safe, path: StepPath, state: _RenderState) -> _Endpoints:
    sg_id = _mermaid_id(path, "safe")
    state.emit(f'subgraph {sg_id}["safe"]')
    state.indent += 1
    entries, exits = _render_expr(expr.expr, (*path, PATH_SAFE), state)
    state.indent -= 1
    state.emit("end")
    return entries, exits


def _render_loop(expr: Loop, path: StepPath, state: _RenderState) -> _Endpoints:
    sg_id = _mermaid_id(path, "loop")
    if expr.until is None:
        label = f"loop (max={expr.max_steps})"
    else:
        pred_name = getattr(expr.until, "__name__", "predicate")
        label = f"loop (max={expr.max_steps}, until={pred_name})"
    state.emit(f'subgraph {sg_id}["{_escape_label(label)}"]')
    state.indent += 1
    entries, exits = _render_expr(expr.body, (*path, loop_segment(0)), state)
    state.connect(exits, entries, label="next", dashed=True)
    state.indent -= 1
    state.emit("end")
    return entries, exits


def _render_wait(expr: Wait, path: StepPath, state: _RenderState) -> _Endpoints:
    wait_path = (*path, wait_segment(expr.key))
    wid = _mermaid_id(wait_path)
    state.emit(f'{wid}(["wait: {_escape_label(expr.key)}"])')
    return (wid,), (wid,)


def _render_named(expr: Named, path: StepPath, state: _RenderState) -> _Endpoints:
    sg_id = _mermaid_id(path, f"named:{expr.alias}")
    state.emit(f'subgraph {sg_id}["{_escape_label(expr.alias)}"]')
    state.indent += 1
    entries, exits = _render_expr(expr.expr, (*path, named_segment(expr.alias)), state)
    state.indent -= 1
    state.emit("end")
    return entries, exits


_RendererFn: TypeAlias = Callable[[Any, StepPath, _RenderState], _Endpoints]

_RENDERERS: Final[dict[type[Any], _RendererFn]] = {
    NodeExpr: _render_node,
    Bind: _render_bind,
    Seq: _render_seq,
    Par: _render_par,
    Map: _render_map,
    Route: _render_route,
    Catch: _render_catch,
    Safe: _render_safe,
    Loop: _render_loop,
    Wait: _render_wait,
    Named: _render_named,
}


def _render_expr(expr: Expr, path: StepPath, state: _RenderState) -> _Endpoints:
    entries, exits = _RENDERERS[type(expr)](expr, path, state)
    state.expr_exits[id(expr)] = exits
    return entries, exits


def render_mermaid(expr: Expr, *, direction: str = "LR") -> str:
    """Render an AST expression as a deterministic Mermaid flowchart.

    Args:
        expr: Root AST expression to render.
        direction: Mermaid flowchart layout direction (``"LR"``, ``"RL"``,
            ``"TB"``, ``"TD"``, or ``"BT"``). Defaults to ``"LR"``.

    Returns:
        Multi-line Mermaid flowchart definition string.

    Raises:
        ValueError: If ``direction`` is not a supported Mermaid direction.
    """
    if direction not in _VALID_DIRECTIONS:
        raise ValueError(
            f"Unsupported Mermaid direction {direction!r}; "
            f"expected one of {sorted(_VALID_DIRECTIONS)}"
        )
    state = _RenderState(lines=[f"flowchart {direction}"])
    _render_expr(expr, (), state)
    for target_expr, dst_entries, label in state.deferred_refs:
        src_exits = state.expr_exits.get(id(target_expr))
        if src_exits:
            state.connect(src_exits, dst_entries, label=label, dashed=True)
    return "\n".join(state.lines)
