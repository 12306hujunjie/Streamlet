"""Deterministic Mermaid flowchart compiler implementing :class:`FlowCompiler`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final, Literal, TypeAlias, cast, get_args

from streamlet import ir
from streamlet._primitives import ensure_exhaustive
from streamlet._route_key import format_route_key
from streamlet.compiler import CompiledFlow
from streamlet.exceptions import WiringError
from streamlet.ir import Expr

__all__ = ["MermaidCompiler", "MermaidDirection", "render_mermaid"]

MermaidDirection: TypeAlias = Literal["LR", "RL", "TB", "TD", "BT"]
_VALID_DIRECTIONS: Final[frozenset[str]] = frozenset(get_args(MermaidDirection))


def _validate_direction(direction: str) -> MermaidDirection:
    if not isinstance(direction, str) or direction not in _VALID_DIRECTIONS:
        options = sorted(_VALID_DIRECTIONS)
        raise WiringError(
            f"Unsupported Mermaid direction {direction!r}; expected {options}"
        )
    return cast(MermaidDirection, direction)


def _escape_label(text: str) -> str:
    escaped = text
    for old, new in (
        ('"', "#quot;"),
        ("<", "#lt;"),
        (">", "#gt;"),
        ("\r", " "),
        ("\n", " "),
        ("\u2028", " "),
        ("\u2029", " "),
        ("\x85", " "),
        ("\x0b", " "),
        ("\x0c", " "),
        ("\x1c", " "),
        ("\x1d", " "),
        ("\x1e", " "),
        ("|", "#124;"),
        ("%%", "#37;#37;"),
    ):
        escaped = escaped.replace(old, new)
    return escaped


@dataclass(slots=True)
class _DiagramBuilder:
    counter: int = 0
    lines: list[str] = field(default_factory=list)

    def next_id(self, prefix: str = "n") -> str:
        self.counter += 1
        return f"{prefix}{self.counter}"

    def add(self, line: str) -> None:
        self.lines.append(line)

    def edge(
        self,
        source: str,
        target: str,
        *,
        label: str | None = None,
        dashed: bool = False,
    ) -> None:
        arrow = "-.->" if dashed else "-->"
        label_part = f'|"{_escape_label(label)}"|' if label else ""
        self.add(f"    {source} {arrow}{label_part} {target}")


_Endpoints: TypeAlias = tuple[str, tuple[str, ...]]
_RenderFn: TypeAlias = Callable[[Any, _DiagramBuilder], _Endpoints]


def _render_node(expr: ir.NodeExpr, builder: _DiagramBuilder) -> _Endpoints:
    node_id = builder.next_id("node")
    markers = [f"@{tag}" for tag in sorted(expr.spec.tags)]
    if expr.spec.void:
        markers.append("void")
    suffix = f" [{' '.join(markers)}]" if markers else ""
    label = _escape_label(f"{expr.spec.name}{suffix}")
    builder.add(f'    {node_id}["{label}"]')
    return node_id, (node_id,)


def _render_seq(expr: ir.Seq, builder: _DiagramBuilder) -> _Endpoints:
    first_entry, prev_exits = _render_expr(expr.steps[0], builder)
    for step in expr.steps[1:]:
        entry, exits = _render_expr(step, builder)
        for prev_exit in prev_exits:
            builder.edge(prev_exit, entry)
        prev_exits = exits
    return first_entry, prev_exits


def _render_par(expr: ir.Par, builder: _DiagramBuilder) -> _Endpoints:
    fork_id = builder.next_id("par")
    join_id = builder.next_id("join")
    builder.add(f'    {fork_id}{{"parallel ({len(expr.branches)})"}}')
    builder.add(f'    {join_id}(("tuple"))')
    for index, branch in enumerate(expr.branches):
        entry, exits = _render_expr(branch, builder)
        builder.edge(fork_id, entry, label=ir.par_segment(index))
        for exit_id in exits:
            builder.edge(exit_id, join_id)
    return fork_id, (join_id,)


def _render_subgraph(
    prefix: str, title: str, inner: Expr, builder: _DiagramBuilder
) -> _Endpoints:
    builder.add(f'    subgraph {builder.next_id(prefix)}["{_escape_label(title)}"]')
    entry, exits = _render_expr(inner, builder)
    builder.add("    end")
    return entry, exits


def _render_route(expr: ir.Route, builder: _DiagramBuilder) -> _Endpoints:
    decision_id = builder.next_id("route")
    builder.add(f'    {decision_id}{{"route"}}')
    exits: list[str] = []
    for key, branch in expr.branches:
        entry, branch_exits = _render_expr(branch, builder)
        builder.edge(decision_id, entry, label=format_route_key(key))
        exits.extend(branch_exits)
    if expr.default is not None:
        entry, branch_exits = _render_expr(expr.default, builder)
        builder.edge(decision_id, entry, label="default")
        exits.extend(branch_exits)
    return decision_id, tuple(exits)


def _render_catch(expr: ir.Catch, builder: _DiagramBuilder) -> _Endpoints:
    primary_entry, primary_exits = _render_expr(expr.primary, builder)
    exits: list[str] = list(primary_exits)
    for exc_types, handler in expr.handlers:
        handler_entry, handler_exits = _render_expr(handler, builder)
        label = ", ".join(exc_type.__name__ for exc_type in exc_types)
        builder.edge(primary_entry, handler_entry, label=label, dashed=True)
        exits.extend(handler_exits)
    if expr.default is not None:
        default_entry, default_exits = _render_expr(expr.default, builder)
        builder.edge(primary_entry, default_entry, label="fallback", dashed=True)
        exits.extend(default_exits)
    return primary_entry, tuple(exits)


def _render_loop(expr: ir.Loop, builder: _DiagramBuilder) -> _Endpoints:
    builder.add(
        f'    subgraph {builder.next_id("loop")}["loop (max={expr.max_steps})"]'
    )
    entry, exits = _render_expr(expr.body, builder)
    for exit_id in exits:
        builder.edge(exit_id, entry, label="repeat", dashed=True)
    builder.add("    end")
    return entry, exits


def _render_ext(expr: ir.ExtExpr, builder: _DiagramBuilder) -> _Endpoints:
    ext_id = builder.next_id("ext")
    label = _escape_label(f"{expr.kind}: {expr.name}")
    if not expr.children:
        builder.add(f'    {ext_id}[["{label}"]]')
        return ext_id, (ext_id,)
    builder.add(f'    subgraph {ext_id}["{label}"]')
    if len(expr.children) == 1:
        entry, exits = _render_expr(expr.children[0], builder)
        builder.add("    end")
        return entry, exits
    hub_id = builder.next_id("ext_in")
    builder.add(f'    {hub_id}(("{label}"))')
    all_exits: list[str] = []
    for index, child in enumerate(expr.children):
        child_entry, child_exits = _render_expr(child, builder)
        builder.edge(hub_id, child_entry, label=ir.ext_child_segment(index))
        all_exits.extend(child_exits)
    builder.add("    end")
    return hub_id, tuple(all_exits)


_RENDERERS: Final[dict[type[Any], _RenderFn]] = {
    ir.NodeExpr: _render_node,
    ir.Bind: lambda expr, builder: _render_expr(expr.expr, builder),
    ir.Seq: _render_seq,
    ir.Par: _render_par,
    ir.Map: lambda expr, builder: _render_subgraph(
        "map", "map [...]", expr.body, builder
    ),
    ir.Route: _render_route,
    ir.Catch: _render_catch,
    ir.Safe: lambda expr, builder: _render_subgraph("safe", "safe", expr.expr, builder),
    ir.Loop: _render_loop,
    ir.Named: lambda expr, builder: _render_subgraph(
        "named", expr.alias, expr.expr, builder
    ),
    ir.ExtExpr: _render_ext,
}
ensure_exhaustive(_RENDERERS, ir.EXPR_TYPES, "mermaid._RENDERERS")


def _render_expr(expr: Expr, builder: _DiagramBuilder) -> _Endpoints:
    return _RENDERERS[type(expr)](expr, builder)


def render_mermaid(target: Any, *, direction: MermaidDirection = "LR") -> str:
    """Render a Flow, AST :data:`Expr`, or :class:`CompiledFlow` into Mermaid."""
    valid_direction = _validate_direction(direction)
    expr = (
        target.expr
        if isinstance(target, CompiledFlow)
        else ir.extract_subflow_expr(target)
    )
    if expr is None:
        raise WiringError(
            f"Expected Flow/CompiledFlow/Expr for Mermaid; got {type(target).__name__}"
        )
    builder = _DiagramBuilder(lines=[f"flowchart {valid_direction}"])
    _render_expr(expr, builder)
    return "\n".join(builder.lines)


class MermaidCompiler:
    """Built-in Tier-1 :class:`FlowCompiler` rendering flows as Mermaid text."""

    def __init__(self, *, direction: MermaidDirection = "LR") -> None:
        self._direction = _validate_direction(direction)

    def compile(self, compiled: CompiledFlow) -> str:
        """Compile ``compiled`` into a Mermaid flowchart string."""
        return render_mermaid(compiled, direction=self._direction)
