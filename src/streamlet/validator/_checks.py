"""Portability, backend capability, and executed-prefix replay checks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from streamlet.ast import (
    PATH_FLOW_RESULT,
    PATH_ROUTE_DECISION,
    PATH_SUBFLOW,
    Expr,
    Loop,
    NodeExpr,
    NodeSpec,
    parse_step_path,
    walk_expr,
)
from streamlet.exceptions import ReplayDeterminismError, WiringError
from streamlet.spi import BackendCapabilities, Middleware, StepRecord
from streamlet.validator._models import CompiledFlow, to_static_path

__all__ = [
    "check_backend_capabilities",
    "validate_executed_prefix",
    "validate_portable",
]


def _callable_origin(fn: Callable[..., Any]) -> tuple[str, str]:
    mod = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if isinstance(mod, str) and isinstance(qualname, str):
        return mod, qualname
    fn_type = type(fn)
    return fn_type.__module__, fn_type.__qualname__


def _validate_portable_node(
    spec: NodeSpec,
    seen_node_ids: dict[str, Callable[..., Any]],
) -> None:
    existing = seen_node_ids.get(spec.id)
    if existing is not None and existing is not spec.fn:
        raise WiringError(
            f"Duplicate node id {spec.id!r} bound to distinct callables; "
            "assign unique ids for portable execution"
        )
    seen_node_ids[spec.id] = spec.fn

    mod, qualname = _callable_origin(spec.fn)
    if "<locals>" in qualname:
        raise WiringError(
            f"Node {spec.id!r} uses local callable {qualname!r}, which is not "
            "portable across processes or checkpoints"
        )
    if "<lambda>" in qualname:
        raise WiringError(
            f"Node {spec.id!r} uses anonymous lambda {qualname!r}, which is not "
            "portable across processes or checkpoints"
        )
    if mod == "__main__" and spec.id.startswith("__main__."):
        raise WiringError(
            f"Node {spec.id!r} is defined in '__main__' without an explicit "
            "portable id; pass an explicit id= or import the node from a package"
        )


def _validate_portable_loop(loop: Loop) -> None:
    if loop.until is None:
        return
    mod, qualname = _callable_origin(loop.until)
    if "<lambda>" in qualname:
        raise WiringError(
            f"Loop until predicate uses anonymous lambda {qualname!r}, which is "
            "not portable across processes or checkpoints"
        )
    if "<locals>" in qualname:
        raise WiringError(
            f"Loop until predicate uses local callable {qualname!r}, which is "
            "not portable across processes or checkpoints"
        )
    if mod == "__main__":
        raise WiringError(
            "Loop until predicate is defined in '__main__'; import it from a "
            "module for portable execution"
        )


def validate_portable(target: Expr | CompiledFlow) -> None:
    """Verify that a workflow can run across processes or with a checkpointer.

    Rejects ``<locals>`` and ``<lambda>`` nodes, auto-derived ``__main__.*``
    node IDs (while accepting explicit non-``__main__`` IDs), anonymous or
    local ``Loop.until`` predicates, and duplicate ``node.id`` values bound to
    distinct callables. Recursively validates all declared ``NodeSpec.spawns``.

    Args:
        target: Raw :data:`Expr` or compiled :class:`CompiledFlow`.

    Raises:
        WiringError: If any portability rule is violated.
    """
    root = target.expr if isinstance(target, CompiledFlow) else target
    seen_node_ids: dict[str, Callable[..., Any]] = {}
    visited_expr_ids: set[int] = set()
    queue: list[Expr] = [root]

    while queue:
        current = queue.pop()
        if id(current) in visited_expr_ids:
            continue
        visited_expr_ids.add(id(current))
        for node in walk_expr(current):
            if isinstance(node, NodeExpr):
                _validate_portable_node(node.spec, seen_node_ids)
                for spawned in node.spec.spawns:
                    if id(spawned) not in visited_expr_ids:
                        queue.append(spawned)
            elif isinstance(node, Loop):
                _validate_portable_loop(node)


def check_backend_capabilities(
    compiled: CompiledFlow,
    capabilities: BackendCapabilities,
    *,
    has_checkpointer: bool = False,
    middlewares: Sequence[Middleware] = (),
) -> None:
    """Validate backend capability contracts and middleware safety before step 0.

    Args:
        compiled: Compiled workflow artifact.
        capabilities: Capability flags advertised by the target backend.
        has_checkpointer: Whether a :class:`Checkpointer` is attached.
        middlewares: Ordered orchestration middlewares attached to the run.

    Raises:
        WiringError: If backend capabilities, middleware replay safety, or
            portability requirements are not satisfied.
    """
    if compiled.has_retry and not capabilities.supports_retry:
        raise WiringError(
            "Workflow declares node retry policies, but backend does not "
            "support retries (supports_retry=False)"
        )
    if compiled.has_timeout and not capabilities.supports_timeout:
        raise WiringError(
            "Workflow declares node timeouts, but backend does not support "
            "timeouts (supports_timeout=False)"
        )
    if capabilities.event_sourced and has_checkpointer:
        raise WiringError(
            "event_sourced backends are mutually exclusive with Checkpointer"
        )
    if capabilities.event_sourced:
        for mw in middlewares:
            if not mw.replay_safe:
                raise WiringError(
                    f"Middleware {type(mw).__qualname__!r} has replay_safe=False "
                    "and cannot run on an event_sourced backend"
                )
    if capabilities.cross_process or has_checkpointer:
        validate_portable(compiled)


def validate_executed_prefix(
    compiled: CompiledFlow,
    steps: Mapping[str, StepRecord],
) -> None:
    """Verify every persisted step record matches the prefix of ``compiled``.

    Used during ``aresume(..., allow_downstream_changes=True)`` to permit
    downstream topology edits while rejecting any mutation to already executed
    or paused prefix steps.

    Args:
        compiled: Newly compiled workflow artifact.
        steps: Persisted ``step_path -> StepRecord`` map loaded from storage.

    Raises:
        ReplayDeterminismError: If any persisted prefix step diverges from
            ``compiled``.
    """
    for rendered_path, record in steps.items():
        segments = parse_step_path(rendered_path)
        if segments == (PATH_FLOW_RESULT,) or PATH_SUBFLOW in segments:
            continue
        static_segments = to_static_path(segments)
        if record.node_id is not None:
            expected_id = compiled.static_node_ids.get(static_segments)
            if expected_id != record.node_id:
                raise ReplayDeterminismError(
                    f"Executed prefix diverged at {rendered_path!r}: "
                    f"recorded node_id={record.node_id!r}, "
                    f"compiled node_id={expected_id!r}"
                )
            continue

        if static_segments not in compiled.static_control_paths:
            raise ReplayDeterminismError(
                f"Executed control-flow step {rendered_path!r} does not exist "
                "in compiled workflow prefix"
            )
        if static_segments[-1] == PATH_ROUTE_DECISION and isinstance(
            record.payload, str
        ):
            valid_branches = compiled.static_route_branches[static_segments]
            if record.payload not in valid_branches:
                raise ReplayDeterminismError(
                    f"Recorded route branch {record.payload!r} at "
                    f"{rendered_path!r} no longer exists in compiled workflow"
                )
