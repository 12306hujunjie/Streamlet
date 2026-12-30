"""Layer 4c: Closed AnyNode union, tree traversal, and deterministic structure hash."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from typing import Any, Final, TypeAlias, cast

from streamlet._node_path import NodePath, format_node_path
from streamlet.exceptions import FlowDefinitionError
from streamlet.nodes.alias import Alias
from streamlet.nodes.base import Flow
from streamlet.nodes.bound import Bound
from streamlet.nodes.catch import Catch
from streamlet.nodes.each import Each
from streamlet.nodes.loop import Loop
from streamlet.nodes.node import Node
from streamlet.nodes.parallel import Parallel
from streamlet.nodes.route import Route
from streamlet.nodes.safe import Safe
from streamlet.nodes.sequence import Sequence

# --- Closed Node Union & Canonical Registry ---


AnyNode: TypeAlias = (
    Node[Any, Any]
    | Bound[Any]
    | Sequence[Any]
    | Parallel[Any]
    | Each[Any]
    | Route[Any]
    | Loop[Any]
    | Safe[Any]
    | Catch[Any]
    | Alias[Any]
)

NODE_TYPES: Final[tuple[type[Any], ...]] = (
    Node,
    Bound,
    Sequence,
    Parallel,
    Each,
    Route,
    Loop,
    Safe,
    Catch,
    Alias,
)


# --- Public Tree Traversal & Structure Hash ---


def iter_children_with_segments(
    flow: Flow[Any],
) -> Iterator[tuple[NodePath, AnyNode]]:
    """Yield ``(relative_segments, child_node)`` pairs in canonical order."""
    for segments, child in flow.children_with_segments():
        yield segments, _as_node(child)


def walk_nodes(flow: Flow[Any]) -> Iterator[AnyNode]:
    """Yield every node in ``flow`` in deterministic pre-order."""
    root = _as_node(flow)
    yield root
    for _, child in iter_children_with_segments(root):
        yield from walk_nodes(child)


def default_flow_name(flow: Flow[Any]) -> str:
    """Return the default display flow name derived from ``flow``."""
    return flow.default_name()


def structure_hash(flow: Flow[Any]) -> str:
    """Compute a deterministic SHA-256 hex hash of ``flow``'s workflow structure."""
    output_paths_by_id: dict[int, list[str]] = {}
    _collect_output_paths(flow, (), output_paths_by_id)
    tokens: list[str] = []
    _append_hash_tokens(flow, tokens, output_paths_by_id)
    return hashlib.sha256("\x1f".join(tokens).encode("utf-8")).hexdigest()


# --- Private Tree Coercion & Hash Helpers ---


def _as_node(flow: Any) -> AnyNode:
    if not isinstance(flow, NODE_TYPES):
        raise FlowDefinitionError(f"Unsupported workflow node: {type(flow).__name__!r}")
    return cast(AnyNode, flow)


def _collect_output_paths(
    node: Flow[Any], base: NodePath, index: dict[int, list[str]]
) -> None:
    own_path = node._output_path(base)
    if own_path is not None:
        index.setdefault(id(node), []).append(format_node_path(own_path))
    for segments, child in node.children_with_segments():
        _collect_output_paths(child, (*base, *segments), index)


def _encode_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _append_hash_tokens(
    node: Flow[Any], tokens: list[str], output_paths: Mapping[int, list[str]]
) -> None:
    tokens.append("(")
    tokens.append(_encode_json(node.hash_tokens(output_paths)))
    for segments, child in node.children_with_segments():
        tokens.append(_encode_json(list(segments)))
        _append_hash_tokens(child, tokens, output_paths)
    tokens.append(")")


__all__ = [
    "NODE_TYPES",
    "AnyNode",
    "default_flow_name",
    "iter_children_with_segments",
    "structure_hash",
    "walk_nodes",
]
