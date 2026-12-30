"""Layer 4c: Closed 6-node AnyNode union, traversal, and cached structure hashing."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from typing import Any, Final, TypeAlias, cast

from streamlet._helpers import NodePath
from streamlet.exceptions import FlowDefinitionError
from streamlet.nodes.base import Flow
from streamlet.nodes.each import Each
from streamlet.nodes.loop import Loop
from streamlet.nodes.node import Node
from streamlet.nodes.parallel import Parallel
from streamlet.nodes.route import Route
from streamlet.nodes.sequence import Sequence

# --- Closed 6-Node Union & Canonical Registry ---


AnyNode: TypeAlias = (
    Node[Any, Any] | Sequence[Any] | Parallel[Any] | Each[Any] | Route[Any] | Loop[Any]
)

NODE_TYPES: Final[tuple[type[Any], ...]] = (
    Node,
    Sequence,
    Parallel,
    Each,
    Route,
    Loop,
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
    root = _as_node(flow)
    cached: str | None = getattr(root, "_cached_hash", None)
    if cached is not None:
        return cached
    tokens: list[str] = []
    _append_hash_tokens(root, tokens)
    digest = hashlib.sha256("\x1f".join(tokens).encode("utf-8")).hexdigest()
    object.__setattr__(root, "_cached_hash", digest)
    return digest


# --- Private Tree Coercion & Hash Helpers ---


def _as_node(flow: Any) -> AnyNode:
    if not isinstance(flow, NODE_TYPES):
        raise FlowDefinitionError(f"Unsupported workflow node: {type(flow).__name__!r}")
    return cast(AnyNode, flow)


def _encode_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _append_hash_tokens(node: Flow[Any], tokens: list[str]) -> None:
    tokens.append("(")
    tokens.append(_encode_json(node.hash_tokens()))
    for segments, child in node.children_with_segments():
        tokens.append(_encode_json(list(segments)))
        _append_hash_tokens(child, tokens)
    tokens.append(")")


__all__ = [
    "NODE_TYPES",
    "AnyNode",
    "default_flow_name",
    "iter_children_with_segments",
    "structure_hash",
    "walk_nodes",
]
