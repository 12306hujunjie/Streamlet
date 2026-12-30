"""Layer 4d: Unified immutable 6-node Flow/Node tree package and public exports."""

from __future__ import annotations

from streamlet._node_path import (
    NodePath as NodePath,
)
from streamlet._node_path import (
    format_node_path as format_node_path,
)
from streamlet._node_path import (
    parse_node_path as parse_node_path,
)
from streamlet.nodes.base import (
    CompiledFlow as CompiledFlow,
)
from streamlet.nodes.base import (
    Flow as Flow,
)
from streamlet.nodes.base import (
    PipeMode as PipeMode,
)
from streamlet.nodes.base import (
    _register_node_builders,
)
from streamlet.nodes.each import Each as Each
from streamlet.nodes.loop import Loop as Loop
from streamlet.nodes.node import Node as Node
from streamlet.nodes.parallel import Parallel as Parallel
from streamlet.nodes.route import Route as Route
from streamlet.nodes.route import RouteKey as RouteKey
from streamlet.nodes.sequence import (
    Sequence as Sequence,
)
from streamlet.nodes.sequence import (
    flatten_sequence as flatten_sequence,
)
from streamlet.nodes.tree import (
    NODE_TYPES as NODE_TYPES,
)
from streamlet.nodes.tree import (
    AnyNode as AnyNode,
)
from streamlet.nodes.tree import (
    default_flow_name as default_flow_name,
)
from streamlet.nodes.tree import (
    iter_children_with_segments as iter_children_with_segments,
)
from streamlet.nodes.tree import (
    structure_hash as structure_hash,
)
from streamlet.nodes.tree import (
    walk_nodes as walk_nodes,
)
from streamlet.spec import (
    EMPTY_MAPPING as EMPTY_MAPPING,
)
from streamlet.spec import (
    NodeSpec as NodeSpec,
)
from streamlet.spec import (
    RetryPolicy as RetryPolicy,
)

_register_node_builders(
    sequence=flatten_sequence,
    parallel=lambda branches: Parallel(branches=branches),
    each=lambda body: Each(body=body),
    route=lambda branches, default: Route(branches=branches, default=default),
    loop=lambda body, max_steps: Loop(body=body, max_steps=max_steps),
)

__all__ = [
    "EMPTY_MAPPING",
    "NODE_TYPES",
    "AnyNode",
    "CompiledFlow",
    "Each",
    "Flow",
    "Loop",
    "Node",
    "NodePath",
    "NodeSpec",
    "Parallel",
    "PipeMode",
    "RetryPolicy",
    "Route",
    "RouteKey",
    "Sequence",
    "default_flow_name",
    "flatten_sequence",
    "format_node_path",
    "iter_children_with_segments",
    "parse_node_path",
    "structure_hash",
    "walk_nodes",
]
