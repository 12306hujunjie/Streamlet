"""Zero-method-chain declarative workflow DSL for Streamlet v3.

This L3 surface package remains 100% pure Python stdlib at import time (zero
``pydantic`` or ``anyio`` eager imports) and compiles expressions directly into
immutable L1 AST nodes from :mod:`streamlet.ast`.
"""

from __future__ import annotations

from streamlet.ast import Error
from streamlet.dsl._flow import Flow, loop, named, par, safe, wait
from streamlet.dsl._node import Node, node

__all__ = [
    "Error",
    "Flow",
    "Node",
    "loop",
    "named",
    "node",
    "par",
    "safe",
    "wait",
]
