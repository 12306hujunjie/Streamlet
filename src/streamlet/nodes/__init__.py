"""Immutable six-node workflow tree (lazy PEP 562 exports)."""

from __future__ import annotations

import importlib as _importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from streamlet.nodes.base import Flow, Sequence
    from streamlet.nodes.each import Each
    from streamlet.nodes.loop import Loop
    from streamlet.nodes.node import Node
    from streamlet.nodes.parallel import Parallel
    from streamlet.nodes.route import Route, RouteKey

_HOME = {
    "Flow": "base",
    "Sequence": "base",
    "Each": "each",
    "Loop": "loop",
    "Node": "node",
    "Parallel": "parallel",
    "Route": "route",
    "RouteKey": "route",
}


def __getattr__(name: str) -> Any:
    home = _HOME.get(name)
    if home is None:
        raise AttributeError(f"module 'streamlet.nodes' has no attribute {name!r}")
    value = getattr(_importlib.import_module(f"streamlet.nodes.{home}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *_HOME])


__all__ = [
    "Each",
    "Flow",
    "Loop",
    "Node",
    "Parallel",
    "Route",
    "RouteKey",
    "Sequence",
]
