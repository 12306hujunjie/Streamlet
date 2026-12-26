"""Immutable workflow runtime, plugin configuration freezing, and execution API.

This L3 surface package remains 100% pure Python stdlib at import time. Default
L2 implementations (:class:`~streamlet.local_backend.LocalBackend`,
:class:`~streamlet.codec.JsonCodec`, and ``anyio``) are imported lazily only
when an execution path actually requires them.
"""

from __future__ import annotations

from streamlet.runtime._config import FlowLike, RuntimeConfigBuilder
from streamlet.runtime._runtime import Runtime, current_runtime

__all__ = [
    "FlowLike",
    "Runtime",
    "RuntimeConfigBuilder",
    "current_runtime",
]
