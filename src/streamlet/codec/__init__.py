"""Whitelist-only JSON-safe codec for checkpoints and dynamic subflows.

This L2 package implements :class:`streamlet.spi.Codec` strictly without
``importlib`` or any dynamic module loading. Every non-primitive decoded value,
``Wait.schema``, ``Catch`` exception class, ``Loop.until`` predicate, and
dynamic subflow ``NodeSpec`` must come from built-ins or explicit whitelists
configured via :class:`JsonCodec` or :meth:`JsonCodec.bind_scope`.
"""

from __future__ import annotations

from streamlet.codec._codec import JsonCodec

JsonCodec.__module__ = __name__

__all__ = ["JsonCodec"]
