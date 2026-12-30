"""Layer 2b: Pluggable serializer protocol, implementations, and default helpers."""

from __future__ import annotations

from typing import Any, Final

from streamlet.serializers.cloudpickle import (
    CloudPickleSerializer as CloudPickleSerializer,
)
from streamlet.serializers.json import JsonSerializer as JsonSerializer
from streamlet.serializers.protocol import Serializer as Serializer

_DEFAULT_SERIALIZER: Final[CloudPickleSerializer] = CloudPickleSerializer()


def dumps(value: Any) -> bytes:
    """Serialize ``value`` using the default :class:`CloudPickleSerializer`."""
    return _DEFAULT_SERIALIZER.dumps(value)


def loads(data: bytes) -> Any:
    """Deserialize ``data`` using the default :class:`CloudPickleSerializer`."""
    return _DEFAULT_SERIALIZER.loads(data)


__all__ = [
    "CloudPickleSerializer",
    "JsonSerializer",
    "Serializer",
    "dumps",
    "loads",
]
