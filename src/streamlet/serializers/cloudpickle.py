"""Layer 2a: Default CloudPickleSerializer supporting closures and @node specs."""

from __future__ import annotations

from typing import Any, cast

import cloudpickle


class CloudPickleSerializer:
    """Default :class:`~streamlet.serializers.Serializer` backed by ``cloudpickle``.

    Supports closures, lambdas, ``__main__`` functions, and ``@node`` specs.
    As with standard ``pickle``, only deserialize payloads from trusted
    producers.
    """

    def dumps(self, value: Any) -> bytes:
        """Serialize ``value`` into ``bytes`` via ``cloudpickle.dumps``."""
        return cast(bytes, cloudpickle.dumps(value))

    def loads(self, data: bytes) -> Any:
        """Deserialize ``bytes`` produced by :meth:`dumps`."""
        if not isinstance(data, bytes):
            raise TypeError(f"data must be bytes, got {type(data).__name__}")
        return cloudpickle.loads(data)


__all__ = ["CloudPickleSerializer"]
