"""Layer 2a: Safe, human-readable stdlib JsonSerializer for JSON payloads."""

from __future__ import annotations

import codecs
import json
from typing import Any

from streamlet import _helpers


class JsonSerializer:
    """Safe, stdlib-only :class:`~streamlet.serializers.Serializer` using JSON.

    Encodes values as UTF-8 (or configured encoding) JSON ``bytes`` without
    using pickle. Only supports JSON-compatible data types (``dict``, ``list``,
    ``str``, ``int``, ``float``, ``bool``, ``None``); rejects ``NaN`` and
    ``Infinity`` by default (``allow_nan=False``).
    """

    def __init__(
        self,
        *,
        ensure_ascii: bool = False,
        allow_nan: bool = False,
        encoding: str = "utf-8",
    ) -> None:
        self._ensure_ascii = _helpers.validate_bool("ensure_ascii", ensure_ascii)
        self._allow_nan = _helpers.validate_bool("allow_nan", allow_nan)
        if not isinstance(encoding, str) or not encoding.strip():
            raise ValueError("encoding must be a non-empty string")
        codecs.lookup(encoding)
        self._encoding = encoding

    def dumps(self, value: Any) -> bytes:
        """Encode JSON-compatible ``value`` into ``bytes``."""
        text = json.dumps(
            value,
            ensure_ascii=self._ensure_ascii,
            allow_nan=self._allow_nan,
        )
        return text.encode(self._encoding)

    def loads(self, data: bytes) -> Any:
        """Decode JSON ``bytes`` back into Python primitives/containers."""
        if not isinstance(data, bytes):
            raise TypeError(f"data must be bytes, got {type(data).__name__}")
        return json.loads(data.decode(self._encoding))


__all__ = ["JsonSerializer"]
