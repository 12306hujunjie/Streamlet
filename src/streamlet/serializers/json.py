"""Layer 2a: Safe, human-readable stdlib JsonSerializer for JSON payloads."""

from __future__ import annotations

import codecs
import json
from collections.abc import Callable
from typing import Any

from streamlet import _helpers


class JsonSerializer:
    """Safe, stdlib-only :class:`~streamlet.serializers.Serializer` using JSON.

    Encodes values as UTF-8 (or configured encoding) JSON ``bytes`` without
    using pickle. Supports JSON-compatible data types by default and accepts
    an optional ``default`` encoder hook forwarded to :func:`json.dumps`.
    Rejects ``NaN`` and ``Infinity`` by default (``allow_nan=False``).
    """

    def __init__(
        self,
        *,
        ensure_ascii: bool = False,
        allow_nan: bool = False,
        encoding: str = "utf-8",
        default: Callable[[Any], Any] | None = None,
    ) -> None:
        self._ensure_ascii = _helpers.validate_bool("ensure_ascii", ensure_ascii)
        self._allow_nan = _helpers.validate_bool("allow_nan", allow_nan)
        _helpers.validate_non_empty_str("encoding", encoding)
        codecs.lookup(encoding)
        if default is not None and not callable(default):
            raise TypeError("default must be callable or None")
        self._encoding = encoding
        self._default = default

    def dumps(self, value: Any) -> bytes:
        """Encode JSON-compatible ``value`` into ``bytes``."""
        text = json.dumps(
            value,
            ensure_ascii=self._ensure_ascii,
            allow_nan=self._allow_nan,
            default=self._default,
        )
        return text.encode(self._encoding)

    def loads(self, data: bytes) -> Any:
        """Decode JSON ``bytes`` back into Python primitives/containers."""
        if not isinstance(data, bytes):
            raise TypeError(f"data must be bytes, got {type(data).__name__}")
        return json.loads(data.decode(self._encoding))


__all__ = ["JsonSerializer"]
