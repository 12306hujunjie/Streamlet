"""Layer 0 (internal): Route-key NaN checks, bool/int-safe equality, and encoding."""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from decimal import Decimal
from enum import Enum
from typing import Any


def route_key_equals(left: Any, right: Any) -> bool:
    """Compare route keys while distinguishing ``bool`` from ``int`` recursively."""
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if (isinstance(left, tuple) and isinstance(right, tuple)) or (
        isinstance(left, list) and isinstance(right, list)
    ):
        return len(left) == len(right) and all(
            route_key_equals(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    if isinstance(left, (frozenset, set)) and isinstance(right, (frozenset, set)):
        return _unordered_set_equals(left, right)
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return _mapping_equals(left, right)
    if (
        is_dataclass(left)
        and not isinstance(left, type)
        and is_dataclass(right)
        and not isinstance(right, type)
    ):
        return type(left) is type(right) and all(
            route_key_equals(
                getattr(left, dc_field.name), getattr(right, dc_field.name)
            )
            for dc_field in fields(left)
            if dc_field.compare
        )
    return bool(left == right)


def contains_nan(value: Any) -> bool:
    """Return ``True`` if ``value`` or any nested container/dataclass holds a NaN."""
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, complex):
        return math.isnan(value.real) or math.isnan(value.imag)
    if isinstance(value, Decimal):
        return value.is_nan()
    if isinstance(value, (tuple, list, frozenset, set)):
        return any(contains_nan(item) for item in value)
    if isinstance(value, Mapping):
        return any(
            contains_nan(entry_key) or contains_nan(entry_value)
            for entry_key, entry_value in value.items()
        )
    if is_dataclass(value) and not isinstance(value, type):
        return any(
            contains_nan(getattr(value, dc_field.name)) for dc_field in fields(value)
        )
    return False


def normalize_route_key(key: Any) -> Any:
    """Return a hash-seed-independent canonical JSON representation of a route key."""
    return _encode_route_key(key)[0]


def format_route_key(key: Any) -> str:
    """Return a deterministic human-readable label for a route key."""
    return _encode_route_key(key)[1]


def qualified_name(obj: Any) -> str:
    """Return a deterministic ``module.qualname`` string for ``obj`` or its type."""
    module = getattr(obj, "__module__", None) or type(obj).__module__
    qualname = getattr(obj, "__qualname__", None) or type(obj).__qualname__
    return f"{module}.{qualname}"


def encode_json(payload: Any) -> str:
    """Serialize ``payload`` into compact deterministic UTF-8 JSON text."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


# --- Internal Equality & Encoding Helpers ---


def _unordered_set_equals(
    left: frozenset[Any] | set[Any],
    right: frozenset[Any] | set[Any],
) -> bool:
    if len(left) != len(right):
        return False
    remaining = list(right)
    for left_item in left:
        match_index = next(
            (
                index
                for index, right_item in enumerate(remaining)
                if route_key_equals(left_item, right_item)
            ),
            None,
        )
        if match_index is None:
            return False
        remaining.pop(match_index)
    return True


def _mapping_equals(left: Mapping[Any, Any], right: Mapping[Any, Any]) -> bool:
    if len(left) != len(right):
        return False
    remaining = list(right.items())
    for left_key, left_value in left.items():
        match_index = next(
            (
                index
                for index, (right_key, right_value) in enumerate(remaining)
                if route_key_equals(left_key, right_key)
                and route_key_equals(left_value, right_value)
            ),
            None,
        )
        if match_index is None:
            return False
        remaining.pop(match_index)
    return True


def _safe_repr(value: object) -> str:
    try:
        return repr(value)
    except Exception:
        return f"<{type(value).__name__} repr failed>"


def _encode_route_key(key: Any) -> tuple[Any, str]:
    if isinstance(key, Enum):
        value_canonical, value_label = _encode_route_key(key.value)
        canonical: Any = ["Enum", qualified_name(type(key)), key.name, value_canonical]
        label = (
            f"{type(key).__name__}.{key.name}"
            if key.name
            else f"{type(key).__name__}({value_label})"
        )
        return canonical, label
    if key is None:
        return ["None", None], "None"
    key_type = type(key)
    if key_type in (bool, int, str):
        return [key_type.__name__, key], repr(key)
    if key_type is float:
        return ["float", repr(key)], repr(key)
    if key_type is bytes:
        return ["bytes", key.hex()], repr(key)
    if inspect.isfunction(key) or inspect.ismethod(key) or isinstance(key, type):
        full_name = qualified_name(key)
        return ["callable", qualified_name(type(key)), full_name], full_name
    compound = _encode_compound_key(key)
    if compound is not None:
        return compound
    rendered = _safe_repr(key)
    return [qualified_name(type(key)), rendered], rendered


def _encode_compound_key(key: Any) -> tuple[Any, str] | None:
    if isinstance(key, (tuple, list)):
        encoded_items = [_encode_route_key(item) for item in key]
        canonical = [qualified_name(type(key)), [item[0] for item in encoded_items]]
        labels = [item[1] for item in encoded_items]
        if isinstance(key, tuple):
            label = f"({labels[0]},)" if len(labels) == 1 else f"({', '.join(labels)})"
        else:
            label = f"[{', '.join(labels)}]"
        return canonical, label
    if isinstance(key, (frozenset, set)):
        encoded_set = [
            (encode_json(item_canonical), item_canonical, item_label)
            for item_canonical, item_label in (_encode_route_key(item) for item in key)
        ]
        encoded_set.sort(key=lambda entry: entry[0])
        canonical = [qualified_name(type(key)), [entry[1] for entry in encoded_set]]
        body = ", ".join(entry[2] for entry in encoded_set)
        if isinstance(key, frozenset):
            label = f"frozenset({{{body}}})" if body else "frozenset()"
        else:
            label = f"{{{body}}}" if body else "set()"
        return canonical, label
    if isinstance(key, Mapping):
        encoded_entries: list[tuple[tuple[str, str], list[Any], str]] = []
        for entry_key, entry_value in key.items():
            key_canonical, key_label = _encode_route_key(entry_key)
            value_canonical, value_label = _encode_route_key(entry_value)
            sort_key = (encode_json(key_canonical), encode_json(value_canonical))
            encoded_entries.append(
                (
                    sort_key,
                    [key_canonical, value_canonical],
                    f"{key_label}: {value_label}",
                )
            )
        encoded_entries.sort(key=lambda entry: entry[0])
        canonical = [
            qualified_name(type(key)),
            [entry[1] for entry in encoded_entries],
        ]
        body = ", ".join(entry[2] for entry in encoded_entries)
        label = (
            f"{{{body}}}" if type(key) is dict else f"{type(key).__name__}({{{body}}})"
        )
        return canonical, label
    if is_dataclass(key) and not isinstance(key, type):
        field_items = [
            (dc_field.name, _encode_route_key(getattr(key, dc_field.name)))
            for dc_field in fields(key)
        ]
        canonical = [
            "dataclass",
            qualified_name(type(key)),
            [[field_name, encoded[0]] for field_name, encoded in field_items],
        ]
        body = ", ".join(
            f"{field_name}={encoded[1]}" for field_name, encoded in field_items
        )
        return canonical, f"{type(key).__name__}({body})"
    return None
