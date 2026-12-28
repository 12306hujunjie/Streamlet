"""Route key NaN rejection, bool/int-safe equality, and deterministic encoding."""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from decimal import Decimal
from enum import Enum
from typing import Any


def qualified_name(obj: Any) -> str:
    """Return a deterministic ``module.qualname`` string for ``obj`` or its type."""
    module = getattr(obj, "__module__", None) or type(obj).__module__
    qualname = getattr(obj, "__qualname__", None) or type(obj).__qualname__
    return f"{module}.{qualname}"


def encode_json(payload: Any) -> str:
    """Serialize ``payload`` into compact deterministic UTF-8 JSON text."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _is_nan_scalar(value: Any) -> bool:
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, complex):
        return math.isnan(value.real) or math.isnan(value.imag)
    return isinstance(value, Decimal) and value.is_nan()


def contains_nan(value: Any) -> bool:
    """Return ``True`` if ``value`` or any nested container/dataclass holds a NaN."""
    if _is_nan_scalar(value):
        return True
    if isinstance(value, (tuple, list, frozenset, set)):
        return any(contains_nan(item) for item in value)
    if isinstance(value, Mapping):
        return any(contains_nan(k) or contains_nan(v) for k, v in value.items())
    if is_dataclass(value) and not isinstance(value, type):
        return any(
            contains_nan(getattr(value, dc_field.name)) for dc_field in fields(value)
        )
    return False


def _route_seq_equals(
    left: tuple[Any, ...] | list[Any],
    right: tuple[Any, ...] | list[Any],
) -> bool:
    return len(left) == len(right) and all(
        route_key_equals(lhs, rhs) for lhs, rhs in zip(left, right, strict=True)
    )


def _route_set_equals(
    left: frozenset[Any] | set[Any],
    right: frozenset[Any] | set[Any],
) -> bool:
    if len(left) != len(right):
        return False
    remaining = list(right)
    for lhs in left:
        match_idx = next(
            (idx for idx, rhs in enumerate(remaining) if route_key_equals(lhs, rhs)),
            None,
        )
        if match_idx is None:
            return False
        remaining.pop(match_idx)
    return True


def _route_mapping_equals(
    left: Mapping[Any, Any],
    right: Mapping[Any, Any],
) -> bool:
    if len(left) != len(right):
        return False
    remaining = list(right.items())
    for lk, lv in left.items():
        match_idx = next(
            (
                idx
                for idx, (rk, rv) in enumerate(remaining)
                if route_key_equals(lk, rk) and route_key_equals(lv, rv)
            ),
            None,
        )
        if match_idx is None:
            return False
        remaining.pop(match_idx)
    return True


def _route_dataclass_equals(left: Any, right: Any) -> bool:
    return type(left) is type(right) and all(
        route_key_equals(getattr(left, f.name), getattr(right, f.name))
        for f in fields(left)
        if f.compare
    )


def _route_compound_equals(left: Any, right: Any) -> bool | None:
    if (isinstance(left, tuple) and isinstance(right, tuple)) or (
        isinstance(left, list) and isinstance(right, list)
    ):
        return _route_seq_equals(left, right)
    if isinstance(left, (frozenset, set)) and isinstance(right, (frozenset, set)):
        return _route_set_equals(left, right)
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return _route_mapping_equals(left, right)
    if (
        is_dataclass(left)
        and not isinstance(left, type)
        and is_dataclass(right)
        and not isinstance(right, type)
    ):
        return _route_dataclass_equals(left, right)
    return None


def route_key_equals(left: Any, right: Any) -> bool:
    """Compare ``Route`` keys while distinguishing ``bool`` from ``int`` recursively."""
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    compound = _route_compound_equals(left, right)
    if compound is not None:
        return compound
    return bool(left == right)


def _encode_route_scalar(key: Any) -> tuple[Any, str] | None:
    if key is None:
        return ["None", None], "None"
    key_type = type(key)
    if key_type is bool:
        return ["bool", key], repr(key)
    if key_type is int:
        return ["int", key], repr(key)
    if key_type is float:
        return ["float", repr(key)], repr(key)
    if key_type is str:
        return ["str", key], repr(key)
    if key_type is bytes:
        return ["bytes", key.hex()], repr(key)
    return None


def _encode_route_enum(key: Enum) -> tuple[Any, str]:
    val_canon, val_label = _encode_route_key(key.value)
    canon = ["Enum", qualified_name(type(key)), key.name, val_canon]
    label = (
        f"{type(key).__name__}.{key.name}"
        if key.name
        else f"{type(key).__name__}({val_label})"
    )
    return canon, label


def _encode_route_sequence(key: tuple[Any, ...] | list[Any]) -> tuple[Any, str]:
    pairs = [_encode_route_key(item) for item in key]
    canon = [qualified_name(type(key)), [c for c, _ in pairs]]
    labels = [lbl for _, lbl in pairs]
    if isinstance(key, tuple):
        label = f"({labels[0]},)" if len(labels) == 1 else f"({', '.join(labels)})"
    else:
        label = f"[{', '.join(labels)}]"
    return canon, label


def _encode_route_set(key: set[Any] | frozenset[Any]) -> tuple[Any, str]:
    encoded = [
        (encode_json(c), c, lbl) for c, lbl in (_encode_route_key(item) for item in key)
    ]
    encoded.sort(key=lambda item: item[0])
    canon = [qualified_name(type(key)), [c for _, c, _ in encoded]]
    body = ", ".join(lbl for _, _, lbl in encoded)
    if isinstance(key, frozenset):
        label = f"frozenset({{{body}}})" if body else "frozenset()"
    else:
        label = f"{{{body}}}" if body else "set()"
    return canon, label


def _encode_route_mapping(key: Mapping[Any, Any]) -> tuple[Any, str]:
    entries: list[tuple[tuple[str, str], list[Any], str]] = []
    for k, v in key.items():
        kc, kl = _encode_route_key(k)
        vc, vl = _encode_route_key(v)
        entries.append(((encode_json(kc), encode_json(vc)), [kc, vc], f"{kl}: {vl}"))
    entries.sort(key=lambda item: item[0])
    canon = [qualified_name(type(key)), [pair for _, pair, _ in entries]]
    body = ", ".join(lbl for _, _, lbl in entries)
    label = f"{{{body}}}" if type(key) is dict else f"{type(key).__name__}({{{body}}})"
    return canon, label


def _encode_route_dataclass(key: Any) -> tuple[Any, str]:
    field_items = [
        (dc_field.name, _encode_route_key(getattr(key, dc_field.name)))
        for dc_field in fields(key)
    ]
    canon = [
        "dataclass",
        qualified_name(type(key)),
        [[name, c] for name, (c, _) in field_items],
    ]
    body = ", ".join(f"{name}={lbl}" for name, (_, lbl) in field_items)
    return canon, f"{type(key).__name__}({body})"


def _encode_route_compound(key: Any) -> tuple[Any, str] | None:
    if isinstance(key, (tuple, list)):
        return _encode_route_sequence(key)
    if isinstance(key, (frozenset, set)):
        return _encode_route_set(key)
    if isinstance(key, Mapping):
        return _encode_route_mapping(key)
    if is_dataclass(key) and not isinstance(key, type):
        return _encode_route_dataclass(key)
    return None


def _encode_route_key(key: Any) -> tuple[Any, str]:
    if isinstance(key, Enum):
        return _encode_route_enum(key)
    scalar = _encode_route_scalar(key)
    if scalar is not None:
        return scalar
    if inspect.isfunction(key) or inspect.ismethod(key) or isinstance(key, type):
        qname = qualified_name(key)
        return ["callable", qualified_name(type(key)), qname], qname
    compound = _encode_route_compound(key)
    if compound is not None:
        return compound
    return [qualified_name(type(key)), repr(key)], repr(key)


def canonical_route_key(key: Any) -> Any:
    """Return a hash-seed-independent canonical JSON representation of a route key."""
    return _encode_route_key(key)[0]


def format_route_key(key: Any) -> str:
    """Return a deterministic human-readable label for a route key."""
    return _encode_route_key(key)[1]
