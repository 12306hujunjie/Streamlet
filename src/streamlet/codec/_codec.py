"""Immutable whitelist-only :class:`JsonCodec` facade."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from enum import Enum
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel

from streamlet.ast import Expr, ExprDescriptor, NodeSpec
from streamlet.codec._expr import decode_expr_descriptor, encode_expr_descriptor
from streamlet.codec._registry import (
    BUILTIN_ENUMS,
    BUILTIN_EXCEPTIONS,
    BUILTIN_SCHEMAS,
    RegistryBundle,
    collect_spawn_registries,
    register_schema_item,
)
from streamlet.codec._values import decode_value, encode_value

__all__ = ["JsonCodec"]


class JsonCodec:
    """Whitelist-only JSON-safe codec implementing :class:`streamlet.spi.Codec`.

    Produces purely JSON-serializable payloads (safe for ``json.dumps`` and
    ``json.loads``) with bijective escaping for reserved dictionary keys,
    explicit envelopes for non-``str`` dictionary keys, and atomic
    :class:`ExprDescriptor` serialization for dynamic subflows.
    """

    def __init__(
        self,
        schemas: Sequence[Any] = (),
        nodes: Sequence[NodeSpec] = (),
    ) -> None:
        bundle = RegistryBundle(
            models={},
            dc_types={},
            enums=dict(BUILTIN_ENUMS),
            exceptions=dict(BUILTIN_EXCEPTIONS),
            schemas=dict(BUILTIN_SCHEMAS),
            predicates={},
            nodes={},
        )
        for item in schemas:
            register_schema_item(item, bundle)
        collect_spawn_registries(nodes, bundle)
        self._apply_bundle(bundle)

    def _apply_bundle(self, bundle: RegistryBundle) -> None:
        self._models: Mapping[str, type[BaseModel]] = MappingProxyType(bundle.models)
        self._dataclasses: Mapping[str, type[Any]] = MappingProxyType(bundle.dc_types)
        self._enums: Mapping[str, type[Enum]] = MappingProxyType(bundle.enums)
        self._exceptions: Mapping[str, type[BaseException]] = MappingProxyType(
            bundle.exceptions
        )
        self._schemas: Mapping[str, Any] = MappingProxyType(bundle.schemas)
        self._predicates: Mapping[str, Callable[..., Any]] = MappingProxyType(
            bundle.predicates
        )
        self._nodes: Mapping[str, NodeSpec] = MappingProxyType(bundle.nodes)

    @property
    def models(self) -> Mapping[str, type[BaseModel]]:
        """Read-only map of whitelisted Pydantic models."""
        return self._models

    @property
    def dataclasses(self) -> Mapping[str, type[Any]]:
        """Read-only map of whitelisted dataclass types."""
        return self._dataclasses

    @property
    def enums(self) -> Mapping[str, type[Enum]]:
        """Read-only map of whitelisted enum types."""
        return self._enums

    @property
    def exceptions(self) -> Mapping[str, type[BaseException]]:
        """Read-only map of whitelisted exception classes."""
        return self._exceptions

    @property
    def schemas(self) -> Mapping[str, Any]:
        """Read-only map of whitelisted wait schemas."""
        return self._schemas

    @property
    def predicates(self) -> Mapping[str, Callable[..., Any]]:
        """Read-only map of whitelisted loop predicates."""
        return self._predicates

    @property
    def nodes(self) -> Mapping[str, NodeSpec]:
        """Read-only map of whitelisted dynamic subflow node specifications."""
        return self._nodes

    def bind_scope(
        self,
        schemas: Iterable[Any],
        nodes: Mapping[str, NodeSpec],
    ) -> JsonCodec:
        """Return a new immutable scoped ``JsonCodec`` adding ``schemas`` and ``nodes``.

        Does not mutate ``self``. Recursively indexes ``NodeSpec.spawns`` for
        nested nodes, ``Wait.schema`` types, ``Catch`` handlers, ``Route``
        enums, and ``Loop.until`` predicates.
        """
        bundle = RegistryBundle(
            models=dict(self._models),
            dc_types=dict(self._dataclasses),
            enums=dict(self._enums),
            exceptions=dict(self._exceptions),
            schemas=dict(self._schemas),
            predicates=dict(self._predicates),
            nodes=dict(self._nodes),
        )
        for item in schemas:
            register_schema_item(item, bundle)
        collect_spawn_registries(nodes.values(), bundle)
        scoped = type(self).__new__(type(self))
        scoped._apply_bundle(bundle)
        return scoped

    def encode(self, value: Any) -> Any:
        """Encode ``value`` into a pure JSON-safe payload."""
        return encode_value(self, value)

    def decode(self, payload: Any) -> Any:
        """Decode a JSON-safe payload back into a runtime Python value."""
        return decode_value(self, payload)

    def encode_expr(self, expr: Expr) -> ExprDescriptor:
        """Encode a dynamically spawned AST into an :class:`ExprDescriptor`."""
        return encode_expr_descriptor(self, expr)

    def decode_expr(self, descriptor: ExprDescriptor) -> Expr:
        """Reconstruct a dynamically spawned AST expression using the whitelist."""
        return decode_expr_descriptor(self, descriptor)
