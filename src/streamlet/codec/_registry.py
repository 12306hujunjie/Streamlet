"""Whitelist registries, key escaping, and codec runtime protocol."""

from __future__ import annotations

import builtins
import dataclasses
from collections.abc import Callable, Iterable, Mapping
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Protocol, get_args
from uuid import UUID

from pydantic import BaseModel

from streamlet.ast import (
    Catch,
    Expr,
    ExprDescriptor,
    Loop,
    NodeExpr,
    NodeSpec,
    Route,
    Wait,
    walk_expr,
)
from streamlet.exceptions import (
    AmbiguousSignalError,
    FlowPausedSignal,
    FlowTimeoutError,
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
    PauseToken,
    ReplayDeterminismError,
    RetryExhaustedError,
    RunAlreadyExistsError,
    StreamletError,
    WaitTimeoutError,
    WiringError,
)
from streamlet.spi import ErrorRecord, FlowStatus, NodeStatus

__all__ = [
    "BUILTIN_ENUMS",
    "BUILTIN_EXCEPTIONS",
    "BUILTIN_SCHEMAS",
    "DESCRIPTOR_VERSION",
    "ENVELOPE_KEY",
    "CodecRuntime",
    "RegistryBundle",
    "callable_key",
    "collect_spawn_registries",
    "escape_dict_key",
    "register_schema_item",
    "type_key",
    "unescape_dict_key",
]

ENVELOPE_KEY: Final[str] = "$streamlet"
_ESCAPED_PREFIX: Final[str] = "$streamlet$"
DESCRIPTOR_VERSION: Final[int] = 1

_BUILTIN_FRAMEWORK_EXCEPTIONS: Final[tuple[type[BaseException], ...]] = (
    StreamletError,
    WiringError,
    InputValidationError,
    OutputValidationError,
    NodeTimeoutError,
    WaitTimeoutError,
    FlowTimeoutError,
    RetryExhaustedError,
    ReplayDeterminismError,
    RunAlreadyExistsError,
    AmbiguousSignalError,
    FlowPausedSignal,
)

_BUILTIN_SCHEMA_TYPES: Final[tuple[type[Any], ...]] = (
    bool,
    int,
    float,
    str,
    bytes,
    list,
    tuple,
    set,
    frozenset,
    dict,
    datetime,
    date,
    time,
    timedelta,
    UUID,
    Decimal,
    Path,
    FlowStatus,
    NodeStatus,
    ErrorRecord,
    PauseToken,
    ExprDescriptor,
)


def type_key(cls: Any) -> str:
    """Return a deterministic canonical key for a type or schema annotation."""
    if isinstance(cls, type):
        return f"{cls.__module__}.{cls.__qualname__}"
    return repr(cls)


def callable_key(fn: Callable[..., Any]) -> str:
    """Return a deterministic canonical key for a callable predicate."""
    mod = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if isinstance(mod, str) and isinstance(qualname, str):
        return f"{mod}.{qualname}"
    fn_type = type(fn)
    return f"{fn_type.__module__}.{fn_type.__qualname__}"


def _build_builtin_exceptions() -> dict[str, type[BaseException]]:
    result: dict[str, type[BaseException]] = {}
    for obj in vars(builtins).values():
        if isinstance(obj, type) and issubclass(obj, BaseException):
            result[type_key(obj)] = obj
    for exc_cls in _BUILTIN_FRAMEWORK_EXCEPTIONS:
        result[type_key(exc_cls)] = exc_cls
    return result


BUILTIN_EXCEPTIONS: Final[Mapping[str, type[BaseException]]] = MappingProxyType(
    _build_builtin_exceptions()
)
BUILTIN_ENUMS: Final[Mapping[str, type[Enum]]] = MappingProxyType(
    {type_key(FlowStatus): FlowStatus, type_key(NodeStatus): NodeStatus}
)
BUILTIN_SCHEMAS: Final[Mapping[str, Any]] = MappingProxyType(
    {type_key(cls): cls for cls in _BUILTIN_SCHEMA_TYPES}
)


def escape_dict_key(key: str) -> str:
    """Bijectively escape keys starting with ``$streamlet`` to avoid tag clashes."""
    if key.startswith(ENVELOPE_KEY):
        return _ESCAPED_PREFIX + key[len(ENVELOPE_KEY) :]
    return key


def unescape_dict_key(key: str) -> str:
    """Invert :func:`escape_dict_key` back to the original user dictionary key."""
    if key.startswith(_ESCAPED_PREFIX):
        return ENVELOPE_KEY + key[len(_ESCAPED_PREFIX) :]
    return key


class CodecRuntime(Protocol):
    """Internal protocol decouples value/expr codec tables from ``JsonCodec``."""

    @property
    def models(self) -> Mapping[str, type[BaseModel]]:
        """Whitelisted Pydantic model classes."""

    @property
    def dataclasses(self) -> Mapping[str, type[Any]]:
        """Whitelisted dataclass types."""

    @property
    def enums(self) -> Mapping[str, type[Enum]]:
        """Whitelisted enum types."""

    @property
    def exceptions(self) -> Mapping[str, type[BaseException]]:
        """Whitelisted exception classes."""

    @property
    def schemas(self) -> Mapping[str, Any]:
        """Whitelisted wait schemas."""

    @property
    def predicates(self) -> Mapping[str, Callable[..., Any]]:
        """Whitelisted loop predicates."""

    @property
    def nodes(self) -> Mapping[str, NodeSpec]:
        """Whitelisted dynamic subflow node specifications."""

    def encode(self, value: Any) -> Any:
        """Encode ``value`` into a pure JSON-safe payload."""

    def decode(self, payload: Any) -> Any:
        """Decode a JSON-safe payload back into a Python value."""


@dataclasses.dataclass(slots=True)
class RegistryBundle:
    """Mutable whitelist accumulator built during ``JsonCodec`` construction."""

    models: dict[str, type[BaseModel]]
    dc_types: dict[str, type[Any]]
    enums: dict[str, type[Enum]]
    exceptions: dict[str, type[BaseException]]
    schemas: dict[str, Any]
    predicates: dict[str, Callable[..., Any]]
    nodes: dict[str, NodeSpec]


def register_schema_item(item: Any, bundle: RegistryBundle) -> None:
    """Classify and register one whitelisted schema, type, or predicate."""
    if item is None:
        return
    bundle.schemas[type_key(item)] = item
    if isinstance(item, type):
        key = type_key(item)
        if issubclass(item, BaseModel):
            bundle.models[key] = item
        elif issubclass(item, Enum):
            bundle.enums[key] = item
        elif issubclass(item, BaseException):
            bundle.exceptions[key] = item
        elif dataclasses.is_dataclass(item):
            bundle.dc_types[key] = item
        return
    for arg in get_args(item):
        register_schema_item(arg, bundle)
    if callable(item):
        bundle.predicates[callable_key(item)] = item


def _index_node_expr(
    ast_node: NodeExpr,
    bundle: RegistryBundle,
    queue: list[Expr],
    visited_expr_ids: set[int],
) -> None:
    bundle.nodes[ast_node.spec.id] = ast_node.spec
    for spawned in ast_node.spec.spawns:
        if id(spawned) not in visited_expr_ids:
            queue.append(spawned)


def _index_route_expr(ast_node: Route, bundle: RegistryBundle) -> None:
    for route_key, _ in ast_node.branches:
        if isinstance(route_key, Enum):
            enum_cls = type(route_key)
            bundle.enums[type_key(enum_cls)] = enum_cls


def _index_ast_node(
    ast_node: Expr,
    bundle: RegistryBundle,
    queue: list[Expr],
    visited_expr_ids: set[int],
) -> None:
    """Register whitelisted types/nodes discovered on one AST node."""
    if isinstance(ast_node, NodeExpr):
        _index_node_expr(ast_node, bundle, queue, visited_expr_ids)
    elif isinstance(ast_node, Wait) and ast_node.schema is not None:
        register_schema_item(ast_node.schema, bundle)
    elif isinstance(ast_node, Catch):
        for exc_cls, _ in ast_node.handlers:
            bundle.exceptions[type_key(exc_cls)] = exc_cls
    elif isinstance(ast_node, Route):
        _index_route_expr(ast_node, bundle)
    elif isinstance(ast_node, Loop) and ast_node.until is not None:
        bundle.predicates[callable_key(ast_node.until)] = ast_node.until


def collect_spawn_registries(
    nodes: Iterable[NodeSpec],
    bundle: RegistryBundle,
) -> None:
    """Register ``nodes`` and recursively traverse ``NodeSpec.spawns``."""
    queue: list[Expr] = []
    visited_expr_ids: set[int] = set()

    for spec in nodes:
        bundle.nodes[spec.id] = spec
        queue.extend(spec.spawns)

    while queue:
        current = queue.pop()
        if id(current) in visited_expr_ids:
            continue
        visited_expr_ids.add(id(current))
        for ast_node in walk_expr(current):
            _index_ast_node(ast_node, bundle, queue, visited_expr_ids)
