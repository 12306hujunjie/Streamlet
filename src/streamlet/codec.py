"""Whitelist-only JSON-safe codec for checkpoints and dynamic subflows.

This L2 module implements :class:`streamlet.spi.Codec` strictly without
``importlib`` or any dynamic module loading. Every non-primitive decoded value,
``Wait.schema``, ``Catch`` exception class, ``Loop.until`` predicate, and
dynamic subflow ``NodeSpec`` must come from built-ins or explicit whitelists
configured via :class:`JsonCodec` or :meth:`JsonCodec.bind_scope`.
"""

from __future__ import annotations

import base64
import builtins
import dataclasses
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import Path, PurePath
from types import MappingProxyType
from typing import Any, Final, TypeAlias, get_args
from uuid import UUID

from pydantic import BaseModel

from streamlet.ast import (
    Bind,
    Catch,
    Error,
    Expr,
    ExprDescriptor,
    Loop,
    Map,
    Named,
    NodeExpr,
    NodeSpec,
    OutputRef,
    Par,
    Route,
    Safe,
    Seq,
    Wait,
    topology_digest,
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
from streamlet.spi import ErrorRecord, FlowStatus, NodeStatus, Result

__all__ = ["JsonCodec"]

_ENVELOPE_KEY: Final[str] = "$streamlet"
_ESCAPED_PREFIX: Final[str] = "$streamlet$"
_DESCRIPTOR_VERSION: Final[int] = 1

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


def _type_key(cls: Any) -> str:
    """Return a deterministic canonical key for a type or schema annotation."""
    if isinstance(cls, type):
        return f"{cls.__module__}.{cls.__qualname__}"
    return repr(cls)


def _callable_key(fn: Callable[..., Any]) -> str:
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
            result[_type_key(obj)] = obj
    for exc_cls in _BUILTIN_FRAMEWORK_EXCEPTIONS:
        result[_type_key(exc_cls)] = exc_cls
    return result


_BUILTIN_EXCEPTIONS: Final[Mapping[str, type[BaseException]]] = MappingProxyType(
    _build_builtin_exceptions()
)
_BUILTIN_ENUMS: Final[Mapping[str, type[Enum]]] = MappingProxyType(
    {_type_key(FlowStatus): FlowStatus, _type_key(NodeStatus): NodeStatus}
)
_BUILTIN_SCHEMAS: Final[Mapping[str, Any]] = MappingProxyType(
    {_type_key(cls): cls for cls in _BUILTIN_SCHEMA_TYPES}
)


def _escape_dict_key(key: str) -> str:
    """Bijectively escape keys starting with ``$streamlet`` to avoid tag clashes."""
    if key.startswith(_ENVELOPE_KEY):
        return _ESCAPED_PREFIX + key[len(_ENVELOPE_KEY) :]
    return key


def _unescape_dict_key(key: str) -> str:
    """Invert :func:`_escape_dict_key` back to the original user dictionary key."""
    if key.startswith(_ESCAPED_PREFIX):
        return _ENVELOPE_KEY + key[len(_ESCAPED_PREFIX) :]
    return key


@dataclasses.dataclass(slots=True)
class _RegistryBundle:
    """Mutable whitelist accumulator built during ``JsonCodec`` construction."""

    models: dict[str, type[BaseModel]]
    dc_types: dict[str, type[Any]]
    enums: dict[str, type[Enum]]
    exceptions: dict[str, type[BaseException]]
    schemas: dict[str, Any]
    predicates: dict[str, Callable[..., Any]]
    nodes: dict[str, NodeSpec]


def _register_schema_item(item: Any, bundle: _RegistryBundle) -> None:
    """Classify and register one whitelisted schema, type, or predicate."""
    if item is None:
        return
    bundle.schemas[_type_key(item)] = item
    if isinstance(item, type):
        key = _type_key(item)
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
        _register_schema_item(arg, bundle)
    if callable(item):
        bundle.predicates[_callable_key(item)] = item


def _index_node_expr(
    ast_node: NodeExpr,
    bundle: _RegistryBundle,
    queue: list[Expr],
    visited_expr_ids: set[int],
) -> None:
    bundle.nodes[ast_node.spec.id] = ast_node.spec
    for spawned in ast_node.spec.spawns:
        if id(spawned) not in visited_expr_ids:
            queue.append(spawned)


def _index_route_expr(ast_node: Route, bundle: _RegistryBundle) -> None:
    for route_key, _ in ast_node.branches:
        if isinstance(route_key, Enum):
            enum_cls = type(route_key)
            bundle.enums[_type_key(enum_cls)] = enum_cls


def _index_ast_node(
    ast_node: Expr,
    bundle: _RegistryBundle,
    queue: list[Expr],
    visited_expr_ids: set[int],
) -> None:
    """Register whitelisted types/nodes discovered on one AST node."""
    if isinstance(ast_node, NodeExpr):
        _index_node_expr(ast_node, bundle, queue, visited_expr_ids)
    elif isinstance(ast_node, Wait) and ast_node.schema is not None:
        _register_schema_item(ast_node.schema, bundle)
    elif isinstance(ast_node, Catch):
        for exc_cls, _ in ast_node.handlers:
            bundle.exceptions[_type_key(exc_cls)] = exc_cls
    elif isinstance(ast_node, Route):
        _index_route_expr(ast_node, bundle)
    elif isinstance(ast_node, Loop) and ast_node.until is not None:
        bundle.predicates[_callable_key(ast_node.until)] = ast_node.until


def _collect_spawn_registries(
    nodes: Iterable[NodeSpec],
    bundle: _RegistryBundle,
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
        bundle = _RegistryBundle(
            models={},
            dc_types={},
            enums=dict(_BUILTIN_ENUMS),
            exceptions=dict(_BUILTIN_EXCEPTIONS),
            schemas=dict(_BUILTIN_SCHEMAS),
            predicates={},
            nodes={},
        )
        for item in schemas:
            _register_schema_item(item, bundle)
        _collect_spawn_registries(nodes, bundle)
        self._apply_bundle(bundle)

    def _apply_bundle(self, bundle: _RegistryBundle) -> None:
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
        bundle = _RegistryBundle(
            models=dict(self._models),
            dc_types=dict(self._dataclasses),
            enums=dict(self._enums),
            exceptions=dict(self._exceptions),
            schemas=dict(self._schemas),
            predicates=dict(self._predicates),
            nodes=dict(self._nodes),
        )
        for item in schemas:
            _register_schema_item(item, bundle)
        _collect_spawn_registries(nodes.values(), bundle)
        scoped = type(self).__new__(type(self))
        scoped._apply_bundle(bundle)
        return scoped

    def encode(self, value: Any) -> Any:
        """Encode ``value`` into a pure JSON-safe payload."""
        val_type = type(value)
        if value is None or val_type in (bool, int, float, str):
            return value
        if val_type is list:
            return [self.encode(item) for item in value]
        if val_type is dict:
            return self._encode_dict(value)
        return self._encode_special(value)

    def _encode_dict(self, mapping: dict[Any, Any]) -> dict[str, Any]:
        if all(type(k) is str for k in mapping):
            return {_escape_dict_key(k): self.encode(v) for k, v in mapping.items()}
        return {
            _ENVELOPE_KEY: "dict",
            "items": [[self.encode(k), self.encode(v)] for k, v in mapping.items()],
        }

    def _encode_special(self, value: Any) -> dict[str, Any]:
        if value is Error:
            return {_ENVELOPE_KEY: "error_sentinel"}
        if isinstance(value, Enum):
            return {
                _ENVELOPE_KEY: "enum",
                "type": _type_key(type(value)),
                "value": self.encode(value.value),
            }
        if isinstance(value, BaseModel):
            return {
                _ENVELOPE_KEY: "model",
                "type": _type_key(type(value)),
                "data": value.model_dump(mode="json"),
            }
        handler = _SPECIAL_ENCODERS.get(type(value))
        if handler is not None:
            return handler(self, value)
        return self._encode_fallback(value)

    def _encode_fallback(self, value: Any) -> dict[str, Any]:
        if isinstance(value, PurePath):
            return {_ENVELOPE_KEY: "path", "value": str(value)}
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            fields = {
                f.name: self.encode(getattr(value, f.name))
                for f in dataclasses.fields(value)
                if f.init
            }
            return {
                _ENVELOPE_KEY: "dataclass",
                "type": _type_key(type(value)),
                "fields": fields,
            }
        raise TypeError(
            f"JsonCodec cannot encode unsupported type {type(value).__qualname__!r}"
        )

    def decode(self, payload: Any) -> Any:
        """Decode a JSON-safe payload back into a runtime Python value."""
        if payload is None or isinstance(payload, (bool, int, float, str)):
            return payload
        if isinstance(payload, list):
            return [self.decode(item) for item in payload]
        if isinstance(payload, dict):
            tag = payload.get(_ENVELOPE_KEY)
            if tag is not None:
                return self._decode_envelope(tag, payload)
            return {_unescape_dict_key(k): self.decode(v) for k, v in payload.items()}
        raise WiringError(
            "JsonCodec cannot decode unexpected payload type "
            f"{type(payload).__name__!r}"
        )

    def _decode_envelope(self, tag: Any, payload: Mapping[str, Any]) -> Any:
        if not isinstance(tag, str):
            raise WiringError(f"Invalid JsonCodec envelope tag: {tag!r}")
        decoder = _ENVELOPE_DECODERS.get(tag)
        if decoder is None:
            raise WiringError(f"Unknown JsonCodec envelope tag {tag!r}")
        return decoder(self, payload)

    def _encode_expr_value(self, value: Any, expr_ids: Mapping[int, int]) -> Any:
        if isinstance(value, OutputRef):
            ref_id = expr_ids.get(id(value.target))
            if ref_id is None:
                raise WiringError(
                    "Cannot encode OutputRef targeting a node outside the subflow"
                )
            return {_ENVELOPE_KEY: "output_ref", "ref_id": ref_id}
        return self.encode(value)

    def _decode_expr_value(
        self,
        payload: Any,
        decoded_by_id: Mapping[int, Expr],
    ) -> Any:
        if isinstance(payload, dict) and payload.get(_ENVELOPE_KEY) == "output_ref":
            ref_id = payload.get("ref_id")
            if not isinstance(ref_id, int) or ref_id not in decoded_by_id:
                raise ReplayDeterminismError(
                    f"OutputRef references unknown AST node id {ref_id!r}"
                )
            return OutputRef(target=decoded_by_id[ref_id])
        return self.decode(payload)

    def encode_expr(self, expr: Expr) -> ExprDescriptor:
        """Encode a dynamically spawned AST into an :class:`ExprDescriptor`."""
        expr_ids: dict[int, int] = {}
        for node in walk_expr(expr):
            expr_ids.setdefault(id(node), len(expr_ids))
        payload = _encode_ast_node(self, expr, expr_ids)
        return ExprDescriptor(
            kind=payload["kind"],
            payload=payload,
            topology_digest=topology_digest(expr),
            version=_DESCRIPTOR_VERSION,
        )

    def decode_expr(self, descriptor: ExprDescriptor) -> Expr:
        """Reconstruct a dynamically spawned AST expression using the whitelist."""
        if descriptor.version != _DESCRIPTOR_VERSION:
            raise WiringError(
                f"Unsupported ExprDescriptor version {descriptor.version}; "
                f"expected {_DESCRIPTOR_VERSION}"
            )
        if not isinstance(descriptor.payload, Mapping):
            raise WiringError("ExprDescriptor payload must be a mapping")
        decoded_by_id: dict[int, Expr] = {}
        expr = _decode_ast_node(self, descriptor.payload, decoded_by_id)
        if descriptor.topology_digest:
            actual = topology_digest(expr)
            if actual != descriptor.topology_digest:
                raise ReplayDeterminismError(
                    f"Decoded ExprDescriptor digest mismatch: expected "
                    f"{descriptor.topology_digest}, got {actual}"
                )
        return expr


# ---------------------------------------------------------------------------
# Table-driven special value encoders
# ---------------------------------------------------------------------------


def _enc_tuple(codec: JsonCodec, value: tuple[Any, ...]) -> dict[str, Any]:
    return {_ENVELOPE_KEY: "tuple", "items": [codec.encode(x) for x in value]}


def _enc_set(codec: JsonCodec, value: set[Any]) -> dict[str, Any]:
    return {_ENVELOPE_KEY: "set", "items": [codec.encode(x) for x in value]}


def _enc_frozenset(codec: JsonCodec, value: frozenset[Any]) -> dict[str, Any]:
    return {_ENVELOPE_KEY: "frozenset", "items": [codec.encode(x) for x in value]}


def _enc_bytes(_codec: JsonCodec, value: bytes) -> dict[str, Any]:
    return {
        _ENVELOPE_KEY: "bytes",
        "value": base64.b64encode(value).decode("ascii"),
    }


def _enc_datetime(_codec: JsonCodec, value: datetime) -> dict[str, Any]:
    return {_ENVELOPE_KEY: "datetime", "value": value.isoformat()}


def _enc_date(_codec: JsonCodec, value: date) -> dict[str, Any]:
    return {_ENVELOPE_KEY: "date", "value": value.isoformat()}


def _enc_time(_codec: JsonCodec, value: time) -> dict[str, Any]:
    return {_ENVELOPE_KEY: "time", "value": value.isoformat()}


def _enc_timedelta(_codec: JsonCodec, value: timedelta) -> dict[str, Any]:
    return {
        _ENVELOPE_KEY: "timedelta",
        "days": value.days,
        "seconds": value.seconds,
        "microseconds": value.microseconds,
    }


def _enc_uuid(_codec: JsonCodec, value: UUID) -> dict[str, Any]:
    return {_ENVELOPE_KEY: "uuid", "value": str(value)}


def _enc_decimal(_codec: JsonCodec, value: Decimal) -> dict[str, Any]:
    return {_ENVELOPE_KEY: "decimal", "value": str(value)}


def _enc_error_record(codec: JsonCodec, value: ErrorRecord) -> dict[str, Any]:
    return {
        _ENVELOPE_KEY: "error_record",
        "type_name": value.type_name,
        "type_mro": list(value.type_mro),
        "message": value.message,
        "retryable": value.retryable,
        "cause": codec.encode(value.cause),
    }


def _enc_result(codec: JsonCodec, value: Result[Any]) -> dict[str, Any]:
    return {
        _ENVELOPE_KEY: "result",
        "ok": value.ok,
        "value": codec.encode(value.value),
        "error": codec.encode(value.error),
    }


def _enc_pause_token(_codec: JsonCodec, value: PauseToken) -> dict[str, Any]:
    return {
        _ENVELOPE_KEY: "pause_token",
        "step_path": value.step_path,
        "key": value.key,
        "schema_name": value.schema_name,
        "created_at_ns": value.created_at_ns,
        "deadline_ns": value.deadline_ns,
    }


def _enc_expr_descriptor(
    _codec: JsonCodec,
    value: ExprDescriptor,
) -> dict[str, Any]:
    return {
        _ENVELOPE_KEY: "expr_descriptor",
        "kind": value.kind,
        "payload": value.payload,
        "topology_digest": value.topology_digest,
        "version": value.version,
    }


_SpecialEncoderFn: TypeAlias = Callable[[JsonCodec, Any], dict[str, Any]]

_SPECIAL_ENCODERS: Final[dict[type[Any], _SpecialEncoderFn]] = {
    tuple: _enc_tuple,
    set: _enc_set,
    frozenset: _enc_frozenset,
    bytes: _enc_bytes,
    datetime: _enc_datetime,
    date: _enc_date,
    time: _enc_time,
    timedelta: _enc_timedelta,
    UUID: _enc_uuid,
    Decimal: _enc_decimal,
    ErrorRecord: _enc_error_record,
    Result: _enc_result,
    PauseToken: _enc_pause_token,
    ExprDescriptor: _enc_expr_descriptor,
}


# ---------------------------------------------------------------------------
# Table-driven envelope decoders
# ---------------------------------------------------------------------------


def _dec_dict(codec: JsonCodec, payload: Mapping[str, Any]) -> dict[Any, Any]:
    return {codec.decode(k): codec.decode(v) for k, v in payload["items"]}


def _dec_tuple(codec: JsonCodec, payload: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(codec.decode(x) for x in payload["items"])


def _dec_set(codec: JsonCodec, payload: Mapping[str, Any]) -> set[Any]:
    return {codec.decode(x) for x in payload["items"]}


def _dec_frozenset(codec: JsonCodec, payload: Mapping[str, Any]) -> frozenset[Any]:
    return frozenset(codec.decode(x) for x in payload["items"])


def _dec_bytes(_codec: JsonCodec, payload: Mapping[str, Any]) -> bytes:
    return base64.b64decode(payload["value"].encode("ascii"))


def _dec_datetime(_codec: JsonCodec, payload: Mapping[str, Any]) -> datetime:
    return datetime.fromisoformat(payload["value"])


def _dec_date(_codec: JsonCodec, payload: Mapping[str, Any]) -> date:
    return date.fromisoformat(payload["value"])


def _dec_time(_codec: JsonCodec, payload: Mapping[str, Any]) -> time:
    return time.fromisoformat(payload["value"])


def _dec_timedelta(_codec: JsonCodec, payload: Mapping[str, Any]) -> timedelta:
    return timedelta(
        days=payload["days"],
        seconds=payload["seconds"],
        microseconds=payload["microseconds"],
    )


def _dec_uuid(_codec: JsonCodec, payload: Mapping[str, Any]) -> UUID:
    return UUID(payload["value"])


def _dec_decimal(_codec: JsonCodec, payload: Mapping[str, Any]) -> Decimal:
    return Decimal(payload["value"])


def _dec_path(_codec: JsonCodec, payload: Mapping[str, Any]) -> Path:
    return Path(payload["value"])


def _dec_error_sentinel(_codec: JsonCodec, _payload: Mapping[str, Any]) -> Any:
    return Error


def _dec_error_record(codec: JsonCodec, payload: Mapping[str, Any]) -> ErrorRecord:
    return ErrorRecord(
        type_name=payload["type_name"],
        type_mro=tuple(payload["type_mro"]),
        message=payload["message"],
        retryable=payload["retryable"],
        cause=codec.decode(payload["cause"]),
    )


def _dec_result(codec: JsonCodec, payload: Mapping[str, Any]) -> Result[Any]:
    return Result(
        ok=payload["ok"],
        value=codec.decode(payload["value"]),
        error=codec.decode(payload["error"]),
    )


def _dec_pause_token(_codec: JsonCodec, payload: Mapping[str, Any]) -> PauseToken:
    return PauseToken(
        step_path=payload["step_path"],
        key=payload["key"],
        schema_name=payload["schema_name"],
        created_at_ns=payload["created_at_ns"],
        deadline_ns=payload["deadline_ns"],
    )


def _dec_expr_descriptor(
    _codec: JsonCodec,
    payload: Mapping[str, Any],
) -> ExprDescriptor:
    return ExprDescriptor(
        kind=payload["kind"],
        payload=payload["payload"],
        topology_digest=payload["topology_digest"],
        version=payload["version"],
    )


def _dec_enum(codec: JsonCodec, payload: Mapping[str, Any]) -> Enum:
    type_name = payload["type"]
    enum_cls = codec._enums.get(type_name)
    if enum_cls is None:
        raise WiringError(
            f"Enum {type_name!r} is not whitelisted in JsonCodec; "
            "register it via JsonCodec(schemas=...) or bind_scope"
        )
    return enum_cls(codec.decode(payload["value"]))


def _dec_model(codec: JsonCodec, payload: Mapping[str, Any]) -> BaseModel:
    type_name = payload["type"]
    model_cls = codec._models.get(type_name)
    if model_cls is None:
        raise WiringError(
            f"Model {type_name!r} is not whitelisted in JsonCodec; "
            "register it via JsonCodec(schemas=...) or bind_scope"
        )
    return model_cls.model_validate(payload["data"])


def _dec_dataclass(codec: JsonCodec, payload: Mapping[str, Any]) -> Any:
    type_name = payload["type"]
    dc_cls = codec._dataclasses.get(type_name)
    if dc_cls is None:
        raise WiringError(
            f"Dataclass {type_name!r} is not whitelisted in JsonCodec; "
            "register it via JsonCodec(schemas=...) or bind_scope"
        )
    decoded_fields = {
        name: codec.decode(val) for name, val in payload["fields"].items()
    }
    return dc_cls(**decoded_fields)


_EnvelopeDecoderFn: TypeAlias = Callable[[JsonCodec, Mapping[str, Any]], Any]

_ENVELOPE_DECODERS: Final[dict[str, _EnvelopeDecoderFn]] = {
    "dict": _dec_dict,
    "tuple": _dec_tuple,
    "set": _dec_set,
    "frozenset": _dec_frozenset,
    "bytes": _dec_bytes,
    "datetime": _dec_datetime,
    "date": _dec_date,
    "time": _dec_time,
    "timedelta": _dec_timedelta,
    "uuid": _dec_uuid,
    "decimal": _dec_decimal,
    "path": _dec_path,
    "error_sentinel": _dec_error_sentinel,
    "error_record": _dec_error_record,
    "result": _dec_result,
    "pause_token": _dec_pause_token,
    "expr_descriptor": _dec_expr_descriptor,
    "enum": _dec_enum,
    "model": _dec_model,
    "dataclass": _dec_dataclass,
}


# ---------------------------------------------------------------------------
# Table-driven AST ExprDescriptor encoders / decoders
# ---------------------------------------------------------------------------


def _enc_ast_node(
    _codec: JsonCodec,
    expr: NodeExpr,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {"kind": "node", "id": expr_ids[id(expr)], "node_id": expr.spec.id}


def _enc_ast_bind(
    codec: JsonCodec,
    expr: Bind,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "bind",
        "id": expr_ids[id(expr)],
        "expr": _encode_ast_node(codec, expr.expr, expr_ids),
        "args": [codec._encode_expr_value(arg, expr_ids) for arg in expr.args],
        "kwargs": {
            k: codec._encode_expr_value(v, expr_ids) for k, v in expr.kwargs.items()
        },
    }


def _enc_ast_seq(
    codec: JsonCodec,
    expr: Seq,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "seq",
        "id": expr_ids[id(expr)],
        "steps": [_encode_ast_node(codec, step, expr_ids) for step in expr.steps],
    }


def _enc_ast_par(
    codec: JsonCodec,
    expr: Par,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "par",
        "id": expr_ids[id(expr)],
        "branches": [
            _encode_ast_node(codec, branch, expr_ids) for branch in expr.branches
        ],
    }


def _enc_ast_map(
    codec: JsonCodec,
    expr: Map,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "map",
        "id": expr_ids[id(expr)],
        "body": _encode_ast_node(codec, expr.body, expr_ids),
        "concurrency": expr.concurrency,
    }


def _enc_ast_route(
    codec: JsonCodec,
    expr: Route,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "route",
        "id": expr_ids[id(expr)],
        "branches": [
            [codec.encode(key), _encode_ast_node(codec, branch, expr_ids)]
            for key, branch in expr.branches
        ],
        "default": (
            None
            if expr.default is None
            else _encode_ast_node(codec, expr.default, expr_ids)
        ),
    }


def _enc_ast_catch(
    codec: JsonCodec,
    expr: Catch,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "catch",
        "id": expr_ids[id(expr)],
        "primary": _encode_ast_node(codec, expr.primary, expr_ids),
        "handlers": [
            [_type_key(exc_cls), _encode_ast_node(codec, handler, expr_ids)]
            for exc_cls, handler in expr.handlers
        ],
        "default": (
            None
            if expr.default is None
            else _encode_ast_node(codec, expr.default, expr_ids)
        ),
    }


def _enc_ast_safe(
    codec: JsonCodec,
    expr: Safe,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "safe",
        "id": expr_ids[id(expr)],
        "expr": _encode_ast_node(codec, expr.expr, expr_ids),
    }


def _enc_ast_loop(
    codec: JsonCodec,
    expr: Loop,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "loop",
        "id": expr_ids[id(expr)],
        "body": _encode_ast_node(codec, expr.body, expr_ids),
        "max_steps": expr.max_steps,
        "until": None if expr.until is None else _callable_key(expr.until),
    }


def _enc_ast_wait(
    _codec: JsonCodec,
    expr: Wait,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "wait",
        "id": expr_ids[id(expr)],
        "key": expr.key,
        "schema": None if expr.schema is None else _type_key(expr.schema),
        "timeout_s": expr.timeout_s,
    }


def _enc_ast_named(
    codec: JsonCodec,
    expr: Named,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "named",
        "id": expr_ids[id(expr)],
        "alias": expr.alias,
        "expr": _encode_ast_node(codec, expr.expr, expr_ids),
    }


_ExprEncoderFn: TypeAlias = Callable[
    [JsonCodec, Any, Mapping[int, int]], dict[str, Any]
]

_EXPR_ENCODERS: Final[dict[type[Any], _ExprEncoderFn]] = {
    NodeExpr: _enc_ast_node,
    Bind: _enc_ast_bind,
    Seq: _enc_ast_seq,
    Par: _enc_ast_par,
    Map: _enc_ast_map,
    Route: _enc_ast_route,
    Catch: _enc_ast_catch,
    Safe: _enc_ast_safe,
    Loop: _enc_ast_loop,
    Wait: _enc_ast_wait,
    Named: _enc_ast_named,
}


def _encode_ast_node(
    codec: JsonCodec,
    expr: Expr,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return _EXPR_ENCODERS[type(expr)](codec, expr, expr_ids)


def _dec_ast_node(
    codec: JsonCodec,
    payload: Mapping[str, Any],
    _decoded_by_id: dict[int, Expr],
) -> NodeExpr:
    node_id = payload["node_id"]
    spec = codec._nodes.get(node_id)
    if spec is None:
        raise ReplayDeterminismError(
            f"Unknown node_id {node_id!r} in ExprDescriptor; "
            "declare it in @node(spawns=...) or JsonCodec.bind_scope"
        )
    return NodeExpr(spec=spec)


def _dec_ast_bind(
    codec: JsonCodec,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Bind:
    inner = _decode_ast_node(codec, payload["expr"], decoded_by_id)
    args = tuple(codec._decode_expr_value(a, decoded_by_id) for a in payload["args"])
    kwargs = {
        k: codec._decode_expr_value(v, decoded_by_id)
        for k, v in payload["kwargs"].items()
    }
    return Bind(expr=inner, args=args, kwargs=kwargs)


def _dec_ast_seq(
    codec: JsonCodec,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Seq:
    steps = tuple(_decode_ast_node(codec, s, decoded_by_id) for s in payload["steps"])
    return Seq(steps=steps)


def _dec_ast_par(
    codec: JsonCodec,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Par:
    branches = tuple(
        _decode_ast_node(codec, b, decoded_by_id) for b in payload["branches"]
    )
    return Par(branches=branches)


def _dec_ast_map(
    codec: JsonCodec,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Map:
    body = _decode_ast_node(codec, payload["body"], decoded_by_id)
    return Map(body=body, concurrency=payload["concurrency"])


def _dec_ast_route(
    codec: JsonCodec,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Route:
    branches = tuple(
        (codec.decode(key), _decode_ast_node(codec, branch, decoded_by_id))
        for key, branch in payload["branches"]
    )
    raw_default = payload["default"]
    default = (
        None
        if raw_default is None
        else _decode_ast_node(codec, raw_default, decoded_by_id)
    )
    return Route(branches=branches, default=default)


def _dec_ast_catch(
    codec: JsonCodec,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Catch:
    primary = _decode_ast_node(codec, payload["primary"], decoded_by_id)
    handlers: list[tuple[type[BaseException], Expr]] = []
    for exc_key, handler_payload in payload["handlers"]:
        exc_cls = codec._exceptions.get(exc_key)
        if exc_cls is None:
            raise WiringError(
                f"Exception type {exc_key!r} is not whitelisted in JsonCodec; "
                "register it via JsonCodec(schemas=...) or bind_scope"
            )
        handler_expr = _decode_ast_node(codec, handler_payload, decoded_by_id)
        handlers.append((exc_cls, handler_expr))
    raw_default = payload["default"]
    default = (
        None
        if raw_default is None
        else _decode_ast_node(codec, raw_default, decoded_by_id)
    )
    return Catch(primary=primary, handlers=tuple(handlers), default=default)


def _dec_ast_safe(
    codec: JsonCodec,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Safe:
    return Safe(expr=_decode_ast_node(codec, payload["expr"], decoded_by_id))


def _dec_ast_loop(
    codec: JsonCodec,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Loop:
    body = _decode_ast_node(codec, payload["body"], decoded_by_id)
    until_key = payload["until"]
    if until_key is None:
        until = None
    else:
        until = codec._predicates.get(until_key)
        if until is None:
            raise WiringError(
                f"Loop predicate {until_key!r} is not whitelisted in JsonCodec; "
                "declare it via @node(spawns=...) or JsonCodec(schemas=...)"
            )
    return Loop(body=body, max_steps=payload["max_steps"], until=until)


def _dec_ast_wait(
    codec: JsonCodec,
    payload: Mapping[str, Any],
    _decoded_by_id: dict[int, Expr],
) -> Wait:
    schema_key = payload["schema"]
    if schema_key is None:
        schema = None
    else:
        if schema_key not in codec._schemas:
            raise WiringError(
                f"Wait schema {schema_key!r} is not whitelisted in JsonCodec; "
                "register it via JsonCodec(schemas=...) or bind_scope"
            )
        schema = codec._schemas[schema_key]
    return Wait(key=payload["key"], schema=schema, timeout_s=payload["timeout_s"])


def _dec_ast_named(
    codec: JsonCodec,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Named:
    return Named(
        alias=payload["alias"],
        expr=_decode_ast_node(codec, payload["expr"], decoded_by_id),
    )


_ExprDecoderFn: TypeAlias = Callable[
    [JsonCodec, Mapping[str, Any], dict[int, Expr]], Expr
]

_EXPR_DECODERS: Final[dict[str, _ExprDecoderFn]] = {
    "node": _dec_ast_node,
    "bind": _dec_ast_bind,
    "seq": _dec_ast_seq,
    "par": _dec_ast_par,
    "map": _dec_ast_map,
    "route": _dec_ast_route,
    "catch": _dec_ast_catch,
    "safe": _dec_ast_safe,
    "loop": _dec_ast_loop,
    "wait": _dec_ast_wait,
    "named": _dec_ast_named,
}


def _decode_ast_node(
    codec: JsonCodec,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Expr:
    node_id = payload.get("id")
    if isinstance(node_id, int) and node_id in decoded_by_id:
        return decoded_by_id[node_id]
    kind = payload.get("kind")
    decoder = _EXPR_DECODERS.get(kind) if isinstance(kind, str) else None
    if decoder is None:
        raise WiringError(f"Unknown AST node kind in ExprDescriptor: {kind!r}")
    expr = decoder(codec, payload, decoded_by_id)
    if isinstance(node_id, int):
        decoded_by_id[node_id] = expr
    return expr
