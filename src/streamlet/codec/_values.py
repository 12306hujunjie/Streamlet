"""JSON-safe value encoders and whitelist envelope decoders."""

from __future__ import annotations

import base64
import dataclasses
from collections.abc import Callable, Mapping
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import Path, PurePath
from typing import Any, Final, TypeAlias
from uuid import UUID

from pydantic import BaseModel

from streamlet.ast import Error, ExprDescriptor
from streamlet.codec._registry import (
    ENVELOPE_KEY,
    CodecRuntime,
    escape_dict_key,
    type_key,
    unescape_dict_key,
)
from streamlet.exceptions import PauseToken, WiringError
from streamlet.spi import ErrorRecord, Result

__all__ = ["decode_value", "encode_value"]


def _encode_dict(codec: CodecRuntime, mapping: dict[Any, Any]) -> dict[str, Any]:
    if all(type(k) is str for k in mapping):
        return {escape_dict_key(k): codec.encode(v) for k, v in mapping.items()}
    return {
        ENVELOPE_KEY: "dict",
        "items": [[codec.encode(k), codec.encode(v)] for k, v in mapping.items()],
    }


def _encode_fallback(codec: CodecRuntime, value: Any) -> dict[str, Any]:
    if isinstance(value, PurePath):
        return {ENVELOPE_KEY: "path", "value": str(value)}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {
            f.name: codec.encode(getattr(value, f.name))
            for f in dataclasses.fields(value)
            if f.init
        }
        return {
            ENVELOPE_KEY: "dataclass",
            "type": type_key(type(value)),
            "fields": fields,
        }
    raise TypeError(
        f"JsonCodec cannot encode unsupported type {type(value).__qualname__!r}"
    )


def _encode_special(codec: CodecRuntime, value: Any) -> dict[str, Any]:
    if value is Error:
        return {ENVELOPE_KEY: "error_sentinel"}
    if isinstance(value, Enum):
        return {
            ENVELOPE_KEY: "enum",
            "type": type_key(type(value)),
            "value": codec.encode(value.value),
        }
    if isinstance(value, BaseModel):
        return {
            ENVELOPE_KEY: "model",
            "type": type_key(type(value)),
            "data": value.model_dump(mode="json"),
        }
    handler = _SPECIAL_ENCODERS.get(type(value))
    if handler is not None:
        return handler(codec, value)
    return _encode_fallback(codec, value)


def encode_value(codec: CodecRuntime, value: Any) -> Any:
    """Encode ``value`` into a pure JSON-safe payload."""
    val_type = type(value)
    if value is None or val_type in (bool, int, float, str):
        return value
    if val_type is list:
        return [codec.encode(item) for item in value]
    if val_type is dict:
        return _encode_dict(codec, value)
    return _encode_special(codec, value)


def _decode_envelope(
    codec: CodecRuntime,
    tag: Any,
    payload: Mapping[str, Any],
) -> Any:
    if not isinstance(tag, str):
        raise WiringError(f"Invalid JsonCodec envelope tag: {tag!r}")
    decoder = _ENVELOPE_DECODERS.get(tag)
    if decoder is None:
        raise WiringError(f"Unknown JsonCodec envelope tag {tag!r}")
    return decoder(codec, payload)


def decode_value(codec: CodecRuntime, payload: Any) -> Any:
    """Decode a JSON-safe payload back into a runtime Python value."""
    if payload is None or isinstance(payload, (bool, int, float, str)):
        return payload
    if isinstance(payload, list):
        return [codec.decode(item) for item in payload]
    if isinstance(payload, dict):
        tag = payload.get(ENVELOPE_KEY)
        if tag is not None:
            return _decode_envelope(codec, tag, payload)
        return {unescape_dict_key(k): codec.decode(v) for k, v in payload.items()}
    raise WiringError(
        f"JsonCodec cannot decode unexpected payload type {type(payload).__name__!r}"
    )


def _enc_tuple(codec: CodecRuntime, value: tuple[Any, ...]) -> dict[str, Any]:
    return {ENVELOPE_KEY: "tuple", "items": [codec.encode(x) for x in value]}


def _enc_set(codec: CodecRuntime, value: set[Any]) -> dict[str, Any]:
    return {ENVELOPE_KEY: "set", "items": [codec.encode(x) for x in value]}


def _enc_frozenset(codec: CodecRuntime, value: frozenset[Any]) -> dict[str, Any]:
    return {ENVELOPE_KEY: "frozenset", "items": [codec.encode(x) for x in value]}


def _enc_bytes(_codec: CodecRuntime, value: bytes) -> dict[str, Any]:
    return {
        ENVELOPE_KEY: "bytes",
        "value": base64.b64encode(value).decode("ascii"),
    }


def _enc_datetime(_codec: CodecRuntime, value: datetime) -> dict[str, Any]:
    return {ENVELOPE_KEY: "datetime", "value": value.isoformat()}


def _enc_date(_codec: CodecRuntime, value: date) -> dict[str, Any]:
    return {ENVELOPE_KEY: "date", "value": value.isoformat()}


def _enc_time(_codec: CodecRuntime, value: time) -> dict[str, Any]:
    return {ENVELOPE_KEY: "time", "value": value.isoformat()}


def _enc_timedelta(_codec: CodecRuntime, value: timedelta) -> dict[str, Any]:
    return {
        ENVELOPE_KEY: "timedelta",
        "days": value.days,
        "seconds": value.seconds,
        "microseconds": value.microseconds,
    }


def _enc_uuid(_codec: CodecRuntime, value: UUID) -> dict[str, Any]:
    return {ENVELOPE_KEY: "uuid", "value": str(value)}


def _enc_decimal(_codec: CodecRuntime, value: Decimal) -> dict[str, Any]:
    return {ENVELOPE_KEY: "decimal", "value": str(value)}


def _enc_error_record(codec: CodecRuntime, value: ErrorRecord) -> dict[str, Any]:
    return {
        ENVELOPE_KEY: "error_record",
        "type_name": value.type_name,
        "type_mro": list(value.type_mro),
        "message": value.message,
        "retryable": value.retryable,
        "cause": codec.encode(value.cause),
    }


def _enc_result(codec: CodecRuntime, value: Result[Any]) -> dict[str, Any]:
    return {
        ENVELOPE_KEY: "result",
        "ok": value.ok,
        "value": codec.encode(value.value),
        "error": codec.encode(value.error),
    }


def _enc_pause_token(_codec: CodecRuntime, value: PauseToken) -> dict[str, Any]:
    return {
        ENVELOPE_KEY: "pause_token",
        "step_path": value.step_path,
        "key": value.key,
        "schema_name": value.schema_name,
        "created_at_ns": value.created_at_ns,
        "deadline_ns": value.deadline_ns,
    }


def _enc_expr_descriptor(
    _codec: CodecRuntime,
    value: ExprDescriptor,
) -> dict[str, Any]:
    return {
        ENVELOPE_KEY: "expr_descriptor",
        "kind": value.kind,
        "payload": value.payload,
        "topology_digest": value.topology_digest,
        "version": value.version,
    }


_SpecialEncoderFn: TypeAlias = Callable[[CodecRuntime, Any], dict[str, Any]]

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


def _dec_dict(codec: CodecRuntime, payload: Mapping[str, Any]) -> dict[Any, Any]:
    return {codec.decode(k): codec.decode(v) for k, v in payload["items"]}


def _dec_tuple(codec: CodecRuntime, payload: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(codec.decode(x) for x in payload["items"])


def _dec_set(codec: CodecRuntime, payload: Mapping[str, Any]) -> set[Any]:
    return {codec.decode(x) for x in payload["items"]}


def _dec_frozenset(codec: CodecRuntime, payload: Mapping[str, Any]) -> frozenset[Any]:
    return frozenset(codec.decode(x) for x in payload["items"])


def _dec_bytes(_codec: CodecRuntime, payload: Mapping[str, Any]) -> bytes:
    return base64.b64decode(payload["value"].encode("ascii"))


def _dec_datetime(_codec: CodecRuntime, payload: Mapping[str, Any]) -> datetime:
    return datetime.fromisoformat(payload["value"])


def _dec_date(_codec: CodecRuntime, payload: Mapping[str, Any]) -> date:
    return date.fromisoformat(payload["value"])


def _dec_time(_codec: CodecRuntime, payload: Mapping[str, Any]) -> time:
    return time.fromisoformat(payload["value"])


def _dec_timedelta(_codec: CodecRuntime, payload: Mapping[str, Any]) -> timedelta:
    return timedelta(
        days=payload["days"],
        seconds=payload["seconds"],
        microseconds=payload["microseconds"],
    )


def _dec_uuid(_codec: CodecRuntime, payload: Mapping[str, Any]) -> UUID:
    return UUID(payload["value"])


def _dec_decimal(_codec: CodecRuntime, payload: Mapping[str, Any]) -> Decimal:
    return Decimal(payload["value"])


def _dec_path(_codec: CodecRuntime, payload: Mapping[str, Any]) -> Path:
    return Path(payload["value"])


def _dec_error_sentinel(_codec: CodecRuntime, _payload: Mapping[str, Any]) -> Any:
    return Error


def _dec_error_record(codec: CodecRuntime, payload: Mapping[str, Any]) -> ErrorRecord:
    return ErrorRecord(
        type_name=payload["type_name"],
        type_mro=tuple(payload["type_mro"]),
        message=payload["message"],
        retryable=payload["retryable"],
        cause=codec.decode(payload["cause"]),
    )


def _dec_result(codec: CodecRuntime, payload: Mapping[str, Any]) -> Result[Any]:
    return Result(
        ok=payload["ok"],
        value=codec.decode(payload["value"]),
        error=codec.decode(payload["error"]),
    )


def _dec_pause_token(_codec: CodecRuntime, payload: Mapping[str, Any]) -> PauseToken:
    return PauseToken(
        step_path=payload["step_path"],
        key=payload["key"],
        schema_name=payload["schema_name"],
        created_at_ns=payload["created_at_ns"],
        deadline_ns=payload["deadline_ns"],
    )


def _dec_expr_descriptor(
    _codec: CodecRuntime,
    payload: Mapping[str, Any],
) -> ExprDescriptor:
    return ExprDescriptor(
        kind=payload["kind"],
        payload=payload["payload"],
        topology_digest=payload["topology_digest"],
        version=payload["version"],
    )


def _dec_enum(codec: CodecRuntime, payload: Mapping[str, Any]) -> Enum:
    type_name = payload["type"]
    enum_cls = codec.enums.get(type_name)
    if enum_cls is None:
        raise WiringError(
            f"Enum {type_name!r} is not whitelisted in JsonCodec; "
            "register it via JsonCodec(schemas=...) or bind_scope"
        )
    return enum_cls(codec.decode(payload["value"]))


def _dec_model(codec: CodecRuntime, payload: Mapping[str, Any]) -> BaseModel:
    type_name = payload["type"]
    model_cls = codec.models.get(type_name)
    if model_cls is None:
        raise WiringError(
            f"Model {type_name!r} is not whitelisted in JsonCodec; "
            "register it via JsonCodec(schemas=...) or bind_scope"
        )
    return model_cls.model_validate(payload["data"])


def _dec_dataclass(codec: CodecRuntime, payload: Mapping[str, Any]) -> Any:
    type_name = payload["type"]
    dc_cls = codec.dataclasses.get(type_name)
    if dc_cls is None:
        raise WiringError(
            f"Dataclass {type_name!r} is not whitelisted in JsonCodec; "
            "register it via JsonCodec(schemas=...) or bind_scope"
        )
    decoded_fields = {
        name: codec.decode(val) for name, val in payload["fields"].items()
    }
    return dc_cls(**decoded_fields)


_EnvelopeDecoderFn: TypeAlias = Callable[[CodecRuntime, Mapping[str, Any]], Any]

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
