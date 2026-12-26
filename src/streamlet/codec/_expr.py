"""AST ``Expr`` <-> ``ExprDescriptor`` whitelist encoders and decoders."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Final, TypeAlias

from streamlet.ast import (
    Bind,
    Catch,
    Expr,
    ExprDescriptor,
    Loop,
    Map,
    Named,
    NodeExpr,
    OutputRef,
    Par,
    Route,
    Safe,
    Seq,
    Wait,
    topology_digest,
    walk_expr,
)
from streamlet.codec._registry import (
    DESCRIPTOR_VERSION,
    ENVELOPE_KEY,
    CodecRuntime,
    callable_key,
    type_key,
)
from streamlet.exceptions import ReplayDeterminismError, WiringError

__all__ = ["decode_expr_descriptor", "encode_expr_descriptor"]


def _encode_expr_value(
    codec: CodecRuntime,
    value: Any,
    expr_ids: Mapping[int, int],
) -> Any:
    if isinstance(value, OutputRef):
        ref_id = expr_ids.get(id(value.target))
        if ref_id is None:
            raise WiringError(
                "Cannot encode OutputRef targeting a node outside the subflow"
            )
        return {ENVELOPE_KEY: "output_ref", "ref_id": ref_id}
    return codec.encode(value)


def _decode_expr_value(
    codec: CodecRuntime,
    payload: Any,
    decoded_by_id: Mapping[int, Expr],
) -> Any:
    if isinstance(payload, dict) and payload.get(ENVELOPE_KEY) == "output_ref":
        ref_id = payload.get("ref_id")
        if not isinstance(ref_id, int) or ref_id not in decoded_by_id:
            raise ReplayDeterminismError(
                f"OutputRef references unknown AST node id {ref_id!r}"
            )
        return OutputRef(target=decoded_by_id[ref_id])
    return codec.decode(payload)


def _enc_ast_node(
    _codec: CodecRuntime,
    expr: NodeExpr,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {"kind": "node", "id": expr_ids[id(expr)], "node_id": expr.spec.id}


def _enc_ast_bind(
    codec: CodecRuntime,
    expr: Bind,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "bind",
        "id": expr_ids[id(expr)],
        "expr": _encode_ast_node(codec, expr.expr, expr_ids),
        "args": [_encode_expr_value(codec, arg, expr_ids) for arg in expr.args],
        "kwargs": {
            k: _encode_expr_value(codec, v, expr_ids) for k, v in expr.kwargs.items()
        },
    }


def _enc_ast_seq(
    codec: CodecRuntime,
    expr: Seq,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "seq",
        "id": expr_ids[id(expr)],
        "steps": [_encode_ast_node(codec, step, expr_ids) for step in expr.steps],
    }


def _enc_ast_par(
    codec: CodecRuntime,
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
    codec: CodecRuntime,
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
    codec: CodecRuntime,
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
    codec: CodecRuntime,
    expr: Catch,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "catch",
        "id": expr_ids[id(expr)],
        "primary": _encode_ast_node(codec, expr.primary, expr_ids),
        "handlers": [
            [type_key(exc_cls), _encode_ast_node(codec, handler, expr_ids)]
            for exc_cls, handler in expr.handlers
        ],
        "default": (
            None
            if expr.default is None
            else _encode_ast_node(codec, expr.default, expr_ids)
        ),
    }


def _enc_ast_safe(
    codec: CodecRuntime,
    expr: Safe,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "safe",
        "id": expr_ids[id(expr)],
        "expr": _encode_ast_node(codec, expr.expr, expr_ids),
    }


def _enc_ast_loop(
    codec: CodecRuntime,
    expr: Loop,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "loop",
        "id": expr_ids[id(expr)],
        "body": _encode_ast_node(codec, expr.body, expr_ids),
        "max_steps": expr.max_steps,
        "until": None if expr.until is None else callable_key(expr.until),
    }


def _enc_ast_wait(
    _codec: CodecRuntime,
    expr: Wait,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return {
        "kind": "wait",
        "id": expr_ids[id(expr)],
        "key": expr.key,
        "schema": None if expr.schema is None else type_key(expr.schema),
        "timeout_s": expr.timeout_s,
    }


def _enc_ast_named(
    codec: CodecRuntime,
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
    [CodecRuntime, Any, Mapping[int, int]], dict[str, Any]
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
    codec: CodecRuntime,
    expr: Expr,
    expr_ids: Mapping[int, int],
) -> dict[str, Any]:
    return _EXPR_ENCODERS[type(expr)](codec, expr, expr_ids)


def _dec_ast_node(
    codec: CodecRuntime,
    payload: Mapping[str, Any],
    _decoded_by_id: dict[int, Expr],
) -> NodeExpr:
    node_id = payload["node_id"]
    spec = codec.nodes.get(node_id)
    if spec is None:
        raise ReplayDeterminismError(
            f"Unknown node_id {node_id!r} in ExprDescriptor; "
            "declare it in @node(spawns=...) or JsonCodec.bind_scope"
        )
    return NodeExpr(spec=spec)


def _dec_ast_bind(
    codec: CodecRuntime,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Bind:
    inner = _decode_ast_node(codec, payload["expr"], decoded_by_id)
    args = tuple(_decode_expr_value(codec, a, decoded_by_id) for a in payload["args"])
    kwargs = {
        k: _decode_expr_value(codec, v, decoded_by_id)
        for k, v in payload["kwargs"].items()
    }
    return Bind(expr=inner, args=args, kwargs=kwargs)


def _dec_ast_seq(
    codec: CodecRuntime,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Seq:
    steps = tuple(_decode_ast_node(codec, s, decoded_by_id) for s in payload["steps"])
    return Seq(steps=steps)


def _dec_ast_par(
    codec: CodecRuntime,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Par:
    branches = tuple(
        _decode_ast_node(codec, b, decoded_by_id) for b in payload["branches"]
    )
    return Par(branches=branches)


def _dec_ast_map(
    codec: CodecRuntime,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Map:
    body = _decode_ast_node(codec, payload["body"], decoded_by_id)
    return Map(body=body, concurrency=payload["concurrency"])


def _dec_ast_route(
    codec: CodecRuntime,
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
    codec: CodecRuntime,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Catch:
    primary = _decode_ast_node(codec, payload["primary"], decoded_by_id)
    handlers: list[tuple[type[BaseException], Expr]] = []
    for exc_key, handler_payload in payload["handlers"]:
        exc_cls = codec.exceptions.get(exc_key)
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
    codec: CodecRuntime,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Safe:
    return Safe(expr=_decode_ast_node(codec, payload["expr"], decoded_by_id))


def _dec_ast_loop(
    codec: CodecRuntime,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Loop:
    body = _decode_ast_node(codec, payload["body"], decoded_by_id)
    until_key = payload["until"]
    if until_key is None:
        until = None
    else:
        until = codec.predicates.get(until_key)
        if until is None:
            raise WiringError(
                f"Loop predicate {until_key!r} is not whitelisted in JsonCodec; "
                "declare it via @node(spawns=...) or JsonCodec(schemas=...)"
            )
    return Loop(body=body, max_steps=payload["max_steps"], until=until)


def _dec_ast_wait(
    codec: CodecRuntime,
    payload: Mapping[str, Any],
    _decoded_by_id: dict[int, Expr],
) -> Wait:
    schema_key = payload["schema"]
    if schema_key is None:
        schema = None
    else:
        if schema_key not in codec.schemas:
            raise WiringError(
                f"Wait schema {schema_key!r} is not whitelisted in JsonCodec; "
                "register it via JsonCodec(schemas=...) or bind_scope"
            )
        schema = codec.schemas[schema_key]
    return Wait(key=payload["key"], schema=schema, timeout_s=payload["timeout_s"])


def _dec_ast_named(
    codec: CodecRuntime,
    payload: Mapping[str, Any],
    decoded_by_id: dict[int, Expr],
) -> Named:
    return Named(
        alias=payload["alias"],
        expr=_decode_ast_node(codec, payload["expr"], decoded_by_id),
    )


_ExprDecoderFn: TypeAlias = Callable[
    [CodecRuntime, Mapping[str, Any], dict[int, Expr]], Expr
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
    codec: CodecRuntime,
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


def encode_expr_descriptor(codec: CodecRuntime, expr: Expr) -> ExprDescriptor:
    """Encode a dynamically spawned AST into an :class:`ExprDescriptor`."""
    expr_ids: dict[int, int] = {}
    for node in walk_expr(expr):
        expr_ids.setdefault(id(node), len(expr_ids))
    payload = _encode_ast_node(codec, expr, expr_ids)
    return ExprDescriptor(
        kind=payload["kind"],
        payload=payload,
        topology_digest=topology_digest(expr),
        version=DESCRIPTOR_VERSION,
    )


def decode_expr_descriptor(
    codec: CodecRuntime,
    descriptor: ExprDescriptor,
) -> Expr:
    """Reconstruct a dynamically spawned AST expression using the whitelist."""
    if descriptor.version != DESCRIPTOR_VERSION:
        raise WiringError(
            f"Unsupported ExprDescriptor version {descriptor.version}; "
            f"expected {DESCRIPTOR_VERSION}"
        )
    if not isinstance(descriptor.payload, Mapping):
        raise WiringError("ExprDescriptor payload must be a mapping")
    decoded_by_id: dict[int, Expr] = {}
    expr = _decode_ast_node(codec, descriptor.payload, decoded_by_id)
    if descriptor.topology_digest:
        actual = topology_digest(expr)
        if actual != descriptor.topology_digest:
            raise ReplayDeterminismError(
                f"Decoded ExprDescriptor digest mismatch: expected "
                f"{descriptor.topology_digest}, got {actual}"
            )
    return expr
