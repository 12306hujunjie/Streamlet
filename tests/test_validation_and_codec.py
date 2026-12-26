"""Contract tests for Streamlet v3 Pydantic validation and whitelist JsonCodec."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import json
import subprocess
import sys
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from enum import Enum, IntEnum
from pathlib import Path
from typing import Annotated, Any, ForwardRef, TypedDict
from uuid import UUID

import pytest
from pydantic import BaseModel, Field
from typing_extensions import TypedDict as ExtTypedDict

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
)
from streamlet.checkpointer import InMemoryCheckpointer
from streamlet.codec import JsonCodec
from streamlet.evaluator import Evaluator
from streamlet.exceptions import (
    FlowPausedSignal,
    InputValidationError,
    OutputValidationError,
    PauseToken,
    ReplayDeterminismError,
    WiringError,
)
from streamlet.spi import (
    UNSET,
    BackendCapabilities,
    Codec,
    ErrorRecord,
    ExecutionHost,
    FlowStatus,
    NodeCall,
    NodeOutcome,
    NodeStatus,
    Result,
    SignalPaused,
    SignalRequest,
    SignalResult,
    SignalValue,
)
from streamlet.validation import (
    clear_adapter_cache,
    get_type_adapter,
    validate_call_args,
    validate_return_value,
    validate_value,
)
from streamlet.validator import compile_flow

CODEC_PACKAGE_DIR = Path(__file__).resolve().parents[1] / "src" / "streamlet" / "codec"


# ---------------------------------------------------------------------------
# Shared test schemas, models, dataclasses, enums, exceptions & callables
# ---------------------------------------------------------------------------


class _OrderModel(BaseModel):
    order_id: str
    amount: int = Field(gt=0)
    created: datetime | None = None


class _StdlibTypedDict(TypedDict):
    name: str
    count: int


class _ExtTypedDict(ExtTypedDict):
    label: str
    score: float


@dataclasses.dataclass
class _ItemDC:
    sku: str
    qty: int
    computed: int = dataclasses.field(init=False, default=99)


@dataclasses.dataclass(frozen=True)
class _NestedDC:
    item: _ItemDC
    tags: frozenset[str]


class _ColorEnum(Enum):
    RED = "red"
    BLUE = "blue"


class _CodeIntEnum(IntEnum):
    OK = 200
    ERR = 500


class _StrEnum(str, Enum):
    FAST = "fast"
    SLOW = "slow"


class _CustomDomainError(Exception):
    pass


class _UnregisteredModel(BaseModel):
    secret: str


class _UnregisteredEnum(Enum):
    X = "x"


@dataclasses.dataclass
class _UnregisteredDC:
    x: int


class _UnsupportedObj:
    pass


class _CallableValidator:
    def __call__(self, x: int) -> int:
        return x + 1


class _FakeForwardRef:
    """Mimics Py 3.14 annotationlib.ForwardRef duck-type shape."""

    def __init__(self, arg: str) -> None:
        self.__forward_arg__ = arg


_FakeForwardRef.__name__ = "ForwardRef"


def _add_ints(a: int, b: int = 2) -> int:
    return a + b


def _varargs_and_kwargs(
    first: int,
    *rest: int,
    **extra: float,
) -> tuple[int, tuple[int, ...], dict[str, float]]:
    return first, rest, extra


def _returns_none(x: int) -> None:
    del x


def _no_annotations(x, y=1):  # type: ignore[no-untyped-def]
    return x + y


def _partial_unresolvable(
    x: int,
    other: MissingForwardType,  # type: ignore[name-defined]  # noqa: F821
) -> int:
    return x


def _annotated_param(
    x: Annotated[_OrderModel, "meta"],
    y: Annotated[int, Field(ge=10)],
) -> int:
    return x.amount + y


def _until_ge_three(val: int) -> bool:
    return val >= 3


class _UntilCallable:
    def __call__(self, val: int) -> bool:
        return val > 0


def _step_add_one(x: int) -> int:
    return x + 1


def _step_double(x: int) -> int:
    return x * 2


def _step_sum(a: int, b: int) -> int:
    return a + b


def _step_make_int_dict(x: int) -> dict[int, str]:
    return {x: f"val-{x}"}


def _node(
    node_id: str,
    name: str,
    fn: Any,
    *,
    spawns: tuple[Expr, ...] = (),
) -> NodeExpr:
    return NodeExpr(
        spec=NodeSpec(
            id=node_id,
            name=name,
            fn=fn,
            is_async=False,
            spawns=spawns,
        )
    )


# ---------------------------------------------------------------------------
# 1. Validation: TypeAdapter Cache, Negative Cache, BaseModel/TypedDict (-W error)
# ---------------------------------------------------------------------------


def test_type_adapter_cache_negative_cache_and_zero_config_warnings() -> None:
    clear_adapter_cache()

    # Positive cache hit returns exact same TypeAdapter instance.
    adapter1 = get_type_adapter(int)
    adapter2 = get_type_adapter(int)
    assert adapter1 is not None
    assert adapter1 is adapter2

    # BaseModel, stdlib TypedDict, typing_extensions TypedDict, dataclass, and Annotated
    # must build TypeAdapters cleanly under `-W error` (zero config-unused warnings).
    for ann in (
        _OrderModel,
        Annotated[_OrderModel, "extra"],
        _StdlibTypedDict,
        _ExtTypedDict,
        _ItemDC,
        list[_OrderModel],
    ):
        adapter = get_type_adapter(ann)
        assert adapter is not None

    # Validate values directly on BaseModel, stdlib TypedDict, ext TypedDict, dataclass.
    model = validate_value({"order_id": "o1", "amount": "5"}, _OrderModel)
    assert isinstance(model, _OrderModel)
    assert model.amount == 5

    td_std = validate_value({"name": "a", "count": "3"}, _StdlibTypedDict)
    assert td_std == {"name": "a", "count": 3}

    td_ext = validate_value({"label": "b", "score": "1.5"}, _ExtTypedDict)
    assert td_ext == {"label": "b", "score": 1.5}

    dc_val = validate_value({"sku": "s1", "qty": "2"}, _ItemDC)
    assert dc_val == _ItemDC(sku="s1", qty=2)

    # Negative cache: Any, object, Parameter.empty, incomplete ForwardRef, invalid type.
    for non_adaptable in (
        Any,
        object,
        inspect.Parameter.empty,
        ForwardRef("TotallyMissingForwardRefType"),
        12345,  # invalid type triggers TypeAdapter construction exception
    ):
        assert get_type_adapter(non_adaptable) is None
        assert get_type_adapter(non_adaptable) is None

    # Unhashable annotation bypasses LRU cache cleanly without crashing.
    assert get_type_adapter(["unhashable"]) is None

    # clear_adapter_cache creates a fresh TypeAdapter on next lookup.
    clear_adapter_cache()
    adapter3 = get_type_adapter(int)
    assert adapter3 is not None and adapter3 is not adapter1


def test_validate_call_args_and_validate_return_value() -> None:
    # Coercion & validation across positional, default, *args, **kwargs, Annotated.
    v_args, v_kwargs = validate_call_args(_add_ints, ("3",), {"b": "4"})
    assert v_args == (3, 4)
    assert v_kwargs == {}

    va_args, va_kwargs = validate_call_args(
        _varargs_and_kwargs, ("1", "2", "3"), {"k": "2.5"}
    )
    assert va_args == (1, 2, 3)
    assert va_kwargs == {"k": 2.5}

    ann_args, ann_kwargs = validate_call_args(
        _annotated_param,
        ({"order_id": "o2", "amount": 10}, "12"),
        {},
    )
    assert isinstance(ann_args[0], _OrderModel)
    assert ann_args[1] == 12
    assert ann_kwargs == {}

    # Unannotated function passes through unchanged.
    assert validate_call_args(_no_annotations, ("raw",), {"y": "val"}) == (
        ("raw", "val"),
        {},
    )

    # Callable object instance (get_type_hints falls back to per-param resolution).
    assert validate_call_args(_CallableValidator(), ("7",), {}) == ((7,), {})

    # Function with mixed annotated/unannotated params + unresolvable ref!
    def _mixed_unresolvable(  # type: ignore[no-untyped-def]
        x: int,
        unannotated,
        other: MissingForwardType,  # type: ignore[name-defined]  # noqa: F821
    ) -> int:
        return x + int(unannotated)

    p_args, p_kwargs = validate_call_args(_mixed_unresolvable, ("9", 1, object()), {})
    assert p_args[:2] == (9, 1)
    assert p_kwargs == {}
    with pytest.raises(InputValidationError) as bad_partial:
        validate_call_args(_partial_unresolvable, ("not-int", object()), {})
    assert bad_partial.value.retryable is False
    assert bad_partial.value.__cause__ is not None

    # Unannotated return + unresolvable param (no return hint in fallback).
    def _unresolvable_no_ret(x: MissingType):  # type: ignore[name-defined,no-untyped-def]  # noqa: F821
        return x

    assert validate_call_args(_unresolvable_no_ret, ("ok",), {}) == (("ok",), {})

    # Mixed annotated & unannotated normal function hits `if name not in hints:`.
    def _mixed_normal(a: int, b):  # type: ignore[no-untyped-def]
        return a, b

    assert validate_call_args(_mixed_normal, ("5", "raw"), {}) == ((5, "raw"), {})

    # Duck-typed ForwardRef / raw ForwardRef fallback.
    def _synthetic_fn(a: Any, b: Any, c: Any) -> Any:
        return a, b, c

    _synthetic_fn.__annotations__ = {
        "a": ForwardRef("int"),
        "b": _FakeForwardRef("str"),
        "c": int,
        "return": ForwardRef("MissingRetType"),
    }
    syn_args, _ = validate_call_args(_synthetic_fn, ("4", "hello", "6"), {})
    assert syn_args == (4, "hello", 6)
    assert validate_return_value(_synthetic_fn, "anything") == "anything"

    # Binding error (missing required arg or bad kwarg) raises InputValidationError.
    with pytest.raises(InputValidationError, match="Argument binding failed"):
        validate_call_args(_add_ints, (), {})

    # Input validation error on *args, **kwargs, and regular param preserves __cause__.
    with pytest.raises(InputValidationError) as err_arg:
        validate_call_args(_add_ints, ("bad",), {})
    assert err_arg.value.retryable is False
    assert err_arg.value.__cause__ is not None

    with pytest.raises(InputValidationError):
        validate_call_args(_varargs_and_kwargs, (1, "bad"), {})
    with pytest.raises(InputValidationError):
        validate_call_args(_varargs_and_kwargs, (1,), {"x": "bad"})

    # Return validation: valid, -> None, invalid -> OutputValidationError, unannotated.
    assert validate_return_value(_add_ints, "42") == 42
    assert validate_return_value(_returns_none, None) is None
    assert validate_return_value(_no_annotations, "unvalidated") == "unvalidated"

    with pytest.raises(OutputValidationError) as err_ret:
        validate_return_value(_returns_none, 123)
    assert err_ret.value.retryable is False
    assert err_ret.value.__cause__ is not None

    # Direct validate_value with empty context prefix & pass-through on Any.
    assert validate_value("raw", Any) == "raw"
    with pytest.raises(OutputValidationError):
        validate_value("bad", int, is_output=True)


# ---------------------------------------------------------------------------
# 2. JsonCodec: Zero importlib, JSON Round-Trip, Bijective Escaping, Whitelist
# ---------------------------------------------------------------------------


def test_codec_source_has_zero_importlib_and_no_anyio() -> None:
    codec_files = sorted(CODEC_PACKAGE_DIR.rglob("*.py"))
    assert codec_files, f"Expected codec submodules under {CODEC_PACKAGE_DIR}"
    for py_file in codec_files:
        tree = ast.parse(
            py_file.read_text(encoding="utf-8"),
            filename=str(py_file),
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root not in {"importlib", "anyio"}, (
                        f"{py_file.name}: Forbidden import: {root}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                assert root not in {"importlib", "anyio"}, (
                    f"{py_file.name}: Forbidden import: {root}"
                )
            elif isinstance(node, ast.Attribute):
                assert node.attr != "import_module", f"{py_file.name}: import_module"
            elif isinstance(node, ast.Name):
                assert node.id != "__import__", f"{py_file.name}: __import__"

    code = (
        "import sys, streamlet.codec, streamlet.validation; "
        "assert 'anyio' not in sys.modules, 'anyio loaded unexpectedly'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_json_codec_full_round_trip_and_bijective_key_escaping() -> None:
    codec = JsonCodec(
        schemas=(
            _OrderModel,
            _ItemDC,
            _NestedDC,
            _ColorEnum,
            _CodeIntEnum,
            _StrEnum,
            _CustomDomainError,
            list[_OrderModel],  # generic annotation exercises get_args registration
            None,
        )
    )
    assert isinstance(codec, Codec)

    root_cause = ErrorRecord.from_exception(KeyError("inner"))
    outer_err = ErrorRecord(
        type_name="builtins.RuntimeError",
        type_mro=("builtins.RuntimeError", "builtins.Exception"),
        message="outer",
        retryable=True,
        cause=root_cause,
    )
    token = PauseToken(
        step_path="/s0/wait[approve]",
        key="approve",
        schema_name="_OrderModel",
        created_at_ns=12345,
        deadline_ns=99999,
    )
    desc = ExprDescriptor(kind="node", payload={"id": 0}, topology_digest="abc")

    samples: list[Any] = [
        None,
        True,
        False,
        0,
        42,
        -3.14,
        "hello 世界",
        [1, "two", [3]],
        (1, "two", (3, 4)),
        {1, 2, 3},
        frozenset({"a", "b"}),
        b"\x00\xffstreamlet",
        {"plain": 1, "nested": {"k": [1, 2]}},
        # Non-str dictionary keys: int, tuple, bool, Enum, StrEnum!
        {1: "one", 2: "two"},
        {(1, 2): "pair", True: "yes", False: "no"},
        {_ColorEnum.RED: 1, _CodeIntEnum.OK: 2, _StrEnum.FAST: 3},
        # Stdlib & Streamlet built-ins:
        datetime(2026, 5, 1, 12, 30, 45, tzinfo=timezone.utc),
        date(2026, 5, 1),
        time(12, 30, 45, 123456),
        timedelta(days=2, seconds=3600, microseconds=500),
        UUID("12345678-1234-5678-1234-567812345678"),
        Decimal("123.4560"),
        Path("/tmp/streamlet/report.json"),
        FlowStatus.PAUSED,
        NodeStatus.RETRYING,
        Result.success({"x": 1}),
        Result.failure(outer_err),
        outer_err,
        token,
        desc,
        Error,
        # Whitelisted user types:
        _OrderModel(
            order_id="ord-1",
            amount=50,
            created=datetime(2026, 1, 1, tzinfo=timezone.utc),
        ),
        _NestedDC(item=_ItemDC(sku="abc", qty=3), tags=frozenset({"t1"})),
        _ColorEnum.BLUE,
        _CodeIntEnum.ERR,
        _StrEnum.SLOW,
    ]

    for original in samples:
        encoded = codec.encode(original)
        # Must survive strict JSON serialization round-trip!
        json_wire = json.dumps(encoded)
        decoded = codec.decode(json.loads(json_wire))
        assert decoded == original
        assert type(decoded) is type(original)
        if original is Error:
            assert decoded is Error

    # Bijective reserved-key escaping (flat & nested & double-prefixed).
    tricky_dicts: list[dict[str, Any]] = [
        {"$streamlet": "tuple", "items": [1, 2]},
        {"$streamlet$": "already_escaped"},
        {"$streamlet$$": "double_escaped"},
        {"$streamlet_other": "suffix"},
        {
            "$streamlet": "model",
            "nested": {
                "$streamlet": "error_sentinel",
                "$streamlet$": {"$streamlet": "dict", "items": []},
            },
        },
    ]
    for d in tricky_dicts:
        wire = json.dumps(codec.encode(d))
        assert codec.decode(json.loads(wire)) == d


def test_json_codec_whitelist_security_and_bind_scope_immutability() -> None:
    base = JsonCodec()

    # Unsupported type on encode raises TypeError.
    with pytest.raises(TypeError, match="cannot encode unsupported type"):
        base.encode(_UnsupportedObj())

    # Unexpected non-JSON payload type or invalid/unknown envelope tag on decode.
    with pytest.raises(WiringError, match="unexpected payload type"):
        base.decode(object())
    with pytest.raises(WiringError, match="Invalid JsonCodec envelope tag"):
        base.decode({"$streamlet": 123})
    with pytest.raises(WiringError, match="Unknown JsonCodec envelope tag"):
        base.decode({"$streamlet": "evil_import", "module": "os"})

    # Unregistered model, dataclass, and enum fail on decode (no dynamic import!).
    for value in (
        _UnregisteredModel(secret="x"),
        _UnregisteredDC(x=1),
        _UnregisteredEnum.X,
    ):
        encoded = base.encode(value)
        with pytest.raises(WiringError, match="not whitelisted in JsonCodec"):
            base.decode(encoded)

    # bind_scope returns a new scoped codec without mutating parent codec.
    scoped = base.bind_scope(
        schemas=(_UnregisteredModel, _UnregisteredDC, _UnregisteredEnum),
        nodes={},
    )
    assert scoped.decode(scoped.encode(_UnregisteredModel(secret="ok"))) == (
        _UnregisteredModel(secret="ok")
    )
    with pytest.raises(WiringError, match="not whitelisted in JsonCodec"):
        base.decode(base.encode(_UnregisteredModel(secret="ok")))


def test_json_codec_encode_decode_expr_all_eleven_nodes_and_security() -> None:
    a = _node("pkg:a", "a", _step_add_one)
    b = _node("pkg:b", "b", _step_double)
    c = _node("pkg:c", "c", _step_sum)
    named_a = Named(alias="first", expr=a)
    wait_typed = Wait(key="approve", schema=_OrderModel, timeout_s=30.0)
    wait_plain = Wait(key="ping", schema=None)

    # Construct a rich expression exercising all 11 AST node types + OutputRef + Error.
    full_expr = Seq(
        steps=(
            named_a,
            Bind(expr=c, args=(OutputRef(target=named_a),), kwargs={"b": 5}),
            Par(branches=(a, Safe(expr=b))),
            Map(body=a, concurrency=2),
            Route(
                branches=((_ColorEnum.RED, b), ("go", wait_plain)),
                default=wait_typed,
            ),
            Route(branches=(("only", a),), default=None),
            Catch(
                primary=a,
                handlers=((_CustomDomainError, Bind(expr=b, args=(Error,))),),
                default=b,
            ),
            Catch(primary=a, handlers=((ValueError, b),), default=None),
            Loop(body=a, max_steps=4, until=_until_ge_three),
            Loop(body=a, max_steps=2, until=None),
            Loop(body=a, max_steps=2, until=_UntilCallable()),
        )
    )

    # Register via parent node's spawns + bind_scope (including repeated spawn dedup).
    spawner_inner = _node(
        "pkg:sp_inner", "sp_inner", _step_add_one, spawns=(full_expr,)
    )
    spawner_outer = _node(
        "pkg:sp_outer",
        "sp_outer",
        _step_add_one,
        spawns=(full_expr, spawner_inner),
    )
    codec = JsonCodec().bind_scope(
        schemas=(_UntilCallable(),),
        nodes={spawner_outer.spec.id: spawner_outer.spec},
    )

    desc = codec.encode_expr(full_expr)
    # Must survive JSON serialization losslessly!
    wire_desc = codec.decode(json.loads(json.dumps(codec.encode(desc))))
    assert isinstance(wire_desc, ExprDescriptor)
    restored = codec.decode_expr(wire_desc)
    assert restored == full_expr

    # OutputRef inside decoded expression keeps exact object identity to target node!
    assert isinstance(restored, Seq)
    restored_named = restored.steps[0]
    restored_bind = restored.steps[1]
    assert isinstance(restored_bind, Bind)
    assert isinstance(restored_bind.args[0], OutputRef)
    assert restored_bind.args[0].target is restored_named

    # Error cases in encode_expr / decode_expr:
    orphan = _node("pkg:orphan", "orphan", _step_add_one)
    with pytest.raises(WiringError, match="outside the subflow"):
        codec.encode_expr(Bind(expr=a, kwargs={"x": OutputRef(target=orphan)}))

    with pytest.raises(WiringError, match="Unsupported ExprDescriptor version"):
        codec.decode_expr(ExprDescriptor(kind="node", payload={}, version=2))
    with pytest.raises(WiringError, match="payload must be a mapping"):
        codec.decode_expr(ExprDescriptor(kind="node", payload="bad"))
    with pytest.raises(WiringError, match="Unknown AST node kind"):
        codec.decode_expr(ExprDescriptor(kind="evil", payload={"kind": "evil"}))
    with pytest.raises(ReplayDeterminismError, match="digest mismatch"):
        codec.decode_expr(
            ExprDescriptor(
                kind=desc.kind,
                payload=desc.payload,
                topology_digest="0" * 64,
            )
        )
    with pytest.raises(ReplayDeterminismError, match="unknown AST node id"):
        codec.decode_expr(
            ExprDescriptor(
                kind="bind",
                payload={
                    "kind": "bind",
                    "id": 0,
                    "expr": {"kind": "node", "id": 1, "node_id": "pkg:a"},
                    "args": [{"$streamlet": "output_ref", "ref_id": 999}],
                    "kwargs": {},
                },
            )
        )

    # Strict whitelist rejection when decoding into an empty JsonCodec:
    empty_codec = JsonCodec()
    with pytest.raises(ReplayDeterminismError, match="Unknown node_id"):
        empty_codec.decode_expr(codec.encode_expr(a))

    only_nodes = JsonCodec(nodes=(a.spec, b.spec))
    with pytest.raises(WiringError, match="Wait schema .* not whitelisted"):
        only_nodes.decode_expr(codec.encode_expr(wait_typed))
    with pytest.raises(WiringError, match="Exception type .* not whitelisted"):
        only_nodes.decode_expr(
            codec.encode_expr(Catch(primary=a, handlers=((_CustomDomainError, b),)))
        )
    with pytest.raises(WiringError, match="Loop predicate .* not whitelisted"):
        only_nodes.decode_expr(
            codec.encode_expr(Loop(body=a, max_steps=2, until=_until_ge_three))
        )

    # Descriptor without topology_digest skips digest comparison cleanly.
    no_digest_desc = ExprDescriptor(
        kind="node",
        payload={"kind": "node", "id": 0, "node_id": "pkg:a"},
        topology_digest="",
    )
    assert only_nodes.decode_expr(no_digest_desc) == a


# ---------------------------------------------------------------------------
# 3. End-to-End Evaluator + InMemoryCheckpointer + JsonCodec Integration
# ---------------------------------------------------------------------------


_E2E_SUBFLOW = Seq(
    steps=(
        Bind(expr=_node("e2e:mk", "mk", _step_make_int_dict), args=(7,)),
        Wait(key="confirm", schema=_OrderModel),
        _node("e2e:id", "id", _step_add_one),
    )
)


@dataclasses.dataclass(frozen=True)
class _DynamicTag:
    expr: Expr


def _e2e_spawn() -> _DynamicTag:
    return _DynamicTag(_E2E_SUBFLOW)


def _e2e_extract_amount(order: _OrderModel) -> int:
    return order.amount


_E2E_SUBFLOW_COMPLETE = Seq(
    steps=(
        Bind(expr=_node("e2e:mk", "mk", _step_make_int_dict), args=(7,)),
        Wait(key="confirm", schema=_OrderModel),
        _node("e2e:amt", "amt", _e2e_extract_amount),
    )
)


def _e2e_spawn_complete() -> _DynamicTag:
    return _DynamicTag(_E2E_SUBFLOW_COMPLETE)


class _SimpleEvalBackend:
    """Minimal backend for Evaluator + Checkpointer + JsonCodec integration test."""

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities()

    async def run_node(self, call: NodeCall, host: ExecutionHost) -> NodeOutcome:
        del host
        res = call.spec.fn(*call.args, **call.kwargs)
        if isinstance(res, _DynamicTag):
            return NodeOutcome(value=res.expr, is_subflow=True)
        return NodeOutcome(value=res)

    async def run_parallel(
        self, branches: Any, *, concurrency: int | None = None
    ) -> list[Any]:
        del concurrency
        return [await b() for b in branches]

    async def resolve(self, value: Any) -> Any:
        return value

    async def wait_signal(self, req: SignalRequest) -> SignalResult:
        if req.signal is UNSET:
            return SignalPaused(
                PauseToken(step_path=req.step_path, key=req.key, created_at_ns=1)
            )
        val = validate_value(req.signal, req.schema) if req.schema else req.signal
        return SignalValue(value=val)

    async def shield(self, fn: Any) -> Any:
        return await fn()

    def now_ns(self) -> int:
        return 100

    def new_run_id(self) -> str:
        return "e2e-run"

    def is_replaying(self) -> bool:
        return False


async def test_evaluator_checkpointer_json_codec_pause_resume_with_subflow() -> None:
    cp = InMemoryCheckpointer()
    codec = JsonCodec()
    ev = Evaluator(_SimpleEvalBackend(), checkpointer=cp, codec=codec)

    spawner = _node(
        "e2e:spawner",
        "spawner",
        _e2e_spawn_complete,
        spawns=(_E2E_SUBFLOW_COMPLETE,),
    )
    mk_dict = _node("e2e:top_dict", "top_dict", _step_make_int_dict)
    flow = Seq(steps=(mk_dict, spawner))
    compile_flow(flow)

    with pytest.raises(FlowPausedSignal) as pause_info:
        await ev.aexecute(flow, args=(3,), run_id="e2e-1")
    assert pause_info.value.tokens[0].key == "confirm"

    # Verify stored payloads & subflow descriptor are 100% JSON-serializable!
    steps = await cp.load_steps("e2e-1")
    json.dumps(steps["/s0/@top_dict"].payload)
    assert steps["/s1/@spawner"].subflow is not None
    json.dumps(steps["/s1/@spawner"].subflow.payload)

    result = await ev.aresume(
        flow,
        "e2e-1",
        signals={"confirm": {"order_id": "ord-9", "amount": 42}},
    )
    assert result == 42
    # Idempotent resume decodes persisted result cleanly.
    assert await ev.aresume(flow, "e2e-1") == 42
