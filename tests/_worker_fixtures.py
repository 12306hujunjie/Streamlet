"""Top-level importable nodes and helpers for cross-process spawn worker tests."""

from __future__ import annotations

from typing import Any

from streamlet import ErrorRecord, Flow, Runtime, current_context, node
from streamlet.executors import NodeCall, run_node_callable_sync
from streamlet.serializers import dumps, loads


def default_fallback_zero() -> int:
    return 0


def recover_with_error(err: ErrorRecord) -> str:
    return f"recovered:{err.node_name}:{err.attempts}:{err.message}"


async def async_recover_with_error(err: ErrorRecord) -> str:
    return f"async:{err.node_name}:{err.attempts}:{err.message}"


@node
def double_value(x: int) -> int:
    return x * 2


@node(name="adder", metadata={"tier": "worker"})
def add_numbers(a: int, b: int) -> int:
    return a + b


@node
def read_remaining_timeout(x: int) -> tuple[int, bool]:
    rem = current_context().node.remaining_timeout()
    return x, (rem is not None and 0.0 < rem <= 5.0)


@node
def save_and_double(x: int) -> int:
    current_context().state.set_sync("orig", x * 2)
    return x * 2


@node
def combine_with_state(x: int) -> int:
    orig = current_context().state.get_sync("orig", 0)
    return x + int(orig)


@node(fallback=recover_with_error)
def fail_with_fallback(x: int) -> int:
    raise ValueError(f"boom:{x}")


def build_state_flow() -> Flow[int]:
    return save_and_double.with_name("first") >> combine_with_state


def worker_run_serialized_call(payload: bytes) -> Any:
    call: NodeCall = loads(payload)
    return run_node_callable_sync(call)


def worker_run_serialized_compiled(payload: bytes, arg: int) -> Any:
    compiled = loads(payload)
    return Runtime().run(compiled, arg)


def worker_roundtrip_bytes(payload: bytes) -> bytes:
    obj = loads(payload)
    return dumps(obj)
