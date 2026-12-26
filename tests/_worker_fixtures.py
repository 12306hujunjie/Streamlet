"""Top-level importable nodes and helpers for cross-process spawn worker tests."""

from __future__ import annotations

from typing import Any

from streamlet import Flow, Runtime, current_flow, named, node
from streamlet.spi import NodeCall, dumps, loads, run_node_callable_sync


@node
def double_value(x: int) -> int:
    return x * 2


@node(id="custom.alias", name="adder", meta={"tier": "worker"})
def add_numbers(a: int, b: int) -> int:
    return a + b


@node
def read_remaining_timeout(x: int) -> tuple[int, bool]:
    rem = current_flow().node.remaining_timeout()
    return x, (rem is not None and 0.0 < rem <= 5.0)


@node
def combine_with_orig(x: int, orig: int) -> int:
    return x + orig


def build_ref_flow() -> Flow[int]:
    first = named("first", double_value)
    return first >> combine_with_orig(orig=first.out)


def worker_run_serialized_call(payload: bytes) -> Any:
    call: NodeCall = loads(payload)
    return run_node_callable_sync(call)


def worker_run_serialized_compiled(payload: bytes, arg: int) -> Any:
    compiled = loads(payload)
    return Runtime().run(compiled, arg)


def worker_roundtrip_bytes(payload: bytes) -> bytes:
    obj = loads(payload)
    return dumps(obj)
