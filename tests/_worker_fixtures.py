"""Top-level importable nodes and helpers for cross-process spawn worker tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from streamlet import ErrorRecord, Flow, Runtime, current_context, node
from streamlet.executors import NodeCall, run_node_callable_sync
from streamlet.serializers import dumps, loads

if TYPE_CHECKING:

    class OnlyInTypeChecking:
        marker: int


class JobItem(BaseModel):
    item_id: str
    value: int


class JobResult(BaseModel):
    item_id: str
    doubled: int
    was_model: bool
    from_state: str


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


@node
async def remote_process_item(item: JobItem, factor: int = 2) -> JobResult:
    tag = str(await current_context().state.get("worker_tag", "none"))
    return JobResult(
        item_id=item.item_id,
        doubled=item.value * factor,
        was_model=isinstance(item, JobItem),
        from_state=tag,
    )


@node
def remote_process_item_sync(item: JobItem, factor: int = 2) -> JobResult:
    tag = str(current_context().state.get_sync("worker_tag", "none"))
    return JobResult(
        item_id=item.item_id,
        doubled=item.value * factor,
        was_model=isinstance(item, JobItem),
        from_state=tag,
    )


@node
def partial_fwd_ref_node(
    item: JobItem,
    ghost: OnlyInTypeChecking,
    count: int,
) -> JobItem:
    del ghost
    return JobItem(item_id=item.item_id, value=item.value + count)


def build_state_flow() -> Flow[int]:
    return save_and_double.with_name("first") >> combine_with_state


def worker_run_serialized_call(payload: bytes) -> Any:
    call: NodeCall = loads(payload)
    return run_node_callable_sync(call)


def worker_run_serialized_flow(payload: bytes, arg: int) -> Any:
    flow = loads(payload)
    return Runtime().run(flow, arg)


def worker_roundtrip_bytes(payload: bytes) -> bytes:
    obj = loads(payload)
    return dumps(obj)
