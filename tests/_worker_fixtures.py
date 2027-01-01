"""Top-level importable nodes and helpers for cross-process spawn worker tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from streamlet import ErrorRecord, Flow, current_context, node
from streamlet.spec import resolve_node_ref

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


@node(tags="worker")
def build_item(x: int) -> dict[str, Any]:
    return {"id": f"i-{x}", "value": x + 1}


@node(tags={"worker", "heavy"})
def scale_item(item: dict[str, Any]) -> int:
    return int(item["value"]) * 2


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
def partial_fwd_ref_node(
    item: JobItem,
    ghost: OnlyInTypeChecking,
    count: int,
) -> JobItem:
    del ghost
    return JobItem(item_id=item.item_id, value=item.value + count)


def build_state_flow() -> Flow[int]:
    return save_and_double.with_options(name="first") >> combine_with_state


def worker_invoke_by_ref(
    module: str,
    qualname: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Spawn-safe worker entry point: resolve ``(module, qualname)`` and invoke."""
    fn = resolve_node_ref(module, qualname)
    return fn(*args, **kwargs)
