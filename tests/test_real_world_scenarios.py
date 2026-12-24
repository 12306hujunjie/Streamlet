"""Realistic end-to-end business workflow scenarios."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel

from streamlet import Depends, Engine, Flow, RetryPolicy, loop, node, safe
from streamlet.plugins import TaskStatus
from tests.conftest import EchoWorker, Order, RecordingObserver, StrictKeyedStore


class _FraudReport(BaseModel):
    ok: bool
    score: float


class _InventoryReport(BaseModel):
    reserved: bool
    warehouse: str


async def test_ecommerce_order_fulfillment_pipeline() -> None:
    @node
    def ingest_order(payload: Order) -> Order:
        tier = "vip" if payload.amount >= 500 else "standard"
        return payload.model_copy(update={"tier": tier})

    @node
    def fraud_check(order: Order) -> _FraudReport:
        return _FraudReport(ok=order.amount < 5000, score=0.12)

    @node
    def reserve_inventory(order: Order) -> _InventoryReport:
        return _InventoryReport(reserved=True, warehouse="us-west-1")

    @node
    def evaluate_decision(fraud: _FraudReport, inv: _InventoryReport) -> str:
        return "approve" if (fraud.ok and inv.reserved) else "reject"

    @node
    def charge_and_ship(order: Annotated[Order, Depends(ingest_order)]) -> str:
        return f"shipped:{order.order_id}:{order.tier}"

    @node
    def reject_order(order: Annotated[Order, Depends(ingest_order)]) -> str:
        return f"rejected:{order.order_id}"

    @node
    def notify_customer(status_msg: str) -> str:
        if status_msg.startswith("rejected"):
            raise RuntimeError("notification gateway busy")
        return f"sent:{status_msg}"

    workflow = (
        ingest_order
        >> [fraud_check, reserve_inventory]
        >> evaluate_decision
        >> {"approve": charge_and_ship, "reject": reject_order}
        >> safe(notify_customer)
    )

    store = StrictKeyedStore(wrap_ref=True)
    obs = RecordingObserver()
    eng = Engine(store=store, observers=[obs])

    ok_ref = await eng.arun(workflow, payload={"order_id": "ORD-1", "amount": 750.0})
    ok_res = store.lookup_raw(ok_ref)
    assert ok_res.ok is True
    assert ok_res.value == "sent:shipped:ORD-1:vip"
    assert obs.skipped_names() == ["reject_order"]

    rej_ref = await eng.arun(workflow, payload={"order_id": "ORD-2", "amount": 9000.0})
    rej_res = store.lookup_raw(rej_ref)
    assert rej_res.ok is False
    assert isinstance(rej_res.error, RuntimeError)
    assert obs.skipped_names() == ["reject_order", "charge_and_ship"]
    assert "flowchart TD" in workflow.to_mermaid()


async def test_resilient_llm_batch_inference_with_fallback() -> None:
    openai_calls = 0

    @node(retry=RetryPolicy(max_attempts=2, initial_delay=0.0))
    def call_openai(prompt: str, model: str = "gpt-4o") -> str:
        nonlocal openai_calls
        openai_calls += 1
        raise ConnectionError(f"openai timeout for {prompt} ({model})")

    @node
    def call_ollama(prompt: str, model: str = "llama3") -> str:
        return f"{model}:{prompt}"

    @node
    def collect_prompts(prompts: list[str]) -> list[str]:
        return prompts

    batch_flow = collect_prompts >> [call_openai | call_ollama, ...]
    results = await Engine().arun(batch_flow, prompts=["sum", "qa"])
    assert results == ["llama3:sum", "llama3:qa"]
    assert openai_calls == 4  # 2 prompts * 2 retry attempts each


async def test_iterative_etl_refinement_loop_with_depends() -> None:
    @node
    def load_target(target_quality: int = 3) -> int:
        return target_quality

    @node
    def seed_batch(raw: int = 1) -> int:
        return raw

    @node
    def refine(quality: int) -> int:
        return quality + 1

    @node
    def meets_target(
        quality: int,
        target: Annotated[int, Depends(load_target)],
    ) -> bool:
        return quality >= target

    pipeline = (
        load_target
        >> seed_batch(raw=1)
        >> loop(refine, until=meets_target, max_steps=10)
    )
    assert await Engine().arun(pipeline, target_quality=5) == 5


async def test_multi_tenant_analytics_plugin_and_tagged_worker() -> None:
    class _TenantPlugin:
        def init_engine(self, engine: Engine) -> None:
            engine.extensions["tenant_prefix"] = "acme"
            engine.add_worker(
                EchoWorker(worker_tags=frozenset({"analytics"}), prefix="analytics")
            )

    @node(tags="analytics")
    def aggregate(values: list[int]) -> str:
        return f"sum={sum(values)}"

    @node
    def identity(v: int) -> int:
        return v

    @node
    def make_sub(x: int) -> Flow[int]:
        @node
        def scale(v: int) -> int:
            return v * 10

        return scale(v=x) >> identity

    obs = RecordingObserver()
    store = StrictKeyedStore(wrap_ref=True)
    eng = Engine(
        plugins=[_TenantPlugin()],
        store=store,
        observers=[obs],
        strict_tags=True,
    )
    assert eng.extensions["tenant_prefix"] == "acme"

    flow = [make_sub(x=1), make_sub(x=2)] >> aggregate
    out_ref = await eng.arun(flow)
    out: Any = store.lookup_raw(out_ref)
    assert out == "analytics:sum=30"
    assert any(e.status == TaskStatus.COMPLETED for e in obs.events)
