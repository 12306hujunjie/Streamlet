"""Holistic multi-plugin, all-DSL end-to-end integration test suite (M5/Follow-up)."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

import pytest

from streamlet import (
    Depends,
    Engine,
    Flow,
    NodeTimeoutError,
    NodeValidationError,
    Result,
    RetryExhaustedError,
    RetryPolicy,
    loop,
    node,
    safe,
)
from streamlet.plugins import (
    ArtifactRef,
    FlowGraph,
    TaskContext,
    TaskSpec,
    TaskStatus,
    render_mermaid,
)
from tests.conftest import (
    EchoWorker,
    RecordingObserver,
    StrictKeyedStore,
    UserProfile,
)


async def test_holistic_all_slots_all_dsl_and_m45_invariants() -> None:
    """Exercise all 4 plugin slots, StreamletPlugin, all DSL, and M4.5 rules."""
    mw_trace: list[str] = []

    class _AuditMiddleware:
        async def __call__(
            self,
            call_next: Any,
            task: TaskSpec,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            ctx: TaskContext,
        ) -> Any:
            mw_trace.append(f"mw:{task.name}:{ctx.attempt}")
            return await call_next(task, args, kwargs, ctx)

    gpu_worker = EchoWorker(worker_tags=frozenset({"gpu", "fp16"}))
    io_worker = EchoWorker(worker_tags=frozenset({"io"}))
    default_worker = EchoWorker(worker_tags=frozenset())
    store = StrictKeyedStore(wrap_ref=True)
    obs = RecordingObserver()

    class _PlatformPlugin:
        def init_engine(self, engine: Engine) -> None:
            engine.extensions["platform"] = "streamlet-holistic"
            engine.add_worker(gpu_worker)
            engine.add_worker(io_worker, tags={"io"})
            engine.set_store(store)
            engine.add_middleware(_AuditMiddleware())
            engine.add_observer(obs)

    eng = Engine(
        default_worker=default_worker,
        plugins=[_PlatformPlugin()],
        strict_tags=True,
        use_defaults=True,
    )
    # Plugin state stays isolated on each Engine instance
    eng_isolated = Engine(plugins=[_PlatformPlugin()])
    assert eng.extensions["platform"] == "streamlet-holistic"
    assert eng_isolated.extensions["platform"] == "streamlet-holistic"
    assert eng.extensions is not eng_isolated.extensions

    # 1. Entry dict -> BaseModel coercion + Depends producer
    @node(tags="io")
    def load_user(profile: UserProfile) -> UserProfile:
        return profile

    @node
    def emit_seeds() -> list[int]:
        return [1, 2]

    @node
    def inc_one(x: int = 0) -> int:
        return x + 1

    # 2. Reused dynamic subflow inside concurrent parallel branches (SSA non-collision!)
    @node
    def make_reused_sub(seed: int = 1) -> Flow[int]:
        return inc_one(x=seed) >> inc_one

    @node
    def sum_pair(a: int, b: int) -> int:
        return a + b

    # 3. Concurrent loops inside parallel branches (SSA non-collision!)
    @node
    def done_ge_3(v: int) -> bool:
        return v >= 3

    # 4. Dynamic map + RetryExhaustedError fallback with err injection
    @node(tags="gpu", retry=RetryPolicy(max_attempts=2, initial_delay=0.0))
    def flaky_score(item: int) -> int:
        if item == 2:
            raise ConnectionError("gpu hiccup")
        return item * 10

    @node
    def score_fallback(err: ConnectionError, item: int) -> int:
        assert isinstance(err, ConnectionError)
        return item * 100

    # 5. Unified fallback default rule: call_openai | call_ollama == "llama3"
    @node
    def call_openai(model: str = "gpt-4o") -> str:
        raise RuntimeError(f"down:{model}")

    @node
    def call_ollama(model: str = "llama3") -> str:
        return model

    # 6. Conditional route + inner & outer Depends + safe()
    @node
    def choose_mode(
        total: int,
        user: Annotated[UserProfile, Depends(load_user)],
    ) -> str:
        assert isinstance(user, UserProfile)
        assert total == 229
        return "vip"

    @node
    def vip_branch() -> str:
        return "vip_ok"

    @node
    def std_branch() -> str:
        return "std_ok"

    @node
    def finalize(
        mode: str,
        user: Annotated[UserProfile, Depends(load_user)],
        tag: Annotated[str, Depends(call_ollama)] = "none",
    ) -> str:
        return f"{user.name}:{mode}:{tag}"

    @node
    def pass_sum(a: int, b: int) -> int:
        return a + b

    @node(tags="gpu")
    def combine_list(items: list[Any]) -> int:
        scores, sub_sum, loop_sum, llm = items
        assert llm == "llama3"
        return sum(scores) + sub_sum + loop_sum

    @node
    def start_none() -> None:
        return None

    # Check exact GPU routing tag subset matching (gpu+fp16 worker handles @gpu)
    workflow = (
        load_user
        >> [
            emit_seeds >> [flaky_score | score_fallback, ...],
            [make_reused_sub(seed=0), make_reused_sub(seed=10)] >> sum_pair,
            start_none
            >> [
                loop(inc_one, until=done_ge_3, max_steps=5),
                inc_one * 2,
            ]
            >> pass_sum,
            start_none >> (call_openai | call_ollama),
        ]
        >> combine_list
        >> choose_mode
        >> {"vip": vip_branch, ...: std_branch}
        >> safe(finalize)
    )

    # Confirm FlowGraph & render_mermaid consumed via Observer
    res_ref = await eng.arun(workflow, profile={"user_id": 9, "name": "ada"})
    assert isinstance(res_ref, ArtifactRef)
    res = store.lookup_raw(res_ref)
    assert isinstance(res, Result)
    assert res.ok is True
    assert res.value == "ada:vip_ok:llama3"

    assert len(obs.starts) == 1
    assert len(obs.ends) == 1
    assert obs.ends[0][2] is None
    assert "flowchart TD" in render_mermaid(obs.starts[0][1])
    assert isinstance(workflow.graph, FlowGraph)
    assert "std_branch" in obs.skipped_names()
    assert any(e.status == TaskStatus.RETRYING for e in obs.events)
    mw_flaky = [entry for entry in mw_trace if entry.startswith("mw:flaky_score:")]
    gpu_flaky_calls = [call for call in gpu_worker.calls if call[0] == "flaky_score"]
    # Two map items (1 succeeds once, 2 retries twice): middleware runs once per item
    assert len(mw_flaky) == 2
    assert len(gpu_flaky_calls) == 3

    # Verify strict worker tag routing: untagged -> default_worker, @io -> io_worker
    assert any(name == "load_user" for name, *_ in io_worker.calls)
    assert any(name == "flaky_score" for name, *_ in gpu_worker.calls)
    assert any(name == "emit_seeds" for name, *_ in default_worker.calls)
    assert store.put_count > 0
    assert store.get_count > 0
    assert not isinstance(res.value, ArtifactRef)


async def test_holistic_use_defaults_false_direct_run_and_error_boundaries() -> None:
    """Verify use_defaults=False, step(k=v)>Depends, and error boundaries."""
    seen: list[str] = []

    class _OnlyMiddleware:
        async def __call__(
            self,
            call_next: Any,
            task: TaskSpec,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            ctx: TaskContext,
        ) -> Any:
            seen.append(task.name)
            return await call_next(task, args, kwargs, ctx)

    @node
    def accept_user(user: UserProfile) -> Any:
        return user

    raw_payload = {"user_id": 1, "name": "grace"}
    raw_eng = Engine(use_defaults=False, middlewares=[_OnlyMiddleware()])
    assert await raw_eng.arun(accept_user, raw_payload) is raw_payload
    assert seen == ["accept_user"]

    # Validation, Timeout, RetryExhaustedError, Cancel boundaries
    @node
    def strict_int(x: int) -> int:
        return x

    with pytest.raises(NodeValidationError) as val_info:
        await strict_int.arun("bad")  # type: ignore[arg-type]
    assert val_info.value.phase == "input"

    gate = asyncio.Event()

    @node(timeout=0.02)
    async def hangs() -> int:
        await gate.wait()
        return 1

    with pytest.raises(NodeTimeoutError):
        await hangs.arun()

    @node(retry=RetryPolicy(max_attempts=2, initial_delay=0.0))
    async def always_err() -> int:
        raise ValueError("nope")

    with pytest.raises(RetryExhaustedError) as retry_info:
        await always_err.arun()
    assert retry_info.value.attempts == 2
    assert isinstance(retry_info.value.last_exception, ValueError)

    # Cancel event propagation (dedicated node avoids >20ms CI pause race)
    cancel_started = asyncio.Event()
    obs_cancel = RecordingObserver()

    @node(timeout=5.0)
    async def waits_forever() -> int:
        cancel_started.set()
        await gate.wait()
        return 1

    task = asyncio.create_task(Engine(observers=[obs_cancel]).arun(waits_forever))
    await cancel_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert TaskStatus.CANCELLED in obs_cancel.statuses_for("waits_forever")
    assert len(obs_cancel.ends) == 1
    assert isinstance(obs_cancel.ends[0][2], asyncio.CancelledError)

    # step(k=v) overrides Depends + direct Node.arun
    @node
    def upstream() -> int:
        return 50

    @node
    def downstream(x: int, dep: Annotated[int, Depends(upstream)] = 0) -> int:
        return x + dep

    assert await (upstream >> downstream(dep=7)).arun() == 57
    assert await downstream.arun(x=3, dep=9) == 12
    assert await (upstream >> downstream).arun() == 100
