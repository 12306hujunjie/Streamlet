"""Distributed execution tests: NodeSpec.ref, resolve_node_ref, and spawn pool."""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import types
from typing import Any

import anyio
import anyio.to_thread
import pytest

from streamlet import FlowDefinitionError, Runtime, node, parallel
from streamlet.context import NodeCall
from streamlet.spec import resolve_node_ref
from tests import _worker_fixtures as wf


def test_resolve_node_ref_and_node_spec_ref_property() -> None:
    assert wf.double_value.spec.ref == ("tests._worker_fixtures", "double_value")
    assert wf.add_numbers.spec.ref == ("tests._worker_fixtures", "add_numbers")
    assert (
        resolve_node_ref("tests._worker_fixtures", "double_value") is wf.double_value.fn
    )
    assert (
        resolve_node_ref("tests._worker_fixtures", "default_fallback_zero")
        is wf.default_fallback_zero
    )

    # Local closures, lambdas, and __main__ functions return ref=None
    @node
    def local_fn(x: int) -> int:
        return x + 1

    assert local_fn.spec.ref is None
    assert node(lambda x: x, name="lam").spec.ref is None

    def main_fn(x: int) -> int:
        return x

    main_fn.__module__ = "__main__"
    assert node(main_fn, name="m").spec.ref is None

    # Module missing from sys.modules or without __spec__ returns ref=None
    def orphan_fn(x: int) -> int:
        return x

    orphan_fn.__module__ = "streamlet_no_such_module_xyz"
    assert node(orphan_fn, name="o").spec.ref is None

    dyn_mod = types.ModuleType("streamlet_dyn_nospec_test")
    import sys

    sys.modules[dyn_mod.__name__] = dyn_mod
    try:

        def dyn_fn(x: int) -> int:
            return x

        dyn_fn.__module__ = dyn_mod.__name__
        dyn_mod.dyn_fn = dyn_fn  # type: ignore[attr-defined]
        assert node(dyn_fn, name="d").spec.ref is None
    finally:
        sys.modules.pop(dyn_mod.__name__, None)

    # resolve_node_ref guards
    with pytest.raises(FlowDefinitionError):
        resolve_node_ref("   ", "double_value")
    with pytest.raises(FlowDefinitionError):
        resolve_node_ref("tests._worker_fixtures", "")
    with pytest.raises(AttributeError):
        resolve_node_ref("tests._worker_fixtures", "nonexistent_symbol")
    with pytest.raises(AttributeError, match="neither a Node nor a callable"):
        resolve_node_ref("tests._worker_fixtures", "__name__")


async def test_spawn_process_pool_executor_using_node_ref() -> None:
    """Custom remote executor recipe: ship spec.ref + args to a spawn worker pool."""

    class SpawnRefExecutor:
        def __init__(
            self,
            tags: set[str],
            pool: concurrent.futures.ProcessPoolExecutor,
        ) -> None:
            self._tags = frozenset(tags)
            self._pool = pool
            self.dispatched: list[str] = []

        @property
        def tags(self) -> frozenset[str]:
            return self._tags

        async def execute(self, call: NodeCall) -> Any:
            ref = call.spec.ref
            if ref is None:
                raise FlowDefinitionError(
                    f"Remote node {call.spec.name!r} must be module-importable"
                )
            self.dispatched.append(f"{ref[0]}.{ref[1]}")
            fut = self._pool.submit(
                wf.worker_invoke_by_ref,
                ref[0],
                ref[1],
                call.args,
                dict(call.kwargs),
            )
            return await anyio.to_thread.run_sync(lambda: fut.result(timeout=20))

    @node
    def local_finish(total: int) -> int:
        return total + 3

    local_only = node(lambda x: x, name="unimportable", tags="worker")

    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        basic_exec = SpawnRefExecutor({"worker"}, pool)
        heavy_exec = SpawnRefExecutor({"worker", "heavy"}, pool)
        rt = Runtime(
            executors=[basic_exec, heavy_exec],
            strict_tags=True,
        )
        flow = wf.build_item >> wf.scale_item >> local_finish
        assert await rt.arun(flow, 9) == 23
        assert basic_exec.dispatched == ["tests._worker_fixtures.build_item"]
        assert heavy_exec.dispatched == ["tests._worker_fixtures.scale_item"]

        # Parallel remote dispatch with top-level tagged copies
        rem_double = wf.double_value.with_options(tags="worker")
        assert await rt.arun(parallel(rem_double, rem_double), 6) == (12, 12)

        with pytest.raises(FlowDefinitionError, match="module-importable"):
            await rt.arun(local_only, 1)
