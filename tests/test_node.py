"""Tests for @node, Node/Flow declarative binding, validation, Result, and metadata."""

from __future__ import annotations

import functools
import inspect
import logging
import pickle
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Generator,
    Iterator,
)
from dataclasses import FrozenInstanceError, dataclass
from typing import Annotated, Any, Literal, TypedDict

import pytest
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from streamlet import (
    Depends,
    Engine,
    Flow,
    Node,
    NodeValidationError,
    Result,
    RetryPolicy,
    WiringError,
    loop,
    node,
    safe,
)
from streamlet.plugins import (
    ArtifactRef,
    FlowGraph,
    InMemoryStore,
    TaskContext,
    TaskSpec,
    ValidationMiddleware,
)
from tests.conftest import UserProfile


class _PayloadTD(TypedDict):
    id: str
    count: int


# Module-level node used to verify module-level @node ignores caller locals
@node
def _mod_level_forward(val: _ModGhostType) -> int:  # type: ignore[name-defined] # noqa: F821
    return int(val)


@node
def _mod_level_ok(x: int) -> int:
    return x + 1


def test_node_decorator_forms_tags_retry_timeout_and_metadata() -> None:
    def plain(x: int) -> int:
        """Plain docstring."""
        return x + 4

    @node
    def bare(x: int) -> int:
        return x + 1

    @node()
    def empty_factory(x: int) -> int:
        return x + 2

    @node(name="custom", tags=" gpu ", retry=2, timeout=5.0)
    def configured(x: int) -> int:
        return x + 3

    wrapped = node(plain, name="wrapped_plain", tags=["cpu", "avx2"])

    assert isinstance(bare, Node)
    assert bare.name == "bare"
    assert empty_factory.name == "empty_factory"
    assert configured.name == "custom"
    # Preserves exact non-empty tag string (no auto .strip())
    assert configured.spec.tags == frozenset({" gpu "})
    assert configured.spec.retry == RetryPolicy(max_attempts=2)
    assert configured.spec.timeout == 5.0
    assert wrapped.spec.tags == frozenset({"cpu", "avx2"})
    assert wrapped.__wrapped__ is plain
    assert wrapped.run(10) == 14
    assert "custom" in repr(configured)

    # Callable instances with .name vs anonymous callable fallback
    class _NamedCallable:
        name = "named_callable"

        def __call__(self, x: int) -> int:
            return x

    class _AnonCallable:
        def __call__(self, x: int) -> int:
            return x

    assert node(_NamedCallable()).name == "named_callable"
    assert node(_AnonCallable()).name == "unnamed_node"

    # Bare Flow return annotation and Annotated[Any, Depends] + Flow param adapter
    @node
    def bare_subflow() -> Flow:  # type: ignore[type-arg]
        return bare >> _mod_level_ok

    assert bare_subflow.spec.output.is_subflow is True

    @node
    def unannotated(x):  # type: ignore[no-untyped-def]
        return x

    assert safe(unannotated).run(x=5).value == 5

    # Bound **meta kwargs inside DAG and non-overlapping runtime **meta
    @node
    def kw_node(a: int, /, b: int = 1, **meta: int) -> int:
        return a + b + sum(meta.values())

    assert kw_node(bonus=2).run(3, 4, extra=5) == 14
    assert (_mod_level_ok >> kw_node(bonus=2)).run(3) == 7

    @node
    def takes_flow_and_any_dep(
        f: Flow[int],
        dep: Annotated[Any, Depends(bare)],
    ) -> int:
        del f, dep
        return 1

    assert takes_flow_and_any_dep.spec.params[1].depends is not None
    assert takes_flow_and_any_dep.run(bare >> _mod_level_ok, 1) == 1

    with pytest.raises(WiringError, match="outermost Annotated"):

        @node
        def double_nested_dep(
            x: Annotated[list[Annotated[int, Depends(bare)]], "outer"],
        ) -> int:
            return len(x)

    # Factory form @node(...) applied explicitly
    factory = node(name="from_factory", tags=("io",))
    made = factory(plain)
    assert made.name == "from_factory"
    assert made.spec.tags == frozenset({"io"})

    with pytest.raises(TypeError, match="expects a callable"):
        node("not_callable")  # type: ignore[arg-type]

    for bad_empty in ("", "   ", ["gpu", ""], ["gpu", "  "]):
        with pytest.raises(ValueError, match="empty or whitespace-only"):

            @node(tags=bad_empty)
            def _bad_empty(x: int) -> int:
                return x

    for bad_type in (b"gpu", bytearray(b"gpu"), 123, ["gpu", 123]):
        with pytest.raises(TypeError):

            @node(tags=bad_type)  # type: ignore[arg-type]
            def _bad_type(x: int) -> int:
                return x

    for bad_retry in (0, -1):
        with pytest.raises(ValueError, match="retry must be >= 1"):

            @node(retry=bad_retry)
            def _bad_retry(x: int) -> int:
                return x

    for bad_retry_type in (True, False, 1.5, "3"):
        with pytest.raises(TypeError, match="retry must be"):

            @node(retry=bad_retry_type)  # type: ignore[arg-type]
            def _bad_retry_type(x: int) -> int:
                return x

    for bad_timeout in (0, 0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout must be"):

            @node(timeout=bad_timeout)
            def _bad_timeout(x: int) -> int:
                return x

    for bad_timeout_type in (True, False, "1.0"):
        with pytest.raises(TypeError, match="timeout must be"):

            @node(timeout=bad_timeout_type)  # type: ignore[arg-type]
            def _bad_timeout_type(x: int) -> int:
                return x


def test_node_rejects_generators_and_stream_annotations() -> None:
    def sync_gen() -> Iterator[int]:
        yield 1

    async def async_gen() -> AsyncIterator[int]:
        yield 1

    for gen_fn in (sync_gen, async_gen):
        with pytest.raises(TypeError, match="generator"):
            node(gen_fn)

    def ret_iter() -> Iterator[int]:
        return iter([1])

    def ret_gen() -> Generator[int, None, None]:
        return (i for i in range(1))

    def ret_aiter() -> AsyncIterator[int]:
        async def _g() -> AsyncIterator[int]:
            yield 1

        return _g()

    def ret_agen() -> AsyncGenerator[int, None]:
        async def _g() -> AsyncGenerator[int, None]:
            yield 1

        return _g()

    def ret_aiterable() -> AsyncIterable[int]:
        async def _g() -> AsyncIterator[int]:
            yield 1

        return _g()

    def ret_annotated_stream() -> Annotated[Iterator[int], "meta"]:
        return iter([1])

    for bad_fn in (
        ret_iter,
        ret_gen,
        ret_aiter,
        ret_agen,
        ret_aiterable,
        ret_annotated_stream,
    ):
        with pytest.raises(TypeError, match="stream return annotation"):
            node(bad_fn)


def test_sole_declarative_binding_and_rejects_partial() -> None:
    @node
    def compute(a: int, /, b: int, factor: int = 2, *extra: int, **meta: int) -> int:
        return (a + b) * factor + sum(extra) + sum(meta.values())

    # Empty call returns self without mutating uid or identity
    assert compute() is compute
    bound = compute(b=3, factor=10)
    assert bound is not compute
    assert list(inspect.signature(compute).parameters) == [
        "a",
        "b",
        "factor",
        "extra",
        "meta",
    ]
    assert list(inspect.signature(bound).parameters) == ["a", "extra", "meta"]
    assert bound.run(2, 1, 5, bonus=4) == (2 + 3) * 10 + 1 + 5 + 4

    # Positional args at direct Node/Flow call point users to .run()/.arun()
    with pytest.raises(TypeError, match=r"\.run\(\.\.\.\) or await \.arun"):
        compute(1)  # type: ignore[call-arg]

    # Positional-only keyword binding rejected cleanly
    with pytest.raises(WiringError, match="positional-only"):
        compute(a=1)

    # Unknown kwargs rejected cleanly (with and without **kwargs)
    @node
    def fixed_sig(x: int) -> int:
        return x

    with pytest.raises(WiringError, match="unknown"):
        fixed_sig(nope=1)

    # Multiple values for bound **meta kwarg raises TypeError at run time
    bound_meta = compute(bonus=2)
    with pytest.raises(TypeError, match="multiple values for bound keyword"):
        bound_meta.run(1, 2, bonus=9)

    # Flow.__call__ binding semantics
    flow = fixed_sig >> _mod_level_ok
    assert flow() is flow
    assert "Flow(" in repr(flow)
    with pytest.raises(TypeError, match=r"\.run\(\.\.\.\) or await \.arun"):
        flow(1)  # type: ignore[call-arg]
    with pytest.raises(WiringError, match="unknown or already-bound"):
        flow(unknown=1)

    pos_flow = _mod_level_ok >> fixed_sig

    @node
    def pos_only(a: int, /) -> int:
        return a + 1

    with pytest.raises(WiringError, match="positional-only"):
        (pos_only >> fixed_sig)(a=5)
    assert pos_flow.run(x=3) == 4

    # Re-binding already-bound Flow param raises WiringError
    bound_flow = flow(x=7)
    assert bound_flow.run() == 8
    with pytest.raises(WiringError, match="unknown or already-bound"):
        bound_flow(x=9)

    # functools.partial rejected across @node and all DSL combinators
    def add(a: int, b: int) -> int:
        return a + b

    part = functools.partial(add, 1)
    with pytest.raises(TypeError, match="functools.partial is not supported"):
        node(part)
    with pytest.raises(TypeError, match="functools.partial is not supported"):
        node()(part)
    with pytest.raises(TypeError, match="functools.partial is not supported"):
        _ = fixed_sig >> part
    with pytest.raises(TypeError, match="functools.partial is not supported"):
        _ = part >> fixed_sig
    with pytest.raises(TypeError, match="functools.partial is not supported"):
        _ = fixed_sig >> [part]
    with pytest.raises(TypeError, match="functools.partial is not supported"):
        _ = fixed_sig >> {1: part}
    with pytest.raises(TypeError, match="functools.partial is not supported"):
        _ = fixed_sig | part
    with pytest.raises(TypeError, match="functools.partial is not supported"):
        _ = safe(part)
    with pytest.raises(TypeError, match="functools.partial is not supported"):
        _ = loop(part)
    with pytest.raises(TypeError, match="functools.partial is not supported"):
        _ = loop(fixed_sig, until=part)


async def test_running_loop_guards_pickle_guard_and_flow_graph_immutability() -> None:
    @node
    def inc(x: int) -> int:
        return x + 1

    @node
    async def ainc(x: int) -> int:
        return x + 1

    flow = inc >> ainc
    with pytest.raises(RuntimeError, match="arun"):
        inc.run(1)
    with pytest.raises(RuntimeError, match="arun"):
        ainc.run(1)
    with pytest.raises(RuntimeError, match="arun"):
        flow.run(1)
    assert await inc.arun(1) == 2
    assert await ainc.arun(1) == 2
    assert await flow.arun(1) == 3

    with pytest.raises(TypeError, match="not pickle-serializable"):
        pickle.dumps(inc)
    with pytest.raises(TypeError, match="not pickle-serializable"):
        pickle.dumps(flow)

    # Flow.graph is a deeply immutable FlowGraph snapshot
    graph = flow.graph
    assert isinstance(graph, FlowGraph)
    assert isinstance(graph.nodes, tuple)
    assert isinstance(graph.edges, tuple)
    assert isinstance(graph.output_ids, tuple)
    with pytest.raises(FrozenInstanceError):
        graph.name = "hacked"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        graph.nodes[0].name = "hacked"  # type: ignore[misc]
    assert "flowchart TD" in flow.to_mermaid()
    assert "inc" in flow.to_mermaid()


def test_sync_run_outside_loop_and_flow_node_names() -> None:
    @node
    async def a_mul(a: int, b: int = 3) -> int:
        return a * b

    assert a_mul.run(4) == 12
    assert (a_mul >> _mod_level_ok).run(4) == 13


def test_local_forward_ref_capture_and_module_level_isolation() -> None:
    @dataclass
    class LocalReq:
        amount: int

    class LocalResp(BaseModel):
        total: int

    # Local @node captures 1 direct caller frame for <locals> forward refs
    @node
    def handle_local(req: LocalReq) -> LocalResp:
        return LocalResp(total=req.amount + 5)

    assert handle_local.run(LocalReq(amount=10)) == LocalResp(total=15)

    # Module-level @node ignores caller locals even if matching name exists locally
    _ModGhostType = int
    assert _mod_level_forward.spec.params[0].annotation is inspect.Parameter.empty
    assert _mod_level_forward.run("42") == 42

    # Partially unresolved forward ref degrades without wiping sibling annotations
    @node
    def partial_forward(
        x: int,
        dep: Annotated[int, Depends(_mod_level_ok)],
        ghost: NoSuchTypeAnywhere,  # type: ignore[name-defined] # noqa: F821
    ) -> int:
        del ghost
        return x + dep

    assert partial_forward.spec.params[1].depends is not None
    with pytest.raises(NodeValidationError) as exc_info:
        partial_forward.run("bad", 1, "ok")  # type: ignore[arg-type]
    assert exc_info.value.phase == "input"
    assert partial_forward.run(2, 3, "ok") == 5


async def test_validation_middleware_coercion_defaults_and_skip_cases(
    caplog: pytest.LogCaptureFixture,
) -> None:
    @node
    def accept_profile(
        profile: UserProfile,
        mode: Literal["fast", "safe"],
        meta: _PayloadTD,
        coords: tuple[int, int],
        score: Annotated[int, Field(gt=0)],
    ) -> UserProfile:
        assert isinstance(profile, UserProfile)
        assert mode in ("fast", "safe")
        assert isinstance(coords, tuple)
        assert score > 0
        return profile.model_copy(update={"name": f"{profile.name}:{meta['id']}"})

    raw_user = {"user_id": 7, "name": "ada"}
    out = await Engine().arun(
        accept_profile,
        raw_user,
        "fast",
        {"id": "p1", "count": 2},
        [10, 20],
        5,
    )
    assert isinstance(out, UserProfile)
    assert out == UserProfile(user_id=7, name="ada:p1", role="member")

    # use_defaults=False skips ValidationMiddleware -> raw dict passes uncoerced
    @node
    def echo_profile(profile: UserProfile) -> Any:
        return profile

    assert await Engine(use_defaults=False).arun(echo_profile, raw_user) is raw_user
    assert isinstance(
        await Engine(use_defaults=True).arun(echo_profile, raw_user), UserProfile
    )

    # Validation errors report exact phase ("input" vs "output") and default checked
    @node
    def bad_default(x: int = "not_int") -> int:  # type: ignore[assignment]
        return x

    with pytest.raises(NodeValidationError) as def_err:
        await Engine().arun(bad_default)
    assert def_err.value.phase == "input"

    @node
    def bad_out(x: int) -> int:
        return "not_int"  # type: ignore[return-value]

    with pytest.raises(NodeValidationError) as out_err:
        await Engine().arun(bad_out, 1)
    assert out_err.value.phase == "output"

    # *args / **kwargs validation
    @node
    def sum_varargs(*nums: int, **weights: int) -> int:
        return sum(nums) + sum(weights.values())

    assert await sum_varargs.arun(1, 2, bonus=3) == 6
    with pytest.raises(NodeValidationError):
        await sum_varargs.arun("bad")  # type: ignore[arg-type]
    with pytest.raises(NodeValidationError):
        await sum_varargs.arun(1, bonus="bad")  # type: ignore[arg-type]

    # ArtifactRef output bypasses ValidationMiddleware output check
    mw = ValidationMiddleware()
    ref = ArtifactRef(uri="s3://bucket/obj")
    spec = TaskSpec(
        id="t1",
        name="ref_node",
        fn=lambda: ref,
        kind="sync",
        signature=inspect.signature(lambda: ref),
        output_type=int,
    )
    ctx = TaskContext(run_id="r1", task_id="t1", store=InMemoryStore())

    async def _ret_ref(
        _t: TaskSpec, _a: tuple[Any, ...], _k: dict[str, Any], _c: TaskContext
    ) -> Any:
        return ref

    assert await mw(_ret_ref, spec, (), {}, ctx) is ref

    # Un-schema-able / unhashable Annotated metadata skips validation with warning
    class _Opaque:
        pass

    @node
    def unhashable_meta(
        x: Annotated[int, {"unhashable": True}],
        y: Annotated[_Opaque, "raw"],
    ) -> int:
        del y
        return x + 1

    assert await unhashable_meta.arun(3, _Opaque()) == 4

    with caplog.at_level(logging.WARNING):

        class _NoSchema:
            pass

        @node
        def non_schema(x: dict[int, _NoSchema]) -> Any:
            return x

        assert await non_schema.arun({1: _NoSchema()})

        class _IncompleteModel(BaseModel):
            missing: MissingForwardRef  # type: ignore[name-defined] # noqa: F821

        @node
        def takes_incomplete(m: _IncompleteModel) -> Any:
            return m

        assert await takes_incomplete.arun("raw") == "raw"

        class _BadCoreSchema:
            @classmethod
            def __get_pydantic_core_schema__(cls, _source: Any, _handler: Any) -> Any:
                return {"type": "not_a_real_schema_type"}

        @node
        def takes_bad_schema(v: _BadCoreSchema) -> Any:
            return v

        sentinel = _BadCoreSchema()
        assert await takes_bad_schema.arun(sentinel) is sentinel

    assert any("Skipping Pydantic validation" in r.message for r in caplog.records)

    def _mixed(x: int, y: Any) -> int:
        del y
        return x

    _mixed.__annotations__ = {"x": int, "y": "NoSuchMixedType", "return": int}
    mixed_node = node(_mixed)
    assert await mixed_node.arun(9, "ok") == 9


def test_result_unwrap_and_safe_allowlist_json_roundtrip() -> None:
    ok_res = Result(ok=True, value=42, node_name="n")
    assert ok_res.unwrap() == 42

    err_res = Result(ok=False, error=ValueError("bad"), node_name="n")
    with pytest.raises(ValueError, match="bad"):
        err_res.unwrap()

    empty_err = Result(ok=False, value=None, error=None, node_name="missing_err")
    with pytest.raises(RuntimeError, match="failed without an exception"):
        empty_err.unwrap()

    # Result[int] and list[Result[int]] coerce via ValidationMiddleware
    @node
    def consume_result(res: Result[int]) -> int:
        return res.unwrap()

    @node
    def consume_results(items: list[Result[int]]) -> list[int]:
        return [r.unwrap() for r in items]

    coerced = consume_result.run(Result(ok=True, value="42"))  # type: ignore[arg-type]
    assert coerced == 42 and type(coerced) is int
    assert consume_results.run(
        [Result(ok=True, value="1"), Result(ok=True, value="2")]  # type: ignore[list-item]
    ) == [1, 2]

    # JSON round-trip with allowlisted builtins & streamlet exceptions
    ta = TypeAdapter(Result[int])
    live_exc = ValueError("direct")
    assert (
        ta.validate_python({"ok": False, "value": None, "error": live_exc}).error
        is live_exc
    )
    dumped_ve = ta.dump_json(Result(ok=False, error=ValueError("boom"), node_name="v"))
    loaded_ve = ta.validate_json(dumped_ve)
    assert isinstance(loaded_ve.error, ValueError)
    assert str(loaded_ve.error) == "boom"

    dumped_we = ta.dump_json(Result(ok=False, error=WiringError("wire"), node_name="w"))
    loaded_we = ta.validate_json(dumped_we)
    assert isinstance(loaded_we.error, WiringError)
    assert str(loaded_we.error) == "wire"

    # NodeValidationError degrades lossily to RuntimeError("<Type>: <msg>")
    dumped_nve = ta.dump_json(
        Result(
            ok=False,
            error=NodeValidationError("bad input", phase="input", node_name="p"),
            node_name="p",
        )
    )
    loaded_nve = ta.validate_json(dumped_nve)
    assert type(loaded_nve.error) is RuntimeError
    assert str(loaded_nve.error) == "NodeValidationError: bad input"

    # Unknown custom exception degrades safely to RuntimeError (no dynamic importlib)
    class _SecretError(Exception):
        pass

    dumped_custom = ta.dump_json(
        Result(ok=False, error=_SecretError("hidden"), node_name="c")
    )
    loaded_custom = ta.validate_json(dumped_custom)
    assert type(loaded_custom.error) is RuntimeError
    assert str(loaded_custom.error) == "_SecretError: hidden"

    # Exception subclass whose __init__ rejects single str arg degrades safely
    os_payload = (
        '{"ok": false, "value": null, '
        '"error": {"type": "UnicodeDecodeError", "message": "x"}, "node_name": "u"}'
    )
    loaded_os = ta.validate_json(os_payload)
    assert type(loaded_os.error) is RuntimeError
    assert "UnicodeDecodeError: x" in str(loaded_os.error)

    # Malformed error dict rejected
    with pytest.raises((ValidationError, ValueError)):
        ta.validate_json('{"ok": false, "value": null, "error": {"type": 123}}')
    with pytest.raises((ValidationError, ValueError)):
        ta.validate_python(
            {"ok": False, "value": None, "error": {"type": 123, "message": "x"}}
        )
