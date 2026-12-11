"""Static type contracts for Streamlet v2 public APIs."""

from __future__ import annotations

from typing import Any

from typing_extensions import assert_type

from streamlet import Engine, Flow, LocalRunner, Node, Result, Runner, loop, node


def increment(value: int, /) -> int:
    return value + 1


@node
def bare_decorator(value: int, /) -> int:
    return value + 1


@node()
def empty_factory_decorator(value: int, /) -> int:
    return value + 1


@node(name="configured", tags={"cpu", "fp16"}, retry=2, timeout=1.0)
def configured_decorator(value: int, /) -> int:
    return value + 1


@node(tags="gpu")
def single_tag_decorator(value: int, /) -> int:
    return value + 1


@node
def named_param_node(value: int) -> str:
    return str(value)


assert_type(bare_decorator, Node[[int], int])
assert_type(empty_factory_decorator, Node[[int], int])
assert_type(configured_decorator, Node[[int], int])
assert_type(single_tag_decorator, Node[[int], int])
assert_type(node(increment), Node[[int], int])
assert_type(node(increment, name="direct", tags=["cpu"]), Node[[int], int])
assert_type(bare_decorator(1), int)
assert_type(named_param_node(value=1), str)

bare_factory = node()
configured_factory = node(name="factory", tags=("cpu", "linux"))
assert_type(bare_factory(increment), Node[[int], int])
assert_type(configured_factory(increment), Node[[int], int])

tagged_node = bare_decorator.with_tags(["gpu", "cuda12"])
assert_type(tagged_node, Node[[int], int])

bound_node = named_param_node.bind(value=1)
assert_type(bound_node, Node[Any, str])

tried_node = bare_decorator.try_()
assert_type(tried_node, Node[[int], Result[int]])

mapped_node = bare_decorator.map()
assert_type(mapped_node, Flow[list[Any]])

composed_flow = bare_decorator >> empty_factory_decorator
assert_type(composed_flow, Flow[Any])

looped_flow = loop(bare_decorator, max_steps=3)
assert_type(looped_flow, Flow[Any])


def check_engine_runners() -> Engine:
    eng = Engine(runners=[({"cpu"}, LocalRunner())])
    eng.register_runner(LocalRunner(), tags={"gpu", "cuda12"})
    assert_type(eng.runners, tuple[tuple[frozenset[str], Runner], ...])
    return eng


def check_typed_flow(flow: Flow[str]) -> Flow[Result[str]]:
    assert_type(flow.run("x"), str)
    assert_type(flow.bind(x="y"), Flow[str])
    assert_type(flow.map(), Flow[list[str]])
    assert_type(flow.with_engine(Engine()), Flow[str])
    tried = flow.try_()
    assert_type(tried, Flow[Result[str]])
    assert_type(tried.run("x"), Result[str])
    return tried


async def check_async_flow(flow: Flow[str]) -> str:
    res = await flow.arun("x")
    assert_type(res, str)
    return res
