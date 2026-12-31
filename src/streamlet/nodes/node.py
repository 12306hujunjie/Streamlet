"""Leaf workflow Node owning its NodeSpec."""

from __future__ import annotations

from collections.abc import Callable, Coroutine, Iterable, Mapping
from dataclasses import dataclass, replace
from types import EllipsisType
from typing import Any, Generic, ParamSpec, TypeVar, cast, overload

from streamlet._helpers import (
    EMPTY_MAPPING,
    format_node_path,
    node_segment,
    validate_positive_int,
)
from streamlet.exceptions import ErrorRecord, FlowDefinitionError
from streamlet.nodes.base import (
    NO_PIPE,
    EvalContext,
    EvalSession,
    Flow,
    ParallelOutput,
)
from streamlet.spec import NodeSpec, RetryPolicy

P = ParamSpec("P")
R_co = TypeVar("R_co", covariant=True)
_FbT = TypeVar("_FbT")


@dataclass(frozen=True, slots=True, repr=False)
class Node(Flow[R_co], Generic[P, R_co]):
    """Immutable leaf node created by ``@node``."""

    spec: NodeSpec

    @property
    def fn(self) -> Callable[P, Any]:
        """Original wrapped callable."""
        return cast(Callable[P, Any], self.spec.fn)

    @property
    def name(self) -> str:
        """Display and node-path name."""
        return self.spec.name

    def with_options(
        self,
        *,
        name: str | EllipsisType = ...,
        tags: Iterable[str] | str | None | EllipsisType = ...,
        retry: int | RetryPolicy | None | EllipsisType = ...,
        timeout: float | None | EllipsisType = ...,
        validate: bool | EllipsisType = ...,
        metadata: Mapping[str, Any] | None | EllipsisType = ...,
    ) -> Node[P, R_co]:
        """Return a copy with updated operational options."""
        updates: dict[str, Any] = {
            key: value
            for key, value in (
                ("name", name),
                ("tags", tags),
                ("timeout", timeout),
                ("validate", validate),
                ("metadata", EMPTY_MAPPING if metadata is None else metadata),
            )
            if not isinstance(value, EllipsisType)
        }
        if not isinstance(retry, EllipsisType):
            updates["retry"] = as_retry_policy(retry)
        return Node(replace(self.spec, **updates)) if updates else self

    @overload
    def with_fallback(self, fallback: None) -> Node[P, R_co]: ...

    @overload
    def with_fallback(
        self, fallback: Callable[[ErrorRecord], Coroutine[Any, Any, _FbT]]
    ) -> Node[P, R_co | _FbT]: ...

    @overload
    def with_fallback(
        self, fallback: Callable[[], Coroutine[Any, Any, _FbT]]
    ) -> Node[P, R_co | _FbT]: ...

    @overload
    def with_fallback(
        self, fallback: Callable[[ErrorRecord], _FbT]
    ) -> Node[P, R_co | _FbT]: ...

    @overload
    def with_fallback(self, fallback: Callable[[], _FbT]) -> Node[P, R_co | _FbT]: ...

    def with_fallback(self, fallback: Callable[..., Any] | None) -> Node[P, Any]:
        """Return a copy with ``fallback`` replaced."""
        if isinstance(fallback, Flow):
            raise FlowDefinitionError(
                "Node fallback must be a plain callable, not a Flow"
            )
        return Node(replace(self.spec, fallback=fallback))

    def run(self, /, *args: P.args, **kwargs: P.kwargs) -> R_co:
        """Run synchronously on the active ``Runtime``."""
        from streamlet.runtime import current_runtime

        return current_runtime().run(self, *args, **kwargs)

    async def arun(self, /, *args: P.args, **kwargs: P.kwargs) -> R_co:
        """Run asynchronously on the active ``Runtime``."""
        from streamlet.runtime import current_runtime

        return await current_runtime().arun(self, *args, **kwargs)

    def default_name(self) -> str:
        """Leaf name."""
        return self.spec.name

    def format_expr(self) -> str:
        """Leaf display expression."""
        suffix = "(fallback=...)" if self.spec.fallback is not None else ""
        return f"{self.spec.name}{suffix}"

    async def _eval(self, session: EvalSession, ctx: EvalContext) -> Any:
        args, kwargs = _call_args(self.spec, ctx)
        path = format_node_path((*ctx.node_path, node_segment(self.spec.name)))
        return await session.run_leaf(self.spec, path, args, kwargs)


def as_retry_policy(retry: int | RetryPolicy | None) -> RetryPolicy | None:
    """``int`` → ``RetryPolicy(max_attempts=n)``; policies and ``None`` pass through."""
    if retry is None or isinstance(retry, RetryPolicy):
        return retry
    return RetryPolicy(max_attempts=validate_positive_int("retry", retry))


def _call_args(
    spec: NodeSpec, ctx: EvalContext
) -> tuple[tuple[Any, ...], Mapping[str, Any]]:
    arity = spec.call_arity
    if ctx.is_entry:
        if ctx.allow_ignoring_entry_args and not arity.has_any_params:
            return (), EMPTY_MAPPING
        return ctx.entry_args, ctx.entry_kwargs
    if arity.required_kwonly is not None:
        raise FlowDefinitionError(
            f"Node {spec.name!r} needs keyword-only {arity.required_kwonly!r}; "
            "give it a default or pass data via ctx.state",
            node_name=spec.name,
        )
    if ctx.pipe is NO_PIPE or arity.max_pos == 0:
        if ctx.pipe is NO_PIPE and arity.min_pos > 0:
            raise FlowDefinitionError(
                f"Node {spec.name!r} requires {arity.min_pos} arg(s) but has no "
                "upstream output",
                node_name=spec.name,
            )
        return (), EMPTY_MAPPING
    if isinstance(ctx.pipe, ParallelOutput):
        values = ctx.pipe.values
        if arity.min_pos == len(values) or arity.only_star_args:
            return values, EMPTY_MAPPING
        if arity.accepts(1):
            return (values,), EMPTY_MAPPING
        raise FlowDefinitionError(
            f"Node {spec.name!r} cannot accept parallel({len(values)})",
            node_name=spec.name,
        )
    if arity.accepts(1):
        return (ctx.pipe,), EMPTY_MAPPING
    raise FlowDefinitionError(
        f"Node {spec.name!r} requires {arity.min_pos} positional args but upstream "
        "produces one value",
        node_name=spec.name,
    )
