"""Layer 4a: Unified immutable Flow/Node tree, self-evaluating nodes, and tree ops."""

from __future__ import annotations

import functools
import hashlib
import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping
from collections.abc import Sequence as PySequence
from dataclasses import dataclass, field, replace
from typing import (
    Any,
    Final,
    Generic,
    Literal,
    ParamSpec,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,
    overload,
)

from streamlet import _concurrency, _helpers, _node_path, _route_key
from streamlet._context import NO_PIPE
from streamlet._node_path import NodePath, format_node_path, parse_node_path
from streamlet._results import ErrorRecord, Result
from streamlet.exceptions import (
    FlowDefinitionError,
    InputValidationError,
    RetryExhaustedError,
    RoutingError,
)
from streamlet.spec import (
    CAUGHT_ERROR,
    EMPTY_MAPPING,
    ErrorSentinel,
    NodeSpec,
    RetryPolicy,
)

P = ParamSpec("P")
R_co = TypeVar("R_co", covariant=True)
OutT_co = TypeVar("OutT_co", covariant=True)
_NextT = TypeVar("_NextT")
_AltT = TypeVar("_AltT")

SavedOutputs: TypeAlias = dict[NodePath, Any]


# --- Core Unified Base: Flow & Leaf Node ---


class Flow(ABC, Generic[OutT_co]):
    """Immutable declarative workflow node and composable flow base class."""

    __slots__ = ("__weakref__",)

    @property
    def output(self) -> OutputRef:
        """Return an :class:`OutputRef` referencing this node's output."""
        return OutputRef(self)

    def compile(self) -> CompiledFlowLike:
        """Statically compile and validate this flow into a compiled artifact."""
        return _get_compile_hook()(self)

    def run(self, /, *args: Any, **kwargs: Any) -> OutT_co:
        """Execute synchronously via the active :class:`~streamlet.Runtime`."""
        return cast(OutT_co, _get_runtime().run(self, *args, **kwargs))

    async def arun(self, /, *args: Any, **kwargs: Any) -> OutT_co:
        """Execute asynchronously via the active :class:`~streamlet.Runtime`."""
        return cast(OutT_co, await _get_runtime().arun(self, *args, **kwargs))

    def run_with(
        self,
        args: PySequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        flow_timeout: float | None = None,
    ) -> OutT_co:
        """Execute synchronously via the active runtime with explicit run options."""
        return cast(
            OutT_co,
            _get_runtime().run_with(
                self,
                args=args,
                kwargs=kwargs,
                run_id=run_id,
                flow_name=flow_name,
                metadata=metadata,
                flow_timeout=flow_timeout,
            ),
        )

    async def arun_with(
        self,
        args: PySequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        flow_timeout: float | None = None,
    ) -> OutT_co:
        """Execute asynchronously via the active runtime with explicit run options."""
        return cast(
            OutT_co,
            await _get_runtime().arun_with(
                self,
                args=args,
                kwargs=kwargs,
                run_id=run_id,
                flow_name=flow_name,
                metadata=metadata,
                flow_timeout=flow_timeout,
            ),
        )

    @overload
    def __rshift__(self, other: Flow[_NextT]) -> Flow[_NextT]: ...

    @overload
    def __rshift__(self, other: Mapping[Any, Flow[_NextT]]) -> Flow[_NextT]: ...

    @overload
    def __rshift__(self, other: list[Any] | Mapping[Any, Any]) -> Flow[Any]: ...

    def __rshift__(self, other: Any) -> Flow[Any]:
        return flatten_sequence(self, _coerce_flow(other, allow_route=True))

    def __rrshift__(self, other: list[Any]) -> Flow[OutT_co]:
        return cast(Flow[OutT_co], flatten_sequence(_coerce_flow(other), self))

    @overload
    def __or__(self, other: Flow[_AltT]) -> Flow[OutT_co | _AltT]: ...

    @overload
    def __or__(self, other: Mapping[Any, Flow[_AltT]]) -> Flow[OutT_co | _AltT]: ...

    @overload
    def __or__(self, other: list[Any] | Mapping[Any, Any]) -> Flow[Any]: ...

    def __or__(self, other: Any) -> Flow[Any]:
        return _coerce_catch(self, other)

    def __ror__(self, other: list[Any]) -> Flow[Any]:
        return Catch(primary=_coerce_flow(other), default=self)

    def __mul__(self, count: int) -> Flow[OutT_co]:
        return Loop(body=self, max_steps=_validate_repeat_count(count))

    def __rmul__(self, count: int) -> Flow[OutT_co]:
        return self.__mul__(count)

    def __call__(self, /, *args: Any, **kwargs: Any) -> Flow[OutT_co]:
        """Declaratively pre-fill arguments onto this workflow's entry node."""
        return Bound(self, args=args, kwargs=kwargs)

    def default_name(self) -> str:
        """Return the default display flow name derived from this node."""
        return "flow"

    def _output_path(self, base: NodePath) -> NodePath | None:
        return None

    def _output_label(self) -> str:
        return type(self).__name__

    @abstractmethod
    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield ``(relative_segments, child_node)`` pairs in canonical order."""

    @abstractmethod
    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return deterministic structure-hash token payload for this node."""

    @abstractmethod
    def format_expr(self) -> str:
        """Return human-readable DSL expression for ``repr``."""

    @abstractmethod
    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        """Evaluate this node asynchronously within ``session``."""

    def __repr__(self) -> str:
        return f"Flow({self.format_expr()})"


@dataclass(frozen=True, slots=True, repr=False)
class Node(Flow[R_co], Generic[P, R_co]):
    """Immutable leaf workflow node directly owning its :class:`NodeSpec`."""

    spec: NodeSpec

    @property
    def fn(self) -> Callable[P, Any]:
        """Return the original wrapped Python callable."""
        return cast(Callable[P, Any], self.spec.fn)

    @property
    def id(self) -> str:
        """Return the deterministic node identifier."""
        return self.spec.id

    @property
    def name(self) -> str:
        """Return the logical display and node-path name."""
        return self.spec.name

    @property
    def discard_output(self) -> bool:
        """Return whether this node discards its return value from the pipe."""
        return self.spec.discard_output

    @property
    def metadata(self) -> Mapping[str, Any]:
        """Return the frozen node metadata mapping."""
        return self.spec.metadata

    def run(self, /, *args: P.args, **kwargs: P.kwargs) -> R_co:
        """Execute synchronously via the active :class:`~streamlet.Runtime`."""
        return cast(R_co, _get_runtime().run(self, *args, **kwargs))

    async def arun(self, /, *args: P.args, **kwargs: P.kwargs) -> R_co:
        """Execute asynchronously via the active :class:`~streamlet.Runtime`."""
        return cast(R_co, await _get_runtime().arun(self, *args, **kwargs))

    def default_name(self) -> str:
        """Return this leaf node's logical name."""
        return self.spec.name

    def _output_path(self, base: NodePath) -> NodePath | None:
        return (*base, _node_path.node_segment(self.spec.name))

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield no children for a leaf node."""
        return iter(())

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structure-hash tokens for this leaf node."""
        del output_paths
        return ["Node", self.spec.id, self.spec.name, self.spec.discard_output]

    def format_expr(self) -> str:
        """Return the leaf node's display name."""
        return self.spec.name

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        node_path = (*ctx.node_path, _node_path.node_segment(self.spec.name))
        leaf_static = ctx.local_static_path(node_path)
        result = await session.run_leaf(self.spec, node_path, leaf_static, ctx)
        session.save_output(leaf_static, node_path, result, saved)
        return NO_PIPE if self.spec.discard_output else result

    def __reduce__(self) -> tuple[Any, ...]:
        return (Node, (self.spec,))

    def __repr__(self) -> str:
        return f"Node({self.spec.id!r})"


# --- Composite Workflow Nodes (10 Combinators) ---


@dataclass(frozen=True, slots=True, repr=False)
class Bound(Flow[OutT_co]):
    """Node pre-filling positional/keyword arguments onto an entry target.

    ``args`` and ``kwargs`` preserve exact caller argument types (including
    mutable or unhashable objects such as ``list``, ``dict``, or locks) while
    remaining excluded from ``__hash__`` so ``Bound`` is always safely hashable.
    """

    target: Flow[OutT_co]
    args: tuple[Any, ...] = field(default=(), hash=False)
    kwargs: Mapping[str, Any] = field(default=EMPTY_MAPPING, hash=False)

    def __post_init__(self) -> None:
        args_tuple = tuple(self.args)
        frozen_kwargs = _helpers.freeze_mapping(self.kwargs, recursive=False)
        for arg in args_tuple:
            _reject_nested_sentinel(arg)
        for value in frozen_kwargs.values():
            _reject_nested_sentinel(value)
        object.__setattr__(self, "args", args_tuple)
        object.__setattr__(self, "kwargs", frozen_kwargs)

    def _output_path(self, base: NodePath) -> NodePath | None:
        return base

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield the wrapped target node at the same path segment."""
        yield ((), self.target)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structural tokens distinguishing refs, CAUGHT_ERROR, and literals."""
        arg_tags = [_describe_bound_arg(arg, output_paths) for arg in self.args]
        kw_tags = [
            [key, _describe_bound_arg(self.kwargs[key], output_paths)]
            for key in sorted(self.kwargs)
        ]
        return ["Bound", arg_tags, kw_tags]

    def format_expr(self) -> str:
        """Format this bound node expression."""
        return f"{_format_grouped(self.target)}(...)"

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        bind_static = ctx.local_static_path(ctx.node_path)
        resolved_args = tuple(
            session.resolve_ref(
                arg,
                _node_path.bound_arg_path(bind_static, ctx.bind_depth, index),
                ctx,
                saved,
            )
            for index, arg in enumerate(self.args)
        )
        resolved_kwargs = {
            key: session.resolve_ref(
                val,
                _node_path.bound_kwarg_path(bind_static, ctx.bind_depth, key),
                ctx,
                saved,
            )
            for key, val in self.kwargs.items()
        }
        next_bind_depth = ctx.bind_depth + 1 if isinstance(self.target, Bound) else 0
        child_ctx = replace(
            ctx,
            bound_args=(*resolved_args, *ctx.bound_args),
            bound_kwargs={**resolved_kwargs, **ctx.bound_kwargs},
            bind_depth=next_bind_depth,
        )
        result = await self.target._eval(session, child_ctx, saved)
        session.save_output(bind_static, ctx.node_path, _no_pipe_to_none(result), saved)
        return result


@dataclass(frozen=True, slots=True, repr=False)
class Sequence(Flow[OutT_co]):
    """Sequential pipeline node with automatic associative flattening."""

    nodes: tuple[Flow[Any], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", _flatten_nodes(self.nodes))

    def _output_label(self) -> str:
        return "pipeline (>>)"

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield sequential children under ``s{index}`` segments."""
        for index, item in enumerate(self.nodes):
            yield ((_node_path.sequence_segment(index),), item)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structure-hash tokens for this sequence."""
        del output_paths
        return ["Sequence", len(self.nodes)]

    def format_expr(self) -> str:
        """Format this sequence with ``>>`` separators."""
        return " >> ".join(_format_grouped(child) for child in self.nodes)

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        current_ctx = ctx
        result: Any = NO_PIPE
        for index, child in enumerate(self.nodes):
            result = await child._eval(
                session,
                current_ctx.enter(_node_path.sequence_segment(index)),
                saved,
            )
            current_ctx = ctx.with_pipe(result)
        return result


@dataclass(frozen=True, slots=True, repr=False)
class Parallel(Flow[OutT_co]):
    """Static parallel fan-out returning a tuple of branch outputs."""

    branches: tuple[Flow[Any], ...]

    def __post_init__(self) -> None:
        branches = tuple(self.branches)
        if not branches:
            raise FlowDefinitionError("Parallel requires at least one branch")
        object.__setattr__(self, "branches", branches)

    def _output_label(self) -> str:
        return "parallel()"

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield parallel branches under ``p{index}`` segments."""
        for index, branch in enumerate(self.branches):
            yield ((_node_path.parallel_segment(index),), branch)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structure-hash tokens for this parallel fan-out."""
        del output_paths
        return ["Parallel", len(self.branches)]

    def format_expr(self) -> str:
        """Format this parallel fan-out expression."""
        rendered = ", ".join(branch.format_expr() for branch in self.branches)
        return f"parallel({rendered})"

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        branch_outputs = [_clone_outputs(saved) for _ in self.branches]
        branch_tasks = [
            functools.partial(
                branch._eval,
                session,
                ctx.enter(_node_path.parallel_segment(index)),
                branch_outputs[index],
            )
            for index, branch in enumerate(self.branches)
        ]
        results = await _concurrency._run_parallel(
            branch_tasks, concurrency=session.concurrency
        )
        for local_outputs in branch_outputs:
            saved.update(local_outputs)
        return tuple(_no_pipe_to_none(result) for result in results)


@dataclass(frozen=True, slots=True, repr=False)
class Each(Flow[OutT_co]):
    """Dynamic parallel fan-out applying ``body`` over each item in an iterable."""

    body: Flow[Any]
    concurrency: int | None = None

    def __post_init__(self) -> None:
        if self.concurrency is not None:
            try:
                validated = _helpers.validate_positive_int(
                    "concurrency", self.concurrency
                )
            except (TypeError, ValueError) as exc:
                raise FlowDefinitionError(str(exc)) from exc
            object.__setattr__(self, "concurrency", validated)

    def _output_label(self) -> str:
        return "each()"

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield the body node under the ``e*`` wildcard segment."""
        yield ((_node_path.PATH_EACH_WILDCARD,), self.body)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structure-hash tokens for this ``each()`` node."""
        del output_paths
        return ["Each"]

    def format_expr(self) -> str:
        """Format this ``each()`` expression."""
        rendered_body = self.body.format_expr()
        suffix = (
            f", concurrency={self.concurrency}" if self.concurrency is not None else ""
        )
        return f"each({rendered_body}{suffix})"

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        items = _validate_each_items(
            _extract_single_input(ctx, "each()"),
            node_path=_node_path.format_node_path(ctx.node_path),
        )
        if not items:
            return []
        limit = session.concurrency if self.concurrency is None else self.concurrency

        async def _run_item(index: int) -> Any:
            item_path = (*ctx.node_path, _node_path.each_segment(index))
            item_ctx = EvalContext(
                node_path=item_path,
                scope_path_stack=(*ctx.scope_path_stack, item_path),
                active_error=ctx.active_error,
                pipe=items[index],
            )
            return await self.body._eval(session, item_ctx, _clone_outputs(saved))

        if limit is not None:
            results = await _concurrency._run_indexed_pool(
                len(items), _run_item, concurrency=limit
            )
        else:
            item_tasks = [
                functools.partial(_run_item, index) for index in range(len(items))
            ]
            results = await _concurrency._run_parallel(item_tasks, concurrency=None)
        return [_no_pipe_to_none(result) for result in results]


@dataclass(frozen=True, slots=True, repr=False)
class Route(Flow[OutT_co]):
    """Conditional branch table keyed by upstream output."""

    branches: tuple[tuple[Any, Flow[Any]], ...] = ()
    default: Flow[Any] | None = None

    def __post_init__(self) -> None:
        branches = tuple((key, branch) for key, branch in self.branches)
        if not branches and self.default is None:
            raise FlowDefinitionError("Route requires at least one branch or a default")
        for key, _ in branches:
            if _route_key.contains_nan(key):
                raise FlowDefinitionError("Route key cannot contain NaN")
        object.__setattr__(self, "branches", branches)

    def _output_label(self) -> str:
        return "route()"

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield branch nodes under ``r{index}`` and optional default ``r*``."""
        for index, (_, branch) in enumerate(self.branches):
            yield ((_node_path.route_branch_segment(index),), branch)
        if self.default is not None:
            yield ((_node_path.PATH_ROUTE_DEFAULT,), self.default)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return deterministic hash tokens including normalized route keys."""
        del output_paths
        keys = [_route_key.normalize_route_key(key) for key, _ in self.branches]
        return ["Route", len(self.branches), keys, self.default is not None]

    def format_expr(self) -> str:
        """Format this route branch table."""
        parts = [
            f"{_route_key.format_route_key(key)}: {branch.format_expr()}"
            for key, branch in self.branches
        ]
        if self.default is not None:
            parts.append(f"...: {self.default.format_expr()}")
        return f"route({{{', '.join(parts)}}})"

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        decision_path = _node_path.format_node_path(
            (*ctx.node_path, _node_path.PATH_ROUTE_DECISION)
        )
        route_key = _extract_single_input(ctx, "route()")
        selected_segment, selected_node = self._match_branch(route_key, decision_path)
        next_ctx = ctx.with_pipe().enter(selected_segment)
        return await selected_node._eval(session, next_ctx, _clone_outputs(saved))

    def _match_branch(self, key: Any, decision_path: str) -> tuple[str, Flow[Any]]:
        for index, (branch_key, branch_node) in enumerate(self.branches):
            if _route_key.route_key_equals(branch_key, key):
                return _node_path.route_branch_segment(index), branch_node
        if self.default is not None:
            return _node_path.PATH_ROUTE_DEFAULT, self.default
        formatted = [
            _route_key.format_route_key(branch_key) for branch_key, _ in self.branches
        ]
        preview = (
            ", ".join(formatted[:8]) + ", ..."
            if len(formatted) > 8
            else ", ".join(formatted)
        )
        raise RoutingError(
            f"route() at {decision_path!r} has no branch matching "
            f"{_route_key.format_route_key(key)} "
            f"(available keys: {preview}; add a branch or pass default=...)",
            node_path=decision_path,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Route):
            return NotImplemented
        return (
            self.default == other.default
            and len(self.branches) == len(other.branches)
            and all(
                _route_key.route_key_equals(left_key, right_key)
                and left_branch == right_branch
                for (left_key, left_branch), (right_key, right_branch) in zip(
                    self.branches, other.branches, strict=True
                )
            )
        )

    def __hash__(self) -> int:
        return hash((tuple(branch for _, branch in self.branches), self.default))


@dataclass(frozen=True, slots=True, repr=False)
class Loop(Flow[OutT_co]):
    """Bounded loop node supporting fixed counts and predicate stopping."""

    body: Flow[OutT_co]
    max_steps: int
    until: Callable[[Any], Any] | None = None

    def __post_init__(self) -> None:
        try:
            validated = _helpers.validate_positive_int("max_steps", self.max_steps)
        except (TypeError, ValueError) as exc:
            raise FlowDefinitionError(str(exc)) from exc
        object.__setattr__(self, "max_steps", validated)
        if self.until is not None and not callable(self.until):
            raise FlowDefinitionError("Loop until predicate must be callable")

    def _output_label(self) -> str:
        return "loop()"

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield the loop body under the ``i*`` wildcard segment."""
        yield ((_node_path.PATH_LOOP_WILDCARD,), self.body)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structure-hash tokens for this loop."""
        del output_paths
        return [
            "Loop",
            self.max_steps,
            _route_key.qualified_name(self.until) if self.until else None,
        ]

    def format_expr(self) -> str:
        """Format this loop expression."""
        until_part = ", until=..." if self.until is not None else ""
        return (
            f"loop({self.body.format_expr()}{until_part}, max_steps={self.max_steps})"
        )

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        loop_static = ctx.local_static_path(ctx.node_path)
        current_ctx = ctx
        last_value: Any = NO_PIPE
        for iteration in range(self.max_steps):
            iter_path = (*ctx.node_path, _node_path.loop_segment(iteration))
            iter_ctx = replace(
                current_ctx,
                node_path=iter_path,
                scope_path_stack=(*ctx.scope_path_stack, iter_path),
            )
            value = await self.body._eval(session, iter_ctx, _clone_outputs(saved))
            last_value = value
            if self.until is not None:
                predicate_result = self.until(_no_pipe_to_none(value))
                if inspect.isawaitable(predicate_result):
                    predicate_result = await predicate_result
                if predicate_result:
                    return last_value
            current_ctx = ctx.with_pipe(last_value, repeat_loop_path=loop_static)
        return last_value


@dataclass(frozen=True, slots=True, repr=False)
class Safe(Flow[Result[OutT_co]]):
    """Fault-isolation node capturing outcomes into :class:`Result`."""

    target: Flow[OutT_co]

    def _output_label(self) -> str:
        return "safe()"

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield the wrapped target under the ``safe`` segment."""
        yield ((_node_path.PATH_SAFE,), self.target)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structure-hash tokens for this ``safe()`` wrapper."""
        del output_paths
        return ["Safe"]

    def format_expr(self) -> str:
        """Format this ``safe()`` expression."""
        return f"safe({self.target.format_expr()})"

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        try:
            value = await self.target._eval(
                session,
                ctx.enter(_node_path.PATH_SAFE),
                _clone_outputs(saved),
            )
        except Exception as exc:
            if _contains_uncatchable_error(exc):
                raise
            error_record = session.capture_error(exc)
            session.release_error(exc)
            return Result.failure(error_record)
        return Result.success(_no_pipe_to_none(value))


@dataclass(frozen=True, slots=True, repr=False)
class Catch(Flow[OutT_co]):
    """Exception-handling node with grouped typed handlers and optional default."""

    primary: Flow[Any]
    handlers: tuple[tuple[tuple[type[Exception], ...], Flow[Any]], ...] = ()
    default: Flow[Any] | None = None

    def __post_init__(self) -> None:
        if not self.handlers and self.default is None:
            raise FlowDefinitionError(
                "error fallback handler (primary | fallback) requires at least one "
                "handler or a default"
            )
        normalized: list[tuple[tuple[type[Exception], ...], Flow[Any]]] = []
        for exc_spec, handler in self.handlers:
            exc_types: Any = exc_spec if isinstance(exc_spec, tuple) else (exc_spec,)
            _node_path.validate_exception_types(
                exc_types,
                field_name="error fallback handler (primary | fallback)",
                error_cls=FlowDefinitionError,
            )
            for exc_type in exc_types:
                if issubclass(exc_type, _helpers.UNCATCHABLE_ERRORS):
                    raise FlowDefinitionError(
                        "error fallback handler (primary | fallback) cannot handle "
                        f"uncatchable error {exc_type.__name__}"
                    )
            normalized.append((exc_types, handler))
        object.__setattr__(self, "handlers", tuple(normalized))

    def _output_label(self) -> str:
        return "error fallback handler (primary | fallback)"

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield primary under ``try``, handlers under ``fb{i}``, default ``fb*``."""
        yield ((_node_path.PATH_CATCH_TRY,), self.primary)
        for index, (_, handler) in enumerate(self.handlers):
            yield ((_node_path.catch_handler_segment(index),), handler)
        if self.default is not None:
            yield ((_node_path.PATH_CATCH_DEFAULT,), self.default)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return deterministic hash tokens including qualified exception names."""
        del output_paths
        handlers = [
            [_route_key.qualified_name(exc_type) for exc_type in exc_types]
            for exc_types, _ in self.handlers
        ]
        return ["Catch", len(self.handlers), handlers, self.default is not None]

    def format_expr(self) -> str:
        """Format this fallback expression."""
        lhs = _format_grouped(self.primary)
        if not self.handlers and self.default is not None:
            return f"{lhs} | {_format_grouped(self.default)}"
        parts = [
            f"{_format_exc_types(exc_types)}: {handler.format_expr()}"
            for exc_types, handler in self.handlers
        ]
        if self.default is not None:
            parts.append(f"...: {self.default.format_expr()}")
        return f"{lhs} | {{{', '.join(parts)}}}"

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        try:
            return await self.primary._eval(
                session,
                ctx.enter(_node_path.PATH_CATCH_TRY),
                _clone_outputs(saved),
            )
        except Exception as exc:
            if _contains_uncatchable_error(exc):
                raise
            error_record = session.capture_error(exc)
            matched = self._match_handler(error_record)
            if matched is None:
                raise
            session.release_error(exc)
            segment, fallback_node = matched
            fallback_ctx = replace(
                ctx,
                node_path=(*ctx.node_path, segment),
                active_error=error_record,
                bound_args=(),
                bound_kwargs=EMPTY_MAPPING,
                bind_depth=0,
            )
            return await fallback_node._eval(
                session, fallback_ctx, _clone_outputs(saved)
            )

    def _match_handler(self, record: ErrorRecord) -> tuple[str, Flow[Any]] | None:
        for index, (exc_types, handler) in enumerate(self.handlers):
            if _record_matches_handler(record, exc_types):
                return _node_path.catch_handler_segment(index), handler
        if self.default is not None:
            return _node_path.PATH_CATCH_DEFAULT, self.default
        return None


@dataclass(frozen=True, slots=True, repr=False)
class Alias(Flow[OutT_co]):
    """Named wrapper node enabling unambiguous ``.output`` references."""

    alias: str
    target: Flow[OutT_co]

    def __post_init__(self) -> None:
        _node_path.require_non_empty_str("Alias alias", self.alias)

    def default_name(self) -> str:
        """Return this alias name as the default flow name."""
        return self.alias

    def _output_path(self, base: NodePath) -> NodePath | None:
        return (*base, _node_path.alias_segment(self.alias))

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield the aliased target under ``n[{alias}]``."""
        yield ((_node_path.alias_segment(self.alias),), self.target)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structure-hash tokens for this alias."""
        del output_paths
        return ["Alias", self.alias]

    def format_expr(self) -> str:
        """Format this alias expression."""
        return f"alias({self.alias!r}, {self.target.format_expr()})"

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        segment = _node_path.alias_segment(self.alias)
        alias_path = (*ctx.node_path, segment)
        alias_static = ctx.local_static_path(alias_path)
        result = await self.target._eval(session, ctx.enter(segment), saved)
        session.save_output(alias_static, alias_path, _no_pipe_to_none(result), saved)
        return result


@dataclass(frozen=True, slots=True, repr=False)
class Extension(Flow[Any]):
    """Open extension node interpreted by custom ``ExtensionHandler`` plugins."""

    kind: str
    name: str
    config: Mapping[str, Any] = field(default=EMPTY_MAPPING, hash=False)
    children: tuple[Flow[Any], ...] = ()
    pipe_out: Literal["single", "empty"] = "single"
    child_pipe: Literal["inherit", "single", "empty"] = "inherit"

    def __post_init__(self) -> None:
        _node_path.require_non_empty_str("Extension kind", self.kind)
        _node_path.require_non_empty_str("Extension name", self.name)
        if self.pipe_out not in ("single", "empty"):
            raise FlowDefinitionError(f"Invalid Extension pipe_out: {self.pipe_out!r}")
        if self.child_pipe not in ("inherit", "single", "empty"):
            raise FlowDefinitionError(
                f"Invalid Extension child_pipe: {self.child_pipe!r}"
            )
        object.__setattr__(self, "config", _node_path.freeze_node_mapping(self.config))
        object.__setattr__(self, "children", tuple(self.children))

    def _output_path(self, base: NodePath) -> NodePath | None:
        return (*base, _node_path.extension_segment(self.kind, self.name))

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield extension children under ``x[{kind}:{name}]/c{index}``."""
        segment = _node_path.extension_segment(self.kind, self.name)
        for index, child in enumerate(self.children):
            yield ((segment, _node_path.extension_child_segment(index)), child)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return structure-hash tokens for this extension (excluding config)."""
        del output_paths
        return [
            "Extension",
            self.kind,
            self.name,
            self.pipe_out,
            self.child_pipe,
            len(self.children),
        ]

    def format_expr(self) -> str:
        """Format this extension expression."""
        return f"extension({self.kind!r}, {self.name!r})"

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        return await session.run_extension(self, ctx, saved)


# --- Closed Node Union, OutputRef, and Evaluation Protocols ---


AnyNode: TypeAlias = (
    Node[Any, Any]
    | Bound[Any]
    | Sequence[Any]
    | Parallel[Any]
    | Each[Any]
    | Route[Any]
    | Loop[Any]
    | Safe[Any]
    | Catch[Any]
    | Alias[Any]
    | Extension
)

NODE_TYPES: Final[tuple[type[Any], ...]] = (
    Node,
    Bound,
    Sequence,
    Parallel,
    Each,
    Route,
    Loop,
    Safe,
    Catch,
    Alias,
    Extension,
)


@dataclass(frozen=True, slots=True)
class OutputRef:
    """Output reference to a ``Node``, ``Bound``, ``Alias``, or ``Extension``."""

    target: Flow[Any]

    def __post_init__(self) -> None:
        if not isinstance(self.target, (Node, Bound, Alias, Extension)):
            target_label = (
                self.target._output_label()
                if isinstance(self.target, Flow)
                else type(self.target).__name__
            )
            raise FlowDefinitionError(
                f"Cannot read .output directly from {target_label}; "
                "wrap with alias('name', flow)"
            )
        underlying = _unwrap_output_target(self.target)
        if isinstance(underlying, Node) and underlying.spec.discard_output:
            raise FlowDefinitionError(
                f"Cannot reference .output of discard_output node "
                f"{underlying.spec.name!r}"
            )
        if isinstance(underlying, Extension) and underlying.pipe_out == "empty":
            raise FlowDefinitionError(
                "Cannot reference .output of pipe_out='empty' extension "
                f"{underlying.kind}:{underlying.name!r}"
            )


@dataclass(frozen=True, slots=True)
class EvalContext:
    """Immutable per-node evaluation state threaded down the node tree."""

    node_path: NodePath
    scope_path_stack: tuple[NodePath, ...]
    active_error: ErrorRecord | None = None
    pipe: Any = NO_PIPE
    entry_args: tuple[Any, ...] = ()
    entry_kwargs: Mapping[str, Any] = EMPTY_MAPPING
    is_entry: bool = False
    bound_args: tuple[Any, ...] = ()
    bound_kwargs: Mapping[str, Any] = EMPTY_MAPPING
    repeat_loop_path: NodePath | None = None
    bind_depth: int = 0
    pipe_overridden: bool = False

    def enter(self, *segments: str, **updates: Any) -> EvalContext:
        """Return a child context with ``segments`` appended to ``node_path``."""
        return replace(self, node_path=(*self.node_path, *segments), **updates)

    def with_pipe(self, pipe: Any = NO_PIPE, **updates: Any) -> EvalContext:
        """Return a non-entry context carrying ``pipe`` in the current scope."""
        return EvalContext(
            node_path=self.node_path,
            scope_path_stack=self.scope_path_stack,
            active_error=self.active_error,
            pipe=pipe,
            **updates,
        )

    def local_static_path(self, full_path: NodePath) -> NodePath:
        """Strip this compiled flow's root prefix and normalize dynamic segments."""
        return _node_path.to_static_path(full_path[len(self.scope_path_stack[0]) :])


class RunSession(Protocol):
    """Thin engine protocol (6 methods + 1 property) consumed by node ``_eval``."""

    @property
    def concurrency(self) -> int | None:
        """Maximum concurrent branches or items, or ``None`` if unbounded."""

    async def run_leaf(
        self,
        spec: NodeSpec,
        node_path: NodePath,
        leaf_static: NodePath,
        ctx: EvalContext,
    ) -> Any:
        """Execute a leaf node through middlewares and optional dynamic subflow."""

    async def run_extension(
        self,
        node: Extension,
        ctx: EvalContext,
        saved: SavedOutputs,
    ) -> Any:
        """Execute an :class:`Extension` node through its registered handler."""

    def capture_error(self, exc: BaseException) -> ErrorRecord:
        """Snapshot ``exc`` into an :class:`ErrorRecord` with tracked origins."""

    def release_error(self, exc: BaseException) -> None:
        """Release tracked error origins for ``exc`` and its exception chain."""

    def resolve_ref(
        self,
        value: Any,
        site: NodePath,
        ctx: EvalContext,
        saved: SavedOutputs,
    ) -> Any:
        """Resolve ``CAUGHT_ERROR``, ``OutputRef``, or a literal bound value."""

    def save_output(
        self,
        static_path: NodePath,
        runtime_path: NodePath,
        value: Any,
        saved: SavedOutputs,
    ) -> None:
        """Store ``value`` in ``saved`` when ``static_path`` is referenced later."""


class CompiledFlowLike(Protocol):
    """Read-only structural view of a compiled flow artifact."""

    @property
    def root(self) -> AnyNode:
        """Root node of the compiled workflow tree."""

    @property
    def structure_hash(self) -> str:
        """Deterministic SHA-256 hex digest of the workflow structure."""

    @property
    def node_specs(self) -> Mapping[str, NodeSpec]:
        """Mapping from node ID to leaf :class:`NodeSpec`."""

    @property
    def pipe_modes(self) -> Mapping[NodePath, Any]:
        """Static wiring mode for each leaf node path."""

    @property
    def loop_repeat_modes(self) -> Mapping[tuple[NodePath, NodePath], Any]:
        """Static wiring mode for second-and-later loop iterations."""

    @property
    def resolved_refs(self) -> Mapping[NodePath, Any]:
        """Resolved ``OutputRef`` descriptors keyed by bound argument path."""

    @property
    def saved_output_paths(self) -> frozenset[NodePath]:
        """Static paths whose outputs must be retained for downstream refs."""

    @property
    def extension_kinds(self) -> frozenset[str]:
        """Extension kinds referenced in this compiled workflow."""

    @property
    def tags(self) -> frozenset[str]:
        """Union of capability tags declared across all compiled leaf nodes."""


class _RuntimeFacade(Protocol):
    def run(self, flow: Any, /, *args: Any, **kwargs: Any) -> Any: ...

    async def arun(self, flow: Any, /, *args: Any, **kwargs: Any) -> Any: ...

    def run_with(
        self,
        flow: Any,
        args: PySequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        flow_timeout: float | None = None,
    ) -> Any: ...

    async def arun_with(
        self,
        flow: Any,
        args: PySequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        flow_timeout: float | None = None,
    ) -> Any: ...


# --- Tree Operations, Structure Hashing & Runtime Hook Registration ---


def flatten_sequence(*nodes: Flow[Any]) -> Flow[Any]:
    """Compose nodes sequentially with associative flattening."""
    flat = _flatten_nodes(nodes)
    if len(flat) == 1:
        return flat[0]
    return Sequence(nodes=flat)


def iter_children_with_segments(
    flow: Flow[Any],
) -> Iterator[tuple[NodePath, AnyNode]]:
    """Yield ``(relative_segments, child_node)`` pairs in canonical order."""
    for segments, child in flow.children_with_segments():
        yield segments, _as_node(child)


def walk_nodes(flow: Flow[Any]) -> Iterator[AnyNode]:
    """Yield every node in ``flow`` in deterministic pre-order."""
    root = _as_node(flow)
    yield root
    for _, child in iter_children_with_segments(root):
        yield from walk_nodes(child)


def default_flow_name(flow: Flow[Any]) -> str:
    """Return the default display flow name derived from ``flow``."""
    return flow.default_name()


def structure_hash(flow: Flow[Any]) -> str:
    """Compute a deterministic SHA-256 hex hash of ``flow``'s workflow structure."""
    output_paths_by_id: dict[int, list[str]] = {}
    _collect_output_paths(flow, (), output_paths_by_id)
    tokens: list[str] = []
    _append_hash_tokens(flow, tokens, output_paths_by_id)
    return hashlib.sha256("\x1f".join(tokens).encode("utf-8")).hexdigest()


def register_hooks(
    *,
    get_runtime: Callable[[], _RuntimeFacade],
    compile_flow: Callable[[Flow[Any]], CompiledFlowLike],
) -> None:
    """Register runtime and compile hooks (invoked on ``streamlet.runtime`` load)."""
    global _RUNTIME_HOOK, _COMPILE_HOOK
    _RUNTIME_HOOK = get_runtime
    _COMPILE_HOOK = compile_flow


# --- Private Hook State, Coercion, Formatting & Evaluation Helpers ---


_RUNTIME_HOOK: Callable[[], _RuntimeFacade] | None = None
_COMPILE_HOOK: Callable[[Flow[Any]], CompiledFlowLike] | None = None


def _get_runtime() -> _RuntimeFacade:
    if _RUNTIME_HOOK is None:
        raise RuntimeError(
            "Streamlet runtime hooks are not registered; import 'streamlet' first"
        )
    return _RUNTIME_HOOK()


def _get_compile_hook() -> Callable[[Flow[Any]], CompiledFlowLike]:
    if _COMPILE_HOOK is None:
        raise RuntimeError(
            "Streamlet compile hook is not registered; import 'streamlet' first"
        )
    return _COMPILE_HOOK


def _as_node(flow: Any) -> AnyNode:
    if not isinstance(flow, NODE_TYPES):
        raise FlowDefinitionError(f"Unsupported workflow node: {type(flow).__name__!r}")
    return cast(AnyNode, flow)


def _flatten_nodes(nodes: Iterable[Flow[Any]]) -> tuple[Flow[Any], ...]:
    flat = [
        inner
        for item in nodes
        for inner in (item.nodes if isinstance(item, Sequence) else (item,))
    ]
    if not flat:
        raise FlowDefinitionError("Sequence requires at least one node")
    return tuple(flat)


def _unwrap_output_target(node: Flow[Any]) -> Flow[Any]:
    current = node
    while isinstance(current, (Bound, Alias)):
        current = current.target
    return current


def _contains_nested_sentinel(value: Any, seen: set[int]) -> bool:
    if isinstance(value, (OutputRef, ErrorSentinel)):
        return True
    if not isinstance(value, (list, tuple, set, frozenset, Mapping)):
        return False
    obj_id = id(value)
    if obj_id in seen:
        return False
    seen.add(obj_id)
    if isinstance(value, Mapping):
        return any(
            _contains_nested_sentinel(entry_key, seen)
            or _contains_nested_sentinel(entry_val, seen)
            for entry_key, entry_val in value.items()
        )
    return any(_contains_nested_sentinel(item, seen) for item in value)


def _reject_nested_sentinel(value: Any) -> None:
    if isinstance(value, (OutputRef, ErrorSentinel)):
        return
    if isinstance(
        value, (list, tuple, set, frozenset, Mapping)
    ) and _contains_nested_sentinel(value, set()):
        raise FlowDefinitionError(
            "OutputRef and CAUGHT_ERROR must be passed directly as node "
            "arguments, not nested inside containers"
        )


def _collect_output_paths(
    node: Flow[Any], base: NodePath, index: dict[int, list[str]]
) -> None:
    own_path = node._output_path(base)
    if own_path is not None:
        index.setdefault(id(node), []).append(format_node_path(own_path))
    for segments, child in node.children_with_segments():
        _collect_output_paths(child, (*base, *segments), index)


def _describe_bound_arg(value: Any, output_paths: Mapping[int, list[str]]) -> Any:
    # Structural arg tags: "E" = CAUGHT_ERROR, "R" = in-flow OutputRef paths,
    # "R?" = external OutputRef target type, "V" = literal bound value.
    if value is CAUGHT_ERROR:
        return "E"
    if isinstance(value, OutputRef):
        paths = output_paths.get(id(value.target))
        if paths:
            return ["R", paths]
        return ["R?", type(value.target).__name__]
    return "V"


def _append_hash_tokens(
    node: Flow[Any], tokens: list[str], output_paths: Mapping[int, list[str]]
) -> None:
    tokens.append("(")
    tokens.append(_route_key.encode_json(node.hash_tokens(output_paths)))
    for segments, child in node.children_with_segments():
        tokens.append(_route_key.encode_json(list(segments)))
        _append_hash_tokens(child, tokens, output_paths)
    tokens.append(")")


def _format_grouped(node: Flow[Any]) -> str:
    rendered = node.format_expr()
    if isinstance(node, (Sequence, Catch)):
        return f"({rendered})"
    return rendered


def _format_exc_types(exc_types: tuple[type[Exception], ...]) -> str:
    if len(exc_types) == 1:
        return exc_types[0].__name__
    return f"({', '.join(exc_type.__name__ for exc_type in exc_types)})"


def _list_to_flow(items: list[Any]) -> Flow[Any]:
    if not items:
        raise FlowDefinitionError("Parallel or each() list expression cannot be empty")
    if len(items) == 2 and items[1] is Ellipsis:
        if items[0] is Ellipsis:
            raise FlowDefinitionError("each() target cannot be Ellipsis")
        return Each(body=_coerce_flow(items[0]))
    if any(item is Ellipsis for item in items):
        raise FlowDefinitionError("each() list syntax requires exactly [node, ...]")
    return Parallel(branches=tuple(_coerce_flow(item) for item in items))


def _coerce_route(branches: Mapping[Any, Any], *, default: Any = None) -> Route[Any]:
    if not isinstance(branches, Mapping):
        raise FlowDefinitionError(
            f"route() expects a Mapping of branches, got {type(branches).__name__!r}"
        )
    branch_items: list[tuple[Any, Flow[Any]]] = []
    ellipsis_default: Flow[Any] | None = None
    for key, branch in branches.items():
        if key is Ellipsis:
            if default is not None:
                raise FlowDefinitionError(
                    "Cannot specify both '...' branch and default= in route()"
                )
            ellipsis_default = _coerce_flow(branch)
        else:
            branch_items.append((key, _coerce_flow(branch)))
    default_node = (
        ellipsis_default
        if ellipsis_default is not None
        else (_coerce_flow(default) if default is not None else None)
    )
    return Route(branches=tuple(branch_items), default=default_node)


def _coerce_flow(obj: Any, *, allow_route: bool = False) -> Flow[Any]:
    if isinstance(obj, Flow):
        return obj
    if isinstance(obj, list):
        return _list_to_flow(obj)
    if allow_route and isinstance(obj, Mapping):
        return _coerce_route(obj)
    expected = "Flow, list, or route dict" if allow_route else "Flow or list"
    if callable(obj):
        name = getattr(obj, "__name__", None) or type(obj).__name__
        raise FlowDefinitionError(
            f"Expected {expected}, got plain callable {name!r} "
            "(hint: wrap it with @node first)"
        )
    raise FlowDefinitionError(f"Expected {expected}, got {type(obj).__name__!r}")


def _coerce_catch(primary: Flow[Any], other: Any) -> Catch[Any]:
    if not isinstance(other, Mapping):
        return Catch(primary=primary, default=_coerce_flow(other))
    handlers: list[tuple[tuple[type[Exception], ...], Flow[Any]]] = []
    default: Flow[Any] | None = None
    for key, handler_obj in other.items():
        if key is Ellipsis:
            default = _coerce_flow(handler_obj)
        elif isinstance(key, tuple):
            if not key:
                raise FlowDefinitionError("Catch exception tuple cannot be empty")
            handlers.append((key, _coerce_flow(handler_obj)))
        else:
            handlers.append(((key,), _coerce_flow(handler_obj)))
    return Catch(primary=primary, handlers=tuple(handlers), default=default)


def _validate_repeat_count(count: Any) -> int:
    try:
        return _helpers.validate_positive_int("repeat count", count)
    except (TypeError, ValueError) as exc:
        raise FlowDefinitionError(str(exc)) from exc


def _extract_single_input(ctx: EvalContext, construct_name: str) -> Any:
    if not ctx.is_entry:
        if ctx.pipe is NO_PIPE:
            raise FlowDefinitionError(
                f"{construct_name} requires an upstream input value"
            )
        return ctx.pipe
    if ctx.entry_kwargs or len(ctx.entry_args) != 1:
        raise FlowDefinitionError(
            f"{construct_name} at entry expects exactly 1 positional argument"
        )
    return ctx.entry_args[0]


def _validate_each_items(value: Any, *, node_path: str | None = None) -> list[Any]:
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise InputValidationError(
            "each() rejects str/bytes/Mapping to avoid splitting characters or dict "
            f"keys (got {type(value).__name__}); wrap it in a list or pass "
            ".items()/.values()",
            node_path=node_path,
        )
    if not isinstance(value, Iterable):
        raise InputValidationError(
            f"each() requires an iterable, got {type(value).__name__}",
            node_path=node_path,
        )
    return list(value)


def _record_matches_handler(
    record: ErrorRecord, exc_types: tuple[type[Exception], ...]
) -> bool:
    if record.matches(*exc_types):
        return True
    if (
        record.matches(RetryExhaustedError)
        and record.cause is not None
        and record.cause.matches(*exc_types)
    ):
        return True
    return bool(record.sub_errors) and all(
        _record_matches_handler(sub, exc_types) for sub in record.sub_errors
    )


def _contains_uncatchable_error(exc: BaseException) -> bool:
    return any(
        isinstance(leaf, _helpers.UNCATCHABLE_ERRORS)
        for leaf in _helpers.flatten_exception_group(exc)
    )


def _clone_outputs(saved_outputs: SavedOutputs) -> SavedOutputs:
    return dict(saved_outputs) if saved_outputs else {}


def _no_pipe_to_none(value: Any) -> Any:
    return None if value is NO_PIPE else value


__all__ = [
    "CAUGHT_ERROR",
    "EMPTY_MAPPING",
    "NODE_TYPES",
    "Alias",
    "AnyNode",
    "Bound",
    "Catch",
    "CompiledFlowLike",
    "Each",
    "ErrorSentinel",
    "EvalContext",
    "Extension",
    "Flow",
    "Loop",
    "Node",
    "NodePath",
    "NodeSpec",
    "OutputRef",
    "Parallel",
    "RetryPolicy",
    "Route",
    "RunSession",
    "Safe",
    "SavedOutputs",
    "Sequence",
    "default_flow_name",
    "flatten_sequence",
    "format_node_path",
    "iter_children_with_segments",
    "parse_node_path",
    "register_hooks",
    "structure_hash",
    "walk_nodes",
]
