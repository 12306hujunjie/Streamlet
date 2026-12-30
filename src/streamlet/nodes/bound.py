"""Layer 4b: Bound node pre-filling positional and keyword arguments."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, TypeVar

from streamlet import _helpers, _node_path, _session
from streamlet._node_path import NodePath
from streamlet._session import EvalContext, RunSession, SavedOutputs
from streamlet.exceptions import FlowDefinitionError
from streamlet.nodes.base import Flow, OutputRef, _format_grouped
from streamlet.spec import CAUGHT_ERROR, EMPTY_MAPPING, ErrorSentinel

OutT_co = TypeVar("OutT_co", covariant=True)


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

    def _supports_output_ref(self) -> bool:
        return True

    def _discard_output_name(self) -> str | None:
        return self.target._discard_output_name()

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
        session.save_output(
            bind_static, ctx.node_path, _session.no_pipe_to_none(result), saved
        )
        return result


# --- Private Bound Validation & Hash Helpers ---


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


__all__ = ["Bound"]
