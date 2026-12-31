"""Layer 2c (private): Evaluation context, RunSession protocol, and runtime hook."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from collections.abc import Sequence as PySequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

from streamlet._context import NO_PIPE, FlowContext
from streamlet._helpers import EMPTY_MAPPING, NodePath
from streamlet.exceptions import FlowDefinitionError
from streamlet.spec import NodeSpec


@dataclass(frozen=True, slots=True)
class _ParallelOutput:
    """Internal wrapper distinguishing parallel() tuples from user tuple returns."""

    values: tuple[Any, ...]


def unwrap_pipe(value: Any) -> Any:
    """Convert internal ``NO_PIPE`` and ``_ParallelOutput`` sentinels to user values."""
    if value is NO_PIPE:
        return None
    if isinstance(value, _ParallelOutput):
        return value.values
    return value


@dataclass(frozen=True, slots=True)
class EvalContext:
    """Immutable per-node evaluation state threaded down the node tree."""

    node_path: NodePath
    pipe: Any = NO_PIPE
    entry_args: tuple[Any, ...] = ()
    entry_kwargs: Mapping[str, Any] = EMPTY_MAPPING
    is_entry: bool = False
    allow_ignoring_entry_args: bool = False

    def enter(self, *segments: str, **updates: Any) -> EvalContext:
        """Return a child context with ``segments`` appended to ``node_path``."""
        return replace(self, node_path=(*self.node_path, *segments), **updates)

    def with_pipe(self, pipe: Any = NO_PIPE) -> EvalContext:
        """Return a non-entry context carrying ``pipe`` in the current flow."""
        return EvalContext(node_path=self.node_path, pipe=pipe)


class RunSession(Protocol):
    """Thin engine protocol consumed by composite and leaf node ``_eval``."""

    @property
    def concurrency(self) -> int | None:
        """Maximum concurrent branches or items, or ``None`` if unbounded."""

    @property
    def has_events(self) -> bool:
        """Return ``True`` when at least one :class:`EventSink` is attached."""

    def make_control_context(self, node_path: str) -> FlowContext:
        """Build a read-only :class:`FlowContext` for control-flow callbacks."""

    async def emit_control_event(
        self,
        kind: Literal[
            "route.decided",
            "parallel.started",
            "parallel.finished",
            "each.started",
            "each.finished",
            "loop.step",
        ],
        node_path: str,
        detail: Mapping[str, Any],
        *,
        duration_ms: float | None = None,
        shield: bool = False,
    ) -> None:
        """Emit a control-flow progress event when an event sink is active."""

    async def run_leaf(
        self,
        spec: NodeSpec,
        node_path: NodePath,
        ctx: EvalContext,
    ) -> Any:
        """Execute a leaf node through middlewares and executors."""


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
    ) -> Any: ...


# --- Runtime Hook Registration ---


_RUNTIME_HOOK: Callable[[], _RuntimeFacade] | None = None


def register_runtime_hook(get_runtime: Callable[[], _RuntimeFacade]) -> None:
    """Register the active runtime lookup hook on ``streamlet.runtime`` load."""
    global _RUNTIME_HOOK
    _RUNTIME_HOOK = get_runtime


def get_runtime() -> _RuntimeFacade:
    """Return the active runtime facade registered by ``streamlet.runtime``."""
    if _RUNTIME_HOOK is None:
        raise RuntimeError(
            "Streamlet runtime hooks are not registered; import 'streamlet' first"
        )
    return _RUNTIME_HOOK()


# --- Shared Evaluation Helpers ---


def extract_single_input(ctx: EvalContext, construct_name: str) -> Any:
    """Extract the single upstream or entry positional argument for a node."""
    if not ctx.is_entry:
        if ctx.pipe is NO_PIPE:
            raise FlowDefinitionError(
                f"{construct_name} requires an upstream input value"
            )
        return unwrap_pipe(ctx.pipe)
    if ctx.entry_kwargs or len(ctx.entry_args) != 1:
        raise FlowDefinitionError(
            f"{construct_name} at entry expects exactly 1 positional argument"
        )
    return ctx.entry_args[0]
