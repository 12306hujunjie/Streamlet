"""Layer 2c (private): Evaluation context, RunSession protocol, and runtime hooks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from collections.abc import Sequence as PySequence
from dataclasses import dataclass, replace
from typing import Any, Protocol, TypeAlias

from streamlet import _node_path
from streamlet._context import NO_PIPE
from streamlet._node_path import NodePath
from streamlet._results import ErrorRecord
from streamlet.exceptions import FlowDefinitionError
from streamlet.spec import EMPTY_MAPPING, NodeSpec

SavedOutputs: TypeAlias = dict[NodePath, Any]


# --- Evaluation Context & Thin RunSession Protocol ---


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
    """Thin engine protocol (5 methods + 1 property) consumed by node ``_eval``."""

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


# --- Runtime & Compile Hook Registration ---


_RUNTIME_HOOK: Callable[[], _RuntimeFacade] | None = None
_COMPILE_HOOK: Callable[[Any], Any] | None = None


def register_hooks(
    *,
    get_runtime: Callable[[], _RuntimeFacade],
    compile_flow: Callable[[Any], Any],
) -> None:
    """Register runtime and compile hooks (invoked on ``streamlet.runtime`` load)."""
    global _RUNTIME_HOOK, _COMPILE_HOOK
    _RUNTIME_HOOK = get_runtime
    _COMPILE_HOOK = compile_flow


def get_runtime() -> _RuntimeFacade:
    """Return the active runtime facade registered by ``streamlet.runtime``."""
    if _RUNTIME_HOOK is None:
        raise RuntimeError(
            "Streamlet runtime hooks are not registered; import 'streamlet' first"
        )
    return _RUNTIME_HOOK()


def get_compile_hook() -> Callable[[Any], Any]:
    """Return the compile hook registered by ``streamlet.runtime``."""
    if _COMPILE_HOOK is None:
        raise RuntimeError(
            "Streamlet compile hook is not registered; import 'streamlet' first"
        )
    return _COMPILE_HOOK


# --- Shared Evaluation Helpers ---


def extract_single_input(ctx: EvalContext, construct_name: str) -> Any:
    """Extract the single upstream or entry positional argument for a node."""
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


def clone_outputs(saved_outputs: SavedOutputs) -> SavedOutputs:
    """Return a shallow copy of ``saved_outputs`` for an isolated branch scope."""
    return dict(saved_outputs) if saved_outputs else {}


def no_pipe_to_none(value: Any) -> Any:
    """Convert the internal ``NO_PIPE`` sentinel to ``None``."""
    return None if value is NO_PIPE else value
