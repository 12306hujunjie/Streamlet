"""User middleware seam: Middleware protocol and the opt-in CheckpointMiddleware."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Protocol, TypeAlias, runtime_checkable

from streamlet.context import NodeCall
from streamlet.storage import StateStore

NextCall: TypeAlias = Callable[[NodeCall], Awaitable[Any]]


@runtime_checkable
class Middleware(Protocol):
    """Wraps one leaf invocation: ``async def __call__(self, call, call_next)``.

    User middlewares always run inside the node's fallback and outside its
    retry, timeout and validation stages, i.e. once per node invocation.
    """

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Intercept ``call`` and delegate via ``call_next``."""


class CheckpointMiddleware:
    """Opt-in resume cache: successful node results keyed per ``run_id``.

    Values live in ``checkpoint:{run_id}`` of ``store`` (default: the run's
    ``Runtime.store``) under ``key_fn(call)`` (default: ``call.node_path``).
    Re-running a ``run_id`` skips nodes that already succeeded. Fallback
    values, failures and cancellations are never cached because user
    middlewares run inside the fallback stage. Change the ``run_id`` (or
    ``key_fn``) after changing the flow topology.
    """

    def __init__(
        self,
        store: StateStore | None = None,
        *,
        key_fn: Callable[[NodeCall], str] | None = None,
    ) -> None:
        self._store = store
        self._key_fn = key_fn

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Return the cached result or run and cache a successful result."""
        store = self._store if self._store is not None else call.state.store
        namespace = f"checkpoint:{call.run_id}"
        key = call.node_path if self._key_fn is None else self._key_fn(call)
        found, cached = await store.get(namespace, key)
        if found:
            return cached
        result = await call_next(call)
        await store.set(namespace, key, result)
        return result


__all__ = ["CheckpointMiddleware", "Middleware", "NextCall"]
