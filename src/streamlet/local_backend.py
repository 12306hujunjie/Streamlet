"""Built-in local ``anyio`` :class:`~streamlet.spi.ExecutionBackend`.

This L2 default backend runs async nodes directly on the active ``anyio`` event
loop and offloads synchronous nodes via ``anyio.to_thread.run_sync(...,
abandon_on_cancel=True)`` with per-attempt cooperative cancellation events.
Retries use a lightweight built-in backoff loop (zero ``tenacity`` dependency),
timeouts use ``anyio.move_on_after`` with exact ``cancelled_caught`` attribution,
and parallel fan-out uses an ``O(concurrency)`` sliding-window worker pool
with Python 3.10–3.14 duck-typed exception-group unwrapping (no ``except*``).
"""

from __future__ import annotations

import functools
import secrets
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Final, TypeVar, cast

import anyio

from streamlet.ast import RetryPolicy
from streamlet.context import FlowContext, NodeContext
from streamlet.exceptions import (
    InputValidationError,
    NodeTimeoutError,
    PauseToken,
    RetryExhaustedError,
    StreamletError,
)
from streamlet.spi import (
    UNSET,
    BackendCapabilities,
    ErrorRecord,
    ExecutionHost,
    NodeCall,
    NodeOutcome,
    SignalPaused,
    SignalRequest,
    SignalResult,
    SignalValue,
)
from streamlet.validation import validate_value
from streamlet.worker import (
    StepExecutionResult,
    SyncAwaitableError,
    run_step_fn,
    run_step_fn_sync,
)

__all__ = ["LocalBackend"]

_T = TypeVar("_T")

_LOCAL_CAPABILITIES: Final[BackendCapabilities] = BackendCapabilities(
    supports_retry=True,
    supports_timeout=True,
    event_sourced=False,
    blocking_wait=False,
    cross_process=False,
)


def _default_run_id() -> str:
    return uuid.uuid4().hex


def _schema_display_name(schema: Any) -> str | None:
    if schema is None:
        return None
    if isinstance(schema, type):
        if schema.__module__ == "builtins":
            return schema.__qualname__
        return f"{schema.__module__}.{schema.__qualname__}"
    return repr(schema)


def _flatten_exceptions(exc: BaseException) -> list[BaseException]:
    """Recursively flatten a duck-typed ``BaseExceptionGroup``/``ExceptionGroup``."""
    sub = getattr(exc, "exceptions", None)
    if not isinstance(sub, tuple) or not all(
        isinstance(item, BaseException) for item in sub
    ):
        return [exc]
    flat: list[BaseException] = []
    for item in sub:
        flat.extend(_flatten_exceptions(item))
    return flat


def _unwrap_task_group_error(exc: BaseException) -> BaseException:
    """Return the sole leaf error of a task-group error, or preserve multi-errors."""
    leaves = _flatten_exceptions(exc)
    if len(leaves) == 1:
        return leaves[0]
    return exc


def _is_retryable(exc: Exception, policy: RetryPolicy) -> bool:
    """Evaluate SSOT retryability rules for ``exc`` under ``policy``."""
    if isinstance(exc, (InputValidationError, SyncAwaitableError)):
        return False
    if isinstance(exc, StreamletError) and not exc.retryable:
        return any(
            exc_type is not StreamletError
            and issubclass(exc_type, StreamletError)
            and isinstance(exc, exc_type)
            for exc_type in policy.retry_on
        )
    if getattr(exc, "retryable", None) is False:
        return False
    return isinstance(exc, policy.retry_on)


def _compute_backoff_delay(policy: RetryPolicy, attempt: int) -> float:
    """Compute exponential backoff delay in seconds with optional jitter."""
    base = min(
        policy.backoff_s * (policy.backoff_factor ** (attempt - 1)),
        policy.max_backoff_s,
    )
    if policy.jitter > 0.0 and base > 0.0:
        unit = secrets.randbelow(1_000_001) / 1_000_000.0
        factor = 1.0 + policy.jitter * (2.0 * unit - 1.0)
        return max(0.0, base * factor)
    return base


def _validate_positive_limit(name: str, value: int | None) -> None:
    if value is not None and value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


class LocalBackend:
    """Default single-process ``anyio`` implementation of :class:`ExecutionBackend`.

    Args:
        default_concurrency: Optional default cap for :meth:`run_parallel`.
        leaf_concurrency: Optional semaphore cap limiting concurrent leaf node
            attempts executed through this backend instance.
        clock_ns: Optional nanosecond clock callable (defaults to
            :func:`time.time_ns`).
        id_factory: Optional run ID generator (defaults to random UUID4 hex).
    """

    def __init__(
        self,
        *,
        default_concurrency: int | None = None,
        leaf_concurrency: int | None = None,
        clock_ns: Callable[[], int] | None = None,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        _validate_positive_limit("default_concurrency", default_concurrency)
        _validate_positive_limit("leaf_concurrency", leaf_concurrency)
        self._default_concurrency = default_concurrency
        self._leaf_concurrency = leaf_concurrency
        self._leaf_semaphore: anyio.Semaphore | None = (
            anyio.Semaphore(leaf_concurrency) if leaf_concurrency is not None else None
        )
        self._clock_ns = time.time_ns if clock_ns is None else clock_ns
        self._id_factory = _default_run_id if id_factory is None else id_factory

    @property
    def capabilities(self) -> BackendCapabilities:
        """Advertise local execution capabilities."""
        return _LOCAL_CAPABILITIES

    def scoped(
        self,
        *,
        concurrency: int | None = None,
        leaf_concurrency: int | None = None,
    ) -> LocalBackend:
        """Return a run-isolated copy with a dedicated leaf semaphore.

        Args:
            concurrency: Optional override for ``default_concurrency``.
            leaf_concurrency: Optional override for ``leaf_concurrency``.

        Returns:
            A fresh :class:`LocalBackend` sharing clock and ID factory but
            owning an isolated leaf semaphore.
        """
        return LocalBackend(
            default_concurrency=(
                self._default_concurrency if concurrency is None else concurrency
            ),
            leaf_concurrency=(
                self._leaf_concurrency if leaf_concurrency is None else leaf_concurrency
            ),
            clock_ns=self._clock_ns,
            id_factory=self._id_factory,
        )

    async def _execute_attempt(
        self,
        call: NodeCall,
        host: ExecutionHost,
        attempt: int,
    ) -> StepExecutionResult:
        cancel_event = threading.Event()
        deadline_mono = (
            None if call.timeout_s is None else time.monotonic() + call.timeout_s
        )

        def _remaining_timeout() -> float | None:
            if deadline_mono is None:
                return None
            return max(0.0, deadline_mono - time.monotonic())

        holder: list[StepExecutionResult] = []
        try:
            with anyio.move_on_after(call.timeout_s) as scope:
                node_ctx = NodeContext(
                    path=call.step_path,
                    attempt=attempt,
                    remaining_timeout_fn=_remaining_timeout,
                    is_cancelled_fn=lambda: (
                        cancel_event.is_set() or scope.cancel_called
                    ),
                )
                flow_ctx = FlowContext(
                    run_id=call.run_id,
                    name=call.flow_name,
                    node=node_ctx,
                    metadata=call.metadata,
                    resources=host.worker_env.resources,
                )
                if call.spec.is_async:
                    holder.append(
                        await run_step_fn(
                            call.spec,
                            call.args,
                            call.kwargs,
                            flow_ctx,
                            validate=call.validate,
                            headers=call.headers,
                            worker_env=host.worker_env,
                        )
                    )
                else:
                    bound_sync = functools.partial(
                        run_step_fn_sync,
                        call.spec,
                        call.args,
                        call.kwargs,
                        flow_ctx,
                        validate=call.validate,
                        headers=call.headers,
                        worker_env=host.worker_env,
                    )
                    holder.append(
                        await anyio.to_thread.run_sync(
                            bound_sync,
                            abandon_on_cancel=True,
                        )
                    )
        except BaseException:
            cancel_event.set()
            raise

        if scope.cancelled_caught:
            cancel_event.set()
            raise NodeTimeoutError(
                f"Node {call.spec.id!r} at {call.step_path!r} timed out "
                f"after {call.timeout_s}s on attempt {attempt}"
            )
        return holder[0]

    async def _run_attempt_with_semaphore(
        self,
        call: NodeCall,
        host: ExecutionHost,
        attempt: int,
    ) -> StepExecutionResult:
        if self._leaf_semaphore is None:
            return await self._execute_attempt(call, host, attempt)
        async with self._leaf_semaphore:
            return await self._execute_attempt(call, host, attempt)

    def _next_retry_delay(
        self,
        call: NodeCall,
        policy: RetryPolicy,
        attempt: int,
        retry_start: float,
        exc: Exception,
    ) -> float:
        """Compute next backoff delay or raise when retries/budget are exhausted."""
        if attempt >= policy.max_attempts:
            if policy.max_attempts == 1:
                raise exc
            raise RetryExhaustedError(
                f"Node {call.spec.id!r} exhausted {policy.max_attempts} attempts: {exc}"
            ) from exc

        delay_s = _compute_backoff_delay(policy, attempt)
        if policy.max_duration is not None:
            elapsed = time.monotonic() - retry_start
            if elapsed + delay_s >= policy.max_duration:
                raise RetryExhaustedError(
                    f"Node {call.spec.id!r} exceeded retry max_duration "
                    f"({policy.max_duration}s) after attempt {attempt}: {exc}"
                ) from exc
        return delay_s

    async def run_node(
        self,
        call: NodeCall,
        host: ExecutionHost,
    ) -> NodeOutcome:
        """Execute ``call`` with per-attempt timeout and built-in retry backoff."""
        policy = call.retry
        retry_start = time.monotonic()
        attempt = 1

        while True:
            await host.emit_started(attempt)
            try:
                step_res = await self._run_attempt_with_semaphore(call, host, attempt)
                return NodeOutcome(
                    value=step_res.value,
                    is_subflow=step_res.is_subflow,
                    attempt=attempt,
                    cached=False,
                )
            except Exception as exc:
                if policy is None or not _is_retryable(exc, policy):
                    raise
                delay_s = self._next_retry_delay(
                    call,
                    policy,
                    attempt,
                    retry_start,
                    exc,
                )
                await host.emit_retrying(
                    attempt,
                    ErrorRecord.from_exception(exc),
                    delay_s,
                )
                if delay_s > 0.0:
                    await anyio.sleep(delay_s)
                attempt += 1

    async def run_parallel(
        self,
        branches: Sequence[Callable[[], Awaitable[_T]]],
        *,
        concurrency: int | None = None,
    ) -> list[_T]:
        """Run ``branches`` concurrently using an ``O(concurrency)`` worker pool."""
        limit = self._default_concurrency if concurrency is None else concurrency
        _validate_positive_limit("concurrency", limit)

        total = len(branches)
        if total == 0:
            return []
        if total == 1:
            return [await branches[0]()]

        results: list[Any] = [None] * total
        worker_count = total if limit is None else min(limit, total)
        next_index = 0

        async def _worker() -> None:
            nonlocal next_index
            while next_index < total:
                idx = next_index
                next_index += 1
                results[idx] = await branches[idx]()

        try:
            async with anyio.create_task_group() as tg:
                for _ in range(worker_count):
                    tg.start_soon(_worker)
        except BaseException as exc:
            unwrapped = _unwrap_task_group_error(exc)
            if unwrapped is exc:
                raise
            raise unwrapped from unwrapped.__cause__

        return cast(list[_T], results)

    async def resolve(self, value: Any) -> Any:
        """Return ``value`` directly (local backend holds materialized values)."""
        return value

    async def wait_signal(self, req: SignalRequest) -> SignalResult:
        """Return :class:`SignalPaused` when ``UNSET``, else validate the signal."""
        if req.signal is UNSET:
            now_ns = self.now_ns()
            deadline_ns = req.deadline_ns
            if deadline_ns is None and req.timeout_s is not None:
                deadline_ns = now_ns + int(req.timeout_s * 1_000_000_000)
            token = PauseToken(
                step_path=req.step_path,
                key=req.key,
                schema_name=_schema_display_name(req.schema),
                created_at_ns=now_ns,
                deadline_ns=deadline_ns,
            )
            return SignalPaused(token=token)

        if req.schema is not None:
            validated = validate_value(
                req.signal,
                req.schema,
                is_output=False,
                context=f"wait[{req.key}]",
            )
            return SignalValue(value=validated)
        return SignalValue(value=req.signal)

    async def shield(self, fn: Callable[[], Awaitable[_T]]) -> _T:
        """Execute ``fn`` shielded from outer cancellation scopes."""
        holder: list[_T] = []
        with anyio.CancelScope(shield=True):
            holder.append(await fn())
        return holder[0]

    def now_ns(self) -> int:
        """Return current timestamp in nanoseconds."""
        return self._clock_ns()

    def new_run_id(self) -> str:
        """Return a fresh unique run identifier."""
        return self._id_factory()

    def is_replaying(self) -> bool:
        """Return ``False`` (local backend executes live, not event-sourced)."""
        return False
