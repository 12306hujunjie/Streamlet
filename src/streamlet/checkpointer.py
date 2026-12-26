"""In-memory concrete :class:`~streamlet.spi.Checkpointer` implementation.

This L2 adapter depends strictly on the Python standard library and
:mod:`streamlet.spi`. All persisted records and nested payload envelopes are
deep-copied on both write and read to prevent caller-side mutation from
corrupting stored checkpoint state.
"""

from __future__ import annotations

import copy
from dataclasses import replace

from streamlet.spi import (
    ErrorRecord,
    FlowStatus,
    PauseToken,
    RunAlreadyExistsError,
    RunRecord,
    StepRecord,
)

__all__ = ["InMemoryCheckpointer"]


def _clone_run(record: RunRecord) -> RunRecord:
    """Return a deep-copied :class:`RunRecord` isolating mutable containers."""
    return replace(
        record,
        entry_args=copy.deepcopy(tuple(record.entry_args)),
        entry_kwargs=copy.deepcopy(dict(record.entry_kwargs)),
        metadata=copy.deepcopy(dict(record.metadata)),
        pending_tokens=tuple(record.pending_tokens),
    )


def _clone_step(record: StepRecord) -> StepRecord:
    """Return a deep-copied :class:`StepRecord` isolating mutable payload envelopes."""
    return replace(
        record,
        payload=copy.deepcopy(record.payload),
        subflow=copy.deepcopy(record.subflow),
    )


class InMemoryCheckpointer:
    """Pure-stdlib in-memory :class:`~streamlet.spi.Checkpointer` with copy isolation.

    Suitable for unit tests, local single-process HITL pause/resume flows, and
    reference semantics verification.
    """

    def __init__(self) -> None:
        self._runs: dict[str, RunRecord] = {}
        self._steps: dict[str, dict[str, StepRecord]] = {}

    async def save_run(self, record: RunRecord) -> None:
        """Persist a new :class:`RunRecord`.

        Args:
            record: Initial run record to store.

        Raises:
            RunAlreadyExistsError: If a run with ``record.run_id`` already exists.
        """
        if record.run_id in self._runs:
            raise RunAlreadyExistsError(f"Run {record.run_id!r} already exists")
        self._runs[record.run_id] = _clone_run(record)
        self._steps[record.run_id] = {}

    async def load_run(self, run_id: str) -> RunRecord | None:
        """Load an isolated copy of the stored :class:`RunRecord`, or ``None``."""
        record = self._runs.get(run_id)
        if record is None:
            return None
        return _clone_run(record)

    async def update_run_status(
        self,
        run_id: str,
        status: FlowStatus,
        *,
        pending_tokens: tuple[PauseToken, ...] = (),
        error: ErrorRecord | None = None,
    ) -> None:
        """Update the lifecycle status, pending pause tokens, and terminal error.

        Args:
            run_id: Identifier of an existing run.
            status: New :class:`FlowStatus`.
            pending_tokens: Active pause tokens (empty when not paused).
            error: Terminal :class:`ErrorRecord`, if any.

        Raises:
            KeyError: If ``run_id`` has not been saved via :meth:`save_run`.
        """
        existing = self._runs.get(run_id)
        if existing is None:
            raise KeyError(f"Unknown run_id: {run_id!r}")
        self._runs[run_id] = replace(
            existing,
            status=status,
            pending_tokens=tuple(pending_tokens),
            error=error,
        )

    async def save_step(self, record: StepRecord) -> None:
        """Persist or overwrite an isolated copy of a :class:`StepRecord`."""
        run_steps = self._steps.setdefault(record.run_id, {})
        run_steps[record.step_path] = _clone_step(record)

    async def load_steps(self, run_id: str) -> dict[str, StepRecord]:
        """Return a fresh mapping of ``step_path`` to isolated :class:`StepRecord`."""
        steps = self._steps.get(run_id)
        if not steps:
            return {}
        return {path: _clone_step(record) for path, record in steps.items()}
