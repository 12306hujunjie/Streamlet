"""Shared test fixtures and lightweight helpers for Streamlet v3."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import BaseModel

from streamlet.ext.pydantic import clear_adapter_cache
from streamlet.spi import Event, NodeCall


class ItemModel(BaseModel):
    id: str
    value: int


class ScoreModel(BaseModel):
    score: int


@dataclass
class RecordingObserver:
    events: list[Event] = field(default_factory=list)

    def __call__(self, event: Event) -> None:
        self.events.append(event)


class TaggedFuncExecutor:
    """Minimal tag-routed Executor for testing routing and call inspection."""

    def __init__(
        self,
        tags: set[str] | frozenset[str],
        *,
        label: str = "exec",
        on_call: Callable[[NodeCall], None] | None = None,
    ) -> None:
        self._tags = frozenset(tags)
        self.label = label
        self.calls: list[NodeCall] = []
        self._on_call = on_call

    @property
    def tags(self) -> frozenset[str]:
        return self._tags

    async def execute(self, call: NodeCall) -> Any:
        self.calls.append(call)
        if self._on_call is not None:
            self._on_call(call)
        return call.spec.fn(*call.args, **call.kwargs)


@pytest.fixture(autouse=True)
def _reset_pydantic_cache() -> None:
    clear_adapter_cache()


@pytest.fixture
def recorder() -> RecordingObserver:
    return RecordingObserver()
