"""Shared test fixtures and lightweight helpers for Streamlet v3."""

from __future__ import annotations

import builtins
import importlib
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel

from streamlet.plugins import NodeCall
from streamlet.plugins.validation import _clear_validation_cache


def _load_exc_group(name: str) -> type[Any]:
    builtin = getattr(builtins, name, None)
    if builtin is not None:
        return builtin
    return getattr(importlib.import_module("exceptiongroup"), name)


BaseExcGroup: type[Any] = _load_exc_group("BaseExceptionGroup")
ExcGroup: type[Any] = _load_exc_group("ExceptionGroup")


class ItemModel(BaseModel):
    id: str
    value: int


class ScoreModel(BaseModel):
    score: int


class TaggedFuncExecutor:
    """Minimal tag-routed NodeExecutor for testing routing and call inspection."""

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
    _clear_validation_cache()
