"""Shared pytest fixtures and reusable v2 test nodes/types."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from streamlet import node


class Order(BaseModel):
    order_id: str
    amount: float
    tier: str = "standard"


class Audit(BaseModel):
    passed: bool
    note: str = ""


@dataclass
class Invoice:
    order_id: str
    total: float


@node
def double(x: int) -> int:
    return x * 2


@node
def add_ten(x: int) -> int:
    return x + 10


@node
def to_string(x: int) -> str:
    return f"result:{x}"


@node
async def async_double(x: int) -> int:
    return x * 2


@node
async def async_add_ten(x: int) -> int:
    return x + 10
