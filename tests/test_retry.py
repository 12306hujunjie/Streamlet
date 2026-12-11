"""Unit and integration tests for RetryConfig and node retry semantics."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from streamlet import (
    NodeRetryExhaustedException,
    RetryConfig,
    UserBusinessException,
    ValidationInputException,
    ValidationOutputException,
    node,
)


def test_retry_config_defaults_and_immutability() -> None:
    cfg = RetryConfig()
    assert cfg.retry_count == 3
    assert cfg.retry_delay == 1.0
    assert cfg.exception_types == (Exception,)
    assert cfg.backoff_factor == 1.0
    assert cfg.max_delay == 60.0

    with pytest.raises(FrozenInstanceError):
        cfg.retry_count = 5  # type: ignore[misc]


@pytest.mark.parametrize("bad_count", [0, -1, -10])
def test_retry_config_rejects_non_positive_retry_count(bad_count: int) -> None:
    with pytest.raises(ValueError, match="retry_count must be >= 1"):
        RetryConfig(retry_count=bad_count)


@pytest.mark.parametrize("bad_count", [True, False, 1.5, "3"])
def test_retry_config_rejects_non_int_retry_count(bad_count: Any) -> None:
    with pytest.raises(TypeError, match="retry_count must be an int"):
        RetryConfig(retry_count=bad_count)


@pytest.mark.parametrize("field_name", ["retry_delay", "backoff_factor", "max_delay"])
def test_retry_config_rejects_invalid_numeric_fields(field_name: str) -> None:
    with pytest.raises(ValueError, match=f"{field_name} must be >= 0"):
        RetryConfig(**{field_name: -0.1})

    with pytest.raises(TypeError, match=f"{field_name} must be a number"):
        RetryConfig(**{field_name: True})

    with pytest.raises(TypeError, match=f"{field_name} must be a number"):
        RetryConfig(**{field_name: "1.0"})


def test_retry_config_rejects_invalid_exception_types() -> None:
    with pytest.raises(TypeError, match="must be a tuple"):
        RetryConfig(exception_types=[ValueError])  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Exception subclasses"):
        RetryConfig(exception_types=(BaseException,))  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Exception subclasses"):
        RetryConfig(exception_types=("ValueError",))  # type: ignore[arg-type]


def test_retry_config_get_delay_and_backoff_cap() -> None:
    cfg = RetryConfig(
        retry_count=4,
        retry_delay=0.5,
        backoff_factor=2.0,
        max_delay=1.5,
    )
    assert cfg.get_delay(0) == 0.5
    assert cfg.get_delay(1) == 1.0
    assert cfg.get_delay(2) == 1.5
    assert cfg.get_delay(3) == 1.5

    zero_cfg = RetryConfig(retry_count=2, retry_delay=0.0)
    assert zero_cfg.get_delay(0) == 0.0


def test_retry_config_should_retry_respects_retryable_flag() -> None:
    cfg = RetryConfig(retry_count=2, exception_types=(ValueError,))

    assert cfg.should_retry(ValueError("match")) is True
    assert cfg.should_retry(RuntimeError("not in exception_types")) is False

    # UserBusinessException defaults to retryable=True regardless of exception_types
    assert cfg.should_retry(UserBusinessException("transient")) is True
    assert (
        cfg.should_retry(UserBusinessException("permanent", retryable=False)) is False
    )

    # Framework validation errors set retryable=False
    assert cfg.should_retry(ValidationInputException("bad in")) is False
    assert cfg.should_retry(ValidationOutputException("bad out")) is False


def test_sync_node_retry_succeeds_and_exhausts() -> None:
    attempts = 0

    @node(retry=RetryConfig(retry_count=3, retry_delay=0.0))
    def flaky(x: int) -> int:
        nonlocal attempts
        attempts += 1
        if attempts < 4:
            raise ValueError(f"fail #{attempts}")
        return x * 10

    assert flaky(2) == 20
    assert attempts == 4

    always_calls = 0

    @node(retry=RetryConfig(retry_count=2, retry_delay=0.0))
    def always_fails(x: int) -> int:
        nonlocal always_calls
        always_calls += 1
        raise RuntimeError(f"boom {x}")

    with pytest.raises(NodeRetryExhaustedException) as exc_info:
        always_fails(7)

    assert always_calls == 3
    assert exc_info.value.retry_count == 2
    assert exc_info.value.node_name == "always_fails"
    assert isinstance(exc_info.value.last_exception, RuntimeError)


async def test_async_node_retry_shorthand_and_retryable_gating() -> None:
    calls = 0

    @node(retry=RetryConfig(retry_count=2, retry_delay=0.0))
    async def async_flaky(x: int) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise UserBusinessException("temporary")
        return x + 5

    assert await async_flaky.arun(10) == 15
    assert calls == 2

    non_retry_calls = 0

    @node(retry=RetryConfig(retry_count=3, retry_delay=0.0))
    async def non_retryable() -> int:
        nonlocal non_retry_calls
        non_retry_calls += 1
        raise UserBusinessException("fatal", retryable=False)

    with pytest.raises(UserBusinessException, match="fatal"):
        await non_retryable.arun()
    assert non_retry_calls == 1

    filtered_calls = 0

    @node(
        retry=RetryConfig(
            retry_count=3,
            retry_delay=0.0,
            exception_types=(OSError,),
        )
    )
    async def wrong_exception_type() -> int:
        nonlocal filtered_calls
        filtered_calls += 1
        raise KeyError("not os error")

    with pytest.raises(KeyError):
        await wrong_exception_type.arun()
    assert filtered_calls == 1


async def test_async_retry_exhaustion_and_sync_timeout_retry_branches() -> None:
    calls = 0

    @node(retry=RetryConfig(retry_count=2, retry_delay=0.001))
    async def async_always_fail(x: int) -> int:
        nonlocal calls
        calls += 1
        raise ValueError(f"async fail {x}")

    with pytest.raises(NodeRetryExhaustedException) as exc_info:
        await async_always_fail.arun(1)
    assert calls == 3
    assert exc_info.value.retry_count == 2

    # Sync retry with non-zero delay
    sync_calls = 0

    @node(retry=RetryConfig(retry_count=1, retry_delay=0.001))
    def sync_once_then_ok(x: int) -> int:
        nonlocal sync_calls
        sync_calls += 1
        if sync_calls == 1:
            raise ValueError("retry once")
        return x + 1

    assert sync_once_then_ok(9) == 10
    assert sync_calls == 2

    # Sync node with timeout + retry: non-retryable & sync awaitable fast exit
    @node(retry=RetryConfig(retry_count=2, retry_delay=0.0), timeout=0.5)
    def sync_timeout_non_retryable() -> int:
        raise UserBusinessException("stop", retryable=False)

    with pytest.raises(UserBusinessException, match="stop"):
        await sync_timeout_non_retryable.arun()

    async def _coro() -> int:
        return 1

    @node(retry=RetryConfig(retry_count=2, retry_delay=0.0), timeout=0.5)
    def sync_timeout_awaitable() -> Any:
        return _coro()

    with pytest.raises(TypeError, match="returned an awaitable"):
        await sync_timeout_awaitable.arun()
