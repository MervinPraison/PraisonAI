"""Outbound delivery must distinguish never-sent, failed, and uncertain sends (#8951)."""

from __future__ import annotations

import asyncio

import pytest

from praisonai_bot.bots import _delivery
from praisonai_bot.bots._delivery import UNCERTAIN_ERROR_PREFIX, deliver_with_retry
from praisonai_bot.bots._resilience import DeliveryOutcome, classify_send_outcome


class _HttpError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class _Adapter:
    def __init__(self, *errors: BaseException):
        self.errors = list(errors)
        self.calls = 0

    async def send_message(self, channel_id, content, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return "sent"


@pytest.mark.parametrize(
    ("error", "platform", "outcome"),
    [
        (asyncio.TimeoutError("read timed out"), "telegram", DeliveryOutcome.UNCERTAIN),
        (TimeoutError("gateway timeout"), "discord", DeliveryOutcome.UNCERTAIN),
        (
            ConnectionResetError("connection reset by peer"),
            "slack",
            DeliveryOutcome.UNCERTAIN,
        ),
        (_HttpError(502, "Bad Gateway"), "telegram", DeliveryOutcome.UNCERTAIN),
        (_HttpError(503, "Service Unavailable"), "discord", DeliveryOutcome.UNCERTAIN),
        (_HttpError(504, "Gateway Timeout"), "slack", DeliveryOutcome.UNCERTAIN),
        (_HttpError(429, "Too Many Requests"), "discord", DeliveryOutcome.NEVER_SENT),
        (
            ConnectionRefusedError("connection refused"),
            "slack",
            DeliveryOutcome.NEVER_SENT,
        ),
        (OSError("dns resolution failed"), "telegram", DeliveryOutcome.NEVER_SENT),
        (_HttpError(400, "Bad Request"), "telegram", DeliveryOutcome.FAILED),
        (
            _HttpError(403, "Forbidden: bot was blocked"),
            "telegram",
            DeliveryOutcome.FAILED,
        ),
    ],
)
def test_classify_send_outcome(error, platform, outcome):
    assert classify_send_outcome(error, platform) is outcome


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("gateway timeout"),
        _HttpError(502, "Bad Gateway"),
        _HttpError(503, "Service Unavailable"),
    ],
)
async def test_uncertain_send_is_not_retried(monkeypatch, error):
    slept = []

    async def fake_sleep_with_abort(seconds, abort_signal=None):
        slept.append(seconds)
        return True

    monkeypatch.setattr(_delivery, "sleep_with_abort", fake_sleep_with_abort)
    adapter = _Adapter(error)

    success, err = await deliver_with_retry(adapter, "chanX", "hi", max_attempts=3)

    assert success is False
    assert err is not None and err.startswith(UNCERTAIN_ERROR_PREFIX)
    assert adapter.calls == 1
    assert slept == []


@pytest.mark.asyncio
async def test_never_sent_error_is_retried(monkeypatch):
    async def fake_sleep_with_abort(seconds, abort_signal=None):
        return True

    monkeypatch.setattr(_delivery, "sleep_with_abort", fake_sleep_with_abort)
    adapter = _Adapter(_HttpError(429, "Too Many Requests"))

    success, err = await deliver_with_retry(adapter, "chanX", "hi", max_attempts=3)

    assert (success, err) == (True, None)
    assert adapter.calls == 2


@pytest.mark.asyncio
async def test_failed_send_is_not_retried(monkeypatch):
    slept = []

    async def fake_sleep_with_abort(seconds, abort_signal=None):
        slept.append(seconds)
        return True

    monkeypatch.setattr(_delivery, "sleep_with_abort", fake_sleep_with_abort)
    adapter = _Adapter(_HttpError(400, "Bad Request"))

    success, err = await deliver_with_retry(adapter, "chanX", "hi", max_attempts=3)

    assert success is False
    assert err is not None and err.startswith(_delivery.PERMANENT_ERROR_PREFIX)
    assert adapter.calls == 1
    assert slept == []
