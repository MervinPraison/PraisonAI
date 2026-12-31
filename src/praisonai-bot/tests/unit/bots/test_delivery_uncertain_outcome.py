"""Outbound delivery must distinguish never-sent, failed, and uncertain sends (#8951)."""

from __future__ import annotations

import asyncio
import socket
from types import SimpleNamespace

import pytest

from praisonai_bot.bots import _delivery
from praisonai_bot.bots._delivery import (
    DurableDelivery,
    PERMANENT_ERROR_PREFIX,
    UNCERTAIN_ERROR_PREFIX,
    deliver_with_retry,
)
from praisonai_bot.bots._outbox import OutboundQueue
from praisonai_bot.bots._resilience import (
    BackoffPolicy,
    DeliveryOutcome,
    classify_send_outcome,
)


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
        (BrokenPipeError("broken pipe"), "slack", DeliveryOutcome.UNCERTAIN),
        (_HttpError(408, "Request Timeout"), "telegram", DeliveryOutcome.UNCERTAIN),
        (_HttpError(500, "Internal Server Error"), "telegram", DeliveryOutcome.UNCERTAIN),
        (_HttpError(502, "Bad Gateway"), "telegram", DeliveryOutcome.UNCERTAIN),
        (_HttpError(503, "Service Unavailable"), "discord", DeliveryOutcome.UNCERTAIN),
        (
            _HttpError(503, "Service temporarily unavailable"),
            "discord",
            DeliveryOutcome.UNCERTAIN,
        ),
        (_HttpError(504, "Gateway Timeout"), "slack", DeliveryOutcome.UNCERTAIN),
        (
            Exception("Service temporarily unavailable"),
            "slack",
            DeliveryOutcome.UNCERTAIN,
        ),
        (_HttpError(429, "Too Many Requests"), "discord", DeliveryOutcome.NEVER_SENT),
        (
            ConnectionRefusedError("connection refused"),
            "slack",
            DeliveryOutcome.NEVER_SENT,
        ),
        (ConnectionRefusedError(""), "telegram", DeliveryOutcome.NEVER_SENT),
        (socket.gaierror(-2, ""), "telegram", DeliveryOutcome.NEVER_SENT),
        (OSError("dns resolution failed"), "telegram", DeliveryOutcome.NEVER_SENT),
        (
            ConnectionError("temporarily unavailable"),
            "telegram",
            DeliveryOutcome.NEVER_SENT,
        ),
        (
            ConnectionError("temporarily unavailable; retry_after: 400"),
            "telegram",
            DeliveryOutcome.NEVER_SENT,
        ),
        (_HttpError(400, "Bad Request"), "telegram", DeliveryOutcome.FAILED),
        (_HttpError(401, "Unauthorized"), "slack", DeliveryOutcome.FAILED),
        (
            _HttpError(403, "Forbidden: bot was blocked"),
            "telegram",
            DeliveryOutcome.FAILED,
        ),
        (_HttpError(404, "chat not found"), "telegram", DeliveryOutcome.FAILED),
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
        _HttpError(503, "Service temporarily unavailable"),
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
@pytest.mark.parametrize(
    "error",
    [
        _HttpError(429, "Too Many Requests"),
        ConnectionRefusedError(""),
        socket.gaierror(-2, ""),
    ],
)
async def test_never_sent_error_is_retried(monkeypatch, error):
    async def fake_sleep_with_abort(seconds, abort_signal=None):
        return True

    monkeypatch.setattr(_delivery, "sleep_with_abort", fake_sleep_with_abort)
    adapter = _Adapter(error)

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
    assert err is not None and err.startswith(PERMANENT_ERROR_PREFIX)
    assert adapter.calls == 1
    assert slept == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("gateway timeout"),
        _HttpError(502, "Bad Gateway"),
        _HttpError(503, "Service temporarily unavailable"),
    ],
)
async def test_durable_send_does_not_requeue_or_resend_uncertain_delivery(tmp_path, error):
    """DurableDelivery.send() must mark uncertain sends terminal without blind retry."""
    outbox = OutboundQueue(
        tmp_path / "outbox.sqlite",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
    )
    adapter = _Adapter(error)
    delivery = DurableDelivery(
        outbox,
        adapter,
        platform="telegram",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
        max_attempts=3,
    )

    ok = await delivery.send("chanX", "hello", idempotency_key="uncertain-send-1")

    assert ok is False
    assert adapter.calls == 1
    assert outbox.status_for("uncertain-send-1") == "permanent_failure"
    assert outbox.pending_count() == 0
    entries = outbox.list()
    assert len(entries) == 1
    assert entries[0].error is not None
    assert entries[0].error.startswith(UNCERTAIN_ERROR_PREFIX)

    # A subsequent drain_pending() must NOT re-send the uncertain entry.
    assert await delivery.drain_pending() == (0, 0)
    assert adapter.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("gateway timeout"),
        _HttpError(502, "Bad Gateway"),
        _HttpError(502, "Bad Gateway; retry_after: 1"),
        _HttpError(503, "Service temporarily unavailable"),
    ],
)
async def test_durable_drain_pending_does_not_resend_uncertain_delivery(tmp_path, error):
    """DurableDelivery.drain_pending() must not re-queue or re-send uncertain outcomes."""
    outbox = OutboundQueue(
        tmp_path / "outbox.sqlite",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
    )
    await outbox.enqueue(
        "uncertain-drain-1",
        "telegram:chanX",
        {"content": "hello", "kwargs": {}, "idempotency_key": "uncertain-drain-1"},
    )
    adapter = _Adapter(error)
    delivery = DurableDelivery(
        outbox,
        adapter,
        platform="telegram",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
        max_attempts=3,
    )

    assert await delivery.drain_pending() == (0, 1)
    assert adapter.calls == 1
    assert outbox.status_for("uncertain-drain-1") == "permanent_failure"
    assert outbox.pending_count() == 0
    entries = outbox.list()
    assert len(entries) == 1
    assert entries[0].error is not None
    assert entries[0].error.startswith(UNCERTAIN_ERROR_PREFIX)

    # A second drain_pending() must NOT re-send the uncertain entry.
    assert await delivery.drain_pending() == (0, 0)
    assert adapter.calls == 1


@pytest.mark.asyncio
async def test_durable_never_sent_remains_retryable_in_drain(tmp_path):
    """A confirmed never-sent error (e.g. 429) still retries cleanly via drain_pending()."""
    outbox = OutboundQueue(
        tmp_path / "outbox.sqlite",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
    )
    adapter = _Adapter(_HttpError(429, "Too Many Requests"))
    delivery = DurableDelivery(
        outbox,
        adapter,
        platform="discord",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
        max_attempts=1,
    )

    assert await delivery.send("chanX", "hello", idempotency_key="retryable-429") is False
    assert adapter.calls == 1
    assert outbox.status_for("retryable-429") == "failed"
    assert outbox.pending_count() == 1

    assert await delivery.drain_pending() == (1, 0)
    assert adapter.calls == 2
    assert outbox.status_for("retryable-429") == "sent"


@pytest.fixture
def telegram_client(tmp_path, monkeypatch):
    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots.telegram import TelegramBot

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    config = BotConfig(token="123:synthetic")
    config.outbound_resilience = SimpleNamespace(
        initial_ms=0,
        max_attempts=2,
        dlq_path=str(tmp_path / "telegram-dlq.sqlite"),
    )
    bot = TelegramBot(token=config.token, config=config)
    calls = []

    async def send_message(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise _HttpError(503, "Temporarily unavailable")
        return SimpleNamespace(message_id=42)

    bot._application = SimpleNamespace(bot=SimpleNamespace(send_message=send_message))
    return bot, calls


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["send", "drain", "gateway"])
async def test_managed_outbox_stops_inner_telegram_retry(tmp_path, telegram_client, path):
    bot, calls = telegram_client
    outbox = OutboundQueue(tmp_path / "outbox.sqlite", backoff=BackoffPolicy(initial_ms=0))
    delivery = DurableDelivery(outbox, bot, platform="telegram", max_attempts=2)
    key = "uncertain"
    if path == "send":
        assert await delivery.send("42", "hello", idempotency_key=key) is False
    elif path == "drain":
        await outbox.enqueue(key, "telegram:42", {"content": "hello"})
        assert await delivery.drain_pending() == (0, 1)
    else:
        from praisonai_bot.gateway.server import WebSocketGateway

        gateway = WebSocketGateway()
        bot._is_running = True
        gateway._channel_bots["telegram"] = bot
        await outbox.enqueue(key, "telegram:42", {"text": "hello", "idempotency_key": key})
        await gateway._drain_outbox(outbox, gateway.delivery_router, lambda row: True)
        await gateway._drain_outbox(outbox, gateway.delivery_router, lambda row: True)

    assert len(calls) == 1
    assert outbox.status_for(key) == "permanent_failure"
    assert outbox.list()[0].error.startswith(UNCERTAIN_ERROR_PREFIX)
    assert await delivery.drain_pending() == (0, 0)
    assert bot._outbound_dlq.size() == 0


@pytest.mark.asyncio
async def test_standalone_telegram_keeps_adapter_retry_and_dlq(telegram_client):
    bot, calls = telegram_client

    sent = await bot.send_message("42", "hello")
    assert sent.message_id == "42"
    assert len(calls) == 2
    assert bot._outbound_dlq.size() == 0

    async def unavailable(**kwargs):
        raise TimeoutError("read timed out")

    bot._application.bot.send_message = unavailable
    with pytest.raises(TimeoutError):
        await bot.send_message("42", "held for standalone recovery")

    assert [row.reply_text for row in bot._outbound_dlq.list()] == [
        "held for standalone recovery",
    ]
