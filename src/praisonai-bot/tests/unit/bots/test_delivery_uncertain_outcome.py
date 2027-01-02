"""Outbound delivery must distinguish never-sent, failed, and uncertain sends (#8951)."""

from __future__ import annotations

import asyncio
import socket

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


def _raised_from(error: Exception, cause: Exception) -> Exception:
    error.__cause__ = cause
    return error


@pytest.mark.parametrize(
    ("cause_name", "outcome"),
    [
        ("ConnectTimeout", DeliveryOutcome.NEVER_SENT),
        ("ConnectError", DeliveryOutcome.NEVER_SENT),
        ("PoolTimeout", DeliveryOutcome.NEVER_SENT),
        ("ReadTimeout", DeliveryOutcome.UNCERTAIN),
        ("WriteTimeout", DeliveryOutcome.UNCERTAIN),
    ],
)
def test_a_connection_that_was_never_opened_is_safe_to_retry(cause_name, outcome):
    """python-telegram-bot wraps each of these in the same ``TimedOut`` error."""
    httpx = pytest.importorskip("httpx")
    error = _raised_from(type("TimedOut", (Exception,), {})("Timed out"), getattr(httpx, cause_name)("x"))
    assert classify_send_outcome(error, "telegram") is outcome


def test_an_aiohttp_connection_error_is_safe_to_retry():
    aiohttp = pytest.importorskip("aiohttp")
    if not hasattr(aiohttp, "ConnectionTimeoutError"):
        pytest.skip("this aiohttp has no ConnectionTimeoutError")
    assert classify_send_outcome(aiohttp.ConnectionTimeoutError("x"), "slack") is DeliveryOutcome.NEVER_SENT


@pytest.mark.asyncio
async def test_a_reply_is_sent_again_when_the_connection_could_not_be_opened():
    httpx = pytest.importorskip("httpx")
    adapter = _Adapter(_raised_from(Exception("Timed out"), httpx.ConnectTimeout("x")))
    success, _ = await deliver_with_retry(
        adapter, "chat", "hello", platform="telegram",
        backoff_policy=BackoffPolicy(initial_ms=1, max_ms=1, jitter=0),
    )
    assert success and adapter.calls == 2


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


def test_partial_delivery_marker_classified_as_uncertain():
    """PartialDeliveryError and _partial_delivery=True must classify as UNCERTAIN
    even when the underlying error would otherwise be NEVER_SENT (e.g. 429) or FAILED."""
    from praisonai_bot.bots._resilience import PartialDeliveryError

    assert classify_send_outcome(PartialDeliveryError("chunk 2 failed"), "whatsapp") is DeliveryOutcome.UNCERTAIN

    rate_limited = _HttpError(429, "Too Many Requests")
    rate_limited._partial_delivery = True
    assert classify_send_outcome(rate_limited, "discord") is DeliveryOutcome.UNCERTAIN

    conn_refused = ConnectionRefusedError("connection refused")
    conn_refused._partial_delivery = True
    assert classify_send_outcome(conn_refused, "whatsapp") is DeliveryOutcome.UNCERTAIN


@pytest.mark.asyncio
async def test_durable_delivery_never_replays_after_partial_delivery_failure(tmp_path):
    """When a multi-chunk send fails on a later chunk (even with 429), DurableDelivery
    must treat it as UNCERTAIN so chunk 0 is never replayed."""
    from praisonai_bot.bots._resilience import PartialDeliveryError

    outbox = OutboundQueue(
        tmp_path / "outbox.sqlite",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
    )

    err = _HttpError(429, "Too Many Requests")
    err._partial_delivery = True
    adapter = _Adapter(err)
    delivery = DurableDelivery(
        outbox,
        adapter,
        platform="whatsapp",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
        max_attempts=3,
    )

    ok = await delivery.send("15550100", "abcdefg", idempotency_key="partial-1")

    assert ok is False
    assert adapter.calls == 1
    assert outbox.status_for("partial-1") == "permanent_failure"
    assert outbox.pending_count() == 0
    assert await delivery.drain_pending() == (0, 0)
    assert adapter.calls == 1

    # Also verify PartialDeliveryError directly
    adapter2 = _Adapter(PartialDeliveryError("second part failed"))
    delivery2 = DurableDelivery(
        outbox,
        adapter2,
        platform="whatsapp",
        backoff=BackoffPolicy(initial_ms=0, jitter=0.0),
        max_attempts=3,
    )
    assert await delivery2.send("15550100", "abcdefg", idempotency_key="partial-2") is False
    assert adapter2.calls == 1
    assert outbox.status_for("partial-2") == "permanent_failure"


@pytest.mark.asyncio
async def test_unified_delivery_streamed_chunk_fallback_parks_trailing_chunks(tmp_path):
    """When UnifiedDelivery._send_streamed falls back to chunks and chunk 1 fails,
    trailing chunks[2:] must be parked in bot._outbound_dlq and the raised error
    must still be marked partial delivery."""
    from types import SimpleNamespace
    from praisonai_bot.bots._delivery import UnifiedDelivery
    from praisonai_bot.bots._dlq import OutboundDLQ

    dlq = OutboundDLQ(path=tmp_path / "unified_stream.sqlite")
    sent_chunks = []

    class _FakeBot:
        platform = "discord"
        _outbound_dlq = dlq

        async def send_message(self, channel_id, content, **kwargs):
            if content == "🤔 Thinking...":
                return SimpleNamespace(message_id="m-0")
            sent_chunks.append(content)
            if len(sent_chunks) == 1:
                raise ConnectionRefusedError("chunk 1 failed")
            return SimpleNamespace(message_id=f"m-{len(sent_chunks)}")

        async def edit_message(self, channel_id, message_id, content):
            return SimpleNamespace(message_id=message_id, content=content)

    bot = _FakeBot()
    delivery = UnifiedDelivery(bot)
    delivery._capabilities = SimpleNamespace(
        max_message_length=10,
        length_unit="chars",
        supports_edit=True,
        supports_typing=False,
        needs_rate_limit=False,
        edit_interval_ms=0,
    )

    # Splits into 4 chunks: ["aaaaaaaa", "bbbbbbbb", "cccccccc", "dddddddd"]
    text = "aaaaaaaa\n\nbbbbbbbb\n\ncccccccc\n\ndddddddd"
    with pytest.raises(ConnectionRefusedError) as exc_info:
        await delivery.send_message("chan-1", text, stream=True, typing=False)

    assert getattr(exc_info.value, "_partial_delivery", False) is True
    assert classify_send_outcome(exc_info.value, "discord") is DeliveryOutcome.UNCERTAIN

    # Chunk 1 failed; trailing chunks 2 and 3 must be parked in DLQ.
    entries = dlq.list()
    assert len(entries) == 1
    assert entries[0].platform == "discord"
    assert entries[0].channel_id == "chan-1"
    assert entries[0].reply_text == "cccccccc\ndddddddd"
    assert "ConnectionRefusedError" in entries[0].error


@pytest.mark.asyncio
async def test_unified_delivery_last_chunk_failure_does_not_park_empty_and_nonstream_parks_tail(
    tmp_path,
):
    """UnifiedDelivery must not park an empty entry when the last chunk fails,
    must park trailing chunks on non-streamed chunked failure, and must never
    mask the original partial-delivery error if DLQ enqueue raises."""
    from types import SimpleNamespace
    from praisonai_bot.bots._delivery import UnifiedDelivery
    from praisonai_bot.bots._dlq import OutboundDLQ

    # 1. Last chunk fails in streamed fallback -> nothing left to park.
    dlq_last = OutboundDLQ(path=tmp_path / "unified_last.sqlite")

    class _LastFailBot:
        platform = "telegram"
        _outbound_dlq = dlq_last

        async def send_message(self, channel_id, content, **kwargs):
            if content == "🤔 Thinking...":
                return SimpleNamespace(message_id="m-0")
            raise ConnectionRefusedError("last chunk failed")

        async def edit_message(self, channel_id, message_id, content):
            return SimpleNamespace(message_id=message_id, content=content)

    d_last = UnifiedDelivery(_LastFailBot())
    d_last._capabilities = SimpleNamespace(
        max_message_length=10,
        length_unit="chars",
        supports_edit=True,
        supports_typing=False,
        needs_rate_limit=False,
        edit_interval_ms=0,
    )
    with pytest.raises(ConnectionRefusedError) as exc_last:
        await d_last.send_message("chan-2", "aaaaaaaa\n\nbbbbbbbb", stream=True, typing=False)
    assert getattr(exc_last.value, "_partial_delivery", False) is True
    assert dlq_last.list() == []

    # 2. Non-streamed 3-chunk send: chunk 0 succeeds, chunk 1 fails -> parks chunk 2.
    dlq_nonstream = OutboundDLQ(path=tmp_path / "unified_nonstream.sqlite")
    calls = []

    class _NonStreamBot:
        platform = "slack"
        _outbound_dlq = dlq_nonstream

        async def send_message(self, channel_id, content, **kwargs):
            calls.append(content)
            if len(calls) == 2:
                raise ConnectionRefusedError("chunk 1 failed")
            return SimpleNamespace(message_id=f"m-{len(calls)}")

    d_nonstream = UnifiedDelivery(_NonStreamBot())
    d_nonstream._capabilities = SimpleNamespace(
        max_message_length=10,
        length_unit="chars",
        supports_edit=False,
        supports_typing=False,
        needs_rate_limit=False,
        edit_interval_ms=0,
    )
    with pytest.raises(ConnectionRefusedError) as exc_ns:
        await d_nonstream.send_message(
            "chan-3", "aaaaaaaa\n\nbbbbbbbb\n\ncccccccc", stream=False, typing=False
        )
    assert getattr(exc_ns.value, "_partial_delivery", False) is True
    ns_entries = dlq_nonstream.list()
    assert len(ns_entries) == 1
    assert ns_entries[0].reply_text == "cccccccc"

    # 3. Best-effort: DLQ enqueue failure never masks the original partial-delivery error.
    class _BrokenDLQ:
        async def enqueue_outbound(self, **kwargs):
            raise OSError("disk full")

    class _BrokenDLQBot:
        platform = "discord"
        _outbound_dlq = _BrokenDLQ()

        async def send_message(self, channel_id, content, **kwargs):
            if content == "🤔 Thinking...":
                return SimpleNamespace(message_id="m-0")
            raise ConnectionRefusedError("chunk 1 failed")

        async def edit_message(self, channel_id, message_id, content):
            return SimpleNamespace(message_id=message_id, content=content)

    d_broken = UnifiedDelivery(_BrokenDLQBot())
    d_broken._capabilities = SimpleNamespace(
        max_message_length=10,
        length_unit="chars",
        supports_edit=True,
        supports_typing=False,
        needs_rate_limit=False,
        edit_interval_ms=0,
    )
    with pytest.raises(ConnectionRefusedError) as exc_broken:
        await d_broken.send_message(
            "chan-4", "aaaaaaaa\n\nbbbbbbbb\n\ncccccccc", stream=True, typing=False
        )
    assert getattr(exc_broken.value, "_partial_delivery", False) is True


@pytest.mark.asyncio
async def test_unified_delivery_redeliver_preserves_failed_chunk_and_null_thread_id(tmp_path):
    """During OutboundDLQ.redeliver(), a mid-sequence failure in UnifiedDelivery must
    preserve the failed chunk alongside trailing chunks in the single claimed row,
    including legacy SQLite rows whose thread_id is NULL."""
    import sqlite3
    from types import SimpleNamespace
    from praisonai_bot.bots._delivery import UnifiedDelivery
    from praisonai_bot.bots._dlq import OutboundDLQ

    db_path = tmp_path / "unified_redeliver.sqlite"
    dlq = OutboundDLQ(path=db_path)
    await dlq.enqueue_outbound(
        platform="discord",
        channel_id="chan-5",
        reply_text="aaaaaaaa\n\nbbbbbbbb\n\ncccccccc",
        error="initial failure",
    )
    # Simulate legacy row with SQL NULL thread_id
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE outbound_entries SET thread_id = NULL")
        conn.commit()

    attempts = []

    class _RedeliverBot:
        platform = "discord"
        _outbound_dlq = dlq

        async def send_message(self, channel_id, content, **kwargs):
            attempts.append(content)
            if len(attempts) == 2:
                raise ConnectionRefusedError("chunk 1 failed during redelivery")
            return SimpleNamespace(message_id=f"m-{len(attempts)}")

    delivery = UnifiedDelivery(_RedeliverBot())
    delivery._capabilities = SimpleNamespace(
        max_message_length=10,
        length_unit="chars",
        supports_edit=False,
        supports_typing=False,
        needs_rate_limit=False,
        edit_interval_ms=0,
    )

    async def _send(entry):
        await delivery.send_message(
            entry.channel_id, entry.reply_text, stream=False, typing=False
        )

    delivered = await dlq.redeliver(_send)
    assert delivered == 0
    rows = dlq.list()
    assert len(rows) == 1
    assert rows[0].reply_text == "bbbbbbbb\ncccccccc"


@pytest.mark.asyncio
async def test_unified_delivery_chunk0_failure_restores_all_chunks_only_on_redelivery(tmp_path):
    """During OutboundDLQ.redeliver(), if chunk 0 calls begin_outbound (overwriting
    the single claimed row with chunks[0]) and then raises, UnifiedDelivery must
    restore ALL chunks without marking partial delivery. Outside redelivery, a
    chunk-0 failure must neither park trailing chunks nor set _partial_delivery."""
    from types import SimpleNamespace
    from praisonai_bot.bots._delivery import UnifiedDelivery
    from praisonai_bot.bots._dlq import OutboundDLQ

    # 1. Active redelivery: chunk 0 calls begin_outbound and fails -> all chunks preserved.
    dlq = OutboundDLQ(path=tmp_path / "unified_redeliver_chunk0.sqlite")
    await dlq.enqueue_outbound(
        platform="discord",
        channel_id="chan-6",
        reply_text="aaaaaaaa\n\nbbbbbbbb\n\ncccccccc",
        reply_to="orig-msg-1",
        error="initial failure",
    )

    class _NestedBeginFailBot:
        platform = "discord"
        _outbound_dlq = dlq

        async def send_message(self, channel_id, content, **kwargs):
            await dlq.begin_outbound(
                platform="discord",
                channel_id=channel_id,
                reply_text=content,
                reply_to=kwargs.get("reply_to", ""),
            )
            raise ConnectionRefusedError("chunk 0 failed during redelivery")

    delivery = UnifiedDelivery(_NestedBeginFailBot())
    delivery._capabilities = SimpleNamespace(
        max_message_length=10,
        length_unit="chars",
        supports_edit=False,
        supports_typing=False,
        needs_rate_limit=False,
        edit_interval_ms=0,
    )

    captured_exc = None

    async def _send(entry):
        nonlocal captured_exc
        try:
            await delivery.send_message(
                entry.channel_id,
                entry.reply_text,
                stream=False,
                typing=False,
                reply_to=entry.reply_to,
            )
        except Exception as exc:
            captured_exc = exc
            raise

    delivered = await dlq.redeliver(_send)
    assert delivered == 0
    assert captured_exc is not None
    assert getattr(captured_exc, "_partial_delivery", False) is False
    rows = dlq.list()
    assert len(rows) == 1
    assert rows[0].reply_text == "aaaaaaaa\n\nbbbbbbbb\n\ncccccccc"
    assert rows[0].reply_to == "orig-msg-1"
    assert rows[0].attempts == 1

    # 2. Normal (non-redelivery) chunk-0 failure: must NOT park trailing chunks or set _partial_delivery.
    dlq_normal = OutboundDLQ(path=tmp_path / "unified_normal_chunk0.sqlite")

    class _NormalChunk0FailBot:
        platform = "discord"
        _outbound_dlq = dlq_normal

        async def send_message(self, channel_id, content, **kwargs):
            raise ConnectionRefusedError("chunk 0 failed")

    d_normal = UnifiedDelivery(_NormalChunk0FailBot())
    d_normal._capabilities = SimpleNamespace(
        max_message_length=10,
        length_unit="chars",
        supports_edit=False,
        supports_typing=False,
        needs_rate_limit=False,
        edit_interval_ms=0,
    )

    with pytest.raises(ConnectionRefusedError) as exc_info:
        await d_normal.send_message(
            "chan-6", "aaaaaaaa\n\nbbbbbbbb\n\ncccccccc", stream=False, typing=False
        )
    assert getattr(exc_info.value, "_partial_delivery", False) is False
    assert classify_send_outcome(exc_info.value, "discord") is DeliveryOutcome.NEVER_SENT
    assert dlq_normal.list() == []

    # 3. Inner partial delivery on chunk 0 during redelivery must preserve the
    #    already-advanced inner remainder + outer trailing chunks without restoring reply_to.
    dlq_inner_rd = OutboundDLQ(path=tmp_path / "unified_inner_partial_rd.sqlite")
    await dlq_inner_rd.enqueue_outbound(
        platform="discord",
        channel_id="chan-7",
        reply_text="aaaa bbbb\n\ncccccccc\n\ndddddddd",
        reply_to="orig-msg-2",
        error="initial failure",
    )

    class _InnerPartialRedeliverBot:
        platform = "discord"
        _outbound_dlq = dlq_inner_rd

        async def send_message(self, channel_id, content, **kwargs):
            # Simulate inner adapter sending "aaaa" and advancing claimed row to "bbbb"
            await dlq_inner_rd.begin_outbound(
                platform="discord",
                channel_id=channel_id,
                reply_text="bbbb",
                reply_to="",
            )
            err = ConnectionRefusedError("inner sub-chunk 1 failed")
            err._partial_delivery = True
            raise err

    d_inner_rd = UnifiedDelivery(_InnerPartialRedeliverBot())
    d_inner_rd._capabilities = SimpleNamespace(
        max_message_length=10,
        length_unit="chars",
        supports_edit=False,
        supports_typing=False,
        needs_rate_limit=False,
        edit_interval_ms=0,
    )

    async def _send_inner(entry):
        await d_inner_rd.send_message(
            entry.channel_id,
            entry.reply_text,
            stream=False,
            typing=False,
            reply_to=entry.reply_to,
        )

    assert await dlq_inner_rd.redeliver(_send_inner) == 0
    rows_inner_rd = dlq_inner_rd.list()
    assert len(rows_inner_rd) == 1
    assert rows_inner_rd[0].reply_text == "bbbb\ncccccccc\ndddddddd"
    assert rows_inner_rd[0].reply_to == ""

    # 4. Inner partial delivery on chunk 0 outside redelivery must park outer trailing chunks.
    dlq_inner_norm = OutboundDLQ(path=tmp_path / "unified_inner_partial_norm.sqlite")

    class _InnerPartialNormalBot:
        platform = "discord"
        _outbound_dlq = dlq_inner_norm

        async def send_message(self, channel_id, content, **kwargs):
            err = ConnectionRefusedError("inner sub-chunk 1 failed")
            err._partial_delivery = True
            raise err

    d_inner_norm = UnifiedDelivery(_InnerPartialNormalBot())
    d_inner_norm._capabilities = SimpleNamespace(
        max_message_length=10,
        length_unit="chars",
        supports_edit=False,
        supports_typing=False,
        needs_rate_limit=False,
        edit_interval_ms=0,
    )
    with pytest.raises(ConnectionRefusedError) as exc_inner_norm:
        await d_inner_norm.send_message(
            "chan-8", "aaaa bbbb\n\ncccccccc\n\ndddddddd", stream=False, typing=False
        )
    assert getattr(exc_inner_norm.value, "_partial_delivery", False) is True
    rows_inner_norm = dlq_inner_norm.list()
    assert len(rows_inner_norm) == 1
    assert rows_inner_norm[0].reply_text == "cccccccc\ndddddddd"



