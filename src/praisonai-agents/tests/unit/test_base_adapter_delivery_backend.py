"""BasePlatformAdapter.deliver() inherits a durable OutboundDeliveryProtocol backend."""

import asyncio

from praisonaiagents.bots import BasePlatformAdapter, PlatformCapabilities, SendResult
from praisonaiagents.gateway.protocols import OutboundDeliveryProtocol


class FakeOutbox:
    """In-memory OutboundDeliveryProtocol with the same semantics as OutboundQueue."""

    def __init__(self, fail_enqueue: bool = False):
        self.rows = {}  # key -> dict
        self.fail_enqueue = fail_enqueue

    async def enqueue(self, idempotency_key, target, payload, metadata=None):
        if self.fail_enqueue:
            raise OSError("disk full")
        for key, row in self.rows.items():
            if row["idem"] == idempotency_key:
                return key
        key = f"{target}:{idempotency_key}:{len(self.rows) + 1}"
        self.rows[key] = {
            "idem": idempotency_key, "target": target,
            "payload": payload, "status": "pending", "error": None,
        }
        return key

    async def mark_sent(self, key):
        self.rows[key]["status"] = "sent"
        return True

    async def mark_failed(self, key, error, permanent=False):
        self.rows[key]["status"] = "permanent_failure" if permanent else "failed"
        self.rows[key]["error"] = error
        return True

    async def drain(self, sender, limit=None):
        ok = failed = 0
        for key, row in list(self.rows.items()):
            if row["status"] not in ("pending", "failed"):
                continue
            try:
                if await sender(row["target"], row["payload"]):
                    await self.mark_sent(key)
                    ok += 1
                else:
                    await self.mark_failed(key, "returned false")
                    failed += 1
            except Exception as exc:
                await self.mark_failed(key, str(exc), permanent=True)
                failed += 1
        return ok, failed

    def status_for(self, idempotency_key):
        for row in self.rows.values():
            if row["idem"] == idempotency_key:
                return row["status"]
        return None

    def pending_count(self):
        return sum(r["status"] in ("pending", "failed") for r in self.rows.values())

    def size(self):
        return len(self.rows)

    async def purge_old(self, max_age_seconds=0):
        return 0

    def statuses(self):
        return [r["status"] for r in self.rows.values()]


class AcmeBot(BasePlatformAdapter):
    """A third-party channel built only on the public four-method contract."""

    platform_name = "acme"
    capabilities = PlatformCapabilities(max_message_length=10)
    max_retries = 1
    retry_base_delay = 0.0

    def __init__(self, fail: int = 0, retryable: bool = True):
        self.sent = []
        self._fail = fail
        self._retryable = retryable

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        return None

    async def send(self, chat_id, content, *, reply_to=None, metadata=None):
        if self._fail > 0:
            self._fail -= 1
            return SendResult(
                ok=False, chat_id=chat_id, error="boom", retryable=self._retryable
            )
        self.sent.append((chat_id, content, reply_to))
        return SendResult(ok=True, chat_id=chat_id, message_id=f"m{len(self.sent)}")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}


def run(coro):
    return asyncio.run(coro)


def test_fake_backend_satisfies_core_protocol():
    assert isinstance(FakeOutbox(), OutboundDeliveryProtocol)


def test_no_backend_keeps_in_memory_delivery():
    bot = AcmeBot()
    result = run(bot.deliver("c1", "hello"))
    assert result.status == "sent"
    assert bot.sent == [("c1", "hello", None)]
    assert run(bot.drain_outbox()) == (0, 0)


def test_backend_persists_every_chunk_and_marks_sent():
    bot, outbox = AcmeBot(), FakeOutbox()
    bot.delivery_backend = outbox
    result = run(bot.deliver("c1", "aaaaa\n\nbbbbb", reply_to="r1"))
    assert result.status == "sent"
    assert len(bot.sent) == 2
    assert outbox.statuses() == ["sent", "sent"]
    first = next(iter(outbox.rows.values()))
    assert first["target"] == "acme:c1"
    assert first["payload"]["reply_to"] == "r1"


def test_retryable_failure_is_queued_and_drained_later():
    bot, outbox = AcmeBot(fail=1), FakeOutbox()
    bot.delivery_backend = outbox
    result = run(bot.deliver("c1", "aaaaa\n\nbbbbb", reply_to="r1"))
    assert not result.ok
    assert result.status == "queued"
    assert outbox.statuses() == ["failed", "pending"]
    assert bot.sent == []

    assert run(bot.drain_outbox()) == (2, 0)
    assert outbox.statuses() == ["sent", "sent"]
    assert bot.sent == [("c1", "aaaaa", "r1"), ("c1", "bbbbb", None)]


def test_permanent_failure_dead_letters_remaining_chunks():
    bot, outbox = AcmeBot(fail=5, retryable=False), FakeOutbox()
    bot.delivery_backend = outbox
    result = run(bot.deliver("c1", "aaaaa\n\nbbbbb"))
    assert result.status == "failed"
    assert outbox.statuses() == ["permanent_failure", "permanent_failure"]
    assert run(bot.drain_outbox()) == (0, 0)


def test_drain_dead_letters_a_permanent_failure():
    bot, outbox = AcmeBot(fail=1), FakeOutbox()
    bot.delivery_backend = outbox
    run(bot.deliver("c1", "hi"))
    bot._fail, bot._retryable = 1, False
    assert run(bot.drain_outbox()) == (0, 1)
    assert outbox.statuses() == ["permanent_failure"]


def test_caller_idempotency_key_suppresses_resend():
    bot, outbox = AcmeBot(), FakeOutbox()
    bot.delivery_backend = outbox
    meta = {"idempotency_key": "reply-42"}
    run(bot.deliver("c1", "hello", metadata=meta))
    again = run(bot.deliver("c1", "hello", metadata=meta))
    assert again.ok
    assert again.metadata.get("deduplicated") == 1
    assert len(bot.sent) == 1
    assert outbox.size() == 1


def test_broken_backend_falls_back_to_in_memory_send():
    bot = AcmeBot()
    bot.delivery_backend = FakeOutbox(fail_enqueue=True)
    result = run(bot.deliver("c1", "hello"))
    assert result.status == "sent"
    assert bot.sent == [("c1", "hello", None)]
