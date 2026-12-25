#!/usr/bin/env python3
"""Tests for age-gated dead-lettering in the durable queues (Issue #3519).

A transient channel outage burns the attempt budget in well under a minute.
The durable queues must NOT permanently dead-letter such deliverable traffic:
an entry is only terminal once it is BOTH attempt-exhausted AND genuinely old.
These tests drive the real ``OutboundQueue.drain`` and ``InboundJournal.replay``
paths, forcing the age condition by back-dating the stored ``ts``.
"""

import asyncio
import time
from contextlib import closing

from praisonai_bot.bots._outbox import OutboundQueue
from praisonai_bot.bots import InboundJournal


def _read_status(queue, idempotency_key="msg-1"):
    with queue._lock, closing(queue._connect()) as conn:
        return conn.execute(
            "SELECT status FROM outbound_queue WHERE idempotency_key=?",
            (idempotency_key,),
        ).fetchone()[0]


def _force(queue, *, entry_id, attempts, ts):
    """Back-date an entry so the drain sees it as exhausted and (option) old."""
    with queue._lock, closing(queue._connect()) as conn:
        conn.execute(
            "UPDATE outbound_queue SET attempts=?, ts=?, last_attempt=NULL, "
            "error='connection reset by peer' WHERE id=?",
            (attempts, ts, entry_id),
        )
        conn.commit()


# ── Outbound ────────────────────────────────────────────────────────────


def test_outbound_transient_outage_not_dead_lettered(tmp_path):
    """Exhausted attempts but a young entry keeps retrying, never dead-letters."""
    async def run():
        queue = OutboundQueue(path=str(tmp_path / "outbox.sqlite"), max_attempts=5)
        key = await queue.enqueue("msg-1", "telegram:123", {"content": "hi"})
        entry_id = int(key.split(":")[-1])
        # 5 attempts burned in ~45s of outage — the classic transient case.
        _force(queue, entry_id=entry_id, attempts=5, ts=time.time() - 45)

        sender_calls = []

        async def sender(target, payload):
            sender_calls.append(target)
            return True  # channel has recovered; delivery succeeds

        succeeded, failed = await queue.drain(sender)
        # It must retry (and here succeed), NOT be dead-lettered.
        assert failed == 0
        assert succeeded == 1
        assert _read_status(queue) == "sent"

    asyncio.run(run())


def test_outbound_poison_message_dead_lettered_when_old(tmp_path):
    """Exhausted AND genuinely old -> terminal permanent_failure."""
    async def run():
        queue = OutboundQueue(path=str(tmp_path / "outbox.sqlite"), max_attempts=5)
        key = await queue.enqueue("msg-1", "telegram:123", {"content": "hi"})
        entry_id = int(key.split(":")[-1])
        _force(queue, entry_id=entry_id, attempts=5, ts=time.time() - 7 * 3600)

        async def sender(target, payload):
            raise AssertionError("dead-lettered entry must not be re-sent")

        succeeded, failed = await queue.drain(sender)
        assert succeeded == 0
        assert failed == 1
        assert _read_status(queue) == "permanent_failure"

    asyncio.run(run())


def test_outbound_min_age_zero_restores_legacy_behaviour(tmp_path):
    """Opting into min_age=0 dead-letters on attempts alone (legacy)."""
    async def run():
        queue = OutboundQueue(
            path=str(tmp_path / "outbox.sqlite"),
            max_attempts=5,
            dead_letter_min_age=0,
        )
        key = await queue.enqueue("msg-1", "telegram:123", {"content": "hi"})
        entry_id = int(key.split(":")[-1])
        _force(queue, entry_id=entry_id, attempts=5, ts=time.time())  # brand new

        async def sender(target, payload):
            raise AssertionError("legacy path dead-letters without re-send")

        succeeded, failed = await queue.drain(sender)
        assert failed == 1
        assert _read_status(queue) == "permanent_failure"

    asyncio.run(run())


# ── Inbound ─────────────────────────────────────────────────────────────


def _back_date_ingress(journal, ts):
    with journal._connect() as conn:
        conn.execute("UPDATE ingress_journal SET ts=?", (ts,))
        conn.commit()


def test_inbound_transient_outage_not_quarantined(tmp_path, advance_time):
    """A young stale-claimed entry over the attempt cap replays, not quarantines."""
    journal = InboundJournal(
        path=tmp_path / "ingress.sqlite", claim_timeout=1, max_attempts=3
    )
    key = journal.receive("telegram", "bot1", "chat1", "m1", {"text": "x"})
    assert key is not None
    for _ in range(3):
        journal._claim_entry(key)  # attempts now == max_attempts
    advance_time(1.1)  # claim goes stale
    # Entry is only seconds old -> transient outage, must replay not quarantine.
    replayed = journal.replay()
    assert replayed == 1
    assert journal.quarantined_count() == 0
    assert journal.pending_count() == 1


def test_inbound_poison_message_quarantined_when_old(tmp_path, advance_time):
    """An exhausted AND old stale-claimed entry is quarantined."""
    journal = InboundJournal(
        path=tmp_path / "ingress.sqlite", claim_timeout=1, max_attempts=3
    )
    key = journal.receive("telegram", "bot1", "chat1", "poison", {"text": "x"})
    assert key is not None
    for _ in range(3):
        journal._claim_entry(key)
    advance_time(1.1)
    _back_date_ingress(journal, time.time() - 7 * 3600)  # genuinely old
    replayed = journal.replay()
    assert replayed == 0
    assert journal.quarantined_count() == 1
    assert journal.pending_count() == 0


def test_local_policy_name_is_the_core_policy():
    from praisonaiagents.gateway import AttemptAndAgeDeadLetterPolicy
    from praisonai_bot.bots._resilience import LocalDeadLetterPolicy

    assert LocalDeadLetterPolicy is AttemptAndAgeDeadLetterPolicy
