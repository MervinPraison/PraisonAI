"""Tests for durable inbound message journal (crash-safe bot ingress)."""
from __future__ import annotations

import time

import pytest


class TestInboundJournalReceive:
    def test_duplicate_completed_returns_none(self, tmp_path):
        from praisonai_bot.bots import InboundJournal

        journal = InboundJournal(path=tmp_path / "ingress.sqlite")
        key = journal.receive("telegram", "bot1", "chat1", "msg1", {"text": "hi"})
        assert key is not None

        journal.complete(key)
        assert journal.receive("telegram", "bot1", "chat1", "msg1", {"text": "hi"}) is None

    def test_duplicate_pending_returns_key_for_retry(self, tmp_path):
        from praisonai_bot.bots import InboundJournal

        journal = InboundJournal(path=tmp_path / "ingress.sqlite")
        first = journal.receive("telegram", "bot1", "chat1", "msg1", {"text": "hi"})
        assert first is not None

        second = journal.receive("telegram", "bot1", "chat1", "msg1", {"text": "hi"})
        assert second == first

    def test_duplicate_active_claim_returns_none(self, tmp_path):
        from praisonai_bot.bots import InboundJournal

        journal = InboundJournal(path=tmp_path / "ingress.sqlite", claim_timeout=300)
        key = journal.receive("slack", "bot1", "chan1", "msg42", {})
        assert key is not None

        with journal.claim(key):
            assert journal.receive("slack", "bot1", "chan1", "msg42", {}) is None

    def test_duplicate_stale_claim_returns_key(self, tmp_path, advance_time):
        from praisonai_bot.bots import InboundJournal

        journal = InboundJournal(path=tmp_path / "ingress.sqlite", claim_timeout=1)
        key = journal.receive("discord", "bot1", "chan1", "msg99", {})
        assert key is not None

        with journal.claim(key):
            pass

        advance_time(1.1)
        retry = journal.receive("discord", "bot1", "chan1", "msg99", {})
        assert retry == key


class TestInboundJournalQuarantine:
    def test_replay_caps_attempts_and_quarantines(self, tmp_path, advance_time):
        from praisonai_bot.bots import InboundJournal

        journal = InboundJournal(
            path=tmp_path / "ingress.sqlite", claim_timeout=1, max_attempts=3,
            dead_letter_min_age=0,
        )
        key = journal.receive("telegram", "bot1", "chat1", "poison", {"text": "x"})
        assert key is not None

        # Simulate 3 crash-interrupted claims (attempts increment each time,
        # entry left in a stale 'claimed' state as after a SIGTERM).
        for _ in range(3):
            journal._claim_entry(key)
        advance_time(1.1)

        # attempts now >= max_attempts and entry is stale-claimed.
        replayed = journal.replay()
        assert replayed == 0
        assert journal.quarantined_count() == 1
        assert journal.pending_count() == 0

    def test_replay_resets_when_under_cap(self, tmp_path, advance_time):
        from praisonai_bot.bots import InboundJournal

        journal = InboundJournal(
            path=tmp_path / "ingress.sqlite", claim_timeout=1, max_attempts=5
        )
        key = journal.receive("telegram", "bot1", "chat1", "msg1", {"text": "x"})
        assert key is not None

        journal._claim_entry(key)  # attempts = 1
        advance_time(1.1)

        replayed = journal.replay()
        assert replayed == 1
        assert journal.quarantined_count() == 0
        assert journal.pending_count() == 1

    def test_replay_routes_to_dlq(self, tmp_path, advance_time):
        from praisonai_bot.bots import InboundDLQ, InboundJournal

        dlq = InboundDLQ(path=tmp_path / "dlq.sqlite")
        journal = InboundJournal(
            path=tmp_path / "ingress.sqlite",
            claim_timeout=1,
            max_attempts=1,
            dlq=dlq,
            dead_letter_min_age=0,
        )
        key = journal.receive(
            "telegram", "bot1", "chat1", "poison",
            {"text": "boom", "user_id": "user9"},
        )
        assert key is not None

        journal._claim_entry(key)  # attempts = 1 >= max_attempts
        advance_time(1.1)

        assert journal.replay() == 0
        assert journal.quarantined_count() == 1
        assert dlq.size() == 1
        entry = dlq.list(limit=1)[0]
        assert entry.user_id == "user9"
        assert entry.prompt == "boom"
        assert "Max inbound attempts exceeded" in entry.error

    def test_quarantined_not_reoffered_on_redelivery(self, tmp_path, advance_time):
        from praisonai_bot.bots import InboundJournal

        journal = InboundJournal(
            path=tmp_path / "ingress.sqlite", claim_timeout=1, max_attempts=1,
            dead_letter_min_age=0,
        )
        key = journal.receive("telegram", "bot1", "chat1", "poison", {"text": "x"})
        assert key is not None

        journal._claim_entry(key)
        advance_time(1.1)
        journal.replay()
        assert journal.quarantined_count() == 1

        # Webhook redelivery must not reprocess a quarantined poison message.
        assert journal.receive("telegram", "bot1", "chat1", "poison", {"text": "x"}) is None

    def test_redelivery_stale_claim_over_cap_routes_to_dlq(self, tmp_path, advance_time):
        """A stale-claimed poison message quarantined via receive() must
        still reach the DLQ (not only via replay())."""
        from praisonai_bot.bots import InboundDLQ, InboundJournal

        dlq = InboundDLQ(path=tmp_path / "dlq.sqlite")
        journal = InboundJournal(
            path=tmp_path / "ingress.sqlite",
            claim_timeout=1,
            max_attempts=1,
            dlq=dlq,
            dead_letter_min_age=0,
        )
        key = journal.receive(
            "telegram", "bot1", "chat1", "poison",
            {"text": "boom", "user_id": "user9"},
        )
        assert key is not None

        journal._claim_entry(key)  # attempts = 1 >= max_attempts, still 'claimed'
        advance_time(1.1)  # claim goes stale

        # Redelivery before replay() runs — receive() must quarantine AND
        # route to the DLQ so operator alerting still fires.
        assert journal.receive("telegram", "bot1", "chat1", "poison", {"text": "boom"}) is None
        assert journal.quarantined_count() == 1
        assert dlq.size() == 1
        assert "Max inbound attempts exceeded" in dlq.list(limit=1)[0].error

    def test_redelivery_pending_over_cap_is_quarantined(self, tmp_path):
        """A 'pending' entry (handler kept raising -> _release_claim) that has
        exhausted its attempts must be quarantined on redelivery, not
        re-offered forever."""
        from praisonai_bot.bots import InboundJournal

        journal = InboundJournal(
            path=tmp_path / "ingress.sqlite", claim_timeout=300, max_attempts=2,
            dead_letter_min_age=0,
        )
        key = journal.receive("telegram", "bot1", "chat1", "poison", {"text": "x"})
        assert key is not None

        # Simulate two graceful handler failures: claim increments attempts,
        # _release_claim resets to 'pending'.
        for _ in range(2):
            journal._claim_entry(key)
            journal._release_claim(key)
        assert journal.pending_count() == 1

        # Redelivery must not re-offer the exhausted pending entry.
        assert journal.receive("telegram", "bot1", "chat1", "poison", {"text": "x"}) is None
        assert journal.quarantined_count() == 1
        assert journal.pending_count() == 0

    def test_quarantined_entries_evicted_on_overflow(self, tmp_path):
        """Quarantined entries must be shed by overflow eviction before
        healthy pending entries."""
        from praisonai_bot.bots import InboundJournal

        journal = InboundJournal(
            path=tmp_path / "ingress.sqlite", max_size=2, max_attempts=1
        )

        # Directly journal one quarantined + fill past max_size with pending.
        with journal._connect() as conn:
            conn.execute(
                """INSERT INTO ingress_journal(ts, platform, account, channel_id,
                       message_id, payload, status)
                   VALUES (?, 'telegram', 'bot1', 'chat1', 'poison', '{}', 'quarantined')""",
                (time.time() - 100,),
            )
            conn.commit()

        journal.receive("telegram", "bot1", "chat1", "m1", {})
        journal.receive("telegram", "bot1", "chat1", "m2", {})
        # Third insert triggers overflow eviction (max_size=2). The quarantined
        # row should be evicted, leaving the pending entries intact.
        journal.receive("telegram", "bot1", "chat1", "m3", {})

        assert journal.quarantined_count() == 0
        assert journal.pending_count() >= 2

    def test_quarantined_entries_evicted_by_ttl(self, tmp_path, advance_time):
        """Quarantined entries older than ttl_seconds are aged out."""
        from praisonai_bot.bots import InboundJournal

        journal = InboundJournal(
            path=tmp_path / "ingress.sqlite", ttl_seconds=1
        )
        with journal._connect() as conn:
            conn.execute(
                """INSERT INTO ingress_journal(ts, platform, account, channel_id,
                       message_id, payload, status)
                   VALUES (?, 'telegram', 'bot1', 'chat1', 'poison', '{}', 'quarantined')""",
                (time.time() - 100,),
            )
            conn.commit()
        assert journal.quarantined_count() == 1

        advance_time(1.1)
        # Any receive() runs _evict_expired_locked first.
        journal.receive("telegram", "bot1", "chat1", "fresh", {})
        assert journal.quarantined_count() == 0


class TestBotSessionManagerIngress:
    @pytest.mark.asyncio
    async def test_chat_completes_journal_entry(self, tmp_path):
        from unittest.mock import Mock

        from praisonai_bot.bots import InboundJournal
        from praisonai_bot.bots._session import BotSessionManager

        journal = InboundJournal(path=tmp_path / "ingress.sqlite")
        mgr = BotSessionManager(platform="telegram", ingress_journal=journal)

        agent = Mock()
        agent.chat_history = []
        agent.chat = Mock(return_value="ok")

        response = await mgr.chat(
            agent,
            user_id="user1",
            prompt="hello",
            chat_id="chat1",
            message_id="mid-1",
            account="bot1",
        )

        assert response == "ok"
        assert journal.pending_count() == 0
        assert journal.receive("telegram", "bot1", "chat1", "mid-1", {}) is None

    def test_default_durable_delivery_wires_inbound_dlq_into_journal(self, tmp_path, monkeypatch):
        import sqlite3

        from praisonaiagents.bots import BotConfig
        from praisonai_bot.bots._session import build_session_manager

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        mgr = build_session_manager(BotConfig(token="token-dlq"), "telegram")

        assert mgr._ingress_journal is not None
        assert mgr._dlq is not None
        assert mgr._ingress_journal._dlq is mgr._dlq

        key = mgr._ingress_journal.receive(
            "telegram",
            f"default:{mgr._bot_key}",
            "chat-poison",
            "msg-poison",
            {"text": "poison payload", "user_id": "u-poison"},
        )
        assert key is not None
        mgr._ingress_journal._claim_entry(key)
        with sqlite3.connect(mgr._ingress_journal.path) as db:
            db.execute(
                "UPDATE ingress_journal SET attempts = 99, ts = ts - 1000000, claimed_at = claimed_at - 1000000"
            )

        assert mgr._ingress_journal.replay() == 0
        assert mgr._ingress_journal.quarantined_count() == 1
        assert mgr._dlq.size() == 1
        assert mgr._dlq.list(limit=1)[0].prompt == "poison payload"

