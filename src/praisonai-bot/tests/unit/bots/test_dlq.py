"""N4 — Inbound Dead-Letter Queue for BotSessionManager.

Tests written first (TDD). Implementation in praisonai/bots/_dlq.py.
"""
from __future__ import annotations

import pytest


# ─── Smoke / basic API ───────────────────────────────────────────────
class TestDLQBasic:
    def test_import_and_construct(self, tmp_path):
        from praisonai_bot.bots import InboundDLQ
        dlq = InboundDLQ(path=tmp_path / "dlq.sqlite")
        assert dlq.path == tmp_path / "dlq.sqlite"
        assert dlq.size() == 0

    def test_enqueue_then_size_one(self, tmp_path):
        from praisonai_bot.bots import InboundDLQ
        dlq = InboundDLQ(path=tmp_path / "dlq.sqlite")
        dlq.enqueue(
            platform="telegram",
            user_id="12345",
            prompt="hello",
            error="LLMTimeout",
        )
        assert dlq.size() == 1

    def test_list_returns_entries(self, tmp_path):
        from praisonai_bot.bots import InboundDLQ
        dlq = InboundDLQ(path=tmp_path / "dlq.sqlite")
        dlq.enqueue(platform="discord", user_id="u1", prompt="hi", error="X")
        dlq.enqueue(platform="discord", user_id="u2", prompt="hey", error="Y")
        entries = dlq.list()
        assert len(entries) == 2
        # newest first
        assert entries[0].user_id in {"u1", "u2"}

    def test_purge_clears_queue(self, tmp_path):
        from praisonai_bot.bots import InboundDLQ
        dlq = InboundDLQ(path=tmp_path / "dlq.sqlite")
        dlq.enqueue(platform="t", user_id="u", prompt="p", error="e")
        assert dlq.size() == 1
        dlq.purge()
        assert dlq.size() == 0


# ─── Persistence ─────────────────────────────────────────────────────
class TestDLQPersistence:
    def test_survives_restart(self, tmp_path):
        from praisonai_bot.bots import InboundDLQ
        path = tmp_path / "dlq.sqlite"
        dlq1 = InboundDLQ(path=path)
        dlq1.enqueue(platform="t", user_id="u", prompt="hi", error="e")

        dlq2 = InboundDLQ(path=path)
        assert dlq2.size() == 1


# ─── Bounds & TTL ────────────────────────────────────────────────────
class TestDLQBounds:
    def test_max_size_drops_oldest(self, tmp_path):
        from praisonai_bot.bots import InboundDLQ
        dlq = InboundDLQ(path=tmp_path / "dlq.sqlite", max_size=3)
        for i in range(5):
            dlq.enqueue(
                platform="t", user_id=f"u{i}",
                prompt=f"msg{i}", error="boom",
            )
        assert dlq.size() == 3
        # Newest 3 retained
        users = {e.user_id for e in dlq.list()}
        assert users == {"u2", "u3", "u4"}

    def test_ttl_evicts_old(self, tmp_path):
        from praisonai_bot.bots import InboundDLQ
        dlq = InboundDLQ(
            path=tmp_path / "dlq.sqlite",
            ttl_seconds=0,  # everything is "expired" immediately
        )
        dlq.enqueue(platform="t", user_id="u", prompt="p", error="e")
        # Enqueue itself runs eviction
        dlq.evict_expired()
        assert dlq.size() == 0


# ─── Replay ──────────────────────────────────────────────────────────
class TestDLQReplay:
    @pytest.mark.asyncio
    async def test_replay_invokes_callback_per_entry(self, tmp_path):
        from praisonai_bot.bots import InboundDLQ
        dlq = InboundDLQ(path=tmp_path / "dlq.sqlite")
        dlq.enqueue(platform="t", user_id="u1", prompt="m1", error="e")
        dlq.enqueue(platform="t", user_id="u2", prompt="m2", error="e")

        seen = []

        async def replayer(entry):
            seen.append((entry.user_id, entry.prompt))
            return True  # success → drop entry

        succeeded, failed = await dlq.replay(replayer)
        assert succeeded == 2
        assert failed == 0
        assert dlq.size() == 0
        assert {x[0] for x in seen} == {"u1", "u2"}

    @pytest.mark.asyncio
    async def test_replay_keeps_failed_entries(self, tmp_path):
        from praisonai_bot.bots import InboundDLQ
        dlq = InboundDLQ(path=tmp_path / "dlq.sqlite")
        dlq.enqueue(platform="t", user_id="u", prompt="m", error="e")

        async def failing_replayer(entry):
            return False

        succeeded, failed = await dlq.replay(failing_replayer)
        assert succeeded == 0
        assert failed == 1
        assert dlq.size() == 1  # entry retained


# ─── Wired into BotSessionManager.chat() ─────────────────────────────
class TestSessionManagerEnqueuesOnFailure:
    @pytest.mark.asyncio
    async def test_chat_enqueues_when_agent_raises(self, tmp_path):
        from praisonai_bot.bots import BotSessionManager, InboundDLQ

        class FailingAgent:
            chat_history = []
            def chat(self, prompt):
                raise RuntimeError("LLM 503")

        dlq = InboundDLQ(path=tmp_path / "dlq.sqlite")
        mgr = BotSessionManager(platform="telegram", dlq=dlq)

        with pytest.raises(RuntimeError):
            await mgr.chat(FailingAgent(), "12345", "hello")

        assert dlq.size() == 1
        e = dlq.list()[0]
        assert e.platform == "telegram"
        assert e.user_id == "12345"
        assert e.prompt == "hello"
        assert "LLM 503" in e.error

    @pytest.mark.asyncio
    async def test_a_stopped_turn_is_not_kept_for_replay(self, tmp_path):
        """A turn that was stopped or ran out of time may have run its tools already."""
        from praisonai_bot.bots import BotSessionManager, InboundDLQ
        from praisonai_bot.bots._ingress import InboundJournal

        class StoppedAgent:
            chat_history = []

            def chat(self, prompt):
                raise InterruptedError("OpenAI request cancelled: user_stop_command")

        dlq = InboundDLQ(path=tmp_path / "dlq.sqlite")
        journal = InboundJournal(path=tmp_path / "ingress.sqlite")
        with pytest.raises(InterruptedError):
            await BotSessionManager(platform="telegram", dlq=dlq, ingress_journal=journal).chat(
                StoppedAgent(), "1", "hello", message_id="m", account="acct")
        assert dlq.size() == 0
        assert journal.receive("telegram", "acct", "1", "m", {}) is None  # a redelivery is a duplicate

    @pytest.mark.asyncio
    async def test_chat_no_dlq_when_no_dlq_configured(self, tmp_path):
        """Default behaviour preserved: no DLQ, error bubbles up."""
        from praisonai_bot.bots import BotSessionManager

        class FailingAgent:
            chat_history = []
            def chat(self, prompt):
                raise RuntimeError("LLM 503")

        mgr = BotSessionManager(platform="telegram")  # no dlq=
        with pytest.raises(RuntimeError):
            await mgr.chat(FailingAgent(), "12345", "hello")
        # No exception about DLQ; nothing persisted (default behaviour)


# ─── Outbound reply redelivery (Issue #3862) ─────────────────────────
class TestOutboundRedeliver:
    """Boot-time redelivery of parked replies — the outbound counterpart to
    the inbound journal's crash-recovery sweep."""

    @pytest.mark.asyncio
    async def test_redeliver_sends_and_drops_parked_replies(self, tmp_path):
        from praisonai_bot.bots._dlq import OutboundDLQ

        dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
        await dlq.enqueue_outbound(
            platform="slack", channel_id="C1", reply_text="answer-1",
            error="HTTP 503", thread_id="t1", reply_to="r1",
        )
        await dlq.enqueue_outbound(
            platform="slack", channel_id="C2", reply_text="answer-2",
            error="HTTP 503",
        )
        assert dlq.size() == 2

        sent = []

        async def send(entry):
            sent.append((entry.channel_id, entry.reply_text,
                         entry.thread_id, entry.reply_to))
            return {"ok": True}

        redelivered = await dlq.redeliver(send)
        assert redelivered == 2
        assert dlq.size() == 0
        # Oldest-first ordering preserved on redelivery.
        assert sent[0][0] == "C1"
        assert {s[0] for s in sent} == {"C1", "C2"}

    @pytest.mark.asyncio
    async def test_redeliver_keeps_and_does_not_double_park_on_failure(self, tmp_path):
        """A redelivery that fails again keeps the single original row — it must
        not create a duplicate even when the failing send re-enters the DLQ."""
        from praisonai_bot.bots._dlq import OutboundDLQ

        dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
        await dlq.enqueue_outbound(
            platform="slack", channel_id="C1", reply_text="answer",
            error="HTTP 503",
        )
        assert dlq.size() == 1

        async def failing_send(entry):
            # Simulate the adapter's resilience wrapper trying to re-park the
            # *same* reply mid-redelivery — must be suppressed as a duplicate.
            row = await dlq.enqueue_outbound(
                platform=entry.platform, channel_id=entry.channel_id,
                reply_text=entry.reply_text, error="still down",
                thread_id=entry.thread_id, reply_to=entry.reply_to,
            )
            assert row == -1  # nested park of the in-flight entry skipped
            raise ConnectionError("still down")

        redelivered = await dlq.redeliver(failing_send)
        assert redelivered == 0
        assert dlq.size() == 1  # exactly one row retained (no duplicate)
        assert dlq.list()[0].attempts == 1
        # Guard is released after the drain completes.
        assert dlq._redelivering is None

    @pytest.mark.asyncio
    async def test_redeliver_persists_unrelated_concurrent_failure(self, tmp_path):
        """A *different* reply that fails while a drain is in progress must
        still be parked — the nested-park guard is scoped to the in-flight
        entry only, never the whole queue (Issue #3862 durable contract)."""
        from praisonai_bot.bots._dlq import OutboundDLQ

        dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
        await dlq.enqueue_outbound(
            platform="slack", channel_id="C1", reply_text="parked",
            error="HTTP 503",
        )

        async def failing_send(entry):
            # A genuinely-new obligation (different channel + text) exhausts its
            # retries concurrently — it MUST persist, not be dropped.
            row = await dlq.enqueue_outbound(
                platform="slack", channel_id="C999", reply_text="live-new",
                error="fresh failure",
            )
            assert row != -1  # new obligation persisted despite active drain
            raise ConnectionError("still down")

        await dlq.redeliver(failing_send)
        texts = {e.reply_text for e in dlq.list()}
        assert "parked" in texts   # original kept for retry
        assert "live-new" in texts  # concurrent new failure NOT lost

    @pytest.mark.asyncio
    async def test_redeliver_noop_when_empty(self, tmp_path):
        from praisonai_bot.bots._dlq import OutboundDLQ

        dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")

        async def send(entry):  # pragma: no cover — should never be called
            raise AssertionError("send must not run for an empty DLQ")

        assert await dlq.redeliver(send) == 0


# ─── Rows of replies that are being sent ─────────────────────────────
class TestOutboundRowInFlight:
    """``begin_outbound`` stores a reply before its send; a replay must not send it twice."""

    @staticmethod
    async def _replay(dlq):
        sent = []

        async def send(entry):
            sent.append(entry.reply_text)

        await dlq.redeliver(send)
        return sent

    @pytest.mark.asyncio
    async def test_replay_skips_a_row_until_it_is_released(self, tmp_path):
        from praisonai_bot.bots._dlq import OutboundDLQ

        first = OutboundDLQ(path=tmp_path / "outbound.sqlite")
        second = OutboundDLQ(path=tmp_path / "outbound.sqlite")  # another bot, same file
        row = await first.begin_outbound(platform="slack", channel_id="C1", reply_text="answer")
        assert await self._replay(first) == await self._replay(second) == []
        assert first.list()[0].attempts == 0

        await first.release_outbound(row, "HTTP 503")
        assert [e.error for e in first.list()] == ["HTTP 503"]
        assert await self._replay(second) == ["answer"]
        assert first.size() == 0

    @pytest.mark.asyncio
    async def test_replay_does_not_send_a_row_that_was_sent_meanwhile(self, tmp_path):
        from praisonai_bot.bots._dlq import OutboundDLQ

        dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
        await dlq.enqueue_outbound(platform="slack", channel_id="C1", reply_text="old", error="e")
        row = await dlq.begin_outbound(platform="slack", channel_id="C1", reply_text="live")
        sent = []

        async def send(entry):
            sent.append(entry.reply_text)
            await dlq.finish_outbound(row)  # both rows are listed already

        await dlq.redeliver(send)
        assert sent == ["old"]
        assert dlq.size() == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("owner", "age", "resent"), [
        ("own", 0, True),      # left by a crash: a container starts with the same pid
        ("dead", 0, True),
        ("running", 0, False),
        ("running", 601, True),  # the pid may belong to another program by now
    ])
    async def test_replay_of_a_row_with_an_owner(self, monkeypatch, tmp_path, owner, age, resent):
        import os
        import sqlite3

        from praisonai_bot.bots._dlq import OutboundDLQ
        from praisonai_bot.gateway import port_utils

        pids = {"own": os.getpid(), "dead": os.getpid() + 1, "running": os.getpid() + 2}
        monkeypatch.setattr(port_utils, "is_process_running", lambda pid: pid == pids["running"])
        dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
        await dlq.enqueue_outbound(platform="slack", channel_id="C1", reply_text="answer", error="")
        with sqlite3.connect(dlq.path) as conn:
            conn.execute("UPDATE outbound_entries SET owner_pid = ?, owner_until = ts + 600 - ?", (pids[owner], age))

        assert await self._replay(dlq) == (["answer"] if resent else [])
        assert dlq.size() == (0 if resent else 1)

    @pytest.mark.asyncio
    async def test_a_resend_is_not_done_by_two_processes(self, monkeypatch, tmp_path):
        from praisonai_bot.bots import _dlq
        from praisonai_bot.gateway import port_utils

        monkeypatch.setattr(port_utils, "is_process_running", lambda pid: True)
        first, second = (_dlq.OutboundDLQ(path=tmp_path / "outbound.sqlite") for _ in range(2))
        await first.enqueue_outbound(platform="slack", channel_id="C1", reply_text="answer", error="")
        own_pid, sent = _dlq.os.getpid(), []

        async def as_second_process():
            with monkeypatch.context() as other:
                other.setattr(_dlq, "_sending", set())
                other.setattr(_dlq.os, "getpid", lambda: own_pid + 1)
                return await self._replay(second)

        async def fails(entry):
            sent.append(await as_second_process())
            return False

        assert await first.replay(fails) == 0
        assert sent == [[]]  # it was left alone during the resend
        assert await as_second_process() == ["answer"]  # and is free after the failure

    @pytest.mark.asyncio
    async def test_cancel_before_the_row_id_is_known_releases_the_row(self, tmp_path):
        import asyncio

        from praisonai_bot.bots._dlq import OutboundDLQ

        dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
        with dlq._lock:  # the insert waits
            storing = asyncio.create_task(
                dlq.begin_outbound(platform="slack", channel_id="C1", reply_text="answer"))
            await asyncio.sleep(0)
            storing.cancel()
            await asyncio.sleep(0)
        with pytest.raises(asyncio.CancelledError):
            await storing
        assert await self._replay(dlq) == ["answer"]

    @pytest.mark.asyncio
    async def test_old_database_file_opens(self, tmp_path):
        import sqlite3

        from praisonai_bot.bots._dlq import OutboundDLQ

        path = tmp_path / "outbound.sqlite"
        with sqlite3.connect(path) as conn:
            conn.execute(
                "CREATE TABLE outbound_entries (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, "
                "platform TEXT NOT NULL, channel_id TEXT NOT NULL, reply_text TEXT NOT NULL, "
                "thread_id TEXT DEFAULT '', reply_to TEXT DEFAULT '', error TEXT DEFAULT '', "
                "attempts INTEGER DEFAULT 0)")
            conn.execute(
                "INSERT INTO outbound_entries(ts, platform, channel_id, reply_text) "
                "VALUES (strftime('%s', 'now'), 'slack', 'C1', 'old')")

        dlq = OutboundDLQ(path=path)
        OutboundDLQ(path=path)  # migrated only once
        row = await dlq.begin_outbound(platform="slack", channel_id="C1", reply_text="new")
        assert await self._replay(dlq) == ["old"]
        await dlq.finish_outbound(row)
        assert dlq.size() == 0


# ─── Hardening: stored_parts redelivery + task-scoped ContextVar ─────
class TestOutboundRedeliverySafety:
    """Regression tests for stored_parts redelivery safety and concurrent task isolation."""

    @pytest.mark.asyncio
    async def test_stored_parts_redelivery_chunk0_failure_preserves_full_row(self, tmp_path):
        """When chunk 0 fails inside stored_parts during redeliver(), the DLQ row
        must keep the untouched original reply_text and reply_to (never overwritten
        with chunks[-1]), begin_outbound must not be called upfront, and
        release_outbound(-1, ...) must never be called."""
        from praisonai_bot.bots._dlq import OutboundDLQ
        from praisonai_bot.bots._resilience import (
            BackoffPolicy,
            deliver_with_retry,
            stored_parts,
        )

        dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
        parts = ["chunk-0", "chunk-1", "chunk-2"]
        full_text = "\n".join(parts)
        await dlq.enqueue_outbound(
            platform="slack",
            channel_id="C1",
            reply_text=full_text,
            error="initial outage",
            thread_id="t1",
            reply_to="r-orig",
        )

        begin_calls = []
        release_calls = []
        orig_begin = dlq.begin_outbound
        orig_release = dlq.release_outbound

        async def spy_begin(**kwargs):
            begin_calls.append(kwargs)
            return await orig_begin(**kwargs)

        async def spy_release(row_id, error):
            release_calls.append((row_id, error))
            return await orig_release(row_id, error)

        dlq.begin_outbound = spy_begin
        dlq.release_outbound = spy_release

        async def send_chunk0_fails(entry):
            chunks = entry.reply_text.split("\n")
            async with stored_parts(
                dlq,
                entry.platform,
                chunks,
                channel_id=entry.channel_id,
                thread_id=entry.thread_id,
                reply_to=entry.reply_to,
            ):
                for idx, part in enumerate(chunks):
                    async def _fail():
                        raise ConnectionRefusedError("down on chunk 0")

                    await deliver_with_retry(
                        _fail,
                        policy=BackoffPolicy(max_attempts=1, initial_ms=1, max_ms=1, jitter=0),
                        platform=entry.platform,
                        parked_store=dlq,
                        reply_data={
                            "channel_id": entry.channel_id,
                            "reply_text": part,
                            "thread_id": entry.thread_id,
                            "reply_to": entry.reply_to if idx == 0 else "",
                        },
                    )

        delivered = await dlq.redeliver(send_chunk0_fails)
        assert delivered == 0
        assert begin_calls == []
        assert release_calls == []
        entries = dlq.list()
        assert len(entries) == 1
        assert entries[0].reply_text == full_text
        assert entries[0].reply_to == "r-orig"
        assert entries[0].attempts == 1

    @pytest.mark.asyncio
    async def test_stored_parts_redelivery_chunk1_failure_advances_row_in_place(self, tmp_path):
        """When chunk 0 succeeds and chunk 1 fails inside stored_parts during
        redeliver(), the claimed DLQ row advances in place to chunks[1:] with
        reply_to='' and the next redeliver sends only the unsent remainder."""
        from praisonai_bot.bots._dlq import OutboundDLQ
        from praisonai_bot.bots._resilience import (
            BackoffPolicy,
            deliver_with_retry,
            stored_parts,
        )

        dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
        await dlq.enqueue_outbound(
            platform="telegram",
            channel_id="42",
            reply_text="part-0\npart-1\npart-2",
            error="initial outage",
            thread_id="topic-9",
            reply_to="msg-7",
        )

        sent = []
        fail_once = {"target": "part-1"}

        async def send_chunks(entry):
            chunks = entry.reply_text.split("\n")
            async with stored_parts(
                dlq,
                entry.platform,
                chunks,
                channel_id=entry.channel_id,
                thread_id=entry.thread_id,
                reply_to=entry.reply_to,
            ):
                for idx, part in enumerate(chunks):
                    async def _send(p=part):
                        if fail_once["target"] == p:
                            fail_once["target"] = None
                            raise ConnectionRefusedError("down on part-1")
                        sent.append(p)
                        return {"ok": True}

                    await deliver_with_retry(
                        _send,
                        policy=BackoffPolicy(max_attempts=1, initial_ms=1, max_ms=1, jitter=0),
                        platform=entry.platform,
                        parked_store=dlq,
                        reply_data={
                            "channel_id": entry.channel_id,
                            "reply_text": part,
                            "thread_id": entry.thread_id,
                            "reply_to": entry.reply_to if idx == 0 else "",
                        },
                    )

        assert await dlq.redeliver(send_chunks) == 0
        assert sent == ["part-0"]
        entries = dlq.list()
        assert len(entries) == 1
        assert entries[0].reply_text == "part-1\npart-2"
        assert entries[0].reply_to == ""

        # Second redelivery sends only the unsent remainder and deletes the row.
        assert await dlq.redeliver(send_chunks) == 1
        assert sent == ["part-0", "part-1", "part-2"]
        assert dlq.size() == 0

    @pytest.mark.asyncio
    async def test_concurrent_redeliver_tasks_are_isolated_via_contextvar(self, tmp_path):
        """Two concurrent redeliver() calls on the same OutboundDLQ instance must
        not clobber each other's redelivery state, and an unrelated task sending
        the exact same payload must not be falsely suppressed."""
        import asyncio
        from praisonai_bot.bots._dlq import OutboundDLQ

        dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
        await dlq.enqueue_outbound(
            platform="slack", channel_id="C1", reply_text="alpha", error="e1",
        )
        await dlq.enqueue_outbound(
            platform="slack", channel_id="C2", reply_text="beta", error="e2",
        )

        task1_in_send = asyncio.Event()
        task2_in_send = asyncio.Event()
        task1_done = asyncio.Event()
        observations = {}

        async def send1(entry):
            assert entry.channel_id == "C1"
            task1_in_send.set()
            await task2_in_send.wait()
            observations["task1_sig"] = dlq._redelivering
            # Task 1 succeeds and exits while Task 2 is still in flight.

        async def send2(entry):
            assert entry.channel_id == "C2"
            task2_in_send.set()
            # Wait until Task 1 has completely finished its _redeliver_one finally block.
            await task1_done.wait()
            observations["task2_sig_after_task1_exit"] = dlq._redelivering
            # Nested re-park inside Task 2 must STILL be suppressed (-1).
            nested = await dlq.enqueue_outbound(
                platform="slack", channel_id="C2", reply_text="beta", error="still down",
            )
            observations["task2_nested_row"] = nested
            raise ConnectionError("still down")

        async def run_task1():
            try:
                return await dlq.redeliver(send1, limit=1)
            finally:
                task1_done.set()

        t1 = asyncio.create_task(run_task1())
        await task1_in_send.wait()
        # Task 2 claims C2 (C1 is already claimed in _sending by Task 1).
        t2 = asyncio.create_task(dlq.redeliver(send2, limit=2))
        await task2_in_send.wait()

        # Unrelated task (outside redeliver) sees _redelivering is None and can
        # still enqueue a genuinely new reply even with the same text/channel.
        assert dlq._redelivering is None
        unrelated_row = await dlq.enqueue_outbound(
            platform="slack", channel_id="C2", reply_text="beta", error="unrelated",
        )
        assert unrelated_row != -1

        r1, r2 = await asyncio.gather(t1, t2)
        assert r1 == 1
        assert r2 == 0
        assert observations["task1_sig"] is not None
        assert observations["task2_sig_after_task1_exit"] is not None
        assert observations["task2_sig_after_task1_exit"][1] == "C2"
        assert observations["task2_nested_row"] == -1
        assert dlq._redelivering is None
        # C1 deleted; C2 original kept + unrelated new row persisted (2 rows, no dup from Task 2).
        assert dlq.size() == 2
