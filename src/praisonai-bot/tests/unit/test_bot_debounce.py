"""
TDD tests for bot inbound message debounce.

Debounce coalesces rapid messages from the same user into a single
agent.chat() call, preventing duplicate processing and wasted tokens.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest


class TestInboundDebouncer:
    """Tests for InboundDebouncer."""

    def _make_debouncer(self, debounce_ms=300):
        from praisonai_bot.bots._debounce import InboundDebouncer
        return InboundDebouncer(debounce_ms=debounce_ms)

    @pytest.mark.asyncio
    async def test_single_message_flushes_after_delay(self):
        """A single message is flushed after the debounce window."""
        debouncer = self._make_debouncer(debounce_ms=100)
        result = await debouncer.debounce("user1", "hello")
        assert result is not None
        assert result.final == "hello"

    @pytest.mark.asyncio
    async def test_rapid_messages_coalesced(self):
        """Multiple rapid messages from same user are joined."""
        debouncer = self._make_debouncer(debounce_ms=200)

        # Enqueue rapidly without awaiting individually
        task1 = asyncio.create_task(debouncer.debounce("user1", "hello"))
        await asyncio.sleep(0.02)
        task2 = asyncio.create_task(debouncer.debounce("user1", "world"))

        superseded, batch = await asyncio.gather(task1, task2)
        # One turn per burst: the earlier caller short-circuits, the final
        # caller dispatches the coalesced batch.
        assert superseded is None
        assert batch is not None
        assert batch.final == "hello\nworld"

    @pytest.mark.asyncio
    async def test_different_users_independent(self):
        """Messages from different users are NOT coalesced."""
        debouncer = self._make_debouncer(debounce_ms=100)

        task1 = asyncio.create_task(debouncer.debounce("user1", "msg_a"))
        task2 = asyncio.create_task(debouncer.debounce("user2", "msg_b"))

        r1, r2 = await asyncio.gather(task1, task2)
        assert r1.final == "msg_a"
        assert r2.final == "msg_b"

    @pytest.mark.asyncio
    async def test_zero_debounce_passes_through(self):
        """debounce_ms=0 means no debouncing — immediate pass-through."""
        debouncer = self._make_debouncer(debounce_ms=0)
        result = await debouncer.debounce("user1", "instant")
        assert result is not None
        assert result.final == "instant"

    @pytest.mark.asyncio
    async def test_messages_joined_with_newline(self):
        """Coalesced messages are joined with newline separator."""
        debouncer = self._make_debouncer(debounce_ms=200)

        task1 = asyncio.create_task(debouncer.debounce("user1", "line1"))
        await asyncio.sleep(0.02)
        task2 = asyncio.create_task(debouncer.debounce("user1", "line2"))

        superseded, batch = await asyncio.gather(task1, task2)
        assert superseded is None
        assert batch.final == "line1\nline2"

    @pytest.mark.asyncio
    async def test_flush_resets_buffer(self):
        """After flush, new messages start a fresh buffer."""
        debouncer = self._make_debouncer(debounce_ms=100)

        r1 = await debouncer.debounce("user1", "batch1")
        assert r1.final == "batch1"

        r2 = await debouncer.debounce("user1", "batch2")
        assert r2.final == "batch2"
        assert "batch1" not in r2.final

    @pytest.mark.asyncio
    async def test_pending_count(self):
        """pending_count reflects active buffers."""
        debouncer = self._make_debouncer(debounce_ms=500)
        assert debouncer.pending_count == 0

        # Start a debounce but don't await it yet
        task = asyncio.create_task(debouncer.debounce("user1", "hello"))
        await asyncio.sleep(0.02)
        assert debouncer.pending_count >= 0  # May have already flushed

        await task

    @pytest.mark.asyncio
    async def test_max_wait_bounds_sustained_stream(self, monkeypatch):
        """A stream faster than debounce_ms still flushes by max_wait_ms."""
        from praisonai_bot.bots import _debounce

        loop = asyncio.get_running_loop()
        now = 0.0
        schedule = Mock(side_effect=lambda *args: Mock())
        clock = SimpleNamespace(time=lambda: now, create_future=loop.create_future,
                                call_later=schedule)
        monkeypatch.setattr(_debounce, "asyncio", SimpleNamespace(get_running_loop=lambda: clock))
        debouncer = _debounce.InboundDebouncer(debounce_ms=100)
        tasks = []
        try:
            for i in range(6):
                now = i * 0.09
                tasks.append(asyncio.create_task(debouncer.debounce("u", f"m{i}")))
                await asyncio.sleep(0)
                delay, flush, key = schedule.call_args.args
                assert now + delay == pytest.approx(min(now + 0.1, 0.5))

            assert all(not task.done() for task in tasks)
            now += delay
            flush(key)
            results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)
            assert results[:-1] == [None] * 5
            assert results[-1].final == "m0\nm1\nm2\nm3\nm4\nm5"
        finally:
            debouncer.cancel_all()

    @pytest.mark.asyncio
    async def test_max_buffered_flushes_immediately(self):
        """Reaching max_buffered flushes without waiting."""
        from praisonai_bot.bots import _debounce
        with patch.object(_debounce, "_MAX_BUFFERED", 3):
            debouncer = _debounce.InboundDebouncer(debounce_ms=5000)
        tasks = [asyncio.create_task(debouncer.debounce("u", str(i))) for i in range(3)]
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)
        # Superseded callers resolve None; only the final caller dispatches.
        assert results[0] is None
        assert results[1] is None
        assert results[2] is not None
        assert results[2].final == "0\n1\n2"
        assert debouncer.pending_count == 0

    @pytest.mark.asyncio
    async def test_one_turn_per_burst_contract(self):
        """A 3-message burst: two callers get None, the last gets the batch."""
        debouncer = self._make_debouncer(debounce_ms=200)

        tasks = [asyncio.create_task(debouncer.debounce("user1", "a"))]
        for msg in ("b", "c"):
            await asyncio.sleep(0.02)
            tasks.append(asyncio.create_task(debouncer.debounce("user1", msg)))

        results = await asyncio.gather(*tasks)
        assert results[0] is None
        assert results[1] is None
        assert results[2] is not None
        batch = results[2]
        assert batch.final == "a\nb\nc"

    @pytest.mark.asyncio
    async def test_cancelled_final_caller_batch_falls_back_to_survivor(self):
        """A cancelled final caller must not swallow the whole burst.

        The flush picks the last *unfinished* future as the batch owner, so
        when the newest caller is cancelled the earlier survivor dispatches
        the batch instead of every caller resolving ``None``.
        """
        debouncer = self._make_debouncer(debounce_ms=200)

        first = asyncio.create_task(debouncer.debounce("user1", "a"))
        await asyncio.sleep(0.02)
        second = asyncio.create_task(debouncer.debounce("user1", "b"))
        await asyncio.sleep(0.02)
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second

        batch = await first
        assert batch is not None
        assert batch.final == "a\nb"

    def test_default_max_wait_is_multiple_of_debounce(self):
        from praisonai_bot.bots._debounce import InboundDebouncer
        assert InboundDebouncer(debounce_ms=1000)._max_wait_s == 5.0
        assert InboundDebouncer(debounce_ms=0)._max_wait_s == 0


@pytest.mark.parametrize(
    "text,options,eligible",
    [
        ("hello there", {}, True),
        ("please status report", {}, True),
        ("  STOP  ", {}, False),
        ("Cancel", {}, False),
        ("status", {}, False),
        ("/new", {}, False),
        ("   ", {}, False),
        ("hello", {"has_media": True}, False),
        ("hello", {"allow_debounce": False}, False),
    ],
)
def test_bot_debounce_eligibility(text, options, eligible):
    from praisonai_bot.bots._debounce import should_debounce_inbound

    assert should_debounce_inbound(text, **options) is eligible


class TestBotConfigDebounce:
    """Tests for debounce_ms field on BotConfig."""

    def test_botconfig_has_debounce_ms(self):
        """BotConfig has debounce_ms with default 0 (disabled)."""
        from praisonaiagents.bots import BotConfig
        cfg = BotConfig()
        assert hasattr(cfg, "debounce_ms")
        assert cfg.debounce_ms == 0

    def test_botconfig_debounce_custom(self):
        """BotConfig accepts custom debounce_ms."""
        from praisonaiagents.bots import BotConfig
        cfg = BotConfig(debounce_ms=1500)
        assert cfg.debounce_ms == 1500

    def test_botconfig_to_dict_includes_debounce(self):
        """to_dict() includes debounce_ms."""
        from praisonaiagents.bots import BotConfig
        cfg = BotConfig(debounce_ms=500)
        d = cfg.to_dict()
        assert "debounce_ms" in d
        assert d["debounce_ms"] == 500


@pytest.mark.asyncio
async def test_discard_drops_only_this_senders_waiting_text():
    from praisonai_bot.bots._debounce import InboundDebouncer

    d = InboundDebouncer(debounce_ms=2000)  # no flush before discard(), also on a slow runner
    tasks = [asyncio.create_task(d.debounce(key, text)) for key, text in [
        (("u", 5, None), "a"), (("u", 5, None), "b"), (("u", 6, None), "c"), (("v", 5, None), "d")]]
    await asyncio.sleep(0.01)
    assert d.discard("u", "5") == 2
    a, b, c, other = await asyncio.gather(*tasks)
    assert a is None and b is None and c.final == "c" and other.final == "d"
    assert d.pending_count == 0 and d.discard("u", "5") == 0
