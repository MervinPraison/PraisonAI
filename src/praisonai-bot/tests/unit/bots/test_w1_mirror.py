"""W1 — Outbound delivery mirror.

When a Bot pushes a message via ``Bot.send_message()`` (notifications,
scheduled deliveries, cross-platform replies), the mirror appends a
``{"role": "assistant", "mirror": True}`` entry to the user's session
so the agent has context next turn.
"""

from __future__ import annotations

import asyncio
import time

from praisonai_bot.bots._mirror import mirror_to_session
from praisonai_bot.bots._session import BotSessionManager


class TestMirrorBasic:
    def test_mirror_appends_assistant_entry(self):
        mgr = BotSessionManager(platform="telegram")
        mgr._histories["alice"] = []

        ok = mirror_to_session(
            mgr,
            user_id="alice",
            message_text="Daily summary: 5 PRs merged.",
            source_label="cron",
        )

        assert ok is True
        history = mgr._histories["alice"]
        assert len(history) == 1
        assert history[0]["role"] == "assistant"
        assert "5 PRs merged" in history[0]["content"]
        assert history[0]["mirror"] is True
        assert history[0]["mirror_source"] == "cron"

    def test_mirror_creates_history_when_absent(self):
        mgr = BotSessionManager(platform="telegram")
        ok = mirror_to_session(mgr, user_id="bob", message_text="hello")
        assert ok is True
        assert "bob" in mgr._histories

    def test_mirror_with_resolver_uses_unified_key(self):
        from praisonaiagents.session.identity import InMemoryIdentityResolver

        resolver = InMemoryIdentityResolver()
        resolver.link("telegram", "12345", "alice-global")
        mgr = BotSessionManager(platform="telegram", identity_resolver=resolver)

        ok = mirror_to_session(mgr, user_id="12345", message_text="hi")
        assert ok is True
        # Stored under unified key, not platform user id
        assert "alice-global" in mgr._histories
        assert "12345" not in mgr._histories


class TestMirrorOnTheEventLoop:
    """The gateway mirrors a scheduled answer on its own event loop."""

    def test_the_loop_goes_on_and_the_next_turn_sees_the_entry(self):
        mgr, seen = BotSessionManager(platform="telegram"), []

        class Agent:
            chat_history: list = []

            def chat(self, prompt, **_):
                seen.extend(m["content"] for m in self.chat_history)
                return "ok"

        async def deliver_then_reply():
            started = time.monotonic()
            assert mirror_to_session(mgr, "alice", "report 1", source_label="cron") is True
            assert mirror_to_session(mgr, "alice", "report 2", source_label="cron") is True
            assert time.monotonic() - started < 5
            await asyncio.sleep(0)  # a reply comes in through the loop
            await mgr.chat(Agent(), "alice", "tell me more")

        asyncio.run(deliver_then_reply())
        assert seen == ["report 1\n\nreport 2"]
        assert not mgr._mirror_tasks

    def test_a_running_turn_is_waited_for(self):
        mgr = BotSessionManager(platform="telegram")

        async def deliver_during_a_turn():
            async with mgr._get_lock("alice"):
                assert mirror_to_session(mgr, "alice", "report") is True
                await asyncio.sleep(0.05)
                assert not mgr._load_history("alice")
                mgr._save_history("alice", [{"role": "user", "content": "hi"}])
            await asyncio.gather(*mgr._mirror_tasks)

        asyncio.run(deliver_during_a_turn())
        assert [m["content"] for m in mgr._histories["alice"]] == ["hi", "report"]

    def test_a_stop_waits_for_the_save(self):
        mgr = BotSessionManager(platform="telegram")

        async def deliver_then_stop():
            assert mirror_to_session(mgr, "alice", "report") is True
            await mgr.drain(5)

        asyncio.run(deliver_then_stop())
        assert [m["content"] for m in mgr._histories["alice"]] == ["report"]


class TestMirrorIsNonFatal:
    def test_mirror_swallows_exceptions(self):
        class BrokenManager:
            def _session_key(self, user_id):
                raise RuntimeError("boom")

        # Must not raise; returns False
        ok = mirror_to_session(BrokenManager(), user_id="alice", message_text="x")
        assert ok is False
