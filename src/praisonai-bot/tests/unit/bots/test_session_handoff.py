#!/usr/bin/env python3
"""Tests for gateway live-session handoff (Issue #4660).

``BotOS.handoff`` re-homes an in-progress conversation onto a freshly created
thread/DM on another platform: it creates the destination thread via the
existing ``DeliveryRouter.create_thread`` primitive, seeds that thread's
session with the origin transcript, optionally posts a seed message and drops a
breadcrumb in the origin — routing subsequent turns to the new channel.
"""

import asyncio
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-agents"))

from praisonai_bot.bots import BotOS, ThreadRef  # noqa: E402


class _FakeSession:
    """Minimal BotSessionManager stand-in for handoff export/seed."""

    def __init__(self, histories=None):
        self._by_key = dict(histories or {})
        self.seeded = {}

    def export_history(self, storage_key):
        return list(self._by_key.get(storage_key, []))

    def seed_history(self, storage_key, history):
        self.seeded[storage_key] = list(history)


class _FakeAdapter:
    """Adapter exposing the native thread primitive + capability flag."""

    def __init__(self, *, threads=True, thread_id="T-99"):
        from praisonai_bot.bots._commands import CommandAccessPolicy

        self.capabilities = {"threads": threads}
        self._thread_id = thread_id
        self.created = []
        # /handoff runs only once an operator names who may use it.
        self._command_policy = CommandAccessPolicy(admin_users={"alice"})

    async def create_thread(self, channel_id, name):
        self.created.append((channel_id, name))
        return self._thread_id


class _FakeBot:
    """Channel bot stub: platform + adapter + session manager + home channel."""

    def __init__(self, platform, *, adapter, session, home="C-home"):
        self.platform = platform
        self.adapter = adapter
        self._session = session
        self._home_channel = home
        self.sends = []

    async def send_message(self, channel_id, text, thread_id=None):
        self.sends.append((channel_id, text, thread_id))
        return {"ok": True}


def _make_botos(bot):
    botos = BotOS(bots=[])
    botos._bots[bot.platform] = bot
    # Point the router's home channel so a bare "<platform>" target resolves.
    botos.delivery_router.directory.set_home_channel(bot.platform, bot._home_channel)
    return botos


def test_handoff_creates_thread_and_seeds_session():
    transcript = [
        {"role": "user", "content": "start on laptop"},
        {"role": "assistant", "content": "working..."},
    ]
    session = _FakeSession({"cli:alice": transcript})
    adapter = _FakeAdapter(threads=True, thread_id="T-42")
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    ref = asyncio.run(botos.handoff("cli:alice", "telegram"))

    assert isinstance(ref, ThreadRef)
    assert ref.ok
    assert ref.platform == "telegram"
    assert ref.thread_id == "T-42"
    assert ref.session_key == "telegram:C-home:T-42"
    assert ref.target == "telegram:C-home:T-42"
    # Thread was created and the origin transcript was seeded onto it.
    assert adapter.created == [("C-home", "Handoff")]
    assert session.seeded["telegram:C-home:T-42"] == transcript


def test_handoff_posts_seed_text_into_new_thread():
    session = _FakeSession({"cli:alice": [{"role": "user", "content": "hi"}]})
    adapter = _FakeAdapter(thread_id="T-7")
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    ref = asyncio.run(
        botos.handoff("cli:alice", "telegram", seed_text="Continuing here")
    )

    assert ref.ok
    # The seed message was delivered to the new thread.
    assert any(
        text == "Continuing here" and thread == "T-7"
        for (_chan, text, thread) in bot.sends
    )


def test_handoff_unsupported_when_adapter_cannot_thread():
    session = _FakeSession({"cli:alice": [{"role": "user", "content": "hi"}]})
    adapter = _FakeAdapter(threads=False)
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    ref = asyncio.run(botos.handoff("cli:alice", "telegram"))

    assert not ref.ok
    assert ref.status == "unsupported"
    # No session was seeded for a handoff that could not create a thread.
    assert session.seeded == {}


def test_handoff_no_route_for_unknown_platform():
    session = _FakeSession({"cli:alice": [{"role": "user", "content": "hi"}]})
    adapter = _FakeAdapter()
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    ref = asyncio.run(botos.handoff("cli:alice", "whatsapp"))

    assert not ref.ok
    assert ref.status in ("no_route", "unsupported")
    assert session.seeded == {}


def test_handoff_of_empty_session_still_creates_thread():
    session = _FakeSession({})  # no transcript for this key
    adapter = _FakeAdapter(thread_id="T-1")
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    ref = asyncio.run(botos.handoff("cli:ghost", "telegram"))

    assert ref.ok
    assert adapter.created == [("C-home", "Handoff")]
    # Nothing to seed, but the thread was still opened cleanly.
    assert session.seeded == {}


def _command_message(text, user_id="alice", channel_id="D-1"):
    from praisonaiagents.bots import BotChannel, BotMessage, BotUser

    return BotMessage(
        content=text,
        sender=BotUser(user_id=user_id),
        channel=BotChannel(channel_id=channel_id, channel_type="dm"),
    )


def _replies(bot):
    return [text for (chan, text, _t) in bot.sends if chan == "D-1"]


def test_handoff_chat_command_moves_session_and_replies():
    transcript = [{"role": "user", "content": "start on phone"}]
    session = _FakeSession({"alice": transcript})
    adapter = _FakeAdapter(thread_id="T-42")
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    result = asyncio.run(
        botos._handle_handoff_command("telegram", _command_message("/handoff telegram"))
    )

    assert result is None  # replied once, through the delivery router
    assert session.seeded["telegram:C-home:T-42"] == transcript
    # The confirmation went back to the chat the command came from.
    assert _replies(bot) == ["Continued on telegram:C-home:T-42."]


def test_handoff_chat_command_uses_session_storage_key():
    """A real session manager derives the key from chat and thread, not user id."""

    class _KeyedSession(_FakeSession):
        def __init__(self, histories):
            super().__init__(histories)
            self.key_calls = []

        def _storage_key(self, user_id, *, chat_id="", thread_id="", chat_type=""):
            self.key_calls.append((user_id, chat_id, thread_id, chat_type))
            return f"{user_id}:{chat_id}"

    transcript = [{"role": "user", "content": "keyed"}]
    session = _KeyedSession({"alice:D-1": transcript})
    bot = _FakeBot("telegram", adapter=_FakeAdapter(thread_id="T-7"), session=session)
    botos = _make_botos(bot)

    asyncio.run(
        botos._handle_handoff_command("telegram", _command_message("/handoff telegram"))
    )

    assert session.key_calls == [("alice", "D-1", "", "dm")]
    assert session.seeded["telegram:C-home:T-7"] == transcript


def test_handoff_chat_command_reports_why_it_failed():
    session = _FakeSession({"alice": [{"role": "user", "content": "hi"}]})
    bot = _FakeBot("telegram", adapter=_FakeAdapter(threads=False), session=session)
    botos = _make_botos(bot)

    asyncio.run(
        botos._handle_handoff_command("telegram", _command_message("/handoff telegram"))
    )

    assert _replies(bot) == ["Couldn't hand off to telegram: unsupported."]
    assert session.seeded == {}


def test_handoff_chat_command_without_target_shows_usage():
    session = _FakeSession()
    adapter = _FakeAdapter()
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    asyncio.run(
        botos._handle_handoff_command("telegram", _command_message("/handoff"))
    )

    assert _replies(bot)[0].startswith("Usage: /handoff")
    assert adapter.created == []


def test_botos_registers_handoff_command_on_each_bot():
    from praisonai_bot.bots import Bot

    class _CmdAdapter:
        def __init__(self):
            self._command_handlers = {}

        def on_command(self, name):
            def deco(func):
                self._command_handlers[name] = func
                return func
            return deco

    bot = Bot("telegram", token="x")
    botos = BotOS(bots=[bot])
    botos._wire_handoff_command()

    assert "handoff" in bot._pending_command_handlers
    # Handlers queued before start reach the adapter once it is built.
    adapter = _CmdAdapter()
    bot._apply_pending_commands(adapter)
    assert "handoff" in adapter._command_handlers


def test_botos_keeps_user_registered_handoff_command():
    from praisonai_bot.bots import Bot

    bot = Bot("telegram", token="x")

    @bot.on_command("handoff")
    def mine(message):
        return "custom"

    BotOS(bots=[bot])._wire_handoff_command()

    assert bot._pending_command_handlers["handoff"] is mine


def test_handoff_command_is_admin_only_once_policy_configured():
    from praisonai_bot.bots._commands import CommandAccessPolicy

    policy = CommandAccessPolicy(admin_users={"admin"})
    assert policy.can_run("admin", "handoff") is True
    assert policy.can_run("user", "handoff") is False
    # The shared policy leaves an unconfigured /handoff open, so a user's own
    # handler keeps working; only the built-in handler refuses (tested above).
    assert CommandAccessPolicy().can_run("anyone", "handoff") is True


def test_handoff_chat_command_reads_slack_argument_only_text():
    transcript = [{"role": "user", "content": "start on phone"}]
    session = _FakeSession({"alice": transcript})
    adapter = _FakeAdapter(thread_id="T-42")
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    # Slack slash commands deliver only the arguments.
    asyncio.run(botos._handle_handoff_command("telegram", _command_message("telegram")))

    assert _replies(bot) == ["Continued on telegram:C-home:T-42."]


def test_handoff_chat_command_enforces_command_policy():
    from praisonai_bot.bots._commands import CommandAccessPolicy

    session = _FakeSession({"alice": [{"role": "user", "content": "hi"}]})
    adapter = _FakeAdapter(thread_id="T-42")
    adapter._command_policy = CommandAccessPolicy(admin_users={"admin"})
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    asyncio.run(
        botos._handle_handoff_command("telegram", _command_message("/handoff telegram"))
    )

    assert _replies(bot) == ["You are not permitted to run /handoff."]
    assert adapter.created == []


def test_handoff_chat_command_is_off_without_admin_users():
    from praisonai_bot.bots._commands import CommandAccessPolicy

    session = _FakeSession({"alice": [{"role": "user", "content": "hi"}]})
    adapter = _FakeAdapter(thread_id="T-42")
    adapter._command_policy = CommandAccessPolicy()
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    asyncio.run(
        botos._handle_handoff_command("telegram", _command_message("/handoff telegram"))
    )

    assert _replies(bot)[0].startswith("/handoff is off.")
    assert adapter.created == []


def test_handoff_chat_command_reads_policy_from_config_when_adapter_has_none():
    import types

    session = _FakeSession({"alice": [{"role": "user", "content": "hi"}]})
    adapter = _FakeAdapter(thread_id="T-42")
    del adapter._command_policy  # adapter without a built policy
    adapter.config = types.SimpleNamespace(admin_users="someone-else")
    bot = _FakeBot("telegram", adapter=adapter, session=session)
    botos = _make_botos(bot)

    asyncio.run(
        botos._handle_handoff_command("telegram", _command_message("/handoff telegram"))
    )

    assert _replies(bot) == ["You are not permitted to run /handoff."]
    assert adapter.created == []


def test_handoff_command_reaches_an_already_built_adapter():
    from praisonai_bot.bots import Bot

    class _CmdAdapter:
        def __init__(self):
            self._command_handlers = {}

        def on_command(self, name):
            def deco(func):
                self._command_handlers[name] = func
                return func
            return deco

    bot = Bot("telegram", token="x")
    bot._adapter = _CmdAdapter()  # as after BotOS has started the bot
    BotOS(bots=[bot])._wire_handoff_command()

    assert "handoff" in bot._adapter._command_handlers


if __name__ == "__main__":
    test_handoff_creates_thread_and_seeds_session()
    test_handoff_posts_seed_text_into_new_thread()
    test_handoff_unsupported_when_adapter_cannot_thread()
    test_handoff_no_route_for_unknown_platform()
    test_handoff_of_empty_session_still_creates_thread()
    print("all handoff tests passed")
