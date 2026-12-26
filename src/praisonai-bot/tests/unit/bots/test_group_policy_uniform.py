"""Issue #5962: one ``group_policy`` behaves identically on every channel."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from praisonaiagents.bots import BotConfig
from praisonaiagents.bots.admission import MentionFacts

from praisonai_bot.bots._group_policy import (
    decide_group_admission,
    effective_group_policy,
    record_passive_group_message,
)


def _cfg(**kw):
    return BotConfig(token="t", **kw)


@pytest.mark.parametrize(
    "policy,required,expected",
    [
        ("mention_only", True, "mention_only"),
        ("mention_only", False, "respond_all"),  # legacy mention_required=False
        ("observe", False, "observe"),  # gateway derives mention_required=False
        ("command_only", False, "command_only"),
        ("bogus", True, "mention_only"),
        ("bogus", False, "respond_all"),
    ],
)
def test_effective_group_policy(policy, required, expected):
    cfg = _cfg(mention_required=required)
    cfg.group_policy = policy
    assert effective_group_policy(cfg) == expected


def test_observe_records_unmentioned_and_runs_on_reply():
    cfg = _cfg(group_policy="observe", mention_required=False)
    d = decide_group_admission(cfg, chat_type="group", mention=MentionFacts())
    assert not d.admit and d.observe
    d = decide_group_admission(cfg, chat_type="group", mention=MentionFacts(reply_to_bot=True))
    assert d.admit


def test_command_only_and_dm():
    cfg = _cfg(group_policy="command_only")
    assert not decide_group_admission(cfg, chat_type="group", mention=MentionFacts(explicit=True)).admit
    assert decide_group_admission(cfg, chat_type="group", mention=MentionFacts(), is_command=True).admit
    assert decide_group_admission(cfg, chat_type="dm", mention=MentionFacts()).admit


def test_record_passive_group_message_routes_fields():
    bot = SimpleNamespace(_session=MagicMock(), config=_cfg())
    msg = SimpleNamespace(
        content="hi",
        sender=SimpleNamespace(user_id="u1", display_name="Ann"),
        channel=SimpleNamespace(channel_id="c1"),
        thread_id="t1",
    )
    record_passive_group_message(bot, msg)
    args, kwargs = bot._session.record_passive.call_args
    assert args == ("u1", "hi")
    assert kwargs["chat_id"] == "c1" and kwargs["thread_id"] == "t1"


def test_discord_is_reply_to_bot():
    from praisonai_bot.bots.discord import DiscordBot

    bot = DiscordBot.__new__(DiscordBot)
    bot._client = SimpleNamespace(user=SimpleNamespace(id=42))
    reply = SimpleNamespace(reference=SimpleNamespace(resolved=SimpleNamespace(author=SimpleNamespace(id=42))))
    other = SimpleNamespace(reference=SimpleNamespace(resolved=SimpleNamespace(author=SimpleNamespace(id=7))))
    assert bot._is_reply_to_bot(reply) is True
    assert bot._is_reply_to_bot(other) is False
    assert bot._is_reply_to_bot(SimpleNamespace(reference=None)) is False


# --- Slack adapter: app_mention + slash-text honour group_policy -----------


def _slack_handlers(monkeypatch, policy):
    """Start a SlackBot against stub slack_bolt modules; return event handlers."""
    import asyncio
    import sys
    from unittest.mock import AsyncMock

    from praisonai_bot.bots.slack import SlackBot

    events = {}

    class _App:
        def __init__(self, *a, **k):
            pass

        def event(self, name):
            def deco(fn):
                events[name] = fn
                return fn
            return deco

        def __getattr__(self, _name):
            return lambda *a, **k: (lambda fn: fn)

    client = MagicMock()
    client.auth_test = AsyncMock(return_value={"user_id": "UBOT", "user": "bot"})
    stubs = {
        "slack_bolt": MagicMock(),
        "slack_bolt.async_app": SimpleNamespace(AsyncApp=_App),
        "slack_bolt.adapter": MagicMock(),
        "slack_bolt.adapter.socket_mode": MagicMock(),
        "slack_bolt.adapter.socket_mode.async_handler": MagicMock(),
        "slack_sdk": MagicMock(),
        "slack_sdk.web": MagicMock(),
        "slack_sdk.web.async_client": SimpleNamespace(AsyncWebClient=lambda **k: client),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    cfg = _cfg(group_policy=policy, allowed_users=["U1"])
    bot = SlackBot(token="t", agent=MagicMock(), config=cfg)
    asyncio.run(bot.start())
    bot._session = MagicMock()
    bot._session.chat = AsyncMock(return_value="ok")
    bot._maybe_stream_reply = AsyncMock(return_value=None)
    bot._send_response_with_media = AsyncMock()
    return bot, events


def _run(handler, event):
    import asyncio
    from unittest.mock import AsyncMock

    asyncio.run(handler(event, AsyncMock()))


def test_slack_app_mention_respects_command_only(monkeypatch):
    bot, events = _slack_handlers(monkeypatch, "command_only")
    _run(events["app_mention"], {"user": "U1", "channel": "C1", "ts": "1.0", "text": "<@UBOT> hello"})
    bot._session.chat.assert_not_called()


def test_slack_app_mention_runs_under_mention_only(monkeypatch):
    bot, events = _slack_handlers(monkeypatch, "mention_only")
    _run(events["app_mention"], {"user": "U1", "channel": "C1", "ts": "1.0", "text": "<@UBOT> hello"})
    bot._session.chat.assert_called_once()


def test_slack_unhandled_slash_text_is_a_command(monkeypatch):
    from unittest.mock import AsyncMock

    bot, events = _slack_handlers(monkeypatch, "command_only")
    bot._debouncer.debounce = AsyncMock()
    _run(events["message"], {"user": "U1", "channel": "C1", "channel_type": "channel", "ts": "1.0", "text": "/deploy prod"})
    bot._debouncer.debounce.assert_not_awaited()
    bot._session.chat.assert_called_once()


@pytest.mark.parametrize("listeners, prompts", [
    (("app_mention", "message"), ["one\ntwo"]),
    (("message", "app_mention"), ["one\ntwo"]),
    (("app_mention",), ["one", "two"]),
])
def test_slack_answers_a_mention_once_with_debounce(monkeypatch, listeners, prompts):
    """Slack sends a mention as two events, or as one when only that is subscribed."""
    import asyncio
    from unittest.mock import AsyncMock

    from praisonai_bot.bots._debounce import InboundDebouncer

    bot, events = _slack_handlers(monkeypatch, "mention_only")
    bot.config.debounce_ms = 40
    bot._debouncer = InboundDebouncer(debounce_ms=40)
    ids = set()

    async def chat(agent, user_id, text, message_id="", **kwargs):
        # The session answers each id once.
        if message_id not in ids:
            ids.add(message_id)
            seen.append(text)
        return "ok"

    seen, bot._session.chat = [], chat

    async def burst():
        await asyncio.gather(*(
            events[listener]({"user": "U1", "channel": "C1", "channel_type": "channel",
                              "ts": ts, "text": f"<@UBOT> {text}"}, AsyncMock())
            for ts, text in (("1.0", "one"), ("2.0", "two")) for listener in listeners))

    asyncio.run(burst())
    assert seen == prompts


@pytest.mark.parametrize(
    "other_route",
    [{"channel": "C2", "thread_ts": "10.0"}, {"channel": "C1", "thread_ts": "20.0"}],
    ids=["different-channel", "different-thread"],
)
def test_slack_debounce_isolates_conversations_and_clears_ack(monkeypatch, other_route):
    import asyncio
    from unittest.mock import AsyncMock

    from praisonai_bot.bots._ack import AckReactor
    from praisonai_bot.bots._debounce import InboundDebouncer

    bot, events = _slack_handlers(monkeypatch, "respond_all")
    bot._debouncer = InboundDebouncer(debounce_ms=40)
    bot._ack = AckReactor(ack_emoji="👀", done_emoji="👍", scope="all")
    bot._client.reactions_add = AsyncMock()
    bot._client.reactions_remove = AsyncMock()
    should_reply = AsyncMock()
    base = {"user": "U1", "channel": "C1", "channel_type": "channel", "thread_ts": "10.0"}
    messages = [
        {**base, "ts": "10.1", "text": "first"},
        {**base, "ts": "10.2", "text": "second"},
        {**base, **other_route, "ts": "20.1", "text": "another conversation"},
    ]

    async def dispatch():
        await asyncio.gather(*(events["message"](m, should_reply) for m in messages))

    asyncio.run(dispatch())

    turns = {
        (call.kwargs["chat_id"], call.kwargs["thread_id"]): call.args[2]
        for call in bot._session.chat.await_args_list
    }
    assert turns == {
        ("C1", "10.0"): "first\nsecond",
        (other_route["channel"], other_route["thread_ts"]): "another conversation",
    }
    assert bot._session.chat.await_count == bot._send_response_with_media.await_count == 2
    bot._client.reactions_add.assert_any_await(channel="C1", timestamp="10.1", name="eyes")
    assert {call.kwargs["name"] for call in bot._client.reactions_add.await_args_list} == {"eyes", "+1"}
    bot._client.reactions_remove.assert_any_await(channel="C1", timestamp="10.1", name="eyes")


@pytest.mark.parametrize("listener", ["message", "app_mention"])
@pytest.mark.parametrize("is_bot", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_slack_turn_failure_notice_only_replies_to_humans(
    monkeypatch, tmp_path, listener, is_bot, fails,
):
    import asyncio
    from unittest.mock import AsyncMock

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    bot, events = _slack_handlers(monkeypatch, "respond_all")
    bot.config.allow_bots = True
    bot._self_bot_id = "BSELF"
    bot._debouncer.debounce = AsyncMock(return_value=SimpleNamespace(final="hello"))
    if fails:
        bot._session.chat.side_effect = RuntimeError("offline agent")
    event = {
        "user": "U1", "channel": "C1", "channel_type": "im",
        "ts": "1.0", "text": "<@UBOT> hello",
    }
    if is_bot:
        event["bot_id"] = "BPEER"
    say = AsyncMock()
    asyncio.run(events[listener](event, say))
    bot._session.chat.assert_awaited_once()
    if fails:
        bot._send_response_with_media.assert_not_awaited()
        assert say.await_count == int(not is_bot)
        if not is_bot:
            assert say.await_args.kwargs["thread_ts"] == "1.0"
    else:
        bot._send_response_with_media.assert_awaited_once()
        say.assert_not_awaited()
