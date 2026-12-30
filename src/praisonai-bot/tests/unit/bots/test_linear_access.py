"""Linear answers the people its access settings admit."""

import asyncio

import pytest

from praisonai_bot.bots._channel_access import access_note, channel_access_kwargs, pairing_note
from praisonai_bot.bots.linear import LinearBot
from praisonaiagents.bots import BotConfig

ISSUE = {"id": "issue-1", "identifier": "ENG-7", "title": "t", "team": {"id": "team-1", "key": "ENG"}}


def _asked_by(settings, **session):
    """The user ids whose turn reaches the agent."""
    bot = LinearBot(token="t", agent=object(), config=BotConfig(token="t", **channel_access_kwargs(settings)))
    turns = []

    async def chat(agent, user_id, text, **_kwargs):
        turns.append(user_id)

    bot._session_mgr.chat = chat
    body = {"action": "create", "data": {"id": "s1", "issue": ISSUE, **session}}
    asyncio.run(bot._process_webhook("AgentSession", body))
    return turns


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.mark.parametrize("creator", [{"creatorId": "u1"}, {"creator": {"id": "u1", "name": "Ann"}}])
@pytest.mark.parametrize("settings, admitted", [
    ({}, True),
    ({"allowed_users": ["u1"]}, True),
    ({"allowed_users": ["linear:U1"]}, True),
    ({"allowed_users": ["u2"]}, False),
    ({"allowed_users": ["u2"], "owner_user_id": "u1"}, True),
    ({"unknown_user_policy": "deny"}, False),
    ({"unknown_user_policy": "pair"}, False),
    ({"unknown_user_policy": "allow"}, True),
    ({"blocklist": ["u1"]}, False),
    ({"allowed_channels": ["ENG"]}, True),
    ({"allowed_channels": ["issue-1"]}, True),
    ({"allowed_channels": ["OPS"]}, False),
])
def test_the_creator_of_a_session_is_checked(creator, settings, admitted):
    assert _asked_by(settings, **creator) == (["u1"] if admitted else [])


@pytest.mark.parametrize("key, admitted", [("ENG", True), ("OPS", False)])
def test_the_team_is_read_from_the_issue_name_when_the_event_has_no_team(key, admitted):
    issue = {name: value for name, value in ISSUE.items() if name != "team"}
    asked = _asked_by({"allowed_channels": [key]}, creatorId="u1", issue=issue)
    assert asked == (["u1"] if admitted else [])


@pytest.mark.parametrize("settings, admitted", [({}, True), ({"allowed_users": ["u1"]}, False)])
def test_a_session_without_a_creator_needs_an_open_channel(settings, admitted):
    assert _asked_by(settings) == (["linear-system"] if admitted else [])


def test_an_issue_without_a_name_is_answered_on_an_open_channel():
    assert _asked_by({}, creatorId="u1", issue={"title": "t"}) == ["u1"]
    assert _asked_by({"allowed_channels": ["ENG"]}, creatorId="u1", issue={"title": "t"}) == []


def test_the_notes_say_who_is_answered():
    assert "pair" not in access_note(BotConfig(token="t"), "linear")
    assert "answers everyone who can message it" in access_note(BotConfig(token="t"), "linear")
    listed = BotConfig(token="t", allowed_users=["u1"])
    assert not access_note(listed, "linear")
    pair = BotConfig(token="t", unknown_user_policy="pair")
    assert "cannot send pairing codes" in pairing_note(pair, "linear")


@pytest.mark.parametrize("settings, user, admitted", [
    ({"allowed_channels": ["ENG"], "allowed_users": ["u1"]}, "u1", True),
    ({"allowed_channels": ["ENG"], "allowed_users": ["u2"]}, "u1", False),
    ({"allowed_channels": ["OPS"], "allowed_users": ["u1"]}, "u1", False),
    ({"allowed_channels": ["ENG"], "blocklist": ["u1"]}, "u1", False),
    ({"allowed_channels": ["ENG"], "unknown_user_policy": "deny"}, "u1", False),
    ({"allowed_channels": ["ENG-7"]}, "u1", True),
    ({"allowed_channels": ["team-1"]}, "u1", True),
])
def test_a_team_and_a_user_are_both_checked(settings, user, admitted):
    assert _asked_by(settings, creatorId=user) == ([user] if admitted else [])


@pytest.mark.parametrize("settings, admitted", [
    ({}, True), ({"allowed_users": ["u1"]}, True), ({"allowed_users": ["u2"]}, False),
    ({"blocklist": ["u1"]}, False), ({"unknown_user_policy": "deny"}, False), ({"allowed_channels": ["OPS"]}, False),
])
def test_bot_start_applies_the_access_settings(settings, admitted, tmp_path, monkeypatch):
    import yaml

    from praisonai_bot.cli.features import bots_cli

    started = []
    monkeypatch.setattr(bots_cli, "_run_bot", started.append)
    path = tmp_path / "bot.yaml"
    path.write_text(yaml.safe_dump({"agent": {"name": "a", "instructions": "hi"},
                                    "channels": {"linear": {"token": "t", "signing_secret": "s", **settings}}}))
    bots_cli.BotHandler().start_from_config(str(path))
    bot = started[0]
    bot = bot._build_adapter() if hasattr(bot, "_build_adapter") else bot
    assert bot._is_admitted("u1", ISSUE) is admitted


@pytest.mark.parametrize("cancel", [False, True])
def test_the_hooks_see_a_comment_before_it_is_posted(monkeypatch, cancel):
    bot, posted, sent = LinearBot(token="t", agent=object(), config=BotConfig(token="t")), [], []

    async def chat(*_args, **_kwargs):
        return "answer"

    async def post(issue_id, comment, session_id=None):
        posted.append((issue_id, comment))

    bot._session_mgr.chat, bot._send_comment = chat, post
    monkeypatch.setattr(bot, "fire_message_sending", lambda _channel, content, *_a, **_kw: {
        "content": f"checked {content}", "cancel": cancel})
    monkeypatch.setattr(bot, "fire_message_sent", lambda _channel, content, *_a, **_kw: sent.append(content))
    body = {"action": "create", "data": {"id": "s1", "issue": ISSUE, "creatorId": "u1"}}
    asyncio.run(bot._process_webhook("AgentSession", body))
    assert posted == ([] if cancel else [("issue-1", "checked answer")])
    assert sent == ([] if cancel else ["checked answer"])
