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
