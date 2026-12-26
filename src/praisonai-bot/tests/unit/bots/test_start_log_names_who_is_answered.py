"""The start log says who gets an answer, as the message handler decides it."""

import pytest
import test_channel_access_settings as routes
from praisonaiagents.bots import BotConfig
from praisonai_bot.bots._channel_access import access_note
from praisonai_bot.bots._config_schema import ChannelConfigSchema
from test_channel_access_settings import _isolated_home  # noqa: F401 - autouse fixture

STRANGER = "15550009"
OPEN, DROPPED = "the bot answers everyone", ("NOBODY new", "SILENTLY DROPPED")
# The fixture's credentials make the gateway start other channels too: look at one.
def _open(caplog, platform):
    return caplog.text.count(f"{platform}: no setting limits who may write, so {OPEN}")


STARTS = [*routes.ROUTES, routes._single_bot_file]


@pytest.mark.parametrize("settings, note", [
    ({}, "everyone who can message it."),
    ({"blocklist": ["15550001"]}, "everyone who can message it, except users on the blocklist."),
    ({"owner_user_id": "15550001"}, "everyone who can message it."),
    ({"unknown_user_policy": "deny"}, ""),
    ({"unknown_user_policy": "pair"}, ""),
    ({"allowed_users": ["15550001"]}, ""),
    ({"allowed_users": "${UNSET_USERS}"}, ""),
])
@pytest.mark.parametrize("platform", ["whatsapp", "signal"])
@pytest.mark.parametrize("start", STARTS)
def test_the_log_agrees_with_the_message_handler(
        start, platform, settings, note, tmp_path, monkeypatch, caplog):
    bot = start(platform, {"token": "t", **settings}, tmp_path, monkeypatch)
    assert routes._reaches_agent(bot, STRANGER) is bool(note)
    if start is routes._started_as_relay:
        bot._session = None
        bot._ensure_session()  # a relay builds its session when it starts
    assert _open(caplog, platform) == bool(note)
    if note:
        assert f"{platform}: no setting limits who may write, so the bot answers {note}" in caplog.text
        assert not any(text in caplog.text for text in DROPPED)


@pytest.mark.parametrize("start", STARTS[:2])
@pytest.mark.parametrize("platform", ["telegram", "slack", "email"])
def test_channels_that_refuse_unknown_users_keep_their_text(
        start, platform, tmp_path, monkeypatch, caplog):
    start(platform, {"token": "t"}, tmp_path, monkeypatch)
    assert "NOBODY new" in caplog.text and not _open(caplog, platform)


@pytest.mark.parametrize("settings", [{}, {"allowed_users": ["1"], "unknown_user_policy": "deny"}])
@pytest.mark.parametrize("platform, text", [
    ("linear", "Every request with a valid signature reaches the agent."),
    ("webhook", "Every request with a valid signature reaches the agent."),
    ("local", "Whoever types in this terminal is answered."),
])
def test_channels_without_a_sender_check_say_so(
        platform, text, settings, tmp_path, monkeypatch, caplog):
    routes._started_by_gateway(platform, {"token": "t", **settings}, tmp_path, monkeypatch)
    assert caplog.text.count(f"{platform}: this channel does not check senders") == 1
    assert text in caplog.text and not any(t in caplog.text for t in DROPPED)


@pytest.mark.parametrize("channel", [
    {}, {"respond_to_all": False}, {"respond_to": ["15550001"]}, {"allowed_users": ["15550001"]},
    {"respond_to_groups": ["g1@g.us"]}, {"unknown_user_policy": "deny"},
    {"respond_to": ["15550001"], "respond_to_all": True}, {"blocklist": ["15550001"]},
    {"blocklist": ["15550001"], "respond_to_all": True},
])
def test_whatsapp_web_from_a_bot_file(channel, tmp_path, monkeypatch, caplog):
    bot = routes._started_by_cli("whatsapp", {"whatsapp_mode": "web", **channel}, tmp_path, monkeypatch)
    answered = routes._web_reaches_agent(bot, STRANGER)
    assert _open(caplog, "whatsapp") == answered
    assert not answered or not any(text in caplog.text for text in DROPPED)
    # ``doctor`` reads the same block.
    block = ChannelConfigSchema(platform="whatsapp", token="t", whatsapp_mode="web", **channel)
    assert (OPEN in access_note(block, "whatsapp")) is answered


@pytest.mark.parametrize("arguments, answered", [
    ({}, False), ({"respond_to_all": True}, True), ({"allowed_numbers": ["15550001"]}, False),
])
def test_whatsapp_web_in_python(arguments, answered, caplog):
    from praisonai_bot.bots import WhatsAppBot

    bot = WhatsAppBot(mode="web", config=BotConfig(), **arguments)
    assert routes._web_reaches_agent(bot, STRANGER) is answered
    assert _open(caplog, "whatsapp") == answered
