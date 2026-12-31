"""Who a WhatsApp bot answers, from ``--respond-to`` and the channel block, in both modes."""

import pytest
import test_channel_access_settings as routes
from praisonaiagents.bots import BotConfig
from test_channel_access_settings import _isolated_home  # noqa: F401 - autouse fixture
from typer.testing import CliRunner

LISTED, OTHER, GROUP = "15550001", "15550009", "120363@g.us"


def _answered(bot, web):
    send = routes._web_reaches_agent if web else routes._reaches_agent
    return [sender for sender in (LISTED, OTHER) if send(bot, sender)]


def _by_command(args, monkeypatch):
    from praisonai_bot.cli.commands.bot import app
    from praisonai_bot.cli.features import bots_cli

    started = []
    monkeypatch.setattr(bots_cli, "_run_bot", started.append)
    monkeypatch.setattr(bots_cli.BotHandler, "_load_agent", lambda *a, **k: None)
    result = CliRunner().invoke(app, ["whatsapp", "--token", "t", "--phone-id", "1", *args])
    assert result.exit_code == 0, result.output
    return started[0]


@pytest.mark.parametrize("args, cloud, web", [
    ([], [LISTED, OTHER], []),
    (["--respond-to", "+1 555-0001,+1 555-0002"], [LISTED], [LISTED]),
    (["--respond-to", ""], [], []),  # an unset shell variable
    (["--respond-to-all"], [LISTED, OTHER], [LISTED, OTHER]),
    (["--respond-to", LISTED, "--respond-to-all"], [LISTED, OTHER], [LISTED, OTHER]),
])
@pytest.mark.parametrize("mode", ["cloud", "web"])
def test_the_command_line_names_who_is_answered(mode, args, cloud, web, monkeypatch):
    bot = _by_command(["--mode", mode, *args], monkeypatch)
    assert _answered(bot, mode == "web") == (web if mode == "web" else cloud)


@pytest.mark.parametrize("channel, cloud, web", [
    ({"respond_to": ["+1 555-0001"]}, [LISTED], [LISTED]),
    ({"respond_to": "+1 555-0001, 15550002"}, [LISTED], [LISTED]),
    ({"respond_to": 15550001}, [LISTED], [LISTED]),
    ({"allowed_numbers": [LISTED]}, [LISTED], [LISTED]),
    ({"respond_to": "${UNSET_NUMBERS}"}, [], []),
    ({"respond_to": []}, [LISTED, OTHER], []),  # as ``allowed_users: []``
    ({"respond_to": ["15550002"], "allowed_users": [LISTED]}, [LISTED], [LISTED]),
    ({"respond_to": [LISTED], "respond_to_all": True}, [LISTED, OTHER], [LISTED, OTHER]),
    ({"allowed_users": [LISTED], "respond_to_all": True}, [LISTED], [LISTED]),
    ({"respond_to_all": True}, [LISTED, OTHER], [LISTED, OTHER]),
])
@pytest.mark.parametrize("mode", ["cloud", "web"])
@pytest.mark.parametrize("single", [False, True])
def test_a_bot_file_names_who_is_answered(
        single, mode, channel, cloud, web, tmp_path, monkeypatch):
    if single and (mode == "web" or "allowed_numbers" in channel):
        pytest.skip("set under channels.whatsapp only")
    bot = routes._started_by_cli(
        "whatsapp", {"token": "t", "whatsapp_mode": mode, **channel}, tmp_path, monkeypatch,
        single=single)
    assert _answered(bot, mode == "web") == (web if mode == "web" else cloud)


@pytest.mark.parametrize("channel", [
    {"respond_to_all": False}, {"respond_to_all": "no"}, {"respond_to_groups": [GROUP]},
    {"allowed_groups": GROUP},
])
def test_a_web_channel_that_is_limited_does_not_answer_everyone(channel, tmp_path, monkeypatch):
    bot = routes._started_by_cli(
        "whatsapp", {"whatsapp_mode": "web", **channel}, tmp_path, monkeypatch)
    assert _answered(bot, True) == []
    groups = "respond_to_all" not in channel
    assert routes._web_reaches_agent(bot, OTHER, chat=GROUP) is groups
    assert not routes._web_reaches_agent(bot, OTHER, chat="999@g.us")


ACCOUNT = "15557777"


@pytest.mark.parametrize("settings, stranger, group", [
    ({}, False, False),
    ({"allowed_users": []}, False, False),
    ({"allowed_channels": []}, False, False),
    ({"allowed_channels": [" "]}, False, False),
    ({"allowed_channels": ["${UNSET_CHAT}"]}, False, False),
    ({"owner_user_id": LISTED}, False, False),
    ({"respond_to_all": False}, False, False),
    ({"respond_to_all": "${UNSET_ANSWER}"}, False, False),
    ({"allowed_users": [LISTED]}, False, False),
    ({"unknown_user_policy": "deny"}, False, False),
    ({"unknown_user_policy": "pair"}, False, False),
    ({"allowed_channels": [GROUP]}, False, True),
    ({"allowed_channels": [GROUP], "owner_user_id": ACCOUNT}, False, True),
    ({"respond_to_all": ["15550001"]}, False, False),
    ({"respond_to_all": True}, True, True),
    ({"respond_to_all": "yes"}, True, True),
])
@pytest.mark.parametrize("start", [
    routes._started_by_cli, routes._started_by_botos, routes._started_by_bot_class])
def test_web_mode_answers_the_account_and_whom_the_settings_name(
        start, settings, stranger, group, tmp_path, monkeypatch):
    mode = "whatsapp_mode" if start is routes._started_by_cli else "mode"
    bot = start("whatsapp", {mode: "web", **settings}, tmp_path, monkeypatch)
    assert routes._web_reaches_agent(bot, OTHER) is stranger
    assert routes._web_reaches_agent(bot, OTHER, chat=GROUP) is group
    assert routes._web_reaches_agent(bot, ACCOUNT, from_me=True)  # its chat with itself
    # What it writes to somebody else starts a turn only where everyone is answered.
    friend = f"{OTHER}@s.whatsapp.net"
    assert routes._web_reaches_agent(bot, ACCOUNT, chat=friend, from_me=True) is stranger
    if settings.get("owner_user_id") == LISTED:
        assert routes._web_reaches_agent(bot, LISTED)


def test_the_account_itself_can_be_on_the_blocklist():
    from praisonai_bot.bots import WhatsAppBot

    bot = WhatsAppBot(mode="web", respond_to_all=True,
                      config=BotConfig(metadata={"blocklist": [ACCOUNT]}))
    assert routes._web_reaches_agent(bot, OTHER)
    assert not routes._web_reaches_agent(bot, ACCOUNT, chat=f"{OTHER}@s.whatsapp.net", from_me=True)


@pytest.mark.parametrize("start", [
    routes._started_by_cli, routes._started_by_botos, routes._started_by_bot_class])
def test_web_mode_answers_everyone_when_the_policy_says_so(start, tmp_path, monkeypatch):
    mode = "whatsapp_mode" if start is routes._started_by_cli else "mode"
    bot = start("whatsapp", {mode: "web", "unknown_user_policy": "allow"}, tmp_path, monkeypatch)
    assert _answered(bot, True) == [LISTED, OTHER]
    assert routes._web_reaches_agent(bot, ACCOUNT, from_me=True)
    # In groups too from a bot file; elsewhere the policy is about direct messages.
    assert routes._web_reaches_agent(bot, OTHER, chat=GROUP) is (start is routes._started_by_cli)


def test_respond_to_adds_to_the_given_config():
    from praisonai_bot.bots import WhatsAppBot

    given = BotConfig(token="t", allowed_users=["15550002"])
    bot = WhatsAppBot(token="t", config=given, allowed_numbers=[LISTED])
    assert bot.config.allowed_users == ["15550002", LISTED]
    assert given.allowed_users == ["15550002"]


def test_groups_in_cloud_mode_are_reported(caplog):
    from praisonai_bot.bots import WhatsAppBot

    WhatsAppBot(token="t", allowed_groups=[GROUP])
    assert "apply to Web mode only" in caplog.text


@pytest.mark.parametrize("start", routes.ROUTES)
@pytest.mark.parametrize("channel, answered", [
    ({"respond_to": [LISTED]}, [LISTED]),
    ({"allowed_numbers": f"{LISTED}, 15550002"}, [LISTED]),
    ({"respond_to": [LISTED], "respond_to_all": "false"}, [LISTED]),
    ({"respond_to": [LISTED], "respond_to_all": True}, [LISTED, OTHER]),
])
def test_every_start_route_applies_them(start, channel, answered, tmp_path, monkeypatch):
    if start is routes._started_as_relay:
        pytest.skip("a relayed channel has no WhatsApp adapter")
    bot = start("whatsapp", {"token": "t", **channel}, tmp_path, monkeypatch)
    assert _answered(bot, False) == answered
