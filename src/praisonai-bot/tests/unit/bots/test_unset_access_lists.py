"""A blocklist or allowed_channels that is written but names nobody still limits the bot."""

from types import SimpleNamespace

import pytest
import test_channel_access_settings as routes
from test_channel_access_settings import _isolated_home  # noqa: F401 - autouse fixture

ALLOW = {"token": "t", "unknown_user_policy": "allow"}


def _answers(bot, sender="15550009", chat="c1"):
    from praisonai_bot.bots._unknown_user import is_sender_allowed

    if bot.platform in ("whatsapp", "signal"):
        return routes._reaches_agent(bot, sender)
    return is_sender_allowed(bot, sender, chat)


STARTS = [routes._started_by_gateway, routes._started_by_cli, routes._started_by_botos,
          routes._single_bot_file]


@pytest.mark.parametrize("platform", ["telegram", "whatsapp", "signal", "email"])
@pytest.mark.parametrize("start", STARTS)
@pytest.mark.parametrize("key, text", [
    ("blocklist", "blocklist is set but names nobody"),
    ("allowed_channels", "allowed_channels is set but names no chat"),
])
@pytest.mark.parametrize("value, answered", [
    ("${UNSET_LIST}", False), (["${UNSET_LIST}"], False), ("", False),
    ([], True),
])
def test_a_list_from_an_unset_variable(
        start, platform, key, text, value, answered, tmp_path, monkeypatch, caplog):
    bot = start(platform, {**ALLOW, key: value}, tmp_path, monkeypatch)
    assert _answers(bot) is answered
    assert caplog.text.count(text) == (not answered)
    assert "EVERYONE" not in caplog.text or answered or start is routes._started_by_botos


@pytest.mark.parametrize("start", STARTS[:2])
def test_listed_and_paired_users_and_the_owner_stay(start, tmp_path, monkeypatch):
    bot = start("whatsapp", {
        **ALLOW, "blocklist": "${UNSET_LIST}", "allowed_channels": "${UNSET_LIST}",
        "allowed_users": ["15550001"], "owner_user_id": "15550002",
    }, tmp_path, monkeypatch)
    bot._pairing_store = SimpleNamespace(is_paired=lambda uid, _: uid.endswith("0003"))
    assert [n for n in "1234" if _answers(bot, f"1555000{n}")] == ["1", "2", "3"]


@pytest.mark.parametrize("start", STARTS[:2])
def test_an_access_group_without_members_blocks_nobody(start, tmp_path, monkeypatch, caplog):
    bot = start("whatsapp", {**ALLOW, "blocklist": ["group:staff"]}, tmp_path, monkeypatch)
    assert _answers(bot) and "names nobody" not in caplog.text


@pytest.mark.parametrize("policy", ["pair", "deny"])
def test_a_stricter_policy_is_kept(policy):
    from praisonai_bot.bots._channel_access import written_policy

    assert written_policy({"unknown_user_policy": policy, "blocklist": ""}) == policy
