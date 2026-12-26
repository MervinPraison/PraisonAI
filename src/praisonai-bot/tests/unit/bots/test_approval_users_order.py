"""Who may answer a shell approval, and what a list that names nobody means."""

import asyncio
import logging
from types import SimpleNamespace

import pytest

from praisonai_bot.bots._defaults import enable_shell_tools
from praisonaiagents.approval.backends import CallbackBackend
from praisonaiagents.approval.protocols import ApprovalRequest
from praisonaiagents.bots.config import BotConfig

CHANNELS = ["telegram", "slack", "discord"]
ENV = {"telegram": "TELEGRAM_APPROVERS", "slack": "SLACK_APPROVERS",
       "discord": "DISCORD_APPROVERS", "http": "HTTP_APPROVERS", "webhook": "WEBHOOK_APPROVERS"}
CHAT_ENV = {"telegram": "TELEGRAM_CHAT_ID", "slack": "SLACK_APPROVAL_CHANNEL",
            "discord": "DISCORD_APPROVAL_CHANNEL"}
ACCESS = {"owner_user_id": "1", "admin_users": ["2"], "allowed_users": ["3"]}


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    for name in (*ENV.values(), *CHAT_ENV.values(), "UNSET_LIST", "APPROVAL_WEBHOOK_URL"):
        monkeypatch.delenv(name, raising=False)


def _wire(channel, ch_cfg, config=None):
    agent = SimpleNamespace(name=None, tools=[], instructions="")
    enable_shell_tools(agent, config or BotConfig(token="t"), {
        "allow_shell": True, "auto_approve_shell": False, "approval_channel": "C1",
        "token": "t", **ch_cfg}, channel_type=channel)
    return agent._approval_backend


def _approvers(backend):
    return getattr(backend, "_allowed_actors", None) or getattr(backend, "_allowed_approvers", None)


def _request(tool="execute_command"):
    return ApprovalRequest(tool_name=tool, arguments={"command": "ls"}, risk_level="critical")


@pytest.mark.parametrize("channel", CHANNELS)
@pytest.mark.parametrize("dropped, expected", [
    ((), {"9"}),
    (("approval_users",), {"1"}),
    (("approval_users", "owner_user_id"), {"2"}),
    (("approval_users", "owner_user_id", "admin_users"), {"3"}),
])
def test_the_first_setting_that_names_somebody_decides(channel, dropped, expected):
    from praisonai_bot.bots._channel_access import channel_access_kwargs

    cfg = {k: v for k, v in {"approval_users": "9", **ACCESS}.items() if k not in dropped}
    config = BotConfig(token="t", **channel_access_kwargs(cfg))
    # The gateway passes the settings in the config, the offline check in the channel block.
    only_shell = {k: v for k, v in cfg.items() if k == "approval_users"}
    assert _approvers(_wire(channel, only_shell, config)) == expected
    assert _approvers(_wire(channel, cfg)) == expected


@pytest.mark.parametrize("channel", CHANNELS)
def test_the_environment_list_comes_before_the_owner(channel, monkeypatch):
    monkeypatch.setenv(ENV[channel], "7, 8")
    assert _approvers(_wire(channel, {**ACCESS, "approval_users": "9"})) == {"9"}
    assert _approvers(_wire(channel, ACCESS)) == {"7", "8"}
    monkeypatch.setenv(ENV[channel], "")
    assert _approvers(_wire(channel, ACCESS)) == {"1"}


@pytest.mark.parametrize("channel", CHANNELS)
@pytest.mark.parametrize("value", ["", "${UNSET_LIST}", ["${UNSET_LIST}"], [""], [], " , "])
def test_an_unset_variable_names_nobody(channel, value, caplog):
    with caplog.at_level(logging.WARNING):
        assert _approvers(_wire(channel, {**ACCESS, "approval_users": value})) == {"1"}
    assert ("approval_users" in caplog.text) == (value != [])  # [] counts as not written
    caplog.clear()
    empty = {key: value for key in ("approval_users", *ACCESS)}
    with caplog.at_level(logging.WARNING):
        backend = _wire(channel, empty)
    assert isinstance(backend, CallbackBackend)  # it asks nobody, so nothing is sent
    assert backend.request_approval_sync(_request()).approved is False
    assert "approval_users" in caplog.text


@pytest.mark.parametrize("channel", CHANNELS)
@pytest.mark.parametrize("tool", ["execute_command", "delete_file"])
def test_nobody_known_is_refused_and_logged_at_start(channel, tool, caplog):
    with caplog.at_level(logging.WARNING):
        backend = _wire(channel, {})
    assert channel in caplog.text and "approval_users" in caplog.text
    assert isinstance(backend, CallbackBackend)
    for decision in (backend.request_approval_sync(_request(tool)),
                     asyncio.run(backend.request_approval(_request(tool)))):
        assert decision.approved is False
        assert "approval_users" in decision.reason


@pytest.mark.parametrize("channel", CHANNELS)
def test_ids_are_read_in_every_form(channel):
    assert _approvers(_wire(channel, {"approval_users": 9})) == {"9"}
    assert _approvers(_wire(channel, {"approval_users": [f"{channel}:9", "8, 7"]})) == {"9", "8", "7"}
    assert _approvers(_wire(channel, {"owner_user_id": f"{channel}:1"})) == {"1"}
    assert _approvers(_wire(channel, {"allowed_users": ["3"], "allowlist": ["4"]})) == {"3", "4"}


@pytest.mark.parametrize("channel", CHANNELS)
def test_a_blocked_user_does_not_answer(channel):
    config = BotConfig(token="t", allowed_users=["3", "4"], metadata={"blocklist": ["4"]})
    assert _approvers(_wire(channel, {}, config)) == {"3"}
    assert _approvers(_wire(channel, {"approval_users": ["4", "9"]}, config)) == {"9"}
    # When every approver is blocked, the decision stays with that setting.
    assert isinstance(_wire(channel, {"approval_users": "4"}, config), CallbackBackend)


@pytest.mark.parametrize("from_env", [False, True])
@pytest.mark.parametrize("channel, chat, own", [
    ("telegram", "42", True), ("slack", "U0ABC", True), ("slack", "W0ABC", True),
    ("telegram", "-10042", False), ("telegram", "@ops", False),
    ("slack", "C0ABC", False), ("slack", "D0ABC", False), ("slack", "#ops", False),
    ("discord", "42", False),
])
def test_the_person_whose_own_chat_is_asked_may_answer(channel, chat, own, from_env, monkeypatch, caplog):
    if from_env:
        monkeypatch.setenv(CHAT_ENV[channel], chat)
    cfg = {"approval_channel": None if from_env else chat}
    assert _approvers(_wire(channel, {**cfg, "allowed_users": ["3"]})) == ({chat} if own else {"3"})
    assert _approvers(_wire(channel, {**cfg, "admin_users": ["2"]})) == ({chat} if own else {"2"})
    assert isinstance(_wire(channel, cfg), CallbackBackend) is not own
    assert "own chat" not in caplog.text
    assert _approvers(_wire(channel, {**cfg, "approval_users": ["9"]})) == {"9"}
    assert ("own chat" in caplog.text) is own  # that person sees the question, but may not answer


@pytest.mark.parametrize("channel", CHANNELS)
def test_a_refused_command_does_not_run(channel, tmp_path):
    from praisonaiagents import Agent

    agent = Agent(name=f"refused-{channel}", instructions="x")
    enable_shell_tools(agent, BotConfig(token="t"), {
        "allow_shell": True, "auto_approve_shell": False, "approval_channel": "C1"},
        channel_type=channel)
    assert isinstance(agent._approval_backend, CallbackBackend)
    result = agent.execute_tool("execute_command", {"command": f"touch {tmp_path / 'ran'}"})
    assert "approval_users" in str(result)
    assert not (tmp_path / "ran").exists()


@pytest.mark.parametrize("channel", CHANNELS)
@pytest.mark.parametrize("elsewhere, backend", [
    ({"approval_channel": None}, "GatewayApprovalBackend"),
    ({"approval_mode": "gateway"}, "GatewayApprovalBackend"),
    ({"approval_mode": "http"}, "HTTPApproval"),
    ({"approval_webhook_url": "http://127.0.0.1:9"}, "WebhookApproval"),
])
def test_approvals_that_are_not_asked_in_a_chat(channel, elsewhere, backend, caplog):
    with caplog.at_level(logging.INFO):
        assert type(_wire(channel, elsewhere)).__name__ == backend
        assert "approval_users" not in caplog.text
        assert type(_wire(channel, {**elsewhere, "approval_users": "9"})).__name__ == backend
    assert f"approval_users of the {channel} channel is not used" in caplog.text
    assert "are answered by" not in caplog.text


@pytest.mark.parametrize("cfg, used", [
    ({"approval_mode": "gateway"}, True),
    ({"approval_channel": None}, True),
    ({"approval_users": "9"}, False),
    ({"approval_mode": "http"}, False),
    ({"approval_webhook_url": "http://127.0.0.1:9"}, False),
])
def test_a_notify_url_that_is_not_used_is_logged(cfg, used, caplog):
    with caplog.at_level(logging.WARNING):
        backend = _wire("telegram", {**cfg, "approval_notify_url": "http://127.0.0.1:9/push"})
    assert (getattr(backend, "_notify_url", None) == "http://127.0.0.1:9/push") is used
    assert ("approval_notify_url of the telegram channel is not used" in caplog.text) is not used


@pytest.mark.parametrize("channel", CHANNELS)
def test_the_log_names_the_setting_that_decides(channel, caplog):
    with caplog.at_level(logging.INFO):
        _wire(channel, {"admin_users": ["2"], "allowed_users": ["3"]})
        assert f"Approvals on the {channel} channel are answered by: admin_users" in caplog.text
        assert isinstance(_wire(channel, {**ACCESS, "approval_users": "@maria"}), CallbackBackend)
    assert "cannot match anyone: @maria" in caplog.text


def _backend(name, **kwargs):
    from praisonai_bot import bots

    return {
        "telegram": lambda: bots.TelegramApproval(token="t", chat_id="1", **kwargs),
        "slack": lambda: bots.SlackApproval(token="t", channel="C1", **kwargs),
        "discord": lambda: bots.DiscordApproval(token="t", channel_id="1", **kwargs),
        "http": lambda: bots.HTTPApproval(**kwargs),
        "webhook": lambda: bots.WebhookApproval(webhook_url="http://127.0.0.1:9", **kwargs),
    }[name]()


@pytest.mark.parametrize("name", ENV)
@pytest.mark.parametrize("value", ["", "  ", ",", "${UNSET_LIST}"])
def test_a_backend_refuses_when_its_list_names_nobody(name, value, monkeypatch, caplog):
    from praisonai_bot.bots._approval_base import is_authorized_actor

    monkeypatch.setenv(ENV[name], value)
    with caplog.at_level(logging.WARNING):
        from_env = _backend(name)
    assert ENV[name] in caplog.text
    for backend in (from_env, _backend(name, allowed_approvers=value)):
        assert backend._allowed_approvers == set()
        assert not is_authorized_actor("1", backend._allowed_approvers)


@pytest.mark.parametrize("name", ENV)
def test_a_backend_keeps_its_list_and_its_default(name, monkeypatch, caplog):
    assert _backend(name)._allowed_approvers is None
    monkeypatch.setenv(ENV[name], "1, 2")
    assert _backend(name)._allowed_approvers == {"1", "2"}
    assert _backend(name, allowed_approvers=["3"])._allowed_approvers == {"3"}
    assert "names nobody" not in caplog.text
