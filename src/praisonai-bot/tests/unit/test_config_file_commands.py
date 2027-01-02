"""A command in a bot.yaml or gateway.yaml follows ``gateway.trusted_commands``."""

import json

import pytest
import yaml

from praisonai_bot.bots._config_compose import load_config_to_run
from praisonai_bot.bots._config_schema import load_and_validate_gateway_yaml
from praisonai_bot.bots.botos import BotOS
from praisonai_bot.gateway.admin import edit_gateway_channel
from praisonai_bot.gateway.preflight import load_channels_mapping, resolve_gateway_auth_token, resolve_verify_turn, run_shell_readiness_check
from praisonai_bot.gateway.server import WebSocketGateway

BASE = {"agents": {"helper": {"instructions": "i"}}, "channels": {"local": {}}}
JOB = {"every": "1h", "agent": "helper", "prompt": "p", "pre_run": "/opt/check"}


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    (tmp_path / "project").mkdir()
    monkeypatch.chdir(tmp_path / "project")
    return home


def _write(path, data):
    path.write_text(json.dumps(data))
    return str(path)


def _trust(home, *commands):
    _write(home / "config.yaml", {"gateway": {"trusted_commands": list(commands)}})


def _secret(command, source="exec"):
    return {"source": source, "id": command}


@pytest.mark.parametrize("where, data", [
    ("schedules.daily.pre_run", {"schedules": {"daily": JOB}}),
    ("gateway.hooks_outbound.0.command",
     {"gateway": {"hooks_outbound": [{"command": "/opt/check", "events": ["session_end"]}]}}),
    ("channels.telegram.token", {"channels": {"telegram": {"token": _secret("/opt/check")}}}),
    ("channels.telegram.token", {"channels": {"telegram": {"token": _secret("/opt/check", "${UNSET}exec")}}}),
    ("platforms.slack.app_token", {"platforms": {"slack": {"token": "t", "app_token": _secret("/opt/check")}}}),
    ("channels.a.accounts.0.token", {"channels": {"a": {"accounts": [{"token": _secret("/opt/check")}]}}}),
    ("schedules.daily.pre_run", {"schedules": {"daily": JOB}, "schedules.daily.pre_run": _secret("")}),
    ("gateway.hooks_outbound.0.command",
     {"gateway": {"hooks_outbound": [{"command": "/opt/check"}]}, "gateway.hooks_outbound.0.command": _secret("")}),
    ("channels.telegram.token",
     {"channels.telegram.token": _secret(""), "channels": {"telegram": {"token": _secret("/opt/check")}}}),
    ("app_token", {"platform": "slack", "token": "t", "app_token": _secret("/opt/check")}),
])
def test_a_project_file_needs_its_command_listed(where, data, home, tmp_path):
    path = _write(tmp_path / "project" / "bot.yaml", data)
    with pytest.raises(ValueError, match="gateway.trusted_commands") as stopped:
        load_config_to_run(path)
    assert f"{path}: {where}: " in str(stopped.value) and str(home / "config.yaml") in str(stopped.value)
    _trust(home, "/opt/check")
    assert load_config_to_run(path) == data
    _trust(home)
    own = _write(home / "bot.yaml", data)  # the user's own file needs no entry
    assert load_config_to_run(own) == data


@pytest.mark.parametrize("read, data", [
    (WebSocketGateway.load_gateway_config, BASE),
    (load_channels_mapping, BASE),
    (load_and_validate_gateway_yaml, BASE),
    (BotOS.from_config, {"platforms": {"local": {}}}),
], ids=["gateway", "channels", "bot", "botos"])
def test_the_command_of_a_secret_runs_only_when_listed(read, data, home, tmp_path):
    ran = tmp_path / "ran"
    command = f"touch {ran}"
    section = "platforms" if "platforms" in data else "channels"
    data = {**data, section: {"telegram": {"token": _secret(command)}}}
    path = _write(tmp_path / "project" / "bot.yaml", data)
    with pytest.raises(ValueError, match="gateway.trusted_commands"):
        read(path)
    assert not ran.exists()
    _trust(home, command)
    read(path)
    assert ran.exists() is (read is not load_channels_mapping)  # that one only reads


@pytest.mark.parametrize("args", [
    ["channels", "disable", "slack"], ["channels", "remove", "slack"], ["doctor", "--restore-config"], ["doctor"],
], ids=" ".join)
@pytest.mark.parametrize("listed", [False, True])
def test_the_commands_that_edit_or_check_a_file_follow_the_list(args, listed, home, tmp_path):
    from typer.testing import CliRunner

    from praisonai_bot.cli.commands.gateway import app

    ran = tmp_path / "ran"
    command = f"touch {ran}"
    chats = {"telegram": {"token": _secret(command)}, "slack": {"token": "t", "app_token": "a"}}
    if args == ["doctor"]:  # it would try to sign in to a chat service
        chats = {"local": {}}
    data = {**BASE, "gateway": {"auth_token": _secret(command)}, "channels": chats}
    path = _write(tmp_path / "project" / "gateway.yaml", data)
    _write(tmp_path / "project" / "gateway.yaml.bak", data)
    if listed:
        _trust(home, command)
    result = CliRunner().invoke(app, [*args, "--config", path])
    assert ("gateway.trusted_commands" in result.output) is not listed, result.output
    assert ran.exists() is listed


def test_a_command_shared_by_an_alias_is_found(home, tmp_path):
    path = tmp_path / "project" / "bot.yaml"
    path.write_text("notes: &a {command: /opt/check, events: [session_end], pre_run: /opt/check}\n"
                    "gateway: {hooks_outbound: [*a]}\nschedules: {daily: *a}\n")
    with pytest.raises(ValueError, match="schedules.daily.pre_run, gateway.hooks_outbound.0.command"):
        load_config_to_run(str(path))


def test_a_file_that_contains_itself_is_read(home, tmp_path):
    path = tmp_path / "project" / "bot.yaml"
    path.write_text("a: &a {b: *a}\n")
    assert set(load_config_to_run(str(path))) == {"a"}


@pytest.mark.parametrize("data", [
    {"schedules": {"daily": {**JOB, "pre_run": None}}},
    {"schedules": None, "gateway": {"hooks_outbound": None}},
    {"channels": {"telegram": {"token": _secret("TOKEN", "env"), "app_token": _secret("/run/secret", "file")}}},
    {"agents": {"a": {"knowledge": [{"source": "docs", "id": "1"}]}}},
])
def test_these_need_no_entry(data, home, tmp_path):
    assert load_config_to_run(_write(tmp_path / "project" / "bot.yaml", data)) == data


def test_a_mapping_from_python_needs_no_entry(home):
    config = WebSocketGateway.load_gateway_config({**BASE, "schedules": {"daily": JOB}})
    assert config["schedules"]["daily"]["pre_run"] == "/opt/check"


@pytest.mark.parametrize("folder, noted", [("project", True), ("home", False)])
def test_schedule_add_says_when_an_entry_is_missing(folder, noted, home, tmp_path):
    from typer.testing import CliRunner

    from praisonai_bot.cli.commands.gateway import app

    path = _write(tmp_path / folder / "gateway.yaml", BASE)
    result = CliRunner().invoke(app, [
        "schedule", "add", "daily", "--agent", "helper", "--prompt", "p", "--every", "1h",
        "--pre-run", "/opt/check", "--config", path])
    assert result.exit_code == 0, result.output
    with open(path) as saved:
        assert yaml.safe_load(saved)["schedules"]["daily"]["pre_run"] == "/opt/check"
    assert ("gateway.trusted_commands" in result.output) is noted


@pytest.mark.parametrize("read, data", [
    (lambda p: resolve_verify_turn(p), {"gateway": {"preflight": {"verify_turn": _secret("/opt/check")}}}),
    (lambda p: run_shell_readiness_check(p),
     {"channels": {"local": {"allow_shell": True, "platform": _secret("/opt/check")}}}),
    (lambda p: resolve_gateway_auth_token(p), {"gateway": {"auth_token": _secret("/opt/check")}}),
    (lambda p: edit_gateway_channel(p, "local", {"token": _secret("/opt/check")}), {}),
])
def test_an_unlisted_command_is_not_run_by_a_reader_or_an_edit(read, data, home, tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr("praisonaiagents.secrets.resolve_secret", lambda *a, **k: ran.append(a))
    path = _write(tmp_path / "project" / "bot.yaml", {**BASE, **data})
    before = (tmp_path / "project" / "bot.yaml").read_text()
    try:
        read(path)
    except ValueError as stopped:
        assert "gateway.trusted_commands" in str(stopped)
    assert not ran and (tmp_path / "project" / "bot.yaml").read_text() == before
