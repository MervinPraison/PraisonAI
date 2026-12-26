"""``praisonai-bot`` applies the permission rules of the user's config, as ``praisonai`` does."""

import sys
from types import SimpleNamespace

import pytest
import typer
from typer.testing import CliRunner

from praisonai_bot.cli import app as cli

user_rules = pytest.importorskip("praisonaiagents.permissions.user_rules")


@pytest.fixture
def seen(tmp_path, monkeypatch):
    """What an agent built by a command would read; the config denies one file."""
    home = tmp_path / ".praisonai"
    home.mkdir()
    (home / "config.yaml").write_text('permissions: {"read:*.txt": deny}\n')
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    for name in ("PRAISONAI_CONFIG", "PRAISONAI_CONFIG_CONTENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(user_rules, "_rules", {})
    found = []
    probe = typer.Typer()
    probe.command("start")(lambda: found.extend([user_rules.get_user_permissions(), user_rules.get_user_permissions()]))
    probe.command("stop")(lambda: None)
    monkeypatch.setitem(sys.modules, "probe_commands", SimpleNamespace(app=probe))
    monkeypatch.setitem(cli._BOT_COMMANDS, "probe", ("probe_commands", "app"))
    return found


def _run(command):
    assert CliRunner().invoke(cli.app, ["probe", command]).exit_code == 0


def test_config_rules_hold_while_the_command_runs(seen):
    pytest.importorskip("praisonai_code")
    _run("start")
    assert seen == [{"read:*.txt": "deny"}] * 2
    assert user_rules.get_user_permissions() == {}


def test_without_praisonai_code_unread_rules_are_reported_once(seen, monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "praisonai_code.cli.features._approval_bridge", None)
    _run("stop")
    assert not caplog.records  # no agent
    _run("start")
    assert seen == [{}, {}]
    assert caplog.text.count("install or upgrade praisonai-code") == 1


def test_without_praisonai_code_a_config_without_rules_is_not_mentioned(seen, tmp_path, monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "praisonai_code.cli.features._approval_bridge", None)
    (tmp_path / ".praisonai" / "config.yaml").write_text("agent: {}\n")
    _run("start")
    assert seen == [{}, {}] and not caplog.records


def test_help_does_not_look_for_the_rules(monkeypatch):
    monkeypatch.setattr("praisonai_bot._code_bridge.apply_user_permissions", lambda ctx: pytest.fail("called"))
    assert CliRunner().invoke(cli.app, ["--help"]).exit_code == 0
