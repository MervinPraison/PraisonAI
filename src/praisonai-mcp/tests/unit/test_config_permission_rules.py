"""``praisonai-mcp serve`` applies the permission rules of the user's config, as ``praisonai mcp`` does."""

import sys

import pytest

from praisonai_mcp.__main__ import main

user_rules = pytest.importorskip("praisonaiagents.permissions.user_rules")


@pytest.fixture
def serve(tmp_path, monkeypatch):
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
    seen = []

    def run(command):
        monkeypatch.setattr("praisonai_mcp.mcp_server.cli.handle_mcp_command",
                            lambda args: seen.append(user_rules.get_user_permissions()) or 0)
        with pytest.raises(SystemExit) as end:
            main([command])
        assert end.value.code == 0
        assert user_rules.get_user_permissions() == {}  # they end with the command
        return seen.pop()

    return run


@pytest.mark.parametrize("command", ["serve", "serve-recipe"])
def test_config_rules_hold_while_the_server_runs(serve, command):
    pytest.importorskip("praisonai_code")
    assert serve(command) == {"read:*.txt": "deny"}


def test_without_praisonai_code_unread_rules_are_reported(serve, monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "praisonai_code.cli.features._approval_bridge", None)
    assert serve("serve") == {}
    assert caplog.text.count("install or upgrade praisonai-code") == 1
