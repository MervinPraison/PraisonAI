"""``praisonai rules reload`` CLI command (#7954)."""

from pathlib import Path

from typer.testing import CliRunner

from praisonai_code.cli.commands import rules as rules_mod


def test_rules_reload_command(tmp_path, monkeypatch):
    from praisonaiagents.memory.rules_manager import RulesManager

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(RulesManager, "_find_git_root", lambda self: None)
    (tmp_path / "AGENTS.md").write_text("Reload me.\n", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(rules_mod.app, ["reload"])
    assert result.exit_code == 0
    assert "Rules reloaded" in result.stdout