"""``praisonai agents create`` and ``agents info`` must reach a real handler.

Both forwarded to the legacy ``agents`` parser, which only has ``run`` and
``list``, so every call ended in "invalid choice" (exit 2).
"""

import json

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands import agents
from praisonai_code.cli.commands.agents import app
from praisonai_code.cli.features import agent_scaffold
from praisonai_code.cli.output import console
from praisonai_code.cli.output.console import OutputController, OutputMode


@pytest.fixture(autouse=True)
def _project(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(console, "_output_controller", OutputController())
    monkeypatch.setattr(
        agent_scaffold, "resolve_agents_dir", lambda global_: tmp_path / ".praisonai" / "agents"
    )
    monkeypatch.setattr(agent_scaffold, "draft_system_prompt", lambda *a: "You check pull requests.")


def test_create_writes_an_agent_that_info_can_show(tmp_path):
    # Answers: description, permission preset, model.
    created = CliRunner().invoke(app, ["create", "reviewer"], input="Reviews code\nread-only\n\n")

    assert created.exit_code == 0, created.output
    # The preset prompt offers its choices, not the ``agent list`` table.
    assert "[read-only/review/full]" in created.output
    assert "Custom Agents" not in created.output
    text = (tmp_path / ".praisonai" / "agents" / "reviewer.md").read_text(encoding="utf-8")
    assert "goal: Reviews code" in text
    assert "mode: read-only" in text
    assert "You check pull requests." in text

    info = CliRunner().invoke(app, ["info", "reviewer"])

    assert info.exit_code == 0, info.output
    assert "Reviews code" in info.output
    assert "You check pull requests." in info.output


def test_info_reports_an_unknown_agent_once(capfd):
    result = CliRunner().invoke(app, ["info", "missing"])

    captured = capfd.readouterr()
    output = result.output + captured.out + captured.err
    assert result.exit_code == 1, output
    assert "Agent 'missing' not found" in output
    assert output.count("❌") == 1, output


@pytest.mark.parametrize("template", ["x", ""])
def test_create_rejects_a_template_instead_of_ignoring_it(template, tmp_path, capfd, monkeypatch):
    monkeypatch.setattr(
        agents, "get_output_controller", lambda: OutputController(mode=OutputMode.JSON)
    )
    result = CliRunner().invoke(app, ["create", "reviewer", "--template", template])

    assert result.exit_code == 1, result.output
    error = json.loads(result.output + capfd.readouterr().err)
    assert "templates are not supported" in error["message"]
    assert not (tmp_path / ".praisonai").exists()
