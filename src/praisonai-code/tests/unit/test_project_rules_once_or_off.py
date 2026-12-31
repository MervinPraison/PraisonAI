"""Project rules reach the agent once, and ``--no-rules`` turns them off.

Core adds AGENTS.md/CLAUDE.md to every Agent's system prompt by default. The
CLI also put them in the instructions, so they were sent twice, and
``--no-rules`` only removed the CLI's copy.
"""
import time

import pytest

from praisonai_code.cli.commands import run as run_cmd
from praisonai_code.cli.configuration import loader
from praisonai_code.cli.features import custom_definitions
from praisonai_code.cli.interactive.async_tui import AsyncTUI, AsyncTUIConfig


@pytest.fixture
def project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    proj = tmp_path / "proj"
    home.mkdir()
    proj.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "not-needed")
    monkeypatch.delenv("PRAISON_NO_RULES", raising=False)
    monkeypatch.setattr(custom_definitions, "_FINGERPRINT_TTL", 0)
    monkeypatch.setattr(loader, "_config_cache", None)
    monkeypatch.setattr(loader, "_global_loader", None)
    monkeypatch.chdir(proj)
    (proj / "AGENTS.md").write_text("ALPHA-RULE\n")
    return proj


def _tui(project, monkeypatch, **options):
    tui = AsyncTUI(config=AsyncTUIConfig(workspace=str(project), **options))
    monkeypatch.setattr(tui, "_load_tools", lambda: [])
    return tui


def _run_agent(**options):
    from praisonaiagents import Agent

    config = {"name": "RunAgent", "instructions": "Help."}
    run_cmd._wire_subtree_context_hook(config, **options)
    return Agent(**config)


def test_interactive_session_has_the_rules_once(project, monkeypatch):
    tui = _tui(project, monkeypatch)
    assert tui._get_agent()._build_system_prompt().count("ALPHA-RULE") == 1

    time.sleep(0.01)
    (project / "AGENTS.md").write_text("BETA-RULE\n")
    prompt = tui._get_agent()._build_system_prompt()
    assert prompt.count("BETA-RULE") == 1 and "ALPHA-RULE" not in prompt


def test_interactive_session_keeps_the_character_limit(project, monkeypatch):
    (project / "AGENTS.md").write_text("ALPHA-RULE " + "x" * 5000)
    (project / ".praisonai").mkdir()
    (project / ".praisonai" / "config.toml").write_text("[rules]\nmax_chars = 500\n")
    prompt = _tui(project, monkeypatch)._get_agent()._build_system_prompt()
    assert "x" * 600 not in prompt


@pytest.mark.parametrize("how", ["flag", "env", "config"])
def test_rules_can_be_turned_off(project, monkeypatch, how):
    if how == "env":
        monkeypatch.setenv("PRAISON_NO_RULES", "1")
    if how == "config":
        (project / ".praisonai").mkdir()
        (project / ".praisonai" / "config.toml").write_text("[rules]\nauto = false\n")
    options = {"no_rules": True} if how == "flag" else {}

    tui = _tui(project, monkeypatch, **options)
    assert "ALPHA-RULE" not in tui._get_agent()._build_system_prompt()
    assert "ALPHA-RULE" not in _run_agent(**options)._build_system_prompt()


def test_run_applies_the_rules_by_default(project):
    assert _run_agent()._build_system_prompt().count("ALPHA-RULE") == 1




@pytest.mark.parametrize("how", [None, "flag", "config"])
@pytest.mark.parametrize("profile", [False, True])
def test_a_yaml_run_can_turn_them_off(project, monkeypatch, how, profile):
    from praisonaiagents import Agent
    from typer.testing import CliRunner

    prompts = []

    def runner(file_path, **options):
        prompts.append(Agent(instructions="Help.")._build_system_prompt())

    monkeypatch.setattr(run_cmd, "_run_from_file", runner)
    monkeypatch.setattr(run_cmd, "_run_from_file_profiled", runner)
    monkeypatch.setenv("PRAISON_NO_RULES", "")  # restored after the test
    if how == "config":
        (project / ".praisonai").mkdir()
        (project / ".praisonai" / "config.toml").write_text("[rules]\nauto = false\n")
    (project / "agents.yaml").write_text("framework: praisonai\nroles: {}\n")

    options = (["--no-rules"] if how == "flag" else []) + (["--profile"] if profile else [])
    result = CliRunner().invoke(run_cmd.app, [*options, "agents.yaml"])

    assert result.exit_code == 0, result.output
    assert len(prompts) == 1
    assert ("ALPHA-RULE" in prompts[0]) is (how is None)
