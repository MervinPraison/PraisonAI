"""Regression tests for ``--no-rules`` in ``chat --profile`` and legacy CLI YAML."""
from __future__ import annotations

import os
import sys
from argparse import Namespace

import pytest
import typer
from typer.testing import CliRunner

from praisonai_code.cli.commands import chat as chat_cmd
from praisonai_code.cli.configuration import loader
from praisonai_code.cli.features import custom_definitions


@pytest.fixture
def rules_project(tmp_path, monkeypatch):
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


@pytest.mark.parametrize("how", [None, "flag", "env", "config"])
@pytest.mark.parametrize("deep", [False, True], ids=["profile", "profile-deep"])
def test_chat_profile_honours_no_rules_and_config(rules_project, monkeypatch, how, deep):
    import praisonaiagents

    if how == "env":
        monkeypatch.setenv("PRAISON_NO_RULES", "1")
    if how == "config":
        (rules_project / ".praisonai").mkdir()
        (rules_project / ".praisonai" / "config.toml").write_text("[rules]\nauto = false\n")

    prompts = []

    class _RecordingAgent(praisonaiagents.Agent):
        def start(self, prompt, *_args, **_kwargs):
            prompts.append(self._build_system_prompt())
            return "ok"

        chat = start

    monkeypatch.setattr(praisonaiagents, "Agent", _RecordingAgent)
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda model=None, interactive=True: model or "gpt-4o-mini",
    )

    app = typer.Typer()
    app.command()(chat_cmd.chat_main)

    cli_args = ["hello", "--profile-deep" if deep else "--profile"]
    if how == "flag":
        cli_args.append("--no-rules")

    result = CliRunner().invoke(app, cli_args)

    assert result.exit_code == 0, result.output
    assert len(prompts) == 1
    assert ("ALPHA-RULE" in prompts[0]) is (how is None)


@pytest.mark.parametrize("how", [None, "flag", "config", "preserved_args"])
def test_legacy_cli_yaml_honours_no_rules_and_restores_env(rules_project, monkeypatch, how):
    import praisonaiagents
    from praisonai_code.cli.legacy import praison_ai as pa

    yaml_path = rules_project / "agents.yaml"
    yaml_path.write_text("framework: praisonai\nroles: {}\n")

    if how == "config":
        (rules_project / ".praisonai").mkdir()
        (rules_project / ".praisonai" / "config.toml").write_text("[rules]\nauto = false\n")

    prompts = []
    env_during_run = []

    class _StubGenerator:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def generate_crew_and_kickoff(self):
            env_during_run.append(os.environ.get("PRAISON_NO_RULES"))
            prompts.append(praisonaiagents.Agent(instructions="Help.")._build_system_prompt())
            return "done"

    monkeypatch.setattr(pa, "_get_agents_generator", lambda: _StubGenerator)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("PRAISONAI_IN_MODERN_RUN", "1")

    argv = ["praisonai", str(yaml_path)]
    if how == "flag":
        argv.append("--no-rules")
    monkeypatch.setattr(sys, "argv", argv)

    cli = pa.PraisonAI(agent_file=str(yaml_path))
    if how == "preserved_args":
        cli.args = Namespace(no_rules=True)

    result = cli.main()

    assert result == "done"
    assert len(prompts) == 1
    assert ("ALPHA-RULE" in prompts[0]) is (how is None)
    assert env_during_run == [None if how is None else "1"]
    assert "PRAISON_NO_RULES" not in os.environ
