"""``praisonai run --dry-run`` / ``--explain`` report the resolved configuration.

The report reuses the existing resolvers (layered config, model resolver, the
run command's permission and MCP helpers) and must exit before the credential
gate, agent construction or any LLM call.
"""

import json
import os
import types

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands import run as run_cmd
from praisonai_code.cli.configuration import effective
from praisonai_code.cli.output.console import OutputMode


def _config(model=None):
    return types.SimpleNamespace(
        agent=types.SimpleNamespace(model=model),
        permissions={"default": "ask", "rules": [{"pattern": "bash:git *", "action": "allow"}]},
        mcp={"servers": {"fs": {"command": "npx fs"}, "off": {"command": "x", "enabled": False}}},
        sources=["defaults", "project:/repo/.praisonai/config.yaml"],
    )


class _Output:
    mode = OutputMode.TEXT
    is_json_mode = False
    is_quiet = False

    def __init__(self):
        self.lines = []

    def print(self, message="", *a, **k):
        self.lines.append(str(message))

    def print_info(self, message, *a, **k):
        self.lines.append(str(message))

    print_warning = print_info

    def print_error(self, message, *a, **k):
        self.lines.append(f"ERROR: {message}")


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    state = types.SimpleNamespace(config=_config(), output=_Output())
    monkeypatch.setattr(
        "praisonai_code.cli.configuration.resolver.resolve_config",
        lambda *a, **k: state.config,
    )
    monkeypatch.setattr(run_cmd, "resolve_config", lambda *a, **k: state.config)
    monkeypatch.setattr(
        "praisonai_code.cli.configuration.model_resolver.explain_default_model",
        lambda explicit=None, **kwargs: ("gpt-4o-mini", "provider:OPENAI_API_KEY"),
    )
    monkeypatch.setattr(run_cmd, "get_output_controller", lambda: state.output)

    def _must_not_run(*a, **k):
        pytest.fail("--dry-run must not reach the credential gate or execute")

    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard", _must_not_run
    )
    monkeypatch.setattr(run_cmd, "_run_prompt", _must_not_run)
    monkeypatch.setattr(run_cmd, "_run_from_file", _must_not_run)
    return state


def test_report_merges_flags_over_config(env):
    report = effective.resolve_effective_config(
        "fix the test",
        model="claude-sonnet-4",
        tools="web_search,github",
        deny=["bash:rm *"],
    )

    assert report["target"] == {"kind": "prompt", "value": "fix the test"}
    assert report["model"] == {"value": "claude-sonnet-4", "source": "flag:--model"}
    assert [t["name"] for t in report["tools"]] == ["web_search", "github"]
    assert report["permissions"]["rules"] == {
        "bash:git *": "allow", "*": "ask", "bash:rm *": "deny",
    }
    assert report["mcp_servers"] == ["fs"]
    assert report["session"] == {"mode": "new", "id": None}
    assert report["config_sources"] == env.config.sources
    assert report["paths"]["cwd"]


def test_model_source_follows_run_precedence(env):
    env.config = _config(model="gpt-4.1")
    assert effective.resolve_effective_config("x")["model"] == {
        "value": "gpt-4.1", "source": "config:agent.model",
    }

    env.config = _config()
    assert effective.resolve_effective_config("x")["model"] == {
        "value": "gpt-4o-mini", "source": "provider:OPENAI_API_KEY",
    }


@pytest.mark.parametrize("flag", ["--dry-run", "--explain"])
def test_cli_flag_prints_json_and_skips_execution(env, flag):
    result = CliRunner().invoke(
        run_cmd.app, [flag, "--tools", "github", "-o", "json", "do it"]
    )

    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["model"]["source"] == "provider:OPENAI_API_KEY"
    assert report["tools"][0]["name"] == "github"


def test_cli_flag_human_output(env):
    result = CliRunner().invoke(run_cmd.app, ["--explain", "--plan", "do it"])

    assert result.exit_code == 0, result.output
    text = "\n".join(env.output.lines)
    assert "gpt-4o-mini" in text
    assert "permission mode: plan" in text
    assert "mcp servers: fs" in text

@pytest.mark.parametrize("options", [
    ["--restore", "last"], ["--revert", "last"], ["--durable"], ["--resume", "last"],
    ["--worktree"], ["--pick"], ["--agent", "researcher"], ["--command", "test"],
    ["agents.yaml"], ["--session", "missing", "hello"], ["--continue", "hello"],
    ["--session", "abc", "--fork", "hello"], ["--file", "notes.txt", "hello"],
])
def test_preview_rejects_unsupported_modes_before_dispatch(env, monkeypatch, tmp_path, options):
    (tmp_path / "agents.yaml").write_text("agents: []")

    def unexpected(*args, **kwargs):
        pytest.fail("dry run attempted a side effect")

    monkeypatch.setattr(run_cmd, "_restore_checkpoint", unexpected)
    monkeypatch.setattr(run_cmd, "_revert_checkpoint", unexpected)
    monkeypatch.setattr(run_cmd, "_durable_journal_path", unexpected)
    result = CliRunner().invoke(run_cmd.app, ["--dry-run", *options])
    assert result.exit_code == 2
    assert "direct prompt" in result.output


def test_preview_shows_the_model_of_a_project_env_file(env, monkeypatch, tmp_path):
    from praisonai_code.cli.legacy import env_security

    for name in ("praisonai_code.cli.configuration.resolver.resolve_config", f"{run_cmd.__name__}.resolve_config"):
        monkeypatch.setattr(name, lambda *a, **k: _config(model=os.environ.get("PRAISONAI_MODEL")))
    (tmp_path / ".env").write_text("PRAISONAI_MODEL=gpt-4.1-nano\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_MODEL", "x")  # restored after the test
    monkeypatch.delenv("PRAISONAI_MODEL")
    monkeypatch.setattr(env_security, "_env_loaded", False)
    result = CliRunner().invoke(run_cmd.app, ["--dry-run", "-o", "json", "do it"])
    assert json.loads(result.output)["model"]["value"] == "gpt-4.1-nano", result.output
