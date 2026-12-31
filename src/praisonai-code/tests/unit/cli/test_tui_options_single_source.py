"""Single-source-of-truth option tests for ``praisonai tui`` (DUP-CLI-09)."""

import os

import typer.main
from typer.testing import CliRunner

from praisonai_code.cli.app import app
from praisonai_code.cli.features.tui import cli as tui_cli
from praisonai_code.cli.features.tui import debug as tui_debug


def _option_spec(click_cmd):
    """Return {tuple(sorted(opts)): (name, default, is_flag)} for non-help options."""
    spec = {}
    for param in click_cmd.params:
        if getattr(param, "param_type_name", None) != "option":
            continue
        opts = tuple(sorted(param.opts + param.secondary_opts))
        if opts in (("--help",), ("--install-completion",), ("--show-completion",)):
            continue
        spec[opts] = (param.name, param.default, getattr(param, "is_flag", False))
    return spec


def _capture_launch(monkeypatch):
    calls = []
    monkeypatch.setattr(tui_cli, "launch_tui", lambda **kwargs: calls.append(kwargs))
    return calls


def test_praisonai_tui_forwards_agent_no_acp_and_no_lsp(monkeypatch, tmp_path):
    calls = _capture_launch(monkeypatch)
    agent_file = tmp_path / "agent.yaml"
    agent_file.write_text("name: Coder\ninstructions: Keep it minimal.\n", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "tui",
            "--workspace", str(tmp_path),
            "--session", "sess-42",
            "--model", "gpt-5-mini",
            "--agent", str(agent_file),
            "--no-acp",
            "--no-lsp",
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls == [
        {
            "workspace": str(tmp_path),
            "session_id": "sess-42",
            "model": "gpt-5-mini",
            "agent_config": {"name": "Coder", "instructions": "Keep it minimal."},
            "enable_acp": False,
            "enable_lsp": False,
        }
    ]


def test_praisonai_tui_short_agent_flag_and_empty_yaml(monkeypatch, tmp_path):
    calls = _capture_launch(monkeypatch)
    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text("", encoding="utf-8")

    result = CliRunner().invoke(app, ["tui", "-a", str(empty_yaml)])

    assert result.exit_code == 0, result.output
    assert calls == [
        {
            "workspace": None,
            "session_id": None,
            "model": None,
            "agent_config": {},
            "enable_acp": True,
            "enable_lsp": True,
        }
    ]


def test_praisonai_tui_defaults_and_debug_flags(monkeypatch, tmp_path):
    calls = _capture_launch(monkeypatch)
    monkeypatch.delenv("PRAISONAI_TUI_DEBUG", raising=False)
    monkeypatch.delenv("PRAISONAI_TUI_JSONL", raising=False)
    log_path = str(tmp_path / "events.jsonl")

    result = CliRunner().invoke(
        app,
        ["tui", "--debug", "--log-jsonl", log_path, "--profile"],
    )

    assert result.exit_code == 0, result.output
    assert os.environ.get("PRAISONAI_TUI_DEBUG") == "1"
    assert os.environ.get("PRAISONAI_TUI_JSONL") == log_path
    assert calls == [
        {
            "workspace": None,
            "session_id": None,
            "model": None,
            "agent_config": {},
            "enable_acp": True,
            "enable_lsp": True,
        }
    ]


def test_praisonai_tui_keeps_debug_subcommands_without_launching(monkeypatch):
    calls = _capture_launch(monkeypatch)
    result = CliRunner().invoke(app, ["tui", "--help"])
    assert result.exit_code == 0, result.output
    for subcommand in ("simulate", "snapshot", "trace"):
        assert subcommand in result.output

    sub_help = CliRunner().invoke(app, ["tui", "simulate", "--help"])
    assert sub_help.exit_code == 0, sub_help.output
    assert calls == []


def test_tui_options_defined_once_across_all_entrypoints():
    debug_app = tui_debug.create_debug_app()
    base_app = tui_cli.create_tui_app()
    standalone_app = tui_cli._create_standalone_app()

    debug_cmd = typer.main.get_command(debug_app)
    base_cmd = typer.main.get_command(base_app)
    standalone_cmd = typer.main.get_command(standalone_app)

    expected_flags = {
        ("--workspace", "-w"),
        ("--session", "-s"),
        ("--model", "-m"),
        ("--agent", "-a"),
        ("--no-acp",),
        ("--no-lsp",),
        ("--debug", "-d"),
        ("--log-jsonl",),
        ("--profile",),
    }

    debug_spec = _option_spec(debug_cmd)
    base_spec = _option_spec(base_cmd)
    standalone_spec = _option_spec(standalone_cmd)

    assert set(debug_spec.keys()) == expected_flags
    assert base_spec == debug_spec
    assert standalone_spec == debug_spec

    # All three entrypoints must register the same callback implementation.
    assert debug_app.registered_callback.callback.__code__ is base_app.registered_callback.callback.__code__
    assert standalone_app.registered_callback.callback.__code__ is base_app.registered_callback.callback.__code__


def test_standalone_tui_app_forwards_all_options(monkeypatch, tmp_path):
    calls = _capture_launch(monkeypatch)
    agent_file = tmp_path / "agent.yaml"
    agent_file.write_text("name: Solo\n", encoding="utf-8")

    result = CliRunner().invoke(
        tui_cli._create_standalone_app(),
        ["--agent", str(agent_file), "--no-acp", "--no-lsp"],
    )

    assert result.exit_code == 0, result.output
    assert calls == [
        {
            "workspace": None,
            "session_id": None,
            "model": None,
            "agent_config": {"name": "Solo"},
            "enable_acp": False,
            "enable_lsp": False,
        }
    ]
