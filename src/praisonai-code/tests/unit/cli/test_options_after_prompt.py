"""Options may follow the prompt: ``praisonai run "fix it" --model gpt-4o``.

A command built from a Typer callback is a click group, and a group stops reading
options at its first positional: the option was looked up as a subcommand.
"""

import json

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from praisonai_code.cli.app import app


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _parse(command, args):
    root = get_command(app)
    parent = root.make_context("praisonai", [], resilient_parsing=True)
    return root.get_command(parent, command).make_context(command, args, parent=parent)


@pytest.mark.parametrize(
    "command, positional",
    [
        ("run", "target"),
        ("chat", "prompt"),
        ("code", "prompt"),
        ("loop", "prompt"),
        ("research", "query"),
        ("attach", "session_id"),
    ],
)
def test_option_after_the_prompt_is_read(command, positional):
    name = "message" if command == "attach" else "model"

    ctx = _parse(command, ["fix it", f"--{name}", "m"])

    assert (ctx.params[positional], ctx.params[name]) == ("fix it", "m")


def test_every_command_with_a_positional_reads_options_after_it():
    """A new command of this shape must set ``allow_interspersed_args`` too."""
    root = get_command(app)
    parent = root.make_context("praisonai", [], resilient_parsing=True)
    refused = []
    for name in root.list_commands(parent):
        command = root.get_command(parent, name)
        if command is None or not any(p.param_type_name == "argument" for p in command.params):
            continue
        ctx = command.make_context(name, [], parent=parent, resilient_parsing=True)
        if not ctx.allow_interspersed_args:
            refused.append(name)
    assert refused == []


@pytest.mark.parametrize(
    "args, target",
    [
        (["explain the --model flag", "--model", "m"], "explain the --model flag"),
        (["fix - it", "--model", "m"], "fix - it"),
        (["--model", "m", "--", "--odd prompt"], "--odd prompt"),
        (["agents.yaml", "--model", "m"], "agents.yaml"),
    ],
)
def test_dashes_in_the_prompt_are_kept(args, target):
    ctx = _parse("run", args)
    assert (ctx.params["target"], ctx.params["model"]) == (target, "m")


def test_run_dry_run_after_the_prompt():
    result = CliRunner().invoke(
        app, ["run", "hi", "--dry-run", "--model", "gpt-4o", "--output", "json"]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout[result.stdout.index("{"):])
    assert report["target"]["value"] == "hi"
    assert report["model"] == {"value": "gpt-4o", "source": "flag:--model"}


@pytest.mark.parametrize("extra", [["there"], ["--", "--model", "m"], ["--no-such-option"]])
def test_a_second_positional_and_an_unknown_option_are_still_refused(extra):
    result = CliRunner().invoke(app, ["run", "--dry-run", "hi", *extra])
    assert result.exit_code == 2
