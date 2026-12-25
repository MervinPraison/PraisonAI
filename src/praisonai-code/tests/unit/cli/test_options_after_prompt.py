"""Options may follow the prompt: ``praisonai run "fix it" --model gpt-4o``.

A command built from a Typer callback is a click group, and a group stops reading
options at its first positional: the option was looked up as a subcommand.
"""

import pytest
from typer.main import get_command

from praisonai_code.cli.app import app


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
    root = get_command(app)
    parent = root.make_context("praisonai", [], resilient_parsing=True)
    group = root.get_command(parent, command)
    name = "message" if command == "attach" else "model"

    ctx = group.make_context(command, ["fix it", f"--{name}", "m"], parent=parent)

    assert (ctx.params[positional], ctx.params[name]) == ("fix it", "m")
