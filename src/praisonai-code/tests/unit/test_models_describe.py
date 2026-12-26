"""``praisonai models describe`` shows a known model, and only real output methods are used."""
import ast
from pathlib import Path

from typer.testing import CliRunner

import praisonai_code
from praisonai_code.cli.commands.models import app
from praisonai_code.cli.output.console import OutputController


def test_describe_shows_a_known_model():
    result = CliRunner().invoke(app, ["describe", "gpt-4o-mini"])
    assert result.exit_code == 0, result.output
    assert "Model: gpt-4o-mini" in result.output
    assert "Context window" in result.output


def test_commands_call_only_output_methods_that_exist():
    unknown = []
    for path in (Path(praisonai_code.__file__).parent / "cli" / "commands").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "output"
                and node.attr.startswith(("print", "emit"))
                and not hasattr(OutputController, node.attr)
            ):
                unknown.append(f"{path.name}:{node.lineno} {node.attr}")
    assert unknown == []
