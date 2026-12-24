"""Commands with nothing behind them must say so and exit non-zero.

They used to crash (``docs serve`` recursed until RecursionError), blame a
missing module, or print an unrelated "--url is required" and exit 0.
"""

import pytest

pytest.importorskip("typer.testing")
from typer.testing import CliRunner


@pytest.mark.parametrize("module, argv, expected", [
    ("praisonai.cli.commands.docs", ["serve"], "no documentation server"),
    ("praisonai.cli.commands.docs", ["serve", "--port", "9000"], "no documentation server"),
    ("praisonai_code.cli.commands.serve", ["docs"], "no documentation server"),
    ("praisonai_code.cli.commands.serve", ["scheduler"], "schedule run"),
    ("praisonai_code.cli.commands.serve", ["scheduler", "--config", "s.yaml"], "schedule run"),
    ("praisonai_code.cli.commands.templates", ["create", "demo"], ".praison/templates/demo/"),
    ("praisonai.cli.commands.context", ["show"], "process-local"),
    ("praisonai.cli.commands.context", ["clear"], "process-local"),
    ("praisonai.cli.commands.context", ["add", "hello"], "would be lost"),
])
def test_unavailable_command_says_so(module, argv, expected):
    app = pytest.importorskip(module).app

    result = CliRunner().invoke(app, argv)

    assert result.exit_code == 1, result.output
    assert expected in " ".join(result.output.replace("│", " ").split()), result.output
