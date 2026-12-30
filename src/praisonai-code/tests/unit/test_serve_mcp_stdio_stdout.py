"""Over stdio, ``serve mcp`` leaves stdout to the protocol."""

from unittest import mock

from typer.testing import CliRunner

from praisonai_code.cli.commands.serve import app


def test_stdio_start_lines_go_to_stderr():
    with mock.patch("praisonaiagents.mcp.ToolsMCPServer") as server:
        result = CliRunner().invoke(app, ["mcp", "--transport", "stdio"])
    assert result.exit_code == 0, result.output
    assert server.return_value.run.called
    assert result.stdout == ""
