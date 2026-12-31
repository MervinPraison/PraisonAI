"""``praisonai debug lsp|acp|trace`` accept the documented subcommands."""
import json
import shlex

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands.debug import app
from praisonai_code.cli.features.debug import DebugHandler


def run(line):
    return CliRunner().invoke(app, shlex.split(line))


@pytest.mark.parametrize("line, handler, expected", [
    ("lsp", "handle_lsp_status", {"workspace": "."}),
    ("lsp --json -w src", "handle_lsp_status", {"json": True, "workspace": "src"}),
    ("lsp status --json", "handle_lsp_status", {"json": True}),
    ("lsp symbols main.py --json", "handle_lsp_symbols", {"file": "main.py", "json": True}),
    ("lsp definition main.py:10:5", "handle_lsp_definition", {"location": "main.py:10:5"}),
    ("lsp references main.py:10:5 --json", "handle_lsp_references", {"location": "main.py:10:5"}),
    ("lsp diagnostics main.py", "handle_lsp_diagnostics", {"file": "main.py"}),
    ("acp", "handle_acp_status", {"json": False}),
    ("acp plan -p 'Create a file' --json", "handle_acp_plan", {"prompt": "Create a file"}),
    ("acp apply -p 'Create a file' --approval auto", "handle_acp_apply", {"approval": "auto"}),
    ("trace record -o session.json", "handle_trace_record", {"output": "session.json"}),
    ("trace replay session.json --json", "handle_trace_replay", {"file": "session.json"}),
    ("trace diff a.json b.json", "handle_trace_diff", {"file1": "a.json", "file2": "b.json"}),
])
def test_documented_form(monkeypatch, line, handler, expected):
    calls = []
    monkeypatch.setattr(DebugHandler, handler, staticmethod(lambda args: calls.append(vars(args)) or 3))
    result = run(line)
    assert result.exit_code == 3, result.output  # the exit code of the handler
    assert expected.items() <= calls[0].items()


def test_trace_diff_for_real(tmp_path):
    for name, entries in (("a", [1]), ("b", [1, 2])):
        (tmp_path / name).write_text(json.dumps({"entries": entries}))
    result = run(f"trace diff '{tmp_path / 'a'}' '{tmp_path / 'b'}' --json")
    assert json.loads(result.output)["entries_diff"] == {"file1_count": 1, "file2_count": 2}


@pytest.mark.parametrize("line, code, text", [
    ("trace", 0, "replay"),
    ("lsp --help", 0, "diagnostics"),
    ("acp plan --help", 0, "--prompt"),
])
def test_help(line, code, text):
    result = run(line)
    assert (result.exit_code, text in result.output) == (code, True)


@pytest.mark.parametrize("line", ["lsp wrong", "lsp status --wrong", "acp plan"])
def test_wrong_input_ends_with_exit_code_2(line):
    assert run(line).exit_code == 2
