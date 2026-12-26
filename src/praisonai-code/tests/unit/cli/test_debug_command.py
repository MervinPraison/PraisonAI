"""`praisonai debug`: every sub-command parses, and the two location probes."""

import argparse
import json

import pytest

from praisonai_code.cli.features import debug


@pytest.mark.parametrize("argv, handler, expected", [
    (["interactive", "-p", "x"], "handle_interactive",
     dict(lsp=True, no_lsp=False, acp=True, no_acp=False, approval="auto", workspace=".", timeout=60.0, model=None)),
    (["lsp", "status"], "handle_lsp_status", dict(workspace=".", json=False)),
    (["lsp", "symbols", "a.py"], "handle_lsp_symbols", dict(file="a.py")),
    (["lsp", "definition", "a.py:1:2", "--json"], "handle_lsp_definition", dict(location="a.py:1:2", json=True)),
    (["lsp", "references", "a.py:1:2"], "handle_lsp_references", dict(location="a.py:1:2")),
    (["lsp", "diagnostics", "--all"], "handle_lsp_diagnostics", dict(file=None, all=True)),
    (["acp", "status"], "handle_acp_status", dict(workspace=".")),
    (["acp", "plan", "-p", "x"], "handle_acp_plan", dict(prompt="x")),
    (["acp", "apply", "-p", "x", "--approval", "manual"], "handle_acp_apply", dict(approval="manual")),
    (["trace", "record", "-o", "t"], "handle_trace_record", dict(output="t")),
    (["trace", "replay", "t"], "handle_trace_replay", dict(file="t", json=False)),
    (["trace", "diff", "a", "b"], "handle_trace_diff", dict(file1="a", file2="b")),
])
def test_sub_commands_parse(argv, handler, expected, monkeypatch):
    seen = []
    monkeypatch.setattr(debug.DebugHandler, handler, staticmethod(lambda args: seen.append(args) or 5))
    assert debug.run_debug_command(argv) == 5
    parser = argparse.ArgumentParser()
    debug.setup_debug_subparser(parser.add_subparsers())
    args = parser.parse_args(["debug", *argv])
    assert args.func(args) == 5
    for parsed in seen:
        assert {k: getattr(parsed, k) for k in expected} == expected


@pytest.mark.parametrize("kind, key", [("definition", "definitions"), ("references", "references")])
@pytest.mark.parametrize("found", [None, [{"uri": "b.py"}]])
def test_location_probes(kind, key, found, monkeypatch, capsys):
    calls = []

    class Runtime:
        lsp_ready = True

        async def start(self):
            calls.append("start")

        async def stop(self):
            calls.append("stop")

        async def _probe(self, *args):
            calls.append(args)
            return found

    setattr(Runtime, f"lsp_get_{kind}", Runtime._probe)
    monkeypatch.setattr(
        "praisonai_code.cli.features.interactive_runtime.create_runtime",
        lambda **kwargs: calls.append(kwargs) or Runtime(),
    )
    assert debug.run_debug_command(["lsp", kind, "a.py:3:4", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "file": "a.py", "line": 3, "col": 4, key: found, "count": len(found or []), "lsp_used": True,
    }
    assert calls == [dict(workspace=".", lsp=True, acp=False), "start", ("a.py", 3, 4), "stop"]

    assert debug.run_debug_command(["lsp", kind, "a.py:3"]) == 1
    assert "Error: Location must be in format file:line:col" in capsys.readouterr().err
