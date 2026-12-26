"""Thin command modules: the arguments they hand on and the exit code they return."""

import json
import sys
import types

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands import benchmark, debug, lsp, serve

runner = CliRunner()

DEBUG_CALLS = [
    (["interactive", "-p", "hi", "--no-lsp", "--json", "-m", "m"],
     ["interactive", "--prompt", "hi", "--workspace", ".", "--approval", "auto", "--timeout", "60.0",
      "--no-lsp", "--json", "--model", "m"]),
    (["lsp", "-l", "python"], ["lsp", "--workspace", ".", "--language", "python"]),
    (["acp", "--json"], ["acp", "--workspace", ".", "--json"]),
    (["trace", "diff", "-t", "7"], ["trace", "diff", "--trace-id", "7"]),
]
LSP_CALLS = [
    (["start", "-l", "python"], ["start", "--workspace", ".", "--language", "python"]),
    (["stop", "--json"], ["stop", "--json"]),
    (["status"], ["status", "--workspace", "."]),
    (["logs", "-n", "5"], ["logs", "--tail", "5"]),
]
SERVE_CALLS = [
    ("Serve", ["start", "-a", "x.yaml", "--reload"],
     ["start", "--host", "127.0.0.1", "--port", "8000", "--workers", "1", "--agents", "x.yaml", "--reload"]),
    ("Serve", ["stop"], ["stop"]),
    ("Serve", ["status", "--json"], ["status", "--json"]),
    ("Serve", ["agents", "--api-key", "k"],
     ["agents", "--host", "127.0.0.1", "--port", "8000", "--file", "agents.yaml", "--api-key", "k"]),
    ("A2A serve", ["a2a"], ["a2a", "--host", "127.0.0.1", "--port", "8001", "--file", "agents.yaml"]),
    ("A2U serve", ["a2u"], ["a2u", "--host", "127.0.0.1", "--port", "8002"]),
    ("Jobs serve", ["jobs", "--db", "j.db", "--reload"],
     ["jobs", "--host", "127.0.0.1", "--port", "8005", "--db", "j.db", "--reload"]),
    ("Unified serve", ["unified", "--reload"],
     ["unified", "--host", "127.0.0.1", "--port", "8765", "--file", "agents.yaml", "--reload"]),
]


def _output(result):
    return " ".join((result.output + (result.stderr if result.stderr_bytes else "")).split())


@pytest.mark.parametrize("app, feature, function, argv, expected", [
    *[(debug.app, "debug", "run_debug_command", *call) for call in DEBUG_CALLS],
    *[(lsp.app, "lsp_cli", "run_lsp_command", *call) for call in LSP_CALLS],
])
@pytest.mark.parametrize("code", [0, 3])
def test_debug_and_lsp_hand_on(app, feature, function, argv, expected, code, monkeypatch):
    seen = []
    module = types.SimpleNamespace(**{function: lambda args: seen.append(args) or code})
    monkeypatch.setitem(sys.modules, f"praisonai_code.cli.features.{feature}", module)
    assert runner.invoke(app, argv).exit_code == code
    assert seen == [expected]


@pytest.mark.parametrize("app, feature, label, argv", [
    *[(debug.app, "debug", "Debug", argv) for argv, _ in DEBUG_CALLS],
    *[(lsp.app, "lsp_cli", "LSP", argv) for argv, _ in LSP_CALLS],
])
def test_debug_and_lsp_without_their_module(app, feature, label, argv, monkeypatch):
    monkeypatch.setitem(sys.modules, f"praisonai_code.cli.features.{feature}", None)
    result = runner.invoke(app, argv)
    assert result.exit_code == 4
    assert f"{label} module not available: " in _output(result)


@pytest.mark.parametrize("label, argv, expected", SERVE_CALLS)
def test_serve_hands_on(label, argv, expected, monkeypatch):
    seen = []
    module = types.SimpleNamespace(handle_serve_command=lambda args: seen.append(args) or 3)
    monkeypatch.setattr("praisonai_code._wrapper_bridge.import_wrapper_module", lambda name: module)
    assert runner.invoke(serve.app, argv).exit_code == 3
    assert seen == [expected]


@pytest.mark.parametrize("module", [ImportError("no wrapper"), types.SimpleNamespace()])
@pytest.mark.parametrize("label, argv, expected", SERVE_CALLS)
def test_serve_without_the_wrapper(label, argv, expected, module, monkeypatch):
    def load(name):
        if isinstance(module, Exception):
            raise module
        return module

    monkeypatch.setattr("praisonai_code._wrapper_bridge.import_wrapper_module", load)
    result = runner.invoke(serve.app, argv)
    assert result.exit_code == 4
    assert f"{label} module not available: " in _output(result)


BENCHMARK_PATHS = {
    "sdk": ["openai_sdk"],
    "agent": ["openai_sdk", "praisonai_agent"],
    "cli": ["openai_sdk", "praisonai_cli", "praisonai_cli_profile"],
    "workflow": ["openai_sdk", "praisonai_workflow_single", "praisonai_workflow_multi"],
    "litellm": ["openai_sdk", "praisonai_litellm", "litellm_standalone"],
}


@pytest.fixture
def bench(monkeypatch):
    calls = []

    class Handler:
        def run_full_benchmark(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(to_dict=lambda: {"ok": 1})

        def print_report(self, report, **kwargs):
            print("REPORT", kwargs)

        def create_comparison_table(self, report):
            return "TABLE"

    monkeypatch.setattr("praisonai_code.cli.features.benchmark.BenchmarkHandler", Handler)
    return calls


@pytest.mark.parametrize("command, paths", BENCHMARK_PATHS.items())
def test_benchmark_paths(bench, command, paths):
    text = runner.invoke(benchmark.app, [command, "q", "-n", "2"])
    as_json = runner.invoke(benchmark.app, [command, "q", "-f", "json"])
    assert bench == [dict(prompt="q", iterations=n, paths=paths, verbose=True) for n in (2, 3)]
    assert text.stdout == "REPORT {}\n"
    assert as_json.stdout == json.dumps({"ok": 1}, indent=2) + "\n"


def test_benchmark_compare_and_profile(bench, tmp_path):
    assert runner.invoke(benchmark.app, ["compare"]).stdout == "\nTABLE\n"
    assert runner.invoke(benchmark.app, ["profile", "--deep", "-l", "5"]).exit_code == 0
    assert bench == [
        dict(prompt="Hi", iterations=2, verbose=True,
             paths=["openai_sdk", "praisonai_agent", "praisonai_cli", "litellm_standalone"]),
        dict(prompt="Hi", iterations=3, verbose=True, deep=True, limit=5),
    ]
    for fmt in ("text", "json"):
        target = tmp_path / fmt
        assert runner.invoke(benchmark.app, ["profile", "-f", fmt, "-o", str(target)]).exit_code == 0
        assert json.loads(target.read_text()) == {"ok": 1}


@pytest.mark.parametrize("command", [*BENCHMARK_PATHS, "compare", "profile"])
def test_benchmark_without_its_module(command, monkeypatch):
    monkeypatch.setitem(sys.modules, "praisonai_code.cli.features.benchmark", None)
    result = runner.invoke(benchmark.app, [command])
    assert result.exit_code == 1
    assert "Error: Benchmark module not available: " in _output(result)
