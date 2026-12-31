"""``praisonai perf`` and ``praisonai lite`` are commands, not prompts."""
import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands import lite, perf
from praisonai_code.cli.features.lite import LiteHandler
from praisonai_code.cli.features.performance import PerformanceHandler


@pytest.mark.parametrize("module, handler, names", [
    (perf, PerformanceHandler, {"benchmark", "import-time", "memory", "lazy-check", "check"}),
    (lite, LiteHandler, {"info", "example", "run"}),
])
def test_commands_are_registered(module, handler, names):
    from praisonai_code.cli.app import _LAZY_COMMANDS

    assert module.__name__.rsplit(".", 1)[1] in _LAZY_COMMANDS
    assert {command.name for command in module.app.registered_commands} == names
    handler()  # it could not be created, because "execute" was missing


@pytest.mark.parametrize("command, measured, code", [
    ("import-time", {"median": 20.0, "pass": True, "hard_fail": False}, 0),
    ("import-time", {"median": 900.0, "pass": False, "hard_fail": True}, 1),
    ("import-time", {"error": "Failed to measure import time"}, 1),
])
def test_exit_code_of_a_measurement(monkeypatch, command, measured, code):
    monkeypatch.setattr(PerformanceHandler, "measure_import_time", lambda self: measured)
    result = CliRunner().invoke(perf.app, [command])
    assert result.exit_code == code, result.output
    assert measured.get("error", "Import time") in result.output


@pytest.mark.parametrize("lazy, code", [(True, 0), (False, 1)])
def test_exit_code_of_the_check(monkeypatch, lazy, code):
    good = {"median": 1.0, "current_mb": 1.0, "pass": True, "hard_fail": False}
    monkeypatch.setattr(PerformanceHandler, "measure_import_time", lambda self: good)
    monkeypatch.setattr(PerformanceHandler, "measure_memory", lambda self: good)
    monkeypatch.setattr(PerformanceHandler, "check_lazy_imports", lambda self: {"litellm": lazy})
    for command in ("check", "benchmark", "lazy-check"):
        assert CliRunner().invoke(perf.app, [command]).exit_code == code, command


def test_lite_run_uses_the_default_model_of_the_provider(monkeypatch):
    calls = []

    def llm(**kwargs):
        calls.append(kwargs)
        return lambda messages: "an answer"

    monkeypatch.setattr("praisonaiagents.lite.create_anthropic_llm_fn", llm)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    for options in ([], ["--model", "my-model"]):
        result = CliRunner().invoke(lite.app, ["run", "Hello", "--provider", "anthropic", *options])
        assert (result.exit_code, result.output.strip()) == (0, "an answer")
    assert calls == [{}, {"model": "my-model"}]


@pytest.mark.parametrize("options, message", [
    (["--provider", "other"], "Unknown provider 'other'"),
    ([], "OPENAI_API_KEY not set"),
])
def test_lite_run_reports_a_fault_with_exit_code_1(monkeypatch, options, message):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = CliRunner().invoke(lite.app, ["run", "Hello", *options])
    assert result.exit_code == 1
    assert message in result.output
