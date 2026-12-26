"""What each benchmark path runs and how its result is reported."""

import sys
import types

import pytest

from praisonai_code.cli.features.benchmark import (
    BenchmarkHandler,
    BenchmarkResult,
    CallGraphData,
    FunctionStat,
    ModuleBreakdown,
)

AGENTS_STUB = '''
class Agent:
    def __init__(self, **kwargs): self.llm = kwargs["llm"]
    def start(self, prompt): return prompt + "|" + self.llm
class Task:
    def __init__(self, **kwargs): self.text = kwargs["description"]
class AgentTeam:
    def __init__(self, agents, tasks, output): self.text = "|".join([tasks[0].text, agents[0].llm])
    def start(self): return self.text
'''
SDK_STUB = '''
from types import SimpleNamespace as NS
def completion(model, messages, **kwargs):
    return NS(choices=[NS(message=NS(content=messages[0]["content"] + "|" + model))])
def OpenAI():
    return NS(chat=NS(completions=NS(create=completion)))
'''
SCRIPTS = {
    "openai_sdk": "{}|gpt-6-luna",
    "litellm_standalone": "{}|gpt-6-luna",
    "praisonai_agent": "{}|gpt-6-luna",
    "praisonai_litellm": "{}|openai/gpt-6-luna",
    "praisonai_workflow_single": "{}|gpt-6-luna",
    "praisonai_workflow_multi": "Analyze: {}|gpt-6-luna",
}


@pytest.fixture
def stubs(tmp_path, monkeypatch):
    for name, text in {"praisonaiagents": AGENTS_STUB, "openai": SDK_STUB, "litellm": SDK_STUB}.items():
        (tmp_path / f"{name}.py").write_text(text)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("path, answer", SCRIPTS.items())
@pytest.mark.parametrize("prompt", ["Hi", 'a "b" \\ \'c\'\nd {e}'])
def test_script_of_each_path_runs(stubs, path, answer, prompt):
    run = getattr(BenchmarkHandler(), f"benchmark_{path}")(prompt, 2, False)
    assert (run.path_name, run.iteration, run.is_cold, run.success, run.error) == (path, 2, False, True, "")
    assert run.response_preview == answer.replace("{}", prompt)
    timings = run.timings
    assert timings.subprocess_ms > timings.total_ms > 0
    parts = timings.import_ms + timings.init_ms + timings.network_ms + timings.exec_ms
    assert parts == pytest.approx(timings.total_ms)


@pytest.mark.parametrize("path", SCRIPTS)
def test_failing_script(stubs, path):
    for name in ("praisonaiagents", "openai", "litellm"):
        (stubs / f"{name}.py").write_text("raise SystemExit('no module')")
    run = getattr(BenchmarkHandler(), f"benchmark_{path}")("Hi", 1, True)
    assert not run.success
    assert run.error == "no module\n"
    assert run.response_preview == ""


@pytest.mark.parametrize("path, module, stub, missing", [
    ("openai_sdk", "openai", SDK_STUB, "openai not installed"),
    ("praisonai_agent", "praisonaiagents", AGENTS_STUB, "praisonaiagents not installed"),
])
def test_deep_profile_of_a_path(path, module, stub, missing, monkeypatch):
    deep = getattr(BenchmarkHandler(), f"benchmark_{path}_deep")
    fake = types.ModuleType(module)
    exec(stub, fake.__dict__)
    monkeypatch.setitem(sys.modules, module, fake)
    run = deep("Hi", 1, True, limit=2)
    assert run.success and run.response_preview == "Hi|gpt-6-luna"
    assert len(run.deep_profile.functions) == 2
    assert run.deep_profile.call_graph and run.deep_profile.module_breakdown
    timings = run.timings
    assert timings.import_ms + timings.init_ms + timings.network_ms == pytest.approx(timings.total_ms)

    failed = deep(None, 1, True)
    assert not failed.success and "NoneType" in failed.error and failed.deep_profile is None
    monkeypatch.setitem(sys.modules, module, None)
    assert deep("Hi", 1, True).error == missing


def test_deep_option_changes_two_paths(monkeypatch):
    handler, calls = BenchmarkHandler(), []
    for name in [n for n in dir(handler) if n.startswith("benchmark_")]:
        def record(*args, _name=name, **kwargs):
            calls.append((_name, kwargs))
            raise RuntimeError("stop")
        monkeypatch.setattr(handler, name, record)
    for deep in (False, True):
        report = handler.run_full_benchmark("q", 1, verbose=False, deep=deep, limit=7)
        assert [r.runs[0].error for r in report.results.values()] == ["stop"] * 8
    plain = [("benchmark_praisonai_cli", {"with_profile": False}), ("benchmark_praisonai_cli", {"with_profile": True})]
    plain += [(f"benchmark_{p}", {}) for p in handler.PATHS[4:]]
    assert calls[:8] == [("benchmark_openai_sdk", {}), ("benchmark_praisonai_agent", {}), *plain]
    assert calls[8:] == [
        ("benchmark_openai_sdk_deep", {"limit": 7}), ("benchmark_praisonai_agent_deep", {"limit": 7}), *plain]


def test_deep_profile_text():
    result = BenchmarkResult("p")
    assert BenchmarkHandler().create_deep_profile_output(result) == ""
    result.aggregated_functions = [FunctionStat("f" * 50, "a.py", 1, 2, 1.0, 9.0), FunctionStat("g", "b.py", 1, 3, 4.0, 5.0)]
    result.aggregated_call_graph = CallGraphData(callers={"a": ["b", "c"]})
    result.aggregated_module_breakdown = ModuleBreakdown(
        praisonai_modules=[("p" * 60, 1.0)], network_modules=[("n.py", 2.0)], third_party_modules=[("t.py", 3.0)])
    line, head = "-" * 80, f"{'Function':<45} {'Calls':>8} {'Self (ms)':>12} {'Cumul (ms)':>12}"
    f_row = f"{'f' * 43:<45} {2:>8} {'1.00':>12} {'9.00':>12}"
    g_row = f"{'g':<45} {3:>8} {'4.00':>12} {'5.00':>12}"
    assert BenchmarkHandler().create_deep_profile_output(result, limit=1).split("\n") == [
        "", "## Deep Profile: Top Functions by Cumulative Time", line, head, line, f_row, line,
        "", "## Top Functions by Self Time", line, head, line, g_row, f_row, line,
        "", "## Module Breakdown (by cumulative time)", "-" * 60,
        "", "PraisonAI CLI Modules:", f"  {'...' + 'p' * 50:<55} {'1.00':>10}ms",
        "", "Network Modules:", f"  {'n.py':<55} {'2.00':>10}ms",
        "", "Third-Party Modules:", f"  {'t.py':<55} {'3.00':>10}ms",
        "", "## Call Graph: 2 edges",
    ]
