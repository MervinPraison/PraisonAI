"""``praisonai run --durable`` / ``--resume`` wire the core durable run journal.

The core already journals and replays a turn (``ExecutionConfig(durable=True,
resume_run_id=..., journal_path=...)``, ``RunJournal.interrupted_runs()``); these
tests pin the CLI surfacing only: a durable run opens a project-scoped journal on
the in-process Agent, and ``--resume`` replays the recorded prompt of an
interrupted run in this project. The Agent is faked so no provider is touched.
"""

import sys
import types

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands import run as run_cmd
from praisonai_code.cli.output.console import OutputMode


class _Output:
    def __init__(self):
        self.mode = OutputMode.TEXT
        self.errors = []

    is_json_mode = False
    is_quiet = False

    def emit_event(self, *a, **k):
        pass

    emit_start = emit_result = emit_error = emit_event

    def print_info(self, message):
        print(f"INFO: {message}")

    def print_warning(self, message):
        print(f"WARNING: {message}")

    def print_error(self, message, code=None, remediation=None):
        self.errors.append(message)
        print(f"ERROR: {message}")


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    # Wrapper installed: a plain text run would normally delegate, so this also
    # proves --durable forces the in-process Agent that owns the journal.
    monkeypatch.setattr("praisonai_code._wrapper_bridge.wrapper_available", lambda: True)

    def _no_runtime(*a, **k):
        pytest.fail("a durable run must not attach to the warm runtime")

    monkeypatch.setattr(run_cmd, "_try_attach_runtime", _no_runtime)
    output = _Output()
    monkeypatch.setattr(run_cmd, "get_output_controller", lambda: output)
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda *a, **k: "gpt-4o-mini",
    )
    monkeypatch.setattr(run_cmd, "resolve_config", lambda: (_ for _ in ()).throw(ValueError()))

    delegated = {}

    class _FakePraisonAI:
        def __init__(self, *a, **k):
            self.config_list = [{}]

        def handle_direct_prompt(self, prompt):
            delegated["prompt"] = prompt
            return "wrapper answer"

    fake_main = types.ModuleType("praisonai_code.cli.main")
    fake_main.PraisonAI = _FakePraisonAI
    monkeypatch.setitem(sys.modules, "praisonai_code.cli.main", fake_main)

    captured = {}

    class _FakeAgent:
        def __init__(self, **config):
            captured["config"] = config

        def start(self, prompt):
            captured["prompt"] = prompt
            return "agent answer"

    monkeypatch.setattr("praisonaiagents.Agent", _FakeAgent)
    return types.SimpleNamespace(
        captured=captured, delegated=delegated, output=output, home=tmp_path / "home"
    )


def _seed(runs):
    """Create journal runs: ``[(run_id, task, finished)]``."""
    from praisonaiagents.runtime.journal import RunJournal

    journal = RunJournal(run_cmd._durable_journal_path())
    try:
        for run_id, task, finished in runs:
            journal.open_run(run_id, agent="RunAgent", task=task)
            if finished:
                journal.close_run(run_id, "succeeded")
    finally:
        journal.close()


def test_durable_run_opens_project_journal_in_process(env):
    run_cmd._run_prompt("hi", no_save=True, durable=True)

    execution = env.captured["config"]["execution"]
    assert execution.durable is True
    assert execution.resume_run_id is None
    assert execution.journal_path == run_cmd._durable_journal_path()
    assert execution.journal_path.startswith(str(env.home))
    assert env.captured["prompt"] == "hi"
    assert "prompt" not in env.delegated


def test_plain_run_is_not_durable(env, monkeypatch):
    monkeypatch.setattr(run_cmd, "_try_attach_runtime", lambda *a, **k: False)

    run_cmd._run_prompt("hi", no_save=True)

    assert env.delegated["prompt"] == "hi"
    assert "config" not in env.captured


def test_resume_last_replays_recorded_prompt(env):
    _seed([("done-run", "old task", True), ("crashed-run", "fix the build", False)])

    result = CliRunner().invoke(run_cmd.app, ["--resume", "last", "--no-save"])

    assert result.exit_code == 0, result.output
    assert env.captured["prompt"] == "fix the build"
    execution = env.captured["config"]["execution"]
    assert execution.durable is True
    assert execution.resume_run_id == "crashed-run"


def test_resume_by_run_id(env):
    _seed([("a", "task a", False), ("b", "task b", False)])

    result = CliRunner().invoke(run_cmd.app, ["--resume", "a", "--no-save"])

    assert result.exit_code == 0, result.output
    assert env.captured["prompt"] == "task a"
    assert env.captured["config"]["execution"].resume_run_id == "a"


@pytest.mark.parametrize("args", [["--resume", "last"], ["--resume", "done-run"], ["--resume", "missing"]])
def test_resume_without_interrupted_run_fails(env, args):
    _seed([("done-run", "old task", True)])

    result = CliRunner().invoke(run_cmd.app, [*args, "--no-save"])

    assert result.exit_code == 1, result.output
    assert "No interrupted durable run" in result.output
    assert "config" not in env.captured


@pytest.mark.parametrize(
    "args",
    [
        ["--durable", "--agent", "reviewer", "hi"],
        ["--durable", "--profile", "hi"],
        ["--durable", "--attach", "s1", "hi"],
        ["--resume", "last", "--worktree"],
        ["--durable", "--worktree", "hi"],
    ],
)
def test_unsupported_surfaces_are_rejected(env, args):
    result = CliRunner().invoke(run_cmd.app, args)

    assert result.exit_code == 1, result.output
    assert env.output.errors
    assert "config" not in env.captured


def test_resume_requires_explicit_selector(env):
    _seed([("crashed-run", "recorded prompt", False)])
    result = CliRunner().invoke(run_cmd.app, ["--resume", "--no-save"])

    assert result.exit_code == 2
    assert "Specify" in result.output and "run ID" in result.output
    assert not env.captured


def test_durable_cli_refuses_project_with_active_run(env):
    from praisonaiagents.session.store import FileLock

    _seed([("active-run", "in progress", False)])
    runner = CliRunner()
    with FileLock(run_cmd._durable_journal_path() + ".active"):
        for args in (["--resume", "last"], ["--durable", "new run"]):
            result = runner.invoke(run_cmd.app, ["--no-save", *args])
            assert result.exit_code == 1, result.output
            assert "Another durable run is active" in result.output
            assert not env.captured

    result = runner.invoke(run_cmd.app, ["--resume", "last", "--no-save"])
    assert result.exit_code == 0, result.output
    assert env.captured["prompt"] == "in progress"


@pytest.mark.parametrize("option", [["--continue"], ["--session", "prior"], ["--pick"], ["--fork"]])
def test_durable_cli_rejects_session_continuation(env, option):
    result = CliRunner().invoke(run_cmd.app, ["--durable", *option, "hi"])

    assert result.exit_code == 1, result.output
    assert "session continuation" in result.output
    assert not env.captured


def test_resume_does_not_cross_working_directories(env, monkeypatch, tmp_path):
    monkeypatch.setattr("praisonai_code.cli.utils.project.get_project_id", lambda: "same-project")
    _seed([("crashed-run", "recorded prompt", False)])
    other = tmp_path / "subdir"
    other.mkdir()
    monkeypatch.chdir(other)

    result = CliRunner().invoke(run_cmd.app, ["--resume", "last"])

    assert result.exit_code == 1, result.output
    assert "No interrupted durable run" in result.output
    assert not env.captured


def test_resume_preserves_structured_stdout(env, monkeypatch):
    _seed([("crashed-run", "recorded prompt", False)])
    monkeypatch.setattr(run_cmd, "_run_prompt", lambda *a, **kw: print('{"result":"ok"}'))

    result = CliRunner().invoke(run_cmd.app, ["--resume", "last", "--output", "json"])

    assert result.exit_code == 0, result.output
    assert "Resuming interrupted run" not in result.output
    assert result.output.strip().endswith('{"result":"ok"}')
