"""``praisonai run --session <id>`` resumes the id or creates it (Issue #7883).

Core ``Session(session_id=...)`` adopts a caller-chosen id and creates it when
absent. The CLI matches that: an unknown ``--session`` id starts a new session
with that exact id. ``--require-existing-session`` keeps the old "Session not
found" error, and ``--fork`` still needs an existing session.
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
        self.infos = []

    is_json_mode = False
    is_quiet = False

    def emit_event(self, *a, **k):
        pass

    emit_start = emit_result = emit_error = emit_event

    def print_info(self, message):
        self.infos.append(message)
        print(f"INFO: {message}")

    def print_warning(self, message):
        print(f"WARNING: {message}")

    def print_success(self, message):
        print(f"OK: {message}")

    def print_error(self, message, code=None, remediation=None):
        self.errors.append(message)
        print(f"ERROR: {message}")


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    output = _Output()
    monkeypatch.setattr(run_cmd, "get_output_controller", lambda: output)
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda *a, **k: "gpt-4o-mini",
    )
    monkeypatch.setattr(
        run_cmd, "resolve_config", lambda: (_ for _ in ()).throw(ValueError())
    )
    captured = {}
    monkeypatch.setattr(
        run_cmd, "_run_prompt", lambda prompt, **kw: captured.update(kw, prompt=prompt)
    )
    return types.SimpleNamespace(output=output, captured=captured)


def test_unknown_session_id_is_passed_through_for_creation(env):
    result = CliRunner().invoke(run_cmd.app, ["hi", "--session", "ci-pr-1234"])

    assert result.exit_code == 0, result.output
    assert env.captured["session"] == "ci-pr-1234"
    assert not env.output.errors


@pytest.mark.parametrize(
    "extra", [["--require-existing-session"], ["--fork"]]
)
def test_strict_and_fork_still_require_an_existing_session(env, extra):
    result = CliRunner().invoke(
        run_cmd.app, ["hi", "--session", "missing-id", *extra]
    )

    assert result.exit_code == 1, result.output
    assert env.output.errors == ["Session not found: missing-id"]
    assert not env.captured


def test_require_existing_session_needs_session(env):
    result = CliRunner().invoke(run_cmd.app, ["hi", "--require-existing-session"])

    assert result.exit_code == 1, result.output
    assert "--require-existing-session requires --session" in env.output.errors
    assert not env.captured


def test_yaml_run_creates_session_with_the_exact_id(env, monkeypatch):
    seen = {}

    class _FakePraisonAI:
        def __init__(self, *a, **k):
            self.config_list = [{}]
            self.args = None

        def run(self):
            seen["args"] = self.args
            return "done"

    fake_main = types.ModuleType("praisonai_code.cli.main")
    fake_main.PraisonAI = _FakePraisonAI
    monkeypatch.setitem(sys.modules, "praisonai_code.cli.main", fake_main)

    run_cmd._run_from_file("agents.yaml", session="nightly-job")

    args = seen["args"]
    assert args.resume_session == "nightly-job"
    assert args.auto_save == "nightly-job"
    assert "Starting new session: nightly-job" in env.output.infos
    assert not env.output.errors
