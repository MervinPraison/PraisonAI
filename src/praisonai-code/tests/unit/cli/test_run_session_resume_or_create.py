"""Verify opt-in creation of a caller-selected session ID (issue #7883)."""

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
    real_prompt = run_cmd._run_prompt
    monkeypatch.setattr(
        run_cmd, "_run_prompt", lambda prompt, **kw: captured.update(kw, prompt=prompt)
    )
    return types.SimpleNamespace(output=output, captured=captured, real_prompt=real_prompt)


def test_unknown_session_id_is_passed_through_for_creation(env):
    result = CliRunner().invoke(
        run_cmd.app, ["--session", "ci-pr-1234", "--create-session", "hi"]
    )

    assert result.exit_code == 0, result.output
    assert env.captured["session"] == "ci-pr-1234"
    assert env.captured["create_session"] is True
    assert not env.output.errors


@pytest.mark.parametrize(
    "extra", [[], ["--fork"]]
)
def test_resume_and_fork_still_require_an_existing_session(env, monkeypatch, extra):
    monkeypatch.setattr(run_cmd, "_run_prompt", env.real_prompt)
    result = CliRunner().invoke(
        run_cmd.app, ["--session", "missing-id", *extra, "hi"]
    )

    assert result.exit_code == 1, result.output
    assert env.output.errors == ["Session not found: missing-id"]
    assert not env.captured


@pytest.mark.parametrize("flags", [[], ["--session", "id", "--fork"], ["--session", "id", "--no-save"]])
def test_invalid_create_session_combinations_fail_before_running(env, flags):
    result = CliRunner().invoke(run_cmd.app, ["--create-session", *flags, "hi"])

    assert result.exit_code == 1, result.output
    assert env.output.errors[0].startswith("--create-session requires --session")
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

    run_cmd._run_from_file("agents.yaml", session="nightly-job", create_session=True)

    args = seen["args"]
    assert args.resume_session == "nightly-job"
    assert args.auto_save == "nightly-job"
    assert "Starting new session: nightly-job" in env.output.infos
    assert not env.output.errors


@pytest.mark.parametrize("mode", ["direct", "custom", "yaml", "profiled"])
def test_explicit_session_creation_persists_and_resumes(monkeypatch, tmp_path, mode):
    from praisonai_code.cli.state.project_sessions import (
        get_project_session_store,
        session_exists_anywhere,
    )
    from praisonaiagents.config import loader
    from praisonaiagents.llm import LLM
    from praisonaiagents.llm.openai_client import OpenAIClient
    from praisonaiagents.session import store

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_TELEMETRY_DISABLED", "true")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(store, "_default_store", None)
    for key in ("_config_cache", "_config_loaded", "_defaults_has_values"):
        monkeypatch.setattr(loader, key, getattr(loader, key))
    loader.clear_config_cache()

    monkeypatch.setattr(run_cmd, "_try_attach_runtime", lambda *args, **kwargs: False)
    monkeypatch.setattr(run_cmd, "_maybe_autostart_runtime", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda *args, **kwargs: "gpt-4o-mini",
    )

    def answer(*args, **kwargs):
        return "deterministic answer"

    async def async_answer(*args, **kwargs):
        return answer(*args, **kwargs)

    def native_answer(*args, **kwargs):
        message = types.SimpleNamespace(
            content=answer(), role="assistant", tool_calls=None, parsed=None, refusal=None
        )
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=message, finish_reason="stop")], usage=None
        )

    async def async_native_answer(*args, **kwargs):
        return native_answer(*args, **kwargs)

    monkeypatch.setattr(LLM, "get_response", answer)
    monkeypatch.setattr(LLM, "get_response_async", async_answer)
    monkeypatch.setattr(OpenAIClient, "create_completion", native_answer)
    monkeypatch.setattr(OpenAIClient, "acreate_completion", async_native_answer)

    opts = ["--output", "json", "--model", "gpt-4o-mini", "--session", "stable.job"]
    first_target, second_target = "first prompt", "second prompt"
    if mode == "custom":
        monkeypatch.setattr(
            "praisonai_code.cli.features.custom_definitions.load_agent_from_name",
            lambda name: {"name": name, "role": "Assistant", "goal": "Complete the task"},
        )
        opts.extend(["--agent", "test-agent"])
    elif mode == "profiled":
        opts.append("--profile")
    elif mode == "yaml":
        pytest.importorskip("praisonai")
        first_target = second_target = "agents.yaml"
        (tmp_path / first_target).write_text(
            "framework: praisonai\n"
            "roles:\n"
            "  writer:\n"
            "    role: writer\n"
            "    goal: write\n"
            "    backstory: help\n"
            "    tasks:\n"
            "      write:\n"
            "        description: Write a reply\n"
            "        expected_output: A reply\n"
        )
        opts.append("--no-checkpoint")

    def run(args):
        # The YAML wrapper reads the original process argv when it runs the team.
        monkeypatch.setattr(sys, "argv", ["praisonai", "run", *args])
        result = CliRunner().invoke(run_cmd.app, args)
        assert result.exit_code == 0, result.output

    assert not session_exists_anywhere("stable.job")
    run([*opts, "--create-session", first_target])
    assert session_exists_anywhere("stable.job")
    run([*opts, second_target])

    if mode == "yaml":
        state = store.get_default_session_store().get_session("stable.job").metadata
        assert state["team_session_state"]["tasks"]["0"]["result"] == "deterministic answer"
    else:
        history = get_project_session_store().get_chat_history("stable.job")
        assert [message["content"] for message in history if message["role"] == "user"] == [
            first_target, second_target
        ]

    if mode == "custom":
        project_store = get_project_session_store()
        run([*opts, "--no-save", "unsaved prompt"])
        history = project_store.get_chat_history("stable.job")
        assert [message["content"] for message in history if message["role"] == "user"] == [
            first_target, second_target
        ]

        from praisonaiagents.session.hierarchy import HierarchicalSessionStore

        original_fork = HierarchicalSessionStore.fork_session
        forked = []

        def capture_fork(self, *args, **kwargs):
            session_id = original_fork(self, *args, **kwargs)
            forked.append(session_id)
            return session_id

        monkeypatch.setattr(HierarchicalSessionStore, "fork_session", capture_fork)
        run([*opts, "--fork", "child prompt"])
        assert len(forked) == 1
        child = project_store.get_chat_history(forked[0])
        assert [message["content"] for message in child if message["role"] == "user"] == [
            first_target, second_target, "child prompt"
        ]
        assert project_store.get_chat_history("stable.job") == history
