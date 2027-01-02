"""Verify opt-in creation of a caller-selected session ID (issue #7883)."""

import json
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


@pytest.mark.parametrize(
    ("extra_flags", "yaml_controls", "expected_create", "expected_model"),
    [
        ([], "", True, "recorded-model"),
        (["--model", "explicit-model"], "", True, "explicit-model"),
        (["--create-session"], "require_existing_session: true\n", True, "recorded-model"),
        (["--no-save"], "", False, "recorded-model"),
    ],
)
def test_yaml_session_uses_normal_cli_resolution(
    env, monkeypatch, tmp_path, extra_flags, yaml_controls, expected_create, expected_model
):
    agents = tmp_path / "agents.yaml"
    agents.write_text("session_id: job\n" + yaml_controls, encoding="utf-8")
    seen_models = []
    execution = {}

    def check_credentials(*, model, **kwargs):
        seen_models.append(model)
        return model or "default-model"

    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard", check_credentials
    )
    monkeypatch.setattr(
        "praisonai_code.cli.state.project_sessions.find_session_model",
        lambda session_id: "recorded-model" if session_id == "job" else None,
    )
    monkeypatch.setattr(
        "praisonai_code.cli.state.project_sessions.session_exists_anywhere",
        lambda session_id: session_id == "job",
    )
    monkeypatch.setattr(
        run_cmd, "_run_from_file", lambda *args, **kwargs: execution.update(kwargs)
    )
    result = CliRunner().invoke(
        run_cmd.app, ["--no-checkpoint", *extra_flags, str(agents)]
    )

    assert result.exit_code == 0, result.output
    assert seen_models == [expected_model]
    assert execution["model"] == expected_model
    assert execution["session"] == "job"
    assert execution["create_session"] is expected_create


@pytest.mark.parametrize("exists", [False, True])
def test_yaml_fork_uses_only_an_existing_session(env, monkeypatch, tmp_path, exists):
    from praisonai_code.cli.state import project_sessions
    from praisonaiagents.session.hierarchy import HierarchicalSessionStore

    agents = tmp_path / "agents.yaml"
    agents.write_text("session_id: job\n", encoding="utf-8")
    forks = []
    executed = []

    class FakePraisonAI:
        def __init__(self, *args, **kwargs):
            self.config_list = [{}]

        def run(self):
            executed.append(self.args.resume_session)
            return "done"

    mock_cli = types.ModuleType("praisonai_code.cli.main")
    mock_cli.PraisonAI = FakePraisonAI
    monkeypatch.setitem(sys.modules, "praisonai_code.cli.main", mock_cli)
    monkeypatch.setattr(
        project_sessions, "session_exists_anywhere", lambda sid: sid == "job" and exists
    )
    monkeypatch.setattr(
        HierarchicalSessionStore, "fork_session", lambda self, sid: forks.append(sid) or "child"
    )
    recorded = []
    monkeypatch.setattr(
        run_cmd, "_record_session_usage", lambda *args, **kwargs: recorded.append(kwargs)
    )
    result = CliRunner().invoke(run_cmd.app, ["--no-checkpoint", "--fork", str(agents)])

    if exists:
        assert result.exit_code == 0, result.output
        assert forks == ["job"]
        assert executed == ["child"]
        # YAML agents never write their own totals to the session.
        assert recorded == [{"agent_saves_totals": False}]
    else:
        assert result.exit_code != 0, result.output
        assert "Session not found: job" in result.output
        assert forks == []
        assert executed == []


@pytest.mark.parametrize("picked", ["interactive-choice", None])
def test_yaml_session_does_not_override_interactive_pick(env, monkeypatch, tmp_path, picked):
    from praisonai_code.cli.commands import session as session_command

    agents = tmp_path / "agents.yaml"
    agents.write_text("session_id: job\n", encoding="utf-8")
    execution = {}
    picker_calls = []

    def terminal_output():
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        return env.output

    monkeypatch.setattr(run_cmd, "get_output_controller", terminal_output)
    monkeypatch.setattr(
        session_command, "_pick_session", lambda output: picker_calls.append(output) or picked
    )
    monkeypatch.setattr(
        run_cmd, "_run_from_file", lambda *args, **kwargs: execution.update(kwargs)
    )
    result = CliRunner().invoke(run_cmd.app, ["--no-checkpoint", "--pick", str(agents)])

    assert picker_calls == [env.output]
    if picked is not None:
        assert result.exit_code == 0, result.output
        assert execution["session"] == picked
        assert execution["create_session"] is False
    else:
        assert result.exit_code != 0, result.output
        assert not execution


def test_yaml_identity_does_not_allow_create_with_fork(env, monkeypatch, tmp_path):
    agents = tmp_path / "agents.yaml"
    agents.write_text("session_id: job\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda **kwargs: calls.append("credentials") or "default-model",
    )
    result = CliRunner().invoke(run_cmd.app, ["--fork", "--create-session", str(agents)])

    assert result.exit_code != 0, result.output
    assert "cannot be used with --fork" in result.output
    assert not calls


@pytest.mark.parametrize("key", ["require_existing_session", "create_session"])
def test_yaml_invalid_session_control_stops_before_credentials(env, monkeypatch, tmp_path, key):
    agents = tmp_path / "agents.yaml"
    agents.write_text(f"session_id: job\n{key}: tru\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda **kwargs: calls.append("credentials") or "default-model",
    )
    monkeypatch.setattr(run_cmd, "_run_from_file", lambda *a, **k: calls.append("execute"))

    result = CliRunner().invoke(run_cmd.app, ["--no-checkpoint", str(agents)])

    assert result.exit_code != 0, result.output
    assert key in result.output
    assert not calls


def test_yaml_invalid_session_control_preserves_json_envelope(env, monkeypatch, tmp_path):
    agents = tmp_path / "agents.yaml"
    agents.write_text("session_id: job\ncreate_session: tru\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda **kwargs: calls.append("credentials"),
    )

    result = CliRunner().invoke(
        run_cmd.app, ["--output", "json", "--no-checkpoint", str(agents)]
    )

    assert result.exit_code == 1
    assert json.loads(result.stdout) == {"result": None, "status": "failed"}
    assert "create_session must be a boolean" in result.stderr
    assert not calls


@pytest.mark.parametrize(("declaration", "flags"), [
    ("require_existing_session: true\n", []),
    ("create_session: false\n", []),
    ("", ["--session", "job"]),
])
def test_yaml_no_save_still_requires_explicitly_existing_session(
    env, tmp_path, declaration, flags
):
    agents = tmp_path / "agents.yaml"
    agents.write_text("session_id: job\n" + declaration, encoding="utf-8")

    result = CliRunner().invoke(
        run_cmd.app, ["--no-checkpoint", "--no-save", *flags, str(agents)]
    )

    assert result.exit_code == 1
    assert "Session not found: job" in result.output


@pytest.mark.parametrize(
    "declaration",
    [
        "run:\n  session_id: job\n  require_existng_session: true\n",
        "session_id: root\nrun:\n  session_id: job\n  require_existng_session: true\n",
    ],
)
def test_yaml_unknown_nested_session_field_stops_before_credentials(
    env, monkeypatch, tmp_path, declaration
):
    agents = tmp_path / "agents.yaml"
    agents.write_text(declaration, encoding="utf-8")
    calls = []
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda **kwargs: calls.append("credentials") or "default-model",
    )
    monkeypatch.setattr(run_cmd, "_run_from_file", lambda *a, **k: calls.append("execute"))

    result = CliRunner().invoke(run_cmd.app, ["--no-checkpoint", str(agents)])

    assert result.exit_code != 0, result.output
    assert "require_existng_session" in result.output
    assert not calls


def test_cli_session_overrides_unknown_yaml_run_flag(env, monkeypatch, tmp_path):
    agents = tmp_path / "agents.yaml"
    agents.write_text(
        "run:\n  session_id: job\n  require_existng_session: true\n", encoding="utf-8"
    )
    execution = {}
    monkeypatch.setattr(
        run_cmd, "_run_from_file", lambda *args, **kwargs: execution.update(kwargs)
    )
    result = CliRunner().invoke(
        run_cmd.app, ["--no-checkpoint", "--session", "explicit", str(agents)]
    )

    assert result.exit_code == 0, result.output
    assert execution["session"] == "explicit"
    assert execution["create_session"] is False


def test_yaml_declarative_session_id_full_cli_path(no_memory_models, monkeypatch, tmp_path):
    """E2E: ``praisonai run agents.yaml`` with only YAML ``session_id`` (no CLI flags)."""
    pytest.importorskip("praisonai")
    from praisonai_code.cli.state.project_sessions import session_exists_anywhere
    from praisonaiagents.config import loader
    from praisonaiagents.llm import LLM
    from praisonaiagents.llm.openai_client import OpenAIClient
    from praisonaiagents.session import store

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-offline")
    monkeypatch.setenv("PRAISONAI_TELEMETRY_DISABLED", "true")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(store, "_default_store", None)
    for key in ("_config_cache", "_config_loaded", "_defaults_has_values"):
        monkeypatch.setattr(loader, key, getattr(loader, key))
    loader.clear_config_cache()

    monkeypatch.setattr(run_cmd, "_try_attach_runtime", lambda *a, **k: False)
    monkeypatch.setattr(run_cmd, "_maybe_autostart_runtime", lambda *a, **k: None)
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda *a, **k: "gpt-4o-mini",
    )

    def answer(*a, **k):
        return "yaml session turn"

    monkeypatch.setattr(LLM, "get_response", answer)
    monkeypatch.setattr(LLM, "get_response_async", lambda *a, **k: answer())
    monkeypatch.setattr(
        OpenAIClient,
        "create_completion",
        lambda *a, **k: types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(
                        content=answer(), role="assistant", tool_calls=None, parsed=None, refusal=None
                    ),
                    finish_reason="stop",
                )
            ],
            usage=None,
        ),
    )
    async def answer_async(*a, **k):
        return OpenAIClient.create_completion(*a, **k)

    monkeypatch.setattr(OpenAIClient, "acreate_completion", answer_async)

    yaml_path = "agents.yaml"
    (tmp_path / yaml_path).write_text(
        "session_id: declarative-e2e\n"
        "framework: praisonai\n"
        "roles:\n"
        "  writer:\n"
        "    role: writer\n"
        "    goal: write\n"
        "    backstory: help\n"
        "    tasks:\n"
        "      write:\n"
        "        description: Write a reply\n"
        "        expected_output: A reply\n",
        encoding="utf-8",
    )

    def invoke(args):
        monkeypatch.setattr(sys, "argv", ["praisonai", "run", *args])
        result = CliRunner().invoke(
            run_cmd.app,
            ["--output", "json", "--model", "gpt-4o-mini", "--no-checkpoint", *args],
        )
        assert result.exit_code == 0, result.output
        return result

    assert not session_exists_anywhere("declarative-e2e")
    unsaved = invoke(["--no-save", yaml_path])
    assert json.loads(unsaved.stdout)["status"] == "ok"
    assert not session_exists_anywhere("declarative-e2e")

    first = invoke([yaml_path])
    assert "Starting new session: declarative-e2e" in first.output
    assert session_exists_anywhere("declarative-e2e")

    second = invoke([yaml_path])
    assert "Resuming session: declarative-e2e" in second.output


def test_yaml_file_session_id_without_cli_flags(env, monkeypatch, tmp_path):
    agents = tmp_path / "agents.yaml"
    agents.write_text(
        "session_id: yaml-stable-id\nroles:\n  a:\n    goal: do work\n    backstory: test\n",
        encoding="utf-8",
    )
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

    from praisonai_code.cli.state.yaml_run_session import apply_yaml_session_defaults

    session_id, create = apply_yaml_session_defaults(
        str(agents),
        cli_session=None,
        cli_create_session=False,
        cli_continue=False,
    )
    run_cmd._run_from_file(
        str(agents), session=session_id, create_session=create
    )

    args = seen["args"]
    assert args.resume_session == "yaml-stable-id"
    assert args.auto_save == "yaml-stable-id"
    assert "Starting new session: yaml-stable-id" in env.output.infos
    assert not env.output.errors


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
def test_explicit_session_creation_persists_and_resumes(
    no_memory_models, monkeypatch, tmp_path, mode
):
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
    # Title in this process: a detached one would escape the test's patches.
    monkeypatch.setattr(
        "praisonai_code.cli.utils.detached.spawn_detached_python",
        lambda *args, **kwargs: False,
    )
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


def test_continue_and_fork_branch_the_last_session(env, monkeypatch):
    """``run --continue --fork`` works like ``run --session <last> --fork``."""
    monkeypatch.setattr(
        "praisonai_code.cli.state.project_sessions.find_last_session", lambda *a, **k: "last-one"
    )

    result = CliRunner().invoke(run_cmd.app, ["--continue", "--fork", "hi"])

    assert result.exit_code == 0, result.output
    assert env.captured["session"] == "last-one"
    assert env.captured["fork"] is True
    assert env.captured["continue_session"] is False


def test_continue_and_fork_without_a_session_start_a_new_one(env, monkeypatch):
    monkeypatch.setattr(
        "praisonai_code.cli.state.project_sessions.find_last_session", lambda *a, **k: None
    )

    result = CliRunner().invoke(run_cmd.app, ["--continue", "--fork", "hi"])

    assert result.exit_code == 0, result.output
    assert (env.captured["session"], env.captured["fork"]) == (None, False)
    assert env.captured["continue_session"] is True


@pytest.mark.parametrize("args", [["--fork", "hi"], ["--continue", "--session", "a", "--fork", "hi"]])
def test_fork_still_needs_exactly_one_source(env, args):
    result = CliRunner().invoke(run_cmd.app, args)

    assert result.exit_code == 1
    assert not env.captured
