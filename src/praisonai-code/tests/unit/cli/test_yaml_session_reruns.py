"""A session declared in agents YAML is reused by runs that still do their tasks."""

import logging
import sys
import types

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands import run as run_cmd
from praisonai_code.cli.state import yaml_run_session as yrs

TASKS = """
framework: praisonai
roles:
  first:
    role: First
    goal: write
    backstory: help
    tasks:
      one: {description: Do ONE, expected_output: text}
  second:
    role: Second
    goal: write
    backstory: help
    tasks:
      two: {description: Do TWO, expected_output: text}
"""


@pytest.fixture
def store(monkeypatch, tmp_path):
    from praisonaiagents.session import store as store_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(store_module, "_default_store", None)
    return store_module.get_default_session_store()


def _save(store, statuses, session_id="job"):
    state = {
        "state": {"seen": 1},
        "tasks": {str(i): {"status": s, "result": f"r{i}"} for i, s in enumerate(statuses)},
        "tasks_fingerprint": "abc",
        "tasks_fingerprint_version": 2,
    }
    assert store.update_session_metadata(session_id, team_session_state=state)
    return state


def _team_state(store, session_id="job"):
    return store.get_session(session_id).metadata["team_session_state"]


@pytest.mark.parametrize(
    ("statuses", "kept"),
    [
        (["completed", "completed"], []),
        (["completed", "failed", "failed"], ["0"]),
        (["completed", "failed", "completed"], ["0"]),
        (["completed", "not started"], ["0"]),
        (["failed", "not started"], []),
    ],
)
def test_begin_declared_run_keeps_only_work_before_the_stop(store, statuses, kept):
    _save(store, statuses)
    yrs.begin_declared_run("job")
    state = _team_state(store)
    assert list(state["tasks"]) == kept
    assert state["state"] == {"seen": 1}
    assert ("tasks_fingerprint" in state) is bool(kept)


def test_begin_declared_run_does_not_create_a_session(store):
    yrs.begin_declared_run("missing")
    assert not store.session_exists("missing")


def _apply(path, **kw):
    flags = dict(cli_session=None, cli_create_session=False, cli_continue=False)
    return yrs.apply_yaml_session_defaults(str(path), **{**flags, **kw})


def test_no_save_runs_alone_and_leaves_the_saved_run(store, tmp_path):
    path = tmp_path / "agents.yaml"
    path.write_text("session_id: job\n" + TASKS)
    saved = _save(store, ["completed"])
    assert _apply(path, cli_no_save=True) == (None, False)
    assert _team_state(store) == saved


@pytest.mark.parametrize("key", ["session", "session_id"])
@pytest.mark.parametrize("value", ["{id: x}", "[x]", "true"])
def test_session_settings_are_not_a_session_name(store, tmp_path, caplog, key, value):
    path = tmp_path / "agents.yaml"
    path.write_text(f"{key}: {value}\nrun: {{max: 3}}\n" + TASKS)
    with caplog.at_level(logging.WARNING, logger=yrs.__name__):
        assert _apply(path) == (None, False)
    assert f"'{key}' in" in caplog.text


@pytest.mark.parametrize(("value", "expected"), [("42", "42"), ("2026-01-02", "2026-01-02")])
def test_unquoted_scalars_still_name_a_session(store, tmp_path, value, expected):
    path = tmp_path / "agents.yaml"
    path.write_text(f"session_id: {value}\n" + TASKS)
    assert _apply(path) == (expected, True)


@pytest.mark.parametrize(
    ("extra", "flags"),
    [
        ("process: workflow\n", {}),
        ("type: job\n", {}),
        ("workflow: {}\nsteps: []\n", {}),
        ("", {"cli_framework": "crewai"}),
    ],
)
def test_runs_that_cannot_keep_a_session_ignore_it(store, tmp_path, caplog, extra, flags):
    path = tmp_path / "agents.yaml"
    path.write_text("session_id: job\n" + extra + TASKS)
    with caplog.at_level(logging.WARNING, logger=yrs.__name__):
        assert _apply(path, **flags) == (None, False)
    assert "Session 'job'" in caplog.text
    # Asking for the session in the file as well is still reported by the run.
    path.write_text("session_id: job\ncreate_session: true\n" + extra + TASKS)
    assert _apply(path, **flags) == ("job", True)


@pytest.fixture
def team(store, monkeypatch, tmp_path):
    """Run agents.yaml for real, with the model replaced by a recorder."""
    pytest.importorskip("praisonai")
    from praisonaiagents.config import loader
    from praisonaiagents.llm import LLM
    from praisonaiagents.llm.openai_client import OpenAIClient

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("PRAISONAI_TELEMETRY_DISABLED", "true")
    for key in ("_config_cache", "_config_loaded", "_defaults_has_values"):
        monkeypatch.setattr(loader, key, getattr(loader, key))
    loader.clear_config_cache()
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda *args, **kwargs: "gpt-4o-mini",
    )
    world = types.SimpleNamespace(done=[], histories=[], broken=None)

    def reply(text, history):
        name = "ONE" if "Do ONE" in text else "TWO" if "Do TWO" in text else None
        if name is None:
            return "ok"
        if name == world.broken:
            raise RuntimeError("model unavailable")
        world.done.append(name)
        world.histories.append(len(history))
        return f"answer {name}"

    def llm_answer(self, prompt=None, chat_history=None, **kwargs):
        return reply(str(prompt), chat_history or [])

    async def allm_answer(self, prompt=None, chat_history=None, **kwargs):
        return llm_answer(self, prompt, chat_history)

    def completion(self, messages, **kwargs):
        history = [m for m in messages if m["role"] != "system"]
        message = types.SimpleNamespace(
            content=reply(str(history[-1]["content"]), history[:-1]), role="assistant",
            tool_calls=None, parsed=None, refusal=None,
        )
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=message, finish_reason="stop")], usage=None
        )

    async def acompletion(self, messages, **kwargs):
        return completion(self, messages)

    monkeypatch.setattr(LLM, "get_response", llm_answer)
    monkeypatch.setattr(LLM, "get_response_async", allm_answer)
    monkeypatch.setattr(OpenAIClient, "create_completion", completion)
    monkeypatch.setattr(OpenAIClient, "acreate_completion", acompletion)

    path = tmp_path / "agents.yaml"
    path.write_text("session_id: job\n" + TASKS)

    def run(*flags):
        args = ["--no-checkpoint", *flags, "agents.yaml"]
        monkeypatch.setattr(sys, "argv", ["praisonai", "run", *args])
        world.done, world.histories = [], []
        world.exit_code = CliRunner().invoke(run_cmd.app, args).exit_code
        return world.done

    world.run, world.path = run, path
    return world


@pytest.mark.parametrize("flags", [[], ["--profile"]])
def test_a_finished_declared_run_is_done_again_with_its_conversation(team, flags):
    assert team.run(*flags) == ["ONE", "TWO"]
    assert team.histories == [0, 0]
    assert team.run(*flags) == ["ONE", "TWO"]
    assert team.exit_code == 0
    assert all(length > 0 for length in team.histories)


def test_explicit_resume_still_restores_the_finished_run(team):
    team.run()
    assert team.run("--session", "job") == []
    assert team.run("--continue") == []
    assert team.exit_code == 0


def test_a_stopped_declared_run_resumes_where_it_stopped(team):
    team.broken = "TWO"
    assert team.run() == ["ONE"]
    assert team.exit_code == 1
    team.broken = None
    assert team.run() == ["TWO"]
    assert team.exit_code == 0
    assert team.run() == ["ONE", "TWO"]


def test_no_save_does_the_tasks_without_touching_the_session(team, store):
    team.run()
    saved = _team_state(store)
    assert team.run("--no-save") == ["ONE", "TWO"]
    assert _team_state(store) == saved
