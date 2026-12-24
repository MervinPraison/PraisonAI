"""A session declared in agents YAML is reused by runs that still do their tasks."""

import importlib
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


def _apply(path, **kw):
    flags = dict(cli_session=None, cli_create_session=False, cli_continue=False)
    return yrs.apply_yaml_session_defaults(str(path), **{**flags, **kw})


def test_no_save_runs_alone_and_leaves_the_saved_run(store, tmp_path):
    path = tmp_path / "agents.yaml"
    path.write_text("session_id: job\n" + TASKS)
    saved = _save(store, ["completed"])
    assert _apply(path, cli_no_save=True) == (None, False)
    assert _team_state(store) == saved


@pytest.mark.parametrize("setting", ["require_existing_session: true", "create_session: false"])
def test_no_save_does_not_drop_a_required_session(store, tmp_path, setting):
    path = tmp_path / "agents.yaml"
    path.write_text(f"session_id: job\n{setting}\n" + TASKS)
    _save(store, ["completed"])
    with pytest.raises(ValueError, match="existing session 'job'.*--no-save"):
        _apply(path, cli_no_save=True)


@pytest.mark.parametrize("settings", [
    "session_id: job\nrequire_existing_session: true\ncreate_session: sometimes\n",
    "run: {session_id: job, require_existing_session: true, max: 3}\n",
    "session_id: job\nrun: {create_session: false, max: 3}\n",
])
def test_a_malformed_setting_does_not_drop_a_required_session(store, tmp_path, settings):
    path = tmp_path / "agents.yaml"
    path.write_text(settings + "process: workflow\n" + TASKS)
    with pytest.raises(ValueError, match="only in the existing session 'job'"):
        _apply(path)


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


NO_SESSION_RUNS = pytest.mark.parametrize(
    ("extra", "flags"),
    [
        ("process: workflow\n", {}),
        ("type: job\n", {}),
        ("workflow: {}\nsteps: []\n", {}),
        ("", {"cli_framework": "crewai"}),
    ],
)


@NO_SESSION_RUNS
@pytest.mark.parametrize(
    "settings",
    [
        "session_id: job\n",
        "session_id: job\ncreate_session: true\n",
        "session_id: job\nrun: {max: 3}\n",
        "session_id: job\nrun: nightly\n",
        "session_id: job\ncreate_session: sometimes\n",
        "run: {session_id: job, max: 3}\n",
    ],
)
def test_runs_that_cannot_keep_a_session_ignore_it(store, tmp_path, caplog, extra, flags, settings):
    path = tmp_path / "agents.yaml"
    path.write_text(settings + extra + TASKS)
    with caplog.at_level(logging.WARNING, logger=yrs.__name__):
        assert _apply(path, **flags) == (None, False)
    assert "ignored: workflow files and frameworks without session support" in caplog.text


@NO_SESSION_RUNS
@pytest.mark.parametrize("setting", ["require_existing_session: true", "create_session: false"])
def test_a_required_session_is_not_dropped_silently(store, tmp_path, extra, flags, setting):
    path = tmp_path / "agents.yaml"
    path.write_text(f"session_id: job\n{setting}\n" + extra + TASKS)
    with pytest.raises(ValueError, match="only in the existing session 'job'.*Remove"):
        _apply(path, **flags)


@pytest.mark.parametrize(
    ("run", "named"),
    [("{max: 3}", "max"), ("nightly", "'nightly'"), ("{sesion_id: other}", "sesion_id")],
)
def test_unrelated_run_settings_do_not_stop_a_session(store, tmp_path, caplog, run, named):
    path = tmp_path / "agents.yaml"
    path.write_text(f"session_id: job\nrun: {run}\n" + TASKS)
    with caplog.at_level(logging.WARNING, logger=yrs.__name__):
        assert _apply(path) == ("job", True)
    assert f"is ignored: {named} is not a session setting" in caplog.text


def test_invalid_settings_are_reported_when_the_file_can_keep_a_session(store, tmp_path):
    path = tmp_path / "agents.yaml"
    path.write_text("create_session: sometimes\n" + TASKS)
    with pytest.raises(ValueError, match="create_session must be a boolean"):
        _apply(path)


def test_a_registered_framework_declares_its_own_session_support(store, tmp_path, monkeypatch):
    registry_module = pytest.importorskip("praisonai.framework_adapters.registry")
    from praisonai.framework_adapters.praisonai_adapter import PraisonAIAdapter

    registry = registry_module.FrameworkAdapterRegistry(discover_entry_points=False)
    registry.register("keeps", type("Keeps", (PraisonAIAdapter,), {"name": "keeps"}))
    registry.register("forgets", type("Forgets", (PraisonAIAdapter,), {
        "name": "forgets", "SUPPORTS_SESSION_CONTINUITY": False,
    }))
    monkeypatch.setattr(registry_module, "get_default_registry", lambda: registry)

    path = tmp_path / "agents.yaml"
    path.write_text("session_id: job\n" + TASKS)
    assert _apply(path, cli_framework="keeps") == ("job", True)
    assert _apply(path, cli_framework="forgets") == (None, False)
    assert _apply(path, cli_framework="unknown") == (None, False)
    path.write_text("session_id: job\nprocess: workflow\n" + TASKS)
    assert _apply(path, cli_framework="keeps") == (None, False)


def _broken_lookup(name, flag):
    raise RuntimeError("registry unavailable")


@pytest.mark.parametrize("lookup", [None, _broken_lookup])
def test_the_framework_name_decides_without_the_wrapper_registry(
    store, tmp_path, monkeypatch, lookup
):
    monkeypatch.setattr(
        "praisonai_code._wrapper_bridge.optional_wrapper_attr",
        lambda module, name: lookup if name == "adapter_capability" else None,
    )
    path = tmp_path / "agents.yaml"
    path.write_text("session_id: job\n" + TASKS)
    assert _apply(path, cli_framework="keeps") == (None, False)
    assert _apply(path, cli_framework="PraisonAI") == ("job", True)


def test_the_registry_is_only_loaded_when_it_decides(store, tmp_path, monkeypatch):
    loaded = []
    monkeypatch.setattr(
        "praisonai_code._wrapper_bridge.optional_wrapper_attr",
        lambda module, name: loaded.append(name) if name == "adapter_capability" else None,
    )
    path = tmp_path / "agents.yaml"
    path.write_text("run: {max: 3}\nsession: {reset: daily}\n" + TASKS)
    assert _apply(path, cli_framework="keeps") == (None, False)
    path.write_text("session_id: job\n" + TASKS)
    assert _apply(path) == ("job", True)
    assert loaded == []
    _apply(path, cli_framework="keeps")
    assert len(loaded) == 1


@pytest.mark.parametrize("flags", [{}, {"cli_create_session": True}])
def test_an_older_wrapper_runs_the_file_without_the_session(
    store, tmp_path, monkeypatch, caplog, flags
):
    """It would answer from the saved run, so the session is left alone."""
    from praisonai_code import _wrapper_bridge

    path = tmp_path / "agents.yaml"
    path.write_text("session_id: job\n" + TASKS)
    saved = _save(store, ["completed", "completed"])
    monkeypatch.setattr(
        _wrapper_bridge, "optional_wrapper_attr", lambda *args: type("OldAdapter", (), {})
    )
    with caplog.at_level(logging.WARNING, logger=yrs.__name__):
        assert _apply(path, **flags) == (None, False)
    assert "pip install -U praisonai" in caplog.text
    assert _team_state(store) == saved
    assert _apply(path, cli_session="job") == ("job", False)


@pytest.mark.parametrize("setting", ["require_existing_session: true", "create_session: false"])
def test_an_older_wrapper_does_not_drop_a_required_session(store, tmp_path, monkeypatch, setting):
    path = tmp_path / "agents.yaml"
    path.write_text(f"session_id: job\n{setting}\n" + TASKS)
    monkeypatch.setattr(
        "praisonai_code._wrapper_bridge.optional_wrapper_attr",
        lambda *args: type("OldAdapter", (), {}),
    )
    with pytest.raises(ValueError, match="existing session 'job'.*pip install -U praisonai"):
        _apply(path)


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
        world.histories.append([message["role"] for message in history])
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

    def no_embedding(*args, **kwargs):
        raise RuntimeError("no embedding model in this test")

    # A session turns shared memory on, which looks for an embedding model.
    package = importlib.import_module("praisonaiagents.embedding")
    monkeypatch.setattr(package, "embedding", no_embedding, raising=False)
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
    assert team.histories == [[], []]
    assert team.run(*flags) == ["ONE", "TWO"]
    assert team.exit_code == 0
    assert team.histories == [["user", "assistant"]] * 2
    # The prompts are the same each time, and every turn is still there.
    assert team.run(*flags) == ["ONE", "TWO"]
    assert team.histories == [["user", "assistant"] * 2] * 2


@pytest.mark.parametrize("flags", [[], ["--profile"]])
def test_a_run_that_never_finishes_keeps_the_saved_run(team, store, monkeypatch, flags):
    from praisonaiagents import AgentTeam

    team.run()
    saved = _team_state(store)
    good = team.path.read_text()

    team.path.write_text(good.replace("    goal: write\n", "", 1))
    assert team.run(*flags) == []
    assert team.exit_code == 1
    assert _team_state(store) == saved
    team.path.write_text(good)

    seen = []

    async def stopped(self, *args, **kwargs):
        seen.append(_team_state(store))
        raise RuntimeError("stopped before the save")

    with monkeypatch.context() as patch:
        patch.setattr(AgentTeam, "astart", stopped)
        assert team.run(*flags) == []
        assert team.exit_code == 1
    assert seen == [saved]
    assert _team_state(store) == saved
    assert team.run("--session", "job") == []
    assert team.exit_code == 0


def test_an_edited_task_list_is_not_a_mismatch_after_a_finished_run(team, caplog):
    team.run()
    team.path.write_text(team.path.read_text().replace("Do TWO,", "Do TWO well,"))
    with caplog.at_level(logging.WARNING):
        assert team.run() == ["ONE", "TWO"]
    assert "different task set" not in caplog.text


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


@pytest.mark.parametrize("run", ["{max: 3}", "nightly"])
def test_a_file_with_unrelated_run_metadata_keeps_running(team, run):
    team.path.write_text(f"session_id: job\nrun: {run}\n" + TASKS)
    assert team.run() == ["ONE", "TWO"]
    assert team.exit_code == 0
