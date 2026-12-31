"""``praisonai managed sessions`` on the user's own store, and ``_build_managed``.

The tests save sessions with one store object. The CLI opens its own, so it sees
them as it would after a restart.
"""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import typer
from typer.testing import CliRunner

from praisonai.cli.commands import managed as managed_cli
from praisonai.db import PraisonAIDB
from praisonai.integrations.db_session_adapter import DbSessionAdapter
from praisonai.integrations.managed_agents import AnthropicManagedAgent
from praisonai.integrations.managed_local import LocalManagedAgent
from praisonai.persistence.conversation.base import ConversationSession

SECRET = "hunter2"


class FakeInner:
    """Stands in for the inner Agent, so that no model is called."""

    def __init__(self):
        self.chat_history = []
        self.prompts = []
        self._total_tokens_in, self._total_tokens_out = 12, 5

    def chat(self, prompt, stream=False):
        self.prompts.append(prompt)
        return iter(["re", "sumed"]) if stream else "answer"


def _run(*args, **kwargs):
    return CliRunner().invoke(managed_cli.app, list(args), **kwargs)


def _save_session(store, agent_id):
    """Run one turn of a managed agent on *store* and return the session ID."""
    backend = LocalManagedAgent(
        session_store=store, config={"model": "test-model", "system": "Be brief."}
    )
    backend._inner_agent = FakeInner()
    backend.agent_id, backend.environment_id = agent_id, "env_1"
    backend._execute_sync("Hi")
    return backend._session_id


def _open(url):
    return DbSessionAdapter(PraisonAIDB(database_url=url))


def _set_updated(store, session_id, updated_at):
    conv = store._conversation_store()
    row = conv.get_session(session_id)
    row.updated_at = updated_at
    conv.update_session(row)


@pytest.fixture
def url(tmp_path):
    return f"sqlite:///{tmp_path}/sessions.db"


@pytest.fixture(params=["db", "file"])
def own(request, url, isolated_session_stores):
    """An own store: (CLI options, function that opens the store)."""
    if request.param == "db":
        return ["--db", url], lambda: _open(url)
    return ["--provider", "local"], lambda: isolated_session_stores[1]


@pytest.fixture
def hosted(monkeypatch):
    """The hosted service, with a client that records the calls."""
    client = MagicMock()
    monkeypatch.setattr(managed_cli, "_get_client", lambda: client)
    return client


@pytest.fixture
def resumed(monkeypatch):
    """Give resumed backends a fake inner agent; records their configuration."""
    seen = SimpleNamespace(inner=FakeInner(), config=None, backend=None)

    def ensure(self):
        if self._inner_agent is None:  # set already in the backend that saves
            self._inner_agent = seen.inner
            seen.config, seen.backend = dict(self._cfg), self
        return self._inner_agent

    monkeypatch.setattr(LocalManagedAgent, "_ensure_agent", ensure)
    return seen


# ── own store ────────────────────────────────────────────────────────────────


def test_list_filters_by_agent_and_leaves_out_chat_sessions(own):
    options, open_store = own
    store = open_store()
    first, second = _save_session(store, "agent_a"), _save_session(store, "agent_b")
    store.add_message("chat-1", "user", "not a managed session")

    result = _run("sessions", "list", *options)
    assert result.exit_code == 0, result.output
    assert first in result.output and second in result.output
    assert "chat-1" not in result.output

    result = _run("sessions", "list", "agent_a", *options)
    assert first in result.output and second not in result.output

    result = _run("sessions", "list", "agent_unknown", *options)
    assert result.exit_code == 0 and "No sessions found." in result.output


def test_list_applies_the_limit_after_the_filter(url):
    store = _open(url)
    old, new, other = (_save_session(store, a) for a in ("agent_a", "agent_a", "agent_b"))
    store._conversation_store().create_session(ConversationSession(session_id="chat-1"))
    for age, session_id in enumerate(("chat-1", other, new, old)):
        _set_updated(store, session_id, 1_700_000_000.0 - age)

    result = _run("sessions", "list", "agent_a", "--limit", "1", "--db", url)
    assert result.exit_code == 0, result.output
    assert new in result.output
    assert old not in result.output and other not in result.output


def test_adapter_lists_rows_of_an_earlier_process(url):
    store = _open(url)
    session_id = _save_session(store, "agent_a")
    _set_updated(store, session_id, 1.0)
    store.set_metadata(session_id, {"agent_version": 2})

    (row,) = _open(url).list_sessions(limit=5)
    assert set(row) == {"session_id", "title", "updated_at", "metadata"}
    assert row["session_id"] == session_id
    assert row["metadata"]["agent_id"] == "agent_a"
    assert row["updated_at"] > 1.0, "saving state must refresh updated_at"


def test_get_prints_the_saved_state(own):
    options, open_store = own
    session_id = _save_session(open_store(), "agent_a")

    result = _run("sessions", "get", session_id, *options)
    assert result.exit_code == 0, result.output
    lines = [" ".join(line.split()) for line in result.output.splitlines()]
    for expected in (
        f"ID : {session_id}",
        "Agent : agent_a",
        "Model : test-model",
        "Messages: 2",
        "Input tokens : 12",
        "Output tokens: 5",
    ):
        assert expected in lines


def test_resume_continues_the_saved_conversation(own, resumed):
    options, open_store = own
    session_id = _save_session(open_store(), "agent_a")

    result = _run("sessions", "resume", session_id, "Go on", *options)
    assert result.exit_code == 0, result.output
    assert "resumed" in result.output
    assert resumed.inner.prompts == ["Go on"]
    assert [m["content"] for m in resumed.inner.chat_history] == ["Hi", "answer"]
    assert resumed.config["model"] == "test-model"
    assert resumed.config["system"] == "Be brief."
    history = open_store().get_chat_history(session_id)
    assert [m["content"] for m in history] == ["Hi", "answer", "Go on", "resumed"]


def test_resume_with_a_new_model_keeps_the_saved_instructions(url, resumed):
    session_id = _save_session(_open(url), "agent_a")

    result = _run("sessions", "resume", session_id, "Go on", "--model", "other", "--db", url)
    assert result.exit_code == 0, result.output
    assert resumed.config["model"] == "other"
    assert resumed.config["system"] == "Be brief."


def test_resume_does_not_move_sandboxed_tools_to_this_machine(url, resumed):
    store = _open(url)
    session_id = _save_session(store, "agent_a")
    store.set_metadata(
        session_id, {"compute_provider": "docker", "compute_instance_id": "docker_old"}
    )

    # A model provider does not say where the tools run, so it is refused too.
    for provider in ([], ["--provider", "openai"], ["--provider", "ollama"]):
        result = _run("sessions", "resume", session_id, "Go on", "--db", url, *provider)
        assert result.exit_code == 2, result.output
        assert "Error: this session ran its tools on docker" in result.output
        assert resumed.inner.prompts == []

    result = _run("sessions", "resume", session_id, "Go on", "--db", url, "--provider", "local")
    assert result.exit_code == 0, result.output
    assert "Note: this session ran its tools on docker" in result.output
    assert resumed.inner.prompts == ["Go on"]
    assert resumed.backend._compute_instance_id is None, "the old sandbox is out of reach"


def test_resume_with_an_unknown_provider_is_an_error(url, resumed):
    session_id = _save_session(_open(url), "agent_a")

    result = _run("sessions", "resume", session_id, "Go on", "--db", url, "--provider", "nosuch")
    assert result.exit_code == 1
    assert "Error: Unknown provider 'nosuch'" in result.output
    assert url not in result.output


@pytest.mark.parametrize("session_id", ["session_unknown", "chat-1"])
@pytest.mark.parametrize("command", [["get"], ["resume"], ["delete", "--yes"]])
def test_unknown_id_is_reported_and_not_created(own, resumed, command, session_id):
    options, open_store = own
    open_store().add_message("chat-1", "user", "not a managed session")
    prompt = ["Go on"] if command[0] == "resume" else []

    result = _run("sessions", command[0], session_id, *prompt, *command[1:], *options)
    assert result.exit_code == 1
    assert "Session not found" in result.output
    assert resumed.inner.prompts == []
    assert [row["session_id"] for row in open_store().list_sessions()] == ["chat-1"]


def test_delete_asks_first(own):
    options, open_store = own
    session_id = _save_session(open_store(), "agent_a")

    result = _run("sessions", "delete", session_id, *options, input="n\n")
    assert result.exit_code == 0 and "Deletion cancelled" in result.output
    assert len(open_store().list_sessions()) == 1

    result = _run("sessions", "delete", session_id, *options, input="y\n")
    assert result.exit_code == 0 and "deleted successfully" in result.output
    assert open_store().list_sessions() == []


def test_delete_with_yes_removes_only_that_session(own):
    options, open_store = own
    store = open_store()
    session_id, other = _save_session(store, "agent_a"), _save_session(store, "agent_a")

    result = _run("sessions", "delete", session_id, "--yes", *options)
    assert result.exit_code == 0, result.output
    assert "Are you sure" not in result.output
    assert [row["session_id"] for row in open_store().list_sessions()] == [other]


def test_failed_delete_is_reported(url, monkeypatch):
    session_id = _save_session(_open(url), "agent_a")
    monkeypatch.setattr(DbSessionAdapter, "delete_session", lambda self, sid: True)

    result = _run("sessions", "delete", session_id, "--yes", "--db", url)
    assert result.exit_code == 1
    assert "Error deleting session" in result.output


@pytest.mark.parametrize(
    "command",
    [["list"], ["get", "session_1"], ["resume", "session_1", "Hi"], ["delete", "session_1", "-y"]],
)
def test_unusable_database_is_an_error_without_the_url(command):
    result = _run("sessions", *command, "--db", f"nosuchdb://user:{SECRET}@host/db")
    assert result.exit_code == 1
    assert "Error: Cannot open the session database" in result.output
    assert "No sessions found" not in result.output
    assert SECRET not in result.output


def test_adapter_read_error_leaves_out_the_driver_text():
    def fail(limit):
        raise ValueError(f"postgresql://user:{SECRET}@host/db")

    store = DbSessionAdapter(SimpleNamespace(conversation=SimpleNamespace(list_sessions=fail)))
    with pytest.raises(RuntimeError, match="ValueError") as error:
        store.list_sessions()
    assert SECRET not in str(error.value)


# ── hosted service ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("options", [[], ["--provider", "anthropic"]])
def test_hosted_commands_use_the_client(hosted, options):
    row = SimpleNamespace(id="sesn_1", status="idle", title="Hosted")
    hosted.beta.sessions.list.return_value = SimpleNamespace(data=[row])
    hosted.beta.sessions.retrieve.return_value = row

    result = _run("sessions", "list", "agent_1", *options)
    assert result.exit_code == 0 and "sesn_1" in result.output
    hosted.beta.sessions.list.assert_called_once_with(agent_id="agent_1", limit=10)

    assert _run("sessions", "list", *options).exit_code == 0
    hosted.beta.sessions.list.assert_called_with(limit=10)
    assert _run("sessions", "list", "", *options).exit_code == 0
    hosted.beta.sessions.list.assert_called_with(agent_id="", limit=10)

    result = _run("sessions", "get", "sesn_1", *options)
    assert result.exit_code == 0 and "Hosted" in result.output
    hosted.beta.sessions.retrieve.assert_called_once_with("sesn_1")

    assert _run("sessions", "delete", "sesn_1", "--yes", *options).exit_code == 0
    hosted.beta.sessions.delete.assert_called_once_with("sesn_1")


@pytest.mark.parametrize("options", [[], ["--provider", "anthropic"]])
def test_hosted_resume_uses_the_hosted_backend(monkeypatch, options):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = []
    monkeypatch.setattr(
        AnthropicManagedAgent, "resume_session", lambda self, sid: calls.append(sid)
    )
    monkeypatch.setattr(
        AnthropicManagedAgent,
        "_execute_sync",
        lambda self, prompt, stream_live=False: calls.append(prompt) or "ok",
    )

    result = _run("sessions", "resume", "sesn_1", "Go on", *options)
    assert result.exit_code == 0, result.output
    assert calls == ["sesn_1", "Go on"]


def test_missing_key_message_is_unchanged(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", MagicMock())
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)

    result = _run("sessions", "list", "agent_1")
    assert result.exit_code == 1
    assert "ANTHROPIC_API_KEY not set" in result.output


@pytest.mark.parametrize("provider", ["anthropic", None])
def test_build_managed_works_for_anthropic(monkeypatch, provider):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    managed = managed_cli._build_managed(provider=provider, model="claude-test")
    assert managed.provider == "anthropic"
    assert managed._cfg["model"] == "claude-test"


def test_build_managed_rejects_a_database_for_anthropic(monkeypatch, url):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    with pytest.raises(typer.Exit) as error:
        managed_cli._build_managed(database_url=url)
    assert error.value.exit_code == 2


@pytest.mark.parametrize("command", [["run", "Hi"], ["multi"], ["sessions", "list"]])
def test_db_with_anthropic_exits_with_2(hosted, url, command):
    result = _run(*command, "--provider", "anthropic", "--db", url)
    assert result.exit_code == 2
    assert "--db needs --provider local" in result.output
    hosted.beta.sessions.list.assert_not_called()
