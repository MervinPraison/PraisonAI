"""MemoryConfig(session_store=...) sets where an agent keeps its session."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.session import SqliteSessionStore


def _reply(text):
    message = SimpleNamespace(role="assistant", content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)


def _agent(store, **memory):
    return Agent(
        name="Assistant",
        instructions="Be helpful.",
        llm="gpt-4o-mini",
        memory=MemoryConfig(session_store=store, **memory),
    )


def _chat(agent, prompt, answer):
    with patch.object(agent, "_chat_completion", return_value=_reply(answer)):
        return agent.chat(prompt, stream=False)


@pytest.fixture(autouse=True)
def _key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def test_messages_go_to_the_given_store(tmp_path):
    store = SqliteSessionStore(db_path=str(tmp_path / "sessions.db"))
    _chat(_agent(store, session_id="s1"), "My name is Alice", "Hello Alice")

    contents = [m["content"] for m in store.get_chat_history("s1")]
    assert contents == ["My name is Alice", "Hello Alice"]


def test_a_new_agent_resumes_from_the_given_store(tmp_path):
    path = str(tmp_path / "sessions.db")
    _chat(_agent(SqliteSessionStore(db_path=path), session_id="s1"), "My name is Alice", "Hello Alice")

    second = _agent(SqliteSessionStore(db_path=path), session_id="s1")
    _chat(second, "Who am I?", "Alice")

    assert second.chat_history[0]["content"] == "My name is Alice"


def test_memory_as_dict_takes_the_store_too(tmp_path):
    store = SqliteSessionStore(db_path=str(tmp_path / "sessions.db"))
    agent = Agent(name="A", instructions="x", llm="gpt-4o-mini",
                  memory={"session_id": "s1", "session_store": store})
    assert agent._session_store is store


def test_without_the_argument_nothing_changes():
    agent = Agent(name="A", instructions="x", llm="gpt-4o-mini", memory=MemoryConfig(session_id="s1"))
    assert agent._session_store is None  # the default store is opened at the first turn


def test_a_wrong_object_is_refused():
    with pytest.raises(TypeError, match="session_store"):
        MemoryConfig(session_store="sessions.db")


def test_the_old_place_gives_a_hint():
    with pytest.raises(TypeError, match=r"MemoryConfig\(session_store="):
        Agent(name="A", instructions="x", session_store=object())


def test_a_store_with_only_the_protocol_methods_keeps_the_turns():
    class Store:
        def __init__(self):
            self.rows = []

        def add_message(self, session_id, role, content, metadata=None):
            self.rows.append({"role": role, "content": content})
            return True

        def get_chat_history(self, session_id, max_messages=None):
            return list(self.rows)

        def clear_session(self, session_id):
            return True

        delete_session = clear_session

        def session_exists(self, session_id):
            return bool(self.rows)

    store = Store()
    _chat(_agent(store, session_id="s1"), "My name is Alice", "Hello Alice")
    assert [row["content"] for row in store.rows] == ["My name is Alice", "Hello Alice"]
