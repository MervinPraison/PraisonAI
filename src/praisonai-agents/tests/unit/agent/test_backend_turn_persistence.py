"""A turn of a managed backend is kept like a turn of chat()."""

import asyncio

import pytest

from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.session.store import DefaultSessionStore


@pytest.fixture(autouse=True)
def _own_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


class Backend:
    """The smallest managed backend."""

    managed_session_id = "managed-1"

    async def execute(self, prompt, **kwargs):
        return f"answer to {prompt}"

    async def stream(self, prompt, **kwargs):
        for part in ("answer ", "to ", prompt):
            yield part


class MemoryDb:
    """A database adapter that keeps the messages in a dictionary."""

    def __init__(self):
        self.rows = {}

    def on_agent_start(self, agent_name, session_id, user_id=None, metadata=None):
        return []

    def on_user_message(self, session_id, content, metadata=None):
        self.rows.setdefault(session_id, []).append(("user", content))

    def on_agent_message(self, session_id, content, metadata=None):
        self.rows.setdefault(session_id, []).append(("assistant", content))


TURN = [("user", "hello"), ("assistant", "answer to hello")]


def ask(agent, how):
    if how == "sync":
        return agent.chat("hello", stream=False)
    if how == "async":
        return asyncio.run(agent.achat("hello"))
    return "".join(agent.start("hello", stream=True))


@pytest.mark.parametrize("how", ["sync", "async", "stream"])
def test_the_database_gets_the_turn(how):
    db = MemoryDb()
    agent = Agent(name="A", instructions="i", backend=Backend(),
                  memory=MemoryConfig(db=db, session_id="s1"))
    assert ask(agent, how) == "answer to hello"
    assert db.rows == {"s1": TURN}
    assert [(m["role"], m["content"]) for m in agent.chat_history] == TURN


@pytest.mark.parametrize("how", ["sync", "async", "stream"])
def test_the_session_store_gets_the_turn_once(how, tmp_path, monkeypatch):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    monkeypatch.setattr("praisonaiagents.session.store.get_default_session_store", lambda: store)
    monkeypatch.setattr("praisonaiagents.session.get_default_session_store", lambda: store)
    agent = Agent(name="A", instructions="i", backend=Backend(),
                  memory=MemoryConfig(session_id="s2", auto_save="s2"))
    ask(agent, how)
    assert [(m["role"], m["content"]) for m in store.get_chat_history("s2")] == TURN
    assert store.get_session("s2").gateway_session_id == "managed-1"


def test_a_stream_that_is_closed_early_is_not_recorded():
    db = MemoryDb()
    agent = Agent(name="A", instructions="i", backend=Backend(),
                  memory=MemoryConfig(db=db, session_id="s3"))
    stream = agent.start("hello", stream=True)
    next(stream)
    stream.close()
    assert db.rows == {}


class PickyDb(MemoryDb):
    """A database that does not take the user's messages."""

    def on_user_message(self, session_id, content, metadata=None):
        raise OSError("disk full")


class PickyStore:
    """A store with only the two required methods, which refuses the first message."""

    def __init__(self, refuse=1):
        self.rows, self.refuse = [], refuse

    def add_message(self, session_id, role, content, metadata=None):
        if self.refuse:
            self.refuse -= 1
            return False
        self.rows.append((role, content))
        return True

    def get_chat_history(self, session_id, max_messages=None):
        return []


def test_an_answer_is_never_kept_without_its_question():
    db = PickyDb()
    agent = Agent(name="A", instructions="i", backend=Backend(),
                  memory=MemoryConfig(db=db, session_id="s4"))
    ask(agent, "sync")
    assert db.rows == {}


def test_auto_save_writes_a_refused_turn_again_and_in_order():
    store = PickyStore()
    agent = Agent(name="A", instructions="i", backend=Backend(),
                  memory=MemoryConfig(session_store=store, session_id="s5", auto_save="s5"))
    ask(agent, "sync")
    assert store.rows == TURN


def test_a_turn_that_was_refused_is_saved_before_the_next_one():
    store = PickyStore()
    agent = Agent(name="A", instructions="i", backend=Backend(),
                  memory=MemoryConfig(session_store=store, session_id="s6", auto_save="s6"))
    store.refuse = 100
    ask(agent, "sync")
    assert store.rows == []
    store.refuse = 0
    ask(agent, "sync")
    assert store.rows == TURN + TURN
