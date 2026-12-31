"""``PersistenceOrchestrator.aon_agent_start`` uses the store on the caller's event loop."""

import asyncio
import sys
import threading
import types

import pytest

from praisonai.persistence.conversation.async_mysql import AsyncMySQLConversationStore
from praisonai.persistence.conversation.base import ConversationMessage, ConversationSession
from praisonai.persistence.orchestrator import PersistenceOrchestrator

AGENT = types.SimpleNamespace(name="helper")


class _AsyncContext:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _Pool(_AsyncContext):
    """aiomysql pool, connection and cursor in one. Like the real pool it works only on its own loop."""

    rowcount = 1

    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.statements = []

    def acquire(self):
        if asyncio.get_running_loop() is not self.loop:
            raise RuntimeError("the pool belongs to a different loop")
        return self

    def cursor(self, *args):
        return self

    async def execute(self, sql, params=()):
        self.statements.append(" ".join(sql.split()[:3]))

    async def fetchone(self):
        return None

    async def fetchall(self):
        return []


def test_async_mysql_hooks_share_the_loop_of_the_caller(monkeypatch):
    async def create_pool(**kwargs):
        return _Pool()

    monkeypatch.setitem(sys.modules, "aiomysql", types.SimpleNamespace(create_pool=create_pool))
    store = AsyncMySQLConversationStore()
    orchestrator = PersistenceOrchestrator(conversation_store=store)

    async def run():
        assert await orchestrator.aon_agent_start(AGENT, session_id="s1") == []
        await orchestrator.aon_message("s1", "user", "hi")
        await orchestrator.aon_agent_end(AGENT, "s1")
        return store._pool.loop is asyncio.get_running_loop()

    assert asyncio.run(run())
    assert store._pool.statements[-3:] == [
        "INSERT INTO praison_sessions", "INSERT INTO praison_messages", "UPDATE praison_sessions SET",
    ]


class _Store:
    """In-memory store that records the thread of each call."""

    def __init__(self):
        self.sessions, self.messages, self.threads = {}, {}, set()

    def _get_session(self, session_id):
        self.threads.add(threading.get_ident())
        return self.sessions.get(session_id)

    def _create_session(self, session):
        self.threads.add(threading.get_ident())
        self.sessions[session.session_id] = session
        return session

    def _get_messages(self, session_id):
        self.threads.add(threading.get_ident())
        return self.messages.get(session_id, [])


class _SyncStore(_Store):
    get_session, create_session, get_messages = _Store._get_session, _Store._create_session, _Store._get_messages


class _AsyncStore(_Store):
    async def get_session(self, session_id):
        return self._get_session(session_id)

    async def create_session(self, session):
        return self._create_session(session)

    async def get_messages(self, session_id):
        return self._get_messages(session_id)


class _BothStore(_SyncStore):
    """Sync methods with async twins, the shape of AsyncMySQLConversationStore."""

    async_get_session = _AsyncStore.get_session
    async_create_session = _AsyncStore.create_session
    async_get_messages = _AsyncStore.get_messages


@pytest.mark.parametrize("store_class, on_the_loop", [
    (_AsyncStore, True), (_BothStore, True), (_SyncStore, False),
])
def test_start_creates_and_resumes_for_every_kind_of_store(store_class, on_the_loop):
    store = store_class()
    orchestrator = PersistenceOrchestrator(conversation_store=store)
    old = ConversationSession(session_id="old", user_id="alice")
    history = [ConversationMessage(id="m1", session_id="old", role="user", content="hi")]
    store.sessions["old"], store.messages["old"] = old, history

    assert asyncio.run(orchestrator.aon_agent_start(AGENT, session_id="old")) == history
    assert orchestrator._current_session is old

    assert asyncio.run(orchestrator.aon_agent_start(AGENT, session_id="new", user_id="bob")) == []
    new = store.sessions["new"]
    assert (new.user_id, new.agent_id) == ("bob", "helper")
    assert orchestrator._current_session is new

    # A blocking store runs in a worker thread, an async one on the loop.
    assert (threading.get_ident() in store.threads) is on_the_loop
