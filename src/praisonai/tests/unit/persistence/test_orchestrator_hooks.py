"""The sync and async start and message hooks of ``PersistenceOrchestrator``.

Every hook runs against stores that record each call and where it ran: a sync
store, an ``AsyncConversationStore`` and a sync store with ``async_*`` twins.
"""

import asyncio
import functools
import logging
import threading
import types

import pytest

from praisonai.persistence.conversation.base import (
    AsyncConversationStore,
    ConversationMessage,
    ConversationSession,
)
from praisonai.persistence.orchestrator import PersistenceOrchestrator

AGENT = types.SimpleNamespace(name="helper")

LOOP, OTHER_LOOP = "caller loop", "other loop"
THREAD, WORKER = "caller thread", "worker thread"


class _Store:
    """In-memory store that records each call and where it ran."""

    def __init__(self):
        self.sessions, self.messages, self.calls = {}, {}, []
        self.caller_loop = None

    def _record(self, name):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            where = THREAD if threading.current_thread() is threading.main_thread() else WORKER
        else:
            where = LOOP if loop is self.caller_loop else OTHER_LOOP
        self.calls.append((name, where))

    def _get_session(self, session_id):
        return self.sessions.get(session_id)

    def _create_session(self, session):
        self.sessions[session.session_id] = session
        # A copy, so a hook that caches the return value is caught.
        return ConversationSession.from_dict(session.to_dict())

    def _get_messages(self, session_id):
        return list(self.messages.get(session_id, []))

    def _add_message(self, session_id, message):
        self.messages.setdefault(session_id, []).append(message)
        return message


def _plain(name):
    def method(self, *args):
        self._record(name)
        return getattr(self, "_" + name.replace("async_", ""))(*args)

    return method


def _coroutine(name):
    async def method(self, *args):
        self._record(name)
        return getattr(self, "_" + name.replace("async_", ""))(*args)

    return method


def _wrapped(name):
    """A coroutine method behind a plain decorator."""
    inner = _coroutine(name)

    @functools.wraps(inner, updated=())
    def method(self, *args):
        return inner(self, *args)

    del method.__wrapped__
    return method


_NAMES = ("get_session", "create_session", "get_messages", "add_message")


def _store_class(class_name, base, **methods):
    return type(class_name, (base,), methods)


_SyncStore = _store_class("_SyncStore", _Store, **{n: _plain(n) for n in _NAMES})
_AsyncStore = _store_class("_AsyncStore", _Store, **{n: _coroutine(n) for n in _NAMES})
# The shape of AsyncMySQLConversationStore.
_BothStore = _store_class(
    "_BothStore", _SyncStore, **{"async_" + n: _coroutine("async_" + n) for n in _NAMES}
)
_WrappedStore = _store_class("_WrappedStore", _Store, **{n: _wrapped(n) for n in _NAMES})
AsyncConversationStore.register(_AsyncStore)
AsyncConversationStore.register(_WrappedStore)


# kind -> (hook mode) -> (method prefix, where the start calls run, where a message is written)
EXPECTED = {
    (_SyncStore, "sync"): (("", THREAD), ("", THREAD)),
    (_SyncStore, "async"): (("", WORKER), ("", WORKER)),
    (_AsyncStore, "sync"): (("", OTHER_LOOP), ("", OTHER_LOOP)),
    (_AsyncStore, "async"): (("", LOOP), ("", LOOP)),
    (_BothStore, "sync"): (("", THREAD), ("async_", OTHER_LOOP)),
    (_BothStore, "async"): (("async_", LOOP), ("async_", LOOP)),
}
KINDS = [pytest.param(cls, mode, id=f"{cls.__name__[1:]}-{mode}") for cls, mode in EXPECTED]


def _run(orchestrator, mode, hook, *args, **kwargs):
    if mode == "sync":
        return getattr(orchestrator, hook)(*args, **kwargs)

    async def run():
        orchestrator.conversation.caller_loop = asyncio.get_running_loop()
        return await getattr(orchestrator, "a" + hook)(*args, **kwargs)

    return asyncio.run(run())


def _start_calls(store_class, mode, *names):
    prefix, where = EXPECTED[store_class, mode][0]
    return [(prefix + name, where) for name in names]


def _with_old_session(store_class):
    store = store_class()
    old = ConversationSession(session_id="old", user_id="alice")
    history = [ConversationMessage(id="m1", session_id="old", role="user", content="hi")]
    store.sessions["old"], store.messages["old"] = old, history
    return store, old, history


def _assert_new_session(orchestrator, session_id, user_id):
    session = orchestrator.conversation.sessions[session_id]
    assert (session.session_id, session.user_id, session.agent_id) == (session_id, user_id, "helper")
    assert session.name == f"Session {session_id[:8]}"
    assert session.metadata == {"agent_type": "SimpleNamespace"}
    assert orchestrator._current_session is session
    assert orchestrator._session_cache == {session_id: session}
    assert orchestrator._session_cache[session_id] is session


@pytest.mark.parametrize("store_class, mode", KINDS)
def test_start_creates_a_new_session(store_class, mode):
    orchestrator = PersistenceOrchestrator(conversation_store=store_class())

    assert _run(orchestrator, mode, "on_agent_start", AGENT, session_id="new-session", user_id="bob") == []

    _assert_new_session(orchestrator, "new-session", "bob")
    assert orchestrator.conversation.calls == _start_calls(store_class, mode, "get_session", "create_session")


@pytest.mark.parametrize("store_class, mode", KINDS)
def test_start_resumes_a_session(store_class, mode):
    store, old, history = _with_old_session(store_class)
    orchestrator = PersistenceOrchestrator(conversation_store=store)

    # The agent is not touched on the resume path.
    assert _run(orchestrator, mode, "on_agent_start", None, session_id="old") == history

    assert orchestrator._current_session is old
    assert orchestrator._session_cache["old"] is old
    assert store.calls == _start_calls(store_class, mode, "get_session", "get_messages")


@pytest.mark.parametrize("store_class, mode", KINDS)
def test_start_without_resume_does_not_load(store_class, mode):
    store, old, _ = _with_old_session(store_class)
    orchestrator = PersistenceOrchestrator(conversation_store=store)

    assert _run(orchestrator, mode, "on_agent_start", AGENT, session_id="old", resume=False) == []

    assert store.sessions["old"] is not old
    _assert_new_session(orchestrator, "old", None)
    assert store.calls == _start_calls(store_class, mode, "create_session")


@pytest.mark.parametrize("store_class, mode", KINDS)
def test_start_without_a_session_id_makes_one(store_class, mode):
    orchestrator = PersistenceOrchestrator(conversation_store=store_class())

    assert _run(orchestrator, mode, "on_agent_start", AGENT) == []

    (session_id,) = orchestrator.conversation.sessions
    _assert_new_session(orchestrator, session_id, None)
    assert orchestrator.conversation.calls == _start_calls(store_class, mode, "get_session", "create_session")


@pytest.mark.parametrize("store_class, mode", KINDS)
def test_message_is_built_and_stored(store_class, mode):
    orchestrator = PersistenceOrchestrator(conversation_store=store_class())
    calls = [{"id": "call-1"}]

    message = _run(
        orchestrator, mode, "on_message", "s1", "tool", "result",
        tool_calls=calls, tool_call_id="call-1", metadata={"k": "v"},
    )

    assert orchestrator.conversation.messages == {"s1": [message]}
    assert message.id
    assert (message.session_id, message.role, message.content) == ("s1", "tool", "result")
    assert (message.tool_calls, message.tool_call_id, message.metadata) == (calls, "call-1", {"k": "v"})
    assert orchestrator._current_session is None
    assert orchestrator._session_cache == {}
    prefix, where = EXPECTED[store_class, mode][1]
    assert orchestrator.conversation.calls == [(prefix + "add_message", where)]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_hooks_without_a_store_do_nothing(mode):
    orchestrator = PersistenceOrchestrator()

    if mode == "sync":
        assert orchestrator.on_agent_start(AGENT) == []
        assert orchestrator.on_message("s1", "user", "hi") is None
    else:
        assert asyncio.run(orchestrator.aon_agent_start(AGENT)) == []
        assert asyncio.run(orchestrator.aon_message("s1", "user", "hi")) is None
    assert orchestrator._db is None


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("resume", [True, False])
def test_start_awaits_a_coroutine_from_a_plain_method(mode, resume):
    store, old, history = _with_old_session(_WrappedStore)
    orchestrator = PersistenceOrchestrator(conversation_store=store)

    messages = _run(orchestrator, mode, "on_agent_start", AGENT, session_id="old", resume=resume)

    if resume:
        assert messages == history
        assert orchestrator._current_session is old
        assert [name for name, _ in store.calls] == ["get_session", "get_messages"]
    else:
        assert messages == []
        assert store.sessions["old"] is not old
        _assert_new_session(orchestrator, "old", None)
        assert [name for name, _ in store.calls] == ["create_session"]
    assert {where for _, where in store.calls} == {LOOP if mode == "async" else OTHER_LOOP}


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_start_logs_the_id_that_was_asked_for(mode, caplog):
    store = _SyncStore()
    store.sessions["asked"] = ConversationSession(session_id="returned")
    orchestrator = PersistenceOrchestrator(conversation_store=store)
    caplog.set_level(logging.INFO, logger="praisonai.persistence.orchestrator")

    _run(orchestrator, mode, "on_agent_start", AGENT, session_id="asked")
    _run(orchestrator, mode, "on_agent_start", AGENT, session_id="fresh")

    assert "Resuming session: asked" in caplog.messages
    assert "Created new session: fresh" in caplog.messages
