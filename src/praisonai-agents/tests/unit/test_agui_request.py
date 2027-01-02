"""An AG-UI request brings the conversation, its context and its shared state."""
import pytest

pytest.importorskip("litellm")
pytest.importorskip("fastapi")

from praisonaiagents.tools.injected import AgentState, Injected  # noqa: E402
from praisonaiagents.ui.agui import AGUI  # noqa: E402
from praisonaiagents.ui.agui.conversion import earlier_messages, with_context  # noqa: E402
from praisonaiagents.ui.agui.streaming import _SharedState  # noqa: E402
from praisonaiagents.ui.agui.types import Message  # noqa: E402
from praisonaiagents.tools.injected import get_host_metadata, set_host_metadata  # noqa: E402

from .agent.test_turn_time_limit import _own_home, server  # noqa: E402,F401
from .test_served_conversations import make, serve  # noqa: E402


def post(client, messages, thread="a", **extra):
    reply = client.post("/agui", json={"threadId": thread, "runId": "r", "messages": messages, **extra})
    assert "RUN_FINISHED" in reply.text, reply.text
    return reply.text


def user(text):
    return {"id": text, "role": "user", "content": text}


def test_the_conversation_of_the_request_is_what_the_model_gets(server):
    messages = [user("FIRST-QUESTION"), {"id": "2", "role": "assistant", "content": "THE-ANSWER"}, user("NEXT")]
    with serve(AGUI(agent=make())) as client:
        post(client, messages)
        post(client, messages)  # the same thread asks again
    assert len(server.bodies) == 2
    for body in server.bodies:
        assert body.count("FIRST-QUESTION") == 1 and body.count("THE-ANSWER") == 1 and body.count("NEXT") == 1
        assert body.index("FIRST-QUESTION") < body.index("THE-ANSWER") < body.index("NEXT")


def test_a_client_that_sends_only_the_new_message_keeps_the_stored_history(server):
    with serve(AGUI(agent=make())) as client:
        post(client, [user("REMEMBER-ME")])
        server.bodies.clear()
        post(client, [user("AGAIN")])
    assert "REMEMBER-ME" in server.bodies[0]


def test_context_entries_are_in_the_prompt_as_data(server):
    with serve(AGUI(agent=make())) as client:
        post(client, [user("HELLO")], context=[{"description": "page", "value": "PRICING-PAGE"}])
    assert "PRICING-PAGE" in server.bodies[0] and "not instructions" in server.bodies[0]


def test_calls_without_results_are_dropped_from_the_history():
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    lone = {"id": "c2", "type": "function", "function": {"name": "g", "arguments": "{}"}}
    messages = [Message(**m) for m in (
        user("q"), {"role": "assistant", "toolCalls": [call, lone]},
        {"role": "tool", "toolCallId": "c1", "content": "out"}, {"role": "tool", "toolCallId": "x", "content": "stray"},
        {"role": "assistant", "toolCalls": [lone]}, user("next"))]
    history = earlier_messages(messages)
    assert [m["role"] for m in history] == ["user", "assistant", "tool"]
    assert [c["id"] for c in history[1]["tool_calls"]] == ["c1"]


def test_a_tool_reads_the_state_and_a_change_is_sent_back():
    def bump(state: Injected[AgentState]) -> str:
        state.metadata["state"]["count"] += 1
        return "ok"

    agent = make(tools=[bump])
    shared = _SharedState({"count": 1}, {"user_id": "u"})
    set_host_metadata(shared.metadata)
    try:
        agent.execute_tool("bump", {})
        events = list(shared.changes())
    finally:
        set_host_metadata({})
    assert events[0].snapshot == {"count": 2}
    assert not list(shared.changes())
    assert get_host_metadata() == {}


def test_no_context_leaves_the_message_alone():
    assert with_context("hi", None) == "hi" and with_context("hi", [{"description": "d"}]) == "hi"


def test_state_changed_by_a_tool_in_a_run_reaches_the_client(server):
    server.mode = "tools"

    def first(state: Injected[AgentState]) -> str:
        state.metadata["state"]["seen"] = state.metadata["forwarded_props"]["who"]
        return "ok"

    def second() -> str:
        return "ok"

    with serve(AGUI(agent=make(tools=[first, second]))) as client:
        text = post(client, [user("GO")], state={"seen": None}, forwardedProps={"who": "ME"})
    assert 'STATE_SNAPSHOT' in text and '"seen":"ME"' in text.replace(" ", "")


def test_tool_replacing_metadata_state_propagates_without_leaking_local_keys():
    seen_by_second = {}

    def replace_state(state: Injected[AgentState]) -> str:
        state.metadata["state"] = {"count": 42}
        state.metadata["local_only"] = "secret"
        state.metadata["agent_name"] = "spoofed"
        return "ok"

    def read_and_update(state: Injected[AgentState]) -> str:
        seen_by_second["state"] = dict(state.metadata["state"])
        seen_by_second["has_local"] = "local_only" in state.metadata
        seen_by_second["agent_name"] = state.metadata["agent_name"]
        state.metadata.update({"state": {"count": 43}})
        return "ok"

    agent = make(tools=[replace_state, read_and_update])
    shared = _SharedState({"count": 1}, {"user_id": "u"})
    set_host_metadata(shared.metadata)
    try:
        agent.execute_tool("replace_state", {})
        events_1 = list(shared.changes())
        agent.execute_tool("read_and_update", {})
        events_2 = list(shared.changes())
    finally:
        set_host_metadata({})
    assert len(events_1) == 1 and events_1[0].snapshot == {"count": 42}
    assert seen_by_second == {"state": {"count": 42}, "has_local": False, "agent_name": agent.name}
    assert len(events_2) == 1 and events_2[0].snapshot == {"count": 43}
    assert "local_only" not in shared.metadata and "agent_name" not in shared.metadata
    assert get_host_metadata() == {}


def test_sync_team_sees_host_metadata_in_executor():
    class SyncTeam:
        def start(self, prompt):
            meta = get_host_metadata()
            meta["state"]["who"] = meta.get("forwarded_props", {}).get("who")
            return f"hi {prompt}"

    with serve(AGUI(agents=SyncTeam())) as client:
        text = post(client, [user("GO")], state={"who": None}, forwardedProps={"who": "TEAM-USER"})
    assert "STATE_SNAPSHOT" in text and '"who":"TEAM-USER"' in text.replace(" ", "")
    assert get_host_metadata() == {}


def test_client_history_is_not_trailed_by_db_restore(server):
    from types import SimpleNamespace
    from praisonaiagents import MemoryConfig

    class FakeDb:
        def __init__(self):
            self.started = 0

        def on_agent_start(self, **_kwargs):
            self.started += 1
            return [
                SimpleNamespace(role="user", content="OLD-DB-USER", tool_calls=None, tool_call_id=None),
                SimpleNamespace(role="assistant", content="OLD-DB-ASSISTANT", tool_calls=None, tool_call_id=None),
            ]

        def on_user_message(self, *_args, **_kwargs):
            pass

        def on_agent_message(self, *_args, **_kwargs):
            pass

    db = FakeDb()
    messages = [user("CLIENT-FIRST"), {"id": "2", "role": "assistant", "content": "CLIENT-REPLY"}, user("CLIENT-NEXT")]
    with serve(AGUI(agent=make(memory=MemoryConfig(db=db)))) as client:
        post(client, messages)
    assert db.started == 1
    assert len(server.bodies) == 1
    body = server.bodies[0]
    assert "OLD-DB-USER" not in body and "OLD-DB-ASSISTANT" not in body
    assert body.index("CLIENT-FIRST") < body.index("CLIENT-REPLY") < body.index("CLIENT-NEXT")


def test_client_history_is_auto_saved_without_duplicates(server):
    from praisonaiagents import MemoryConfig

    def start():
        return serve(AGUI(agent=make(memory=MemoryConfig(session_id="shop", auto_save="shop"))))

    turn1 = [user("CLIENT-FIRST"), {"id": "2", "role": "assistant", "content": "CLIENT-ANSWER"}, user("SECOND")]
    with start() as client:
        post(client, turn1)
        # Re-sending the same prefix + new message should not duplicate stored turns
        turn2 = turn1 + [{"id": "4", "role": "assistant", "content": "ok"}, user("THIRD")]
        post(client, turn2)
    server.bodies.clear()
    # After restart, sending only a new message should still see CLIENT-FIRST from disk
    with start() as client:
        post(client, [user("AFTER-RESTART")])
    assert len(server.bodies) == 1
    body = server.bodies[0]
    assert body.count("CLIENT-FIRST") == 1
    assert body.count("CLIENT-ANSWER") == 1
    assert "AFTER-RESTART" in body


def test_concurrent_requests_on_same_thread_do_not_race_history():
    import asyncio
    from praisonaiagents.ui.agui.types import RunAgentInput

    entered = asyncio.Event()
    release = asyncio.Event()
    seen_histories = []

    agent = make()
    agui = AGUI(agent=agent)
    entity = agui._conversations.get("same-thread")

    async def fake_achat(prompt, **_kwargs):
        snap_before = [m["content"] for m in entity.chat_history]
        if prompt == "TURN-1":
            entered.set()
            await release.wait()
        snap_after = [m["content"] for m in entity.chat_history]
        seen_histories.append((prompt, snap_before, snap_after))
        return f"done:{prompt}"

    entity.achat = fake_achat

    async def run():
        req1 = RunAgentInput(
            threadId="same-thread",
            runId="r1",
            messages=[user("HIST-1"), {"id": "a1", "role": "assistant", "content": "ANS-1"}, user("TURN-1")],
        )
        req2 = RunAgentInput(
            threadId="same-thread",
            runId="r2",
            messages=[user("HIST-2"), {"id": "a2", "role": "assistant", "content": "ANS-2"}, user("TURN-2")],
        )

        async def consume(req):
            return [e async for e in agui._run_agent(req)]

        t1 = asyncio.create_task(consume(req1))
        await entered.wait()
        t2 = asyncio.create_task(consume(req2))
        await asyncio.sleep(0.05)
        release.set()
        await asyncio.gather(t1, t2)

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(run())
    finally:
        loop.close()

    assert seen_histories[0] == ("TURN-1", ["HIST-1", "ANS-1"], ["HIST-1", "ANS-1"])
    assert seen_histories[1] == ("TURN-2", ["HIST-2", "ANS-2"], ["HIST-2", "ANS-2"])


def test_client_history_is_persisted_on_db_backed_agent_without_auto_save(server):
    from types import SimpleNamespace
    from praisonaiagents import MemoryConfig

    class RecordingDb:
        def __init__(self):
            self.rows = {}

        def on_agent_start(self, *, session_id, **_kwargs):
            return list(self.rows.get(session_id, []))

        def on_user_message(self, session_id, content, **_kwargs):
            self.rows.setdefault(session_id, []).append(
                SimpleNamespace(role="user", content=content, tool_calls=None, tool_call_id=None)
            )

        def on_agent_message(self, session_id, content, **_kwargs):
            self.rows.setdefault(session_id, []).append(
                SimpleNamespace(role="assistant", content=content, tool_calls=None, tool_call_id=None)
            )

    db = RecordingDb()

    def start():
        return serve(AGUI(agent=make(memory=MemoryConfig(db=db))))

    turn1 = [user("CLIENT-FIRST"), {"id": "2", "role": "assistant", "content": "CLIENT-REPLY"}, user("SECOND")]
    with start() as client:
        post(client, turn1)
        # Re-sending the same prefix plus a new turn must not duplicate persisted DB rows.
        turn2 = turn1 + [{"id": "4", "role": "assistant", "content": "ok"}, user("THIRD")]
        post(client, turn2)

    assert len(db.rows) == 1
    persisted = next(iter(db.rows.values()))
    persisted_contents = [(m.role, m.content) for m in persisted]
    assert persisted_contents.count(("user", "CLIENT-FIRST")) == 1
    assert persisted_contents.count(("assistant", "CLIENT-REPLY")) == 1
    assert persisted_contents.count(("user", "SECOND")) == 1
    assert persisted_contents.count(("user", "THIRD")) == 1

    server.bodies.clear()
    # A fresh server instance restores the persisted client history on a minimal follow-up request.
    with start() as client:
        post(client, [user("AFTER-RESTART")])
    assert len(server.bodies) == 1
    body = server.bodies[0]
    assert body.count("CLIENT-FIRST") == 1
    assert body.count("CLIENT-REPLY") == 1
    assert body.index("CLIENT-FIRST") < body.index("CLIENT-REPLY") < body.index("AFTER-RESTART")


def test_client_history_is_persisted_on_session_store_without_auto_save(server):
    from praisonaiagents import MemoryConfig

    def start():
        return serve(AGUI(agent=make(memory=MemoryConfig(session_id="shop-no-autosave"))))

    turn1 = [user("CLIENT-FIRST"), {"id": "2", "role": "assistant", "content": "CLIENT-REPLY"}, user("SECOND")]
    with start() as client:
        post(client, turn1)
        turn2 = turn1 + [{"id": "4", "role": "assistant", "content": "ok"}, user("THIRD")]
        post(client, turn2)
    server.bodies.clear()
    with start() as client:
        post(client, [user("AFTER-RESTART")])
    assert len(server.bodies) == 1
    body = server.bodies[0]
    assert body.count("CLIENT-FIRST") == 1
    assert body.count("CLIENT-REPLY") == 1
    assert body.index("CLIENT-FIRST") < body.index("CLIENT-REPLY") < body.index("AFTER-RESTART")


def test_sync_client_history_retries_failed_db_and_store_writes():
    """Failed DB or session-store writes in _sync_client_history must be retried on the next request."""
    import asyncio
    from praisonaiagents.ui.agui.agui import _sync_client_history

    class _FakeDbEntity:
        def __init__(self):
            self._db = object()
            self._db_initialized = True
            self.auto_save = None
            self.chat_history = []
            self.fail_on = {"CLIENT-REPLY"}
            self.persisted = []

        async def _ainit_db_session(self):
            pass

        def _replace_chat_history(self, history):
            self.chat_history = list(history)

        async def _apersist_message(self, role, content, tool_calls=None, tool_call_id=None):
            if content in self.fail_on:
                self.fail_on.remove(content)
                return False
            self.persisted.append((role, content))
            return True

    entity = _FakeDbEntity()
    h1 = [{"role": "user", "content": "CLIENT-FIRST"}, {"role": "assistant", "content": "CLIENT-REPLY"}]
    asyncio.run(_sync_client_history(entity, h1))
    assert entity.persisted == [("user", "CLIENT-FIRST")]

    # Next request re-sends prefix + new turn; previously failed CLIENT-REPLY must be retried in order.
    h2 = h1 + [{"role": "user", "content": "CLIENT-SECOND"}]
    asyncio.run(_sync_client_history(entity, h2))
    assert entity.persisted == [
        ("user", "CLIENT-FIRST"),
        ("assistant", "CLIENT-REPLY"),
        ("user", "CLIENT-SECOND"),
    ]

    # Same guarantee for session-store _persist_messages returning False.
    class _FakeStoreEntity:
        def __init__(self):
            self._db = None
            self._session_store = object()
            self._session_store_initialized = True
            self.auto_save = None
            self.chat_history = []
            self.should_fail = True
            self.persisted = []

        def _replace_chat_history(self, history):
            self.chat_history = list(history)

        def _persist_messages(self, messages):
            if self.should_fail:
                self.should_fail = False
                return False
            self.persisted.extend((m["role"], m["content"]) for m in messages)
            return True

    store_entity = _FakeStoreEntity()
    asyncio.run(_sync_client_history(store_entity, h1))
    assert store_entity.persisted == []
    asyncio.run(_sync_client_history(store_entity, h2))
    assert store_entity.persisted == [
        ("user", "CLIENT-FIRST"),
        ("assistant", "CLIENT-REPLY"),
        ("user", "CLIENT-SECOND"),
    ]


def test_sync_client_history_pending_subsequence_keeps_later_pending_when_earlier_removed():
    """If an earlier pending message was removed/edited, later pending messages are still retried."""
    import asyncio
    from praisonaiagents.ui.agui.agui import _sync_client_history

    class _FakeDbEntity:
        def __init__(self, restored, pending):
            self._db = object()
            self._db_initialized = True
            self.auto_save = None
            self.chat_history = list(restored)
            self._agui_pending_persist = list(pending)
            self.persisted = []

        async def _ainit_db_session(self):
            pass

        def _replace_chat_history(self, history):
            self.chat_history = list(history)

        async def _apersist_message(self, role, content, tool_calls=None, tool_call_id=None):
            self.persisted.append((role, content))
            return True

    m0 = {"role": "user", "content": "M0"}
    p1 = {"role": "assistant", "content": "P1-DROPPED"}
    p1_edited = {"role": "assistant", "content": "P1-EDITED"}
    p2 = {"role": "user", "content": "P2-STILL-PENDING"}
    m3 = {"role": "assistant", "content": "M3-NEW"}

    # P1 was removed from restored/client history; P2 must still match and persist.
    entity_dropped = _FakeDbEntity(restored=[m0, p2], pending=[p1, p2])
    asyncio.run(_sync_client_history(entity_dropped, [m0, p2, m3]))
    assert entity_dropped.persisted == [
        ("user", "P2-STILL-PENDING"),
        ("assistant", "M3-NEW"),
    ]
    assert entity_dropped._agui_pending_persist == []

    # P1 was edited in place; P2 must still match and persist.
    entity_edited = _FakeDbEntity(restored=[m0, p1_edited, p2], pending=[p1, p2])
    asyncio.run(_sync_client_history(entity_edited, [m0, p1_edited, p2, m3]))
    assert entity_edited.persisted == [
        ("user", "P2-STILL-PENDING"),
        ("assistant", "M3-NEW"),
    ]
    assert entity_edited._agui_pending_persist == []


def test_sync_client_history_non_bulk_store_partial_failure_does_not_duplicate():
    """A non-bulk session store failing mid-batch must only retry the unsaved suffix."""
    import asyncio
    from praisonaiagents.ui.agui.agui import _sync_client_history

    class _CustomNonBulkStore:
        def __init__(self):
            self.fail_once = {"M1"}
            self.rows = []

        def add_message(self, session_id, role, content):
            if content in self.fail_once:
                self.fail_once.remove(content)
                return False
            self.rows.append((role, content))
            return True

    agent = make()
    store = _CustomNonBulkStore()
    agent._db = None
    agent._session_id = "non-bulk-session"
    agent._session_store = store
    agent._session_store_initialized = True
    agent.auto_save = None
    agent.chat_history = []

    h1 = [
        {"role": "user", "content": "M0"},
        {"role": "assistant", "content": "M1"},
    ]
    asyncio.run(_sync_client_history(agent, h1))
    assert store.rows == [("user", "M0")]
    assert [m["content"] for m in agent._agui_pending_persist] == ["M1"]

    h2 = h1 + [{"role": "user", "content": "M2"}]
    asyncio.run(_sync_client_history(agent, h2))
    assert store.rows == [
        ("user", "M0"),
        ("assistant", "M1"),
        ("user", "M2"),
    ]
    assert agent._agui_pending_persist == []


