"""Focused regression tests for deferred tool persistence and cursor races."""

import logging

from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.llm._helpers import _put_deferred_result
from praisonaiagents.tools.call_executor import DeferredToolResult, get_deferred_resolver
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, STATE, _agent, _turn, stub,
)


def test_auto_save_preserves_concurrent_deferred_cursor_advance(tmp_path, monkeypatch):
    """A late deferred result arriving mid-auto-save must not have its +2 cursor advance overwritten."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    session = "race-auto-save"
    agent = Agent(
        name="race-agent",
        instructions="test",
        output="silent",
        memory=MemoryConfig(session_id=session, auto_save=session),
    )
    agent._init_session_store()
    u1 = {"role": "user", "content": "u1"}
    a1 = {"role": "assistant", "content": "a1"}
    u2 = {"role": "user", "content": "u2"}
    a2 = {"role": "assistant", "content": "a2"}
    agent.chat_history = [u1, a1, u2, a2]
    agent._store_messages([u1, a1])
    assert agent._auto_save_last_index == 2

    call_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "call_late", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        ],
    }
    tool_msg = {"role": "tool", "tool_call_id": "call_late", "content": "[deferred:lookup] ready"}

    # Inject a concurrent deferred result while _auto_save_session is writing u2.
    original_add = agent._add_message_with_tool_fields
    injected = False

    def racing_add(role, content, **kwargs):
        nonlocal injected
        result = original_add(role, content, **kwargs)
        if not injected and content == "u2":
            injected = True
            agent._append_deferred_tool_message(tool_msg, "started", call=call_msg)
        return result

    monkeypatch.setattr(agent, "_add_message_with_tool_fields", racing_add)
    agent._auto_save_session()

    assert injected
    # 2 prior + 2 written by auto-save + 2 counted for late deferred messages = 6.
    assert agent._auto_save_last_index == 6

    # A subsequent persisted turn + auto-save must not duplicate u3/a3.
    u3 = {"role": "user", "content": "u3"}
    a3 = {"role": "assistant", "content": "a3"}
    agent._append_to_chat_history(u3, a3)
    agent._store_messages([u3, a3])
    agent._auto_save_session()

    stored = agent._session_store.get_chat_history(session)
    assert [m["content"] for m in stored if m["role"] == "user"] == ["u1", "u2", "u3"]
    assert [m["content"] for m in stored if m["role"] == "assistant" and m["content"]] == ["a1", "a2", "a3"]
    assert [m["content"] for m in stored if m["role"] == "tool"] == ["[deferred:lookup] ready"]


def test_put_deferred_result_replaces_both_notes_with_reused_id_and_same_text():
    """Two deferred calls reusing the same tool_call_id and resolving to equal text must both replace."""
    messages = [
        {"role": "tool", "tool_call_id": "call_1", "content": "started"},
        {"role": "tool", "tool_call_id": "call_1", "content": "started"},
    ]
    resolved = {"role": "tool", "tool_call_id": "call_1", "content": "[deferred:lookup] ready"}

    assert _put_deferred_result(messages, dict(resolved), "started") is True
    assert _put_deferred_result(messages, dict(resolved), "started") is True
    assert [m["content"] for m in messages] == [
        "[deferred:lookup] ready",
        "[deferred:lookup] ready",
    ]
    # A third call with no remaining unresolved note returns False.
    assert _put_deferred_result(messages, dict(resolved), "started") is False


def test_streamed_same_round_deferred_resolution_persists_to_session_store(stub):  # noqa: F811
    """When tool 2 in a streamed round resolves tool 1's deferred handle, the session store gets the result."""
    from praisonaiagents.session import get_default_session_store

    handle = "stream-same-round-persist"
    session = "stream-same-round-session"
    get_deferred_resolver().cancel(handle)
    STATE.update(tool_batch=2, tool_rounds=1)
    runs = []

    def lookup(query: str):
        """Look something up."""
        runs.append(query)
        if len(runs) == 1:
            return DeferredToolResult(handle_id=handle, note="started")
        get_deferred_resolver().resolve(handle, "ready")
        return "found it"

    agent = _agent("openai_client", stub, tools=[lookup], memory=MemoryConfig(session_id=session))
    assert _turn(agent, "stream") == "hello"

    stored = get_default_session_store().get_chat_history(session)
    tool_contents = [m["content"] for m in stored if m["role"] == "tool"]
    assert any("[deferred:lookup] ready" in c for c in tool_contents), f"got {tool_contents}"
    assert not any("started" in c for c in tool_contents), f"stale note remained: {tool_contents}"


def test_custom_session_store_without_replace_deferred_logs_warning(caplog):
    """A custom session store lacking _replace_deferred_result must log a clear warning."""

    class MinimalCustomStore:
        def add_message(self, session_id, role, content, **kwargs):
            return True

    agent = Agent(name="custom-store-agent", instructions="test", output="silent")
    agent._session_id = "sess-custom"
    agent._session_store = MinimalCustomStore()
    agent._db = None

    with caplog.at_level(logging.WARNING, logger="praisonaiagents.agent.chat_mixin"):
        agent._store_deferred_result(
            {"role": "tool", "tool_call_id": "call_99", "content": "[deferred:lookup] ready"},
            "started",
        )

    assert any(
        "MinimalCustomStore" in rec.message and "call_99" in rec.message
        for rec in caplog.records
    ), f"Expected warning mentioning store class and call_id, got: {[r.message for r in caplog.records]}"

    # No warning when _session_store is absent or a DB adapter owns persistence.
    caplog.clear()
    agent._session_store = None
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.agent.chat_mixin"):
        agent._store_deferred_result(
            {"role": "tool", "tool_call_id": "call_99", "content": "[deferred:lookup] ready"},
            "started",
        )
    assert not caplog.records

    agent._session_store = MinimalCustomStore()
    agent._db = object()
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.agent.chat_mixin"):
        agent._store_deferred_result(
            {"role": "tool", "tool_call_id": "call_99", "content": "[deferred:lookup] ready"},
            "started",
        )
    assert not caplog.records


class _ToolTurnDb:
    """In-memory DB adapter implementing ToolTurnDbAdapterProtocol + optional deferred replacement."""

    def __init__(self, *, support_replace=True, async_mode=False):
        self.messages = []
        self.support_replace = support_replace
        self.async_mode = async_mode

    def on_agent_start(self, **kwargs):
        from praisonaiagents.db.protocol import DbMessage
        return [
            DbMessage(
                role=m["role"],
                content=m["content"],
                tool_calls=m.get("tool_calls"),
                tool_call_id=m.get("tool_call_id"),
            )
            for m in self.messages
        ]

    def on_user_message(self, session_id, content, *args, **kwargs):
        self.messages.append({"role": "user", "content": content})

    def on_agent_message(self, session_id, content, *args, **kwargs):
        self.messages.append({"role": "assistant", "content": content})

    def on_assistant_message(self, session_id, content, *, tool_calls=None, **kwargs):
        self.messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})

    def on_tool_message(self, session_id, content, *, tool_call_id=None, **kwargs):
        self.messages.append({"role": "tool", "content": content, "tool_call_id": tool_call_id})

    def on_run_start(self, **kwargs):
        pass

    def on_run_end(self, **kwargs):
        pass

    def _replace_deferred_result(self, session_id, message, note):
        if not self.support_replace:
            raise AttributeError("not supported")
        _put_deferred_result(self.messages, message, note)


def test_late_deferred_result_persists_to_db_on_litellm_route(stub):  # noqa: F811
    """A late deferred result on LiteLLM persists [call, tool] to a ToolTurnDbAdapter without duplicating turns."""
    handle = "db-late-litellm"
    get_deferred_resolver().cancel(handle)
    STATE.update(tool_batch=1, tool_rounds=1)
    db = _ToolTurnDb()

    def lookup(query: str):
        """Look something up."""
        return DeferredToolResult(handle_id=handle, note="started")

    agent = _agent("litellm_chat", stub, tools=[lookup], memory=MemoryConfig(db=db, session_id="db-litellm-sess"))
    assert _turn(agent, "chat") == "hello"
    # Before resolve, LiteLLM skipped the deferred call+result.
    assert [m["role"] for m in db.messages] == ["user", "assistant"]

    assert get_deferred_resolver().resolve(handle, "ready")

    assert [m["role"] for m in db.messages] == ["user", "assistant", "assistant", "tool"]
    assert db.messages[0]["content"] == "go"
    assert db.messages[1]["content"] == "hello"
    assert db.messages[2].get("tool_calls")
    assert "[deferred:lookup] ready" in db.messages[3]["content"]

    # Resuming a fresh agent from the same DB sees the deferred tool result without error.
    STATE["tool_rounds"] = 0
    REQUESTS.clear()
    resumed = _agent("litellm_chat", stub, memory=MemoryConfig(db=db, session_id="db-litellm-sess"))
    assert _turn(resumed, "chat", "next") == "hello"
    assert "[deferred:lookup] ready" in str(REQUESTS[0][1])


def test_late_deferred_result_replaces_placeholder_in_db_on_openai_route(stub):  # noqa: F811
    """A late deferred result on OpenAI updates the saved placeholder note in the DB in place."""
    handle = "db-late-openai"
    get_deferred_resolver().cancel(handle)
    STATE.update(tool_batch=1, tool_rounds=1)
    db = _ToolTurnDb()

    def lookup(query: str):
        """Look something up."""
        return DeferredToolResult(handle_id=handle, note="started")

    agent = _agent("openai_client", stub, tools=[lookup], memory=MemoryConfig(db=db, session_id="db-openai-sess"))
    assert _turn(agent, "chat") == "hello"
    assert any(m["role"] == "tool" and "started" in m["content"] for m in db.messages)
    count_before = len(db.messages)

    assert get_deferred_resolver().resolve(handle, "ready")

    assert len(db.messages) == count_before  # updated in place, no duplicate turns
    tool_msgs = [m for m in db.messages if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert "[deferred:lookup] ready" in tool_msgs[0]["content"]
    assert "started" not in tool_msgs[0]["content"]


def test_late_deferred_result_safe_on_minimal_readonly_and_async_db_adapters(caplog):
    """Minimal/read-only DB adapters never crash or emit stray blank messages; async DB replace works."""

    class MinimalDb:
        def __init__(self):
            self.agent_messages = []

        def on_agent_message(self, session_id, content, *args, **kwargs):
            self.agent_messages.append(content)

    class ReadOnlyDb:
        def _replace_deferred_result(self, session_id, message, note):
            raise PermissionError("read-only database")

    class AsyncReplaceDb:
        def __init__(self):
            self.replaced = []
            self.persisted = []

        async def _replace_deferred_result(self, session_id, message, note):
            self.replaced.append((session_id, message["tool_call_id"], message["content"], note))

        async def on_assistant_message(self, session_id, content, *, tool_calls=None, **kwargs):
            self.persisted.append(("assistant", session_id, tool_calls))

        async def on_tool_message(self, session_id, content, *, tool_call_id=None, **kwargs):
            self.persisted.append(("tool", session_id, tool_call_id, content))

    call_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
    }
    tool_msg = {"role": "tool", "tool_call_id": "call_1", "content": "[deferred:lookup] ready"}

    # 1. Minimal DB: no on_assistant_message / on_tool_message -> must NOT call on_agent_message("")
    agent = Agent(name="minimal-db", instructions="test", output="silent")
    agent._session_id = "sess-min"
    minimal = MinimalDb()
    agent._db = minimal
    agent._append_deferred_tool_message(dict(tool_msg), "started", call=dict(call_msg))
    assert minimal.agent_messages == []

    # 2. Read-only DB: _replace_deferred_result raises PermissionError -> logs warning, doesn't crash
    agent2 = Agent(name="ro-db", instructions="test", output="silent")
    agent2._session_id = "sess-ro"
    agent2._db = ReadOnlyDb()
    agent2.chat_history = [dict(call_msg), {"role": "tool", "tool_call_id": "call_1", "content": "started"}]
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.agent.chat_mixin"):
        agent2._append_deferred_tool_message(dict(tool_msg), "started")
    assert agent2.chat_history[-1]["content"] == "[deferred:lookup] ready"
    assert any("read-only database" in r.message for r in caplog.records)

    # 3. Async DB: both replace and append work via _call_db
    agent3 = Agent(name="async-db", instructions="test", output="silent")
    agent3._session_id = "sess-async"
    adb = AsyncReplaceDb()
    agent3._db = adb
    agent3.chat_history = [dict(call_msg), {"role": "tool", "tool_call_id": "call_1", "content": "started"}]
    agent3._append_deferred_tool_message(dict(tool_msg), "started")
    assert adb.replaced == [("sess-async", "call_1", "[deferred:lookup] ready", "started")]

    agent3._append_deferred_tool_message(dict(tool_msg), "started", call=dict(call_msg))
    assert len(adb.persisted) == 2
    assert adb.persisted[0][0] == "assistant"
    assert adb.persisted[1] == ("tool", "sess-async", "call_1", "[deferred:lookup] ready")


def test_async_deferred_session_io_offloads_off_event_loop_and_preserves_order(tmp_path, caplog):
    """Under a running asyncio loop, deferred SessionStore writes offload in FIFO order without blocking the loop."""
    import asyncio
    import threading
    import time
    from praisonaiagents.session.store import DefaultSessionStore

    events = []
    first_started = threading.Event()
    allow_first = threading.Event()

    class RecordingStore(DefaultSessionStore):
        def _replace_deferred_result(self, session_id, message, note):
            tid = threading.get_ident()
            cid = message["tool_call_id"]
            if cid == "call_1":
                first_started.set()
                allow_first.wait(timeout=2.0)
            if cid == "call_boom":
                events.append(("boom", cid, tid))
                raise OSError("disk full")
            events.append(("replace", cid, tid))

        def _append_messages(self, session_id, messages, stats=None, usage=None):
            tid = threading.get_ident()
            tool_id = messages[-1]["tool_call_id"]
            events.append(("append", tool_id, tid))
            return True

    async def scenario():
        loop_tid = threading.get_ident()
        agent = Agent(name="async-io-agent", instructions="test", output="silent")
        agent._session_id = "sess-async-io"
        agent._session_store = RecordingStore(session_dir=str(tmp_path))
        agent._db = None
        agent.chat_history = [
            {"role": "tool", "tool_call_id": "call_1", "content": "started"},
            {"role": "tool", "tool_call_id": "call_boom", "content": "started"},
            {"role": "tool", "tool_call_id": "call_2", "content": "started"},
        ]

        # Enqueue 4 deferred session writes back-to-back while on the running event loop.
        agent._append_deferred_tool_message(
            {"role": "tool", "tool_call_id": "call_1", "content": "res1"}, "started"
        )
        agent._append_deferred_tool_message(
            {"role": "tool", "tool_call_id": "call_boom", "content": "res_boom"}, "started"
        )
        agent._append_deferred_tool_message(
            {"role": "tool", "tool_call_id": "call_2", "content": "res2"}, "started"
        )
        call_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_3", "type": "function", "function": {"name": "fn", "arguments": "{}"}}],
        }
        agent._append_deferred_tool_message(
            {"role": "tool", "tool_call_id": "call_3", "content": "res3"}, "started", call=call_msg
        )

        # Wait for worker thread to start call_1 without blocking the event loop thread.
        deadline = time.monotonic() + 2.0
        while not first_started.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert first_started.is_set(), "Deferred write did not start on background worker"
        allow_first.set()

        pending = list(getattr(agent, "_deferred_io_futures", ()))
        if pending:
            await asyncio.gather(*pending)
        return loop_tid

    with caplog.at_level(logging.WARNING, logger="praisonaiagents.agent.chat_mixin"):
        loop_tid = asyncio.run(scenario())

    # Exact FIFO order preserved even across a slow first write and an errored write.
    assert [(kind, cid) for kind, cid, _ in events] == [
        ("replace", "call_1"),
        ("boom", "call_boom"),
        ("replace", "call_2"),
        ("append", "call_3"),
    ]
    # Every write ran off the event loop thread.
    assert all(tid != loop_tid for _, _, tid in events), f"Ran inline on event loop thread {loop_tid}: {events}"
    assert any("disk full" in r.message for r in caplog.records)

    # Sync path (no running event loop) still runs inline on the caller thread.
    events.clear()
    allow_first.set()
    sync_agent = Agent(name="sync-io-agent", instructions="test", output="silent")
    sync_agent._session_id = "sess-sync-io"
    sync_agent._session_store = RecordingStore(session_dir=str(tmp_path))
    sync_agent._db = None
    sync_agent.chat_history = [{"role": "tool", "tool_call_id": "call_sync", "content": "started"}]
    sync_agent._append_deferred_tool_message(
        {"role": "tool", "tool_call_id": "call_sync", "content": "ok"}, "started"
    )
    assert events == [("replace", "call_sync", threading.get_ident())]


def test_async_deferred_session_io_cancelled_future_preserves_fifo_order(tmp_path):
    """Cancelling an executor future after _drain started must not spawn a concurrent worker out of order."""
    import asyncio
    import threading
    import time
    from praisonaiagents.session.store import DefaultSessionStore

    completed = []
    first_started = threading.Event()
    allow_first = threading.Event()
    third_done = threading.Event()

    class BlockingStore(DefaultSessionStore):
        def _replace_deferred_result(self, session_id, message, note):
            cid = message["tool_call_id"]
            if cid == "call_1":
                first_started.set()
                allow_first.wait(timeout=2.0)
            completed.append(cid)
            if cid == "call_3":
                third_done.set()

    async def scenario():
        agent = Agent(name="cancel-fifo-agent", instructions="test", output="silent")
        agent._session_id = "sess-cancel-fifo"
        agent._session_store = BlockingStore(session_dir=str(tmp_path))
        agent._db = None
        agent.chat_history = [
            {"role": "tool", "tool_call_id": "call_1", "content": "started"},
            {"role": "tool", "tool_call_id": "call_2", "content": "started"},
            {"role": "tool", "tool_call_id": "call_3", "content": "started"},
        ]

        agent._append_deferred_tool_message(
            {"role": "tool", "tool_call_id": "call_1", "content": "r1"}, "started"
        )
        agent._append_deferred_tool_message(
            {"role": "tool", "tool_call_id": "call_2", "content": "r2"}, "started"
        )

        # Wait until _drain is actively executing call_1 on the worker thread.
        deadline = time.monotonic() + 2.0
        while not first_started.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert first_started.is_set()

        # Cancel the asyncio wrapper future while _drain is still running, then enqueue call_3.
        for fut in list(getattr(agent, "_deferred_io_futures", ())):
            fut.cancel()
        await asyncio.sleep(0.02)  # let _on_done callback run

        agent._append_deferred_tool_message(
            {"role": "tool", "tool_call_id": "call_3", "content": "r3"}, "started"
        )
        # While call_1 is still blocked, neither call_2 nor call_3 may overtake it.
        await asyncio.sleep(0.05)
        assert completed == [], f"Second worker overtook running drain: {completed}"

        allow_first.set()
        deadline = time.monotonic() + 2.0
        while not third_done.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert third_done.is_set()

    asyncio.run(scenario())
    assert completed == ["call_1", "call_2", "call_3"]


def test_async_deferred_session_io_recovers_after_base_exception(tmp_path, caplog):
    """A BaseException inside a background deferred write must not wedge subsequent writes."""
    import asyncio
    import threading
    import time
    from praisonaiagents.session.store import DefaultSessionStore

    class _SimulatedBaseError(BaseException):
        pass

    completed = []
    first_started = threading.Event()
    allow_first = threading.Event()
    queued_done = threading.Event()
    fresh_done = threading.Event()

    class FailingStore(DefaultSessionStore):
        def _replace_deferred_result(self, session_id, message, note):
            cid = message["tool_call_id"]
            if cid == "call_fatal":
                first_started.set()
                allow_first.wait(timeout=2.0)
                raise _SimulatedBaseError("worker interrupted")
            completed.append(cid)
            if cid == "call_queued":
                queued_done.set()
            elif cid == "call_fresh":
                fresh_done.set()

    async def scenario():
        agent = Agent(name="base-exc-agent", instructions="test", output="silent")
        agent._session_id = "sess-base-exc"
        agent._session_store = FailingStore(session_dir=str(tmp_path))
        agent._db = None
        agent.chat_history = [
            {"role": "tool", "tool_call_id": "call_fatal", "content": "started"},
            {"role": "tool", "tool_call_id": "call_queued", "content": "started"},
            {"role": "tool", "tool_call_id": "call_fresh", "content": "started"},
        ]

        agent._append_deferred_tool_message(
            {"role": "tool", "tool_call_id": "call_fatal", "content": "r0"}, "started"
        )
        agent._append_deferred_tool_message(
            {"role": "tool", "tool_call_id": "call_queued", "content": "r1"}, "started"
        )

        deadline = time.monotonic() + 2.0
        while not first_started.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert first_started.is_set()
        allow_first.set()

        # Queued item after BaseException must still be drained automatically.
        deadline = time.monotonic() + 2.0
        while not queued_done.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert queued_done.is_set(), "Queued write wedged after BaseException"

        # A brand-new deferred write after the queue emptied must also run cleanly.
        agent._append_deferred_tool_message(
            {"role": "tool", "tool_call_id": "call_fresh", "content": "r2"}, "started"
        )
        deadline = time.monotonic() + 2.0
        while not fresh_done.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert fresh_done.is_set(), "Fresh write wedged after BaseException"

    with caplog.at_level(logging.WARNING, logger="praisonaiagents.agent.chat_mixin"):
        asyncio.run(scenario())

    assert completed == ["call_queued", "call_fresh"]
    assert any("worker interrupted" in r.message for r in caplog.records)


def test_mixed_sync_and_async_deferred_session_io_preserves_strict_fifo(tmp_path):
    """A sync caller arriving while async items are queued must not overtake them."""
    import asyncio
    import threading
    import time

    order = []
    first_started = threading.Event()
    allow_first = threading.Event()
    sync_started = threading.Event()
    sync_done = threading.Event()
    sync_errors = []

    agent = Agent(name="mixed-fifo-agent", instructions="test", output="silent")

    def work_1():
        first_started.set()
        allow_first.wait(timeout=2.0)
        order.append("async_1")

    def work_2():
        order.append("async_2")

    def work_sync():
        order.append("sync_3")

    def run_sync_caller():
        try:
            sync_started.set()
            agent._run_deferred_session_io(work_sync)
        except BaseException as exc:  # pragma: no cover
            sync_errors.append(exc)
        finally:
            sync_done.set()

    async def scenario():
        agent._run_deferred_session_io(work_1)
        agent._run_deferred_session_io(work_2)

        deadline = time.monotonic() + 2.0
        while not first_started.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert first_started.is_set()

        t = threading.Thread(target=run_sync_caller)
        t.start()
        assert sync_started.wait(timeout=2.0)
        # Give the sync thread time to enqueue work_sync and block on exec_lock.
        await asyncio.sleep(0.05)
        assert order == [], f"Sync caller overtook running/queued async writes: {order}"

        allow_first.set()
        t.join(timeout=2.0)
        assert sync_done.is_set()
        assert not sync_errors

        pending = list(getattr(agent, "_deferred_io_futures", ()))
        if pending:
            await asyncio.gather(*pending)

    asyncio.run(scenario())
    assert order == ["async_1", "async_2", "sync_3"]


def test_closed_loop_base_exception_flushes_stranded_items_on_next_sync_call(tmp_path):
    """Items stranded by a BaseException when the event loop closes must flush on a subsequent sync call."""
    import asyncio
    import threading
    import time

    class _SimulatedBaseError(BaseException):
        pass

    order = []
    fatal_started = threading.Event()
    allow_fatal = threading.Event()
    worker_finished = threading.Event()

    agent = Agent(name="closed-loop-flush-agent", instructions="test", output="silent")

    def work_fatal():
        fatal_started.set()
        allow_fatal.wait(timeout=2.0)
        try:
            raise _SimulatedBaseError("loop closed mid-write")
        finally:
            worker_finished.set()

    def work_stranded():
        order.append("stranded")

    def work_sync():
        order.append("sync_followup")

    loop = asyncio.new_event_loop()
    try:
        async def enqueue():
            agent._run_deferred_session_io(work_fatal)
            agent._run_deferred_session_io(work_stranded)
            deadline = time.monotonic() + 2.0
            while not fatal_started.is_set() and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            assert fatal_started.is_set()

        loop.run_until_complete(enqueue())
    finally:
        # Close the loop while work_fatal is still blocked on the worker thread.
        loop.close()

    # Release work_fatal -> raises BaseException -> call_soon_threadsafe sees closed loop.
    allow_fatal.set()
    assert worker_finished.wait(timeout=2.0)
    # Give _drain's finally block a brief moment to release exec_lock & clear owner.
    time.sleep(0.05)

    # Next sync call must flush work_stranded BEFORE work_sync in FIFO order.
    agent._run_deferred_session_io(work_sync)
    assert order == ["stranded", "sync_followup"]


def test_shallow_copy_agent_shares_coherent_deferred_io_state(tmp_path):
    """copy.copy(agent) must keep deferred I/O lock, queue, and owner bundled coherently."""
    import asyncio
    import copy
    import threading
    import time

    order = []
    first_started = threading.Event()
    allow_first = threading.Event()

    agent = Agent(name="copy-io-agent", instructions="test", output="silent")

    def work_1():
        first_started.set()
        allow_first.wait(timeout=2.0)
        order.append("orig_1")

    def work_2():
        order.append("clone_2")

    def work_3():
        order.append("clone_3_after_empty")

    async def scenario():
        agent._run_deferred_session_io(work_1)
        clone = copy.copy(agent)
        assert clone.__dict__["_deferred_io_state"] is agent.__dict__["_deferred_io_state"]

        deadline = time.monotonic() + 2.0
        while not first_started.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert first_started.is_set()

        # Enqueue via clone while agent's drain owns the queue -> must not spawn concurrent drain.
        clone._run_deferred_session_io(work_2)
        await asyncio.sleep(0.05)
        assert order == [], f"Clone spawned concurrent drain ahead of orig_1: {order}"

        allow_first.set()
        pending = list(getattr(agent, "_deferred_io_futures", ()))
        if pending:
            await asyncio.gather(*pending)
        assert order == ["orig_1", "clone_2"]

        # After orig's drain finishes and clears owner, clone must NOT see stale owner.
        clone._run_deferred_session_io(work_3)
        pending = list(getattr(clone, "_deferred_io_futures", ()))
        if pending:
            await asyncio.gather(*pending)

    asyncio.run(scenario())
    assert order == ["orig_1", "clone_2", "clone_3_after_empty"]

