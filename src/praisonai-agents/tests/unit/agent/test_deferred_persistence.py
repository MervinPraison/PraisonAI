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
