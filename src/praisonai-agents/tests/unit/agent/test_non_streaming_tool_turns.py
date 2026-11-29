"""Regression tests for Issue #6903 (part 1): non-streaming chat()/achat()
must commit tool-call and tool-result turns to chat_history / stores and emit
DbAdapter.on_tool_call on both sync and async execution boundaries.
"""

from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.session import DefaultSessionStore


def _lookup(order_id: str) -> str:
    """Look up an order tracking number."""
    return f"tracking=1Z999({order_id})"


def _make_response(content: str, tool_calls=None):
    message = SimpleNamespace(
        role="assistant",
        content=content,
        tool_calls=tool_calls,
        reasoning_content=None,
        parsed=None,
    )
    choice = SimpleNamespace(message=message, finish_reason="stop", index=0)
    return SimpleNamespace(id="chatcmpl-test", choices=[choice], usage=None)


def _make_tool_call(call_id: str = "call_1", name: str = "_lookup", arguments: str = '{"order_id": "42"}'):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class _StubOpenAIClient(OpenAIClient):
    """OpenAIClient stub driving deterministic tool -> final responses without network."""

    def __init__(self):
        super().__init__(api_key="test-key")
        self.recorded_requests = []
        self._turn_script = []

    def queue_turn(self, *responses):
        self._turn_script.extend(responses)

    async def acreate_completion(self, messages, **kwargs):
        self.recorded_requests.append([dict(m) for m in messages])
        if not self._turn_script:
            raise AssertionError("No stub response queued")
        return self._turn_script.pop(0)


class _RecordingDbAdapter:
    def __init__(self):
        self.calls = []
        self.assistant_calls = []
        self.tool_messages = []
        self.tool_calls = []

    def on_agent_start(self, agent_name, session_id, user_id=None, metadata=None):
        self.calls.append("on_agent_start")
        return []

    def on_run_start(self, session_id, run_id, input_content=None, metadata=None):
        self.calls.append("on_run_start")

    def on_user_message(self, session_id, content, metadata=None):
        self.calls.append("on_user_message")

    def on_agent_message(self, session_id, content, metadata=None):
        self.calls.append("on_agent_message")

    def on_assistant_message(self, session_id, content, tool_calls=None, metadata=None):
        self.calls.append("on_assistant_message")
        self.assistant_calls.append((session_id, content, tool_calls))

    def on_tool_message(self, session_id, content, tool_call_id, metadata=None):
        self.calls.append("on_tool_message")
        self.tool_messages.append((session_id, content, tool_call_id))

    def on_tool_call(self, session_id, tool_name, args, result, metadata=None):
        self.calls.append("on_tool_call")
        self.tool_calls.append((session_id, tool_name, args, result, metadata))

    def on_run_end(self, session_id, run_id, output_content=None, status="completed", metrics=None, metadata=None):
        self.calls.append("on_run_end")

    def on_agent_end(self, session_id, metadata=None):
        self.calls.append("on_agent_end")

    def close(self):
        self.calls.append("close")


def _build_agent(stub_client, *, db=None, session_id="sess-test", session_store=None):
    agent = Agent(
        name="t",
        instructions="hi",
        llm="gpt-4o-mini",
        tools=[_lookup],
        output="silent",
    )
    agent._Agent__openai_client = stub_client
    agent._unified_dispatcher = None
    agent._session_id = session_id
    if db is not None:
        agent._db = db
        agent._db_initialized = True
    if session_store is not None:
        agent._session_store = session_store
        agent._session_store_initialized = True
    return agent


def test_sync_chat_commits_tool_turns_to_history_store_and_db(tmp_path):
    stub = _StubOpenAIClient()
    stub.queue_turn(
        _make_response("", tool_calls=[_make_tool_call()]),
        _make_response("Order 42 has tracking=1Z999(42)."),
        _make_response("The tracking number is 1Z999(42)."),
    )
    store = DefaultSessionStore(session_dir=str(tmp_path))
    db = _RecordingDbAdapter()
    agent = _build_agent(stub, db=db, session_id="sess-sync", session_store=store)

    out1 = agent.chat("where is order 42?", stream=False)
    assert "1Z999" in out1
    assert [m["role"] for m in agent.chat_history] == ["user", "assistant", "tool", "assistant"]
    assert agent.chat_history[1]["tool_calls"][0]["id"] == "call_1"
    assert agent.chat_history[2]["tool_call_id"] == "call_1"
    assert "tracking=1Z999(42)" in agent.chat_history[2]["content"]

    # DbAdapter received on_tool_call, on_assistant_message and on_tool_message.
    assert "on_tool_call" in db.calls
    assert "on_assistant_message" in db.calls
    assert "on_tool_message" in db.calls
    assert db.tool_calls[0][1] == "_lookup"
    assert db.tool_calls[0][2] == {"order_id": "42"}
    assert "tracking=1Z999(42)" in str(db.tool_calls[0][3])
    assert db.tool_calls[0][4] == {"tool_call_id": "call_1"}

    # Follow-up turn receives the prior assistant tool_calls + tool result.
    agent.chat("what was the tracking number?", stream=False)
    turn2_roles = [m["role"] for m in stub.recorded_requests[-1]]
    assert turn2_roles == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert any(
        m.get("role") == "tool" and "tracking=1Z999(42)" in str(m.get("content", ""))
        for m in stub.recorded_requests[-1]
    )


def test_sync_chat_persists_tool_turns_to_session_store_for_resume(tmp_path):
    stub = _StubOpenAIClient()
    stub.queue_turn(
        _make_response("", tool_calls=[_make_tool_call()]),
        _make_response("Order 42 has tracking=1Z999(42)."),
    )
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _build_agent(stub, session_id="sess-resume", session_store=store)
    agent.chat("where is order 42?", stream=False)

    stored = store.get_chat_history("sess-resume")
    assert [m["role"] for m in stored] == ["user", "assistant", "tool", "assistant"]
    assert stored[1]["tool_calls"][0]["id"] == "call_1"
    assert stored[2]["tool_call_id"] == "call_1"
    assert "tracking=1Z999(42)" in stored[2]["content"]


@pytest.mark.asyncio
async def test_async_achat_commits_tool_turns_to_history_store_and_db(tmp_path):
    stub = _StubOpenAIClient()
    stub.queue_turn(
        _make_response("", tool_calls=[_make_tool_call()]),
        _make_response("Order 42 has tracking=1Z999(42)."),
        _make_response("The tracking number is 1Z999(42)."),
    )
    store = DefaultSessionStore(session_dir=str(tmp_path))
    db = _RecordingDbAdapter()
    agent = _build_agent(stub, db=db, session_id="sess-async", session_store=store)

    out1 = await agent.achat("where is order 42?", stream=False)
    assert "1Z999" in out1
    assert [m["role"] for m in agent.chat_history] == ["user", "assistant", "tool", "assistant"]
    assert agent.chat_history[1]["tool_calls"][0]["id"] == "call_1"
    assert agent.chat_history[2]["tool_call_id"] == "call_1"
    assert "tracking=1Z999(42)" in agent.chat_history[2]["content"]

    assert "on_tool_call" in db.calls
    assert "on_assistant_message" in db.calls
    assert "on_tool_message" in db.calls
    assert db.tool_calls[0][1] == "_lookup"
    assert db.tool_calls[0][4] == {"tool_call_id": "call_1"}

    await agent.achat("what was the tracking number?", stream=False)
    turn2_roles = [m["role"] for m in stub.recorded_requests[-1]]
    assert turn2_roles == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert any(
        m.get("role") == "tool" and "tracking=1Z999(42)" in str(m.get("content", ""))
        for m in stub.recorded_requests[-1]
    )


@pytest.mark.asyncio
async def test_async_db_adapter_aon_tool_call_is_awaited():
    calls = []

    class _AsyncDbAdapter:
        async def aon_tool_call(self, session_id, tool_name, args, result, metadata=None):
            calls.append((session_id, tool_name, args, result, metadata))

    agent = Agent(name="t", instructions="t", tools=[_lookup])
    agent._db = _AsyncDbAdapter()
    agent._session_id = "sess-adb"
    agent._db_initialized = True

    res = await agent.execute_tool_async("_lookup", {"order_id": "7"}, tool_call_id="call_7")
    assert res == "tracking=1Z999(7)"
    assert calls == [("sess-adb", "_lookup", {"order_id": "7"}, "tracking=1Z999(7)", {"tool_call_id": "call_7"})]
