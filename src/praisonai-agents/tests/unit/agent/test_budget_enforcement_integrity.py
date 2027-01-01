"""Regression tests for budget enforcement & rollback integrity (PR 8905 follow-ups).

Covers:
1. ``iter_stream()`` running ``BEFORE_LLM`` hooks before checking the pre-call
   budget estimate (and checking once, not twice).
2. ``MemoryConfig(db=...)`` not leaving unanswered user prompts persisted in DB
   or ``chat_history`` when a turn is refused by ``max_budget``.
3. OpenAI tool loop preserving already-ran tool turns when ``paid.settle()``
   raises ``BudgetExceededError``.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest

from praisonaiagents import Agent, BudgetExceededError, ExecutionConfig, MemoryConfig
from praisonaiagents.hooks import HookEvent, HookResult
from praisonaiagents.hooks.registry import HookRegistry
from praisonaiagents.llm.openai_client import OpenAIClient
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401
    REQUESTS,
    _agent,
    _turn,
    stub,
)


class _SyncRecordingDb:
    def __init__(self):
        self.rows = []

    def on_agent_start(self, **kwargs):
        return []

    def on_run_start(self, **kwargs):
        pass

    def on_run_end(self, **kwargs):
        pass

    def on_user_message(self, session_id, content, *args, **kwargs):
        self.rows.append(("user", content))

    def on_assistant_message(self, session_id, content, tool_calls=None, *args, **kwargs):
        self.rows.append(("assistant_tools", len(tool_calls or ())))

    def on_tool_message(self, session_id, content, tool_call_id=None, *args, **kwargs):
        self.rows.append(("tool", content))

    def on_agent_message(self, session_id, content, *args, **kwargs):
        self.rows.append(("assistant", content))


class _AsyncRecordingDb:
    def __init__(self):
        self.rows = []

    async def on_agent_start(self, **kwargs):
        return []

    async def on_run_start(self, **kwargs):
        pass

    async def on_run_end(self, **kwargs):
        pass

    async def on_user_message(self, session_id, content, *args, **kwargs):
        self.rows.append(("user", content))

    async def on_assistant_message(self, session_id, content, tool_calls=None, *args, **kwargs):
        self.rows.append(("assistant_tools", len(tool_calls or ())))

    async def on_tool_message(self, session_id, content, tool_call_id=None, *args, **kwargs):
        self.rows.append(("tool", content))

    async def on_agent_message(self, session_id, content, *args, **kwargs):
        self.rows.append(("assistant", content))


# --- 1. iter_stream() budget check runs after BEFORE_LLM and only once --------


def test_iter_stream_before_llm_shrink_saves_turn_from_budget_stop(stub, monkeypatch):  # noqa: F811
    """A BEFORE_LLM hook that shrinks messages must run before the pre-call budget check."""
    hooks = HookRegistry()

    def shrink(event):
        messages = [
            {**msg, "content": "short"}
            if msg.get("role") == "user" and isinstance(msg.get("content"), str)
            else msg
            for msg in event.messages
        ]
        return HookResult(decision="allow", modified_input={"messages": messages})

    hooks.register_function(HookEvent.BEFORE_LLM, shrink, sequential=True)
    agent = _agent(
        "openai_client",
        stub,
        hooks=hooks,
        execution=ExecutionConfig(max_budget=0.05),
    )

    # Estimate scales with user message text length: the raw prompt exceeds budget,
    # while the shrunk prompt fits easily.
    def estimate_by_length(messages, max_tokens=None):
        chars = sum(
            len(str(m.get("content") or ""))
            for m in messages
            if m.get("role") == "user"
        )
        return 0.10 if chars > 100 else 0.001

    monkeypatch.setattr(agent, "_estimate_min_call_cost", estimate_by_length)

    budget_checks = 0
    orig_check = agent._check_budget_before_request

    def count_checks(*args, **kwargs):
        nonlocal budget_checks
        budget_checks += 1
        return orig_check(*args, **kwargs)

    monkeypatch.setattr(agent, "_check_budget_before_request", count_checks)

    big_prompt = "x" * 300
    assert _turn(agent, "stream", big_prompt) == "hello"
    assert len(REQUESTS) == 1
    assert REQUESTS[0][1]["messages"][-1]["content"] == "short"
    assert budget_checks == 1


# --- 2. MemoryConfig(db=...) budget-refused turn leaves no persisted prompt ---


@pytest.mark.parametrize(
    "route,reason",
    [
        ("openai_client", "spent"),
        ("litellm_chat", "spent"),
        ("openai_client", "estimate"),
    ],
)
@pytest.mark.parametrize("mode", ["chat", "achat", "stream"])
def test_db_budget_refused_turn_persists_no_unanswered_prompt(
    stub, monkeypatch, route, mode, reason
):  # noqa: F811
    db = _SyncRecordingDb()
    agent = _agent(
        route,
        stub,
        memory=MemoryConfig(db=db, session_id="budget-db-sync"),
        execution=ExecutionConfig(max_budget=0.05),
    )
    if reason == "spent":
        agent._total_cost = 0.06
    else:
        monkeypatch.setattr(agent, "_estimate_min_call_cost", lambda *a, **k: 0.10)

    with pytest.raises(BudgetExceededError):
        _turn(agent, mode, "do not persist me")

    assert REQUESTS == []
    assert db.rows == []
    assert agent.chat_history == []


@pytest.mark.parametrize(
    "route,reason",
    [
        ("openai_client", "spent"),
        ("litellm_chat", "spent"),
        ("openai_client", "estimate"),
    ],
)
def test_async_db_budget_refused_achat_persists_no_unanswered_prompt(
    stub, monkeypatch, route, reason
):  # noqa: F811
    db = _AsyncRecordingDb()
    agent = _agent(
        route,
        stub,
        memory=MemoryConfig(db=db, session_id="budget-db-async"),
        execution=ExecutionConfig(max_budget=0.05),
    )
    if reason == "spent":
        agent._total_cost = 0.06
    else:
        monkeypatch.setattr(agent, "_estimate_min_call_cost", lambda *a, **k: 0.10)

    with pytest.raises(BudgetExceededError):
        asyncio.run(agent.achat("do not persist me"))

    assert REQUESTS == []
    assert db.rows == []
    assert agent.chat_history == []


# --- 3. OpenAI async tool loop paid.settle() preserves already-ran tool turns -


@pytest.mark.parametrize("entry", ["chat", "achat"])
def test_openai_tool_loop_settle_budget_error_preserves_ran_tool_turns(
    monkeypatch, tmp_path, entry
):
    """When paid.settle() raises BudgetExceededError after a tool ran, keep the tool turns."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    call = SimpleNamespace(
        id="call_ran_1",
        type="function",
        function=SimpleNamespace(name="work", arguments="{}"),
    )
    tool_reply = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None, tool_calls=[call]),
                finish_reason="tool_calls",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )
    create = AsyncMock(return_value=tool_reply)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    ran = []

    def work() -> str:
        """Run a side-effecting tool."""
        ran.append("executed")
        return "tool-output-42"

    db = _SyncRecordingDb()
    agent = Agent(
        name="budget-tool",
        instructions="x",
        llm="gpt-4o-mini",
        output="silent",
        tools=[work],
        memory=MemoryConfig(db=db, session_id="budget-tool-sess"),
        execution=ExecutionConfig(max_budget=0.01),
    )
    monkeypatch.setattr(
        agent,
        "_calculate_llm_cost",
        lambda *_, response=None, **__: 0.02 if response else 0.0,
    )

    with (
        patch.object(OpenAIClient, "_use_responses_api", return_value=False),
        patch.object(
            OpenAIClient, "async_client", new_callable=PropertyMock, return_value=client
        ),
        pytest.raises(BudgetExceededError),
    ):
        if entry == "chat":
            agent.chat("run work", stream=False)
        else:
            asyncio.run(agent.achat("run work", stream=False))

    assert ran == ["executed"]
    assert create.await_count == 1
    assert [m["role"] for m in agent.chat_history] == ["user", "assistant", "tool"]
    assert "tool-output-42" in agent.chat_history[2]["content"]
    assert db.rows[:2] == [("user", "run work"), ("assistant_tools", 1)]
    assert db.rows[2][0] == "tool" and "tool-output-42" in db.rows[2][1]
