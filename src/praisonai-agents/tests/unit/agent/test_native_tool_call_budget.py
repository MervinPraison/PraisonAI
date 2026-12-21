"""ExecutionConfig.max_tool_calls_per_turn is enforced on the native OpenAI loop (#7816)."""

import asyncio
from types import SimpleNamespace as NS

import pytest

from praisonaiagents import Agent, ExecutionConfig
from praisonaiagents.llm import openai_client as oc

executed = []


def charge(n: int) -> str:
    """Paid API call."""
    executed.append(n)
    return f"charged {n}"


@pytest.fixture
def api_calls(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    executed.clear()
    calls = []

    async def fake_create(self, messages, model="x", **kwargs):
        calls.append({"messages": list(messages), **kwargs})
        if len(calls) <= 3:  # three responses, each asking for three tool calls
            tcs = [
                NS(id=f"call_{len(calls)}_{i}", type="function",
                   function=NS(name="charge", arguments=f'{{"n": {i}}}'))
                for i in range(3)
            ]
            msg = NS(content=None, tool_calls=tcs, role="assistant", parsed=None, refusal=None)
            return NS(choices=[NS(message=msg, finish_reason="tool_calls")], usage=None)
        msg = NS(content="fin", tool_calls=None, role="assistant", parsed=None, refusal=None)
        return NS(choices=[NS(message=msg, finish_reason="stop")], usage=None)

    monkeypatch.setattr(oc.OpenAIClient, "acreate_completion", fake_create)
    return calls


def _agent(**kwargs):
    agent = Agent(name="t", instructions="x", llm="gpt-4o-mini", tools=[charge],
                  output="silent", **kwargs)
    assert not agent._using_custom_llm
    return agent


def _tc_id(tc):
    return tc["id"] if isinstance(tc, dict) else tc.id


def _assert_no_orphaned_tool_calls(messages):
    declared = [_tc_id(tc) for m in messages if m.get("tool_calls") for tc in m["tool_calls"]]
    answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    assert declared and set(declared) <= answered


def _assert_budget_enforced(api_calls, result):
    assert result == "fin"
    assert len(executed) == 2
    _assert_no_orphaned_tool_calls(api_calls[-1]["messages"])
    # Once the budget is spent, the model is asked to answer instead of calling tools.
    assert api_calls[1].get("tool_choice") == "none"


def test_sync_chat_enforces_budget(api_calls):
    agent = _agent(execution=ExecutionConfig(max_tool_calls_per_turn=2))
    _assert_budget_enforced(api_calls, agent.chat("go", stream=False))


def test_async_chat_enforces_budget(api_calls):
    agent = _agent(execution=ExecutionConfig(max_tool_calls_per_turn=2))
    _assert_budget_enforced(api_calls, asyncio.run(agent.achat("go", stream=False)))


def test_calls_within_budget_all_run(api_calls):
    agent = _agent(execution=ExecutionConfig(max_tool_calls_per_turn=9))
    assert agent.chat("go", stream=False) == "fin"
    assert len(executed) == 9
    assert all(c.get("tool_choice") != "none" for c in api_calls[:-1])
