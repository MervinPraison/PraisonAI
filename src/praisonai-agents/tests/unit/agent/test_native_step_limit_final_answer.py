"""The last step allowed by max_iter is an answer, not a tool call, on the native OpenAI loop (#8044)."""

import asyncio
from types import SimpleNamespace as NS

import pytest

from praisonaiagents import Agent, ExecutionConfig
from praisonaiagents.llm import openai_client as oc

executed = []


def lookup(page: int) -> str:
    """Look up a page."""
    executed.append(page)
    return f"page {page}"


@pytest.fixture
def api_calls(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    executed.clear()
    calls = []

    async def fake_create(self, messages, model="x", **kwargs):
        calls.append({"messages": list(messages), **kwargs})
        # A model that keeps calling tools whenever it is allowed to.
        if kwargs.get("tools") and kwargs.get("tool_choice") != "none":
            tc = NS(id=f"call_{len(calls)}", type="function",
                    function=NS(name="lookup", arguments=f'{{"page": {len(calls)}}}'))
            msg = NS(content=None, tool_calls=[tc], role="assistant", parsed=None, refusal=None)
            return NS(choices=[NS(message=msg, finish_reason="tool_calls")], usage=None)
        msg = NS(content="FINAL ANSWER", tool_calls=None, role="assistant", parsed=None, refusal=None)
        return NS(choices=[NS(message=msg, finish_reason="stop")], usage=None)

    monkeypatch.setattr(oc.OpenAIClient, "acreate_completion", fake_create)
    return calls


def _agent():
    agent = Agent(name="research", instructions="Research", llm="gpt-4o-mini", tools=[lookup],
                  output="silent", execution=ExecutionConfig(max_iter=3))
    assert not agent._using_custom_llm
    return agent


def _assert_last_step_answers(api_calls, result):
    assert result == "FINAL ANSWER"
    assert len(api_calls) == 3
    assert len(executed) == 2
    assert all(c.get("tool_choice") != "none" for c in api_calls[:-1])
    assert api_calls[-1].get("tool_choice") == "none"


def test_sync_chat_answers_on_last_step(api_calls):
    _assert_last_step_answers(api_calls, _agent().chat("go", stream=False))


def test_async_chat_answers_on_last_step(api_calls):
    _assert_last_step_answers(api_calls, asyncio.run(_agent().achat("go", stream=False)))
