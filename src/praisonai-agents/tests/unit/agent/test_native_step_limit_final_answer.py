"""A run cut short by max_iter still returns an answer on the native OpenAI loop (#8044)."""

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
def fake_model(monkeypatch, tmp_path):
    """Calls a tool whenever it is allowed to, unless ``wants_tool`` says otherwise."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    executed.clear()
    fake = NS(calls=[], streamed=0,
              wants_tool=lambda kwargs: kwargs.get("tools") and kwargs.get("tool_choice") != "none")

    async def create(self, messages, model="x", **kwargs):
        fake.calls.append({"messages": list(messages), **kwargs})
        tool_calls, content = None, "FINAL ANSWER"
        if fake.wants_tool(kwargs):
            n = len(fake.calls)
            tool_calls, content = [NS(id=f"call_{n}", type="function", function=NS(
                name="lookup", arguments=f'{{"page": {n}}}'))], None
        msg = NS(content=content, tool_calls=tool_calls, role="assistant", parsed=None, refusal=None)
        return NS(choices=[NS(message=msg, finish_reason="tool_calls" if tool_calls else "stop")], usage=None)

    async def stream(self, messages, model="x", **kwargs):
        fake.streamed += 1
        return await create(self, messages, model, **kwargs)

    monkeypatch.setattr(oc.OpenAIClient, "acreate_completion", create)
    monkeypatch.setattr(oc.OpenAIClient, "process_stream_response_async", stream)
    return fake


def _agent(max_iter=3):
    agent = Agent(name="research", instructions="Research", llm="gpt-4o-mini", tools=[lookup],
                  output="silent", execution=ExecutionConfig(max_iter=max_iter))
    assert not agent._using_custom_llm
    return agent


def _chat(agent, mode, stream):
    if mode == "async":
        return asyncio.run(agent.achat("go", stream=stream))
    return agent.chat("go", stream=stream)


@pytest.mark.parametrize("max_iter", [1, 3])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_step_limit_still_returns_an_answer(fake_model, mode, stream, max_iter):
    agent = _agent(max_iter)

    assert _chat(agent, mode, stream) == "FINAL ANSWER"
    assert agent.last_stop_reason == "max_steps"
    if stream and mode == "async":  # silent sync chat() does not stream its requests
        assert fake_model.streamed == len(fake_model.calls)
    # Every allowed step may use a tool; one more request, without tools, answers.
    assert len(executed) == max_iter
    assert [c.get("tool_choice") == "none" for c in fake_model.calls] == [False] * max_iter + [True]
    assert fake_model.calls[-1]["messages"][-1]["role"] == ("user" if max_iter == 1 else "tool")


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_answer_on_the_last_step_is_a_completed_run(fake_model, mode):
    fake_model.wants_tool = lambda kwargs: len(fake_model.calls) < 3
    agent = _agent()

    assert _chat(agent, mode, False) == "FINAL ANSWER"
    assert agent.last_stop_reason == "completed"
    assert len(fake_model.calls) == 3


def test_tool_call_in_the_extra_request_is_not_run(fake_model):
    fake_model.wants_tool = lambda kwargs: True  # a server that ignores tool_choice="none"
    agent = _agent()
    _chat(agent, "sync", False)

    assert agent.last_stop_reason == "max_steps"
    assert len(executed) == 3
    assert len(fake_model.calls) == 4
