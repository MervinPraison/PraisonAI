"""The configured context manager controls model-visible async chat context."""

import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonaiagents import Agent


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_backend", [False, True])
@pytest.mark.parametrize("overflow", [False, True])
async def test_achat_uses_configured_context_manager(monkeypatch, tmp_path, custom_backend, overflow):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(Agent, "_default_model", "gpt-4o-mini")
    monkeypatch.setattr(Agent, "_default_model_checked", True)
    agent = Agent(name="historian", instructions="Answer from context.", context=True, output="silent")
    agent._using_custom_llm = custom_backend
    old_turn = {"role": "user", "content": "A long previous question"}
    agent.chat_history = [old_turn, {"role": "assistant", "content": "Some previous answer"}]
    loop_thread = threading.get_ident()
    calls = []

    def process(*, messages, system_prompt, **kwargs):
        calls.append((threading.get_ident(), system_prompt, messages))
        return {"messages": [m for m in messages if m != old_turn], "optimized": True}

    monkeypatch.setattr(agent.context_manager, "process", process)
    if custom_backend:
        complete = AsyncMock(return_value="Done.")
        monkeypatch.setattr(agent, "_custom_llm_get_response_async", complete)
    else:
        complete = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="Done.", reasoning_content=None)
        )]))
        monkeypatch.setattr(agent, "_achat_completion_with_retry", complete)

    prompt = "Continue " * 3000 if overflow else "Continue"
    if overflow:
        monkeypatch.setattr("praisonaiagents.context.budgeter.get_model_limit", lambda model: 800)
    assert await agent.achat(prompt, stream=False) == "Done."
    assert len(calls) == 1 and calls[0][0] != loop_thread
    assert calls[0][1] and all(m["role"] != "system" for m in calls[0][2])
    messages = (
        complete.await_args.args[0]["chat_history"] if custom_backend
        else complete.await_args.kwargs["messages"]
    )
    assert old_turn not in messages
    assert old_turn in agent.chat_history

    visible = list(messages)
    if custom_backend:
        visible.append({"role": "user", "content": complete.await_args.args[0]["prompt"]})
    turns = [m["content"] for m in visible if m["role"] == "user"]
    assert len(turns) == 1
    if overflow:
        assert 0 < len(turns[0]) < len(prompt)
    else:
        assert turns[0] == prompt
    assert agent.chat_history[-2]["content"] == prompt
