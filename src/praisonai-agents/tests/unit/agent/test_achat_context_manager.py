"""The configured context manager controls model-visible async chat context."""

import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonaiagents import Agent


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_backend", [False, True])
async def test_achat_uses_configured_context_manager(monkeypatch, tmp_path, custom_backend):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    agent = Agent(name="historian", instructions="Answer from context.", context=True)
    agent._using_custom_llm = custom_backend
    old_turn = {"role": "user", "content": "A long previous question"}
    agent.chat_history = [old_turn, {"role": "assistant", "content": "Some previous answer"}]
    loop_thread = threading.get_ident()
    calls = []

    def process(*, messages, **kwargs):
        calls.append(threading.get_ident())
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

    assert await agent.achat("Continue", stream=False) == "Done."
    assert len(calls) == 1 and calls[0] != loop_thread
    messages = (
        complete.await_args.args[0]["chat_history"] if custom_backend
        else complete.await_args.kwargs["messages"]
    )
    assert old_turn not in messages
    assert old_turn in agent.chat_history
