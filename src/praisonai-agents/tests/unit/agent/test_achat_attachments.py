"""Async chat delivers ephemeral content only in the current model request."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonaiagents import Agent


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_backend", [False, True])
async def test_achat_attaches_content_without_storing_it(monkeypatch, tmp_path, custom_backend):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    agent = Agent(name="captioner", instructions="Describe the attachment.")
    agent._using_custom_llm = custom_backend
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}}
    prompt = "What is in this image?"
    expected = [{"type": "text", "text": prompt}, part]
    if custom_backend:
        complete = AsyncMock(return_value="A diagram.")
        monkeypatch.setattr(agent, "_custom_llm_get_response_async", complete)
    else:
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="A diagram.", reasoning_content=None)
        )])
        complete = AsyncMock(return_value=response)
        monkeypatch.setattr(agent, "_achat_completion_with_retry", complete)

    assert await agent.achat(prompt, attachments=[part], stream=False) == "A diagram."

    if custom_backend:
        assert complete.await_args.args[0]["prompt"] == expected
    else:
        assert complete.await_args.kwargs["messages"][-1]["content"] == expected
    assert agent.chat_history == [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "A diagram."},
    ]
