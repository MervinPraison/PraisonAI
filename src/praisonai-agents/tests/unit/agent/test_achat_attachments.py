"""Async chat delivers ephemeral content only in the current model request."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonaiagents import Agent


@pytest.fixture
def captioner(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(Agent, "_default_model", "gpt-4o-mini")
    monkeypatch.setattr(Agent, "_default_model_checked", True)
    return Agent(name="captioner", instructions="Describe the attachment.", output="silent")


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_backend", [False, True])
async def test_achat_attaches_content_without_storing_it(monkeypatch, captioner, custom_backend):
    agent = captioner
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

@pytest.mark.asyncio
async def test_achat_guardrail_retry_keeps_attachments_only_in_request(monkeypatch, captioner):
    agent = captioner
    agent._using_custom_llm = True
    agent.max_guardrail_retries = 1
    first = AsyncMock(return_value="Incomplete")
    retry = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="Approved", reasoning_content=None)
    )]))
    monkeypatch.setattr(agent, "_custom_llm_get_response_async", first)
    monkeypatch.setattr(agent, "_execute_unified_achat_completion", retry)
    monkeypatch.setattr(agent, "_guardrail_retry_delay", lambda attempt: 0)
    monkeypatch.setattr(agent, "_validate_with_guardrail",
                        lambda text: (text == "Approved", text, "Try again"))
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}}
    assert await agent.achat("Describe", attachments=[image], stream=False) == "Approved"
    content = first.await_args.args[0]["prompt"]
    assert image in content
    assert [m["content"] for m in retry.await_args.args[0]].count(content) == 1
    assert [m["content"] for m in agent.chat_history] == ["Describe", "Approved"]
