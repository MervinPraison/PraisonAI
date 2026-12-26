"""Issue #7612: a reflection round asks the model once for the new answer, and
every round tells the model what to reflect on, on chat() and achat() alike."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import ReflectionConfig
from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.main import ReflectionOutput


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("is_async", [False, True])
def test_each_round_reflects_on_the_latest_answer_and_asks_once(is_async):
    sent = []

    def answer(**kwargs):
        sent.append(("answer", kwargs["messages"][-1]["content"]))
        text = f"answer {sum(kind == 'answer' for kind, _ in sent)}"
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=text, tool_calls=None), finish_reason="stop")],
            usage=None,
        )

    def reflect(**kwargs):
        sent.append(("reflect", kwargs["messages"][-1]["content"]))
        parsed = ReflectionOutput(reflection="could be better", satisfactory="no")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))], usage=None)

    agent = Agent(
        name="reflector", instructions="be concise", llm="gpt-4o-mini",
        reflection=ReflectionConfig(min_iterations=1, max_iterations=3),
        output="silent", rules=False,
    )
    client = OpenAIClient(api_key="test", base_url="http://localhost:1/v1")
    client._sync_client, client._async_client = MagicMock(), MagicMock()
    for raw, mock in ((client._sync_client, MagicMock), (client._async_client, AsyncMock)):
        raw.chat.completions.create = mock(side_effect=answer)
        raw.beta.chat.completions.parse = mock(side_effect=reflect)
    agent._Agent__openai_client = client

    if is_async:
        result = asyncio.run(agent.achat("hello", stream=False))
    else:
        result = agent.chat("hello", stream=False)

    assert [kind for kind, _ in sent] == ["answer", "reflect"] * 3
    for number, (_, prompt) in enumerate(sent[1::2], start=1):
        assert f"Reflect on your previous response: 'answer {number}'" in prompt
    assert result == "answer 3"
