"""Reflection takes a rate-limit slot for each request, and a stream says that it does not reflect."""
import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import ExecutionConfig, ReflectionConfig
from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.main import ReflectionOutput
from praisonaiagents.model_harness import ScriptedModel

STREAMS = {
    "iter_stream": lambda agent: "".join(agent.iter_stream("hello")),
    "start": lambda agent: "".join(agent.start("hello", stream=True)),
}


class Limiter:
    slots = 0

    def acquire(self, *args, **kwargs):
        self.slots += 1

    async def acquire_async(self, *args, **kwargs):
        self.slots += 1


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)
    monkeypatch.chdir(tmp_path)


def _reply(**message):
    return SimpleNamespace(usage=None, choices=[SimpleNamespace(
        message=SimpleNamespace(tool_calls=None, **message), finish_reason="stop")])


@pytest.mark.parametrize("is_async", [False, True])
def test_every_request_of_a_reflecting_agent_takes_a_slot(is_async):
    limiter, sent = Limiter(), []

    def answer(**kwargs):
        sent.append(("answer", limiter.slots))
        return _reply(content="text")

    def reflect(**kwargs):
        sent.append(("reflect", limiter.slots))
        return _reply(parsed=ReflectionOutput(reflection="could be better", satisfactory="no"))

    agent = Agent(
        name="reflector", instructions="x", llm="gpt-6-luna", output="silent", rules=False,
        reflection=ReflectionConfig(min_iterations=1, max_iterations=2),
        execution=ExecutionConfig(rate_limiter=limiter),
    )
    client = OpenAIClient(api_key="test", base_url="http://localhost:1/v1")
    client._sync_client, client._async_client = MagicMock(), MagicMock()
    for raw, mock in ((client._sync_client, MagicMock), (client._async_client, AsyncMock)):
        raw.chat.completions.create = mock(side_effect=answer)
        raw.beta.chat.completions.parse = mock(side_effect=reflect)
    agent._Agent__openai_client = client

    if is_async:
        asyncio.run(agent.achat("hello", stream=False))
    else:
        agent.chat("hello", stream=False)

    assert sent == [("answer", 1), ("reflect", 2), ("answer", 3), ("reflect", 4)]


@pytest.mark.parametrize("way", STREAMS)
@pytest.mark.parametrize("reflection, warnings", [(True, 1), (False, 0)])
def test_a_stream_says_once_that_it_does_not_reflect(way, reflection, warnings, caplog):
    model = ScriptedModel(["one", "two"])
    agent = Agent(name="writer", instructions="x", llm=model, output="silent", reflection=reflection)

    with caplog.at_level(logging.WARNING):
        assert [STREAMS[way](agent), STREAMS[way](agent)] == ["one", "two"]

    found = [r.getMessage() for r in caplog.records if "reflection is not applied" in r.getMessage()]
    assert len(found) == warnings
    assert all("writer" in text and "Use chat()" in text for text in found)
