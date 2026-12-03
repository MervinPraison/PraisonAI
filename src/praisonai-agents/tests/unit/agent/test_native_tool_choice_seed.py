"""tool_choice/seed reach the API on the default OpenAI-native route (#7005)."""

import asyncio
from types import SimpleNamespace as NS

import pytest

from praisonaiagents import Agent
from praisonaiagents.llm import openai_client as oc


def get_weather(city: str) -> str:
    """Get weather."""
    return "sunny"


@pytest.fixture
def api_calls(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    calls = []

    async def fake_create(self, messages, model="x", **kwargs):
        calls.append(kwargs)
        if len(calls) % 2 == 1:  # first request of each turn calls the tool
            tc = NS(id=f"call_{len(calls)}", type="function",
                    function=NS(name="get_weather", arguments='{"city": "Paris"}'))
            msg = NS(content=None, tool_calls=[tc], role="assistant", parsed=None, refusal=None)
            return NS(choices=[NS(message=msg, finish_reason="tool_calls")], usage=None)
        msg = NS(content="It is sunny", tool_calls=None, role="assistant", parsed=None, refusal=None)
        return NS(choices=[NS(message=msg, finish_reason="stop")], usage=None)

    monkeypatch.setattr(oc.OpenAIClient, "acreate_completion", fake_create)
    return calls


def _agent():
    agent = Agent(name="w", instructions="x", llm="gpt-4o-mini", tools=[get_weather], output="silent")
    assert not agent._using_custom_llm
    return agent


def test_chat_forwards_tool_choice_and_seed(api_calls):
    assert _agent().chat("weather?", tool_choice="required", seed=42, stream=False) == "It is sunny"
    assert api_calls[0]["tool_choice"] == "required"
    assert api_calls[0]["seed"] == 42
    # The forced choice must not repeat after the tool ran, or the loop never answers.
    assert api_calls[1]["tool_choice"] == "auto"
    assert api_calls[1]["seed"] == 42


def test_achat_forwards_tool_choice_and_seed(api_calls):
    asyncio.run(_agent().achat("weather?", tool_choice="required", seed=7, stream=False))
    assert api_calls[0]["tool_choice"] == "required"
    assert api_calls[0]["seed"] == 7


def test_yaml_tool_choice_used_on_native_route(api_calls):
    agent = _agent()
    agent._yaml_tool_choice = "required"
    agent.chat("weather?", stream=False)
    assert api_calls[0]["tool_choice"] == "required"


def test_defaults_unchanged(api_calls):
    _agent().chat("weather?", stream=False)
    assert api_calls[0].get("tool_choice") is None
    assert "seed" not in api_calls[0]
