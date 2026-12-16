"""Issue #7612: reflection uses the agent's model and is counted in cost
accounting; per-turn function tools are advertised to the model."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import ReflectionConfig
from praisonaiagents.llm.openai_client import OpenAIClient


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)
    monkeypatch.chdir(tmp_path)


def _reflecting_agent(**reflection):
    return Agent(
        name="reflector",
        instructions="be concise",
        llm="gpt-4o-mini",
        reflection=ReflectionConfig(min_iterations=1, max_iterations=1, **reflection),
        output="silent",
        rules=False,
    )


def _parse_response():
    from praisonaiagents.main import ReflectionOutput

    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(
            parsed=ReflectionOutput(reflection="fine", satisfactory="yes")))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
    )


def _completion():
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="initial answer", tool_calls=None))]
    )


class TestReflectionModel:
    def test_defaults_to_agent_model(self):
        assert _reflecting_agent().reflect_llm == "gpt-4o-mini"

    def test_explicit_reflection_llm_wins(self):
        assert _reflecting_agent(llm="gpt-4o").reflect_llm == "gpt-4o"


class TestReflectionUsageRecorded:
    def test_sync_reflection_uses_agent_model_and_is_counted(self):
        agent = _reflecting_agent()
        parse_mock = MagicMock(return_value=_parse_response())
        client = OpenAIClient(api_key="test", base_url="http://localhost:1/v1")
        client._sync_client = MagicMock()
        client._sync_client.beta.chat.completions.parse = parse_mock
        agent._Agent__openai_client = client
        agent._chat_completion = MagicMock(return_value=_completion())

        assert agent.chat("hello", stream=False) == "initial answer"
        assert parse_mock.call_args.kwargs["model"] == "gpt-4o-mini"
        assert agent._total_tokens_in == 100
        assert agent._total_tokens_out == 50

    def test_async_reflection_uses_agent_model_and_is_counted(self):
        agent = _reflecting_agent()
        parse_mock = AsyncMock(return_value=_parse_response())
        client = OpenAIClient(api_key="test", base_url="http://localhost:1/v1")
        client._async_client = MagicMock()
        client._async_client.chat.completions.create = AsyncMock(return_value=_completion())
        client._async_client.beta.chat.completions.parse = parse_mock
        agent._Agent__openai_client = client

        assert asyncio.run(agent.achat("hello", stream=False)) == "initial answer"
        assert parse_mock.call_args.kwargs["model"] == "gpt-4o-mini"
        # The main completion mock carries no usage, so these come from reflection.
        assert agent._total_tokens_in == 100
        assert agent._total_tokens_out == 50


def get_stock_price(symbol: str) -> str:
    """Get the stock price for a symbol."""
    return f"{symbol}: 123.45"


class TestPerTurnFunctionToolsAdvertised:
    def test_function_not_on_agent_is_formatted(self):
        agent = Agent(name="a", instructions="x", llm="gpt-4o-mini", output="silent")
        formatted = agent._format_tools_for_completion(tools=[get_stock_price])
        names = [t["function"]["name"] for t in formatted]
        assert names == ["get_stock_price"]
        params = formatted[0]["function"]["parameters"]
        assert "symbol" in params["properties"]

    def test_agent_own_tool_still_formatted(self):
        agent = Agent(name="a", instructions="x", llm="gpt-4o-mini",
                      tools=[get_stock_price], output="silent")
        names = [t["function"]["name"] for t in agent._format_tools_for_completion()]
        assert names == ["get_stock_price"]


def test_per_turn_callable_schema_matches_executed_callable():
    calls = []

    def lookup(old_parameter: str) -> str:
        raise AssertionError("The turn override must take precedence")

    def turn_lookup(symbol: str) -> str:
        calls.append(symbol)
        return f"Looked up {symbol}"

    turn_lookup.__name__ = "lookup"
    agent = Agent(
        name="a", instructions="x", llm="gpt-4o-mini", tools=[lookup],
        output="silent", rules=False,
    )
    call = SimpleNamespace(
        id="turn-lookup",
        type="function",
        function=SimpleNamespace(name="lookup", arguments='{"symbol":"test"}'),
    )
    tool_response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=None, tool_calls=[call]),
    )])
    client = OpenAIClient(api_key="test", base_url="http://localhost:1/v1")
    client._async_client = MagicMock()
    create = AsyncMock(side_effect=[tool_response, _completion()])
    client._async_client.chat.completions.create = create
    agent._Agent__openai_client = client

    assert asyncio.run(agent.achat("hello", tools=[turn_lookup], stream=False)) == "initial answer"
    schema = create.call_args_list[0].kwargs["tools"][0]["function"]
    assert list(schema["parameters"]["properties"]) == ["symbol"]
    assert calls == ["test"]


def test_sync_reflection_budget_exhaustion_rolls_back_turn(monkeypatch):
    from praisonaiagents import BudgetExceededError

    agent = _reflecting_agent()
    agent._max_budget = 0.001
    agent._on_budget_exceeded = "stop"
    monkeypatch.setattr(agent, "_calculate_llm_cost", lambda *args, **kwargs: 0.01)
    parse_mock = MagicMock(return_value=_parse_response())
    client = OpenAIClient(api_key="test", base_url="http://localhost:1/v1")
    client._sync_client = MagicMock()
    client._sync_client.beta.chat.completions.parse = parse_mock
    agent._Agent__openai_client = client
    agent._chat_completion = MagicMock(return_value=_completion())

    with pytest.raises(BudgetExceededError):
        agent.chat("hello", stream=False)
    parse_mock.assert_called_once()
    assert not agent.chat_history
