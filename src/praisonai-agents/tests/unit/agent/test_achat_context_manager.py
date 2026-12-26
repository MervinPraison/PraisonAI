"""The configured context manager controls model-visible async chat context."""

import logging
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonaiagents import Agent
from praisonaiagents.context.tokens import estimate_tool_schema_tokens


def lookup_weather(city: str) -> str:
    """Return a weather report for a city."""
    return city


class MCPToolIterable:
    """MCP-like reusable iterable: intentionally has no ``__len__``."""

    def __iter__(self):
        return iter([lookup_weather])


SINGLE_TOOL_SCHEMA = {
    "type": "function",
    "function": {"name": "lookup_weather", "description": "Look up weather."},
}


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


def test_context_management_counts_mcp_like_iterable_tools(monkeypatch, tmp_path, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    agent = Agent(name="weather", context=True, output="silent")
    messages = [{"role": "user", "content": "What is the weather?"}]

    agent._apply_context_management(messages, tools=[lookup_weather])
    expected = agent.context_manager._ledger.get_ledger().tools_schema

    with caplog.at_level(logging.ERROR, logger="praisonaiagents.agent.chat_mixin"):
        agent._apply_context_management(messages, tools=MCPToolIterable())

    assert agent.context_manager._ledger.get_ledger().tools_schema == expected > 0
    assert not any("Context management failed" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    ("tools_factory", "expected_tokens", "expected_next"),
    [
        pytest.param(
            lambda: SINGLE_TOOL_SCHEMA,
            estimate_tool_schema_tokens(SINGLE_TOOL_SCHEMA),
            None,
            id="sized-dict",
        ),
        pytest.param(
            lambda: iter([lookup_weather]),
            0,
            lookup_weather,
            id="one-shot-iterator",
        ),
    ],
)
def test_context_management_preserves_tool_input_semantics(
    monkeypatch, tmp_path, caplog, tools_factory, expected_tokens, expected_next
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    agent = Agent(name="weather", context=True, output="silent")
    tools = tools_factory()

    with caplog.at_level(logging.ERROR, logger="praisonaiagents.agent.chat_mixin"):
        agent._apply_context_management([], tools=tools)

    assert agent.context_manager._ledger.get_ledger().tools_schema == expected_tokens
    if expected_next is not None:
        assert next(tools) is expected_next
    assert not any("Context management failed" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_achat_context_management_accepts_mcp_like_iterable(monkeypatch, tmp_path, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(Agent, "_default_model", "gpt-4o-mini")
    monkeypatch.setattr(Agent, "_default_model_checked", True)
    agent = Agent(name="weather", tools=MCPToolIterable(), context=True, output="silent")
    complete = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="Done.", reasoning_content=None)
    )]))
    monkeypatch.setattr(agent, "_achat_completion_with_retry", complete)

    with caplog.at_level(logging.ERROR, logger="praisonaiagents.agent.chat_mixin"):
        assert await agent.achat("Continue", stream=False) == "Done."

    assert agent.context_manager._ledger.get_ledger().tools_schema > 0
    assert not any("Context management failed" in record.getMessage() for record in caplog.records)
