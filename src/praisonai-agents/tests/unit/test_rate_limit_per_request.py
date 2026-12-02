# Copyright (c) 2026, MervinPraison
#
# SPDX-License-Identifier: MIT

"""The rate limiter is acquired once per model request, not once per turn (#6931).

A turn that calls a tool asks the model once per round. Before this fix the agent
took a single token at the top of the turn, so a three-tool turn sent four billed
requests on one token, and the LiteLLM route never received the limiter at all.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest

from praisonaiagents.agent.agent import Agent
from praisonaiagents.llm.openai_client import OpenAIClient


class _Limiter:
    """Minimal limiter: records how many requests asked for a token."""

    def __init__(self) -> None:
        self.acquires = 0

    def acquire(self) -> None:
        self.acquires += 1

    async def acquire_async(self) -> None:
        self.acquires += 1


def _response(tool_calls=None, content="done"):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if tool_calls else "stop")],
        usage=None,
    )


def _tool_call(call_id: str, name: str, arguments: str = "{}"):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _execute_tool(name, arguments):
    return "ok"


@pytest.mark.asyncio
async def test_tool_loop_acquires_one_token_per_request():
    """Four billed requests (three tool rounds + the answer) take four tokens."""
    client = OpenAIClient(api_key="test")
    limiter = _Limiter()
    client.acreate_completion = AsyncMock(
        side_effect=[
            _response(tool_calls=[_tool_call("c1", "lookup")]),
            _response(tool_calls=[_tool_call("c2", "lookup")]),
            _response(tool_calls=[_tool_call("c3", "lookup")]),
            _response(content="done"),
        ]
    )

    result = await client.achat_completion_with_tools(
        messages=[{"role": "user", "content": "hi"}],
        model="gpt-4o-mini",
        tools=[{"type": "function", "function": {"name": "lookup", "description": "", "parameters": {"type": "object", "properties": {}}}}],
        execute_tool_fn=_execute_tool,
        stream=False,
        max_iterations=5,
        rate_limiter=limiter,
    )

    assert client.acreate_completion.await_count == 4
    assert limiter.acquires == 4
    assert result is not None


@pytest.mark.asyncio
async def test_a_single_request_takes_exactly_one_token():
    client = OpenAIClient(api_key="test")
    limiter = _Limiter()
    client.acreate_completion = AsyncMock(return_value=_response())

    await client.achat_completion_with_tools(
        messages=[{"role": "user", "content": "hi"}],
        model="gpt-4o-mini",
        stream=False,
        rate_limiter=limiter,
    )

    assert limiter.acquires == 1


def test_the_limiter_never_reaches_the_api_parameters():
    """``rate_limiter`` is a loop setting; it must not be forwarded to the SDK."""
    client = OpenAIClient(api_key="test")
    limiter = _Limiter()
    captured = {}

    def _create(**params):
        captured.update(params)
        raise RuntimeError("stop before the network")

    fake_sync_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
    with patch.object(OpenAIClient, "sync_client", new_callable=PropertyMock, return_value=fake_sync_client):
        # The loop swallows provider errors and ends the generator; the request
        # parameters it built are what this test pins.
        list(
            client.chat_completion_with_tools_stream(
                messages=[{"role": "user", "content": "hi"}],
                model="gpt-4o-mini",
                rate_limiter=limiter,
            )
        )

    assert "rate_limiter" not in captured
    assert limiter.acquires == 1


def test_the_litellm_route_owns_the_limiter_on_its_llm_instance():
    """``Agent(max_rpm=...)`` hands the limiter to the built LLM (per-request there)."""
    limiter = _Limiter()
    built = {}

    class _FakeLLM:
        def __init__(self, **params):
            built.update(params)
            self.model = params.get("model", "gpt-4o-mini")

    agent = object.__new__(Agent)
    agent._llm_init_params = {"model": "gpt-4o-mini"}
    agent._rate_limiter = limiter
    agent._llm_instance = None
    agent._failover_manager = None
    agent._panel_descriptor = None
    agent._panel_llm_kwargs = None
    agent._wire_deferred_history_callback = lambda: None

    with patch("praisonaiagents.llm.llm.LLM", _FakeLLM):
        agent._ensure_llm_instance()

    assert built["rate_limiter"] is limiter


def test_the_tool_loop_receives_the_agent_limiter():
    """The dispatch kwargs carry the limiter to the OpenAI-native loop."""
    agent = object.__new__(Agent)
    agent._rate_limiter = _Limiter()
    agent._using_custom_llm = False

    kwargs = Agent._loop_usage_kwargs(agent)

    assert kwargs["rate_limiter"] is agent._rate_limiter
