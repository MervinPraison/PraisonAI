import asyncio
import logging
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock

import pytest

from praisonaiagents import Agent, ExecutionConfig
from praisonaiagents.config import PlanningConfig
from praisonaiagents.hooks import HookEvent, HookResult, before_model
from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.model_harness.scripted import ScriptedModel


@pytest.fixture
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def native_agent(monkeypatch, isolated_home):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setitem(sys.modules, "litellm", None)
    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, model: False)
    create = AsyncMock()
    provider = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(OpenAIClient, "async_client", PropertyMock(return_value=provider))

    def make_agent(**kwargs):
        return Agent(model="gpt-4o-mini", instructions="Verify the report", output="silent",
                     rules=False, **kwargs)

    return make_agent, create


def search(query: str) -> str:
    """Search for a source."""
    return query


def completion(content, finish_reason="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=None),
        finish_reason=finish_reason,
    )], usage=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry_point", ["arun", "astart"])
async def test_native_async_planning_uses_one_permit_per_request(native_agent, entry_point):
    make_agent, create = native_agent
    create.side_effect = [
        completion('{"steps": [{"description": "Check the source"}, {"description": "Verify the result"}]}'),
        completion("checked source"),
        completion("verified result"),
        completion("compiled report"),
    ]
    acquire = AsyncMock()
    agent = make_agent(planning=True, execution=ExecutionConfig(
        rate_limiter=SimpleNamespace(acquire_async=acquire),
    ))

    assert await getattr(agent, entry_point)("Prepare the report", stream=False) == "compiled report"

    assert create.await_count == acquire.await_count == 4
    planning, first, second, final = [call.kwargs for call in create.await_args_list]
    assert all(call["model"] == "gpt-4o-mini" for call in (planning, first, second, final))
    assert not planning.get("tools")
    assert "Prepare the report" in planning["messages"][-1]["content"]
    assert first["messages"][-1]["content"] == "Check the source"
    assert second["messages"][-1]["content"] == "Verify the result"
    assert {"role": "assistant", "content": "checked source"} in second["messages"]
    assert "verified result" in final["messages"][-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason, reason", [
    ("content_filter", "content_filtered"),
    ("length", "length_truncated"),
])
async def test_provider_stop_does_not_execute_any_step(native_agent, finish_reason, reason):
    make_agent, create = native_agent
    create.return_value = completion('{"steps": [{"description": "Partial plan"}]}', finish_reason)
    agent = make_agent(planning=True, execution=ExecutionConfig(output_continuation=False))

    outcome = await agent.astart("Prepare the report", stream=False, return_outcome=True)

    assert outcome.reason == reason
    assert create.await_count == 1
    assert not agent.chat_history


@pytest.mark.asyncio
async def test_planning_uses_before_agent_prompt(native_agent):
    make_agent, create = native_agent
    async def prepare(event):
        if event.prompt == "Original request":
            return HookResult(modified_input={"prompt": "Updated request"})
        return HookResult.allow()

    create.side_effect = [completion('{"steps": [{"description": "Verify"}]}'), completion("done")]
    agent = make_agent(planning=True)
    registry = agent._hook_runner.registry
    hook_id = registry.register_function(HookEvent.BEFORE_AGENT, prepare)
    try:
        assert await agent.astart("Original request", stream=False) == "done"
    finally:
        registry.unregister(hook_id)

    planning = create.await_args_list[0].kwargs["messages"][-1]["content"]
    assert "Updated request" in planning
    assert "Original request" not in planning


@pytest.mark.asyncio
async def test_planning_uses_configured_model_middleware(native_agent):
    make_agent, create = native_agent

    @before_model
    def add_marker(request):
        request.messages[-1]["content"] += " [normalized]"
        return request

    create.side_effect = [completion('{"steps": [{"description": "Verify"}]}'), completion("done")]
    agent = make_agent(planning=True, hooks=[add_marker])

    assert await agent.astart("Prepare the report", stream=False) == "done"

    prompts = [call.kwargs["messages"][-1]["content"] for call in create.await_args_list]
    assert len(prompts) == 2
    assert all(prompt.endswith(" [normalized]") for prompt in prompts)


@pytest.mark.asyncio
async def test_astart_timeout_cancels_planning(native_agent):
    make_agent, create = native_agent
    stopped = asyncio.Event()

    async def plan_forever(**kwargs):
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    create.side_effect = plan_forever
    agent = make_agent(planning=True)

    outcome = await agent.astart("Prepare the report", return_outcome=True, timeout=0.2)

    assert outcome.reason == "hard_timeout"
    await asyncio.wait_for(stopped.wait(), timeout=2)
    assert create.await_count == 1
    assert not agent.chat_history


@pytest.mark.asyncio
@pytest.mark.parametrize("planning", [
    False,
    PlanningConfig(llm="gpt-4.1-mini"),
    PlanningConfig(llm="anthropic/claude-sonnet-4-6", tools=[search]),
], ids=["off", "planner_model", "planner_model_with_tools"])
async def test_out_of_scope_native_planning_config_uses_existing_async_path(native_agent, planning, caplog):
    """A planner model needs LiteLLM. Without it the Agent says so and answers directly."""
    make_agent, create = native_agent
    create.return_value = completion("direct result")

    with caplog.at_level(logging.WARNING):
        assert await make_agent(planning=planning).astart("Verify", stream=False) == "direct result"

    assert create.await_count == 1
    assert ("planning was skipped" in caplog.text) is bool(planning)


@pytest.mark.asyncio
async def test_planning_tools_make_a_plan_without_litellm(native_agent):
    make_agent, create = native_agent
    create.side_effect = [completion('{"steps": [{"description": "Verify"}]}'), completion("done")]

    agent = make_agent(planning=PlanningConfig(tools=[search]))
    assert await agent.astart("Prepare the report", stream=False) == "done"

    planning, step = [call.kwargs for call in create.await_args_list]
    assert [tool["function"]["name"] for tool in planning["tools"]] == ["search"]
    assert "Prepare the report" in planning["messages"][-1]["content"]
    assert step["messages"][-1]["content"] == "Verify"


@pytest.mark.asyncio
async def test_custom_model_keeps_existing_async_path(isolated_home):
    worker = ScriptedModel(["direct result"])
    agent = Agent(model=worker, instructions="Verify", planning=True, output="silent", rules=False)

    assert await agent.astart("Verify", stream=False) == "direct result"

    assert worker.request_count == 1
