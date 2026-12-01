import asyncio
import json
import threading
from unittest.mock import AsyncMock

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import PlanningConfig
from praisonaiagents.model_harness.scripted import ScriptedModel, ScriptedReply


@pytest.fixture
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry_point", ["arun", "astart", "outcome"])
async def test_async_run_executes_the_plan(isolated_home, entry_point):
    calls = []

    async def read_source(source: str) -> str:
        """Read the requested source."""
        calls.append(source)
        return "verified source"

    worker = ScriptedModel([
        ScriptedModel.tool_call("read_source", {"source": "report"}),
        "verified source",
        "checked result",
        "compiled report",
    ])
    planner = ScriptedModel([json.dumps({
        "name": "Report",
        "description": "Verify and report",
        "steps": [{"description": "Read the source"}, {"description": "Check the result"}],
    })])
    agent = Agent(
        instructions="Verify the report", model=worker, tools=[read_source],
        planning=True, output="silent", rules=False,
    )
    agent._get_planning_agent()._llm = planner

    if entry_point == "outcome":
        outcome = await agent.astart("Prepare the report", stream=False, return_outcome=True)
        assert outcome.reason == "completed"
        result = outcome.output
    else:
        result = await getattr(agent, entry_point)("Prepare the report", stream=False)

    assert result == "compiled report"
    assert calls == ["report"]
    assert planner.request_count == 1
    assert worker.request_count == 4
    prompts = [[m["content"] for m in r.messages if m["role"] == "user"] for r in worker.requests]
    assert "Read the source" in prompts[0]
    assert any("Step 1 result: verified source" in prompt for prompt in prompts[2])
    assert any("checked result" in prompt and "## Step 2" in prompt for prompt in prompts[3])


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_during_research", [False, True])
async def test_async_planning_runs_a_configured_research_tool(isolated_home, cancel_during_research):
    calls = []
    cancel_token = threading.Event()

    async def read_catalog() -> str:
        """Read the source catalog."""
        calls.append("catalog")
        if cancel_during_research:
            cancel_token.set()
        return "source catalog"

    planner_model = ScriptedModel([
        ScriptedModel.tool_call("read_catalog"),
        '{"steps": [{"description": "Read the catalog entry"}]}',
    ])
    worker = ScriptedModel(["finished"])
    agent = Agent(
        instructions="Verify the report", model=worker, output="silent", rules=False,
        planning=PlanningConfig(tools=[read_catalog]),
    )
    planner = agent._get_planning_agent()
    planner._agent = Agent(
        instructions="Research the plan", model=planner_model, tools=planner.tools,
        output="silent", rules=False,
    )

    result = await agent.astart("Prepare the report", return_outcome=True, cancel_token=cancel_token)
    assert calls == ["catalog"]
    if cancel_during_research:
        assert result.reason == "cancelled"
        assert planner_model.request_count == 1
        assert worker.request_count == 0
    else:
        assert result.reason == "completed"
        assert result.output == "finished"
        assert planner_model.request_count == 2
        assert worker.request_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("planning", [True, False])
async def test_empty_or_disabled_planning_runs_the_original_prompt(isolated_home, planning):
    worker = ScriptedModel(["direct result"])
    planner = ScriptedModel(['{"steps": []}'])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=planning,
        output="silent", rules=False,
    )
    if planning:
        agent._get_planning_agent()._llm = planner

    assert await agent.astart(stream=False) == "direct result"
    assert worker.request_count == 1
    assert worker.requests[0].messages[-1]["content"] == "Verify the report"
    assert planner.request_count == int(planning)


@pytest.mark.asyncio
async def test_provider_block_stops_planned_execution(isolated_home):
    worker = ScriptedModel([ScriptedReply(text="", finish_reason="content_filter")])
    planner = ScriptedModel(['{"steps": [{"description": "First"}, {"description": "Second"}]}'])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=True,
        output="silent", rules=False,
    )
    agent._get_planning_agent()._llm = planner

    outcome = await agent.astart("Prepare the report", stream=False, return_outcome=True)

    assert outcome.reason == "content_filtered"
    assert worker.request_count == 1


@pytest.mark.asyncio
async def test_async_planning_validates_input_before_the_first_model_call(isolated_home):
    class RejectInput:
        def validate_input(self, content, **kwargs):
            assert content == "blocked prompt"
            return False, "rejected input"

        def validate_output(self, content, **kwargs):
            return True, content

    worker = ScriptedModel(["direct result"])
    planner = ScriptedModel(['{"steps": []}'])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=True,
        output="silent", rules=False, guardrails=RejectInput(),
    )
    agent._get_planning_agent()._llm = planner

    assert await agent.arun("blocked prompt") == await agent.achat("blocked prompt")
    assert planner.request_count == worker.request_count == 0


@pytest.mark.asyncio
async def test_cancelled_run_does_not_start_planning(isolated_home):
    worker = ScriptedModel(["direct result"])
    planner = ScriptedModel(['{"steps": []}'])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=True,
        output="silent", rules=False,
    )
    agent._get_planning_agent()._llm = planner
    cancel_token = threading.Event()
    cancel_token.set()

    outcome = await agent.astart(return_outcome=True, cancel_token=cancel_token)

    assert outcome.reason == "cancelled"
    assert planner.request_count == worker.request_count == 0


@pytest.mark.asyncio
async def test_astart_timeout_cancels_planning_before_any_execution(isolated_home, monkeypatch):
    worker = ScriptedModel(["direct result"])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=True,
        output="silent", rules=False,
    )
    stopped = asyncio.Event()

    async def plan_forever(**kwargs):
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    planner = agent._get_planning_agent()
    create_plan = AsyncMock(side_effect=plan_forever)
    monkeypatch.setattr(planner, "create_plan", create_plan)

    outcome = await agent.astart("Prepare the report", return_outcome=True, timeout=0.1)

    assert outcome.reason == "hard_timeout"
    await asyncio.wait_for(stopped.wait(), timeout=1)
    create_plan.assert_awaited_once_with(request="Prepare the report", agents=[agent])
    assert worker.request_count == 0
