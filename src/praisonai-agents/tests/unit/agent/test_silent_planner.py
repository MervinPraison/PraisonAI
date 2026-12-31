"""Unit tests ensuring silent planners produce no stdout across PlanningAgent, Agent, and AgentTeam."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.config import PlanningConfig
from praisonaiagents.llm.llm import LLM
from praisonaiagents.planning import Plan, PlanStep, PlanningAgent


@pytest.fixture(autouse=True)
def isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)


PLAN_JSON = json.dumps({
    "name": "Silent Plan",
    "description": "Plan created without stdout",
    "steps": [{"description": "Do step 1", "agent": "Worker"}],
})


@pytest.mark.parametrize("verbose", [0, False])
def test_planning_agent_silent_passes_verbose_false_and_stream_false(verbose):
    planner = PlanningAgent(verbose=verbose)
    mock_llm = MagicMock()
    mock_llm.get_response = MagicMock(return_value=PLAN_JSON)
    mock_llm.get_response_async = AsyncMock(return_value=PLAN_JSON)
    planner._llm = mock_llm

    planner.create_plan_sync("req", [])
    assert mock_llm.get_response.call_args.kwargs == {"verbose": False, "stream": False}

    asyncio.run(planner.create_plan("req", []))
    assert mock_llm.get_response_async.call_args.kwargs == {"verbose": False, "stream": False}

    plan = Plan(name="Original", steps=[PlanStep(description="Step")])
    planner.refine_plan_sync(plan, "feedback")
    assert mock_llm.get_response.call_args.kwargs == {"verbose": False, "stream": False}

    asyncio.run(planner.refine_plan(plan, "feedback"))
    assert mock_llm.get_response_async.call_args.kwargs == {"verbose": False, "stream": False}

    planner.analyze_context_sync("ctx")
    assert mock_llm.get_response.call_args.kwargs == {"verbose": False, "stream": False}

    asyncio.run(planner.analyze_context("ctx"))
    assert mock_llm.get_response_async.call_args.kwargs == {"verbose": False, "stream": False}


def test_planning_agent_verbose_passes_verbose_true():
    planner = PlanningAgent(verbose=1)
    mock_llm = MagicMock()
    mock_llm.get_response = MagicMock(return_value=PLAN_JSON)
    planner._llm = mock_llm

    planner.create_plan_sync("req", [])
    assert mock_llm.get_response.call_args.kwargs == {"verbose": True, "stream": False}


def test_planning_agent_silent_with_real_llm_prints_nothing(capsys):
    llm = LLM(model="groq/llama-3.1-8b-instant")

    def fake_completion(**kwargs):
        assert kwargs.get("stream") is False
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=PLAN_JSON, tool_calls=None), finish_reason="stop")],
            usage=None,
        )

    async def fake_acompletion(**kwargs):
        assert kwargs.get("stream") is False
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=PLAN_JSON, tool_calls=None), finish_reason="stop")],
            usage=None,
        )

    planner = PlanningAgent(verbose=0)
    planner._llm = llm

    with patch("litellm.completion", side_effect=fake_completion):
        plan = planner.create_plan_sync("make a plan", [])
        assert plan.name == "Silent Plan"
        planner.refine_plan_sync(plan, "tighten")
        planner.analyze_context_sync("context")

    with patch("litellm.acompletion", side_effect=fake_acompletion):
        plan_async = asyncio.run(planner.create_plan("make a plan", []))
        assert plan_async.name == "Silent Plan"
        asyncio.run(planner.refine_plan(plan_async, "tighten"))
        asyncio.run(planner.analyze_context("context"))

    assert capsys.readouterr().out == ""


def test_planning_agent_lazy_llm_inherits_silence(monkeypatch):
    created = []

    class _FakeLLM:
        def __init__(self, *, model):
            self.model = model
            self.verbose = True
            created.append(self)

    monkeypatch.setattr("praisonaiagents.llm.LLM", _FakeLLM)
    planner = PlanningAgent(llm="gpt-4o-mini", verbose=0)
    llm = planner._get_llm()
    assert llm is created[0]
    assert llm.verbose is False


def test_agent_team_silent_planning_prints_nothing(capsys):
    worker = Agent(name="Worker", role="Worker", instructions="x", output="silent", rules=False)
    worker.chat = lambda prompt, **kwargs: "STEP_DONE"
    task = Task(description="Do thing", agent=worker)
    team = AgentTeam(agents=[worker], tasks=[task], planning=True, output="silent")

    plan = Plan(name="Team Plan", steps=[PlanStep(description="Execute step", agent="Worker")])
    with patch.object(team, "_create_plan_sync", return_value=plan), \
         patch.object(team, "_request_approval_sync", return_value=True):
        result = team.run()

    assert result == "STEP_DONE"
    assert capsys.readouterr().out == ""


def test_agent_team_verbose_run_silences_planning_and_restores_verbose(capsys):
    worker = Agent(name="Worker", role="Worker", instructions="x", output="silent", rules=False)
    worker.chat = lambda prompt, **kwargs: "STEP_DONE"
    task = Task(description="Do thing", agent=worker)
    team = AgentTeam(agents=[worker], tasks=[task], planning=True, output="verbose")
    assert team.verbose

    observed_verbose = []
    mock_llm = MagicMock()

    def fake_get_response(prompt, **kwargs):
        observed_verbose.append(kwargs.get("verbose"))
        return PLAN_JSON

    mock_llm.get_response = MagicMock(side_effect=fake_get_response)
    planner = team._get_planning_agent()
    planner._llm = mock_llm

    with patch.object(team, "_request_approval_sync", return_value=True):
        result = team.run()

    assert result == "STEP_DONE"
    assert observed_verbose == [False]
    assert capsys.readouterr().out == ""
    assert team.verbose  # restored after silent run


def test_agent_cached_tool_planner_respects_silent_override():
    def search(query: str) -> str:
        """Search."""
        return query

    agent = Agent(
        instructions="x",
        planning=PlanningConfig(tools=[search]),
        output="verbose",
        rules=False,
    )
    try:
        planner = agent._get_planning_agent()
        observed = []

        sub_agent = planner._get_agent()
        assert sub_agent.verbose is True

        def fake_chat(prompt, **kwargs):
            observed.append(sub_agent.verbose)
            return PLAN_JSON

        sub_agent.chat = fake_chat
        agent._ask_planner_agent(planner, {"prompt": "plan this", "verbose": False})
        assert observed == [False]
        assert sub_agent.verbose is True  # restored
    finally:
        agent.close()
