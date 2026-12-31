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


def test_planning_agent_per_call_verbose_override_does_not_mutate_state():
    planner = PlanningAgent(verbose=2)
    mock_llm = MagicMock()
    mock_llm.get_response = MagicMock(return_value=PLAN_JSON)
    mock_llm.get_response_async = AsyncMock(return_value=PLAN_JSON)
    planner._llm = mock_llm

    planner.create_plan_sync("req", [], verbose=False)
    assert mock_llm.get_response.call_args.kwargs == {"verbose": False, "stream": False}
    assert planner.verbose == 2

    asyncio.run(planner.create_plan("req", [], verbose=False))
    assert mock_llm.get_response_async.call_args.kwargs == {"verbose": False, "stream": False}
    assert planner.verbose == 2

    plan = Plan(name="Original", steps=[PlanStep(description="Step")])
    planner.refine_plan_sync(plan, "feedback", verbose=False)
    assert mock_llm.get_response.call_args.kwargs == {"verbose": False, "stream": False}
    assert planner.verbose == 2

    asyncio.run(planner.refine_plan(plan, "feedback", verbose=False))
    assert mock_llm.get_response_async.call_args.kwargs == {"verbose": False, "stream": False}
    assert planner.verbose == 2

    planner.analyze_context_sync("ctx", verbose=False)
    assert mock_llm.get_response.call_args.kwargs == {"verbose": False, "stream": False}
    assert planner.verbose == 2

    asyncio.run(planner.analyze_context("ctx", verbose=False))
    assert mock_llm.get_response_async.call_args.kwargs == {"verbose": False, "stream": False}
    assert planner.verbose == 2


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


def test_agent_team_silent_run_does_not_mutate_verbose_while_running(capsys):
    worker = Agent(name="Worker", role="Worker", instructions="x", output="silent", rules=False)
    worker.chat = lambda prompt, **kwargs: "STEP_DONE"
    task = Task(description="Do thing", agent=worker)
    team = AgentTeam(agents=[worker], tasks=[task], planning=True, output="verbose")
    initial_team_verbose = team.verbose
    assert initial_team_verbose > 0

    observed = []
    mock_llm = MagicMock()

    planner = team._get_planning_agent()
    distinct_planner_verbose = initial_team_verbose + 1
    planner.verbose = distinct_planner_verbose  # distinct from team.verbose; must never be mutated or clobbered
    planner._llm = mock_llm

    def fake_get_response(prompt, **kwargs):
        observed.append({
            "call_verbose": kwargs.get("verbose"),
            "team_verbose_during": team.verbose,
            "planner_verbose_during": team._planning_agent.verbose,
        })
        return PLAN_JSON

    mock_llm.get_response = MagicMock(side_effect=fake_get_response)

    with patch.object(team, "_request_approval_sync", return_value=True):
        result = team.run()

    assert result == "STEP_DONE"
    assert observed == [{
        "call_verbose": False,
        "team_verbose_during": initial_team_verbose,
        "planner_verbose_during": distinct_planner_verbose,
    }]
    assert capsys.readouterr().out == ""
    assert team.verbose == initial_team_verbose
    assert team._planning_agent.verbose == distinct_planner_verbose


def test_agent_team_lazy_llm_not_stuck_silent_after_silent_run(monkeypatch, capsys):
    created = []

    class _FakeLLM:
        def __init__(self, *, model):
            self.model = model
            self.verbose = True
            self.calls = []
            created.append(self)

        def get_response(self, prompt, **kwargs):
            self.calls.append(kwargs.get("verbose"))
            return PLAN_JSON

    monkeypatch.setattr("praisonaiagents.llm.LLM", _FakeLLM)

    worker = Agent(name="Worker", role="Worker", instructions="x", output="silent", rules=False)
    worker.chat = lambda prompt, **kwargs: "STEP_DONE"
    task = Task(description="Do thing", agent=worker)
    team = AgentTeam(agents=[worker], tasks=[task], planning=True, output="verbose")
    initial_team_verbose = team.verbose
    assert initial_team_verbose > 0

    with patch.object(team, "_request_approval_sync", return_value=True):
        team._run_with_planning(show_progress=False)

    assert len(created) == 1
    assert created[0].calls == [False]
    assert created[0].verbose is True  # not permanently tied to transient show_progress=False
    assert team.verbose == initial_team_verbose
    assert team._planning_agent.verbose == initial_team_verbose
    assert capsys.readouterr().out == ""


def test_agent_cached_tool_planner_respects_silent_override_without_mutation(monkeypatch):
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
        sub_agent = planner._get_agent()
        assert sub_agent.verbose is True

        observed = []
        real_build = planner._build_agent

        def spy_build(verbose=None):
            helper = real_build(verbose=verbose)
            assert helper is not sub_agent

            def fake_chat(prompt, **kwargs):
                observed.append({
                    "helper_verbose": helper.verbose,
                    "cached_sub_agent_verbose_during": sub_agent.verbose,
                    "planner_verbose_during": planner.verbose,
                })
                return PLAN_JSON

            helper.chat = fake_chat
            return helper

        monkeypatch.setattr(planner, "_build_agent", spy_build)
        reply = agent._ask_planner_agent(planner, {"prompt": "plan this", "verbose": False})
        assert reply == PLAN_JSON
        assert observed == [{
            "helper_verbose": False,
            "cached_sub_agent_verbose_during": True,
            "planner_verbose_during": 1,
        }]
        assert sub_agent.verbose is True
        assert planner._agent is sub_agent
    finally:
        agent.close()
