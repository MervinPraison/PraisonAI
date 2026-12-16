"""Sync planning (``Agent(planning=True).run/start``) matches the async loop:
a failed or blocked step stops the plan, and ``run()`` writes nothing to stdout."""

import pytest

from praisonaiagents import Agent
from praisonaiagents.planning.plan import Plan, PlanStep


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)


class _FakePlanner:
    def create_plan_sync(self, request, agents):
        return Plan(name="n", steps=[PlanStep(description=f"step {i}") for i in (1, 2, 3)])


def _agent(chat):
    agent = Agent(name="planner", instructions="x", planning=True)
    agent._get_planning_agent = lambda: _FakePlanner()
    agent.chat = chat
    return agent


def test_run_completes_plan_silently(capsys):
    prompts = []

    def chat(prompt, **kwargs):
        prompts.append(prompt)
        return f"RESULT{len(prompts)}"

    agent = _agent(chat)
    assert agent.run("do it") == "RESULT4"
    assert len(prompts) == 4  # three steps + compile
    assert agent.last_stop_reason == "completed"
    assert capsys.readouterr().out == ""


def test_failed_step_stops_the_plan(capsys):
    prompts = []

    def chat(prompt, **kwargs):
        prompts.append(prompt)
        return None if len(prompts) == 2 else f"RESULT{len(prompts)}"

    agent = _agent(chat)
    assert agent.run("do it") is None
    assert len(prompts) == 2  # no step 3, no compile turn with a literal "None"
    assert agent.last_stop_reason == "planning_failed"
    assert capsys.readouterr().out == ""


def test_blocked_step_stops_the_plan():
    prompts = []
    holder = {}

    def chat(prompt, **kwargs):
        prompts.append(prompt)
        if len(prompts) == 1:
            holder["agent"]._mark_planned_turn_blocked()
            return "blocked text"
        return "ok"

    agent = _agent(chat)
    holder["agent"] = agent
    assert agent.run("do it") == "blocked text"
    assert len(prompts) == 1
    assert agent.last_stop_reason == "planning_failed"
