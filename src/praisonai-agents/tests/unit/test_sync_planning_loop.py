"""Sync planning (``Agent(planning=True).run/start``) matches the async loop:
a failed or blocked step stops the plan, and ``run()`` omits the plan panels."""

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
    outcome = agent.run("do it", return_outcome=True)
    assert outcome.reason == "failed"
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


def test_run_does_not_render_plan_with_real_step_turns(monkeypatch, capsys):
    from praisonaiagents.model_harness import ScriptedModel

    def render_plan(_plan):
        pytest.fail("run() rendered an unused plan")

    monkeypatch.setattr(Plan, "to_markdown", render_plan)
    model = ScriptedModel(["one", "two", "three", "summary"])
    agent = Agent(instructions="Complete each step", model=model, planning=True, output="silent", rules=False)
    monkeypatch.setattr(agent, "_get_planning_agent", lambda: _FakePlanner())

    assert agent.run("do it") == "summary"
    assert model.request_count == 4
    assert capsys.readouterr().out == ""


def test_start_keeps_legacy_planning_panels(monkeypatch, capsys):
    from praisonaiagents.model_harness import ScriptedModel

    model = ScriptedModel(["one", "two", "three", "summary"])
    agent = Agent(instructions="Complete each step", model=model, planning=True, rules=False)
    monkeypatch.setattr(agent, "_get_planning_agent", lambda: _FakePlanner())

    assert agent.start("do it", stream=False) == "summary"
    assert "Generated Plan" in capsys.readouterr().out


def test_failed_direct_fallback_reports_failure(monkeypatch):
    agent = _agent(lambda _prompt, **_kwargs: None)
    monkeypatch.setattr(_FakePlanner, "create_plan_sync", lambda *_args, **_kwargs: None)

    assert agent.run("do it", return_outcome=True).reason == "failed"


def test_run_preserves_provider_content_filter(monkeypatch):
    from praisonaiagents.model_harness import ScriptedModel

    model = ScriptedModel([{"finish_reason": "content_filter"}])
    agent = Agent(instructions="Complete each step", model=model, planning=True, rules=False)
    monkeypatch.setattr(agent, "_get_planning_agent", lambda: _FakePlanner())

    assert agent.run("do it", return_outcome=True).reason == "content_filtered"
    assert model.request_count == 1
