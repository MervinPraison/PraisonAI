"""G-19, block 3: Agent(planning=...) resolution as a pure function.
Expected values were recorded on main before the move."""

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.agent_init import resolve_agent_planning
from praisonaiagents.config.feature_configs import PlanningConfig
from praisonaiagents.model_harness.scripted import ScriptedModel

ATTRS = ("planning", "planning_tools", "planning_reasoning", "plan_mode")
EXPECTED = [
    (None, (False, None, False, False)),
    (False, (False, None, False, False)),
    (True, (True, None, False, False)),
    (PlanningConfig(reasoning=True, read_only=True), (True, None, True, True)),
    ("reasoning", (True, None, True, False)),
    ("read_only", (True, None, False, True)),
    ("auto", (True, None, False, False)),
    ({"reasoning": True}, (True, None, True, False)),
]
IDS = [repr(v)[:30] for v, _ in EXPECTED]


@pytest.mark.parametrize("value,expected", EXPECTED, ids=IDS)
def test_agent_still_resolves_the_same(value, expected, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    agent = Agent(name="a", instructions="hi", planning=value)
    assert tuple(getattr(agent, a) for a in ATTRS) == expected


def test_unknown_string_still_raises():
    with pytest.raises(ValueError, match="Invalid planning value"):
        resolve_agent_planning("gpt-4o")


def test_none_sets_only_planning_false():
    assert resolve_agent_planning(None) == (None, {"planning": False})
    assert resolve_agent_planning(True)[1]["planning"] is True


@pytest.mark.parametrize("planning_model", [None, "gpt-4.1-mini"])
def test_planner_uses_the_configured_model_without_changing_the_worker(
    planning_model, monkeypatch, tmp_path,
):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    worker = ScriptedModel(["Checked report"], model="gpt-4o-mini")
    planner = ScriptedModel(['{"steps": [{"description": "Check the source"}]}'])
    planner_models = []

    def create_planner_model(*, model):
        planner_models.append(model)
        return planner

    monkeypatch.setattr("praisonaiagents.llm.LLM", create_planner_model)
    agent = Agent(
        instructions="Prepare a report", model=worker, output="silent",
        planning=PlanningConfig(llm=planning_model), rules=False,
    )

    assert agent.run("Prepare the report") == "Checked report"
    assert planner_models == [planning_model or "gpt-4o-mini"]
    assert planner.request_count == 1
    assert worker.requests[0].model == "gpt-4o-mini"
    assert worker.requests[0].messages[-1]["content"] == "Check the source"
