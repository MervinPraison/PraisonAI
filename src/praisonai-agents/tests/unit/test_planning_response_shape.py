"""Regression coverage for planner responses that contain JSON of the wrong shape."""

import json
from unittest.mock import Mock

import pytest

from praisonaiagents.planning.planner import PlanningAgent


@pytest.fixture(autouse=True)
def isolate_planner_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("steps", [
    None,
    "write tests",
    ["write tests"],
    [{"description": None}],
    [{"description": "write tests", "dependencies": None}],
    [{"description": "write tests", "tools": "read_file"}],
])
def test_malformed_plan_uses_existing_text_fallback(steps, monkeypatch):
    response = json.dumps({"name": "Draft", "steps": steps})
    planner = PlanningAgent()
    llm = Mock()
    llm.get_response.return_value = response
    monkeypatch.setattr(planner, "_llm", llm)

    plan = planner.create_plan_sync("Write tests", agents=[])

    assert plan.name == "Implementation Plan"
    assert len(plan.steps) == 1
    assert plan.steps[0].description == response
    assert plan.steps[0].is_ready([])


def test_valid_plan_keeps_step_dependencies(monkeypatch):
    planner = PlanningAgent()
    llm = Mock()
    llm.get_response.return_value = json.dumps({
        "name": "Draft",
        "steps": [
            {"description": "Read the report", "tools": ["read_file"]},
            {"description": "Write a summary", "dependencies": ["step_0"]},
        ],
    })
    monkeypatch.setattr(planner, "_llm", llm)

    plan = planner.create_plan_sync("Summarize the report", agents=[])

    assert plan.name == "Draft"
    first, second = plan.steps
    assert first.tools == ["read_file"]
    assert not second.is_ready([])
    assert second.is_ready([first.id])
