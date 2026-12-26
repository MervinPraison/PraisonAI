"""Crew-level YAML keys reach ``crewai.Crew`` instead of being dropped (#820)."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from praisonai.framework_adapters.crewai_adapter import CrewAIAdapter

ROLES = {"writer": {"role": "Writer", "goal": "g", "backstory": "b",
                    "tasks": {"write": {"description": "d", "expected_output": "o"}}}}
SHARED = [{"model": "gpt-4o-mini", "base_url": "https://shared", "api_key": "sk"}]


@pytest.fixture
def fake_crewai(monkeypatch):
    def record(**kwargs):
        return SimpleNamespace(**kwargs)

    crewai = ModuleType("crewai")
    crewai.Agent = crewai.Task = crewai.Crew = crewai.LLM = record
    telemetry = ModuleType("crewai.telemetry")
    telemetry.Telemetry = type("Telemetry", (), {})
    monkeypatch.setitem(sys.modules, "crewai", crewai)
    monkeypatch.setitem(sys.modules, "crewai.telemetry", telemetry)


def test_crew_settings_are_passed_on(fake_crewai):
    embedder = {"provider": "ollama", "config": {"model": "nomic-embed-text"}}
    crew = CrewAIAdapter()._build_crew(
        {"roles": ROLES, "planning": True, "planning_llm": "gpt-4o", "max_rpm": 7,
         "output_log_file": "crew.json", "embedder": embedder}, SHARED, "topic")

    assert crew.planning is True
    assert (crew.planning_llm.model, crew.planning_llm.base_url) == ("gpt-4o", "https://shared")
    assert (crew.max_rpm, crew.output_log_file, crew.embedder) == (7, "crew.json", embedder)


def test_planning_uses_the_configured_model_by_default(fake_crewai):
    crew = CrewAIAdapter()._build_crew({"roles": ROLES, "planning": True}, SHARED, "topic")
    assert crew.planning_llm.model == "gpt-4o-mini"


def test_keys_that_are_not_set_stay_with_crewai_defaults(fake_crewai):
    crew = CrewAIAdapter()._build_crew({"roles": ROLES}, SHARED, "topic")
    assert set(vars(crew)) == {"agents", "tasks", "verbose"}
