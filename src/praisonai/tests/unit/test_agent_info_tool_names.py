"""GET /api/v1/agents/{id} lists function tools by their names."""

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI
from fastapi.testclient import TestClient


def get_weather(city: str) -> str:
    """Return the weather for a city."""
    return "sunny"


def test_agent_info_lists_function_tools_by_name(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_CALL_AUTH", "disabled")
    monkeypatch.setenv("PRAISONAI_CALL_BIND_HOST", "127.0.0.1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    from praisonaiagents import Agent

    from praisonai.api import agent_invoke

    agent = Agent(name="helper", instructions="Help", tools=[get_weather])
    registry = agent_invoke.AgentRegistry()
    registry.register("helper", agent)

    app = FastAPI()
    app.include_router(agent_invoke.router)
    app.dependency_overrides[agent_invoke._registry_dependency] = lambda: registry

    response = TestClient(app).get("/api/v1/agents/helper")

    assert response.status_code == 200
    assert response.json()["tools"] == ["get_weather"]
