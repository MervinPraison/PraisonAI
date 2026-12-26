import inspect

import pytest

from praisonaiagents import Agent
from praisonai_bot.integration import host_app
from praisonai_bot.integration.host_app import configure_host
from praisonai_bot.integration.gateway_host import run_integrated_gateway

EXPECTED_DEFAULT_GATEWAY_PORT = 8765


def test_run_integrated_gateway_default_port_matches_cli():
    assert (
        inspect.signature(run_integrated_gateway).parameters["port"].default
        == EXPECTED_DEFAULT_GATEWAY_PORT
    )


def test_configure_host_accepts_agents_file_kwarg():
    assert any(
        param.kind is inspect.Parameter.VAR_KEYWORD
        for param in inspect.signature(configure_host).parameters.values()
    )


def test_the_agents_of_the_gateway_are_served(monkeypatch, tmp_path):
    """AIUIGateway.start() replaced the provider, and the page had no agents."""
    pytest.importorskip("praisonai.gateway")  # AIUIGateway needs the wrapper
    server = pytest.importorskip("praisonaiui.server")
    import uvicorn
    from praisonaiui.features._gateway_ref import set_gateway
    from starlette.testclient import TestClient

    served = {}

    async def serve(self, sockets=None):
        served["agents"] = TestClient(self.config.app).get("/agents").json()["agents"]

    monkeypatch.setattr(uvicorn.Server, "serve", serve)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("AIUI_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(host_app, "setup_bridges", lambda: None)
    host_app.reset_configuration()
    try:
        run_integrated_gateway(agents=[Agent(name="Sales", instructions="You sell."),
                                       Agent(name="Support", instructions="You help.")])
    finally:
        host_app.reset_configuration()
        server.reset_state()
        set_gateway(None)
    assert [a["agent_id"] for a in served["agents"]] == ["Sales", "Support"]
