import inspect

import pytest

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


@pytest.mark.parametrize(
    "names, expected_ids",
    [
        (["Sales", "Support"], ["Sales", "Support"]),
        ([None, None, "agent-2"], ["agent", "agent-3", "agent-2"]),
    ],
)
def test_the_agents_of_the_gateway_are_served(monkeypatch, tmp_path, names, expected_ids):
    """AIUIGateway.start() replaced the provider, and the page had no agents."""
    pytest.importorskip("praisonai.gateway")  # AIUIGateway needs the wrapper
    server = pytest.importorskip("praisonaiui.server")
    yaml = pytest.importorskip("yaml")
    cli = pytest.importorskip("praisonai_code.cli.commands.serve")
    import uvicorn
    from praisonaiui.features._gateway_ref import set_gateway
    from starlette.testclient import TestClient

    agents_file = tmp_path / "agents.yaml"
    entries = [
        {"instructions": f"Instructions for agent {index}", **({"name": name} if name else {})}
        for index, name in enumerate(names)
    ]
    agents_file.write_text(yaml.safe_dump({"agents": entries}), encoding="utf-8")
    agents = cli._load_gateway_agents(str(agents_file), cli.get_output_controller())
    served = {}

    async def serve(self, sockets=None):
        served["agents"] = TestClient(self.config.app).get("/agents").json()["agents"]
        provider = server.get_provider()
        served["targets"] = [
            provider._find_existing_agent(entry["agent_id"])
            for entry in served["agents"]
        ]

    monkeypatch.setattr(uvicorn.Server, "serve", serve)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("AIUI_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(host_app, "setup_bridges", lambda: None)
    host_app.reset_configuration()
    try:
        run_integrated_gateway(agents=agents)
    finally:
        host_app.reset_configuration()
        server.reset_state()
        set_gateway(None)
    assert [a["agent_id"] for a in served["agents"]] == expected_ids
    assert all(actual is expected for actual, expected in zip(served["targets"], agents))
