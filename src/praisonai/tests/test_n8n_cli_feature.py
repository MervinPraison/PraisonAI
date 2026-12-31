import json
from urllib.parse import urlsplit
from unittest.mock import patch

import pytest

from praisonai.cli.features.n8n import N8nHandler, _default_api_url


def test_default_api_url_uses_host_docker_internal_on_macos_with_docker(monkeypatch):
    monkeypatch.setenv("N8N_DOCKER", "1")
    with patch("praisonai.cli.features.n8n.platform.system", return_value="Darwin"):
        assert _default_api_url("http://localhost:5678") == "http://host.docker.internal:8005"


def test_default_api_url_keeps_loopback_on_linux_with_docker(monkeypatch):
    monkeypatch.setenv("N8N_DOCKER", "1")
    with patch("praisonai.cli.features.n8n.platform.system", return_value="Linux"):
        assert _default_api_url("http://localhost:5678") == "http://127.0.0.1:8005"


def test_per_agent_node_uses_sanitized_agent_id_in_serve_url():
    handler = N8nHandler(api_url="http://127.0.0.1:8005/")
    node = handler._create_per_agent_node(
        agent_id="Sales-Agent (2023)'",
        agent_config={},
        action="Do work",
        position=[100, 200],
        index=1,
        is_first=True,
    )

    assert node["parameters"]["url"] == "http://127.0.0.1:8005/agents/sales_agent_2023"
    assert node["parameters"]["jsonBody"] == (
        '={{ JSON.stringify({ query: $json.body?.query || $json.query || "Do work" }) }}'
    )


def test_workflow_node_targets_agents_endpoint():
    handler = N8nHandler(api_url="http://127.0.0.1:8005/")
    node = handler._create_praisonai_workflow_node(
        workflow_name="Demo",
        agent_names=["Researcher", "Writer"],
        position=[450, 300],
    )

    assert node["parameters"]["method"] == "POST"
    assert node["parameters"]["url"] == "http://127.0.0.1:8005/agents"


def test_http_request_node_targets_sanitized_serve_agent_endpoint():
    handler = N8nHandler(api_url="http://127.0.0.1:8005/")
    node = handler._create_http_request_node(
        agent_id="Sales-Agent (2023)'",
        agent_config={"name": "Sales"},
        action="Do work",
        position=[450, 300],
        index=0,
    )

    assert node["parameters"]["method"] == "POST"
    assert node["parameters"]["url"] == "http://127.0.0.1:8005/agents/sales_agent_2023"
    assert json.loads(node["parameters"]["jsonBody"]) == {"query": "Do work"}


class TestN8nExportMatchesServeRoutes:
    """Exported n8n HTTP Request nodes must hit real ``praisonai serve`` routes."""

    @pytest.fixture
    def serve_client(self, tmp_path, monkeypatch):
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient
        import praisonai
        from praisonai.cli.features.serve import ServeHandler

        yaml_file = tmp_path / "agents.yaml"
        yaml_file.write_text(
            "name: Research Flow\n"
            "framework: praisonai\n"
            "agents:\n"
            "  researcher:\n"
            "    name: Researcher\n"
            "    instructions: Research the topic\n"
            "  'Sales/Writer?':\n"
            "    name: Sales Writer\n"
            "    instructions: Draft summary\n"
            "steps:\n"
            "  - agent: researcher\n"
            "    action: Find facts\n"
            "  - agent: 'Sales/Writer?'\n"
            "    action: Write brief\n"
        )

        async def _fake_arun(**kwargs):
            topic = (kwargs.get("cli_config") or {}).get("topic", "")
            return f"served:{topic}"

        monkeypatch.setattr(praisonai, "arun", _fake_arun, raising=False)
        app = ServeHandler()._create_agents_app(
            {"host": "127.0.0.1", "port": 8000, "file": str(yaml_file), "path": "/agents"}
        )
        return TestClient(app), yaml_file

    def test_n8n_handler_exported_nodes_succeed_against_serve_app(self, serve_client):
        client, yaml_file = serve_client
        handler = N8nHandler(api_url="http://127.0.0.1:8000")
        workflow = handler.convert_yaml_to_n8n(str(yaml_file))

        http_nodes = [
            n for n in workflow["nodes"] if n["type"] == "n8n-nodes-base.httpRequest"
        ]
        assert len(http_nodes) == 2

        # Include workflow-level and direct httpRequest helper nodes as well.
        http_nodes.append(
            handler._create_praisonai_workflow_node("Research Flow", ["Researcher"], [450, 300])
        )
        http_nodes.append(
            handler._create_http_request_node(
                "Sales/Writer?", {"name": "Sales Writer"}, "Write brief", [700, 300], 1
            )
        )

        for node in http_nodes:
            params = node["parameters"]
            parsed = urlsplit(params["url"])
            assert parsed.query == "", f"Unexpected query string in {params['url']}"
            resp = client.request(
                params["method"],
                parsed.path,
                json={"query": "hello from n8n"},
            )
            assert resp.status_code == 200, (
                f"Node {node['name']!r} URL {params['url']!r} failed against serve: "
                f"{resp.status_code} {resp.text}"
            )
            assert resp.json() == {"response": "served:hello from n8n"}

    def test_yaml_to_n8n_converter_nodes_succeed_against_serve_app(self, serve_client):
        import yaml
        from praisonai.n8n import YAMLToN8nConverter

        client, yaml_file = serve_client
        yaml_dict = yaml.safe_load(yaml_file.read_text())
        workflow = YAMLToN8nConverter().convert(yaml_dict)

        http_nodes = [
            n for n in workflow["nodes"] if n["type"] == "n8n-nodes-base.httpRequest"
        ]
        assert len(http_nodes) == 2

        for node in http_nodes:
            params = node["parameters"]
            parsed = urlsplit(params["url"])
            assert parsed.port == 8000
            assert parsed.query == "", f"Unexpected query string in {params['url']}"
            assert "query:" in params["jsonBody"]
            resp = client.request(
                params["method"],
                parsed.path,
                json={"query": "hello from converter"},
            )
            assert resp.status_code == 200, (
                f"Node {node['name']!r} URL {params['url']!r} failed against serve: "
                f"{resp.status_code} {resp.text}"
            )
            assert resp.json() == {"response": "served:hello from converter"}
        # Subsequent node must read the ``response`` field returned by serve.py.
        assert "$json.response" in http_nodes[1]["parameters"]["jsonBody"]
