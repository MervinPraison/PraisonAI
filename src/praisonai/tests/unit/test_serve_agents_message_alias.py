"""POST /agents must accept ``message`` as an alias for ``query``.

``_query_from_body`` and ``POST /agents/{name}`` already accept either field.
``AgentQuery`` previously required ``query`` only, so FastAPI returned 422
before the handler ran when clients sent ``{"message": "..."}``.
"""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from praisonai.cli.features.serve import ServeHandler, _MAX_QUERY_CHARS  # noqa: E402


@pytest.fixture
def agents_file(tmp_path):
    path = tmp_path / "agents.yaml"
    path.write_text("framework: praisonai\nroles: {}\n")
    return str(path)


@pytest.fixture
def echo_arun(monkeypatch):
    import praisonai

    async def _echo(**kwargs):
        topic = (kwargs.get("cli_config") or {}).get("topic", "")
        return f"echo:{topic}"

    monkeypatch.setattr(praisonai, "arun", _echo, raising=False)


def _agents_app(agents_file):
    handler = ServeHandler()
    cfg = {"host": "127.0.0.1", "port": 8765, "file": agents_file, "path": "/agents"}
    return handler._create_agents_app(cfg)


def test_post_agents_accepts_message_alias(agents_file, echo_arun):
    client = TestClient(_agents_app(agents_file))
    resp = client.post("/agents", json={"message": "hello-via-message"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["response"] == "echo:hello-via-message"


def test_post_agents_accepts_query_field(agents_file, echo_arun):
    client = TestClient(_agents_app(agents_file))
    resp = client.post("/agents", json={"query": "hello-via-query"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["response"] == "echo:hello-via-query"


def test_post_agents_query_preferred_over_message(agents_file, echo_arun):
    client = TestClient(_agents_app(agents_file))
    resp = client.post(
        "/agents",
        json={"query": "from-query", "message": "from-message"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["response"] == "echo:from-query"


@pytest.mark.parametrize("query", ["canonical", ""])
@pytest.mark.parametrize("unused_message", [{"invalid": True}, "x" * (_MAX_QUERY_CHARS + 1)])
def test_post_agents_ignores_invalid_message_with_explicit_query(
    agents_file, echo_arun, query, unused_message,
):
    client = TestClient(_agents_app(agents_file))
    resp = client.post("/agents", json={"query": query, "message": unused_message})
    assert resp.status_code == 200, resp.text
    assert resp.json()["response"] == f"echo:{query}"


def test_post_agents_still_validates_selected_alias(agents_file, echo_arun):
    client = TestClient(_agents_app(agents_file))
    resp = client.post("/agents", json={"message": {"invalid": True}})
    assert resp.status_code == 422, resp.text
    assert resp.json()["detail"][0]["loc"] == ["body", "message"]


@pytest.mark.parametrize("query", [None, {"invalid": True}, "x" * (_MAX_QUERY_CHARS + 1)])
def test_post_agents_still_validates_selected_query(agents_file, echo_arun, query):
    client = TestClient(_agents_app(agents_file))
    resp = client.post("/agents", json={"query": query, "message": "valid"})
    assert resp.status_code == 422, resp.text
    assert resp.json()["detail"][0]["loc"] == ["body", "query"]


def test_post_agents_empty_query_falls_through_to_message(agents_file, echo_arun):
    client = TestClient(_agents_app(agents_file))
    resp = client.post("/agents", json={"query": "", "message": "fallback"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["response"] == "echo:fallback"


def test_post_agents_missing_both_fields_is_422(agents_file, echo_arun):
    client = TestClient(_agents_app(agents_file))
    resp = client.post("/agents", json={"agent": "ignored"})
    assert resp.status_code == 422, resp.text


def test_post_agents_oversize_message_rejected(agents_file, echo_arun):
    client = TestClient(_agents_app(agents_file))
    big = "x" * (_MAX_QUERY_CHARS + 1)
    resp = client.post("/agents", json={"message": big})
    assert resp.status_code == 422, resp.text
    types_ = {e["type"] for e in resp.json()["detail"]}
    assert "string_too_long" in types_


def test_discovery_lists_message_alias(agents_file, echo_arun):
    client = TestClient(_agents_app(agents_file))
    resp = client.get("/__praisonai__/discovery")
    assert resp.status_code == 200
    endpoints = resp.json()["endpoints"]
    main, = [endpoint for endpoint in endpoints if endpoint["name"] == "agents"]
    alias, = [endpoint for endpoint in endpoints if endpoint["name"] == "agents/{agent_name}"]
    for endpoint in (main, alias):
        assert endpoint["provider_type"] == "agents-api"
        props = endpoint["input_schema"]["properties"]
        assert props["query"]["type"] == "string"
        assert props["message"]["type"] == "string"
    assert main["input_schema"]["properties"]["agent"]["type"] == "string"


def test_post_agents_preserves_blank_query(agents_file, echo_arun):
    client = TestClient(_agents_app(agents_file))
    resp = client.post("/agents", json={"query": ""})
    assert resp.status_code == 200, resp.text
    assert resp.json()["response"] == "echo:"
