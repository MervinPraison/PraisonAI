"""Serve agents: map known LLM provider failures to safe HTTP codes.

Opaque 500 remains the default (#6268). Upstream model and auth errors return
502 and rate limits return 503 with fixed messages — never exception text or paths.
"""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from praisonai.cli.features.serve import (  # noqa: E402
    ServeHandler,
    _classify_agents_exception,
)


@pytest.fixture
def agents_file(tmp_path):
    path = tmp_path / "agents.yaml"
    path.write_text("framework: praisonai\nroles: {}\n")
    return str(path)


def _apps(agents_file):
    handler = ServeHandler()
    cfg = {"host": "127.0.0.1", "port": 8765, "file": agents_file}
    agents_app = handler._create_agents_app({**cfg, "path": "/agents"})
    unified_app = handler._create_unified_app(cfg)
    return [(agents_app, "/agents"), (agents_app, "/agents/x"), (unified_app, "/agents")]


def _boom(monkeypatch, exc: BaseException):
    import praisonai

    async def _raise(**kwargs):
        raise exc

    monkeypatch.setattr(praisonai, "arun", _raise, raising=False)


# --- classifier (unit, no FastAPI) -------------------------------------------


class NotFoundError(Exception):
    pass


def test_classify_model_not_entitled():
    exc = NotFoundError(
        "Error code: 404 - Project `proj_x` does not have access to model `gpt-5.4`"
    )
    out = _classify_agents_exception(exc)
    assert out is not None
    assert out["status"] == 502
    assert out["code"] == "model_not_entitled"
    assert "llm:" in out["error"]
    assert "proj_x" not in out["error"]
    assert "gpt-5.4" not in out["error"]


def _normalized_provider_404(raw_message):
    import litellm
    from litellm.llms.base_llm.chat.transformation import BaseLLMException

    try:
        raise BaseLLMException(status_code=404, message=raw_message)
    except BaseLLMException:
        try:
            raise litellm.NotFoundError(
                message="Controlled provider failure",
                model="gpt-4o-mini",
                llm_provider="openai",
            )
        except litellm.NotFoundError as normalized:
            return normalized


def test_model_code_survives_normalized_provider_404():
    exc = _normalized_provider_404('{"error":{"code":"model_not_found"}}')
    out = _classify_agents_exception(exc)
    assert out is not None
    assert out["status"] == 502
    assert out["code"] == "model_not_entitled"


def test_unrelated_provider_404_remains_unclassified():
    exc = _normalized_provider_404('{"error":{"code":"resource_not_found"}}')
    assert _classify_agents_exception(exc) is None


def test_classify_auth():
    class AuthenticationError(Exception):
        pass

    out = _classify_agents_exception(AuthenticationError("Incorrect API key provided: sk-secret"))
    assert out is not None
    assert out["status"] == 502
    assert out["code"] == "auth"
    assert "sk-secret" not in out["error"]


def test_classify_rate_limit():
    class RateLimitError(Exception):
        pass

    out = _classify_agents_exception(RateLimitError("Rate limit exceeded for gpt-4o"))
    assert out is not None
    assert out["status"] == 503
    assert out["code"] == "rate_limit"


def test_classify_unknown_stays_none():
    assert _classify_agents_exception(RuntimeError("/etc/secret/path sk-leaked")) is None


# --- HTTP endpoints ----------------------------------------------------------


def test_model_not_entitled_returns_502(agents_file, monkeypatch, caplog):
    _boom(
        monkeypatch,
        NotFoundError(
            "openai.NotFoundError: Project does not have access to model `gpt-5.4` "
            "and leaked /etc/secret/path sk-leaked"
        ),
    )
    for app, route in _apps(agents_file):
        caplog.clear()
        resp = TestClient(app).post(route, json={"query": "hi"})
        assert resp.status_code == 502, route
        body = resp.json()
        assert body["code"] == "model_not_entitled"
        assert body["error_id"]
        assert "sk-leaked" not in resp.text
        assert "/etc/secret" not in resp.text
        assert "gpt-5.4" not in resp.text
        assert any(body["error_id"] in r.getMessage() for r in caplog.records), route


def test_unknown_error_still_opaque_500(agents_file, monkeypatch):
    secret = "/etc/secret/path sk-leaked"
    _boom(monkeypatch, RuntimeError(secret))
    for app, route in _apps(agents_file):
        resp = TestClient(app).post(route, json={"query": "hi"})
        assert resp.status_code == 500, route
        assert secret not in resp.text
        assert resp.json()["error"] == "Internal server error"


@pytest.mark.parametrize("status, code, expected", [
    (401, "invalid_api_key", (502, "auth")),
    (429, "rate_limit_exceeded", (503, "rate_limit")),
    (404, "model_not_found", (502, "model_not_entitled")),
])
def test_native_provider_failure_reaches_the_route(agents_file, monkeypatch, tmp_path, status, code, expected):
    import httpx
    from pathlib import Path

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    Path(agents_file).write_text(
        "framework: praisonai\n"
        "roles:\n"
        "  worker:\n"
        "    role: Worker\n"
        "    goal: Respond to requests\n"
        "    backstory: A simple worker\n"
        "    llm:\n"
        "      model: gpt-4o-mini\n"
        "      max_retries: 0\n"
    )
    send = httpx.Client.send

    def fail_completion(self, request, **kwargs):
        if request.url.host == "testserver":
            return send(self, request, **kwargs)
        assert request.url.host == "api.openai.com"
        return httpx.Response(
            status,
            request=request,
            json={"error": {"code": code, "message": "Controlled provider failure"}},
        )

    async def afail_completion(self, request, **kwargs):
        return fail_completion(self, request, **kwargs)

    monkeypatch.setattr(httpx.Client, "send", fail_completion)
    monkeypatch.setattr(httpx.AsyncClient, "send", afail_completion)

    for app, route in _apps(agents_file):
        with TestClient(app) as client:
            result = client.post(route, json={"query": "Hello"})
        assert result.status_code == expected[0], result.text
        assert result.json()["code"] == expected[1]
        assert "Controlled provider failure" not in result.text


def test_unreadable_agent_yaml_stays_an_internal_error(agents_file, monkeypatch):
    import builtins
    import errno

    app, route = _apps(agents_file)[0]
    with TestClient(app) as client:
        read = builtins.open

        def open_config(path, *args, **kwargs):
            if path == agents_file:
                raise PermissionError(errno.EACCES, "Permission denied", agents_file)
            return read(path, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", open_config)
        result = client.post(route, json={"query": "Hello"})

    assert result.status_code == 500
    assert result.json()["error"] == "Internal server error"
    assert agents_file not in result.text



def test_implicit_provider_context_does_not_relabel_a_local_error(agents_file, monkeypatch):
    class AuthenticationError(Exception):
        pass

    local = PermissionError("Permission denied on a local file")
    local.__context__ = AuthenticationError("Invalid API key")
    _boom(monkeypatch, local)
    for app, route in _apps(agents_file):
        result = TestClient(app).post(route, json={"query": "Hello"})
        assert result.status_code == 500
        assert result.json()["error"] == "Internal server error"
