"""Serve agents: map known LLM provider failures to safe HTTP codes.

Opaque 500 remains the default (#6268). Model entitlement / auth / rate-limit
get fixed status codes and fixed messages — never exception text or paths.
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


def test_classify_model_not_entitled():
    exc = RuntimeError(
        "Error code: 404 - Project `proj_x` does not have access to model `gpt-5.4`"
    )
    out = _classify_agents_exception(exc)
    assert out is not None
    assert out["status"] == 422
    assert out["code"] == "model_not_entitled"
    assert "llm:" in out["error"]
    assert "proj_x" not in out["error"]
    assert "gpt-5.4" not in out["error"]


def test_classify_auth():
    class AuthenticationError(Exception):
        pass

    out = _classify_agents_exception(AuthenticationError("Incorrect API key provided: sk-secret"))
    assert out is not None
    assert out["status"] == 401
    assert out["code"] == "auth"
    assert "sk-secret" not in out["error"]


def test_classify_rate_limit():
    class RateLimitError(Exception):
        pass

    out = _classify_agents_exception(RateLimitError("Rate limit exceeded for gpt-4o"))
    assert out is not None
    assert out["status"] == 429
    assert out["code"] == "rate_limit"


def test_classify_unknown_stays_none():
    assert _classify_agents_exception(RuntimeError("/etc/secret/path sk-leaked")) is None


# --- HTTP endpoints ----------------------------------------------------------


def test_model_not_entitled_returns_422(agents_file, monkeypatch, caplog):
    _boom(
        monkeypatch,
        RuntimeError(
            "openai.NotFoundError: Project does not have access to model `gpt-5.4` "
            "and leaked /etc/secret/path sk-leaked"
        ),
    )
    for app, route in _apps(agents_file):
        caplog.clear()
        resp = TestClient(app).post(route, json={"query": "hi"})
        assert resp.status_code == 422, route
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
