"""OIDC discovery must reject metadata for a different issuer."""

import asyncio

import httpx
import pytest

from praisonai_mcp.mcp_server.auth.oidc import OIDCDiscovery


def _serve_metadata(monkeypatch, issuer):
    real_client = httpx.AsyncClient

    def respond(request):
        assert str(request.url) == "https://auth.example/.well-known/openid-configuration"
        return httpx.Response(200, json={
            "issuer": issuer,
            "authorization_endpoint": f"{issuer.rstrip('/')}/authorize",
            "token_endpoint": f"{issuer.rstrip('/')}/token",
        })

    monkeypatch.setattr(httpx, "AsyncClient", lambda: real_client(transport=httpx.MockTransport(respond)))


def test_discovery_rejects_mismatched_issuer(monkeypatch):
    _serve_metadata(monkeypatch, "https://other.example")
    discovery = OIDCDiscovery()

    with pytest.raises(ValueError, match="Issuer mismatch"):
        asyncio.run(discovery.discover("https://auth.example"))

    assert discovery.get_cached("https://auth.example") is None


@pytest.mark.parametrize("requested", ["https://auth.example", "https://auth.example/"])
def test_discovery_accepts_matching_issuer(monkeypatch, requested):
    _serve_metadata(monkeypatch, "https://auth.example")

    config = asyncio.run(OIDCDiscovery().discover(requested))

    assert config.issuer == "https://auth.example"
    assert config.authorization_endpoint == "https://auth.example/authorize"


def test_discovery_accepts_document_issuer_with_trailing_slash(monkeypatch):
    _serve_metadata(monkeypatch, "https://auth.example/")

    config = asyncio.run(OIDCDiscovery().discover("https://auth.example"))

    assert config.issuer == "https://auth.example/"
    assert config.authorization_endpoint == "https://auth.example/authorize"
