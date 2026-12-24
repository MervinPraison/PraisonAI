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


ENTRA = "https://login.microsoftonline.com"
TEMPLATE = ENTRA + "/{tenantid}/v2.0"
PERSONAL = ENTRA + "/9188040d-6c67-4c5b-b112-36a304b66dad/v2.0"
TENANT = ENTRA + "/72f988bf-86f1-41af-91ab-2d7cd011db47/v2.0"


def _discover(monkeypatch, requested, published):
    real_client = httpx.AsyncClient

    def respond(request):
        assert str(request.url) == f"{requested.rstrip('/')}/.well-known/openid-configuration"
        return httpx.Response(200, json={
            "issuer": published,
            "authorization_endpoint": "https://idp.example/authorize",
            "token_endpoint": "https://idp.example/token",
        })

    monkeypatch.setattr(httpx, "AsyncClient", lambda: real_client(transport=httpx.MockTransport(respond)))
    return asyncio.run(OIDCDiscovery().discover(requested))


@pytest.mark.parametrize("requested, published", [
    (f"{ENTRA}/common/v2.0", TEMPLATE),
    (f"{ENTRA}/common/v2.0/", TEMPLATE),
    (f"{ENTRA}/organizations/v2.0", TEMPLATE),
    (f"{ENTRA}/consumers/v2.0", PERSONAL),
    (TENANT, TENANT),
])
def test_discovery_accepts_entra_issuers_unchanged(monkeypatch, requested, published):
    # The placeholder stays literal, so an exact `iss` comparison fails closed.
    assert _discover(monkeypatch, requested, published).issuer == published


@pytest.mark.parametrize("requested, published", [
    # A template is accepted only from the known shared endpoints.
    (TENANT, TEMPLATE),
    (f"{ENTRA}/consumers/v2.0", TEMPLATE),
    ("https://auth.example/common/v2.0", "https://auth.example/{tenantid}/v2.0"),
    ("https://auth.example/common/v2.0", TEMPLATE),
    ("https://login.microsoftonline.com.evil.example/common/v2.0", TEMPLATE),
    ("http://login.microsoftonline.com/common/v2.0", TEMPLATE),
    # The shared endpoints accept only their own documented issuer.
    (f"{ENTRA}/common/v2.0", "https://evil.example/{tenantid}/v2.0"),
    (f"{ENTRA}/common/v2.0", TENANT),
    (f"{ENTRA}/common/v2.0", f"{ENTRA}/common/v2.0"),
    (f"{ENTRA}/common/v2.0", None),
])
def test_discovery_rejects_other_templated_or_foreign_issuers(monkeypatch, requested, published):
    with pytest.raises(ValueError, match="Issuer mismatch"):
        _discover(monkeypatch, requested, published)
