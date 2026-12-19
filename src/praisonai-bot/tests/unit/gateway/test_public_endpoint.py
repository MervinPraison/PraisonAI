"""Remote reachability seam for a loopback-bound gateway (Issue #7292)."""

import asyncio
import sys
import types

import pytest

from praisonaiagents.gateway import PublicEndpoint, PublicEndpointProviderProtocol
from praisonaiagents.gateway.config import GatewayConfig

from praisonai_bot.gateway.auth import GatewayStartupError
from praisonai_bot.gateway.public_endpoint import (
    NgrokEndpointProvider,
    open_public_endpoint,
)

STRONG = "9f1c2b7e4a6d8e0f3b5c7a9d1e2f4a6b"


class _FakeProvider:
    def __init__(self):
        self.opened = None
        self.closed = False

    async def open(self, *, host, port):
        self.opened = (host, port)
        return PublicEndpoint(url="https://example.test")

    async def close(self):
        self.closed = True


def test_fake_provider_satisfies_protocol():
    assert isinstance(_FakeProvider(), PublicEndpointProviderProtocol)
    assert isinstance(NgrokEndpointProvider(), PublicEndpointProviderProtocol)


def test_open_forwards_to_loopback_bind():
    provider = _FakeProvider()
    cfg = GatewayConfig(host="127.0.0.1", port=8080, auth_token=STRONG)
    endpoint = asyncio.run(open_public_endpoint(provider, cfg))
    assert endpoint == PublicEndpoint(url="https://example.test", expires_at=None)
    assert provider.opened == ("127.0.0.1", 8080)


@pytest.mark.parametrize("token", [None, "", "   ", "change-me"])
def test_refuses_to_publish_without_strong_token(token):
    provider = _FakeProvider()
    cfg = GatewayConfig(host="127.0.0.1", port=8080, auth_token=token)
    with pytest.raises(GatewayStartupError):
        asyncio.run(open_public_endpoint(provider, cfg))
    assert provider.opened is None


def test_ngrok_provider_open_and_close(monkeypatch):
    calls = []
    ngrok = types.SimpleNamespace(
        set_auth_token=lambda t: calls.append(("auth", t)),
        connect=lambda addr, proto: calls.append(("connect", addr, proto))
        or types.SimpleNamespace(public_url="https://abc.ngrok.test"),
        disconnect=lambda url: calls.append(("disconnect", url)),
    )
    pkg = types.ModuleType("pyngrok")
    pkg.ngrok = ngrok
    monkeypatch.setitem(sys.modules, "pyngrok", pkg)
    monkeypatch.setitem(sys.modules, "pyngrok.ngrok", ngrok)

    provider = NgrokEndpointProvider(auth_token="tok")
    endpoint = asyncio.run(provider.open(host="127.0.0.1", port=8080))
    assert endpoint.url == "https://abc.ngrok.test"
    asyncio.run(provider.close())
    asyncio.run(provider.close())  # idempotent
    assert calls == [
        ("auth", "tok"),
        ("connect", "127.0.0.1:8080", "http"),
        ("disconnect", "https://abc.ngrok.test"),
    ]


def test_ngrok_provider_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyngrok", None)
    with pytest.raises(ImportError, match="pip install pyngrok"):
        asyncio.run(NgrokEndpointProvider().open(host="127.0.0.1", port=1))
