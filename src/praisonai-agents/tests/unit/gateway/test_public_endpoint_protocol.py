"""Core contract for publishing a loopback-bound gateway (Issue #7292)."""

import dataclasses

import pytest

from praisonaiagents.gateway import PublicEndpoint, PublicEndpointProviderProtocol


def test_public_endpoint_defaults_and_frozen():
    ep = PublicEndpoint(url="https://example.test")
    assert ep.expires_at is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        ep.url = "https://other.test"


def test_protocol_is_structural():
    class Provider:
        async def open(self, *, host, port):
            return PublicEndpoint(url=f"https://{host}:{port}")

        async def close(self):
            return None

    assert isinstance(Provider(), PublicEndpointProviderProtocol)
    assert not isinstance(object(), PublicEndpointProviderProtocol)
