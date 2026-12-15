"""Verify how WeaviateKnowledgeStore reads its URL, without contacting a server."""

import sys
from unittest.mock import MagicMock

import pytest

from praisonai.persistence.knowledge.weaviate import WeaviateKnowledgeStore


@pytest.fixture
def weaviate_module(monkeypatch):
    module = MagicMock()

    def connect_to_custom(
        *, http_host, http_port, http_secure, grpc_host, grpc_port, grpc_secure,
        headers=None, auth_credentials=None,
    ):
        return MagicMock()

    module.connect_to_custom.side_effect = connect_to_custom
    monkeypatch.delenv("WEAVIATE_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "weaviate", module)
    return module


@pytest.mark.parametrize(
    ("url", "host", "port", "secure"),
    [
        ("http://localhost:8080", "localhost", 8080, False),
        ("http://weaviate.example:9090", "weaviate.example", 9090, False),
        ("http://weaviate.example:9090/", "weaviate.example", 9090, False),
        ("http://weaviate.example:9090/v1", "weaviate.example", 9090, False),
        ("https://weaviate.example:8443/", "weaviate.example", 8443, True),
        ("HTTPS://weaviate.example/", "weaviate.example", 8080, True),
        ("https://demo.example.weaviate.cloud:8443/", "demo.example.weaviate.cloud", 8443, True),
        ("weaviate.example:9090", "weaviate.example", 9090, False),
        ("http://weaviate.example", "weaviate.example", 8080, False),
        ("http://[::1]:9090", "[::1]", 9090, False),
    ],
)
def test_url_host_port_and_scheme_reach_the_client(weaviate_module, url, host, port, secure):
    headers = {"X-Test-Header": "fixture"}
    WeaviateKnowledgeStore(url=url, api_key="fixture-key", additional_headers=headers)

    options = weaviate_module.connect_to_custom.call_args.kwargs
    assert options["http_host"] == host
    assert options["http_port"] == port
    assert options["http_secure"] is secure
    assert options["grpc_host"] == host
    assert options["grpc_port"] == 50051
    assert options["grpc_secure"] is secure
    assert options["headers"] == headers
    assert options["auth_credentials"] is weaviate_module.auth.AuthApiKey.return_value


def test_cloud_uses_client_cluster_connection(weaviate_module):
    WeaviateKnowledgeStore(url="https://demo.example.weaviate.cloud/")

    weaviate_module.connect_to_weaviate_cloud.assert_called_once_with(
        cluster_url="demo.example.weaviate.cloud",
        auth_credentials=None,
        headers=None,
    )


def test_zero_port_is_rejected(weaviate_module):
    with pytest.raises(ValueError, match="port must be greater than zero"):
        WeaviateKnowledgeStore(url="http://localhost:0")

    weaviate_module.connect_to_custom.assert_not_called()


@pytest.mark.parametrize(
    ("url", "options", "expected_url", "expected_grpc_target"),
    [
        ("https://weaviate.example:443/v1", {}, "https://weaviate.example:443", "weaviate.example:50051"),
        ("http://[::1]:9090", {"grpc_port": 50551}, "http://[::1]:9090", "[::1]:50551"),
    ],
)
def test_installed_client_accepts_connection_arguments(
    monkeypatch, url, options, expected_url, expected_grpc_target,
):
    weaviate = pytest.importorskip("weaviate")
    import httpx

    monkeypatch.setattr(weaviate.WeaviateClient, "connect", lambda self: None)
    store = WeaviateKnowledgeStore(
        url=url,
        api_key="fixture-key",
        additional_headers={"X-Test-Header": "fixture"},
        **options,
    )

    assert isinstance(store._client, weaviate.WeaviateClient)
    connection = store._client._connection._connection_params
    assert httpx.URL(connection._http_url) == httpx.URL(expected_url)
    assert connection._grpc_target == expected_grpc_target
