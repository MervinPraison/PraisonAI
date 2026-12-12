"""Verify how WeaviateKnowledgeStore reads its URL, without contacting a server."""

import sys
from unittest.mock import MagicMock

import pytest

from praisonai.persistence.knowledge.weaviate import WeaviateKnowledgeStore


@pytest.fixture
def weaviate_module(monkeypatch):
    module = MagicMock()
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
        ("weaviate.example:9090", "weaviate.example", 9090, False),
        ("http://weaviate.example", "weaviate.example", 8080, False),
        ("http://[::1]:9090", "::1", 9090, False),
    ],
)
def test_url_host_port_and_scheme_reach_the_client(weaviate_module, url, host, port, secure):
    WeaviateKnowledgeStore(url=url)

    options = weaviate_module.connect_to_custom.call_args.kwargs
    assert options["http_host"] == host
    assert options["http_port"] == port
    assert options["http_secure"] is secure
