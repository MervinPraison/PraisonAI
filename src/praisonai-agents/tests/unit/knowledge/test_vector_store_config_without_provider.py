"""vector_store.config without a provider keeps the default Chroma store.

``Knowledge.config`` merged ``vector_store.config`` only after reading
``vector_store["provider"]``, so a config that just moves the Chroma folder
raised ``KeyError: 'provider'``.
"""
from praisonaiagents.knowledge.knowledge import Knowledge


def test_config_without_provider_overrides_default_chroma(tmp_path):
    k = Knowledge(config={
        "vector_store": {"config": {"path": str(tmp_path), "collection_name": "docs"}},
    })
    store = k.config["vector_store"]
    assert store["provider"] == "chroma"
    assert store["config"]["path"] == str(tmp_path)
    assert store["config"]["collection_name"] == "docs"


def test_config_with_provider_is_unchanged(tmp_path):
    k = Knowledge(config={
        "vector_store": {"provider": "chroma", "config": {"path": str(tmp_path)}},
    })
    assert k.config["vector_store"]["config"]["path"] == str(tmp_path)
