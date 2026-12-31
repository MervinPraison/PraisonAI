"""Unit tests for VectorStoreRegistry configuration-aware caching (KNOW-19)."""

from dataclasses import dataclass
from pathlib import Path

import pytest

from praisonaiagents.knowledge.vector_store import (
    InMemoryVectorStore,
    VectorStoreRegistry,
    get_vector_store_registry,
)


@pytest.fixture
def isolated_registry():
    """Provide the global VectorStoreRegistry with clean state restored after test."""
    registry = get_vector_store_registry()
    saved_stores = dict(registry._stores)
    saved_initialized = dict(registry._initialized_stores)
    registry.clear()
    registry.register("memory", InMemoryVectorStore)
    try:
        yield registry
    finally:
        registry.clear()
        registry._stores.update(saved_stores)
        registry._initialized_stores.update(saved_initialized)


def test_different_configs_return_distinct_stores(isolated_registry):
    """Requesting the same name/namespace with different configs must return distinct stores."""
    store_a = isolated_registry.get("memory", config={"path": "/tmp/a"}, namespace="docs")
    store_b = isolated_registry.get("memory", config={"path": "/tmp/b"}, namespace="docs")

    assert store_a is not None
    assert store_b is not None
    assert store_a is not store_b
    assert store_a.config == {"path": "/tmp/a"}
    assert store_b.config == {"path": "/tmp/b"}

    store_a.add(texts=["only in a"], embeddings=[[1.0, 0.0]])
    assert store_a.count() == 1
    assert store_b.count() == 0


def test_default_and_configured_stores_are_distinct(isolated_registry):
    """A configured store must not collide with the unconfigured default store."""
    default_store = isolated_registry.get("memory", namespace="docs")
    configured_store = isolated_registry.get(
        "memory", config={"path": "/tmp/custom"}, namespace="docs"
    )

    assert default_store is not configured_store
    assert default_store.config == {}
    assert configured_store.config == {"path": "/tmp/custom"}


def test_identical_config_with_reordered_dict_keys_reuses_cached_store(isolated_registry):
    """Semantically equal configs with differently ordered keys reuse the cached instance."""
    calls = []

    def counting_factory(config=None, namespace=None):
        calls.append((config, namespace))
        return InMemoryVectorStore(config=config, namespace=namespace)

    isolated_registry.register("counted", counting_factory)

    cfg_1 = {"path": "/tmp/a", "options": {"metric": "cosine", "ef": 64}}
    cfg_2 = {"options": {"ef": 64, "metric": "cosine"}, "path": "/tmp/a"}

    s1 = isolated_registry.get("counted", config=cfg_1, namespace="docs")
    s2 = isolated_registry.get("counted", config=cfg_2, namespace="docs")

    assert s1 is s2
    assert len(calls) == 1


def test_empty_and_none_config_share_default_cached_store(isolated_registry):
    """Omitting config, passing None, and passing {} reuse the same default store."""
    calls = []

    def counting_factory(config=None, namespace=None):
        calls.append((config, namespace))
        return InMemoryVectorStore(config=config, namespace=namespace)

    isolated_registry.register("counted", counting_factory)

    s1 = isolated_registry.get("counted")
    s2 = isolated_registry.get("counted", config=None)
    s3 = isolated_registry.get("counted", config={})
    s4 = isolated_registry.get("counted", config={}, namespace="default")

    assert s1 is s2 is s3 is s4
    assert len(calls) == 1


def test_nested_unhashable_and_typed_configs(isolated_registry):
    """Nested lists, sets, dataclasses, mixed keys, Paths, and type distinctions work cleanly."""

    @dataclass
    class StoreOpts:
        tags: list
        threshold: float

    cfg_set_1 = {
        "tags": {"alpha", "beta"},
        "path": Path("/tmp/store"),
        "nested": [1, {"k": "v"}],
        "opts": StoreOpts(tags=["a", "b"], threshold=0.5),
        "mixed": {1: "int", "1": "str"},
        "nan": float("nan"),
    }
    cfg_set_2 = {
        "nan": float("nan"),
        "mixed": {"1": "str", 1: "int"},
        "opts": StoreOpts(tags=["a", "b"], threshold=0.5),
        "nested": [1, {"k": "v"}],
        "path": Path("/tmp/store"),
        "tags": {"beta", "alpha"},
    }
    s1 = isolated_registry.get("memory", config=cfg_set_1)
    s2 = isolated_registry.get("memory", config=cfg_set_2)
    assert s1 is s2

    # Different list order or different primitive types must not collide
    s_list_a = isolated_registry.get("memory", config={"order": [1, 2]})
    s_list_b = isolated_registry.get("memory", config={"order": [2, 1]})
    assert s_list_a is not s_list_b

    s_int = isolated_registry.get("memory", config={"flag": 1})
    s_bool = isolated_registry.get("memory", config={"flag": True})
    s_str = isolated_registry.get("memory", config={"flag": "1"})
    assert len({id(s_int), id(s_bool), id(s_str)}) == 3


def test_unhashable_custom_object_and_cyclic_config_do_not_crash(isolated_registry):
    """Unhashable custom objects and cyclic dicts are handled safely without TypeError/RecursionError."""

    class UnhashableClient:
        __hash__ = None

        def __init__(self, label):
            self.label = label

    client_a = UnhashableClient("a")
    client_b = UnhashableClient("b")

    s_a1 = isolated_registry.get("memory", config={"client": client_a})
    s_a2 = isolated_registry.get("memory", config={"client": client_a})
    s_b = isolated_registry.get("memory", config={"client": client_b})
    assert s_a1 is s_a2
    assert s_a1 is not s_b

    cyclic = {"name": "loop"}
    cyclic["self"] = cyclic
    s_cyc1 = isolated_registry.get("memory", config=cyclic)
    s_cyc2 = isolated_registry.get("memory", config=cyclic)
    assert s_cyc1 is not None
    assert s_cyc1 is s_cyc2


def test_mutating_config_after_get_returns_store_for_new_config(isolated_registry):
    """Mutating a config dict after get() produces a distinct store on the next lookup."""
    cfg = {"path": "/tmp/first"}
    s1 = isolated_registry.get("memory", config=cfg)

    cfg["path"] = "/tmp/second"
    s2 = isolated_registry.get("memory", config=cfg)

    assert s1 is not s2


def test_namespaces_remain_isolated_for_same_config(isolated_registry):
    """Different namespaces with the same config still return distinct stores."""
    cfg = {"path": "/tmp/shared"}
    s1 = isolated_registry.get("memory", config=cfg, namespace="tenant_a")
    s2 = isolated_registry.get("memory", config=cfg, namespace="tenant_b")

    assert s1 is not s2


def test_clear_and_reregister_behavior(isolated_registry):
    """clear() empties registry; re-registering a different factory invalidates cached stores."""
    s1 = isolated_registry.get("memory", config={"path": "/tmp/a"})
    assert "memory" in isolated_registry.list_stores()

    # Re-registering the exact same factory keeps cached instances
    isolated_registry.register("memory", InMemoryVectorStore)
    assert isolated_registry.get("memory", config={"path": "/tmp/a"}) is s1

    # Re-registering with a new factory invalidates cached instances for that store name
    isolated_registry.register(
        "memory",
        lambda config=None, namespace=None: InMemoryVectorStore(
            config=config, namespace=namespace
        ),
    )
    s2 = isolated_registry.get("memory", config={"path": "/tmp/a"})
    assert s2 is not s1

    isolated_registry.clear()
    assert isolated_registry.list_stores() == []
    assert isolated_registry.get("memory", config={"path": "/tmp/a"}) is None


def test_singleton_and_failing_factory_not_cached(isolated_registry):
    """Registry remains a singleton and failing factories return None without caching."""
    assert VectorStoreRegistry() is isolated_registry

    attempts = 0

    def flaky_factory(config=None, namespace=None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient error")
        return InMemoryVectorStore(config=config, namespace=namespace)

    isolated_registry.register("flaky", flaky_factory)
    assert isolated_registry.get("flaky", config={"k": 1}) is None
    recovered = isolated_registry.get("flaky", config={"k": 1})
    assert recovered is not None
    assert recovered.config == {"k": 1}
