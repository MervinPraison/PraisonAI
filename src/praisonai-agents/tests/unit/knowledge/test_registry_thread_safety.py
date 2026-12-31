"""
Unit tests for thread-safe knowledge registries.

Covers:
- Singleton identity under concurrent construction
- register/get/list/clear racing safely without KeyError or iteration errors
"""

import sys
import threading

import pytest

from praisonaiagents.knowledge.index import IndexRegistry, get_index_registry
from praisonaiagents.knowledge.query_engine import (
    QueryEngineRegistry,
    get_query_engine_registry,
)
from praisonaiagents.knowledge.retrieval import (
    RetrieverRegistry,
    get_retriever_registry,
)
from praisonaiagents.knowledge.rerankers import (
    RerankerRegistry,
    get_reranker_registry,
    SimpleReranker,
)


@pytest.mark.parametrize("factory", [
    get_retriever_registry, get_reranker_registry, get_query_engine_registry, get_index_registry,
])
def test_singleton_identity_under_concurrent_construction(factory):
    """Simultaneous construction must return one shared instance."""
    start = threading.Barrier(16)
    instances = []
    lock = threading.Lock()

    def build():
        start.wait()
        inst = factory()
        with lock:
            instances.append(inst)

    threads = [threading.Thread(target=build) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(instances) == 16
    first = instances[0]
    assert all(inst is first for inst in instances)


def test_retriever_registry_concurrent_ops_are_safe():
    """register/get/list/clear racing must not raise KeyError or iteration errors."""
    registry = get_retriever_registry()
    registry.clear()

    def make_factory(tag):
        def _factory(**kwargs):
            class _R:
                name = tag
                strategy = None

                def retrieve(self, *a, **k):
                    return []

                async def aretrieve(self, *a, **k):
                    return []

            return _R()
        return _factory

    errors = []
    barrier = threading.Barrier(20)

    def worker(i):
        barrier.wait()
        try:
            for _ in range(50):
                registry.register(f"r{i}", make_factory(f"r{i}"))
                registry.list_retrievers()
                registry.get(f"r{i}")
                if i % 5 == 0:
                    registry.clear()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Concurrent registry ops raised: {errors}"
    registry.clear()


def test_reranker_registry_concurrent_ops_are_safe():
    """register/get/list/clear racing must not raise for the reranker registry."""
    registry = get_reranker_registry()
    registry.clear()

    errors = []
    barrier = threading.Barrier(20)

    def worker(i):
        barrier.wait()
        try:
            for _ in range(50):
                registry.register(f"rr{i}", SimpleReranker)
                registry.list_rerankers()
                registry.get(f"rr{i}")
                if i % 5 == 0:
                    registry.clear()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Concurrent registry ops raised: {errors}"

    registry.clear()
    registry.register("simple", SimpleReranker)


def test_get_returns_none_for_unknown_name():
    """Unknown names return None (both registries)."""
    r = get_retriever_registry()
    r.clear()
    assert r.get("missing") is None

    rr = get_reranker_registry()
    assert rr.get("missing") is None


REGISTRIES = [
    (RetrieverRegistry, "list_retrievers", "retriever"),
    (RerankerRegistry, "list_rerankers", "reranker"),
    (QueryEngineRegistry, "list_engines", "query engine"),
    (IndexRegistry, "list_indices", "index"),
]


@pytest.mark.parametrize("cls, list_name, kind", REGISTRIES)
def test_register_get_list_and_clear(monkeypatch, cls, list_name, kind):
    """Each registry keeps its own entries and reports a failing factory in its own words."""
    for other, _, _ in REGISTRIES[:3]:
        monkeypatch.setattr(other, "_instance", None)
    warnings = []
    monkeypatch.setattr(sys.modules[cls.__module__].logger, "warning", warnings.append)
    registry = cls()

    registry.register("made", dict)
    registry.register("broken", lambda: 1 / 0)
    assert registry.get("made", top_k=3) == {"top_k": 3}
    assert registry.get("broken") is None
    assert registry.get("missing") is None
    assert warnings == [f"Failed to initialize {kind} 'broken': division by zero"]
    assert getattr(registry, list_name)() == ["made", "broken"]
    for other, other_list, _ in REGISTRIES:
        if other is not cls:
            assert getattr(other(), other_list)() == []

    registry.clear()
    assert getattr(registry, list_name)() == []


def test_only_the_index_registry_can_be_created_twice():
    """IndexRegistry() is a new registry each time; default() is the shared one."""
    assert IndexRegistry() is not IndexRegistry()
    assert get_index_registry() is IndexRegistry.default()
    assert "keyword" in get_index_registry().list_indices()
    assert all(cls() is cls() for cls, _, _ in REGISTRIES[:3])


def test_an_index_registry_subclass_may_take_arguments():
    class Named(IndexRegistry):
        def __init__(self, name):
            super().__init__()
            self.name = name

    registry = Named("mine")
    registry.register("made", dict)
    assert (registry.name, registry.list_indices()) == ("mine", ["made"])


def test_a_second_thread_never_sees_a_half_built_registry(monkeypatch):
    """list_engines() right after the instance is published must work."""
    paused, done = threading.Event(), threading.Event()

    class PausingMeta(type(QueryEngineRegistry)):
        def __setattr__(cls, name, value):
            super().__setattr__(name, value)
            if name == "_instance" and value is not None:
                paused.set()
                done.wait(5)

    class Fresh(QueryEngineRegistry, metaclass=PausingMeta):
        _instance = None

    first = threading.Thread(target=Fresh)
    first.start()
    try:
        assert paused.wait(5)
        assert Fresh().list_engines() == []
    finally:
        done.set()
        first.join(5)


def test_dropping_a_factory_may_use_a_registry_again():
    """A factory whose cleanup reads a registry must not deadlock clear()."""
    registry = get_retriever_registry()

    class Factory:
        def __call__(self, **kwargs):
            return None

        def __del__(self):
            get_reranker_registry().list_rerankers()

    registry.register("reentrant", Factory())
    clearing = threading.Thread(target=registry.clear, daemon=True)
    clearing.start()
    clearing.join(5)
    assert not clearing.is_alive()
