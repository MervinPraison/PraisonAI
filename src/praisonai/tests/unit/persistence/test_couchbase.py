"""Tests for CouchbaseKnowledgeStore against mocked Couchbase Python SDK 4.x objects."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from unittest import mock

import pytest

from praisonai.persistence.config import PersistenceConfig
from praisonai.persistence.factory import create_knowledge_store, create_stores_from_config
from praisonai.persistence.knowledge.base import KnowledgeDocument, KnowledgeStore
from praisonai.persistence.knowledge.couchbase import CouchbaseKnowledgeStore
from praisonai.persistence.orchestrator import PersistenceOrchestrator


class _FakeGetResult:
    def __init__(self, doc):
        self.content_as = {dict: doc}


class _FakeQueryResult:
    """Mimics Couchbase SDK 4.x lazy QueryResult (executes only when iterated)."""

    def __init__(self, rows, on_execute):
        self._rows = rows
        self._on_execute = on_execute
        self.executed = False

    def rows(self):
        self.executed = True
        self._on_execute()
        return iter(self._rows)

    def __iter__(self):
        return self.rows()


class _FakeCollection:
    def __init__(self):
        self.docs = {}

    def insert(self, key, value):
        if key in self.docs:
            raise ValueError(f"DocumentExists: {key}")
        self.docs[key] = dict(value)

    def upsert(self, key, value):
        self.docs[key] = dict(value)

    def get(self, key):
        if key not in self.docs:
            raise KeyError(f"DocumentNotFound: {key}")
        return _FakeGetResult(self.docs[key])

    def remove(self, key):
        if key not in self.docs:
            raise KeyError(f"DocumentNotFound: {key}")
        del self.docs[key]


class _FakeSearchResult:
    def __init__(self, rows):
        self._rows = rows

    def rows(self):
        return iter(self._rows)


class _FakeScope:
    def __init__(self, name, collections_map):
        self.name = name
        self._collections = collections_map
        self.search_calls = []
        self.search_rows = []

    def collection(self, name):
        return self._collections[name]

    def search(self, index_name, request, options=None, **kwargs):
        self.search_calls.append((index_name, request, options, kwargs))
        return _FakeSearchResult(self.search_rows)


class _FakeCollectionManager:
    def __init__(self, scopes):
        self._scopes = scopes

    def get_all_scopes(self):
        return self._scopes


class _FakeBucket:
    def __init__(self, scope, scopes_spec):
        self._scope = scope
        self._scopes_spec = scopes_spec

    def scope(self, name):
        assert name == self._scope.name
        return self._scope

    def collections(self):
        return _FakeCollectionManager(self._scopes_spec)


class _FakeCluster:
    def __init__(self, bucket, collection):
        self._bucket = bucket
        self._collection = collection
        self.queries = []
        self.query_results = []
        self.closed = False
        self.ready_timeouts = []

    def wait_until_ready(self, timeout):
        self.ready_timeouts.append(timeout)

    def bucket(self, name):
        return self._bucket

    def query(self, statement):
        self.queries.append(statement)
        if statement.startswith("SELECT COUNT(*)"):
            qr = _FakeQueryResult([{"count": len(self._collection.docs)}], lambda: None)
        elif statement.startswith("DELETE FROM"):
            qr = _FakeQueryResult([], lambda: self._collection.docs.clear())
        else:
            qr = _FakeQueryResult([], lambda: None)
        self.query_results.append(qr)
        return qr

    def close(self):
        self.closed = True


class _FakeVectorQuery:
    def __init__(self, field_name, vector, num_candidates=None):
        self.field_name = field_name
        self.vector = vector
        self.num_candidates = num_candidates


class _FakeVectorSearch:
    def __init__(self, query):
        self.query = query

    @classmethod
    def from_vector_query(cls, query):
        return cls(query)


class _FakeSearchRequest:
    def __init__(self, vector_search):
        self.vector_search = vector_search

    @classmethod
    def create(cls, vector_search):
        if not isinstance(vector_search, _FakeVectorSearch):
            raise TypeError("Expected VectorSearch")
        return cls(vector_search)


class _FakeSearchOptions:
    def __init__(self, limit=None, **kwargs):
        self.limit = limit
        self.extra = kwargs


class _FakePasswordAuthenticator:
    def __init__(self, username, password):
        self.username = username
        self.password = password


class _FakeClusterOptions:
    def __init__(self, authenticator):
        self.authenticator = authenticator


def _install_fake_couchbase_sdk(monkeypatch, cluster_factory=None):
    """Install fake couchbase SDK 4.x modules into sys.modules."""
    cb_mod = types.ModuleType("couchbase")
    cluster_mod = types.ModuleType("couchbase.cluster")
    options_mod = types.ModuleType("couchbase.options")
    auth_mod = types.ModuleType("couchbase.auth")
    search_mod = types.ModuleType("couchbase.search")
    vec_mod = types.ModuleType("couchbase.vector_search")

    cluster_mod.Cluster = cluster_factory or mock.Mock()
    options_mod.ClusterOptions = _FakeClusterOptions
    options_mod.SearchOptions = _FakeSearchOptions
    auth_mod.PasswordAuthenticator = _FakePasswordAuthenticator
    search_mod.SearchRequest = _FakeSearchRequest
    vec_mod.VectorQuery = _FakeVectorQuery
    vec_mod.VectorSearch = _FakeVectorSearch

    for name, mod in [
        ("couchbase", cb_mod),
        ("couchbase.cluster", cluster_mod),
        ("couchbase.options", options_mod),
        ("couchbase.auth", auth_mod),
        ("couchbase.search", search_mod),
        ("couchbase.vector_search", vec_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)


def _doc(doc_id="d1", **overrides):
    defaults = dict(
        id=doc_id,
        content="hello couchbase",
        embedding=[0.1, 0.2, 0.3],
        metadata={"source": "a.md"},
        content_hash="hash123",
        created_at=42.0,
    )
    defaults.update(overrides)
    return KnowledgeDocument(**defaults)


@pytest.fixture
def couchbase_env(monkeypatch):
    coll = _FakeCollection()
    scope = _FakeScope("_default", {"vectors": coll})
    scopes_spec = [
        SimpleNamespace(
            name="_default",
            collections=[SimpleNamespace(name="vectors"), SimpleNamespace(name="other")],
        ),
        SimpleNamespace(
            name="custom_scope",
            collections=[SimpleNamespace(name="notes")],
        ),
    ]
    bucket = _FakeBucket(scope, scopes_spec)
    cluster = _FakeCluster(bucket, coll)
    created_clusters = []

    def _make_cluster(conn_str, options):
        created_clusters.append((conn_str, options))
        return cluster

    _install_fake_couchbase_sdk(monkeypatch, cluster_factory=_make_cluster)
    store = CouchbaseKnowledgeStore(
        connection_string="couchbase://db.local",
        username="admin",
        password="secret",
        bucket_name="praisonai",
        scope_name="_default",
        collection_name="vectors",
        index_name="vec_idx",
    )
    return SimpleNamespace(
        store=store,
        cluster=cluster,
        bucket=bucket,
        scope=scope,
        collection=coll,
        created_clusters=created_clusters,
    )


def test_direct_and_factory_instantiation():
    store = CouchbaseKnowledgeStore(
        connection_string="couchbase://host1",
        username="u",
        password="p",
        bucket_name="b",
    )
    assert isinstance(store, KnowledgeStore)
    assert store.connection_string == "couchbase://host1"

    via_factory_url = create_knowledge_store(
        "couchbase",
        url="couchbase://from-url",
        username="u",
        password="p",
    )
    assert isinstance(via_factory_url, CouchbaseKnowledgeStore)
    assert via_factory_url.connection_string == "couchbase://from-url"

    via_factory_explicit = create_knowledge_store(
        "couchbase",
        url="couchbase://ignored-url",
        connection_string="couchbase://explicit",
        username="u",
        password="p",
    )
    assert via_factory_explicit.connection_string == "couchbase://explicit"

    cfg = PersistenceConfig(
        knowledge_store="couchbase",
        knowledge_url="couchbase://from-config",
        knowledge_options={"username": "u", "password": "p", "bucket_name": "kb"},
    )
    assert cfg.validate() is True
    stores = create_stores_from_config(cfg)
    assert isinstance(stores["knowledge"], CouchbaseKnowledgeStore)
    assert stores["knowledge"].connection_string == "couchbase://from-config"
    assert stores["knowledge"].bucket_name == "kb"


def test_init_client_closes_cluster_if_wait_until_ready_fails(monkeypatch):
    bad_cluster = mock.Mock()
    bad_cluster.wait_until_ready.side_effect = RuntimeError("timeout")
    _install_fake_couchbase_sdk(monkeypatch, cluster_factory=lambda *a, **kw: bad_cluster)

    store = CouchbaseKnowledgeStore(connection_string="couchbase://down", username="u", password="p")
    with pytest.raises(RuntimeError, match="timeout"):
        store.list_collections()

    bad_cluster.close.assert_called_once()
    assert store._initialized is False
    assert store._cluster is None


def test_insert_stores_doc_embedding_and_upsert_replaces(couchbase_env, caplog):
    store = couchbase_env.store
    coll = couchbase_env.collection

    d1 = _doc("d1")
    d2 = _doc("d2", content="second", embedding=[0.4, 0.5, 0.6], metadata=None)

    assert store.insert(collection="vectors", documents=[d1, d2]) == ["d1", "d2"]
    assert coll.docs["d1"] == {
        "content": "hello couchbase",
        "embedding": [0.1, 0.2, 0.3],
        "metadata": {"source": "a.md"},
        "content_hash": "hash123",
        "created_at": 42.0,
    }
    assert coll.docs["d2"]["embedding"] == [0.4, 0.5, 0.6]
    assert coll.docs["d2"]["metadata"] == {}

    # Duplicate insert keeps original and logs warning.
    assert store.insert("vectors", [_doc("d1", content="changed"), _doc("d3")]) == ["d3"]
    assert coll.docs["d1"]["content"] == "hello couchbase"
    assert "Failed to insert d1" in caplog.text

    # Upsert replaces existing document.
    assert store.upsert(collection="vectors", documents=[_doc("d1", content="updated")]) == ["d1"]
    assert coll.docs["d1"]["content"] == "updated"

    # Legacy separate embeddings argument still works.
    d_legacy = KnowledgeDocument(id="d4", content="legacy", embedding=None)
    assert store.upsert("vectors", [d_legacy], embeddings=[[0.9, 0.8, 0.7]]) == ["d4"]
    assert coll.docs["d4"]["embedding"] == [0.9, 0.8, 0.7]


def test_get_round_trips_all_document_fields(couchbase_env):
    store = couchbase_env.store
    original = _doc("d1")
    store.upsert("vectors", [original])

    fetched = store.get(collection="vectors", ids=["d1", "missing"])
    assert fetched == [original]
    assert store.get(collection="vectors", ids=[]) == []


def test_search_uses_search_request_options_and_returns_scored_documents(couchbase_env):
    store = couchbase_env.store
    scope = couchbase_env.scope

    store.upsert("vectors", [_doc("d1"), _doc("d2", content="low score", metadata=None)])
    scope.search_rows = [
        SimpleNamespace(id="d1", score=0.92),
        SimpleNamespace(id="d2", score=0.25),
    ]

    results = store.search(collection="vectors", query_embedding=[0.1, 0.2, 0.3], limit=3)
    assert len(results) == 2
    assert results[0].id == "d1"
    assert results[0].content == "hello couchbase"
    assert results[0].metadata == {"source": "a.md", "score": 0.92}
    assert results[0].content_hash == "hash123"
    assert results[0].created_at == 42.0
    assert results[1].id == "d2"
    assert results[1].metadata == {"score": 0.25}

    # Verify Couchbase SDK 4.x SearchRequest + VectorSearch + VectorQuery + SearchOptions contract.
    index_name, req, options, extra_kwargs = scope.search_calls[-1]
    assert index_name == "vec_idx"
    assert isinstance(req, _FakeSearchRequest)
    assert isinstance(req.vector_search, _FakeVectorSearch)
    assert req.vector_search.query.field_name == "embedding"
    assert req.vector_search.query.vector == [0.1, 0.2, 0.3]
    assert req.vector_search.query.num_candidates == 6
    assert isinstance(options, _FakeSearchOptions)
    assert options.limit == 3
    assert extra_kwargs == {}

    # score_threshold filters out low-scoring hits.
    filtered = store.search(
        collection="vectors",
        query_embedding=[0.1, 0.2, 0.3],
        limit=3,
        score_threshold=0.5,
    )
    assert [d.id for d in filtered] == ["d1"]

    # Non-positive limit returns [] without calling search.
    calls_before = len(scope.search_calls)
    assert store.search("vectors", [0.1, 0.2, 0.3], limit=0) == []
    assert len(scope.search_calls) == calls_before


def test_delete_and_filters_handling(couchbase_env):
    store = couchbase_env.store
    store.upsert("vectors", [_doc("d1"), _doc("d2")])

    assert store.delete(collection="vectors", ids=[]) == 0
    assert store.delete(collection="vectors", ids=None) == 0
    assert store.delete(collection="vectors", ids=["d1", "missing"]) == 1
    assert store.get("vectors", ["d1", "d2"]) == [_doc("d2")]

    with pytest.raises(NotImplementedError, match="cannot apply filters"):
        store.search("vectors", [0.1, 0.2, 0.3], filters={"source": "a.md"})
    with pytest.raises(NotImplementedError, match="cannot apply filters"):
        store.delete("vectors", filters={"source": "a.md"})


def test_collection_lifecycle_and_delete_collection_executes_lazy_query(couchbase_env):
    store = couchbase_env.store
    cluster = couchbase_env.cluster

    store.create_collection(name="vectors", dimension=3, distance="cosine")
    assert store.list_collections() == ["_default.vectors", "_default.other", "custom_scope.notes"]
    assert store.collection_exists(name="vectors") is True
    assert store.collection_exists(name="_default.vectors") is True
    assert store.collection_exists(name="custom_scope.notes") is True
    assert store.collection_exists(name="notes") is False
    assert store.collection_exists(name="nonexistent") is False

    store.upsert("vectors", [_doc("d1"), _doc("d2")])
    assert store.count(collection="vectors") == 2

    # delete_collection MUST iterate the lazy QueryResult so the DELETE actually runs.
    assert store.delete_collection(name="vectors") is True
    assert cluster.query_results[-1].executed is True
    assert store.count("vectors") == 0

    store.close()
    assert cluster.closed is True
    assert store._initialized is False


def test_orchestrator_round_trip(couchbase_env):
    store = couchbase_env.store
    couchbase_env.scope.search_rows = [SimpleNamespace(id="d1", score=0.88)]

    orchestrator = PersistenceOrchestrator(knowledge_store=store)
    assert orchestrator.add_knowledge([_doc("d1")], collection="vectors") == ["d1"]
    found = orchestrator.retrieve_knowledge([0.1, 0.2, 0.3], collection="vectors", limit=5)
    assert len(found) == 1
    assert found[0].id == "d1"
    assert found[0].metadata["score"] == 0.88
    orchestrator.close()
    assert couchbase_env.cluster.closed is True


def test_edge_cases_and_error_paths(couchbase_env, monkeypatch):
    store = couchbase_env.store
    scope = couchbase_env.scope

    # Empty id gets a generated UUID (not salted hash).
    generated_ids = store.insert("vectors", [_doc("")])
    assert len(generated_ids) == 1
    assert generated_ids[0] and not generated_ids[0].startswith("doc_")

    # score_threshold=0.0 still filters negative scores; missing score omits metadata['score'].
    store.upsert("vectors", [_doc("neg"), _doc("noscore")])
    scope.search_rows = [
        SimpleNamespace(id="neg", score=-0.2),
        SimpleNamespace(id="noscore"),
    ]
    found = store.search("vectors", [0.1, 0.2, 0.3], limit=5, score_threshold=0.0)
    assert [d.id for d in found] == ["noscore"]
    assert "score" not in found[0].metadata

    # Context manager closes cluster.
    with store:
        assert store.count("vectors") == 3
    assert couchbase_env.cluster.closed is True

    # Missing couchbase package raises clear ImportError.
    for mod_name in ("couchbase", "couchbase.cluster", "couchbase.options", "couchbase.auth"):
        monkeypatch.setitem(sys.modules, mod_name, None)
    fresh = CouchbaseKnowledgeStore(connection_string="couchbase://x", username="u", password="p")
    with pytest.raises(ImportError, match="pip install couchbase"):
        fresh.list_collections()
