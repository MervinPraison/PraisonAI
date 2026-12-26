"""
Unit tests for Knowledge Adapters.

Tests Mem0Adapter lazy loading and normalization.
"""

import os
import sys
import importlib
from types import SimpleNamespace
import pytest
from unittest.mock import MagicMock

from praisonaiagents.knowledge.protocols import ScopeRequiredError


@pytest.fixture
def sqlite_knowledge(tmp_path, monkeypatch):
    from praisonaiagents.knowledge import Knowledge
    from praisonaiagents.knowledge.adapters.factories import SQLiteKnowledgeAdapter

    monkeypatch.chdir(tmp_path)
    knowledge = Knowledge(config={"vector_store": {"provider": "sqlite"}})
    adapter = knowledge.memory
    assert isinstance(adapter, SQLiteKnowledgeAdapter)
    yield knowledge
    adapter._get_conn().close()


def test_sqlite_knowledge_honors_configured_db_path(tmp_path, monkeypatch):
    from praisonaiagents.knowledge import Knowledge
    from praisonaiagents.knowledge.adapters.factories import SQLiteKnowledgeAdapter

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    db_path = tmp_path / "custom-knowledge.db"
    config = {
        "vector_store": {"provider": "sqlite", "config": {"db_path": str(db_path)}}
    }
    scope = {"user_id": "test-user"}
    text = "The pilot project uses a blue notebook."
    writer = Knowledge(config=config, verbose=True)
    assert isinstance(writer.memory, SQLiteKnowledgeAdapter)
    try:
        assert writer.store(text, **scope).success
    finally:
        writer.memory._get_conn().close()

    assert db_path.is_file()
    assert not (tmp_path / "knowledge.db").exists()

    reader = Knowledge(config=config, verbose=True)
    try:
        assert [item.text for item in reader.search("blue notebook", **scope).results] == [text]
    finally:
        reader.memory._get_conn().close()


def test_sqlite_knowledge_db_path_precedence_and_fallback(tmp_path, monkeypatch):
    from praisonaiagents.knowledge.adapters.factories import SQLiteKnowledgeAdapter

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    explicit = tmp_path / "explicit.db"
    config_path = tmp_path / "configured.db"
    config = {
        "vector_store": {"provider": "sqlite", "config": {"db_path": str(config_path)}}
    }
    adapter = SQLiteKnowledgeAdapter(config=config, db_path=explicit)
    adapter._get_conn().close()
    assert explicit.is_file()
    assert not config_path.exists()

    # Do not reinterpret a different provider's configuration during fallback.
    config["vector_store"]["provider"] = "chroma"
    adapter = SQLiteKnowledgeAdapter(config=config)
    adapter._get_conn().close()
    assert (tmp_path / ".praisonai" / "knowledge" / "knowledge.db").is_file()
    assert not (tmp_path / "knowledge.db").exists()
    assert not config_path.exists()


def _store_in_sqlite(db_path, text):
    from praisonaiagents.knowledge.adapters.factories import SQLiteKnowledgeAdapter

    adapter = SQLiteKnowledgeAdapter(db_path=db_path)
    try:
        assert adapter.add(text, user_id="test-user").success
    finally:
        adapter._get_conn().close()


def _texts_in_default_sqlite():
    from praisonaiagents.knowledge.adapters.factories import SQLiteKnowledgeAdapter

    adapter = SQLiteKnowledgeAdapter()
    try:
        return [item.text for item in adapter.get_all(user_id="test-user").results]
    finally:
        adapter._get_conn().close()


def test_sqlite_knowledge_default_reads_file_of_earlier_version(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    _store_in_sqlite(tmp_path / "knowledge.db", "old entry")

    assert _texts_in_default_sqlite() == ["old entry"]
    assert not (tmp_path / ".praisonai").exists()


def test_sqlite_knowledge_default_prefers_project_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    project_file = tmp_path / ".praisonai" / "knowledge" / "knowledge.db"
    project_file.parent.mkdir(parents=True)
    _store_in_sqlite(tmp_path / "knowledge.db", "old entry")
    _store_in_sqlite(project_file, "project entry")

    assert _texts_in_default_sqlite() == ["project entry"]


def test_sqlite_knowledge_explicit_path_creates_no_project_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    _store_in_sqlite(tmp_path / "explicit.db", "entry")

    assert (tmp_path / "explicit.db").is_file()
    assert not (tmp_path / ".praisonai").exists()


def test_sqlite_knowledge_empty_explicit_path_uses_a_temporary_database(tmp_path, monkeypatch):
    from praisonaiagents.knowledge.adapters.factories import SQLiteKnowledgeAdapter

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    adapter = SQLiteKnowledgeAdapter(db_path="")
    conn = adapter._get_conn()
    try:
        assert conn.execute("PRAGMA database_list").fetchone()[2] == ""
    finally:
        conn.close()
    assert not (tmp_path / ".praisonai").exists()


def test_sqlite_knowledge_default_path_survives_chdir(tmp_path, monkeypatch):
    from praisonaiagents.knowledge.adapters.factories import SQLiteKnowledgeAdapter

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    project = tmp_path / "project"
    elsewhere = tmp_path / "elsewhere"
    project.mkdir()
    elsewhere.mkdir()
    monkeypatch.chdir(project)
    adapter = SQLiteKnowledgeAdapter()
    adapter._get_conn().close()
    del adapter._local.conn  # the next use connects again, as in a new thread

    monkeypatch.chdir(elsewhere)
    try:
        assert os.path.isabs(adapter.db_path)
        assert adapter.add("entry", user_id="test-user").success
    finally:
        adapter._get_conn().close()

    assert list(elsewhere.iterdir()) == []
    monkeypatch.chdir(project)
    assert _texts_in_default_sqlite() == ["entry"]


def test_sqlite_knowledge_search_matches_natural_language(sqlite_knowledge):
    scope = {"user_id": "customer", "agent_id": "support", "run_id": "current"}
    refund = "Refunds are accepted within 30 days of purchase with a receipt."
    assert sqlite_knowledge.store(
        "Refund requests go through the support team.", **scope, metadata={"kind": "policy"}
    ).success
    assert sqlite_knowledge.store(refund, **scope, metadata={"kind": "policy"}).success
    question = "How many days do I have to get a refund?"
    for other_scope in (
        {**scope, "user_id": "another-customer"},
        {**scope, "agent_id": "another-agent"},
        {**scope, "run_id": "another-run"},
    ):
        assert sqlite_knowledge.store(question, **other_scope, metadata={"kind": "policy"}).success
    assert sqlite_knowledge.store(question, **scope, metadata={"kind": "draft"}).success

    results = sqlite_knowledge.search(question, **scope, filters={"kind": "policy"}, limit=1)

    assert [item.text for item in results.results] == [refund]


def test_sqlite_knowledge_search_keeps_exact_phrase_first(sqlite_knowledge):
    scope = {"agent_id": "support"}
    exact = "Read the refund policy here."
    assert sqlite_knowledge.store("Ask support for a refund.", **scope).success
    assert sqlite_knowledge.store("A refund is available under this policy.", **scope).success
    assert sqlite_knowledge.store(exact, **scope).success

    results = sqlite_knowledge.search("refund policy", **scope, limit=2)

    assert [item.text for item in results.results] == [exact, "A refund is available under this policy."]
    assert sqlite_knowledge.search("where is it?", **scope).results == []


def test_sqlite_knowledge_search_skips_keyword_query_when_phrase_fills_limit(sqlite_knowledge):
    scope = {"agent_id": "support"}
    exact = "Read the refund policy here."
    assert sqlite_knowledge.store("A refund is available under this policy.", **scope).success
    assert sqlite_knowledge.store(exact, **scope).success

    statements = []
    conn = sqlite_knowledge.memory._get_conn()
    conn.set_trace_callback(statements.append)
    try:
        results = sqlite_knowledge.search("refund policy", **scope, limit=1)
    finally:
        conn.set_trace_callback(None)

    assert [item.text for item in results.results] == [exact]
    searches = [statement for statement in statements if statement.lstrip().startswith("SELECT id, content, metadata")]
    assert len(searches) == 1
    assert searches[0].count("content LIKE") == 1


class TestMem0AdapterLazyLoading:
    """Tests for Mem0Adapter lazy import behavior."""
    
    def test_mem0_not_imported_at_module_level(self):
        """Test that mem0 is not imported when adapter module is imported."""
        # Remove mem0 from sys.modules if present
        mem0_modules = [k for k in sys.modules.keys() if k.startswith('mem0')]
        for mod in mem0_modules:
            sys.modules.pop(mod, None)
        
        # Import the adapter module
        from praisonaiagents.knowledge.adapters import mem0_adapter
        
        # mem0 should NOT be in sys.modules yet
        assert 'mem0' not in sys.modules, "mem0 should not be imported at module level"
    
    def test_adapter_class_importable(self):
        """Test that Mem0Adapter class can be imported."""
        from praisonaiagents.knowledge.adapters import Mem0Adapter
        assert Mem0Adapter is not None


class TestMem0AdapterNormalization:
    """Tests for Mem0Adapter result normalization."""
    
    def test_normalize_mem0_item_with_none_metadata(self):
        """Test normalization of mem0 result with metadata=None."""
        from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter
        
        adapter = Mem0Adapter.__new__(Mem0Adapter)
        adapter._config = {}
        adapter._memory = None
        adapter._disable_telemetry = True
        
        raw = {
            "id": "test-id",
            "memory": "test content",
            "score": 0.95,
            "metadata": None,  # mem0 returns this!
            "user_id": "user123",
        }
        
        item = adapter._normalize_mem0_item(raw)
        
        assert item.id == "test-id"
        assert item.text == "test content"
        assert item.score == 0.95
        assert item.metadata == {"user_id": "user123"}  # user_id added
        assert item.metadata is not None
    
    def test_normalize_mem0_results_with_none_items(self):
        """Test normalization filters out None items."""
        from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter
        
        adapter = Mem0Adapter.__new__(Mem0Adapter)
        adapter._config = {}
        adapter._memory = None
        adapter._disable_telemetry = True
        
        raw = {
            "results": [
                {"id": "1", "memory": "content 1", "metadata": None},
                None,
                {"id": "2", "memory": "content 2", "metadata": {"key": "val"}},
            ]
        }
        
        result = adapter._normalize_mem0_results(raw)
        
        assert len(result.results) == 2
        assert result.results[0].text == "content 1"
        assert result.results[0].metadata == {}
        assert result.results[1].metadata == {"key": "val"}


class TestMem0AdapterScopeValidation:
    """Tests for Mem0Adapter scope validation."""
    
    def test_search_requires_scope(self):
        """Test that search raises ScopeRequiredError without scope."""
        from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter
        
        adapter = Mem0Adapter.__new__(Mem0Adapter)
        adapter._config = {}
        adapter._memory = MagicMock()
        adapter._disable_telemetry = True
        
        with pytest.raises(Exception, match="user_id.*agent_id|agent_id.*user_id"):
            adapter.search("query")
    
    def test_search_with_user_id_succeeds(self):
        """Test that search succeeds with user_id."""
        from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter
        
        adapter = Mem0Adapter.__new__(Mem0Adapter)
        adapter._config = {}
        adapter._disable_telemetry = True
        
        # Mock the memory object
        mock_memory = MagicMock()
        mock_memory.search.return_value = {
            "results": [
                {"id": "1", "memory": "content", "metadata": None, "score": 0.9}
            ]
        }
        adapter._memory = mock_memory
        
        result = adapter.search("query", user_id="user123")
        
        assert len(result.results) == 1
        mock_memory.search.assert_called_once()
    
    def test_add_requires_scope(self):
        """Test that add raises ScopeRequiredError without scope."""
        from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter
        
        adapter = Mem0Adapter.__new__(Mem0Adapter)
        adapter._config = {}
        adapter._memory = MagicMock()
        adapter._disable_telemetry = True
        
        with pytest.raises(Exception, match="user_id.*agent_id|agent_id.*user_id"):
            adapter.add("content")
    
    def test_get_all_requires_scope(self):
        """Test that get_all raises ScopeRequiredError without scope."""
        from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter
        
        adapter = Mem0Adapter.__new__(Mem0Adapter)
        adapter._config = {}
        adapter._memory = MagicMock()
        adapter._disable_telemetry = True
        
        with pytest.raises(Exception, match="user_id.*agent_id|agent_id.*user_id"):
            adapter.get_all()
    
    def test_delete_all_requires_scope(self):
        """Test that delete_all raises ScopeRequiredError without scope."""
        from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter
        
        adapter = Mem0Adapter.__new__(Mem0Adapter)
        adapter._config = {}
        adapter._memory = MagicMock()
        adapter._disable_telemetry = True
        
        with pytest.raises(Exception, match="user_id.*agent_id|agent_id.*user_id"):
            adapter.delete_all()


class TestProtocolCompliance:
    """Tests for KnowledgeStoreProtocol compliance."""
    
    def test_adapter_has_required_methods(self):
        """Test that Mem0Adapter has all protocol methods."""
        from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter
        
        required_methods = [
            'search', 'add', 'get', 'get_all', 
            'update', 'delete', 'delete_all'
        ]
        
        for method in required_methods:
            assert hasattr(Mem0Adapter, method), f"Missing method: {method}"


class TestAdapterVerboseKwarg:
    """Regression tests for issue #2972.

    Adapter constructors must accept the ``verbose`` keyword (and extra kwargs)
    passed by ``Knowledge.memory`` via the registry. Previously, ``Mem0Adapter``
    and ``MongoDBKnowledgeAdapter`` raised ``TypeError`` on ``verbose``, which was
    silently swallowed and degraded configured semantic search to SQLite keyword
    matching.
    """

    def test_mem0_adapter_accepts_verbose(self):
        """Mem0Adapter.__init__ must accept verbose without raising."""
        from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter

        adapter = Mem0Adapter(config={}, verbose=5)
        assert isinstance(adapter, Mem0Adapter)

    def test_mongodb_adapter_signature_accepts_verbose(self):
        """MongoDBKnowledgeAdapter.__init__ must declare a verbose parameter."""
        import inspect
        from praisonaiagents.knowledge.adapters.mongodb_adapter import (
            MongoDBKnowledgeAdapter,
        )

        params = inspect.signature(MongoDBKnowledgeAdapter.__init__).parameters
        assert "verbose" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    def test_registry_constructs_mem0_with_verbose(self):
        """Registry should construct mem0 adapter with verbose, not fall back."""
        from praisonaiagents.knowledge.adapters import get_knowledge_adapter

        adapter = get_knowledge_adapter("mem0", config={}, verbose=1)
        assert type(adapter).__name__ == "Mem0Adapter"

    def test_knowledge_mem0_provider_not_silently_degraded(self):
        """Knowledge configured for mem0 must not silently fall back to SQLite.

        A ``verbose`` TypeError in the adapter constructor previously caused a
        silent degradation to ``SQLiteKnowledgeAdapter``. With the fix, the
        configured provider must be constructed (or, if mem0 is unavailable in
        the environment, at least not degraded because of a constructor-signature
        mismatch).
        """
        pytest.importorskip("mem0")
        from praisonaiagents.knowledge import Knowledge

        k = Knowledge(config={"vector_store": {"provider": "mem0", "config": {}}})
        assert type(k.memory).__name__ == "Mem0Adapter"

    def test_default_knowledge_does_not_warn_on_expected_fallback(self, caplog):
        """Default ``Knowledge()`` must not log a warning when falling back.

        When no provider is explicitly configured, ``mem0`` is only an implicit
        default. Falling back to SQLite (e.g. mem0 not installed) is the expected
        path and must not emit misleading ``logger.warning`` output about reduced
        retrieval quality (PR #2982 review).
        """
        import logging
        from praisonaiagents.knowledge import Knowledge

        with caplog.at_level(logging.WARNING, logger="praisonaiagents.knowledge.knowledge"):
            _ = Knowledge().memory

        degradation_warnings = [
            r.message for r in caplog.records
            if r.levelno >= logging.WARNING and "Retrieval quality may be reduced" in r.message
        ]
        assert degradation_warnings == [], (
            f"Default Knowledge() should not warn about degraded retrieval: "
            f"{degradation_warnings}"
        )

    def test_explicit_provider_warns_on_fallback(self, caplog):
        """Explicitly configured provider must warn loudly if it degrades.

        This is the whole point of issue #2972: a user who asks for a semantic
        backend should get a visible warning when it silently degrades. Uses
        ``chroma`` which is an optional dependency; when unavailable the adapter
        fails and Knowledge falls back, which must produce a visible warning.
        """
        pytest.importorskip("praisonaiagents.knowledge")
        try:
            import chromadb  # noqa: F401
            pytest.skip("chromadb installed; explicit chroma provider would not fall back")
        except ImportError:
            pass

        import logging
        from praisonaiagents.knowledge import Knowledge

        k = Knowledge(config={"vector_store": {"provider": "chroma", "config": {}}})
        with caplog.at_level(logging.WARNING, logger="praisonaiagents.knowledge.knowledge"):
            _ = k.memory

        warned = any(
            r.levelno >= logging.WARNING and "Retrieval quality may be reduced" in r.message
            for r in caplog.records
        )
        assert warned, "Explicitly configured provider should warn on fallback"


class TestChromaKnowledgeAdapterWhereFilters:
    """Tests for ChromaKnowledgeAdapter where-filter formatting."""

    def _make_adapter(self):
        from praisonaiagents.knowledge.adapters.factories import ChromaKnowledgeAdapter

        adapter = ChromaKnowledgeAdapter.__new__(ChromaKnowledgeAdapter)
        # Mirrors __init__, which is skipped here to avoid the chromadb import.
        # _resolve_embedder reads this on every search.
        adapter._embedder = {}
        adapter.collection = MagicMock()
        # __init__ is bypassed to avoid a real chromadb client, so every
        # attribute the methods under test read must be supplied here.
        # ``_embedder`` was added to __init__ later (so an agent that had
        # selected a local embedder stopped being silently routed to
        # OpenAI) and these tests began failing with AttributeError.
        adapter._embedder = {}
        adapter.collection.query.return_value = {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }
        return adapter

    def test_search_wraps_multiple_where_filters_with_and(self, monkeypatch):
        embedding_module = importlib.import_module("praisonaiagents.embedding")

        adapter = self._make_adapter()
        monkeypatch.setattr(
            embedding_module,
            "embedding",
            lambda *args, **kwargs: SimpleNamespace(embeddings=[[0.1, 0.2]]),
            raising=False,
        )

        adapter.search("q", user_id="u1", agent_id="a1", run_id="r1")

        where = adapter.collection.query.call_args.kwargs["where"]
        assert where == {
            "$and": [{"user_id": "u1"}, {"agent_id": "a1"}, {"run_id": "r1"}]
        }

    def test_search_keeps_single_where_filter_unwrapped(self, monkeypatch):
        embedding_module = importlib.import_module("praisonaiagents.embedding")

        adapter = self._make_adapter()
        monkeypatch.setattr(
            embedding_module,
            "embedding",
            lambda *args, **kwargs: SimpleNamespace(embeddings=[[0.1, 0.2]]),
            raising=False,
        )

        adapter.search("q", user_id="u1")

        where = adapter.collection.query.call_args.kwargs["where"]
        assert where == {"user_id": "u1"}


class TestChromaDefaultPersistPath:
    """Regression tests for issue #4376 (Windows crash/hang on default persist)."""

    def test_default_chroma_path_is_absolute(self):
        """Default persist path must be absolute, not the cwd-relative 'knowledge_db'."""
        import os
        from praisonaiagents.knowledge.adapters.factories import _default_chroma_path

        path = _default_chroma_path()
        assert os.path.isabs(path), f"Default chroma path should be absolute: {path}"
        assert path != "knowledge_db"
        assert path.rstrip("/\\").endswith("chroma")

    def test_persistent_client_baseexception_becomes_runtimeerror(self):
        """A rust PanicException (BaseException) must surface as a Python RuntimeError."""
        import tempfile
        from unittest.mock import MagicMock
        from praisonaiagents.knowledge.adapters.factories import ChromaKnowledgeAdapter

        class FakePanic(BaseException):
            pass

        fake_chromadb = MagicMock()
        fake_chromadb.PersistentClient.side_effect = FakePanic("range start index 10")

        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(RuntimeError, match="Chroma persist failed"):
                ChromaKnowledgeAdapter(
                    chromadb=fake_chromadb,
                    markitdown=MagicMock(),
                    config={"vector_store": {"config": {"path": tmp}}},
                )

    def test_persistent_client_keyboardinterrupt_propagates(self):
        """Ctrl+C during init must propagate, not be masked as a backend RuntimeError."""
        import tempfile
        from unittest.mock import MagicMock
        from praisonaiagents.knowledge.adapters.factories import ChromaKnowledgeAdapter

        fake_chromadb = MagicMock()
        fake_chromadb.PersistentClient.side_effect = KeyboardInterrupt()

        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(KeyboardInterrupt):
                ChromaKnowledgeAdapter(
                    chromadb=fake_chromadb,
                    markitdown=MagicMock(),
                    config={"vector_store": {"config": {"path": tmp}}},
                )
