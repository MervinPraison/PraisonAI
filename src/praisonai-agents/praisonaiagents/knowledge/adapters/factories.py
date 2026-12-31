"""
Knowledge Adapter Factory Functions

Provides factory functions for heavy knowledge adapters that replace hardcoded imports
in knowledge/knowledge.py. These enable lazy loading of heavy dependencies while maintaining
the protocol-driven architecture.

Each factory function:
1. Lazy imports the required dependencies 
2. Creates and returns an adapter instance that implements KnowledgeStoreProtocol
3. Raises clear ImportError with installation instructions if dependencies missing

This approach follows the protocol-driven core principle by moving heavy implementations
out of the core Knowledge class while preserving backward compatibility.
"""

import os
from praisonaiagents._logging import get_logger
from typing import Any, Dict, List, Optional
from uuid import uuid4
from ..protocols import KnowledgeStoreProtocol

logger = get_logger(__name__)


def _default_chroma_path() -> str:
    """Absolute default persist directory for the Chroma vector store.

    The historical default was the relative string ``"knowledge_db"`` which
    resolves against the current working directory. Two projects (or a test
    harness that ``cd``s around) then share one on-disk sqlite, and Chroma's
    rust bindings can panic on a corrupt/short slice (issue #4376). Persisting
    under the project's ``.praisonai/knowledge/chroma`` keeps the store
    absolute and isolated per project.
    """
    try:
        from ...paths import get_project_knowledge_dir
        return str(get_project_knowledge_dir() / "chroma")
    except Exception:
        return str(os.path.join(os.getcwd(), ".praisonai", "knowledge", "chroma"))


def _default_sqlite_path() -> str:
    """Absolute default database file for the SQLite knowledge store.

    Earlier versions wrote ``knowledge.db`` to the current folder. Such a file
    stays in use until the project has one under ``.praisonai/knowledge``.
    """
    from ...paths import get_project_knowledge_dir

    path = get_project_knowledge_dir() / "knowledge.db"
    if path.is_file():
        return str(path)
    legacy = os.path.abspath("knowledge.db")
    if os.path.isfile(legacy):
        return legacy
    path.parent.mkdir(parents=True, exist_ok=True)  # sqlite3 does not create folders
    return str(path)


def create_mem0_knowledge_adapter(**kwargs) -> KnowledgeStoreProtocol:
    """
    Factory function to create Mem0 knowledge adapter.
    
    Lazy imports mem0 and creates an adapter that wraps mem0.Memory
    to implement KnowledgeStoreProtocol.
    
    Args:
        **kwargs: Configuration passed to mem0 Memory
        
    Returns:
        KnowledgeStoreProtocol adapter instance
        
    Raises:
        ImportError: If mem0 is not installed
    """
    try:
        # Lazy import - only when actually needed
        from .mem0_adapter import Mem0Adapter
        return Mem0Adapter(**kwargs)
    except ImportError:
        raise ImportError(
            "mem0 is required for mem0 knowledge adapter. Install with: pip install mem0ai"
        )


def create_mongodb_knowledge_adapter(**kwargs) -> KnowledgeStoreProtocol:
    """
    Factory function to create MongoDB knowledge adapter.
    
    Lazy imports pymongo and creates an adapter that implements KnowledgeStoreProtocol
    using MongoDB as the document store backend.
    
    Args:
        **kwargs: Configuration passed to MongoDB adapter
        
    Returns:
        KnowledgeStoreProtocol adapter instance
        
    Raises:
        ImportError: If pymongo is not installed
    """
    try:
        # Lazy import - only when actually needed
        from .mongodb_adapter import MongoDBKnowledgeAdapter
        return MongoDBKnowledgeAdapter(**kwargs)
    except ImportError:
        raise ImportError(
            "pymongo is required for mongodb knowledge adapter. Install with: pip install pymongo"
        )


def create_chroma_knowledge_adapter(**kwargs) -> KnowledgeStoreProtocol:
    """
    Factory function to create ChromaDB knowledge adapter.
    
    Lazy imports chromadb and markitdown dependencies then creates an adapter
    that implements KnowledgeStoreProtocol using ChromaDB as the vector store backend.
    
    Args:
        **kwargs: Configuration passed to ChromaDB adapter
        
    Returns:
        KnowledgeStoreProtocol adapter instance
        
    Raises:
        ImportError: If chromadb or markitdown are not installed
    """
    try:
        import chromadb
        from markitdown import MarkItDown
    except ImportError:
        raise ImportError(
            "chromadb and markitdown are required for chroma knowledge adapter. "
            "Install with: pip install chromadb markitdown"
        )
    
    return ChromaKnowledgeAdapter(chromadb=chromadb, markitdown=MarkItDown(), **kwargs)


class ChromaKnowledgeAdapter:
    """
    Knowledge adapter that uses ChromaDB to implement KnowledgeStoreProtocol.
    
    This adapter replaces the hardcoded chromadb import in knowledge.py (lines 77-78).
    """

    reranks = False  # search() ignores a configured reranker
    
    def __init__(self, chromadb, markitdown, **kwargs):
        """Initialize ChromaDB knowledge adapter."""
        self.chromadb = chromadb
        self.markitdown = markitdown
        
        # Configuration
        config = kwargs.get("config", {})
        vector_config = config.get("vector_store", {}).get("config", {})
        
        # The configured embedder. Reading only OPENAI_EMBEDDING_MODEL here meant
        # an agent that had explicitly selected a local embedder still sent every
        # document and query to OpenAI -- silently, and with a 200 back.
        self._embedder = config.get("embedder") or {}

        collection_name = vector_config.get("collection_name", "praisonai_knowledge")
        if len(collection_name) < 3:  # Chroma takes no shorter name
            collection_name = f"{collection_name}_kb"
        persist_dir = vector_config.get("path") or _default_chroma_path()
        os.makedirs(persist_dir, exist_ok=True)
        
        # Initialize ChromaDB client.
        # ChromaDB's rust bindings can raise a pyo3 PanicException (a
        # BaseException, not Exception) on a corrupt/locked sqlite store; catch
        # BaseException and re-raise as a Python RuntimeError so callers stay
        # alive and get an actionable persist-path hint (issue #4376).
        try:
            self.client = chromadb.PersistentClient(
                path=persist_dir,
                settings=chromadb.config.Settings(anonymized_telemetry=False)
            )
        except (KeyboardInterrupt, SystemExit, GeneratorExit):
            # Interpreter control-flow signals must propagate untouched so a
            # Ctrl+C / interpreter shutdown is not masked as a backend failure.
            raise
        except BaseException as exc:
            raise RuntimeError(
                f"Chroma persist failed at {persist_dir!r} "
                f"({type(exc).__name__}: {exc}). Pass a fresh directory via "
                f"knowledge config vector_store.config.path."
            ) from exc
        
        # Initialize collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
        except Exception:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
    
    def _embedding_call(self):
        """Resolve (model, kwargs) for the configured embedder.

        Precedence: the embedder block the agent configured > the
        OPENAI_EMBEDDING_MODEL env var > OpenAI's default. Returns kwargs
        carrying api_base when the embedder points at a local server, so the
        request cannot escape to a remote provider.
        """
        # getattr, not attribute access: the adapter is legitimately built
        # without __init__ in places (and in tests), and an embedding call must
        # not die on a missing attribute -- it should fall back to the
        # environment default exactly as it did before the embedder was wired.
        block = getattr(self, "_embedder", None) or {}
        provider = (block.get("provider") or "").strip().lower()
        cfg = block.get("config") or {}
        model = cfg.get("model")
        if not model:
            return os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"), {}

        extra = {}
        base = (cfg.get("ollama_base_url") or cfg.get("openai_base_url")
                or cfg.get("api_base") or cfg.get("base_url"))
        if provider == "ollama":
            if not model.startswith("ollama/"):
                model = f"ollama/{model}"
            if base:
                extra["api_base"] = base.rstrip("/")
        elif base:
            extra["api_base"] = base.rstrip("/")
            extra.setdefault("api_key", cfg.get("api_key") or "local")
        return model, extra

    def search(self, query: str, *, user_id: Optional[str] = None, agent_id: Optional[str] = None,
               run_id: Optional[str] = None, limit: int = 10, filters: Optional[Dict[str, Any]] = None,
               **kwargs: Any):
        """Search for relevant content in ChromaDB."""
        from ..models import SearchResult, SearchResultItem
        from ..protocols import require_scope
        require_scope(user_id, agent_id, run_id, "search", backend="chroma")
        
        # Get embedding for query
        embedding_model, embedding_kwargs = self._embedding_call()
        try:
            from praisonaiagents.embedding import embedding
            result = embedding(query, model=embedding_model, **embedding_kwargs)
            query_embedding = result.embeddings[0] if result.embeddings else None
        except Exception as e:
            logger.warning(
                "Embedding failed for search query (model=%s): %s", embedding_model, e
            )
            query_embedding = None
        
        if query_embedding is None:
            return SearchResult(results=[])
        
        # Build where filters for scoped search
        where_filter = {}
        if user_id is not None:
            where_filter["user_id"] = user_id
        if agent_id is not None:
            where_filter["agent_id"] = agent_id
        if run_id is not None:
            where_filter["run_id"] = run_id
        
        # Merge with additional filters, but never let a caller-supplied filter
        # overwrite the tenant-scope constraint: filters={"user_id": "bob"} must
        # not widen an already-scoped query back onto another tenant's data
        # (issue #5319).
        if filters:
            for key, value in filters.items():
                if key in where_filter:
                    continue
                where_filter[key] = value
        
        # Search ChromaDB
        try:
            query_kwargs = {
                "query_embeddings": [query_embedding],
                "n_results": limit,
                "include": ["documents", "metadatas", "distances"]
            }
            
            # Add where filter if any conditions specified
            if where_filter:
                # ChromaDB validation expects exactly one condition in the where clause
                # When multiple conditions exist, use $and operator to combine them
                if len(where_filter) == 1:
                    query_kwargs["where"] = where_filter
                else:
                    # Convert multiple conditions to ChromaDB's $and format
                    and_conditions = [{k: v} for k, v in where_filter.items()]
                    query_kwargs["where"] = {"$and": and_conditions}
            
            response = self.collection.query(**query_kwargs)
            
            items = []
            if response["ids"]:
                for i in range(len(response["ids"][0])):
                    metadata = response["metadatas"][0][i] if "metadatas" in response else {}
                    # Ensure metadata is dict, never None (required by protocol)
                    metadata = metadata or {}
                    
                    score = 1.0 - (response["distances"][0][i] if "distances" in response else 0.0)
                    
                    items.append(SearchResultItem(
                        id=response["ids"][0][i],
                        text=response["documents"][0][i],
                        metadata=metadata,
                        score=score
                    ))
            
            return SearchResult(results=items)
            
        except Exception as e:
            # Log ChromaDB query errors for better debugging
            logger.warning(f"ChromaDB search failed: {e}")
            return SearchResult(results=[])
    
    def add(self, content: Any, *, user_id: Optional[str] = None, agent_id: Optional[str] = None,
            run_id: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None,
            **kwargs: Any):
        """Add content to ChromaDB."""
        from ..models import AddResult
        from ..protocols import require_scope
        require_scope(user_id, agent_id, run_id, "add", backend="chroma")
        
        # Convert content to string
        content_str = str(content)
        
        # Get embedding
        embedding_model, embedding_kwargs = self._embedding_call()
        embedding_error = None
        try:
            from praisonaiagents.embedding import embedding
            result = embedding(content_str, model=embedding_model, **embedding_kwargs)
            content_embedding = result.embeddings[0] if result.embeddings else None
        except Exception as e:
            logger.warning(
                "Embedding failed for add (model=%s): %s", embedding_model, e
            )
            embedding_error = e
            content_embedding = None
        
        if content_embedding is None:
            if embedding_error is not None:
                return AddResult(
                    success=False,
                    message=f"Failed to generate embedding (model={embedding_model}): {embedding_error}"
                )
            return AddResult(
                success=False,
                message=f"Failed to generate embedding (model={embedding_model})"
            )
        
        # Generate ID and store
        doc_id = uuid4().hex
        
        # Prepare metadata
        doc_metadata = metadata or {}
        if user_id:
            doc_metadata["user_id"] = user_id
        if agent_id:
            doc_metadata["agent_id"] = agent_id
        if run_id:
            doc_metadata["run_id"] = run_id
        
        try:
            self.collection.add(
                documents=[content_str],
                metadatas=[doc_metadata],
                ids=[doc_id],
                embeddings=[content_embedding]
            )
            
            return AddResult(success=True, id=doc_id)
            
        except Exception as e:
            return AddResult(success=False, message=str(e))
    
    def get(self, item_id: str, **kwargs: Any):
        """Get a specific item by ID from ChromaDB."""
        from ..models import SearchResultItem
        
        try:
            response = self.collection.get(
                ids=[item_id],
                include=["documents", "metadatas"]
            )
            
            if response["ids"] and len(response["ids"]) > 0:
                metadata = response["metadatas"][0] if "metadatas" in response else {}
                # Ensure metadata is dict, never None
                metadata = metadata or {}
                
                return SearchResultItem(
                    id=response["ids"][0],
                    text=response["documents"][0],
                    metadata=metadata,
                    score=1.0
                )
            
            return None
            
        except Exception:
            return None
    
    def get_all(self, *, user_id: Optional[str] = None, agent_id: Optional[str] = None,
                run_id: Optional[str] = None, limit: int = 100, **kwargs: Any):
        """Get all items from ChromaDB."""
        from ..models import SearchResult, SearchResultItem
        from ..protocols import require_scope
        require_scope(user_id, agent_id, run_id, "get_all", backend="chroma")
        
        try:
            # Filter in the store: reading the first ``limit`` rows of the whole
            # collection could miss every row of this scope.
            conditions = [
                {key: value} for key, value in
                (("user_id", user_id), ("agent_id", agent_id), ("run_id", run_id)) if value
            ]
            response = self.collection.get(
                where=conditions[0] if len(conditions) == 1 else {"$and": conditions},
                limit=limit,
                include=["documents", "metadatas"],
            )
            
            items = [
                SearchResultItem(id=item_id, text=text, metadata=metadata or {}, score=1.0)
                for item_id, text, metadata in zip(
                    response["ids"], response["documents"], response["metadatas"])
            ]
            
            return SearchResult(results=items)
            
        except Exception as e:
            logger.warning(f"ChromaDB get_all failed: {e}")
            return SearchResult(results=[], metadata={"error": str(e)})
    
    def update(self, item_id: str, content: Any, **kwargs: Any):
        """Update an item in place, keeping its id and scope.

        ``metadata`` replaces the stored metadata; without it, that is kept.
        """
        from ..models import AddResult
        
        try:
            from praisonaiagents.embedding import embedding
            stored = self.collection.get(ids=[item_id], include=["metadatas"])
            if not stored["ids"]:
                return AddResult(success=False, message=f"No item matched id {item_id}")

            # Embed first: a failure here must leave the stored item as it was.
            content_str = str(content)
            model, model_kwargs = self._embedding_call()
            embeddings = embedding(content_str, model=model, **model_kwargs).embeddings
            if not embeddings:
                return AddResult(success=False, message=f"Failed to generate embedding (model={model})")
            fields = {"documents": [content_str], "embeddings": [embeddings[0]]}
            metadata = kwargs.get("metadata")
            if metadata is not None:
                # Chroma merges metadata and drops keys set to None. The scope
                # ids are stored there too: leave them out, so they stay.
                scope = ("user_id", "agent_id", "run_id")
                removed = {k: None for k in stored["metadatas"][0] or {} if k not in metadata}
                changes = {k: v for k, v in {**removed, **metadata}.items() if k not in scope}
                if changes:  # Chroma refuses an empty dict
                    fields["metadatas"] = [changes]
            self.collection.update(ids=[item_id], **fields)
            return AddResult(success=True, id=item_id)
        except Exception as e:
            return AddResult(success=False, message=str(e))
    
    def delete(self, item_id: str, **kwargs: Any) -> bool:
        """Delete an item by ID from ChromaDB."""
        try:
            self.collection.delete(ids=[item_id])
            return True
        except Exception:
            return False
    
    def delete_all(self, *, user_id: Optional[str] = None, agent_id: Optional[str] = None,
                   run_id: Optional[str] = None, **kwargs: Any) -> bool:
        """Delete all items matching scope from ChromaDB.

        Enforces the same tenant-scope contract as the mem0 backend: an
        unscoped call raises ``ScopeRequiredError`` instead of silently wiping
        the entire (typically shared) collection.
        """
        from ..protocols import require_scope
        require_scope(user_id, agent_id, run_id, "delete_all", backend="chroma")
        try:
            # Select in the store: get_all() returns a limited number of items.
            scope = {"user_id": user_id, "agent_id": agent_id, "run_id": run_id}
            conditions = [{key: value} for key, value in scope.items() if value]
            self.collection.delete(
                where=conditions[0] if len(conditions) == 1 else {"$and": conditions}
            )
            return True
        except Exception:
            return False


def create_sqlite_knowledge_adapter(**kwargs) -> KnowledgeStoreProtocol:
    """
    Factory function to create SQLite knowledge adapter.
    
    Creates a lightweight SQLite-based knowledge adapter for core usage.
    
    Args:
        **kwargs: Configuration passed to SQLite adapter
        
    Returns:
        KnowledgeStoreProtocol adapter instance
    """
    return SQLiteKnowledgeAdapter(**kwargs)


class SQLiteKnowledgeAdapter:
    """
    Lightweight SQLite-based knowledge adapter implementing KnowledgeStoreProtocol.
    
    This provides a core adapter that doesn't require heavy dependencies.
    """

    reranks = False  # search() ignores a configured reranker
    
    def __init__(self, **kwargs):
        """Initialize SQLite knowledge adapter."""
        import sqlite3
        import json
        import threading
        
        # Knowledge passes the selected provider's settings through config.
        # Keep other providers' settings out of the SQLite fallback.
        vector_store = (kwargs.get("config") or {}).get("vector_store") or {}
        configured_path = None
        if vector_store.get("provider") == "sqlite":
            configured_path = (vector_store.get("config") or {}).get("db_path")
        self.db_path = kwargs.get("db_path")
        if self.db_path is None:
            self.db_path = configured_path or _default_sqlite_path()
        self._local = threading.local()
        self._lock = threading.Lock()
        
        # Initialize database
        self._init_db()
    
    def _init_db(self):
        """Initialize SQLite database."""
        conn = self._get_conn()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS knowledge (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                metadata TEXT,
                user_id TEXT,
                agent_id TEXT,
                run_id TEXT,
                created_at REAL
            )
        """)
        conn.commit()
    
    def _get_conn(self):
        """Get thread-local SQLite connection."""
        if not hasattr(self._local, 'conn'):
            import sqlite3
            self._local.conn = sqlite3.connect(self.db_path)
        return self._local.conn
    
    def search(self, query: str, *, user_id: Optional[str] = None, agent_id: Optional[str] = None,
               run_id: Optional[str] = None, limit: int = 10, filters: Optional[Dict[str, Any]] = None,
               **kwargs: Any):
        """Match a phrase or its keywords while keeping exact matches first."""
        from ..models import SearchResult, SearchResultItem
        from ..protocols import require_scope
        from ...storage.sqlite import _keyword_like_patterns
        import json
        
        require_scope(user_id, agent_id, run_id, "search", backend="sqlite")
        
        conn = self._get_conn()
        
        sql = "SELECT id, content, metadata, agent_id FROM knowledge WHERE 1=1"
        params = []
        
        if user_id:
            sql += " AND user_id = ?"
            params.append(user_id)
        if agent_id:
            sql += " AND agent_id = ?"
            params.append(agent_id)
        if run_id:
            sql += " AND run_id = ?"
            params.append(run_id)
        
        # Apply metadata filters against the stored JSON metadata column so a
        # filtered search returns the same subset chroma/mem0 already return
        # instead of silently discarding the filters (issue #5319).
        if filters:
            for key, value in filters.items():
                # Quote the key in the JSON path so a top-level metadata key that
                # itself contains dots (e.g. "source.type") is matched literally
                # instead of being interpreted as a nested path (issue #5319).
                escaped_key = key.replace('"', '""')
                sql += " AND json_extract(metadata, ?) = ?"
                params.append(f'$."{escaped_key}"')
                params.append(value)
        
        phrase = f"%{query}%"
        # Keep both reads on the same snapshot if another connection updates a
        # document between the phrase lookup and the keyword fallback.
        conn.execute("SAVEPOINT knowledge_search")
        try:
            rows = conn.execute(f"{sql} AND content LIKE ? ORDER BY rowid LIMIT ?", [*params, phrase, limit]).fetchall()
            remaining = limit if limit < 0 else limit - len(rows)
            if remaining:
                keywords = _keyword_like_patterns(query)[1:]
                if keywords:
                    match = " OR ".join(["content LIKE ?"] * len(keywords))
                    score = " + ".join(["(content LIKE ?)"] * len(keywords))
                    rows.extend(conn.execute(
                        f"{sql} AND content NOT LIKE ? AND ({match}) ORDER BY ({score}) DESC, rowid LIMIT ?",
                        [*params, phrase, *keywords, *keywords, remaining],
                    ).fetchall())
        finally:
            conn.execute("RELEASE knowledge_search")
        
        items = []
        for row in rows:
            metadata = json.loads(row[2] or "{}")
            if row[3]:
                metadata["agent_id"] = row[3]  # as in the Chroma and mem0 results
            items.append(SearchResultItem(
                id=row[0],
                text=row[1],
                metadata=metadata,
                score=1.0
            ))
        
        return SearchResult(results=items)
    
    def add(self, content: Any, *, user_id: Optional[str] = None, agent_id: Optional[str] = None,
            run_id: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None,
            **kwargs: Any):
        """Add content to SQLite."""
        from ..models import AddResult
        from ..protocols import require_scope
        import json
        import time
        
        require_scope(user_id, agent_id, run_id, "add", backend="sqlite")
        
        content_str = str(content)
        doc_id = uuid4().hex
        metadata_json = json.dumps(metadata or {})
        
        try:
            conn = self._get_conn()
            conn.execute(
                "INSERT INTO knowledge (id, content, metadata, user_id, agent_id, run_id, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (doc_id, content_str, metadata_json, user_id, agent_id, run_id, time.time())
            )
            conn.commit()
            
            return AddResult(success=True, id=doc_id)
            
        except Exception as e:
            return AddResult(success=False, message=str(e))
    
    def get(self, item_id: str, **kwargs: Any):
        """Get a specific item by ID from SQLite."""
        from ..models import SearchResultItem
        import json
        
        conn = self._get_conn()
        cursor = conn.execute("SELECT id, content, metadata FROM knowledge WHERE id = ?", (item_id,))
        row = cursor.fetchone()
        
        if row:
            metadata = json.loads(row[2] or "{}")
            return SearchResultItem(
                id=row[0],
                text=row[1],
                metadata=metadata,
                score=1.0
            )
        
        return None
    
    def get_all(self, *, user_id: Optional[str] = None, agent_id: Optional[str] = None,
                run_id: Optional[str] = None, limit: int = 100, **kwargs: Any):
        """Get all items from SQLite."""
        from ..models import SearchResult, SearchResultItem
        from ..protocols import require_scope
        import json
        
        require_scope(user_id, agent_id, run_id, "get_all", backend="sqlite")
        
        conn = self._get_conn()
        
        # Build query with filters
        sql = "SELECT id, content, metadata, user_id, agent_id, run_id FROM knowledge WHERE 1=1"
        params = []
        
        if user_id:
            sql += " AND user_id = ?"
            params.append(user_id)
        if agent_id:
            sql += " AND agent_id = ?"
            params.append(agent_id)
        if run_id:
            sql += " AND run_id = ?"
            params.append(run_id)
        
        sql += " LIMIT ?"
        params.append(limit)
        
        cursor = conn.execute(sql, params)
        rows = cursor.fetchall()
        
        items = []
        for row in rows:
            metadata = json.loads(row[2] or "{}")
            owner = zip(("user_id", "agent_id", "run_id"), row[3:])
            metadata.update({key: value for key, value in owner if value})  # as Chroma does
            items.append(SearchResultItem(
                id=row[0],
                text=row[1],
                metadata=metadata,
                score=1.0
            ))
        
        return SearchResult(results=items)
    
    def update(self, item_id: str, content: Any, **kwargs: Any):
        """Update an existing item in SQLite, keeping its metadata unless given."""
        from ..models import AddResult
        import json
        
        content_str = str(content)
        metadata = kwargs.get("metadata")
        metadata_json = None if metadata is None else json.dumps(metadata)
        
        try:
            conn = self._get_conn()
            cursor = conn.execute(
                "UPDATE knowledge SET content = ?, metadata = COALESCE(?, metadata) WHERE id = ?",
                (content_str, metadata_json, item_id)
            )
            conn.commit()
            if cursor.rowcount == 0:
                return AddResult(success=False, message=f"No item matched id {item_id}")
            
            return AddResult(success=True, id=item_id)
            
        except Exception as e:
            return AddResult(success=False, message=str(e))
    
    def delete(self, item_id: str, **kwargs: Any) -> bool:
        """Delete an item by ID from SQLite."""
        try:
            conn = self._get_conn()
            conn.execute("DELETE FROM knowledge WHERE id = ?", (item_id,))
            conn.commit()
            return True
        except Exception:
            return False
    
    def delete_all(self, *, user_id: Optional[str] = None, agent_id: Optional[str] = None,
                   run_id: Optional[str] = None, **kwargs: Any) -> bool:
        """Delete all items matching scope from SQLite.

        Enforces the same tenant-scope contract as the mem0 backend: an
        unscoped call raises ``ScopeRequiredError`` instead of silently
        deleting every tenant's rows from the (typically shared) store.
        """
        from ..protocols import require_scope
        require_scope(user_id, agent_id, run_id, "delete_all", backend="sqlite")
        try:
            conn = self._get_conn()

            # Delete with filters (at least one scope guaranteed by require_scope)
            sql = "DELETE FROM knowledge WHERE 1=1"
            params = []

            if user_id:
                sql += " AND user_id = ?"
                params.append(user_id)
            if agent_id:
                sql += " AND agent_id = ?"
                params.append(agent_id)
            if run_id:
                sql += " AND run_id = ?"
                params.append(run_id)

            conn.execute(sql, params)
            conn.commit()
            return True

        except Exception:
            return False