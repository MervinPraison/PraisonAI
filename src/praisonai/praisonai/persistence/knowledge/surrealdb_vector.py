"""
SurrealDB Vector implementation of KnowledgeStore.

Requires: surrealdb
Install: pip install "surrealdb>=1.0.8,<4"
"""

import logging
from typing import Any, Dict, List, Optional

from .. import _surrealdb
from .base import KnowledgeStore, KnowledgeDocument, validate_dimension, validate_identifier, refuse_filters

logger = logging.getLogger(__name__)


class SurrealDBVectorKnowledgeStore(KnowledgeStore):
    """
    SurrealDB vector store for knowledge/RAG.
    
    Uses SurrealDB's vector capabilities.
    
    Example:
        store = SurrealDBVectorKnowledgeStore(
            url="ws://localhost:8000/rpc",
            namespace="praisonai",
            database="vectors"
        )
    """
    
    def __init__(
        self,
        url: str = "ws://localhost:8000/rpc",
        namespace: str = "praisonai",
        database: str = "vectors",
        username: str | None = None,
        password: str | None = None,
        embedding_dim: int = 1536,
    ):
        """
        Initialize SurrealDB Vector store.
        
        Args:
            url: SurrealDB WebSocket URL
            namespace: SurrealDB namespace
            database: SurrealDB database
            username: Authentication username (required for security)
            password: Authentication password (required for security)
            embedding_dim: Embedding dimension
            
        Raises:
            ValueError: If username or password is None (default credentials not allowed)
        """
        if username is None or password is None:
            raise ValueError(
                "SurrealDB username and password must be provided explicitly. "
                "Default credentials are not allowed for security reasons."
            )
        
        self.url = url
        self.namespace = namespace
        self.database = database
        self.username = username
        self.password = password
        self.embedding_dim = embedding_dim
        
        self._client = None
        self._initialized = False
    
    def _init_client(self):
        """Initialize SurrealDB client lazily."""
        if self._initialized:
            return
        
        try:
            import surrealdb  # noqa: F401
        except ImportError:
            raise ImportError(
                f"surrealdb is required for SurrealDB Vector support. {_surrealdb.INSTALL_HINT}"
            )
        
        self._client = _surrealdb.connect(
            self.url, self.namespace, self.database, self.username, self.password
        )
        self._initialized = True
    
    def _query(self, statement: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """Run one statement and return its rows, or a dict for ``INFO``."""
        return _surrealdb.run(self._client, statement, params)
    
    def _write(self, verb: str, collection: str, documents: List[KnowledgeDocument]) -> List[str]:
        """Write documents with CREATE or UPSERT and return the IDs that were written."""
        self._init_client()
        
        # Validate collection name to prevent SQL injection
        validate_identifier(collection, "collection")
        
        ids = []
        for doc in documents:
            record = {
                "content": doc.content,
                "embedding": doc.embedding,
                "metadata": doc.metadata or {},
                "content_hash": doc.content_hash,
                "created_at": doc.created_at,
            }
            
            try:
                self._query(
                    f"{verb} $record CONTENT $data",
                    {"record": _surrealdb.record_id(collection, doc.id), "data": record},
                )
                ids.append(doc.id)
            except Exception as e:
                logger.warning(f"Failed to {verb.lower()} document {doc.id}: {e}")
        
        return ids
    
    @staticmethod
    def _document(row: Dict[str, Any], metadata: Optional[Dict[str, Any]]) -> KnowledgeDocument:
        """Build a document from a row."""
        return KnowledgeDocument(
            id=row["id"],
            content=row.get("content", ""),
            embedding=row.get("embedding"),
            metadata=metadata,
            content_hash=row.get("content_hash"),
            created_at=row.get("created_at", 0)
        )
    
    def create_collection(
        self,
        name: str,
        dimension: int = 1536,
        distance: str = "cosine",
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Create a collection, which is a SurrealDB table."""
        self._init_client()
        
        # Validate collection name to prevent SQL injection
        validate_identifier(name, "collection name")
        
        try:
            self._query(f"DEFINE TABLE IF NOT EXISTS {name} SCHEMALESS")
        except Exception as e:  # an old server: the first insert creates the table
            logger.warning(f"Table {name} was not defined: {e}")
    
    def delete_collection(self, name: str) -> bool:
        """Delete a collection."""
        self._init_client()
        
        # Validate collection name to prevent SQL injection
        validate_identifier(name, "collection name")
        
        try:
            self._query(f"REMOVE TABLE {name}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete collection {name}: {e}")
            return False
    
    def collection_exists(self, name: str) -> bool:
        """Check if collection exists."""
        self._init_client()
        
        # Validate collection name to prevent SQL injection
        validate_identifier(name, "collection name")
        
        # INFO FOR TABLE also answers for a table that does not exist
        return name in self.list_collections()
    
    def list_collections(self) -> List[str]:
        """List all collections."""
        self._init_client()
        try:
            return list(self._query("INFO FOR DB").get("tables", {}))
        except Exception as e:
            logger.error(f"Failed to list collections: {e}")
            return []
    
    def insert(
        self,
        collection: str,
        documents: List[KnowledgeDocument]
    ) -> List[str]:
        """Insert documents."""
        return self._write("CREATE", collection, documents)
    
    def upsert(
        self,
        collection: str,
        documents: List[KnowledgeDocument]
    ) -> List[str]:
        """Upsert documents."""
        return self._write("UPSERT", collection, documents)
    
    def search(
        self,
        collection: str,
        query_embedding: List[float],
        limit: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None
    ) -> List[KnowledgeDocument]:
        """Search for similar documents using vector search."""
        refuse_filters(filters, "SurrealDB", "search")
        self._init_client()
        
        # Validate collection name to prevent SQL injection
        validate_identifier(collection, "collection")
        
        # SurrealDB vector search query
        # Values written into the query text: numbers only.
        embedding_str = str([float(x) for x in query_embedding])
        limit = validate_dimension(limit, name="limit")
        query = f"""
            SELECT *, vector::similarity::cosine(embedding, {embedding_str}) AS score
            FROM {collection}
            ORDER BY score DESC
            LIMIT {limit}
        """
        
        try:
            documents = []
            for row in _surrealdb.plain_rows(self._query(query)):
                score = row.get("score", 0)
                if score_threshold and score < score_threshold:
                    continue
                documents.append(self._document(row, {**(row.get("metadata") or {}), "score": score}))
            
            return documents
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []
    
    def get(
        self,
        collection: str,
        ids: List[str]
    ) -> List[KnowledgeDocument]:
        """Get documents by IDs."""
        # Validate collection name to prevent SQL injection
        validate_identifier(collection, "collection")

        self._init_client()
        
        documents = []
        for doc_id in ids:
            try:
                rows = self._query("SELECT * FROM $record", {"record": _surrealdb.record_id(collection, doc_id)})
                for row in _surrealdb.plain_rows(rows):
                    documents.append(self._document(row, row.get("metadata")))
            except Exception as e:
                logger.warning(f"Failed to get document {doc_id}: {e}")
        
        return documents
    
    def delete(
        self,
        collection: str,
        ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> int:
        """Delete documents by IDs. No IDs delete nothing; delete_collection() removes everything."""
        # Validate collection name to prevent SQL injection
        validate_identifier(collection, "collection")
        refuse_filters(filters, "SurrealDB", "delete")
        if not ids:
            return 0
        self._init_client()
        
        count = 0
        for doc_id in ids:
            try:
                # RETURN BEFORE gives the deleted row, or nothing if there was none
                count += len(self._query(
                    "DELETE $record RETURN BEFORE", {"record": _surrealdb.record_id(collection, doc_id)}
                ))
            except Exception as e:
                logger.warning(f"Failed to delete {doc_id}: {e}")
        
        return count
    
    def count(self, collection: str) -> int:
        """Count documents."""
        self._init_client()
        
        # Validate collection name to prevent SQL injection
        validate_identifier(collection, "collection")
        
        try:
            rows = self._query(f"SELECT count() FROM {collection} GROUP ALL")
            return rows[0].get("count", 0) if rows else 0
        except Exception as e:
            logger.error(f"Count failed: {e}")
            return 0
    
    def close(self) -> None:
        """Close the connection."""
        if self._client:
            _surrealdb.close(self._client)
            self._client = None
            self._initialized = False
