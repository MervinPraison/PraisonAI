"""
Couchbase implementation of KnowledgeStore.

Requires: couchbase
Install: pip install couchbase
"""

import logging
import uuid
from typing import Any, Dict, List, Optional

from .base import COUCHBASE_NAME_RE, KnowledgeStore, KnowledgeDocument, validate_identifier, refuse_filters

logger = logging.getLogger(__name__)


class CouchbaseKnowledgeStore(KnowledgeStore):
    """
    Couchbase vector store for knowledge/RAG.
    
    Uses Couchbase's vector search capabilities.
    
    Example:
        store = CouchbaseKnowledgeStore(
            connection_string="couchbase://localhost",
            username="admin",
            password="password",
            bucket_name="praisonai"
        )
    """
    
    def __init__(
        self,
        connection_string: str = "couchbase://localhost",
        username: str = "Administrator",
        password: str = "",
        bucket_name: str = "praisonai",
        scope_name: str = "_default",
        collection_name: str = "vectors",
        index_name: str = "vector_index",
        vector_field: str = "embedding",
        text_field: str = "content",
        embedding_dim: int = 1536,
    ):
        """
        Initialize Couchbase knowledge store.
        
        Args:
            connection_string: Couchbase connection string
            username: Couchbase username
            password: Couchbase password
            bucket_name: Bucket name
            scope_name: Scope name
            collection_name: Collection name
            index_name: Vector search index name
            vector_field: Field name for embeddings
            text_field: Field name for text content
            embedding_dim: Embedding dimension
        """
        # Interpolated into N1QL (``count``, ``delete_collection``): keyspace
        # names cannot be bound as parameters.
        for value, label in ((bucket_name, "bucket_name"), (scope_name, "scope_name"),
                             (collection_name, "collection_name")):
            validate_identifier(value, label, pattern=COUCHBASE_NAME_RE)
        self.connection_string = connection_string
        self.username = username
        self.password = password
        self.bucket_name = bucket_name
        self.scope_name = scope_name
        self.collection_name = collection_name
        self.index_name = index_name
        self.vector_field = vector_field
        self.text_field = text_field
        self.embedding_dim = embedding_dim
        
        self._cluster = None
        self._bucket = None
        self._collection = None
        self._initialized = False
    
    def _init_client(self):
        """Initialize Couchbase client lazily."""
        if self._initialized:
            return
        
        try:
            from couchbase.cluster import Cluster
            from couchbase.options import ClusterOptions
            from couchbase.auth import PasswordAuthenticator
            from datetime import timedelta
        except ImportError:
            raise ImportError(
                "couchbase is required for Couchbase support. "
                "Install with: pip install couchbase"
            )
        
        auth = PasswordAuthenticator(self.username, self.password)
        options = ClusterOptions(auth)
        
        cluster = Cluster(self.connection_string, options)
        try:
            cluster.wait_until_ready(timedelta(seconds=10))
            bucket = cluster.bucket(self.bucket_name)
            scope = bucket.scope(self.scope_name)
            collection = scope.collection(self.collection_name)
        except Exception:
            try:
                cluster.close()
            except Exception as close_err:
                logger.debug("Failed to close Couchbase cluster after init failure: %s", close_err)
            raise
        
        self._cluster = cluster
        self._bucket = bucket
        self._collection = collection
        self._initialized = True
    
    def _to_document(
        self,
        doc_id: str,
        doc_data: Dict[str, Any],
        *,
        include_embedding: bool = False,
        score: Optional[float] = None,
    ) -> KnowledgeDocument:
        """Build a KnowledgeDocument from a stored Couchbase JSON dict."""
        raw_meta = doc_data.get("metadata")
        metadata = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        if score is not None:
            metadata["score"] = score
        return KnowledgeDocument(
            id=doc_id,
            content=doc_data.get(self.text_field, ""),
            embedding=doc_data.get(self.vector_field) if include_embedding else None,
            metadata=metadata,
            content_hash=doc_data.get("content_hash"),
            created_at=doc_data.get("created_at", 0),
        )
    
    def _query_rows(self, query: str):
        """Execute a N1QL query and return an iterable over its rows."""
        result = self._cluster.query(query)
        rows = getattr(result, "rows", None)
        return rows() if callable(rows) else result
    
    def _write(
        self,
        documents: List[KnowledgeDocument],
        embeddings: Optional[List[List[float]]],
        action: str,
    ) -> List[str]:
        """Insert or upsert documents and return the ids that were written."""
        self._init_client()
        
        ids = []
        for i, doc in enumerate(documents):
            doc_id = doc.id or str(uuid.uuid4())
            
            data: Dict[str, Any] = {
                self.text_field: doc.content,
                "metadata": doc.metadata or {},
                "content_hash": doc.content_hash,
                "created_at": doc.created_at,
            }
            
            embedding = (
                embeddings[i]
                if embeddings is not None and i < len(embeddings)
                else doc.embedding
            )
            if embedding is not None:
                data[self.vector_field] = embedding
            
            try:
                if action == "insert":
                    self._collection.insert(doc_id, data)
                else:
                    self._collection.upsert(doc_id, data)
                ids.append(doc_id)
            except Exception as e:
                logger.warning(f"Failed to {action} {doc_id}: {e}")
        
        return ids
    
    def insert(
        self,
        collection: str,
        documents: List[KnowledgeDocument],
        embeddings: Optional[List[List[float]]] = None,
    ) -> List[str]:
        """Insert documents into the store."""
        return self._write(documents, embeddings, "insert")
    
    def upsert(
        self,
        collection: str,
        documents: List[KnowledgeDocument],
        embeddings: Optional[List[List[float]]] = None,
    ) -> List[str]:
        """Insert or update documents in the store."""
        return self._write(documents, embeddings, "upsert")
    
    def search(
        self,
        collection: str,
        query_embedding: List[float],
        limit: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None,
    ) -> List[KnowledgeDocument]:
        """Search for similar documents using vector search."""
        refuse_filters(filters, "Couchbase", "search")
        if limit <= 0:
            return []
        self._init_client()
        
        try:
            from couchbase.options import SearchOptions
            from couchbase.search import SearchRequest
            from couchbase.vector_search import VectorQuery, VectorSearch
        except ImportError:
            logger.warning("Vector search not available in this Couchbase version")
            return []
        
        vector_query = VectorQuery(
            self.vector_field,
            query_embedding,
            num_candidates=max(limit * 2, 1),
        )
        
        search_req = SearchRequest.create(VectorSearch.from_vector_query(vector_query))
        
        try:
            scope = self._bucket.scope(self.scope_name)
            result = scope.search(
                self.index_name,
                search_req,
                SearchOptions(limit=limit),
            )
            
            documents = []
            for row in result.rows():
                doc_id = row.id
                score = getattr(row, "score", None)
                if score_threshold is not None and score is not None and score < score_threshold:
                    continue
                try:
                    doc_data = self._collection.get(doc_id).content_as[dict]
                    documents.append(self._to_document(doc_id, doc_data, score=score))
                except Exception as e:
                    logger.warning(f"Failed to fetch document {doc_id}: {e}")
            
            return documents
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []
    
    def delete(
        self,
        collection: str,
        ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Delete documents by ID."""
        refuse_filters(filters, "Couchbase", "delete")
        if not ids:
            return 0
        self._init_client()
        
        count = 0
        for doc_id in ids:
            try:
                self._collection.remove(doc_id)
                count += 1
            except Exception as e:
                logger.warning(f"Failed to delete {doc_id}: {e}")
        
        return count
    
    def get(
        self,
        collection: str,
        ids: List[str],
    ) -> List[KnowledgeDocument]:
        """Get documents by ID."""
        if not ids:
            return []
        self._init_client()
        
        documents = []
        for doc_id in ids:
            try:
                doc_data = self._collection.get(doc_id).content_as[dict]
                documents.append(self._to_document(doc_id, doc_data, include_embedding=True))
            except Exception as e:
                logger.warning(f"Failed to get {doc_id}: {e}")
        
        return documents
    
    def count(self, collection: str) -> int:
        """Count documents in collection."""
        self._init_client()
        
        try:
            query = f"SELECT COUNT(*) as count FROM `{self.bucket_name}`.`{self.scope_name}`.`{self.collection_name}`"
            for row in self._query_rows(query):
                return int(row.get("count", 0))
        except Exception as e:
            logger.error(f"Count query failed: {e}")
        
        return 0
    
    def create_collection(
        self,
        name: str,
        dimension: int = 1536,
        distance: str = "cosine",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Create collection (Couchbase collections are pre-created)."""
        self._init_client()
    
    def collection_exists(self, name: str) -> bool:
        """Check if a collection exists in the bucket."""
        self._init_client()
        
        try:
            scopes = self._bucket.collections().get_all_scopes()
            for scope in scopes:
                for coll in scope.collections:
                    if f"{scope.name}.{coll.name}" == name or (
                        scope.name == self.scope_name and coll.name == name
                    ):
                        return True
            return False
        except Exception as e:
            logger.warning(f"Failed to check collection {name}: {e}")
            return False
    
    def delete_collection(self, name: str) -> bool:
        """Delete all documents in collection."""
        self._init_client()
        
        try:
            query = f"DELETE FROM `{self.bucket_name}`.`{self.scope_name}`.`{self.collection_name}`"
            for _ in self._query_rows(query):
                pass
            return True
        except Exception as e:
            logger.error(f"Delete collection failed: {e}")
            return False
    
    def list_collections(self) -> List[str]:
        """List available collections."""
        self._init_client()
        
        try:
            collections = self._bucket.collections().get_all_scopes()
            result = []
            for scope in collections:
                for coll in scope.collections:
                    result.append(f"{scope.name}.{coll.name}")
            return result
        except Exception as e:
            logger.error(f"List collections failed: {e}")
            return []
    
    def close(self) -> None:
        """Close the connection."""
        if self._cluster:
            self._cluster.close()
        self._cluster = None
        self._bucket = None
        self._collection = None
        self._initialized = False
