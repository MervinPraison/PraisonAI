"""
Redis Vector implementation of KnowledgeStore.

Requires: redis
Install: pip install redis
"""

import json
import logging
import struct
from typing import Any, Dict, List, Optional

from .base import (
    KnowledgeStore,
    KnowledgeDocument,
    metadata_from_text,
    metadata_to_text,
    refuse_filters,
    validate_dimension,
)

logger = logging.getLogger(__name__)


def _to_float32_bytes(vector: List[float]) -> bytes:
    """The bytes that a FLOAT32 vector field of Redis holds."""
    return struct.pack(f"{len(vector)}f", *vector)


class RedisVectorKnowledgeStore(KnowledgeStore):
    """
    Redis-based knowledge store using RediSearch for vector search.
    
    Requires Redis Stack or Redis with RediSearch module.
    
    Example:
        store = RedisVectorKnowledgeStore(
            url="redis://localhost:6379"
        )
    """
    
    def __init__(
        self,
        url: Optional[str] = None,
        host: str = "localhost",
        port: int = 6379,
        password: Optional[str] = None,
        prefix: str = "praison:vec:",
    ):
        try:
            import redis
            from redis.commands.search.field import VectorField, TextField, NumericField
            from redis.commands.search.query import Query
            try:
                from redis.commands.search.index_definition import IndexDefinition, IndexType
            except ImportError:  # redis 5 and older
                from redis.commands.search.indexDefinition import IndexDefinition, IndexType
        except ImportError:
            raise ImportError(
                "redis is required for Redis Vector support. "
                "Install with: pip install redis"
            )
        
        self._redis = redis
        self._VectorField = VectorField
        self._TextField = TextField
        self._NumericField = NumericField
        self._IndexDefinition = IndexDefinition
        self._IndexType = IndexType
        self._Query = Query
        
        self.prefix = prefix
        
        # redis 8.0 speaks RESP3 by default and then finds no rows in a search
        # reply that is not decoded; RESP2 is read by every version.
        options = {"decode_responses": False, "protocol": 2}
        if url:
            self._client = redis.from_url(url, **options)
        else:
            self._client = redis.Redis(host=host, port=port, password=password, **options)
        
        self._client.ping()
        logger.info(f"Connected to Redis at {url or f'{host}:{port}'}")
    
    def _index_name(self, collection: str) -> str:
        return f"{self.prefix}{collection}:idx"
    
    def _doc_key(self, collection: str, doc_id: str) -> str:
        return f"{self.prefix}{collection}:{doc_id}"
    
    def create_collection(
        self,
        name: str,
        dimension: int,
        distance: str = "cosine",
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Create a new index."""
        index_name = self._index_name(name)
        
        distance_map = {"cosine": "COSINE", "euclidean": "L2", "dot": "IP"}
        
        schema = (
            self._TextField("content"),
            self._TextField("content_hash"),
            self._NumericField("created_at"),
            self._VectorField(
                "embedding",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": dimension,
                    "DISTANCE_METRIC": distance_map.get(distance, "COSINE"),
                }
            ),
        )
        
        definition = self._IndexDefinition(
            prefix=[f"{self.prefix}{name}:"],
            index_type=self._IndexType.HASH,
        )
        
        try:
            self._client.ft(index_name).create_index(schema, definition=definition)
            logger.info(f"Created Redis index: {index_name}")
        except Exception as e:
            if "Index already exists" not in str(e):
                raise
    
    def delete_collection(self, name: str) -> bool:
        """Delete an index and all documents."""
        index_name = self._index_name(name)
        try:
            self._client.ft(index_name).dropindex(delete_documents=True)
            return True
        except Exception as e:
            logger.warning(f"Failed to delete index {index_name}: {e}")
            return False
    
    def collection_exists(self, name: str) -> bool:
        """Check if an index exists."""
        index_name = self._index_name(name)
        try:
            self._client.ft(index_name).info()
            return True
        except Exception:
            return False
    
    def list_collections(self) -> List[str]:
        """List all collections."""
        try:
            indexes = self._client.execute_command("FT._LIST")
            prefix = f"{self.prefix}"
            return [
                idx.decode().replace(prefix, "").replace(":idx", "")
                for idx in indexes
                if idx.decode().startswith(prefix)
            ]
        except Exception:
            return []
    
    def insert(
        self,
        collection: str,
        documents: List[KnowledgeDocument]
    ) -> List[str]:
        """Insert documents."""
        ids = []
        pipe = self._client.pipeline()
        
        for doc in documents:
            if doc.embedding is None:
                raise ValueError(f"Document {doc.id} has no embedding")
            
            key = self._doc_key(collection, doc.id)
            embedding_bytes = _to_float32_bytes(doc.embedding)
            
            pipe.hset(key, mapping={
                "content": doc.content,
                "content_hash": doc.content_hash or "",
                "created_at": doc.created_at,
                "metadata": metadata_to_text(doc.metadata),
                "embedding": embedding_bytes,
            })
            ids.append(doc.id)
        
        pipe.execute()
        return ids
    
    def upsert(
        self,
        collection: str,
        documents: List[KnowledgeDocument]
    ) -> List[str]:
        """Insert or update documents."""
        return self.insert(collection, documents)
    
    def search(
        self,
        collection: str,
        query_embedding: List[float],
        limit: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None
    ) -> List[KnowledgeDocument]:
        """Search for similar documents."""
        refuse_filters(filters, "Redis", "search")
        index_name = self._index_name(collection)
        query_bytes = _to_float32_bytes(query_embedding)
        
        limit = validate_dimension(limit, name="limit")  # written into the KNN clause
        query_str = f"*=>[KNN {limit} @embedding $vec AS score]"
        
        query = (
            self._Query(query_str)
            .return_fields("content", "content_hash", "created_at", "metadata", "score")
            .sort_by("score")
            .dialect(2)
            .paging(0, limit)  # without this Redis returns ten rows at most
        )
        
        results = self._client.ft(index_name).search(
            query, query_params={"vec": query_bytes}
        )
        
        documents = []
        key_prefix = self._doc_key(collection, "")
        for doc in results.docs:
            score = float(doc.score) if hasattr(doc, "score") else 0
            # Redis returns distance, convert to similarity for cosine
            similarity = 1 - score
            
            if score_threshold and similarity < score_threshold:
                continue
            
            doc_id = doc.id.decode() if isinstance(doc.id, bytes) else doc.id
            doc_id = doc_id.removeprefix(key_prefix)
            
            knowledge_doc = KnowledgeDocument(
                id=doc_id,
                content=doc.content.decode() if isinstance(doc.content, bytes) else doc.content,
                embedding=None,
                metadata=metadata_from_text(getattr(doc, "metadata", None)),
                content_hash=doc.content_hash.decode() if isinstance(doc.content_hash, bytes) else doc.content_hash,
                created_at=float(doc.created_at) if doc.created_at else 0,
            )
            documents.append(knowledge_doc)
        
        return documents
    
    def get(
        self,
        collection: str,
        ids: List[str]
    ) -> List[KnowledgeDocument]:
        """Get documents by IDs."""
        documents = []
        for doc_id in ids:
            key = self._doc_key(collection, doc_id)
            data = self._client.hgetall(key)
            
            if data:
                embedding = None
                if b"embedding" in data:
                    raw = data[b"embedding"]
                    embedding = list(struct.unpack(f"{len(raw) // 4}f", raw))
                
                doc = KnowledgeDocument(
                    id=doc_id,
                    content=data.get(b"content", b"").decode(),
                    embedding=embedding,
                    metadata=metadata_from_text(data.get(b"metadata")),
                    content_hash=data.get(b"content_hash", b"").decode(),
                    created_at=float(data.get(b"created_at", 0)),
                )
                documents.append(doc)
        
        return documents
    
    def delete(
        self,
        collection: str,
        ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> int:
        """Delete documents."""
        refuse_filters(filters, "Redis", "delete")
        if ids:
            pipe = self._client.pipeline()
            for doc_id in ids:
                key = self._doc_key(collection, doc_id)
                pipe.delete(key)
            pipe.execute()
            return len(ids)
        return 0
    
    def count(self, collection: str) -> int:
        """Count documents."""
        index_name = self._index_name(collection)
        try:
            info = self._client.ft(index_name).info()
            return int(info.get("num_docs", 0))
        except Exception:
            return 0
    
    def close(self) -> None:
        """Close the store."""
        if self._client:
            self._client.close()
