"""
Base interfaces for KnowledgeStore.

KnowledgeStore handles vector embeddings and semantic search for RAG.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import json
import re
import time
import uuid
import hashlib


_IDENTIFIER_RE = re.compile(r'^[a-zA-Z0-9_]+$')


# Couchbase bucket/scope/collection names: letters, digits, ``_ . % -``. None of
# these can leave the backtick-quoted keyspace path in a N1QL statement.
COUCHBASE_NAME_RE = re.compile(r'^[A-Za-z0-9_.%-]+$')


def validate_identifier(value: str, name: str = "identifier", *, pattern: "re.Pattern[str]" = _IDENTIFIER_RE) -> str:
    """Validate that ``value`` is safe for use as a SQL/CQL identifier.

    Knowledge-store backends interpolate collection names directly into
    DDL/DML (``CREATE TABLE``, ``DROP TABLE``, ``SELECT ... FROM`` etc.)
    because identifiers cannot be parameterized. We therefore restrict
    such values to ``[A-Za-z0-9_]+`` so attacker-controlled input cannot
    smuggle additional statements (CWE-89/CWE-943).

    Mirrors :func:`praisonai.persistence.conversation.base.validate_identifier`
    so both stacks share the same allowlist.
    """
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(
            f"{name} must be non-empty and match {pattern.pattern}"
        )
    return value


def validate_dimension(dimension: int, *, name: str = "dimension", max_dim: int = 65536) -> int:
    """Ensure vector dimensions are safe positive integers for DDL interpolation."""
    if isinstance(dimension, bool) or not isinstance(dimension, int):
        raise ValueError(f"{name} must be a positive integer")
    if dimension < 1 or dimension > max_dim:
        raise ValueError(f"{name} must be between 1 and {max_dim}")
    return dimension


def refuse_filters(filters: Optional[Dict[str, Any]], store: str, action: str) -> None:
    """Raise when ``filters`` is given to a store that cannot apply it to ``action``."""
    if filters:
        raise NotImplementedError(
            f"The {store} store cannot apply filters to a {action}. Keep separate "
            f"data in separate collections, use a store that filters, such as Chroma, "
            f"Qdrant or LanceDB, or leave filters out."
        )


def refuse_ids_with_filters(ids: Optional[List[str]], filters: Optional[Dict[str, Any]]) -> None:
    """Raise when a delete names ids and filters, for a store that applies only one of them."""
    if ids is not None and filters:  # an empty list means "none of them"
        raise ValueError("delete() takes ids or filters, not both")


def metadata_to_text(metadata: Optional[Dict[str, Any]]) -> str:
    """Write document metadata as JSON text, for stores that keep it in one text field.

    Values that JSON does not know, such as dates, are written as their ``str``.
    """
    return json.dumps(metadata or {}, default=str)


def metadata_from_text(value: Any) -> Dict[str, Any]:
    """Read what :func:`metadata_to_text` wrote.

    Returns ``{}`` when the field is missing, empty or not a JSON object, as in
    documents that were saved before the store kept metadata.
    """
    if not isinstance(value, (str, bytes)) or not value:
        return {}
    try:
        metadata = json.loads(value)
    except ValueError:
        return {}
    return metadata if isinstance(metadata, dict) else {}


@dataclass
class KnowledgeDocument:
    """A document with vector embedding for semantic search."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: str = ""
    embedding: Optional[List[float]] = None
    metadata: Optional[Dict[str, Any]] = None
    content_hash: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    
    def __post_init__(self):
        if self.content and not self.content_hash:
            self.content_hash = hashlib.sha256(self.content.encode()).hexdigest()[:16]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "embedding": self.embedding,
            "metadata": self.metadata,
            "content_hash": self.content_hash,
            "created_at": self.created_at,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KnowledgeDocument":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class KnowledgeStore(ABC):
    """
    Abstract base class for vector/knowledge persistence.
    
    Implementations handle document storage and semantic search for different backends:
    - Qdrant, Pinecone, ChromaDB, Weaviate (dedicated vector DBs)
    - LanceDB, Milvus (embedded/distributed vector DBs)
    - PGVector, Redis, Cassandra, ClickHouse (vector extensions)
    """
    
    @abstractmethod
    def create_collection(
        self, 
        name: str, 
        dimension: int,
        distance: str = "cosine",
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Create a new collection/index for vectors."""
        raise NotImplementedError
    
    @abstractmethod
    def delete_collection(self, name: str) -> bool:
        """Delete a collection and all its documents."""
        raise NotImplementedError
    
    @abstractmethod
    def collection_exists(self, name: str) -> bool:
        """Check if a collection exists."""
        raise NotImplementedError
    
    @abstractmethod
    def list_collections(self) -> List[str]:
        """List all collections."""
        raise NotImplementedError
    
    @abstractmethod
    def insert(
        self, 
        collection: str, 
        documents: List[KnowledgeDocument]
    ) -> List[str]:
        """Insert documents into a collection. Returns list of IDs."""
        raise NotImplementedError
    
    @abstractmethod
    def upsert(
        self, 
        collection: str, 
        documents: List[KnowledgeDocument]
    ) -> List[str]:
        """Insert or update documents. Returns list of IDs."""
        raise NotImplementedError
    
    @abstractmethod
    def search(
        self, 
        collection: str, 
        query_embedding: List[float],
        limit: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None
    ) -> List[KnowledgeDocument]:
        """Search for similar documents by embedding. A store that cannot apply filters raises NotImplementedError."""
        raise NotImplementedError
    
    @abstractmethod
    def get(
        self, 
        collection: str, 
        ids: List[str]
    ) -> List[KnowledgeDocument]:
        """Get documents by IDs."""
        raise NotImplementedError
    
    @abstractmethod
    def delete(
        self, 
        collection: str, 
        ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> int:
        """Delete documents by IDs or filters. Returns count deleted. A store that cannot apply filters raises NotImplementedError."""
        raise NotImplementedError
    
    @abstractmethod
    def count(self, collection: str) -> int:
        """Count documents in a collection."""
        raise NotImplementedError
    
    @abstractmethod
    def close(self) -> None:
        """Close the store and release resources."""
        raise NotImplementedError
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


class AsyncKnowledgeStore(ABC):
    """
    Abstract base class for async vector/knowledge persistence.

    Async sibling of :class:`KnowledgeStore`, matching the
    :class:`~praisonai.persistence.conversation.base.AsyncConversationStore`
    parity so third-party async vector backends have a formal interface to
    subclass instead of implementing the sync ABC behind ``run_sync`` shims.
    Async stores should implement this instead of ``KnowledgeStore`` when they
    are natively async.
    """

    @abstractmethod
    async def create_collection(
        self,
        name: str,
        dimension: int,
        distance: str = "cosine",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Create a new collection/index for vectors."""
        raise NotImplementedError

    @abstractmethod
    async def delete_collection(self, name: str) -> bool:
        """Delete a collection and all its documents."""
        raise NotImplementedError

    @abstractmethod
    async def collection_exists(self, name: str) -> bool:
        """Check if a collection exists."""
        raise NotImplementedError

    @abstractmethod
    async def list_collections(self) -> List[str]:
        """List all collections."""
        raise NotImplementedError

    @abstractmethod
    async def insert(
        self,
        collection: str,
        documents: List[KnowledgeDocument],
    ) -> List[str]:
        """Insert documents into a collection. Returns list of IDs."""
        raise NotImplementedError

    @abstractmethod
    async def upsert(
        self,
        collection: str,
        documents: List[KnowledgeDocument],
    ) -> List[str]:
        """Insert or update documents. Returns list of IDs."""
        raise NotImplementedError

    @abstractmethod
    async def search(
        self,
        collection: str,
        query_embedding: List[float],
        limit: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None,
    ) -> List[KnowledgeDocument]:
        """Search for similar documents by embedding. A store that cannot apply filters raises NotImplementedError."""
        raise NotImplementedError

    @abstractmethod
    async def get(
        self,
        collection: str,
        ids: List[str],
    ) -> List[KnowledgeDocument]:
        """Get documents by IDs."""
        raise NotImplementedError

    @abstractmethod
    async def delete(
        self,
        collection: str,
        ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Delete documents by IDs or filters. Returns count deleted. A store that cannot apply filters raises NotImplementedError."""
        raise NotImplementedError

    @abstractmethod
    async def count(self, collection: str) -> int:
        """Count documents in a collection."""
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        """Close the store and release resources."""
        raise NotImplementedError

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
        return False
