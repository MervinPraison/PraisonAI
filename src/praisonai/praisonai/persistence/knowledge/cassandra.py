"""
Cassandra Vector implementation of KnowledgeStore.

Requires: cassandra-driver
Install: pip install cassandra-driver
"""

import logging
from typing import Any, Dict, List, Optional, Set

from .base import KnowledgeStore, KnowledgeDocument, validate_identifier, validate_dimension, refuse_filters
from .base import metadata_from_text, metadata_to_text

logger = logging.getLogger(__name__)


class CassandraKnowledgeStore(KnowledgeStore):
    """
    Cassandra-based knowledge store using vector search (SAI).
    
    Requires Cassandra 5.0+ or DataStax Astra with vector search.
    
    Example:
        store = CassandraKnowledgeStore(
            hosts=["localhost"],
            keyspace="praisonai"
        )
    """
    
    def __init__(
        self,
        hosts: Optional[List[str]] = None,
        keyspace: str = "praisonai",
        username: Optional[str] = None,
        password: Optional[str] = None,
        port: int = 9042,
        secure_connect_bundle: Optional[str] = None,
    ):
        try:
            from cassandra.cluster import Cluster
            from cassandra.auth import PlainTextAuthProvider
        except ImportError:
            raise ImportError(
                "cassandra-driver is required for Cassandra support. "
                "Install with: pip install cassandra-driver"
            )
        
        # ``keyspace`` is interpolated directly into CQL DDL; CQL
        # identifiers cannot be parameterized. Restrict it to the safe
        # identifier alphabet to prevent injection.
        validate_identifier(keyspace, name="keyspace")
        self._Cluster = Cluster
        self.keyspace = keyspace
        self._metadata_tables: Set[str] = set()  # tables known to have the metadata column
        
        auth = None
        if username and password:
            auth = PlainTextAuthProvider(username=username, password=password)
        
        if secure_connect_bundle:
            # Astra DB connection
            from cassandra.cluster import Cluster
            cloud_config = {"secure_connect_bundle": secure_connect_bundle}
            self._cluster = Cluster(cloud=cloud_config, auth_provider=auth)
        else:
            hosts = hosts or ["localhost"]
            self._cluster = Cluster(hosts, port=port, auth_provider=auth)
        
        self._session = self._cluster.connect()
        
        # Create keyspace if not exists
        self._session.execute(f"""
            CREATE KEYSPACE IF NOT EXISTS {keyspace}
            WITH replication = {{'class': 'SimpleStrategy', 'replication_factor': 1}}
        """)
        self._session.set_keyspace(keyspace)
        logger.info(f"Connected to Cassandra keyspace: {keyspace}")
    
    def create_collection(
        self,
        name: str,
        dimension: int,
        distance: str = "cosine",
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Create a new table with vector column."""
        validate_identifier(name, name="collection name")
        validate_dimension(dimension)
        similarity_map = {"cosine": "COSINE", "euclidean": "EUCLIDEAN", "dot": "DOT_PRODUCT"}
        
        self._session.execute(f"""
            CREATE TABLE IF NOT EXISTS {name} (
                id text PRIMARY KEY,
                content text,
                content_hash text,
                created_at double,
                embedding vector<float, {dimension}>,
                metadata text
            )
        """)
        
        # Create SAI index for vector search
        self._session.execute(f"""
            CREATE CUSTOM INDEX IF NOT EXISTS {name}_embedding_idx ON {name} (embedding)
            USING 'StorageAttachedIndex'
            WITH OPTIONS = {{'similarity_function': '{similarity_map.get(distance, "COSINE")}'}}
        """)
        logger.info(f"Created Cassandra table: {name}")
    
    def delete_collection(self, name: str) -> bool:
        """Delete a table."""
        validate_identifier(name, name="collection name")
        try:
            self._session.execute(f"DROP TABLE IF EXISTS {name}")
            return True
        except Exception as e:
            logger.warning(f"Failed to delete table {name}: {e}")
            return False
    
    def collection_exists(self, name: str) -> bool:
        """Check if a table exists."""
        validate_identifier(name, name="collection name")
        result = self._session.execute("""
            SELECT table_name FROM system_schema.tables 
            WHERE keyspace_name = %s AND table_name = %s
        """, (self.keyspace.lower(), name.lower()))
        return len(list(result)) > 0
    
    def list_collections(self) -> List[str]:
        """List all tables."""
        result = self._session.execute("""
            SELECT table_name FROM system_schema.tables WHERE keyspace_name = %s
        """, (self.keyspace.lower(),))
        return [row.table_name for row in result]
    
    def _has_metadata_column(self, table: str) -> bool:
        """Tables made by earlier versions have no metadata column."""
        if table not in self._metadata_tables:
            # Cassandra keeps names that are not quoted in lower case.
            columns = self._session.execute("""
                SELECT column_name FROM system_schema.columns
                WHERE keyspace_name = %s AND table_name = %s
            """, (self.keyspace.lower(), table.lower()))
            if any(row.column_name == "metadata" for row in columns):
                self._metadata_tables.add(table)
        return table in self._metadata_tables
    
    def _add_metadata_column(self, table: str) -> bool:
        """Add the metadata column where it is missing. Returns False if that fails."""
        if self._has_metadata_column(table):
            return True
        try:
            self._session.execute(f"ALTER TABLE {table} ADD metadata text")
        except Exception as e:
            if not self._has_metadata_column(table):  # unless another program was faster
                logger.warning(f"Metadata is not saved, because {table} has no metadata column: {e}")
                return False
        self._metadata_tables.add(table)
        return True
    
    def insert(
        self,
        collection: str,
        documents: List[KnowledgeDocument]
    ) -> List[str]:
        """Insert documents."""
        validate_identifier(collection, name="collection name")
        columns = "id, content, content_hash, created_at, embedding"
        with_metadata = self._add_metadata_column(collection)
        if with_metadata:
            columns += ", metadata"
        for doc in documents:  # fail before anything is written
            if doc.embedding is None:
                raise ValueError(f"Document {doc.id} has no embedding")
        texts = [metadata_to_text(doc.metadata) if with_metadata else None for doc in documents]
        ids = []
        for doc, text in zip(documents, texts):
            values = (doc.id, doc.content, doc.content_hash or "", doc.created_at, doc.embedding)
            if with_metadata:
                values += (text,)
            marks = ", ".join(["%s"] * len(values))
            self._session.execute(f"""
                INSERT INTO {collection} ({columns})
                VALUES ({marks})
            """, values)
            ids.append(doc.id)
        
        return ids
    
    def upsert(
        self,
        collection: str,
        documents: List[KnowledgeDocument]
    ) -> List[str]:
        """Insert or update documents."""
        return self.insert(collection, documents)  # Cassandra INSERT is upsert
    
    def search(
        self,
        collection: str,
        query_embedding: List[float],
        limit: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None
    ) -> List[KnowledgeDocument]:
        """Search for similar documents using ANN."""
        refuse_filters(filters, "Cassandra", "search")
        validate_identifier(collection, name="collection name")
        extra = ", metadata" if self._has_metadata_column(collection) else ""
        result = self._session.execute(f"""
            SELECT id, content, content_hash, created_at{extra}, similarity_cosine(embedding, %s) as score
            FROM {collection}
            ORDER BY embedding ANN OF %s
            LIMIT %s
        """, (query_embedding, query_embedding, limit))
        
        documents = []
        for row in result:
            if score_threshold and row.score < score_threshold:
                continue
            
            doc = KnowledgeDocument(
                id=row.id,
                content=row.content,
                embedding=None,
                metadata=metadata_from_text(getattr(row, "metadata", None)),
                content_hash=row.content_hash,
                created_at=row.created_at,
            )
            documents.append(doc)
        
        return documents
    
    def get(
        self,
        collection: str,
        ids: List[str]
    ) -> List[KnowledgeDocument]:
        """Get documents by IDs."""
        validate_identifier(collection, name="collection name")
        documents = []
        for doc_id in ids:
            result = self._session.execute(f"""
                SELECT * FROM {collection} WHERE id = %s
            """, (doc_id,))
            
            for row in result:
                doc = KnowledgeDocument(
                    id=row.id,
                    content=row.content,
                    embedding=list(row.embedding) if row.embedding else None,
                    metadata=metadata_from_text(getattr(row, "metadata", None)),
                    content_hash=row.content_hash,
                    created_at=row.created_at,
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
        refuse_filters(filters, "Cassandra", "delete")
        validate_identifier(collection, name="collection name")
        if ids:
            for doc_id in ids:
                self._session.execute(f"DELETE FROM {collection} WHERE id = %s", (doc_id,))
            return len(ids)
        return 0
    
    def count(self, collection: str) -> int:
        """Count documents."""
        validate_identifier(collection, name="collection name")
        result = self._session.execute(f"SELECT COUNT(*) FROM {collection}")
        return result.one()[0]
    
    def close(self) -> None:
        """Close the store."""
        if self._cluster:
            self._cluster.shutdown()
