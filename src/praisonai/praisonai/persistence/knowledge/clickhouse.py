"""
ClickHouse Vector implementation of KnowledgeStore.

Requires: clickhouse-connect
Install: pip install clickhouse-connect
"""

import logging
from typing import Any, Dict, List, Optional, Set

from .base import KnowledgeStore, KnowledgeDocument, validate_dimension, validate_identifier, refuse_filters
from .base import metadata_from_text, metadata_to_text

logger = logging.getLogger(__name__)


class ClickHouseKnowledgeStore(KnowledgeStore):
    """
    ClickHouse-based knowledge store using vector search.
    
    Example:
        store = ClickHouseKnowledgeStore(
            host="localhost",
            port=8123
        )
    """
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 8123,
        username: str = "default",
        password: str = "",
        database: str = "praisonai",
        secure: bool = False,
    ):
        try:
            import clickhouse_connect
        except ImportError:
            raise ImportError(
                "clickhouse-connect is required for ClickHouse support. "
                "Install with: pip install clickhouse-connect"
            )
        validate_identifier(database, "database")
        
        self._client = clickhouse_connect.get_client(
            host=host,
            port=port,
            username=username,
            password=password,
            database=database,
            secure=secure,
        )
        self.database = database
        self._metadata_tables: Set[str] = set()  # tables known to have the metadata column
        
        # Create database if not exists
        self._client.command(f"CREATE DATABASE IF NOT EXISTS {database}")
        logger.info(f"Connected to ClickHouse database: {database}")
    
    def _table_name(self, collection: str) -> str:
        # Validate collection name to prevent SQL injection
        validate_identifier(collection, "collection")
        return f"{self.database}.praison_vec_{collection}"
    
    def _add_metadata_column(self, table: str) -> bool:
        """Add the metadata column to a table made before it existed. Returns False if that fails."""
        if table in self._metadata_tables:
            return True
        columns = {row[0] for row in self._client.query(f"DESCRIBE TABLE {table}").result_rows}
        if "metadata" not in columns:
            try:
                self._client.command(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS metadata String")
            except Exception as e:
                logger.warning(f"Metadata is not saved, because {table} has no metadata column: {e}")
                return False
        self._metadata_tables.add(table)
        return True
    
    def create_collection(
        self,
        name: str,
        dimension: int,
        distance: str = "cosine",
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Create a new table with vector column."""
        table = self._table_name(name)
        
        self._client.command(f"""
            CREATE TABLE IF NOT EXISTS {table} (
                id String,
                content String,
                content_hash String,
                created_at Float64,
                embedding Array(Float32),
                metadata String
            ) ENGINE = MergeTree()
            ORDER BY id
        """)
        logger.info(f"Created ClickHouse table: {table}")
    
    def delete_collection(self, name: str) -> bool:
        """Delete a table."""
        table = self._table_name(name)
        try:
            self._client.command(f"DROP TABLE IF EXISTS {table}")
            return True
        except Exception as e:
            logger.warning(f"Failed to delete table {table}: {e}")
            return False
    
    def collection_exists(self, name: str) -> bool:
        """Check if a table exists."""
        table = self._table_name(name)
        result = self._client.query(f"EXISTS TABLE {table}")
        return result.result_rows[0][0] == 1
    
    def list_collections(self) -> List[str]:
        """List all collections."""
        result = self._client.query(f"""
            SELECT name FROM system.tables 
            WHERE database = '{self.database}' AND name LIKE 'praison_vec_%'
        """)
        return [row[0].replace("praison_vec_", "") for row in result.result_rows]
    
    def insert(
        self,
        collection: str,
        documents: List[KnowledgeDocument]
    ) -> List[str]:
        """Insert documents."""
        table = self._table_name(collection)
        
        columns = ["id", "content", "content_hash", "created_at", "embedding"]
        with_metadata = self._add_metadata_column(table)
        if with_metadata:
            columns.append("metadata")
        
        data = []
        ids = []
        for doc in documents:
            if doc.embedding is None:
                raise ValueError(f"Document {doc.id} has no embedding")
            row = [
                doc.id,
                doc.content,
                doc.content_hash or "",
                doc.created_at,
                doc.embedding,
            ]
            if with_metadata:
                row.append(metadata_to_text(doc.metadata))
            data.append(row)
            ids.append(doc.id)
        
        self._client.insert(
            table,
            data,
            column_names=columns
        )
        return ids
    
    def upsert(
        self,
        collection: str,
        documents: List[KnowledgeDocument]
    ) -> List[str]:
        """Insert or update documents."""
        # ClickHouse doesn't have native upsert for MergeTree
        # Delete then insert
        ids = [doc.id for doc in documents]
        for doc in documents:  # fail before anything is deleted
            if doc.embedding is None:
                raise ValueError(f"Document {doc.id} has no embedding")
            metadata_to_text(doc.metadata)
        self._add_metadata_column(self._table_name(collection))
        self.delete(collection, ids)
        return self.insert(collection, documents)
    
    def search(
        self,
        collection: str,
        query_embedding: List[float],
        limit: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None
    ) -> List[KnowledgeDocument]:
        """Search for similar documents using cosine distance."""
        refuse_filters(filters, "ClickHouse", "search")
        table = self._table_name(collection)
        
        # Values written into the query text: numbers only.
        embedding_str = "[" + ",".join(str(float(x)) for x in query_embedding) + "]"
        limit = validate_dimension(limit, name="limit")
        
        query = f"""
            SELECT 
                * EXCEPT (embedding),
                1 - cosineDistance(embedding, {embedding_str}) as score
            FROM {table}
        """
        
        if score_threshold:
            query += f" WHERE 1 - cosineDistance(embedding, {embedding_str}) >= {float(score_threshold)}"
        
        query += f" ORDER BY score DESC LIMIT {limit}"
        
        result = self._client.query(query)
        
        documents = []
        for row in result.named_results():
            doc = KnowledgeDocument(
                id=row["id"],
                content=row["content"],
                embedding=None,
                metadata=metadata_from_text(row.get("metadata")),
                content_hash=row["content_hash"],
                created_at=row["created_at"],
            )
            documents.append(doc)
        
        return documents
    
    def get(
        self,
        collection: str,
        ids: List[str]
    ) -> List[KnowledgeDocument]:
        """Get documents by IDs."""
        table = self._table_name(collection)
        
        # The driver quotes the ids; a tuple becomes the list after IN.
        result = self._client.query(f"""
            SELECT * FROM {table} WHERE id IN %(ids)s
        """, parameters={"ids": tuple(ids)})
        
        documents = []
        for row in result.named_results():
            doc = KnowledgeDocument(
                id=row["id"],
                content=row["content"],
                embedding=list(row["embedding"]) if row["embedding"] else None,
                metadata=metadata_from_text(row.get("metadata")),
                content_hash=row["content_hash"],
                created_at=row["created_at"],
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
        refuse_filters(filters, "ClickHouse", "delete")
        table = self._table_name(collection)
        
        if ids:
            self._client.command(
                f"ALTER TABLE {table} DELETE WHERE id IN %(ids)s", parameters={"ids": tuple(ids)}
            )
            return len(ids)
        return 0
    
    def count(self, collection: str) -> int:
        """Count documents."""
        table = self._table_name(collection)
        result = self._client.query(f"SELECT COUNT(*) FROM {table}")
        return result.result_rows[0][0]
    
    def close(self) -> None:
        """Close the store."""
        if self._client:
            self._client.close()
