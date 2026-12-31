"""
Store registry for persistence backends.

Provides centralized registration and factory creation for all persistence backends
following the protocol-driven pattern used by framework adapters.
"""

import threading
from typing import Any, Callable, Dict, Optional

try:
    from importlib.metadata import entry_points
except ImportError:
    from importlib_metadata import entry_points

import logging
from .._registry import PluginRegistry

logger = logging.getLogger(__name__)


class StoreRegistry(PluginRegistry[Callable[..., Any]]):
    """Registry for persistence store factories."""
    
    def __init__(self, kind: str, entry_point_group: str):
        """
        Initialize store registry.
        
        Args:
            kind: The kind of store (e.g., "conversation", "knowledge", "state")
            entry_point_group: The entry point group for external registrations
        """
        self._kind = kind
        
        # Initialize parent with entry points
        super().__init__(entry_point_group=entry_point_group)
        
        # Load built-in stores based on kind
        self._register_builtin_stores()

    def register_store(self, name: str, factory: Callable, *, aliases=()) -> None:
        """
        Register a store factory.
        
        Args:
            name: Backend name
            factory: Factory function that creates store instances
            aliases: Optional list of alias names for this backend
        """
        # Wrap the factory in a loader function for PluginRegistry
        def factory_loader():
            return factory
        
        # Use parent's register method with aliases
        super().register(name, factory_loader, aliases=list(aliases))
        
    def register(self, name: str, factory: Callable, *, aliases=()) -> None:
        """Backwards compatibility alias for register_store."""
        self.register_store(name, factory, aliases=aliases)

    def create(self, name: str, **kwargs) -> Any:
        """
        Create a store instance.
        
        Args:
            name: Backend name or alias
            **kwargs: Arguments to pass to the factory
            
        Returns:
            Store instance
            
        Raises:
            ValueError: If backend is not registered
        """
        try:
            factory_loader = self.resolve(name)
            factory = factory_loader()
        except ValueError:
            available_backends = self.list_names()
            raise ValueError(
                f"Unknown {self._kind} backend: {name}. "
                f"Registered: {available_backends}"
            )
        
        return factory(**kwargs)

    def list_registered(self) -> list[str]:
        """List all registered backend names (alias for list_names)."""
        return self.list_names()

    def _register_builtin_stores(self) -> None:
        """Register built-in stores based on kind."""
        if self._kind == "conversation":
            _register_builtin_conversation_stores(self)
        elif self._kind == "knowledge":
            _register_builtin_knowledge_stores(self) 
        elif self._kind == "state":
            _register_builtin_state_stores(self)


def _sqlite_path(url: Optional[str]) -> Optional[str]:
    """Return the file path of a ``sqlite://`` URL; other values pass through.

    ``sqlite3.connect`` takes a path, not a URL. Follows the usual convention:
    ``sqlite:///data.db`` is relative, ``sqlite:////var/data.db`` is absolute
    and ``sqlite://`` is in memory.
    """
    if not url or not url.lower().startswith("sqlite://"):
        return url
    path = url[len("sqlite://"):]
    return path.removeprefix("/") or ":memory:"


def _register_builtin_conversation_stores(registry: StoreRegistry):
    """Register built-in conversation stores with lazy imports."""
    
    def _postgres(url=None, **kwargs):
        from .conversation.postgres import PostgresConversationStore
        return PostgresConversationStore(url=url, **kwargs)
    
    def _async_postgres(url=None, **kwargs):
        from .conversation.async_postgres import AsyncPostgresConversationStore
        return AsyncPostgresConversationStore(url=url, **kwargs)
    
    def _mysql(url=None, **kwargs):
        from .conversation.mysql import MySQLConversationStore
        return MySQLConversationStore(url=url, **kwargs)
    
    def _async_mysql(url=None, **kwargs):
        from .conversation.async_mysql import AsyncMySQLConversationStore
        return AsyncMySQLConversationStore(url=url, **kwargs)
    
    def _sqlite(url=None, path=None, **kwargs):
        from .conversation.sqlite import SQLiteConversationStore
        return SQLiteConversationStore(path=_sqlite_path(url) or path, **kwargs)
    
    def _sync_sqlite(url=None, path=None, **kwargs):
        from .conversation.sync_sqlite import SyncSQLiteConversationStore
        resolved_path = _sqlite_path(url) or path
        if resolved_path is None:
            return SyncSQLiteConversationStore(**kwargs)
        return SyncSQLiteConversationStore(path=resolved_path, **kwargs)
    
    def _async_sqlite(url=None, path=None, **kwargs):
        from .conversation.async_sqlite import AsyncSQLiteConversationStore
        return AsyncSQLiteConversationStore(path=_sqlite_path(url) or path, **kwargs)
    
    def _json(url=None, path=None, **kwargs):
        from .conversation.json_store import JSONConversationStore
        return JSONConversationStore(path=url or path or "./praisonai_conversations", **kwargs)
    
    def _singlestore(url=None, **kwargs):
        from .conversation.singlestore import SingleStoreConversationStore
        return SingleStoreConversationStore(url=url, **kwargs)
    
    def _supabase(url=None, **kwargs):
        from .conversation.supabase import SupabaseConversationStore
        return SupabaseConversationStore(url=url, **kwargs)
    
    def _surrealdb(url=None, **kwargs):
        from .conversation.surrealdb import SurrealDBConversationStore
        return SurrealDBConversationStore(url=url, **kwargs)
    
    def _turso(url=None, **kwargs):
        from .conversation.turso import TursoConversationStore
        return TursoConversationStore(url=url, **kwargs)
    
    # Register all backends with aliases
    registry.register("postgres", _postgres, 
        aliases=("neon", "cockroachdb", "crdb", "cockroach", "xata"))
    registry.register("async_postgres", _async_postgres,
        aliases=("asyncpg", "postgres_async"))
    registry.register("mysql", _mysql)
    registry.register("async_mysql", _async_mysql,
        aliases=("aiomysql", "mysql_async"))
    registry.register("sqlite", _sqlite)
    registry.register("sync_sqlite", _sync_sqlite,
        aliases=("sqlite_sync",))
    registry.register("async_sqlite", _async_sqlite,
        aliases=("aiosqlite", "sqlite_async"))
    registry.register("json", _json)
    registry.register("singlestore", _singlestore)
    registry.register("supabase", _supabase)
    registry.register("surrealdb", _surrealdb)
    registry.register("turso", _turso, aliases=("libsql",))


def _register_builtin_knowledge_stores(registry: StoreRegistry):
    """Register built-in knowledge stores with lazy imports."""
    
    def _chroma(url=None, path=None, **kwargs):
        from .knowledge.chroma import ChromaKnowledgeStore
        return ChromaKnowledgeStore(path=url or path, **kwargs)
    
    def _qdrant(url=None, **kwargs):
        from .knowledge.qdrant import QdrantKnowledgeStore
        return QdrantKnowledgeStore(url=url, **kwargs)
    
    def _pinecone(url=None, **kwargs):
        kwargs.pop("url", None)  # Pinecone doesn't use url parameter
        from .knowledge.pinecone import PineconeKnowledgeStore
        return PineconeKnowledgeStore(**kwargs)
    
    def _weaviate(url=None, **kwargs):
        from .knowledge.weaviate import WeaviateKnowledgeStore
        return WeaviateKnowledgeStore(url=url, **kwargs)
    
    def _lancedb(url=None, path=None, **kwargs):
        from .knowledge.lancedb import LanceDBKnowledgeStore
        return LanceDBKnowledgeStore(path=url or path, **kwargs)
    
    def _milvus(url=None, **kwargs):
        from .knowledge.milvus import MilvusKnowledgeStore
        return MilvusKnowledgeStore(url=url, **kwargs)
    
    def _pgvector(url=None, **kwargs):
        from .knowledge.pgvector import PGVectorKnowledgeStore
        return PGVectorKnowledgeStore(url=url, **kwargs)
    
    def _redis_vector(url=None, **kwargs):
        from .knowledge.redis_vector import RedisVectorKnowledgeStore
        return RedisVectorKnowledgeStore(url=url, **kwargs)

    def _valkey_vector(url=None, **kwargs):
        from .knowledge.valkey_vector import ValkeyVectorKnowledgeStore
        # url not used; host/port come from kwargs
        kwargs.pop("url", None)
        return ValkeyVectorKnowledgeStore(**kwargs)

    def _cassandra(url=None, **kwargs):
        kwargs.pop("url", None)  # Cassandra doesn't use url parameter
        from .knowledge.cassandra import CassandraKnowledgeStore
        return CassandraKnowledgeStore(**kwargs)
    
    def _clickhouse(url=None, **kwargs):
        kwargs.pop("url", None)  # ClickHouse doesn't use url parameter
        from .knowledge.clickhouse import ClickHouseKnowledgeStore
        return ClickHouseKnowledgeStore(**kwargs)
    
    def _mongodb_vector(url=None, **kwargs):
        from .knowledge.mongodb_vector import MongoDBVectorKnowledgeStore
        return MongoDBVectorKnowledgeStore(url=url, **kwargs)
    
    def _couchbase(url=None, **kwargs):
        kwargs.pop("url", None)
        if url is not None and "connection_string" not in kwargs:
            kwargs["connection_string"] = url
        from .knowledge.couchbase import CouchbaseKnowledgeStore
        return CouchbaseKnowledgeStore(**kwargs)
    
    def _singlestore_vector(url=None, **kwargs):
        from .knowledge.singlestore_vector import SingleStoreVectorKnowledgeStore
        return SingleStoreVectorKnowledgeStore(url=url, **kwargs)
    
    def _surrealdb_vector(url=None, **kwargs):
        from .knowledge.surrealdb_vector import SurrealDBVectorKnowledgeStore
        return SurrealDBVectorKnowledgeStore(url=url, **kwargs)
    
    def _upstash_vector(url=None, **kwargs):
        kwargs.pop("url", None)  # Upstash vector doesn't use url parameter
        from .knowledge.upstash_vector import UpstashVectorKnowledgeStore
        return UpstashVectorKnowledgeStore(**kwargs)
    
    def _lightrag(url=None, **kwargs):
        kwargs.pop("url", None)  # LightRAG doesn't use url parameter  
        from .knowledge.lightrag_adapter import LightRAGKnowledgeStore
        return LightRAGKnowledgeStore(**kwargs)
    
    def _langchain_adapter(url=None, **kwargs):
        kwargs.pop("url", None)  # LangChain adapter doesn't use url parameter
        from .knowledge.langchain_adapter import LangChainKnowledgeStore
        return LangChainKnowledgeStore(**kwargs)
    
    def _llamaindex_adapter(url=None, **kwargs):
        kwargs.pop("url", None)  # LlamaIndex adapter doesn't use url parameter
        from .knowledge.llamaindex_adapter import LlamaIndexKnowledgeStore
        return LlamaIndexKnowledgeStore(**kwargs)
    
    def _cosmosdb_vector(url=None, **kwargs):
        from .knowledge.cosmosdb_vector import CosmosDBVectorKnowledgeStore
        return CosmosDBVectorKnowledgeStore(url=url, **kwargs)
    
    registry.register("chroma", _chroma, aliases=("chromadb",))
    registry.register("qdrant", _qdrant)
    registry.register("pinecone", _pinecone)
    registry.register("weaviate", _weaviate)
    registry.register("lancedb", _lancedb)
    registry.register("milvus", _milvus)
    registry.register("pgvector", _pgvector)
    registry.register("redis", _redis_vector)
    registry.register("valkey", _valkey_vector)
    registry.register("cassandra", _cassandra)
    registry.register("clickhouse", _clickhouse)
    registry.register("mongodb_vector", _mongodb_vector,
        aliases=("mongodb_atlas", "mongo_vector"))
    
    # Register missing backends that were supported in old factory
    registry.register("couchbase", _couchbase)
    registry.register("singlestore_vector", _singlestore_vector,
        aliases=("singlestore_v",))
    registry.register("surrealdb_vector", _surrealdb_vector,
        aliases=("surrealdb_v",))
    registry.register("upstash_vector", _upstash_vector,
        aliases=("upstash_v",))
    registry.register("lightrag", _lightrag)
    registry.register("langchain", _langchain_adapter,
        aliases=("langchain_adapter",))
    registry.register("llamaindex", _llamaindex_adapter,
        aliases=("llama_index", "llamaindex_adapter"))
    registry.register("cosmosdb", _cosmosdb_vector,
        aliases=("cosmos", "azure_cosmos", "cosmosdb_vector"))


def _register_builtin_state_stores(registry: StoreRegistry):
    """Register built-in state stores with lazy imports."""
    
    def _redis(url=None, **kwargs):
        from .state.redis import RedisStateStore
        return RedisStateStore(url=url, **kwargs)

    def _valkey(url=None, **kwargs):
        from .state.valkey import ValkeyStateStore
        kwargs.pop("url", None)
        return ValkeyStateStore(**kwargs)

    def _dynamodb(url=None, **kwargs):
        kwargs.pop("url", None)  # DynamoDB doesn't use url parameter
        from .state.dynamodb import DynamoDBStateStore
        return DynamoDBStateStore(**kwargs)
    
    def _firestore(url=None, **kwargs):
        kwargs.pop("url", None)  # Firestore doesn't use url parameter
        from .state.firestore import FirestoreStateStore
        return FirestoreStateStore(**kwargs)
    
    def _mongodb(url=None, **kwargs):
        from .state.mongodb import MongoDBStateStore
        return MongoDBStateStore(url=url, **kwargs)
    
    def _async_mongodb(url=None, **kwargs):
        from .state.async_mongodb import AsyncMongoDBStateStore
        return AsyncMongoDBStateStore(url=url, **kwargs)
    
    def _upstash(url=None, **kwargs):
        from .state.upstash import UpstashStateStore
        return UpstashStateStore(url=url, **kwargs)
    
    def _memory(url=None, **kwargs):
        kwargs.pop("url", None)  # Memory state store doesn't use url parameter
        from .state.memory import MemoryStateStore
        return MemoryStateStore(**kwargs)
    
    def _gcs(bucket_name=None, bucket=None, **kwargs):
        from .state.gcs import GCSStateStore
        bucket = bucket_name or bucket
        if not bucket:
            raise ValueError("GCS state store requires 'bucket_name' option")
        return GCSStateStore(bucket_name=bucket, **kwargs)
    
    registry.register("redis", _redis)
    registry.register("valkey", _valkey)
    registry.register("dynamodb", _dynamodb)
    registry.register("firestore", _firestore)
    registry.register("mongodb", _mongodb)
    registry.register("async_mongodb", _async_mongodb,
        aliases=("motor", "mongodb_async"))
    registry.register("upstash", _upstash)
    registry.register("memory", _memory)
    registry.register("gcs", _gcs)


# Lazy, per-caller registry construction. Importing this module no longer walks
# entry points or registers ~40 built-in loaders as a side effect; that work is
# deferred until a store is actually requested. Multi-tenant runtimes can build
# their own StoreRegistry and inject it, keeping registrations isolated.
_KINDS = {
    "conversation": "praisonai.conversation_stores",
    "knowledge": "praisonai.knowledge_stores",
    "state": "praisonai.state_stores",
}

_default_registries: Dict[str, StoreRegistry] = {}
_default_lock = threading.Lock()


def get_default_registry(kind: str) -> StoreRegistry:
    """Return the process-default registry for ``kind``, creating it on first use.

    Prefer dependency-injection (pass your own :class:`StoreRegistry`) over
    calling this. Valid kinds: ``"conversation"``, ``"knowledge"``, ``"state"``.
    """
    if kind not in _KINDS:
        raise ValueError(
            f"Unknown store kind: {kind!r}. Expected one of {sorted(_KINDS)}"
        )
    registry = _default_registries.get(kind)
    if registry is not None:
        return registry
    with _default_lock:
        registry = _default_registries.get(kind)
        if registry is None:
            registry = StoreRegistry(kind, _KINDS[kind])
            _default_registries[kind] = registry
        return registry


# Backward-compatible module-level access. ``CONVERSATION_STORES`` /
# ``KNOWLEDGE_STORES`` / ``STATE_STORES`` still resolve, but only build (and pay
# for) their registry the first time they are referenced, not at import time.
_MODULE_ATTR_KIND = {
    "CONVERSATION_STORES": "conversation",
    "KNOWLEDGE_STORES": "knowledge",
    "STATE_STORES": "state",
}


def __getattr__(name: str) -> Any:
    kind = _MODULE_ATTR_KIND.get(name)
    if kind is not None:
        return get_default_registry(kind)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")