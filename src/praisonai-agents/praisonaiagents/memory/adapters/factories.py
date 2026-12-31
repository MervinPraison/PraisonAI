"""
Memory Adapter Factory Functions

Provides factory functions for heavy memory adapters that replace hardcoded imports
in memory/memory.py. These enable lazy loading of heavy dependencies while maintaining
the protocol-driven architecture.

Each factory function:
1. Lazy imports the required dependencies 
2. Creates and returns an adapter instance that implements MemoryProtocol
3. Raises clear ImportError with installation instructions if dependencies missing

This approach follows the protocol-driven core principle by moving heavy implementations
out of the core Memory class while preserving backward compatibility.
"""

import inspect
import logging
import os
import threading
from asyncio import CancelledError
from collections import OrderedDict
from functools import lru_cache
from typing import Any, Dict, List, Optional
from uuid import uuid4
from ..protocols import MemoryProtocol
from ...errors import PraisonAIError

logger = logging.getLogger(__name__)


def sanitize_chroma_metadata(metadata: Dict) -> Dict:
    """Sanitize metadata for ChromaDB - convert to acceptable types."""
    sanitized = {}
    for k, v in metadata.items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            sanitized[k] = v
        else:
            sanitized[k] = str(v)
    return sanitized


_MEM0_SCOPE = ("user_id", "agent_id", "run_id")
MEM0_DEFAULT_USER = "praison"  # mem0 refuses a call without a scope id


def mem0_parameters(method) -> Dict[str, Any]:
    """The parameters that ``method`` of the installed mem0 accepts."""
    return dict(inspect.signature(method).parameters)


@lru_cache(maxsize=16)
def _mem0_limit_name(method) -> Optional[str]:
    """What mem0 2.x calls ``limit`` in ``method``; ``None`` for 0.1.x and 1.x."""
    params = mem0_parameters(method)
    if "top_k" in params:  # Memory
        return "top_k"
    if "options" in params:  # MemoryClient, whose get_all() has pages
        return "page_size" if method.__name__ == "get_all" else "top_k"
    return None


@lru_cache(maxsize=16)
def _mem0_reranks(method) -> bool:
    params = mem0_parameters(method)
    return "rerank" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def _names_scope(filters) -> bool:
    if isinstance(filters, dict):
        return any(key in _MEM0_SCOPE or _names_scope(value) for key, value in filters.items())
    return isinstance(filters, list) and any(map(_names_scope, filters))


def mem0_scoped(params: Dict[str, Any], user_id: Optional[str] = None) -> Dict[str, Any]:
    """``params`` with ``user_id``, or the default user, when they name no scope of their own."""
    if any(params.get(key) for key in _MEM0_SCOPE) or _names_scope(params.get("filters")):
        return params
    return {**params, "user_id": user_id or MEM0_DEFAULT_USER}


def mem0_call(method, **kwargs):
    """Call ``search`` or ``get_all`` of a mem0 object of any version.

    ``kwargs`` are those of mem0 1.x. mem0 2.x refuses ``user_id``, ``agent_id``
    and ``run_id`` as arguments and reads them from ``filters``, and 0.1.x has no
    ``rerank``; the signature says so, and is read once for each method.
    """
    function = getattr(method, "__func__", method)
    limit_name = _mem0_limit_name(function)
    if limit_name:
        scope = {key: kwargs.pop(key, None) for key in _MEM0_SCOPE}
        # As in 1.x: an empty id is no scope, and an id wins over one in filters.
        kwargs["filters"] = {**(kwargs.get("filters") or {}), **{k: v for k, v in scope.items() if v}}
        if "limit" in kwargs:
            kwargs[limit_name] = kwargs.pop("limit")
    else:  # these versions want an id as an argument, also when filters has it
        for key, value in (kwargs.get("filters") or {}).items():
            if key in _MEM0_SCOPE and isinstance(value, str) and not kwargs.get(key):
                kwargs[key] = value
    if "rerank" in kwargs and not _mem0_reranks(function):
        del kwargs["rerank"]
    return method(**kwargs)


def mem0_records(raw) -> List[Dict[str, Any]]:
    """mem0's answer as the list of records that the other memory backends return."""
    items = raw.get("results") if isinstance(raw, dict) else raw
    records = []
    for item in items or []:
        # mem0 keeps the scope ids beside the metadata; the filters of Memory read them there.
        ids = {key: item[key] for key in _MEM0_SCOPE if item.get(key) is not None}
        records.append({
            **item,
            "text": item.get("text") or item.get("memory") or "",
            "metadata": {**ids, **(item.get("metadata") or {})},
        })
    return records


def mem0_added_id(result) -> str:
    """Id of the first entry that ``add()`` wrote, or "" when mem0 names none."""
    if isinstance(result, dict):
        result = result["results"] if "results" in result else [result]
    for item in result or []:
        if isinstance(item, dict) and item.get("id") and item.get("event") != "DELETE":
            return str(item["id"])
    return ""


def safe_mem0_search(mem0_client, **kwargs) -> Any:
    """
    Search mem0 with the argument names of its version; returns mem0's own answer.

    Catches the specific TypeError about an unexpected 'vectors' kwarg and falls back
    gracefully by returning an empty result set. This addresses the upstream mem0 bug:
    https://github.com/mem0ai/mem0/issues/3185

    Any other TypeError is re-raised unchanged.
    """
    try:
        return mem0_call(mem0_client.search, **kwargs)
    except TypeError as e:
        error_msg = str(e).lower()
        if "unexpected keyword argument" in error_msg and "vectors" in error_msg:
            logger.warning(
                "Detected mem0 MongoDB vector store compatibility issue. "
                "This is a known upstream bug: https://github.com/mem0ai/mem0/issues/3185. "
                "The MongoDB vector store requires Atlas and has signature mismatches. "
                "Consider using Qdrant or Chroma as mem0 vector store backends instead."
            )
            # Return empty results rather than crashing
            return []
        # Re-raise if it's a different TypeError
        raise


def create_mem0_memory_adapter(**kwargs) -> MemoryProtocol:
    """
    Factory function to create Mem0 memory adapter.
    
    Lazy imports mem0 and creates an adapter that wraps mem0.Memory
    to implement MemoryProtocol.
    
    Args:
        **kwargs: Configuration passed to mem0 Memory
        
    Returns:
        MemoryProtocol adapter instance
        
    Raises:
        ImportError: If mem0 is not installed
    """
    try:
        import mem0
    except ImportError:
        raise ImportError(
            "mem0ai is not installed. "
            "Run: pip install mem0ai"
        )
    
    return Mem0MemoryAdapter(mem0_config=kwargs)


def create_chroma_memory_adapter(**kwargs) -> MemoryProtocol:
    """
    Factory function to create ChromaDB memory adapter.
    
    Lazy imports chromadb and creates an adapter that implements MemoryProtocol
    using ChromaDB as the vector store backend.
    
    Args:
        **kwargs: Configuration passed to ChromaDB
        
    Returns:
        MemoryProtocol adapter instance
        
    Raises:
        ImportError: If chromadb is not installed
    """
    try:
        import chromadb
        from chromadb.config import Settings as ChromaSettings
    except ImportError:
        raise ImportError(
            "chromadb is required for chroma adapter. Install with: pip install chromadb"
        )
    
    return ChromaMemoryAdapter(chromadb=chromadb, chroma_settings=ChromaSettings, **kwargs)


def create_mongodb_memory_adapter(**kwargs) -> MemoryProtocol:
    """
    Factory function to create MongoDB memory adapter.
    
    Lazy imports pymongo and creates an adapter that implements MemoryProtocol
    using MongoDB as the document store backend.
    
    Args:
        **kwargs: Configuration passed to MongoDB client
        
    Returns:
        MemoryProtocol adapter instance
        
    Raises:
        ImportError: If pymongo is not installed
    """
    try:
        import pymongo
        from pymongo import MongoClient
    except ImportError:
        raise ImportError(
            "pymongo is required for mongodb adapter. Install with: pip install pymongo"
        )
    
    return MongoDBMemoryAdapter(pymongo=pymongo, mongo_client=MongoClient, **kwargs)


def create_dakera_memory_adapter(**kwargs) -> MemoryProtocol:
    """
    Factory function to create a Dakera memory adapter.

    Lazy imports the ``dakera`` SDK and creates an adapter that wraps a
    ``DakeraClient`` to implement ``MemoryProtocol``. Dakera is a self-hosted
    memory server providing decay-weighted vector recall scoped by ``agent_id``.

    Args:
        **kwargs: Configuration passed to the adapter. Recognised keys (either
            at the top level or nested under a ``"config"`` dict, mirroring the
            mem0 adapter):

            - ``url`` / ``base_url``: Dakera server URL
              (falls back to ``DAKERA_URL`` / ``DAKERA_API_URL`` env, then
              ``http://localhost:3000``).
            - ``api_key``: API key (falls back to ``DAKERA_API_KEY`` env).
            - ``agent_id``: Namespace for the agent's memories
              (falls back to ``DAKERA_AGENT_ID`` env, then ``"praisonai"``).
            - ``short_term_type`` / ``long_term_type``: Dakera memory types to
              use for the two tiers (default ``"working"`` and ``"episodic"``).
            - ``default_importance``: Importance score for stored memories
              when none is supplied (default ``0.5``).

    Returns:
        MemoryProtocol adapter instance.

    Raises:
        ImportError: If the ``dakera`` SDK is not installed.
    """
    try:
        import dakera  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "dakera is required for the dakera adapter. "
            "Install with: pip install 'praisonaiagents[dakera]' (or: pip install dakera)"
        ) from exc

    return DakeraMemoryAdapter(dakera_config=kwargs)


class _UnusedProjectError(ValueError, PraisonAIError):
    """A mem0 organisation or project setting that the client cannot take."""


def _refuse_unused_project(client, **settings) -> None:
    """Refuse an organisation or project that this mem0 client cannot take.

    mem0 2.x takes both from the API key. Dropping them silently could send the
    memories to another project.
    """
    accepted = inspect.signature(client.__init__).parameters
    if any(p.kind is p.VAR_KEYWORD for p in accepted.values()):
        return
    refused = [name for name, value in settings.items() if value and name not in accepted]
    if refused:
        raise _UnusedProjectError(
            f"This version of mem0ai does not accept {' and '.join(refused)}: it takes the "
            "project from the API key. Remove the setting and use the API key of that project."
        )


class Mem0MemoryAdapter:
    """
    Memory adapter that wraps mem0.Memory to implement MemoryProtocol.
    
    This adapter handles the integration between PraisonAI's memory interface
    and mem0's memory system.
    """
    
    def __init__(self, mem0_config: Dict[str, Any]):
        """Initialize mem0 memory adapter."""
        import mem0
        
        config = mem0_config.get("config", {})
        api_key = config.get("api_key", os.getenv("MEM0_API_KEY"))
        org_id = config.get("org_id")
        proj_id = config.get("project_id")
        
        # Check if graph memory is enabled
        graph_config = config.get("graph_store")
        use_graph = graph_config is not None
        
        if use_graph:
            # Initialize with graph memory support
            mem0_config_dict = {"graph_store": graph_config}
            
            # Add other configurations if provided
            for key in ["vector_store", "llm", "embedder"]:
                if key in config:
                    mem0_config_dict[key] = config[key]
            
            self.mem0_client = mem0.Memory.from_config(config_dict=mem0_config_dict)
            self.graph_enabled = True
        else:
            # Use traditional MemoryClient
            _refuse_unused_project(mem0.MemoryClient, org_id=org_id, project_id=proj_id)
            if org_id and proj_id:
                self.mem0_client = mem0.MemoryClient(api_key=api_key, org_id=org_id, project_id=proj_id)
            else:
                self.mem0_client = mem0.MemoryClient(api_key=api_key)
            self.graph_enabled = False
    
    def store_short_term(self, text: str, metadata: Optional[Dict[str, Any]] = None, **kwargs) -> str:
        """Store in mem0 (treated as long-term since mem0 doesn't distinguish)."""
        return self.store_long_term(text, metadata, **kwargs)
    
    def search_short_term(self, query: str, limit: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Search mem0 (treated as long-term since mem0 doesn't distinguish)."""
        return self.search_long_term(query, limit, **kwargs)
    
    def store_long_term(self, text: str, metadata: Optional[Dict[str, Any]] = None, **kwargs) -> str:
        """Store text in mem0, under the ids named in the metadata."""
        metadata = dict(metadata or {})
        ids = {key: metadata.pop(key) for key in _MEM0_SCOPE if metadata.get(key)}
        ids.setdefault("user_id", MEM0_DEFAULT_USER)
        return mem0_added_id(self.mem0_client.add(text, metadata=metadata, **ids))
    
    def search_long_term(self, query: str, limit: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Search mem0 for relevant memories."""
        params = mem0_scoped({**kwargs, "query": query, "limit": limit})
        return mem0_records(safe_mem0_search(self.mem0_client, **params))
    
    def get_all_memories(self, **kwargs) -> List[Dict[str, Any]]:
        """Get all memories from mem0."""
        return mem0_records(mem0_call(self.mem0_client.get_all, **mem0_scoped(kwargs)))


def _create_chroma_client(chromadb, chroma_settings, path):
    """Translate native Chroma panics into catchable memory backend failures."""
    try:
        return chromadb.PersistentClient(
            path=path,
            settings=chroma_settings(anonymized_telemetry=False, allow_reset=True),
        )
    except (Exception, KeyboardInterrupt, SystemExit, GeneratorExit, CancelledError):
        # Preserve ordinary backend errors and interpreter control-flow signals.
        raise
    except BaseException as exc:
        # Chroma's pyo3 PanicException inherits BaseException, not Exception.
        raise RuntimeError(
            f"Chroma persist failed at {path!r} ({type(exc).__name__}: {exc}). "
            "Pass a fresh directory via memory config rag_db_path."
        ) from exc


_CHROMA_MEMORY_TIER = "praisonai:memory_tier:v1"
_CHROMA_RECORD_MODEL = "praisonai:record_embedding_model:v1"


def _chroma_public_metadata(metadata):
    return {
        key: value for key, value in (metadata or {}).items()
        if key not in (_CHROMA_MEMORY_TIER, _CHROMA_RECORD_MODEL)
    }


class ChromaMemoryAdapter:
    """
    Memory adapter that uses ChromaDB to implement MemoryProtocol.
    """
    
    def __init__(self, chromadb, chroma_settings, **kwargs):
        """Initialize ChromaDB memory adapter."""
        self.chromadb = chromadb
        self.chroma_settings = chroma_settings
        
        rag_path = kwargs.get("rag_db_path", "chroma_db")
        self.configured_embedding_model = None
        if kwargs.get("use_configured_embedder") is True:
            rag_path = os.path.join(rag_path, "configured-embeddings-v1")
            self.configured_embedding_model = kwargs.get("embedding_model") or "text-embedding-3-small"
        os.makedirs(rag_path, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = _create_chroma_client(chromadb, chroma_settings, rag_path)
        
        # Initialize collection
        collection_name = kwargs.get("collection_name", "memory_store")
        self.collection_name = collection_name
        if self.configured_embedding_model is not None:
            self.collection = self.client.get_or_create_collection(
                name=collection_name, metadata=self._metadata_for_collection(),
            )
            recorded_model = (self.collection.metadata or {}).get("praisonai:embedding_model")
            if recorded_model != self.configured_embedding_model:
                raise ValueError(
                    f"Chroma collection {collection_name!r} has a different or unknown embedding model. "
                    "Use its original model or select a fresh collection for the configured embedder."
                )
            return
        try:
            self.collection = self.client.get_collection(name=collection_name)
        except Exception:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata=self._metadata_for_collection()
            )
    
    def _metadata_for_collection(self) -> Dict[str, str]:
        metadata = {"hnsw:space": "cosine"}
        model = getattr(self, "configured_embedding_model", None)
        if model is not None:
            metadata["praisonai:embedding_model"] = model
        return metadata

    def _embedding_model_for_call(self, options: Dict[str, Any]) -> Any:
        if self.configured_embedding_model is None:
            return options.get("embedding_model", "text-embedding-3-small")
        model = options.get("embedding_model", self.configured_embedding_model)
        if model != self.configured_embedding_model:
            raise ValueError("Chroma per-call embedding model must match the collection model")
        return model

    def store_short_term(self, text: str, metadata: Optional[Dict[str, Any]] = None, **kwargs) -> str:
        """Store short-term memory in ChromaDB's shared collection."""
        return self._store_with_tier(text, metadata, "short", kwargs)
    
    def search_short_term(self, query: str, limit: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Search ChromaDB."""
        return self.search_long_term(query, limit, **kwargs)
    
    def store_long_term(self, text: str, metadata: Optional[Dict[str, Any]] = None, **kwargs) -> str:
        """Store long-term memory in ChromaDB's shared collection."""
        return self._store_with_tier(text, metadata, "long", kwargs)

    def _store_with_tier(self, text, metadata, tier, options):
        from praisonaiagents.embedding import embedding
        embedding_model = self._embedding_model_for_call(options)
        
        result = embedding(text, model=embedding_model)
        text_embedding = result.embeddings[0] if result.embeddings else None
        
        if text_embedding is None:
            raise RuntimeError("Failed to generate embedding for text")
        
        # Generate ID and store
        doc_id = uuid4().hex
        
        # Sanitize metadata for ChromaDB
        sanitized_metadata = self._sanitize_metadata(metadata or {})
        sanitized_metadata[_CHROMA_MEMORY_TIER] = tier
        # A legacy override may use a different vector space with the same dimensions.
        sanitized_metadata.pop(_CHROMA_RECORD_MODEL, None)
        if isinstance(embedding_model, str) and embedding_model:
            sanitized_metadata[_CHROMA_RECORD_MODEL] = embedding_model
        
        self.collection.add(
            documents=[text],
            metadatas=[sanitized_metadata],
            ids=[doc_id],
            embeddings=[text_embedding]
        )
        
        return doc_id
    
    def search_long_term(self, query: str, limit: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Search ChromaDB using vector similarity."""
        return self._search_vectors(query, limit, kwargs)

    def _search_vectors_for_deletion(self, query, limit, where):
        """Select only rows comparable to the adapter's default query model."""
        options = {}
        if self.configured_embedding_model is None:
            # The legacy collection can contain per-call overrides or unknown models.
            model_filter = {_CHROMA_RECORD_MODEL: self._embedding_model_for_call(options)}
            where = {"$and": [where, model_filter]} if where else model_filter
        return self._search_vectors(query, limit, options, where=where, use_cache=False)

    _QUERY_EMBEDDING_CACHE_MAXSIZE = 64

    def _get_cached_query_embedding(self, query: Any, embedding_model: Any):
        cache_key = (
            (embedding_model, query)
            if isinstance(query, str) and (embedding_model is None or isinstance(embedding_model, str))
            else None
        )
        lock = self.__dict__.setdefault("_query_embedding_lock", threading.Lock())
        cache = self.__dict__.setdefault("_query_embedding_cache", OrderedDict())

        if cache_key is not None:
            with lock:
                cached = cache.get(cache_key)
                if cached is not None:
                    cache.move_to_end(cache_key)
                    return list(cached)

        from praisonaiagents.embedding import embedding

        result = embedding(query, model=embedding_model)
        raw_embedding = result.embeddings[0] if result.embeddings else None
        query_embedding = raw_embedding if raw_embedding else None
        if query_embedding is not None and cache_key is not None:
            stored = list(query_embedding)
            with lock:
                cache[cache_key] = stored
                cache.move_to_end(cache_key)
                while len(cache) > self._QUERY_EMBEDDING_CACHE_MAXSIZE:
                    cache.popitem(last=False)
            return list(stored)
        return query_embedding

    def _search_vectors(self, query, limit, options, where=None, *, use_cache: bool = True):
        embedding_model = self._embedding_model_for_call(options)
        if use_cache:
            query_embedding = self._get_cached_query_embedding(query, embedding_model)
        else:
            from praisonaiagents.embedding import embedding

            result = embedding(query, model=embedding_model)
            raw_embedding = result.embeddings[0] if result.embeddings else None
            query_embedding = raw_embedding if raw_embedding else None
        
        if query_embedding is None:
            return []
        
        # Search ChromaDB
        response = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=limit,
            include=["documents", "metadatas", "distances"],
            **({"where": where} if where else {}),
        )
        
        results = []
        if response["ids"]:
            for i in range(len(response["ids"][0])):
                metadata = _chroma_public_metadata(response["metadatas"][0][i]) if response.get("metadatas") else {}
                text = response["documents"][0][i]
                score = 1.0 - (response["distances"][0][i] if "distances" in response else 0.0)
                
                results.append({
                    "id": response["ids"][0][i],
                    "text": text,
                    "metadata": metadata,
                    "score": score
                })
        
        return results
    
    def get_all_memories(self, **kwargs) -> List[Dict[str, Any]]:
        """Get all memories from ChromaDB."""
        response = self.collection.get(include=["documents", "metadatas"])
        
        results = []
        if response["ids"]:
            for i, doc_id in enumerate(response["ids"]):
                metadata = (response["metadatas"][i] or {}) if response.get("metadatas") else {}
                results.append({
                    "id": doc_id,
                    "text": response["documents"][i],
                    "metadata": _chroma_public_metadata(metadata),
                    "type": "short_term" if metadata.get(_CHROMA_MEMORY_TIER) == "short" else "long_term",
                })
        
        return results
    
    def _sanitize_metadata(self, metadata: Dict) -> Dict:
        """Sanitize metadata for ChromaDB - convert to acceptable types."""
        return sanitize_chroma_metadata(metadata)
    
    def _reset_collection(self) -> None:
        """Delete and recreate this adapter's collection, wiping stored memory.

        Short-term and long-term share one collection in this adapter, so both
        resets route here. Scoped to this adapter's own collection to avoid
        wiping other collections in the shared persistent store.
        """
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            logger.debug("Could not delete Chroma collection %r before reset", self.collection_name, exc_info=True)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata=self._metadata_for_collection()
        )

    def reset_short_term(self) -> None:
        """Clear this adapter's memory.

        NOTE: this adapter stores short-term and long-term in a single shared
        collection (``store_short_term``/``search_short_term`` delegate to their
        long-term counterparts and no ``memory_type`` tag is recorded), so
        per-tier scoping is not possible here — resetting short-term also clears
        long-term. Use a tier-aware backend (e.g. the Dakera adapter) if you need
        to erase a single tier.
        """
        self._reset_collection()

    def reset_long_term(self) -> None:
        """Clear this adapter's memory (shared with short-term; see
        ``reset_short_term`` for the shared-collection caveat)."""
        self._reset_collection()

    def close(self):
        """Clean up ChromaDB resources."""
        # ChromaDB PersistentClient has no explicit close; release references.
        self.client = None
        self.collection = None


class MongoDBMemoryAdapter:
    """
    Memory adapter that uses MongoDB to implement MemoryProtocol.
    """
    
    def __init__(self, pymongo, mongo_client, **kwargs):
        """Initialize MongoDB memory adapter."""
        self.pymongo = pymongo
        
        config = kwargs.get("config", {})

        # Resolve the embedding model once, at construction. Previously
        # _get_embedding hardcoded "text-embedding-3-small" and __init__ stored
        # nothing about embeddings, so an agent configured entirely against a
        # local runtime still embedded against OpenAI with no way to say
        # otherwise. Accepts both the flat key and the `embedder` block used
        # elsewhere in the memory layer.
        #
        # The `embedder` block carries the provider separately from the model
        # (e.g. {"provider": "ollama", "config": {"model": "mxbai-embed-large"}}),
        # so recombine them into the litellm-style "<provider>/<model>" litellm
        # needs to route the call. Dropping the provider would send a bare local
        # model name to the OpenAI default endpoint, the embedding would fail,
        # and _get_embedding swallows that into "no vector" — documents stored
        # without embeddings and vector search silently degraded to text search.
        # Mirrors knowledge/adapters/mongodb_adapter._init_embedding_model.
        _embedder = config.get("embedder") or {}
        _embedder_model = (_embedder.get("config") or {}).get("model")
        if _embedder_model:
            _provider = _embedder.get("provider")
            if _provider and _provider != "openai":
                _embedder_model = f"{_provider}/{_embedder_model}"
        self.embedding_model = (
            kwargs.get("embedding_model")
            or config.get("embedding_model")
            or _embedder_model
            or "text-embedding-3-small"
        )

        connection_string = config.get("connection_string", "mongodb://localhost:27017/")
        database_name = config.get("database", "praisonai")
        self.use_vector_search = config.get("use_vector_search", False)
        
        # Initialize MongoDB client
        self.client = mongo_client(
            connection_string,
            maxPoolSize=config.get("max_pool_size", 50),
            minPoolSize=config.get("min_pool_size", 10),
            maxIdleTimeMS=config.get("max_idle_time", 30000),
            serverSelectionTimeoutMS=config.get("server_selection_timeout", 5000),
            retryWrites=True,
            retryReads=True
        )
        
        # Test connection
        self.client.admin.command('ping')
        
        # Setup database and collections
        self.db = self.client[database_name]
        self.short_collection = self.db.short_term_memory
        self.long_collection = self.db.long_term_memory
        
        # Create indexes for better performance
        self._create_indexes()
    
    def _create_indexes(self):
        """Create MongoDB indexes for better performance."""
        try:
            # Text search indexes
            self.short_collection.create_index([("content", "text")])
            self.long_collection.create_index([("content", "text")])
            
            # Compound indexes for filtering
            self.short_collection.create_index([("created_at", -1), ("metadata.quality", -1)])
            self.long_collection.create_index([("created_at", -1), ("metadata.quality", -1)])
        except Exception:
            # Indexes might already exist; if not, text search will fail later.
            logger.debug("Could not create MongoDB memory indexes", exc_info=True)
    
    def _store(self, collection, text: str, memory_type: str,
               metadata: Optional[Dict[str, Any]] = None) -> str:
        """Store a document in the given collection, attaching an embedding
        when vector search is enabled (shared by short/long term tiers)."""
        from datetime import datetime, timezone
        
        doc_id = uuid4().hex
        doc = {
            "_id": doc_id,
            "content": text,
            "metadata": metadata or {},
            "created_at": datetime.now(timezone.utc),
            "memory_type": memory_type
        }
        
        # Add embedding if vector search is enabled
        if self.use_vector_search:
            embedding = self._get_embedding(text)
            if embedding:
                doc["embedding"] = embedding
        
        collection.insert_one(doc)
        return doc_id
    
    def _search(self, collection, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Search a collection, preferring vector search when enabled and
        falling back to text search (shared by short/long term tiers)."""
        results = []
        
        # Try vector search first if enabled
        if self.use_vector_search:
            embedding = self._get_embedding(query)
            if embedding:
                pipeline = [
                    {
                        "$vectorSearch": {
                            "index": "vector_index",
                            "path": "embedding",
                            "queryVector": embedding,
                            "numCandidates": limit * 10,
                            "limit": limit
                        }
                    },
                    {
                        "$addFields": {
                            "score": {"$meta": "vectorSearchScore"}
                        }
                    }
                ]
                
                try:
                    for doc in collection.aggregate(pipeline):
                        results.append({
                            "id": str(doc["_id"]),
                            "text": doc["content"],
                            "metadata": doc.get("metadata", {}),
                            "score": doc.get("score", 1.0)
                        })
                except Exception:
                    logger.debug("MongoDB vector search failed; falling back to text search", exc_info=True)
        
        # Fallback to text search
        if not results:
            search_filter = {"$text": {"$search": query}}
            for doc in collection.find(search_filter).limit(limit):
                results.append({
                    "id": str(doc["_id"]),
                    "text": doc["content"],
                    "metadata": doc.get("metadata", {}),
                    "score": 1.0
                })
        
        return results
    
    def store_short_term(self, text: str, metadata: Optional[Dict[str, Any]] = None, **kwargs) -> str:
        """Store in MongoDB short-term collection."""
        return self._store(self.short_collection, text, "short_term", metadata)
    
    def search_short_term(self, query: str, limit: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Search MongoDB short-term collection."""
        return self._search(self.short_collection, query, limit)
    
    def store_long_term(self, text: str, metadata: Optional[Dict[str, Any]] = None, **kwargs) -> str:
        """Store in MongoDB long-term collection."""
        return self._store(self.long_collection, text, "long_term", metadata)
    
    def search_long_term(self, query: str, limit: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Search MongoDB long-term collection."""
        return self._search(self.long_collection, query, limit)
    
    def get_all_memories(self, **kwargs) -> List[Dict[str, Any]]:
        """Get all memories from both collections."""
        results = []
        
        # Get short-term memories
        for doc in self.short_collection.find():
            results.append({
                "id": str(doc["_id"]),
                "text": doc["content"],
                "metadata": doc.get("metadata", {}),
                "created_at": doc.get("created_at"),
                "type": "short_term"
            })
        
        # Get long-term memories
        for doc in self.long_collection.find():
            results.append({
                "id": str(doc["_id"]),
                "text": doc["content"],
                "metadata": doc.get("metadata", {}),
                "created_at": doc.get("created_at"),
                "type": "long_term"
            })
        
        return results
    
    def _get_embedding(self, text: str) -> Optional[List[float]]:
        """Get embedding for text."""
        try:
            from praisonaiagents.embedding import embedding
            result = embedding(text, model=self.embedding_model)
            return result.embeddings[0] if result.embeddings else None
        except Exception:
            return None
    
    def close(self):
        """Clean up MongoDB resources."""
        if hasattr(self, 'client') and self.client:
            try:
                self.client.close()
            except Exception as e:
                logger.warning(f"MongoDB cleanup failed: {e}")
            finally:
                self.client = None


class DakeraMemoryAdapter:
    """
    Memory adapter that wraps the Dakera SDK to implement ``MemoryProtocol``.

    Dakera (https://dakera.ai) is a self-hosted memory server that provides
    persistent, decay-weighted vector recall across sessions: memories are
    importance-scored and decay over time, so stale context stops competing
    with fresh, relevant facts. All memories are scoped by ``agent_id``.

    Unlike a flat vector store, Dakera has a first-class ``memory_type`` field,
    so this adapter maps PraisonAI's two tiers onto distinct Dakera types
    (short-term -> ``"working"``, long-term -> ``"episodic"`` by default),
    keeping recency-heavy scratch context separate from durable knowledge.

    Also implements the optional ``DeletableMemoryProtocol`` (``delete_memory`` /
    ``delete_memories``) and ``ResettableMemoryProtocol`` (``reset_short_term`` /
    ``reset_long_term``).
    """

    def __init__(self, dakera_config: Dict[str, Any]):
        """Initialise the Dakera memory adapter."""
        from dakera import DakeraClient

        # Support both a flat config and a nested {"config": {...}} form,
        # mirroring Mem0MemoryAdapter.
        config = dakera_config.get("config", dakera_config) or {}

        url = (
            config.get("url")
            or config.get("base_url")
            or os.getenv("DAKERA_URL")
            or os.getenv("DAKERA_API_URL")
            or "http://localhost:3000"
        )
        api_key = config.get("api_key") or os.getenv("DAKERA_API_KEY")

        self.agent_id = (
            config.get("agent_id")
            or os.getenv("DAKERA_AGENT_ID")
            or "praisonai"
        )
        self.short_term_type = config.get("short_term_type", "working")
        self.long_term_type = config.get("long_term_type", "episodic")
        self.default_importance = config.get("default_importance", 0.5)

        self.client = DakeraClient(base_url=url, api_key=api_key)

    # -- helpers ------------------------------------------------------------

    def _store(self, text: str, memory_type: str,
               metadata: Optional[Dict[str, Any]], kwargs: Dict[str, Any]) -> str:
        """Store a memory of ``memory_type`` and return its id."""
        meta = dict(metadata or {})
        # Always strip reserved keys from metadata so they never leak into the
        # stored payload, then let explicit kwargs take precedence over them.
        meta_importance = meta.pop("importance", None)
        meta_session_id = meta.pop("session_id", None)
        meta_tags = meta.pop("tags", None)

        importance = kwargs.get("importance")
        if importance is None:
            importance = (
                meta_importance if meta_importance is not None else self.default_importance
            )
        session_id = kwargs.get("session_id") or meta_session_id
        tags = kwargs.get("tags") or meta_tags

        result = self.client.store_memory(
            agent_id=self.agent_id,
            content=text,
            memory_type=memory_type,
            importance=importance,
            metadata=meta or None,
            session_id=session_id,
            tags=tags,
        )
        # store_memory returns the stored memory dict.
        return str(result.get("id", "")) if isinstance(result, dict) else str(result)

    def _search(self, query: str, memory_type: str,
                limit: int, kwargs: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Recall memories of ``memory_type`` matching ``query``."""
        response = self.client.recall(
            agent_id=self.agent_id,
            query=query,
            top_k=limit,
            memory_type=memory_type,
            min_importance=kwargs.get("min_importance"),
        )
        return [self._to_result(m) for m in response.memories]

    @staticmethod
    def _to_result(memory: Any) -> Dict[str, Any]:
        """Normalise a Dakera memory object into PraisonAI's result dict shape."""
        return {
            "id": str(getattr(memory, "id", "")),
            "text": getattr(memory, "content", ""),
            "metadata": getattr(memory, "metadata", None) or {},
            "score": getattr(memory, "score", None),
            "memory_type": getattr(memory, "memory_type", None),
        }

    # -- MemoryProtocol -----------------------------------------------------

    def store_short_term(self, text: str, metadata: Optional[Dict[str, Any]] = None,
                         **kwargs) -> str:
        """Store content in short-term (``working``) memory."""
        return self._store(text, self.short_term_type, metadata, kwargs)

    def search_short_term(self, query: str, limit: int = 5,
                          **kwargs) -> List[Dict[str, Any]]:
        """Search short-term (``working``) memory."""
        return self._search(query, self.short_term_type, limit, kwargs)

    def store_long_term(self, text: str, metadata: Optional[Dict[str, Any]] = None,
                        **kwargs) -> str:
        """Store content in long-term (``episodic``) memory."""
        return self._store(text, self.long_term_type, metadata, kwargs)

    def search_long_term(self, query: str, limit: int = 5,
                         **kwargs) -> List[Dict[str, Any]]:
        """Search long-term (``episodic``) memory."""
        return self._search(query, self.long_term_type, limit, kwargs)

    def get_all_memories(self, **kwargs) -> List[Dict[str, Any]]:
        """Return all memories for the agent (no embedding required)."""
        from dakera import BatchRecallRequest

        limit = kwargs.get("limit", 1000)
        response = self.client.batch_recall(
            BatchRecallRequest(agent_id=self.agent_id, limit=limit)
        )
        return [self._to_result(m) for m in response.memories]

    # -- DeletableMemoryProtocol -------------------------------------------

    def delete_memory(self, memory_id: str,
                      memory_type: Optional[str] = None) -> bool:
        """Delete a specific memory by id. Returns True on success."""
        try:
            self.client.forget(agent_id=self.agent_id, memory_id=memory_id)
            return True
        except Exception as e:
            logger.warning(
                f"Dakera delete_memory({memory_id}) failed for agent "
                f"'{self.agent_id}': {e}"
            )
            return False

    def delete_memories(self, memory_ids: List[str]) -> int:
        """Delete multiple memories by id. Returns the number deleted."""
        return sum(1 for mid in memory_ids if self.delete_memory(mid))

    # -- ResettableMemoryProtocol ------------------------------------------

    def _reset_type(self, memory_type: str) -> None:
        from dakera import BatchForgetRequest, BatchMemoryFilter

        self.client.batch_forget(
            BatchForgetRequest(
                agent_id=self.agent_id,
                filter=BatchMemoryFilter(memory_type=memory_type),
            )
        )

    def reset_short_term(self) -> None:
        """Clear all short-term (``working``) memory for the agent."""
        self._reset_type(self.short_term_type)

    def reset_long_term(self) -> None:
        """Clear all long-term (``episodic``) memory for the agent."""
        self._reset_type(self.long_term_type)
