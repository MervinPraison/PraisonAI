import os
import sqlite3
import json
import time
import asyncio
import shutil
import threading
from typing import Any, Dict, List, Optional, Union, Literal
import logging
from praisonaiagents._logging import get_logger
from datetime import datetime, timezone
from uuid import uuid4

# Decomposed memory functionality - imported as mixins for backward compatibility
from .core import MemoryCoreMixin

# Protocol-driven imports (AGENTS.md compliant)
from .protocols import MemoryProtocol
from .adapters import get_memory_adapter, get_first_available_memory_adapter
from .adapters.sqlite_adapter import (
    SqliteMemoryAdapter,
    _metadata_user_id,
    _owner_key,
    _register_ltm_search_functions,
    _register_owner_functions,
)
from .adapters.factories import (
    _CHROMA_MEMORY_TIER,
    _chroma_public_metadata,
    sanitize_chroma_metadata,
)
from ..llm.model_providers import default_auxiliary_model

# Disable litellm telemetry before any imports, unless the host chose (T-07)
os.environ.setdefault("LITELLM_TELEMETRY", "False")

# Set up logger using centralized logging utility
logger = get_logger(__name__, extra_data={"subsystem": "memory"})

# Add custom TRACE level (below DEBUG)
TRACE_LEVEL = 5
logging.addLevelName(TRACE_LEVEL, 'TRACE')

# Cache boundary marker for prompt prefix caching optimization.
# Inserted between the stable prefix and the dynamic suffix so prompt-cache-aware
# providers can distinguish the cacheable prefix from the per-turn tail. The value
# must remain stable across turns for the same agent session (no timestamps/ids).
CACHE_BOUNDARY = "--- CACHE_BOUNDARY ---"

# Atlas vector search caps numCandidates and requires limit <= numCandidates.
_ATLAS_MAX_VECTOR_CANDIDATES = 10_000



def _mongo_vector_documents(collection, pipeline):
    """Fall back to text when MongoDB rejects the vector query."""
    try:
        return list(collection.aggregate(pipeline))
    except Exception as exc:
        try:
            from pymongo.errors import OperationFailure
        except ImportError:
            raise exc from None
        if not isinstance(exc, OperationFailure):
            raise
        logger.warning("MongoDB vector search failed (%s); falling back to text search", type(exc).__name__)
        return []


class Memory(MemoryCoreMixin):
    """
    A single-file memory manager covering:
    - Short-term memory (STM) for ephemeral context
    - Long-term memory (LTM) for persistent knowledge
    - Entity memory (structured data about named entities)
    - User memory (preferences/history for each user)
    - Quality score logic for deciding which data to store in LTM
    - Context building from multiple memory sources
    - Graph memory support for complex relationship storage (via Mem0)

    Config example:
    {
      "provider": "rag" or "mem0" or "mongodb" or "none",
      "use_embedding": True,
      "short_db": "short_term.db",
      "long_db": "long_term.db",
      "rag_db_path": "rag_db",   # optional path for local embedding store
      "config": {
        "api_key": "...",       # if mem0 usage
        "org_id": "...",
        "project_id": "...",
        
        # MongoDB configuration (if provider is "mongodb")
        "connection_string": "mongodb://localhost:27017/" or "mongodb+srv://user:pass@cluster.mongodb.net/",
        "database": "praisonai",
        "use_vector_search": True,  # Enable Atlas Vector Search
        "max_pool_size": 50,
        "min_pool_size": 10,
        "max_idle_time": 30000,
        "server_selection_timeout": 5000,
        
        # Graph memory configuration (optional)
        "graph_store": {
          "provider": "neo4j" or "memgraph",
          "config": {
            "url": "neo4j+s://xxx" or "bolt://localhost:7687",
            "username": "neo4j" or "memgraph",
            "password": "xxx"
          }
        },
        
        # Optional additional configurations for graph memory
        "vector_store": {
          "provider": "qdrant",
          "config": {"host": "localhost", "port": 6333}
        },
        "llm": {
          "provider": "openai",
          "config": {"model": "gpt-4o-mini", "api_key": "..."}
        },
        "embedder": {
          "provider": "openai",
          "config": {"model": "text-embedding-3-small", "api_key": "..."}
        }
      }
    }
    
    For Chroma, set `chroma_use_configured_embedder=True` to use the same
    configured embedder for reads and writes in a separate
    `configured-embeddings-v1` directory under `rag_db_path`. This starts
    with an empty collection. It leaves existing vectors in the original
    store. Only use upgraded writers for the new directory, and choose a
    different collection when changing its embedding model.

    Note: Graph memory requires "mem0ai[graph]" installation and works alongside 
    vector-based memory for enhanced relationship-aware retrieval.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None, verbose: int = 0):
        self.cfg = config or {}
        self.verbose = verbose
        
        # Set logger level based on verbose
        if verbose >= 5:
            logger.setLevel(10)  # DEBUG
        else:
            logger.setLevel(30)  # WARNING

        # Suppress noisy loggers from dependencies
        self._configure_dependency_logging()
        
        # Initialize core protocol-driven memory system
        self._init_protocol_driven_memory()
        
        # Backward compatibility: Initialize SQLite-based STM/LTM for legacy API
        self._init_legacy_compatibility()
        
        # Initialize learning manager if configured
        self._learn_manager = None  # Lazy-loaded LearnManager
        self._learn_config = self.cfg.get("learn", None)  # Learn configuration

    def _configure_dependency_logging(self):
        """Suppress verbose logging from heavy dependencies."""
        import logging as _logging
        for logger_name in [
            'chromadb', 'openai', 'httpx', 'httpcore', 'litellm.utils',
            'chromadb.segment.impl.vector.local_persistent_hnsw', 'utils'
        ]:
            get_logger(logger_name).setLevel(_logging.WARNING)

    def _init_protocol_driven_memory(self):
        """Initialize memory using adapter registry (protocol-driven approach)."""
        # Determine provider preference
        provider = self.cfg.get("provider", "rag").lower()
        self._log_verbose(f"Requested memory provider: {provider}")
        
        # Legacy provider aliases live in memory/adapters/registry.py
        from .adapters.registry import (
            MEMORY_PROVIDER_ALIASES, list_memory_adapters, resolve_memory_adapter_name)

        # A provider with no adapter must fail loudly: falling through landed
        # on the SQLite fallback below, so provider="redis" silently produced a
        # local .db file per process.
        adapter_name = resolve_memory_adapter_name(provider)
        if adapter_name is None:
            from ..config.parse_utils import make_preset_error
            raise make_preset_error(
                "memory provider",
                provider,
                sorted(set(list_memory_adapters()) | set(MEMORY_PROVIDER_ALIASES)),
            )
        
        # Try to get preferred adapter, fallback to available ones
        adapter = None
        use_configured_embedder = (
            adapter_name == "chroma" and self.cfg.get("chroma_use_configured_embedder") is True
        )
        provider_explicitly_requested = provider != "rag"
        
        try:
            adapter_config = self._get_adapter_config_for_provider(adapter_name)
            adapter = get_memory_adapter(adapter_name, **adapter_config)
        except RuntimeError as exc:
            if use_configured_embedder:
                raise
            self._log_verbose(
                f"Failed to initialize '{adapter_name}': {exc}",
                logging.WARNING,
            )
            adapter = None
        if use_configured_embedder and adapter is None:
            raise RuntimeError("Configured Chroma memory adapter is unavailable")
        
        if adapter is None:
            # If the provider was explicitly requested, try to give a helpful error message
            if provider_explicitly_requested:
                try:
                    # Try the factory function directly to get the specific ImportError message
                    from .adapters.factories import (
                        create_mem0_memory_adapter,
                        create_chroma_memory_adapter,
                        create_mongodb_memory_adapter,
                        create_dakera_memory_adapter,
                    )
                    factory_map = {
                        "mem0": create_mem0_memory_adapter,
                        "chroma": create_chroma_memory_adapter,
                        "mongodb": create_mongodb_memory_adapter,
                        "dakera": create_dakera_memory_adapter,
                    }
                    if adapter_name in factory_map:
                        # Call the factory to get ImportError with installation hint
                        # or capture successful adapter creation
                        adapter_config = self._get_adapter_config_for_provider(adapter_name)
                        adapter = factory_map[adapter_name](**adapter_config)
                except ImportError:
                    # Re-raise ImportError with installation instructions
                    raise
                # All other exceptions (e.g., ValueError for missing API key) 
                # propagate naturally, preserving backward compatibility
            
            # If factory succeeded, use that adapter
            if adapter is not None:
                self.memory_adapter = adapter
                self.provider = adapter_name
                return
                
            # Falling back changes where the data lives - say so out loud when
            # the user named a specific provider.
            _fallback_log = (
                logger.warning if provider_explicitly_requested else self._log_verbose
            )
            _fallback_log(
                f"Memory provider '{adapter_name}' is not available; falling back "
                f"to a local store. Data will NOT be in '{adapter_name}'."
            )
            # Try each fallback preference individually
            for fallback_provider in ["sqlite", "in_memory"]:
                try:
                    fallback_config = self._get_adapter_config_for_provider(fallback_provider)
                    adapter = get_memory_adapter(fallback_provider, **fallback_config)
                    if adapter:
                        adapter_name = fallback_provider
                        _fallback_log(f"Using fallback memory adapter: {adapter_name}")
                        break
                except Exception as e:
                    self._log_verbose(f"Fallback {fallback_provider} failed: {e}")
                    continue
            
            if not adapter:
                raise RuntimeError("No memory adapters available")
        
        # Store adapter and metadata
        self.memory_adapter = adapter
        self.provider = adapter_name
        self._log_verbose(f"Initialized memory adapter: {adapter_name}")
        
        # Set legacy flags for backward compatibility
        self.use_mem0 = (adapter_name == "mem0")
        self.use_rag = (adapter_name == "chroma") 
        self.use_mongodb = (adapter_name == "mongodb")
        self.use_embedding = adapter_name in ['chroma', 'mongodb']
        
        # Check if adapter supports advanced features
        self.graph_enabled = hasattr(adapter, 'graph_enabled') and adapter.graph_enabled
        
        # Extract embedding model for legacy compatibility
        self.embedder_config = self.cfg.get("embedder", {})
        if isinstance(self.embedder_config, dict):
            embedder_model_config = self.embedder_config.get("config", {})
            self.embedding_model = embedder_model_config.get("model", "text-embedding-3-small")
        else:
            self.embedding_model = "text-embedding-3-small"
        if use_configured_embedder:
            self.embedding_model = adapter.configured_embedding_model

        # Determine embedding dimensions for legacy compatibility
        self.embedding_dimensions = self._get_embedding_dimensions(self.embedding_model)
        
        # Copy adapter attributes to self for backward compatibility
        # This ensures legacy code that checks hasattr(self, 'attribute') still works
        if self.use_mem0 and hasattr(adapter, 'mem0_client'):
            self.mem0_client = adapter.mem0_client
            
        if self.use_rag and hasattr(adapter, 'collection'):
            self.chroma_col = adapter.collection
            self.chroma_client = adapter.client
            self._collection_name = getattr(adapter, 'collection_name', 'memory_store')
            
        if self.use_mongodb:
            if hasattr(adapter, 'client'):
                self.mongo_client = adapter.client
            if hasattr(adapter, 'db'):
                self.mongo_db = adapter.db
            if hasattr(adapter, 'short_collection'):
                self.mongo_short_term = adapter.short_collection
            if hasattr(adapter, 'long_collection'):
                self.mongo_long_term = adapter.long_collection
            # CRITICAL FIX: Copy use_vector_search from adapter to self
            # Without this, lines 579, 758, 857 will crash with AttributeError
            if hasattr(adapter, 'use_vector_search'):
                self.use_vector_search = adapter.use_vector_search
            else:
                self.use_vector_search = False
        else:
            # Initialize use_vector_search to False for non-MongoDB providers
            self.use_vector_search = False

    @staticmethod
    def _configured_embedding_model(embedder_config: Any) -> str:
        """The embedder model as LiteLLM routes it: ``<provider>/<model>`` for non-OpenAI providers.

        A bare local model name (e.g. ``nomic-embed-text`` with provider ``ollama``)
        would otherwise be sent to the OpenAI endpoint. The MongoDB adapter
        builds the name the same way.
        """
        if not isinstance(embedder_config, dict):
            return "text-embedding-3-small"
        model = (embedder_config.get("config") or {}).get("model")
        if not model:
            return "text-embedding-3-small"  # the default is an OpenAI model whatever the provider
        provider = embedder_config.get("provider")
        if provider and provider != "openai" and not model.startswith(f"{provider}/"):
            model = f"{provider}/{model}"
        return model

    @staticmethod
    def _path_safe_suffix(user_id: Any) -> str:
        """Return a filesystem-safe ``_<user_id>`` suffix for default store paths.

        The scoping ``user_id`` doubles as a metadata filter, so it may be any
        string. When it is embedded into default sqlite/chroma paths a raw value
        containing separators or traversal (e.g. ``a/b`` or ``../escape``) would
        create stores outside the project-data dir or break sqlite init. Reject
        path separators/parent refs and keep only path-safe characters; a bare
        store with no user_id keeps the original shared defaults.
        """
        if not user_id:
            return ""
        text = str(user_id)
        if ".." in text or "/" in text or "\\" in text or "\x00" in text:
            raise ValueError(
                "memory user_id must not contain path separators or parent references"
            )
        safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in text.strip())
        return f"_{safe}" if safe else ""

    def _get_adapter_config(self) -> Dict[str, Any]:
        """Get configuration for adapter initialization."""
        # Only include adapter-relevant configuration
        config = {}
        
        # Add embedding model configuration
        embedder_config = self.cfg.get("embedder", {})
        if isinstance(embedder_config, dict):
            embedder_model_config = embedder_config.get("config", {})
            config["embedding_model"] = embedder_model_config.get("model", "text-embedding-3-small")
        else:
            config["embedding_model"] = "text-embedding-3-small"
        
        # Add project data directory paths for file-based adapters
        from ..paths import get_project_data_dir
        project_data = str(get_project_data_dir())
        os.makedirs(project_data, exist_ok=True)

        # When a user_id scopes this store, derive per-user default paths/names so
        # two agents in one process/dir don't silently share one on-disk store.
        # Explicit short_db/long_db/rag_db_path/collection_name always win; a bare
        # store with no user_id keeps the original shared defaults (backwards
        # compatible).
        suffix = self._path_safe_suffix(self.cfg.get("user_id"))

        # ``db_path`` is a documented single-file alias for the sqlite backend
        # (MemoryConfig(backend="sqlite", config={"db_path": ...})). Without this
        # it was silently dropped and both agents fell back to the per-user
        # default paths, so a caller-supplied shared file never took effect and
        # cross-instance recall failed. An explicit short_db/long_db still wins.
        db_path = self.cfg.get("db_path")
        default_short = db_path or os.path.join(project_data, f"short_term{suffix}.db")
        default_long = db_path or os.path.join(project_data, f"long_term{suffix}.db")

        config["short_db"] = self.cfg.get("short_db", default_short)
        config["long_db"] = self.cfg.get("long_db", default_long)
        config["rag_db_path"] = self.cfg.get("rag_db_path", os.path.join(project_data, f"chroma_db{suffix}"))
        config["collection_name"] = self.cfg.get("collection_name", f"memory_store{suffix}")
        config["verbose"] = self.verbose
        
        # Add specific configurations for different adapters
        if "config" in self.cfg:
            config["config"] = self.cfg["config"]
        
        return config

    def _get_adapter_config_for_provider(self, provider_name: str) -> Dict[str, Any]:
        """Get configuration tailored for specific provider."""
        base_config = self._get_adapter_config()
        
        # Filter configuration based on provider requirements
        if provider_name == "sqlite":
            return {
                "short_db": base_config["short_db"],
                "long_db": base_config["long_db"],
                "verbose": base_config["verbose"]
            }
        elif provider_name == "in_memory":
            return {
                "verbose": base_config.get("verbose", 0)
            }
        elif provider_name == "chroma" and self.cfg.get("chroma_use_configured_embedder") is True:
            base_config["use_configured_embedder"] = True
            base_config["embedding_model"] = self._configured_embedding_model(self.cfg.get("embedder", {}))
            return base_config
        elif provider_name in ["mem0", "mongodb", "dakera"]:
            # These adapters read their own keys (connection_string, api_key,
            # url, ...) from a nested "config". MemoryConfig(config={...}) puts
            # the same keys next to "provider", so collect them from there.
            if "config" not in base_config:
                own = {
                    key: value for key, value in self.cfg.items()
                    if key not in base_config and key not in ("provider", "db_path", "learn", "user_id")
                }
                if own:
                    base_config["config"] = own
            return base_config
        elif provider_name == "chroma":
            return base_config
        else:
            # Default: return base config and let adapter handle filtering
            return base_config

    def _init_legacy_compatibility(self):
        """Initialize legacy compatibility layer for direct SQLite access."""
        # For backward compatibility, maintain direct SQLite connections
        # This ensures existing code that accesses _get_stm_conn() still works
        from ..paths import get_project_data_dir
        project_data = str(get_project_data_dir())

        # Scope legacy direct-SQLite defaults by user_id so this path matches the
        # per-user store paths derived in _get_adapter_config (explicit paths win).
        suffix = self._path_safe_suffix(self.cfg.get("user_id"))

        # Honor the ``db_path`` single-file alias here too so the legacy direct
        # connections (_get_stm_conn/_get_ltm_conn) point at the caller-supplied
        # file, matching _get_adapter_config. Explicit short_db/long_db still win.
        db_path = self.cfg.get("db_path")
        default_short = db_path or os.path.join(project_data, f"short_term{suffix}.db")
        default_long = db_path or os.path.join(project_data, f"long_term{suffix}.db")

        self.short_db = self.cfg.get("short_db", default_short)
        self.long_db = self.cfg.get("long_db", default_long)
        
        # Only create separate SQLite adapter if primary adapter is not SQLite
        if self.provider != "sqlite":
            self._sqlite_adapter = SqliteMemoryAdapter(
                short_db=self.short_db,
                long_db=self.long_db,
                verbose=self.verbose
            )
        else:
            # Reuse the primary adapter
            self._sqlite_adapter = self.memory_adapter
        
        # Thread-local storage and locks (for legacy compatibility)
        self._local = self._sqlite_adapter._local
        self._write_lock = self._sqlite_adapter._write_lock
        self._all_connections = self._sqlite_adapter._all_connections
        self._connection_lock = self._sqlite_adapter._connection_lock

    @staticmethod
    def _resolve_batch_target(method_name: str) -> str:
        """Map a staged write name to its ``store_*`` persistence method."""
        target = method_name.replace("add_", "store_", 1)
        if target not in ("store_short_term", "store_long_term"):
            raise ValueError(f"Unsupported staged memory write {method_name!r}")
        return target

    def commit_memory_batch(
        self,
        writes: List[tuple],
        *,
        deadline: float,
        commit_guard: Any = None,
    ) -> None:
        """Persist a batch of staged memory writes.

        Mirrors ``FileMemory.commit_memory_batch`` so the pre-compaction fact
        flush (compaction/memory_flush.py) durably commits extracted facts for
        sqlite/chroma/mongodb/mem0 backends instead of raising and being
        swallowed. Each staged tuple is ``(method_name, args, kwargs)`` produced
        by _StagedMemory; ``add_*`` names map to the ``store_*`` equivalents.

        The ``store_*`` methods serialize their own SQLite writes with
        ``_write_lock``; this method therefore must NOT hold that lock while
        calling them (it is a non-reentrant ``threading.Lock`` and doing so
        would deadlock). Each write goes through ``commit_guard.commit`` so a
        write is skipped once the flush has been cancelled or the shared
        ``deadline`` has passed, honoring the same atomic-commit contract as the
        file backend.
        """
        for method_name, args, kwargs in writes:
            target = self._resolve_batch_target(method_name)
            store = getattr(self, target)
            authorized = self._authorize_commit(
                lambda store=store, args=args, kwargs=kwargs: store(*args, **kwargs),
                deadline=deadline,
                commit_guard=commit_guard,
            )
            if not authorized:
                return

    async def acommit_memory_batch(
        self,
        writes: List[tuple],
        *,
        deadline: float,
        commit_guard: Any = None,
    ) -> None:
        """Async variant preferring ``store_*_async`` when available.

        Blocking ``store_*`` work is offloaded to a worker thread so the event
        loop is never blocked, and each write is gated by the same deadline /
        cancellation guard as the sync path so late or cancelled facts are not
        persisted after compaction resumes.
        """
        import inspect

        for method_name, args, kwargs in writes:
            if self._commit_expired(deadline, commit_guard):
                return
            target = self._resolve_batch_target(method_name)
            async_method = getattr(self, f"{target}_async", None)
            if async_method is not None:
                if self._commit_expired(deadline, commit_guard):
                    return
                result = async_method(*args, **kwargs)
                if inspect.isawaitable(result):
                    await result
                continue

            store = getattr(self, target)
            authorized = await asyncio.to_thread(
                self._authorize_commit,
                lambda store=store, args=args, kwargs=kwargs: store(*args, **kwargs),
                deadline=deadline,
                commit_guard=commit_guard,
            )
            if not authorized:
                return

    @staticmethod
    def _commit_expired(deadline: float, commit_guard: Any) -> bool:
        """True once the flush was cancelled or the shared deadline has passed."""
        if commit_guard is not None and getattr(commit_guard, "cancelled", False):
            return True
        return time.monotonic() >= deadline

    def _authorize_commit(
        self, operation: Any, *, deadline: float, commit_guard: Any
    ) -> bool:
        """Run ``operation`` under the guard's atomic-commit gate.

        Returns ``False`` (and skips the write) once cancelled or past the
        deadline. When no guard is supplied, fall back to a plain deadline
        check so callers outside the flush path still behave correctly.
        """
        if commit_guard is not None and hasattr(commit_guard, "commit"):
            return commit_guard.commit(operation, deadline=deadline)
        if self._commit_expired(deadline, commit_guard):
            return False
        operation()
        return True

    def _get_stm_conn(self):
        """Get thread-local short-term memory SQLite connection."""
        if not hasattr(self._local, 'stm_conn') or self._local.stm_conn is None:
            # Hardened factory: WAL where the filesystem supports it, safe
            # DELETE fallback on NFS/SMB/FUSE/virtiofs (Issue #5264).
            from ..storage.sqlite import connect as _sqlite_connect

            self._local.stm_conn = _sqlite_connect(
                self.short_db,
                check_same_thread=False,  # Allow cross-thread cleanup
                timeout=30.0,  # 30 second timeout for lock contention
                busy_timeout_ms=30000,  # 30 seconds
            )
            _register_owner_functions(self._local.stm_conn)
            # The direct-SQLite paths read and write short_mem; create it so a
            # first search or fallback write cannot fail on a missing table (R-02).
            self._local.stm_conn.execute(
                "CREATE TABLE IF NOT EXISTS short_mem (id TEXT PRIMARY KEY, content TEXT, meta TEXT, created_at REAL)"
            )
            self._local.stm_conn.commit()
            
            # Register connection for cleanup (also reclaims dead threads' connections)
            self._sqlite_adapter._register_connection(self._local.stm_conn)
        return self._local.stm_conn

    def _get_ltm_conn(self):
        """Get thread-local long-term memory SQLite connection."""
        if not hasattr(self._local, 'ltm_conn') or self._local.ltm_conn is None:
            # Hardened factory: WAL where the filesystem supports it, safe
            # DELETE fallback on NFS/SMB/FUSE/virtiofs (Issue #5264).
            from ..storage.sqlite import connect as _sqlite_connect

            self._local.ltm_conn = _sqlite_connect(
                self.long_db,
                check_same_thread=False,  # Allow cross-thread cleanup
                timeout=30.0,  # 30 second timeout for lock contention
                busy_timeout_ms=30000,  # 30 seconds
            )
            _register_ltm_search_functions(self._local.ltm_conn)
            # The direct-SQLite paths read and write long_mem; create it so a
            # first search or fallback write cannot fail on a missing table (R-02).
            self._local.ltm_conn.execute(
                "CREATE TABLE IF NOT EXISTS long_mem (id TEXT PRIMARY KEY, content TEXT, meta TEXT, created_at REAL)"
            )
            self._local.ltm_conn.commit()
            
            # Register connection for cleanup (also reclaims dead threads' connections)
            self._sqlite_adapter._register_connection(self._local.ltm_conn)
        return self._local.ltm_conn

    def _log_verbose(self, msg: str, level: int = logging.INFO):
        """Only log if verbose >= 5"""
        if self.verbose >= 5:
            logger.log(level, msg)

    def _emit_memory_event(self, event_type: str, memory_type: str, 
                           content_length: int = 0, query: str = "", 
                           result_count: int = 0, top_score: float = None,
                           metadata: Dict[str, Any] = None):
        """Emit memory trace event if tracing is enabled (zero overhead when disabled)."""
        try:
            from ..trace.context_events import get_context_emitter
            emitter = get_context_emitter()
            if not emitter.enabled:
                return
            agent_name = self.cfg.get("agent_name", "unknown")
            if event_type == "store":
                emitter.memory_store(agent_name, memory_type, content_length, metadata)
            elif event_type == "search":
                emitter.memory_search(agent_name, query, result_count, memory_type, top_score)
        except Exception as e:
            # Silent fail - tracing should never break memory operations
            # But log at debug level for troubleshooting
            logger.debug(f"Memory trace emit failed: {e}")

    # -------------------------------------------------------------------------
    #                          Initialization
    # -------------------------------------------------------------------------

    def _init_chroma(self):
        """Initialize a local Chroma client for embedding-based search."""
        try:
            # Create directory if it doesn't exist
            rag_path = self.cfg.get("rag_db_path", "chroma_db")
            os.makedirs(rag_path, exist_ok=True)

            # Get chromadb lazily
            try:
                import chromadb
                from chromadb.config import Settings as ChromaSettings
            except ImportError as exc:
                raise ImportError(
                    "chromadb is required for the rag memory provider. "
                    "Install with: pip install 'praisonaiagents[memory]'"
                ) from exc

            # Initialize ChromaDB with persistent storage
            from .adapters.factories import _create_chroma_client
            self.chroma_client = _create_chroma_client(chromadb, ChromaSettings, rag_path)

            collection_name = self.cfg.get("collection_name", "memory_store")
            self._collection_name = collection_name
            try:
                self.chroma_col = self.chroma_client.get_collection(name=collection_name)
                self._log_verbose("Using existing ChromaDB collection")
            except Exception as e:
                self._log_verbose(f"Collection '{collection_name}' not found. Creating new collection. Error: {e}")
                self.chroma_col = self.chroma_client.create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                self._log_verbose("Created new ChromaDB collection")

        except Exception as e:
            self._log_verbose(f"Failed to initialize ChromaDB: {e}", logging.ERROR)
            self.use_rag = False


    _QUERY_EMBEDDING_CACHE_MAXSIZE = 64

    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for text using the unified embedding module.

        Reuses a small per-instance thread-safe LRU cache keyed by
        ``(self.embedding_model, text)`` so back-to-back searches in
        ``build_context_for_task`` (short-term, long-term, entity) and
        repeated turns with the same goal avoid redundant embedding calls.
        """
        from collections import OrderedDict

        model = getattr(self, "embedding_model", None)
        cache_key = (
            (model, text)
            if isinstance(text, str) and (model is None or isinstance(model, str))
            else None
        )
        lock = self.__dict__.setdefault("_embedding_cache_lock", threading.Lock())
        cache = self.__dict__.setdefault("_embedding_cache", OrderedDict())

        if cache_key is not None:
            with lock:
                cached = cache.get(cache_key)
                if cached is not None:
                    cache.move_to_end(cache_key)
                    return list(cached)

        try:
            from praisonaiagents.embedding import embedding
            result = embedding(text, model=model)
            raw_vec = result.embeddings[0] if result.embeddings else None
            vec = raw_vec if raw_vec else None
            if vec is not None and cache_key is not None:
                stored = list(vec)
                with lock:
                    cache[cache_key] = stored
                    cache.move_to_end(cache_key)
                    while len(cache) > self._QUERY_EMBEDDING_CACHE_MAXSIZE:
                        cache.popitem(last=False)
                return list(stored)
            return vec
        except Exception as e:
            self._log_verbose(f"Error getting embedding: {e}", logging.ERROR)
            return None

    def _get_embedding_dimensions(self, model_name: str) -> int:
        """Get embedding dimensions based on model name."""
        from praisonaiagents.embedding import get_dimensions
        return get_dimensions(model_name)

    # -------------------------------------------------------------------------
    #                      Basic Quality Score Computation
    # -------------------------------------------------------------------------
    def compute_quality_score(
        self,
        completeness: float,
        relevance: float,
        clarity: float,
        accuracy: float,
        weights: Dict[str, float] = None
    ) -> float:
        """
        Combine multiple sub-metrics into one final score, as an example.

        Args:
            completeness (float): 0-1
            relevance (float): 0-1
            clarity (float): 0-1
            accuracy (float): 0-1
            weights (Dict[str, float]): optional weighting like {"completeness": 0.25, "relevance": 0.3, ...}

        Returns:
            float: Weighted average 0-1
        """
        if not weights:
            weights = {
                "completeness": 0.25,
                "relevance": 0.25,
                "clarity": 0.25,
                "accuracy": 0.25
            }
        total = (completeness * weights["completeness"]
                 + relevance   * weights["relevance"]
                 + clarity     * weights["clarity"]
                 + accuracy    * weights["accuracy"]
                )
        return round(total, 3)  # e.g. round to 3 decimal places

    # -------------------------------------------------------------------------
    #                           Short-Term Methods
    # -------------------------------------------------------------------------
    def store_short_term(
        self,
        text: str,
        metadata: Dict[str, Any] = None,
        completeness: float = None,
        relevance: float = None,
        clarity: float = None,
        accuracy: float = None,
        weights: Dict[str, float] = None,
        evaluator_quality: float = None,
        trust=None,
        origin: Optional[str] = None,
    ):
        """Store in short-term memory with optional quality metrics"""
        logger.info(f"Storing in short-term memory: {text[:100]}...")
        logger.info(f"Metadata: {metadata}")
        
        metadata = self._process_quality_metrics(
            metadata, completeness, relevance, clarity, 
            accuracy, weights, evaluator_quality
        )
        metadata = self._stamp_provenance(metadata, trust, origin)
        metadata = self._stamp_user_id(metadata)
        logger.info(f"Processed metadata: {metadata}")
        
        # Generate unique ID and timestamp once
        ident = uuid4().hex
        created_at = time.time()
        
        # Protocol-driven storage: Try adapter first if available
        adapter_success = False
        if hasattr(self, 'memory_adapter') and self.memory_adapter:
            try:
                result_id = self.memory_adapter.store_short_term(text, metadata=metadata)
                logger.info(f"Successfully stored via memory adapter with ID: {result_id}")
                adapter_success = True
                ident = result_id  # Use adapter-provided ID
            except Exception as e:
                if getattr(self.memory_adapter, "configured_embedding_model", None) is not None:
                    raise
                logger.warning(f"Failed to store via memory adapter, falling back to direct storage: {e}")
        
        # Only use direct storage if adapter failed or doesn't exist
        if not adapter_success:
            # Store in MongoDB if enabled
            if self.use_mongodb and hasattr(self, "mongo_short_term"):
                try:
                    doc = {
                        "_id": ident,
                        "content": text,
                        "metadata": metadata,
                        "created_at": datetime.now(timezone.utc),
                        "memory_type": "short_term"
                    }
                    self.mongo_short_term.insert_one(doc)
                    logger.info(f"Successfully stored in MongoDB short-term memory with ID: {ident}")
                except Exception as e:
                    logger.error(f"Failed to store in MongoDB short-term memory: {e}")
                    raise

            # Existing SQLite store logic (with write lock for concurrency safety)
            try:
                conn = self._get_stm_conn()
                with self._write_lock:  # Serialize write operations
                    conn.execute(
                        "INSERT INTO short_mem (id, content, meta, created_at) VALUES (?,?,?,?)",
                        (ident, text, json.dumps(metadata), created_at)
                    )
                    conn.commit()
                logger.info(f"Successfully stored in SQLite short-term memory with ID: {ident}")
            except Exception as e:
                logger.error(f"Failed to store in SQLite short-term memory: {e}")
                if not self.use_mongodb:  # Only raise if we're not using MongoDB as fallback
                    raise
        
        # Emit trace event for memory store
        self._emit_memory_event("store", "short_term", len(text), metadata=metadata)
        return ident

    @staticmethod
    def _build_metadata_filter(
        metadata_filter: Optional[Dict[str, Any]],
        user_id: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        """Merge user_id into metadata_filter for scoped memory search.

        An explicit ``user_id`` always wins so a conflicting
        ``metadata_filter["user_id"]`` can never widen the scope to another
        tenant's data.
        """
        if user_id is None:
            return metadata_filter
        merged = dict(metadata_filter) if metadata_filter else {}
        merged["user_id"] = user_id
        return merged

    @staticmethod
    def _apply_metadata_filter(
        results: List[Dict[str, Any]],
        metadata_filter: Optional[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Post-filter results by metadata for adapters that don't scope natively."""
        if not metadata_filter:
            return results
        return [
            r for r in results
            if all((r.get("metadata") or {}).get(k) == v for k, v in metadata_filter.items())
        ]

    @staticmethod
    def _stamp_provenance(
        metadata: Optional[Dict[str, Any]],
        trust=None,
        origin: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record a provenance/trust signal in a dedicated metadata field.

        The trust value lives in ``metadata["trust"]`` — a structured field the
        model cannot forge through prose — so recall can be gated on it. When
        ``trust`` is omitted the write is left unstamped (treated as trusted by
        default), preserving backward compatibility.
        """
        if trust is None and origin is None:
            return metadata or {}
        from .protocols import MemoryTrust
        metadata = dict(metadata) if metadata else {}
        if trust is not None:
            metadata["trust"] = MemoryTrust(trust).value
        if origin is not None:
            metadata["origin"] = origin
        return metadata

    owner_id = None  # the named user of a session, who wins over the one in cfg
    owner_session_id = None  # the session whose store this is; its writes name it

    @property
    def _default_user_id(self) -> Optional[str]:
        """The user of a write or a context read that names nobody: the gateway turn's, if any."""
        from .scope import get_memory_user_id

        return get_memory_user_id() or self.owner_id or self.cfg.get("user_id")

    def _stamp_user_id(self, metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Default ``metadata["user_id"]`` to this store's configured user_id.

        User-scoped search post-filters on ``metadata.user_id``; without the
        stamp, facts saved via ``agent.store_memory()`` were invisible to the
        same user's recall (#6040). An explicit metadata user_id still wins.
        A session's store also names the session, for ``Session.clear_memory()``.
        """
        owner = {"user_id": self._default_user_id, "session_id": self.owner_session_id}
        return {**{key: value for key, value in owner.items() if value}, **(metadata or {})}

    # The mixin's writers reach the adapter directly, so they are stamped here.
    def store_short_term_structured(self, content: str, metadata: Optional[Dict] = None,
                                    quality_score: Optional[float] = None, user_id: Optional[str] = None,
                                    auto_promote: bool = True, **kwargs):
        if user_id:
            metadata = {"user_id": user_id, **(metadata or {})}
        metadata = self._stamp_user_id(metadata)
        return super().store_short_term_structured(content, metadata, quality_score, user_id, auto_promote, **kwargs)

    async def store_short_term_async(self, content: str, metadata: Optional[Dict] = None, *args, **kwargs) -> str:
        return await super().store_short_term_async(content, self._stamp_user_id(metadata), *args, **kwargs)

    async def store_long_term_async(self, content: str, metadata: Optional[Dict] = None, *args, **kwargs) -> str:
        return await super().store_long_term_async(content, self._stamp_user_id(metadata), *args, **kwargs)

    @staticmethod
    def _fetch_limit(limit, metadata_filter=None, min_trust=None, min_quality=0.0, relevance_cutoff=0.0):
        """Rows to fetch before post-filtering, so filtered-out rows don't use up ``limit``."""
        if metadata_filter or min_trust is not None or min_quality > 0 or relevance_cutoff > 0:
            return limit * 10
        return limit

    @staticmethod
    def _filter_by_trust(
        results: List[Dict[str, Any]],
        min_trust=None,
    ) -> List[Dict[str, Any]]:
        """Drop results whose recorded trust is below ``min_trust``.

        Records without a ``trust`` field are treated as ``TRUSTED`` (legacy
        writes), so the default ``min_trust`` behaviour is unchanged. Passing
        ``min_trust=MemoryTrust.TRUSTED`` fences out ``untrusted``-origin
        content so poisoned memory is not recalled as trusted context.
        """
        if min_trust is None:
            return results
        from .protocols import MemoryTrust
        # Validate the requested threshold strictly: a misspelled/unknown
        # ``min_trust`` must fail loudly rather than silently weakening the gate.
        threshold = MemoryTrust.rank(MemoryTrust(min_trust))

        def _record_trust(record: Dict[str, Any]):
            meta = record.get("metadata")
            if not isinstance(meta, dict):
                return None  # legacy/unnormalized record → treated as TRUSTED
            return meta.get("trust")

        return [
            r for r in results
            if MemoryTrust.rank(_record_trust(r)) >= threshold
        ]

    def search_short_term(
        self, 
        query: str, 
        limit: int = 5,
        min_quality: float = 0.0,
        relevance_cutoff: float = 0.0,
        rerank: bool = False,
        metadata_filter: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
        min_trust=None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Search short-term memory with optional quality/metadata/user/trust filter"""
        self._log_verbose(f"Searching short memory for: {query}")
        metadata_filter = self._build_metadata_filter(metadata_filter, user_id)
        
        if self.use_mem0 and hasattr(self, "mem0_client"):
            # Over-fetch when a metadata_filter is present so scoped results
            # ranked beyond `limit` are still evaluated before truncation.
            fetch_limit = self._fetch_limit(limit, metadata_filter, min_trust, min_quality, relevance_cutoff)
            results = self._mem0_search(query, fetch_limit, metadata_filter, rerank=rerank, **kwargs)
            filtered = [r for r in results if r.get("score", 1.0) >= relevance_cutoff]
            if min_quality > 0:
                filtered = [
                    r for r in filtered
                    if (r.get("metadata") or {}).get("quality", 0.0) >= min_quality
                ]
            filtered = self._apply_metadata_filter(filtered, metadata_filter)
            return self._filter_by_trust(filtered, min_trust)[:limit]
            
        elif self.use_mongodb and hasattr(self, "mongo_short_term"):
            try:
                results = []
                # Over-fetch when a metadata_filter is present so scoped results
                # ranked beyond `limit` survive the post-filter below.
                fetch_limit = self._fetch_limit(limit, metadata_filter, min_trust, min_quality, relevance_cutoff)
                
                # If vector search is enabled and we have embeddings
                if self.use_vector_search and hasattr(self, "_get_embedding"):
                    embedding = self._get_embedding(query)
                    if embedding:
                        # Vector search pipeline
                        pipeline = [
                            {
                                "$vectorSearch": {
                                    "index": "vector_index",
                                    "path": "embedding",
                                    "queryVector": embedding,
                                    "numCandidates": min(fetch_limit * 10, _ATLAS_MAX_VECTOR_CANDIDATES),
                                    "limit": min(fetch_limit, _ATLAS_MAX_VECTOR_CANDIDATES)
                                }
                            },
                            {
                                "$addFields": {
                                    "score": {"$meta": "vectorSearchScore"}
                                }
                            },
                            {
                                "$match": {
                                    "metadata.quality": {"$gte": min_quality},
                                    "score": {"$gte": relevance_cutoff}
                                }
                            }
                        ]
                        
                        for doc in _mongo_vector_documents(self.mongo_short_term, pipeline):
                            results.append({
                                "id": str(doc["_id"]),
                                "text": doc["content"],
                                "metadata": doc.get("metadata", {}),
                                "score": doc.get("score", 1.0)
                            })
                
                # Fallback to text search if no vector results
                if not results:
                    search_filter = {
                        "$text": {"$search": query},
                        "metadata.quality": {"$gte": min_quality}
                    }
                    
                    for doc in self.mongo_short_term.find(search_filter).limit(fetch_limit):
                        results.append({
                            "id": str(doc["_id"]),
                            "text": doc["content"],
                            "metadata": doc.get("metadata", {}),
                            "score": 1.0  # Default score for text search
                        })
                
                results = self._apply_metadata_filter(results, metadata_filter)
                return self._filter_by_trust(results, min_trust)[:limit]
                
            except Exception as e:
                self._log_verbose(f"Error searching MongoDB short-term memory: {e}", logging.ERROR)
                return []
            
        elif self.use_rag and hasattr(self, "chroma_col"):
            try:
                query_embedding = self._get_embedding(query)
                
                if query_embedding is None:
                    self._log_verbose("Failed to get embedding for query", logging.WARNING)
                    return []
                
                # Over-fetch when a metadata_filter is present so scoped results
                # ranked beyond `limit` survive the post-filter below.
                fetch_limit = self._fetch_limit(limit, metadata_filter, min_trust, min_quality, relevance_cutoff)
                resp = self.chroma_col.query(
                    query_embeddings=[query_embedding],
                    n_results=fetch_limit
                )
                
                results = []
                if resp["ids"]:
                    for i in range(len(resp["ids"][0])):
                        metadata = _chroma_public_metadata(resp["metadatas"][0][i]) if resp.get("metadatas") else {}
                        quality = metadata.get("quality", 0.0)
                        score = 1.0 - (resp["distances"][0][i] if "distances" in resp else 0.0)
                        if quality >= min_quality and score >= relevance_cutoff:
                            results.append({
                                "id": resp["ids"][0][i],
                                "text": resp["documents"][0][i],
                                "metadata": metadata,
                                "score": score
                            })
                results = self._apply_metadata_filter(results, metadata_filter)
                return self._filter_by_trust(results, min_trust)[:limit]
            except Exception as e:
                self._log_verbose(f"Error searching ChromaDB: {e}", logging.ERROR)
                return []
        
        else:
            # Delegate to the active adapter whenever one is configured. This
            # mirrors the adapter-agnostic store path (store_short_term uses any
            # configured memory_adapter regardless of provider name), so data
            # stored via a registered adapter (e.g. "dakera") remains findable.
            # Otherwise the legacy short_mem query — never written to when the
            # adapter store succeeded — would always return [].
            if getattr(self, "memory_adapter", None):
                try:
                    # Over-fetch when a metadata_filter is present so post-filtering
                    # can still return up to `limit` scoped results.
                    adapter_limit = self._fetch_limit(limit, metadata_filter, min_trust, min_quality, relevance_cutoff)
                    search = self.memory_adapter.search_short_term
                    owner = (metadata_filter or {}).get("user_id")
                    if owner is not None and getattr(search, "__func__", None) is SqliteMemoryAdapter.search_short_term:
                        kwargs["user_id"] = owner  # before the limit, so that others' rows don't use it up
                    adapter_results = search(query, limit=adapter_limit, **kwargs)
                    adapter_results = self._apply_metadata_filter(adapter_results, metadata_filter)
                    if min_quality > 0:
                        adapter_results = [
                            r for r in adapter_results
                            if r.get("metadata", {}).get("quality", 0.0) >= min_quality
                        ]
                    if relevance_cutoff > 0:
                        adapter_results = [r for r in adapter_results if r.get("score", 1.0) >= relevance_cutoff]
                    adapter_results = self._filter_by_trust(adapter_results, min_trust)
                    final_results = adapter_results[:limit]
                    top_score = final_results[0].get("score") if final_results else None
                    self._emit_memory_event("search", "short_term", query=query,
                                           result_count=len(final_results), top_score=top_score)
                    return final_results
                except Exception as e:
                    self._log_verbose(f"Adapter search_short_term failed, using legacy fallback: {e}", logging.WARNING)
                    # Avoid re-triggering the legacy short_mem schema mismatch.
                    return []

            # Local fallback
            conn = self._get_stm_conn()
            c = conn.cursor()
            fetch_limit = self._fetch_limit(limit, metadata_filter, min_trust, min_quality, relevance_cutoff)
            rows = c.execute(
                "SELECT id, content, meta FROM short_mem WHERE content LIKE ? LIMIT ?",
                (f"%{query}%", fetch_limit)
            ).fetchall()

            results = []
            for row in rows:
                meta = json.loads(row[2] or "{}")
                quality = meta.get("quality", 0.0)
                if quality >= min_quality:
                    results.append({
                        "id": row[0],
                        "text": row[1],
                        "metadata": meta
                    })
            results = self._apply_metadata_filter(results, metadata_filter)
            results = self._filter_by_trust(results, min_trust)[:limit]
            # Emit trace event for memory search
            top_score = results[0].get("score") if results else None
            self._emit_memory_event("search", "short_term", query=query, 
                                   result_count=len(results), top_score=top_score)
            return results

    def reset_short_term(self):
        """Completely clears short-term memory."""
        # Delegate to the active adapter whenever one is configured, mirroring
        # store_short_term/search_short_term. The adapter creates
        # short_term_memory; the legacy short_mem table below is never created
        # by the adapter, so DELETE FROM short_mem would raise.
        if getattr(self, "memory_adapter", None):
            if hasattr(self.memory_adapter, "reset_short_term"):
                self.memory_adapter.reset_short_term()
                if getattr(self, "use_rag", False) and hasattr(self.memory_adapter, "collection"):
                    self.chroma_col = self.memory_adapter.collection
            else:
                logger.warning(
                    f"{type(self.memory_adapter).__name__} does not support "
                    "reset_short_term(); short-term memory was NOT cleared"
                )
            return
        conn = self._get_stm_conn()
        with self._write_lock:  # Serialize write operations
            conn.execute("DELETE FROM short_mem")
            conn.commit()

    # -------------------------------------------------------------------------
    #                           Long-Term Methods
    # -------------------------------------------------------------------------
    def _sanitize_metadata(self, metadata: Dict) -> Dict:
        """Sanitize metadata for ChromaDB - convert to acceptable types"""
        from .adapters.factories import sanitize_chroma_metadata
        return sanitize_chroma_metadata(metadata)

    def store_long_term(
        self,
        text: str,
        metadata: Dict[str, Any] = None,
        completeness: float = None,
        relevance: float = None,
        clarity: float = None,
        accuracy: float = None,
        weights: Dict[str, float] = None,
        evaluator_quality: float = None,
        trust=None,
        origin: Optional[str] = None,
    ):
        """Store in long-term memory with optional quality metrics"""
        logger.info(f"Storing in long-term memory: {text[:100]}...")
        logger.info(f"Initial metadata: {metadata}")
        
        # Process metadata
        metadata = metadata or {}
        metadata = self._process_quality_metrics(
            metadata, completeness, relevance, clarity,
            accuracy, weights, evaluator_quality
        )
        metadata = self._stamp_provenance(metadata, trust, origin)
        metadata = self._stamp_user_id(metadata)
        logger.info(f"Processed metadata: {metadata}")
        
        # Generate unique ID
        ident = uuid4().hex
        created = time.time()

        # Protocol-driven storage: Try adapter first whenever one is configured.
        # This mirrors store_short_term (adapter-agnostic) and keeps storage
        # symmetric with search_long_term, so data stored via a registered
        # adapter (e.g. "dakera") is written to — and later found in — the same
        # place. The dedicated chroma/mem0/mongodb write paths below are only
        # used when no adapter handled the store.
        adapter_success = False
        if getattr(self, "memory_adapter", None):
            try:
                result_id = self.memory_adapter.store_long_term(text, metadata=metadata)
                logger.info(f"Successfully stored via memory adapter with ID: {result_id}")
                adapter_success = True
                ident = result_id  # Use adapter-provided ID (mirrors store_short_term)
            except Exception as e:
                if getattr(self.memory_adapter, "configured_embedding_model", None) is not None:
                    raise
                logger.warning(f"Failed to store via memory adapter, falling back to direct storage: {e}")

        # Store in MongoDB if enabled (first priority)
        if not adapter_success and self.use_mongodb and hasattr(self, "mongo_long_term"):
            try:
                doc = {
                    "_id": ident,
                    "content": text,
                    "metadata": metadata,
                    "created_at": datetime.now(timezone.utc),
                    "memory_type": "long_term"
                }
                
                # Add embedding if vector search is enabled
                if self.use_vector_search:
                    embedding = self._get_embedding(text)
                    if embedding:
                        doc["embedding"] = embedding
                
                self.mongo_long_term.insert_one(doc)
                logger.info(f"Successfully stored in MongoDB long-term memory with ID: {ident}")
            except Exception as e:
                logger.error(f"Failed to store in MongoDB long-term memory: {e}")
                # Continue to SQLite fallback
        
        # Store in SQLite (with write lock for concurrency safety).
        # Skip the legacy long_mem schema for adapter-driven providers: those use
        # the adapter's long_term_memory table and the legacy long_mem table is
        # never created, which would silently drop the write (and search delegates
        # to the adapter, not long_mem). Surface the adapter failure instead.
        if not adapter_success and getattr(self, "memory_adapter", None):
            raise RuntimeError(
                "Long-term store failed via memory adapter; "
                "the legacy long_mem table is not schema-compatible."
            )

        if not adapter_success:
            try:
                conn = self._get_ltm_conn()
                with self._write_lock:  # Serialize write operations
                    conn.execute(
                        "INSERT INTO long_mem (id, content, meta, created_at) VALUES (?,?,?,?)",
                        (ident, text, json.dumps(metadata), created)
                    )
                    conn.commit()
                logger.info(f"Successfully stored in SQLite with ID: {ident}")
            except Exception as e:
                logger.error(f"Error storing in SQLite: {e}")
                if not (self.use_mongodb and hasattr(self, "mongo_long_term")):
                    # Only raise if MongoDB is not available as fallback
                    raise

        # Store in vector database if enabled
        if not adapter_success and self.use_rag and hasattr(self, "chroma_col"):
            try:
                from praisonaiagents.embedding import embedding as get_embedding
                
                logger.info("Getting embeddings...")
                logger.log(TRACE_LEVEL, f"Embedding input text: {text}")
                
                result = get_embedding(text, model=self.embedding_model)
                embedding = result.embeddings[0] if result.embeddings else None
                
                if embedding is None:
                    logger.warning("Failed to get embedding")
                    return
                    
                logger.info("Successfully got embeddings")
                logger.log(TRACE_LEVEL, f"Received embedding of length: {len(embedding)}")
                
                # Sanitize metadata for ChromaDB
                sanitized_metadata = self._sanitize_metadata(metadata)
                sanitized_metadata[_CHROMA_MEMORY_TIER] = "long"

                # Store in ChromaDB with embedding
                self.chroma_col.add(
                    documents=[text],
                    metadatas=[sanitized_metadata] if sanitized_metadata else None,
                    ids=[ident],
                    embeddings=[embedding]
                )
                logger.info(f"Successfully stored in ChromaDB with ID: {ident}")
            except Exception as e:
                logger.error(f"Error storing in ChromaDB: {e}")
        
        elif not adapter_success and self.use_mem0 and hasattr(self, "mem0_client"):
            try:
                self.mem0_client.add(text, metadata=metadata)
                logger.info("Successfully stored in Mem0")
            except Exception as e:
                logger.error(f"Error storing in Mem0: {e}")
        
        # Emit trace event for memory store
        self._emit_memory_event("store", "long_term", len(text), metadata=metadata)
        return ident

    def search_long_term(
        self, 
        query: str, 
        limit: int = 5, 
        relevance_cutoff: float = 0.0,
        min_quality: float = 0.0,
        rerank: bool = False,
        metadata_filter: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
        min_trust=None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Search long-term memory with optional quality/metadata/user/trust filter"""
        self._log_verbose(f"Searching long memory for: {query}")
        self._log_verbose(f"Min quality: {min_quality}")
        metadata_filter = self._build_metadata_filter(metadata_filter, user_id)

        found = []
        # Over-fetch from every backend when a metadata_filter is present so
        # scoped records ranked beyond `limit` survive the post-filter applied
        # before the final `[:limit]` truncation below.
        fetch_limit = self._fetch_limit(limit, metadata_filter, min_trust, min_quality, relevance_cutoff)

        if self.use_mem0 and hasattr(self, "mem0_client"):
            results = self._mem0_search(query, fetch_limit, metadata_filter, rerank=rerank, **kwargs)
            # Filter by quality
            filtered = [r for r in results if (r.get("metadata") or {}).get("quality", 0.0) >= min_quality]
            logger.info(f"Found {len(filtered)} results in Mem0")
            found.extend(filtered)

        if not found and self.use_mongodb and hasattr(self, "mongo_long_term"):
            try:
                results = []
                
                # If vector search is enabled and we have embeddings
                if self.use_vector_search:
                    embedding = self._get_embedding(query)
                    if embedding:
                        # Vector search pipeline
                        pipeline = [
                            {
                                "$vectorSearch": {
                                    "index": "vector_index",
                                    "path": "embedding",
                                    "queryVector": embedding,
                                    "numCandidates": min(fetch_limit * 10, _ATLAS_MAX_VECTOR_CANDIDATES),
                                    "limit": min(fetch_limit, _ATLAS_MAX_VECTOR_CANDIDATES)
                                }
                            },
                            {
                                "$addFields": {
                                    "score": {"$meta": "vectorSearchScore"}
                                }
                            },
                            {
                                "$match": {
                                    "metadata.quality": {"$gte": min_quality},
                                    "score": {"$gte": relevance_cutoff}
                                }
                            }
                        ]
                        
                        for doc in _mongo_vector_documents(self.mongo_long_term, pipeline):
                            text = doc["content"]
                            # Add memory record citation
                            if "(Memory record:" not in text:
                                text = f"{text} (Memory record: {str(doc['_id'])})"
                            results.append({
                                "id": str(doc["_id"]),
                                "text": text,
                                "metadata": doc.get("metadata", {}),
                                "score": doc.get("score", 1.0)
                            })
                
                # Fallback to text search if no vector results
                if not results:
                    search_filter = {
                        "$text": {"$search": query},
                        "metadata.quality": {"$gte": min_quality}
                    }
                    
                    for doc in self.mongo_long_term.find(search_filter).limit(fetch_limit):
                        text = doc["content"]
                        # Add memory record citation
                        if "(Memory record:" not in text:
                            text = f"{text} (Memory record: {str(doc['_id'])})"
                        results.append({
                            "id": str(doc["_id"]),
                            "text": text,
                            "metadata": doc.get("metadata", {}),
                            "score": 1.0  # Default score for text search
                        })
                
                logger.info(f"Found {len(results)} results in MongoDB")
                found.extend(results)
                
            except Exception as e:
                self._log_verbose(f"Error searching MongoDB long-term memory: {e}", logging.ERROR)
                # Fall through to SQLite search

        if not found and self.use_rag and hasattr(self, "chroma_col"):
            try:
                query_embedding = self._get_embedding(query)
                
                if query_embedding is None:
                    self._log_verbose("Failed to get embedding for query", logging.WARNING)
                else:
                    # Search ChromaDB with embedding
                    resp = self.chroma_col.query(
                        query_embeddings=[query_embedding],
                        n_results=fetch_limit,
                        include=["documents", "metadatas", "distances"]
                    )
                    
                    results = []
                    if resp["ids"]:
                        for i in range(len(resp["ids"][0])):
                            metadata = _chroma_public_metadata(resp["metadatas"][0][i]) if resp.get("metadatas") else {}
                            text = resp["documents"][0][i]
                            # Add memory record citation
                            text = f"{text} (Memory record: {resp['ids'][0][i]})"
                            found.append({
                                "id": resp["ids"][0][i],
                                "text": text,
                                "metadata": metadata,
                                "score": 1.0 - (resp["distances"][0][i] if "distances" in resp else 0.0)
                            })
                    logger.info(f"Found {len(found)} results in ChromaDB")

            except Exception as e:
                self._log_verbose(f"Error searching ChromaDB: {e}", logging.ERROR)

        # Delegate to the active adapter whenever one is configured. This mirrors
        # the adapter-agnostic store path (store_long_term uses any configured
        # memory_adapter regardless of provider name), so data stored via a
        # registered adapter (e.g. "dakera") remains findable rather than being
        # lost to the legacy long_mem query that was never written to.
        # mem0 was asked above, for the right user; its adapter reads the same store.
        if not found and getattr(self, "memory_adapter", None) and not (
                self.use_mem0 and hasattr(self, "mem0_client")):
            try:
                # Over-fetch when a metadata_filter is present so post-filtering
                # can still return up to `limit` scoped results.
                adapter_limit = self._fetch_limit(limit, metadata_filter, min_trust, min_quality, relevance_cutoff)
                search = self.memory_adapter.search_long_term
                if getattr(search, "__func__", None) is SqliteMemoryAdapter.search_long_term:
                    owner = (metadata_filter or {}).get("user_id")
                    if owner is not None:
                        kwargs["user_id"] = owner  # before the limit, so that others' rows don't use it up
                    category = (metadata_filter or {}).get("category")
                    if isinstance(category, str):
                        kwargs["_category"] = category
                adapter_results = search(query, limit=adapter_limit, **kwargs)
                adapter_results = self._apply_metadata_filter(adapter_results, metadata_filter)
                if min_quality > 0:
                    adapter_results = [
                        r for r in adapter_results
                        if r.get("metadata", {}).get("quality", 0.0) >= min_quality
                    ]
                if relevance_cutoff > 0:
                    adapter_results = [r for r in adapter_results if r.get("score", 1.0) >= relevance_cutoff]
                adapter_results = self._filter_by_trust(adapter_results, min_trust)
                final_results = adapter_results[:limit]
                top_score = final_results[0].get("score") if final_results else None
                self._emit_memory_event("search", "long_term", query=query,
                                       result_count=len(final_results), top_score=top_score)
                return final_results
            except Exception as e:
                self._log_verbose(f"Adapter search_long_term failed, using legacy fallback: {e}", logging.WARNING)
                # Avoid re-triggering the legacy long_mem schema mismatch.
                return []

        # Configured Chroma search stays within its model-bound collection.
        if not self._uses_configured_chroma():
            conn = self._get_ltm_conn()
            c = conn.cursor()
            rows = c.execute(
                "SELECT id, content, meta, created_at FROM long_mem WHERE content LIKE ? LIMIT ?",
                (f"%{query}%", fetch_limit)
            ).fetchall()

            for row in rows:
                meta = json.loads(row[2] or "{}")
                text = row[1]
                # Add memory record citation if not already present
                if "(Memory record:" not in text:
                    text = f"{text} (Memory record: {row[0]})"
                # Only add if not already found by ChromaDB/Mem0
                if not any(f["id"] == row[0] for f in found):
                    found.append({
                        "id": row[0],
                        "text": text,
                        "metadata": meta,
                        "created_at": row[3]
                    })
            logger.info(f"Found {len(found)} total results after SQLite")

        results = found

        # Scope by metadata_filter/user_id if requested
        results = self._apply_metadata_filter(results, metadata_filter)

        # Filter by quality if needed
        if min_quality > 0:
            self._log_verbose(f"Found {len(results)} initial results")
            results = [
                r for r in results 
                if r.get("metadata", {}).get("quality", 0.0) >= min_quality
            ]
            self._log_verbose(f"After quality filter: {len(results)} results")

        # Apply relevance cutoff if specified
        if relevance_cutoff > 0:
            results = [r for r in results if r.get("score", 1.0) >= relevance_cutoff]
            logger.info(f"After relevance filter: {len(results)} results")

        # Gate recall by provenance/trust: untrusted-origin content is dropped
        # when the caller requests a minimum trust (e.g. a gateway bot recalling
        # only trusted context), so poisoned memory never re-enters as trusted.
        results = self._filter_by_trust(results, min_trust)

        final_results = results[:limit]
        # Emit trace event for memory search
        top_score = final_results[0].get("score") if final_results else None
        self._emit_memory_event("search", "long_term", query=query, 
                               result_count=len(final_results), top_score=top_score)
        return final_results

    def reset_long_term(self):
        """Clear local LTM DB, plus Chroma, MongoDB, or mem0 if in use."""
        # Delegate to the active adapter whenever one is configured, mirroring
        # store_long_term/search_long_term. The adapter creates long_term_memory;
        # the legacy long_mem table below is never created by the adapter, so
        # DELETE FROM long_mem would raise.
        if getattr(self, "memory_adapter", None):
            if hasattr(self.memory_adapter, "reset_long_term"):
                self.memory_adapter.reset_long_term()
                if getattr(self, "use_rag", False) and hasattr(self.memory_adapter, "collection"):
                    self.chroma_col = self.memory_adapter.collection
            else:
                logger.warning(
                    f"{type(self.memory_adapter).__name__} does not support "
                    "reset_long_term(); long-term memory was NOT cleared"
                )
            return
        conn = self._get_ltm_conn()
        with self._write_lock:  # Serialize write operations
            conn.execute("DELETE FROM long_mem")
            conn.commit()

        if self.use_mem0 and hasattr(self, "mem0_client"):
            # Mem0 has no universal reset API. Could implement partial or no-op.
            pass
        if self.use_mongodb and hasattr(self, "mongo_long_term"):
            try:
                self.mongo_long_term.delete_many({})
                self._log_verbose("MongoDB long-term memory cleared")
            except Exception as e:
                self._log_verbose(f"Error clearing MongoDB long-term memory: {e}", logging.ERROR)
        if self.use_rag and hasattr(self, "chroma_client"):
            # Scope the reset to this instance's own collection. A full
            # ``chroma_client.reset()`` wipes *every* collection in the shared
            # persistent store, destroying other agents' long-term memory that
            # happens to live in the same directory.
            collection_name = getattr(self, "_collection_name", "memory_store")
            try:
                self.chroma_client.delete_collection(name=collection_name)
            except Exception as e:
                # Surface the failure instead of swallowing it: reopening the
                # unchanged collection below would otherwise let the caller
                # believe the reset succeeded while the long-term memories
                # remain fully available.
                self._log_verbose(
                    f"Error deleting ChromaDB collection '{collection_name}': {e}",
                    logging.ERROR,
                )
                raise
            self._init_chroma()         # recreate only this collection

    # -------------------------------------------------------------------------
    #                       Selective Deletion Methods
    # -------------------------------------------------------------------------
    
    @staticmethod
    def _chroma_memory_filter(user_id, tier=None):
        owner_filter = {"user_id": user_id} if user_id else None
        tier_filter = {_CHROMA_MEMORY_TIER: tier} if tier is not None else None
        if owner_filter and tier_filter:
            return {"$and": [owner_filter, tier_filter]}
        return owner_filter or tier_filter

    def _delete_chroma_memory(self, memory_id: str, *, tier=None, allow_unmarked_long=False) -> bool:
        """Delete a scoped Chroma row and clear the corresponding SQLite tier copies."""
        user_id = self._default_user_id
        selection: Dict[str, Any] = {"ids": [memory_id]}
        owner_filter = self._chroma_memory_filter(user_id)
        if owner_filter:
            selection["where"] = owner_filter

        try:
            matches = self.chroma_col.get(**selection, include=["metadatas"])
            if matches["ids"]:
                metadata = matches.get("metadatas") or [None]
                record_tier = (metadata[0] or {}).get(_CHROMA_MEMORY_TIER)
                if tier is not None and record_tier != tier:
                    legacy_exact_long = (
                        tier == "long" and record_tier is None and allow_unmarked_long
                        and not self._uses_configured_chroma()
                    )
                    if not legacy_exact_long:
                        return False
                if tier is not None and record_tier == tier:
                    selection["where"] = self._chroma_memory_filter(user_id, tier)
                self.chroma_col.delete(**selection)
        except Exception as exc:
            self._log_verbose(f"Error looking up or deleting ChromaDB memory: {exc}", logging.ERROR)
            return False

        removed = bool(matches["ids"])
        tiers = ("short", "long") if tier is None else (tier,)
        for selected_tier in tiers:
            if self._delete_chroma_sqlite_copy(memory_id, tier=selected_tier, user_id=user_id):
                removed = True
        return removed

    def _delete_chroma_sqlite_copy(self, memory_id, *, tier, user_id):
        # The old fallback could use the pre-adapter or adapter short-term table.
        if tier == "short":
            tables = (("short_mem", "meta"), ("short_term_memory", "metadata"))
        else:
            tables = (("long_mem", "meta"),)
        deleted = False
        try:
            conn = self._get_stm_conn() if tier == "short" else self._get_ltm_conn()
            with self._write_lock, conn:
                available = {
                    row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
                }
                if user_id:
                    conn.create_function("memory_user_id", 1, _metadata_user_id, deterministic=True)
                for table, metadata_column in tables:
                    if table not in available:
                        continue
                    if user_id:
                        cursor = conn.execute(
                            f"DELETE FROM {table} WHERE id = ? AND memory_user_id({metadata_column}) = ?",
                            (memory_id, _owner_key(user_id)),
                        )
                    else:
                        cursor = conn.execute(f"DELETE FROM {table} WHERE id = ?", (memory_id,))
                    if cursor.rowcount > 0:
                        deleted = True
        except Exception as exc:
            self._log_verbose(f"Error deleting legacy SQLite {tier}-term memory: {exc}", logging.ERROR)
            return False
        return deleted

    def delete_short_term(self, memory_id: str) -> bool:
        """
        Delete a specific short-term memory by ID.
        
        Args:
            memory_id: The unique ID of the memory to delete
            
        Returns:
            True if memory was found and deleted, False otherwise
        """
        # Delegate to the active adapter whenever one is configured, mirroring
        # store_short_term/search_short_term. Data written through the adapter
        # lives in short_term_memory, not the legacy short_mem table, so a direct
        # DELETE below would silently match zero rows.
        if (getattr(self, "memory_adapter", None)
                and hasattr(self.memory_adapter, "delete_memory")):
            return self.memory_adapter.delete_memory(memory_id, tier="short")

        if self.use_rag and hasattr(self, "chroma_col"):
            return self._delete_chroma_memory(memory_id, tier="short")

        deleted = False
        
        # Delete from SQLite (with write lock for concurrency safety)
        try:
            conn = self._get_stm_conn()
            with self._write_lock:  # Serialize write operations
                cursor = conn.execute(
                    "DELETE FROM short_mem WHERE id = ?", (memory_id,)
                )
                if cursor.rowcount > 0:
                    deleted = True
                conn.commit()
        except Exception as e:
            self._log_verbose(f"Error deleting from SQLite short-term: {e}", logging.ERROR)
        
        # Delete from MongoDB if enabled
        if self.use_mongodb and hasattr(self, "mongo_short_term"):
            try:
                result = self.mongo_short_term.delete_one({"_id": memory_id})
                if result.deleted_count > 0:
                    deleted = True
            except Exception as e:
                self._log_verbose(f"Error deleting from MongoDB short-term: {e}", logging.ERROR)
        
        if deleted:
            self._log_verbose(f"Deleted short-term memory: {memory_id}")
        
        return deleted
    
    def delete_long_term(self, memory_id: str) -> bool:
        """
        Delete a specific long-term memory by ID.
        
        Works across all backends: SQLite, ChromaDB, Mem0, and MongoDB.
        
        Args:
            memory_id: The unique ID of the memory to delete
            
        Returns:
            True if memory was found and deleted, False otherwise
        """
        # Delegate to the active adapter whenever one is configured, mirroring
        # store_long_term/search_long_term. Data written through the adapter
        # lives in long_term_memory, not the legacy long_mem table, so a direct
        # DELETE below would silently match zero rows.
        if (getattr(self, "memory_adapter", None)
                and hasattr(self.memory_adapter, "delete_memory")):
            return self.memory_adapter.delete_memory(memory_id, tier="long")

        if self.use_rag and hasattr(self, "chroma_col"):
            return self._delete_chroma_memory(memory_id, tier="long", allow_unmarked_long=True)

        deleted = False
        
        # Delete from SQLite (with write lock for concurrency safety)
        try:
            conn = self._get_ltm_conn()
            with self._write_lock:  # Serialize write operations
                cursor = conn.execute(
                    "DELETE FROM long_mem WHERE id = ?", (memory_id,)
                )
                if cursor.rowcount > 0:
                    deleted = True
                conn.commit()
        except Exception as e:
            self._log_verbose(f"Error deleting from SQLite long-term: {e}", logging.ERROR)
        
        # Delete from Mem0 if enabled
        if self.use_mem0 and hasattr(self, "mem0_client"):
            try:
                # Mem0 has a delete method
                self.mem0_client.delete(memory_id)
                deleted = True
            except Exception as e:
                self._log_verbose(f"Error deleting from Mem0: {e}", logging.ERROR)
        
        # Delete from MongoDB if enabled
        if self.use_mongodb and hasattr(self, "mongo_long_term"):
            try:
                result = self.mongo_long_term.delete_one({"_id": memory_id})
                if result.deleted_count > 0:
                    deleted = True
            except Exception as e:
                self._log_verbose(f"Error deleting from MongoDB long-term: {e}", logging.ERROR)
        
        if deleted:
            self._log_verbose(f"Deleted long-term memory: {memory_id}")
        
        return deleted
    
    def delete_memory(
        self, 
        memory_id: str, 
        memory_type: Optional[str] = None
    ) -> bool:
        """
        Delete a specific memory by ID.
        
        This is the unified deletion method that searches across all memory types
        and all backends (SQLite, ChromaDB, Mem0, MongoDB).
        
        Particularly useful for:
        - Cleaning up image-based memories after processing to free context window
        - Removing outdated or incorrect information
        - Privacy compliance (selective erasure)
        
        Args:
            memory_id: The unique ID of the memory to delete
            memory_type: Optional type hint to narrow search:
                        'short_term', 'long_term'
                        If None, searches all types.
            
        Returns:
            True if memory was found and deleted, False otherwise
        
        Example:
            # Delete a specific image analysis memory
            memory.delete_memory("1705123456789")
            
            # Delete with type hint for faster lookup
            memory.delete_memory("1705123456789", memory_type="short_term")
        """
        # If type specified, only search that type
        if memory_type == "short_term":
            return self.delete_short_term(memory_id)
        elif memory_type == "long_term":
            return self.delete_long_term(memory_id)
        
        if getattr(self, "use_rag", False) and hasattr(self, "chroma_col"):
            return self._delete_chroma_memory(memory_id)

        # No tier given: delete from BOTH tiers, never short-circuit on the first
        # hit. The SQLite adapter gives each tier its own AUTOINCREMENT sequence
        # (sqlite_adapter.py:83 and :107), so the Nth short-term row and the Nth
        # long-term row always share an id -- collision is the norm, not an edge
        # case. Returning on the first hit therefore deleted an unrelated
        # short-term row and left the caller's actual target in place, while
        # reporting success. `forget()` exposes no tier argument at all, so a
        # caller has no way to disambiguate.
        deleted_short = self.delete_short_term(memory_id)
        deleted_long = self.delete_long_term(memory_id)
        return deleted_short or deleted_long
    
    def delete_memories(self, memory_ids: List[str]) -> int:
        """
        Delete multiple memories by their IDs.
        
        Args:
            memory_ids: List of memory IDs to delete
            
        Returns:
            Number of memories successfully deleted
        """
        count = 0
        for memory_id in memory_ids:
            if self.delete_memory(memory_id):
                count += 1
        return count

    def delete_session_memories(self, session_id: str, tier: str) -> int:
        """Delete the ``tier`` ("short" or "long") memories that name ``session_id``; return how many.

        Raises:
            NotImplementedError: The store cannot delete by session. Nothing was deleted.
        """
        if tier not in ("short", "long"):
            raise ValueError(f'tier must be "short" or "long", not {tier!r}')
        if getattr(self, "use_rag", False) and hasattr(self, "chroma_col"):
            rows = self.chroma_col.get(where={"session_id": session_id}, include=["metadatas"])
            ids = [
                memory_id for memory_id, metadata in zip(rows["ids"], rows["metadatas"])
                if metadata.get(_CHROMA_MEMORY_TIER, "long") == tier  # older records name no tier
            ]
            if ids:
                self.chroma_col.delete(ids=ids)
            return len(ids)
        if not hasattr(self.memory_adapter, "delete_session_memories"):
            raise NotImplementedError(
                f"{type(self.memory_adapter).__name__} cannot delete the memories of one session, "
                "so nothing was deleted. Implement SessionDeletableMemoryProtocol in the adapter, or "
                "delete single records with delete_memory()."
            )
        return self.memory_adapter.delete_session_memories(session_id, tier)

    def delete_memories_matching(
        self, 
        query: str, 
        memory_type: Optional[str] = None,
        limit: int = 10
    ) -> int:
        """
        Delete memories matching a search query.
        
        Useful for bulk cleanup of related memories, e.g., all image-related
        context after finishing an image analysis session.
        
        Args:
            query: Search query to match memories
            memory_type: Optional type ('short_term' or 'long_term')
            limit: Maximum number of memories to delete
            
        Returns:
            Number of memories deleted
        """
        if getattr(self, "use_rag", False) and hasattr(self, "chroma_col"):
            if memory_type in ("short_term", "long_term"):
                tier = "short" if memory_type == "short_term" else "long"
                adapter = getattr(self, "memory_adapter", None)
                search = getattr(adapter, "_search_vectors_for_deletion", None)
                if search is None:
                    return 0
                try:
                    results = search(
                        query, limit,
                        where=self._chroma_memory_filter(self._default_user_id, tier),
                    )
                except Exception as exc:
                    self._log_verbose(f"Error searching ChromaDB for deletion: {exc}", logging.ERROR)
                    return 0
                if tier == "short":
                    results = [
                        row for row in results
                        if row.get("score", 1.0) >= 0 and row["metadata"].get("quality", 0.0) >= 0
                    ]
                return sum(self._delete_chroma_memory(row["id"], tier=tier) for row in results)

            if memory_type is None:
                deleted = 0
                seen = set()
                for search in (self.search_short_term, self.search_long_term):
                    if deleted >= limit:
                        break
                    results = search(query, limit=limit - deleted, user_id=self._default_user_id)
                    for row in results:
                        memory_id = row.get("id")
                        if memory_id and memory_id not in seen:
                            seen.add(memory_id)
                            if self._delete_chroma_memory(memory_id):
                                deleted += 1
                return deleted

        deleted = 0
        
        # Search short-term if applicable
        if memory_type in (None, "short_term"):
            results = self.search_short_term(query, limit=limit)
            for result in results:
                memory_id = result.get("id")
                if memory_id and self.delete_short_term(memory_id):
                    deleted += 1
        
        # Search long-term if applicable
        if memory_type in (None, "long_term"):
            results = self.search_long_term(query, limit=limit)
            for result in results:
                memory_id = result.get("id")
                if memory_id and self.delete_long_term(memory_id):
                    deleted += 1
        
        if deleted:
            self._log_verbose(f"Deleted {deleted} memories matching '{query}'")
        
        return deleted

    # -------------------------------------------------------------------------
    #             Convenience API (remember / recall / forget)
    # -------------------------------------------------------------------------
    # Thin, intuitive aliases over the existing long-term store/search/delete
    # methods. They do not replace any backend or add new storage — they simply
    # provide a friendlier entry point for standalone scripts and agents.
    def remember(
        self,
        content: str,
        *,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> str:
        """Store a fact in long-term memory; returns the memory id.

        Convenience alias over :meth:`store_long_term`.
        """
        return self.store_long_term(content, metadata=metadata, **kwargs)

    def recall(
        self,
        query: str,
        *,
        limit: int = 5,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Retrieve matching facts from long-term memory.

        Convenience alias over :meth:`search_long_term`.
        """
        return self.search_long_term(query, limit=limit, **kwargs)

    def forget(
        self,
        *,
        memory_id: Optional[str] = None,
        query: Optional[str] = None,
        **kwargs,
    ) -> int:
        """Delete memories by id or matching query; returns count deleted.

        Convenience wrapper over :meth:`delete_memory` /
        :meth:`delete_memories_matching`. Provide exactly one of
        ``memory_id`` or ``query``. Defaults to long-term memory, like
        ``remember()`` and ``recall()``. Use ``memory_type`` to select another tier.
        """
        if (memory_id is None) == (query is None):
            raise ValueError("forget() requires exactly one of 'memory_id' or 'query'")
        # Scope deletion to long-term memory to mirror remember()/recall(),
        # which operate on long-term storage only. Short-term and long-term ids
        # come from separate sequences, so an unscoped id delete would also
        # remove an unrelated short-term row that happens to share the id.
        kwargs.setdefault("memory_type", "long_term")
        if memory_id is not None:
            return 1 if self.delete_memory(memory_id, **kwargs) else 0
        if not query.strip():
            raise ValueError("forget() query must be a non-empty string")
        return self.delete_memories_matching(query, **kwargs)

    # -------------------------------------------------------------------------
    #                       Entity Memory Methods
    # -------------------------------------------------------------------------
    def store_entity(self, name: str, type_: str, desc: str, relations: str):
        """
        Save entity info in LTM (or mem0/rag). 
        We'll label the metadata type = entity for easy filtering.
        """
        data = f"Entity {name}({type_}): {desc} | relationships: {relations}"
        self.store_long_term(data, metadata={"category": "entity"})

    def search_entity(self, query: str, limit: int = 5, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Filter to items that have metadata 'category=entity'.
        """
        # Only pass user_id when set, so unscoped stores keep calling
        # (possibly overridden) search_long_term with its original signature.
        user_id = user_id or self._default_user_id
        scope = {"user_id": user_id} if user_id else {}
        search = self.search_long_term
        if getattr(search, "__func__", None) is Memory.search_long_term:
            # SQLite applies the category before limiting; other adapters
            # may need to over-fetch so the wrapper can filter their results.
            hits = search(query, limit=max(limit, 20), metadata_filter={"category": "entity"}, **scope)
            return hits[:limit]
        # Preserve the call signature of legacy overrides.
        all_hits = search(query, limit=max(20, limit * 10), **scope)
        ents = []
        for h in all_hits:
            meta = h.get("metadata") or {}
            if meta.get("category") == "entity":
                ents.append(h)
        return ents[:limit]

    def reset_entity_only(self):
        """
        If you only want to drop entity items from LTM, you'd do a custom 
        delete from local DB where meta LIKE '%category=entity%'. 
        For brevity, we do a full LTM reset here.
        """
        self.reset_long_term()

    # -------------------------------------------------------------------------
    #                       User Memory Methods
    # -------------------------------------------------------------------------
    def store_user_memory(self, user_id: str, text: str, extra: Dict[str, Any] = None):
        """
        If mem0 is used, do user-based addition. Otherwise store in LTM with user in metadata.
        """
        meta = {"user_id": user_id}
        if extra:
            meta.update(extra)

        if self.use_mem0 and hasattr(self, "mem0_client"):
            self.mem0_client.add(text, user_id=user_id, metadata=meta)
        elif self.use_mongodb and hasattr(self, "mongo_users"):
            try:
                from datetime import datetime, timezone
                ident = uuid4().hex
                doc = {
                    "_id": ident,
                    "user_id": user_id,
                    "content": text,
                    "metadata": meta,
                    "created_at": datetime.now(timezone.utc)
                }
                self.mongo_users.insert_one(doc)
                self._log_verbose(f"Successfully stored user memory for {user_id}")
            except Exception as e:
                self._log_verbose(f"Error storing user memory: {e}", logging.ERROR)
        else:
            self.store_long_term(text, metadata=meta)

    def search_user_memory(self, user_id: str, query: str, limit: int = 5, rerank: bool = False, **kwargs) -> List[Dict[str, Any]]:
        """
        If mem0 is used, pass user_id in. Otherwise fallback to local filter on user in metadata.
        """
        if self.use_mem0 and hasattr(self, "mem0_client"):
            return self._mem0_search(query, limit, {"user_id": user_id}, rerank=rerank, **kwargs)
        elif self.use_mongodb and hasattr(self, "mongo_users"):
            try:
                results = []
                search_filter = {
                    "user_id": user_id,
                    "$text": {"$search": query}
                }
                
                for doc in self.mongo_users.find(search_filter).limit(limit):
                    results.append({
                        "id": str(doc["_id"]),
                        "text": doc["content"],
                        "metadata": doc.get("metadata", {}),
                        "score": 1.0
                    })
                
                return results
            except Exception as e:
                self._log_verbose(f"Error searching MongoDB user memory: {e}", logging.ERROR)
                return []
        else:
            search = self.search_long_term
            adapter_search = getattr(getattr(self, "memory_adapter", None), "search_long_term", None)
            if (
                getattr(search, "__func__", None) is Memory.search_long_term
                and getattr(adapter_search, "__func__", None) is SqliteMemoryAdapter.search_long_term
            ):
                # SQLite can scope before ranking and limiting.
                return search(query, limit=limit, user_id=user_id)
            # Preserve the call signature of legacy overrides and adapters.
            # Fetch a wider candidate set before applying the user filter.
            return self._apply_metadata_filter(
                search(query, limit=max(20, limit * 10)), {"user_id": user_id},
            )[:limit]

    def search(self, query: str, user_id: Optional[str] = None, agent_id: Optional[str] = None, 
               run_id: Optional[str] = None, limit: int = 5, rerank: bool = False, **kwargs) -> List[Dict[str, Any]]:
        """
        Generic search method that delegates to appropriate specific search methods.
        Provides compatibility with mem0.Memory interface.
        
        Args:
            query: The search query string
            user_id: Optional user ID for user-specific search
            agent_id: Optional agent ID for agent-specific search  
            run_id: Optional run ID for run-specific search
            limit: Maximum number of results to return
            rerank: Whether to use advanced reranking
            **kwargs: Additional search parameters
            
        Returns:
            List of search results
        """
        # If using mem0, pass all parameters directly
        if self.use_mem0 and hasattr(self, "mem0_client"):
            scope = {"user_id": user_id, "agent_id": agent_id, "run_id": run_id}
            return self._mem0_search(query, limit, scope, rerank=rerank, **kwargs)
        
        # For MongoDB or local memory, use specific search methods
        if user_id:
            # Use user-specific search
            return self.search_user_memory(user_id, query, limit=limit, rerank=rerank, **kwargs)
        else:
            # Default to long-term memory search
            # Note: agent_id and run_id filtering could be added to metadata filtering in the future
            return self.search_long_term(query, limit=limit, rerank=rerank, **kwargs)

    def reset_user_memory(self):
        """
        Clear all user-based info. For simplicity, we do a full LTM reset. 
        Real usage might filter only metadata "user_id".
        """
        self.reset_long_term()

    # -------------------------------------------------------------------------
    #                 Putting it all Together: Task Finalization
    # -------------------------------------------------------------------------
    def finalize_task_output(
        self,
        content: str,
        agent_name: str,
        quality_score: float,
        threshold: float = 0.7,
        metrics: Dict[str, Any] = None,
        task_id: str = None
    ):
        """Store task output in memory with appropriate metadata"""
        logger.info(f"Finalizing task output: {content[:100]}...")
        logger.info(f"Agent: {agent_name}, Quality: {quality_score}, Threshold: {threshold}")
        
        metadata = {
            "task_id": task_id,
            "agent": agent_name,
            "quality": quality_score,
            "metrics": metrics,
            "task_type": "output",
            "stored_at": time.time()
        }
        logger.info(f"Prepared metadata: {metadata}")
        
        # Always store in short-term memory
        try:
            logger.info("Storing in short-term memory...")
            self.store_short_term(
                text=content,
                metadata=metadata
            )
            logger.info("Successfully stored in short-term memory")
        except Exception as e:
            logger.error(f"Failed to store in short-term memory: {e}")
        
        # Store in long-term memory if quality meets threshold
        if quality_score >= threshold:
            try:
                logger.info(f"Quality score {quality_score} >= {threshold}, storing in long-term memory...")
                self.store_long_term(
                    text=content,
                    metadata=metadata
                )
                logger.info("Successfully stored in long-term memory")
            except Exception as e:
                logger.error(f"Failed to store in long-term memory: {e}")
        else:
            logger.info(f"Quality score {quality_score} < {threshold}, skipping long-term storage")

    # -------------------------------------------------------------------------
    #                 Building Context (Short, Long, Entities, User)
    # -------------------------------------------------------------------------
    def build_context_for_task(
        self,
        task_descr: str,
        user_id: Optional[str] = None,
        additional: str = "",
        max_items: int = 3,
        include_in_output: Optional[bool] = None
    ) -> str:
        """
        Merges relevant short-term, long-term, entity, user memories
        into a single text block with deduplication and clean formatting.
        
        Args:
            include_in_output: If None, memory content is included (the primary
                               purpose of this method is to feed retrieved memory
                               into the prompt). If True, memory content is always
                               included. If False, memory content is never included
                               (only logged for debugging).
        """
        # Include retrieved memory by default. Gating this on DEBUG-level logging
        # meant Agent(memory=True) silently retrieved hits but never appended them
        # to the prompt under normal usage.
        if include_in_output is None:
            include_in_output = True
        
        q = (task_descr + " " + additional).strip()
        lines = []
        seen_contents = set()  # Track unique contents

        def normalize_content(content: str) -> str:
            """Normalize content for deduplication"""
            # Extract just the main content without citations for comparison
            normalized = content.split("(Memory record:")[0].strip()
            # Keep more characters to reduce false duplicates
            normalized = ''.join(c.lower() for c in normalized if not c.isspace())
            return normalized

        def format_content(content: str, max_len: int = 150) -> str:
            """Format content with clean truncation at word boundaries"""
            if not content:
                return ""
            
            # Clean up content by removing extra whitespace and newlines
            content = ' '.join(content.split())
            
            # If content contains a memory citation, preserve it
            if "(Memory record:" in content:
                return content  # Keep original citation format
            
            # Regular content truncation
            if len(content) <= max_len:
                return content
            
            truncate_at = content.rfind(' ', 0, max_len - 3)
            if truncate_at == -1:
                truncate_at = max_len - 3
            return content[:truncate_at] + "..."

        def add_section(title: str, hits: List[Any]) -> None:
            """Add a section of memory hits with deduplication"""
            if not hits:
                return
                
            formatted_hits = []
            for h in hits:
                content = h.get('text', '') if isinstance(h, dict) else str(h)
                if not content:
                    continue
                    
                # Keep original format if it has a citation
                if "(Memory record:" in content:
                    formatted = content
                else:
                    formatted = format_content(content)
                
                # Only add if we haven't seen this normalized content before
                normalized = normalize_content(formatted)
                if normalized not in seen_contents:
                    seen_contents.add(normalized)
                    formatted_hits.append(formatted)
            
            if formatted_hits:
                # Log detailed memory content for debugging including section headers
                brief_title = title.replace(" Context", "").replace("Memory ", "")
                logger.debug(f"Memory section '{brief_title}' ({len(formatted_hits)} items): {formatted_hits}")
                
                # Only include memory content in output when specified (controlled by log level or explicit parameter)
                if include_in_output:
                    # Add only the actual memory content for AI agent use (no headers)
                    if lines:
                        lines.append("")  # Space before new section
                    
                    # Include actual memory content without verbose section headers
                    for hit in formatted_hits:
                        lines.append(f"• {hit}")
                    lines.append("")  # Space after content

        # Add each section
        # First get all results
        # Scope every tier to the effective user so a shared store never
        # injects another user's memories into this prompt (#6353).
        # Only pass user_id when one is set, so unscoped stores keep calling
        # (possibly overridden) search methods with the original signature.
        user_id = user_id or self._default_user_id
        scope = {"user_id": user_id} if user_id else {}
        short_term = self.search_short_term(q, limit=max_items, **scope)
        long_term = self.search_long_term(q, limit=max_items, **scope)
        entities = self.search_entity(q, limit=max_items, **scope)
        user_mem = self.search_user_memory(user_id, q, limit=max_items) if user_id else []

        # Apply stable sorting to ensure deterministic order for prompt caching
        # Sort by timestamp descending, then by content hash for stable ordering
        def _sort_memory_results(results: List[Any]) -> List[Any]:
            """Stable sort so identical query sets produce identical context strings."""
            import hashlib
            if not results:
                return results
            
            def sort_key(r):
                if not isinstance(r, dict):
                    return (0.0, hashlib.sha256(str(r).encode()).hexdigest())
                
                # Prefer created_at over timestamp for better determinism
                timestamp = r.get("created_at") or r.get("timestamp") or 0
                if isinstance(timestamp, str):
                    try:
                        from datetime import datetime
                        timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()
                    except ValueError:
                        timestamp = 0.0
                timestamp = -(float(timestamp))  # Negative for descending order
                
                # Use full content hash for true deterministic ordering
                content = r.get("text", "") if isinstance(r, dict) else str(r)
                content_hash = hashlib.sha256(content.encode()).hexdigest()
                return (timestamp, content_hash)
            
            return sorted(results, key=sort_key)

        # Apply stable sorting to all memory results
        short_term = _sort_memory_results(short_term)
        long_term = _sort_memory_results(long_term)
        entities = _sort_memory_results(entities)
        user_mem = _sort_memory_results(user_mem)

        # Add sections in order of priority
        add_section("Short-term Memory Context", short_term)
        add_section("Long-term Memory Context", long_term)
        add_section("Entity Context", entities)
        if user_id:
            add_section("User Context", user_mem)

        return "\n".join(lines) if lines else ""

    def build_cache_optimized_context(
        self,
        task_descr: str,
        user_id: Optional[str] = None,
        additional: str = "",
        max_items: int = 3,
        include_cache_boundary: bool = True,
        include_in_output: Optional[bool] = None
    ) -> Dict[str, str]:
        """
        Build context with cache boundary markers for prompt prefix caching optimization.
        
        Returns a dictionary with 'stable_prefix' and 'cache_boundary' keys.
        The stable prefix contains deterministically ordered content that should
        remain constant between turns for effective prompt caching.
        
        Args:
            task_descr: Task description for memory search
            user_id: Optional user ID for personalized memory
            additional: Additional context to include in search
            max_items: Maximum items per memory category
            include_cache_boundary: Whether to include cache boundary marker
            include_in_output: Whether to include memory content in output
            
        Returns:
            Dict with 'stable_prefix' and 'cache_boundary' keys
        """
        # Preserve original behavior: include_in_output=None means debug-level-only
        # Don't change the default behavior for backward compatibility
            
        # Build the stable context using existing method
        stable_context = self.build_context_for_task(
            task_descr=task_descr,
            user_id=user_id,
            additional=additional,
            max_items=max_items,
            include_in_output=include_in_output
        )
        
        result = {"stable_prefix": stable_context}
        
        result["cache_boundary"] = CACHE_BOUNDARY if include_cache_boundary else ""
            
        return result

    def get_context(self, query: Optional[str] = None, **kwargs) -> str:
        """
        Return retrieved memory as a prompt-ready context string.

        Satisfies ``AgentMemoryProtocol`` (used by ``Agent.get_memory_context()``)
        so the non-prompt-caching code path can inject memory into the system
        prompt. Without this, ``hasattr(memory, 'get_context')`` was False and the
        fallback branch always returned "".
        """
        # A missing/empty query would make the local fallback search match every
        # record (LIKE "%%") with no relevance ordering, leaking unrelated (and
        # possibly other users') memories into the prompt. Retrieve nothing until
        # there is a meaningful query.
        if not query or not str(query).strip():
            return ""
        # Propagate the effective user id so user-scoped memories are included and
        # cross-user records are not returned by a shared Memory instance.
        user_id = kwargs.get("user_id") or self._default_user_id
        return self.build_context_for_task(
            task_descr=query,
            user_id=user_id,
            include_in_output=True,
        )

    # -------------------------------------------------------------------------
    #                      Master Reset (Everything)
    # -------------------------------------------------------------------------
    def reset_all(self):
        """
        Fully wipes short-term, long-term, and any memory in mem0 or rag.
        """
        self.reset_short_term()
        self.reset_long_term()
        # Entities & user memory are stored in LTM or mem0, so no separate step needed.

    def _process_quality_metrics(
        self,
        metadata: Dict[str, Any],
        completeness: float = None,
        relevance: float = None,
        clarity: float = None, 
        accuracy: float = None,
        weights: Dict[str, float] = None,
        evaluator_quality: float = None
    ) -> Dict[str, Any]:
        """Process and store quality metrics in metadata"""
        metadata = metadata or {}
        
        # Handle sub-metrics if provided
        if None not in [completeness, relevance, clarity, accuracy]:
            metadata.update({
                "completeness": completeness,
                "relevance": relevance,
                "clarity": clarity,
                "accuracy": accuracy,
                "quality": self.compute_quality_score(
                    completeness, relevance, clarity, accuracy, weights
                )
            })
        # Handle external evaluator quality if provided
        elif evaluator_quality is not None:
            metadata["quality"] = evaluator_quality
        
        return metadata

    def calculate_quality_metrics(
        self,
        output: str,
        expected_output: str,
        llm: Optional[str] = None,
        custom_prompt: Optional[str] = None
    ) -> Dict[str, float]:
        """Calculate quality metrics using LLM"""
        logger.info("Calculating quality metrics for output")
        logger.info(f"Output: {output[:100]}...")
        logger.info(f"Expected: {expected_output[:100]}...")
        
        # Default evaluation prompt
        default_prompt = f"""
        Evaluate the following output against expected output.
        Score each metric from 0.0 to 1.0:
        - Completeness: Does it address all requirements?
        - Relevance: Does it match expected output?
        - Clarity: Is it clear and well-structured?
        - Accuracy: Is it factually correct?

        Expected: {expected_output}
        Actual: {output}

        Return ONLY a JSON with these keys: completeness, relevance, clarity, accuracy
        Example: {{"completeness": 0.95, "relevance": 0.8, "clarity": 0.9, "accuracy": 0.85}}
        """

        try:
            import importlib.util
            litellm_available = importlib.util.find_spec("litellm") is not None
            openai_available = importlib.util.find_spec("openai") is not None

            # Resolve the endpoint ABOVE the branch. It used to be read only
            # inside `elif openai_available:`, which never runs: litellm ships in
            # both the `llm` and `memory` extras, so `litellm_available` is
            # always true and a base_url supplied through config was silently
            # discarded -- the request went to OpenAI regardless.
            _cfg = getattr(self, "cfg", None) or {}
            _cfg_inner = _cfg.get("config") if isinstance(_cfg.get("config"), dict) else {}
            _configured_base_url = _cfg.get("base_url") or _cfg_inner.get("base_url")
            _configured_base_url = (_configured_base_url
                                    or os.getenv("OPENAI_BASE_URL")
                                    or os.getenv("OPENAI_API_BASE"))

            # Resolve the credential from config first. A custom endpoint that
            # requires a key was previously sent only OPENAI_API_KEY or the
            # literal "local", so an api_key supplied through config was dropped
            # and the endpoint rejected the request.
            _configured_api_key = (_cfg.get("api_key")
                                   or _cfg_inner.get("api_key")
                                   or os.getenv("OPENAI_API_KEY")
                                   or "local")

            if litellm_available:
                # Use LiteLLM for consistency with the rest of the codebase
                import litellm
                
                # Convert model name if it's in litellm format
                model_name = default_auxiliary_model(llm)

                _endpoint_kwargs = {}
                if _configured_base_url:
                    # litellm spells the endpoint `api_base`, not `base_url`.
                    _endpoint_kwargs["api_base"] = _configured_base_url
                    _endpoint_kwargs["api_key"] = _configured_api_key

                from ..llm.model_capabilities import is_gpt6_luna_model, is_reasoning_model
                _call_kwargs = {
                    "model": model_name,
                    "messages": [{
                        "role": "user", 
                        "content": custom_prompt or default_prompt
                    }],
                    "response_format": {"type": "json_object"},
                    **_endpoint_kwargs,
                }
                if is_gpt6_luna_model(model_name):
                    _call_kwargs["temperature"] = 0.3
                    _call_kwargs["reasoning_effort"] = "none"
                    _call_kwargs["allowed_openai_params"] = ["reasoning_effort"]
                    # A LiteLLM whose model list predates Luna refuses the temperature.
                    _call_kwargs["drop_params"] = True
                elif not is_reasoning_model(model_name):
                    _call_kwargs["temperature"] = 0.3
                response = litellm.completion(**_call_kwargs)
            elif openai_available:
                # Fallback to OpenAI client
                from openai import OpenAI
                # Pass the endpoint explicitly. A bare OpenAI() happens to work
                # when OPENAI_BASE_URL is exported, but silently ignores a
                # base_url supplied through config -- which is the shape the rest
                # of the memory layer uses.
                _client_kwargs = {}
                _base_url = _configured_base_url
                if _base_url:
                    _client_kwargs["base_url"] = _base_url
                    # Local servers reject an empty key; any non-empty value works.
                    # Prefer a config-supplied key so a secured endpoint is reached.
                    _client_kwargs["api_key"] = _configured_api_key
                client = OpenAI(**_client_kwargs)
                
                from ..llm.openai_client import _normalize_chat_params
                _aux_model = default_auxiliary_model(llm)
                _req_kwargs = _normalize_chat_params(
                    {
                        "model": _aux_model,
                        "messages": [{
                            "role": "user", 
                            "content": custom_prompt or default_prompt
                        }],
                        "response_format": {"type": "json_object"},
                        "temperature": 0.3,
                    }
                )
                response = client.chat.completions.create(**_req_kwargs)
            else:
                logger.error("Neither litellm nor openai available for quality calculation")
                return {
                    "completeness": 0.0,
                    "relevance": 0.0,
                    "clarity": 0.0,
                    "accuracy": 0.0
                }
            
            metrics = json.loads(response.choices[0].message.content)
            
            # Validate metrics
            required = ["completeness", "relevance", "clarity", "accuracy"]
            if not all(k in metrics for k in required):
                raise ValueError("Missing required metrics in LLM response")
            
            logger.info(f"Calculated metrics: {metrics}")
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating metrics: {e}")
            return {
                "completeness": 0.0,
                "relevance": 0.0,
                "clarity": 0.0,
                "accuracy": 0.0
            }

    def store_quality(
        self,
        text: str,
        quality_score: float,
        task_id: Optional[str] = None,
        iteration: Optional[int] = None,
        metrics: Optional[Dict[str, float]] = None,
        memory_type: Literal["short", "long"] = "long"
    ) -> None:
        """Store quality metrics in memory"""
        logger.info(f"Attempting to store in {memory_type} memory: {text[:100]}...")
        
        metadata = {
            "quality": quality_score,
            "task_id": task_id,
            "iteration": iteration
        }
        
        if metrics:
            metadata.update({
                k: v for k, v in metrics.items()  # Remove metric_ prefix
            })
            
        logger.info(f"With metadata: {metadata}")
        
        try:
            if memory_type == "short":
                self.store_short_term(text, metadata=metadata)
                logger.info("Successfully stored in short-term memory")
            else:
                self.store_long_term(text, metadata=metadata)
                logger.info("Successfully stored in long-term memory")
        except Exception as e:
            logger.error(f"Failed to store in memory: {e}")

    def search_with_quality(
        self,
        query: str,
        min_quality: float = 0.0,
        memory_type: Literal["short", "long"] = "long",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Search with quality filter"""
        logger.info(f"Searching {memory_type} memory for: {query}")
        logger.info(f"Min quality: {min_quality}")
        
        search_func = (
            self.search_short_term if memory_type == "short" 
            else self.search_long_term
        )
        
        results = search_func(query, limit=limit, min_quality=min_quality)
        logger.info(f"Found {len(results)} initial results")
        
        filtered = [
            r for r in results 
            if r.get("metadata", {}).get("quality", 0.0) >= min_quality
        ]
        logger.info(f"After quality filter: {len(filtered)} results")
        
        return filtered

    def get_all_memories(self) -> List[Dict[str, Any]]:
        """Get all memories from both short-term and long-term storage"""
        # Delegate to the active adapter whenever one is configured, mirroring
        # delete_short_term/reset_short_term. Data written through the adapter
        # lives in short_term_memory/long_term_memory; the legacy SELECTs below
        # target short_mem/long_mem, which the adapter never writes to, so they
        # would return [] every time.
        if (getattr(self, "memory_adapter", None)
                and hasattr(self.memory_adapter, "get_all_memories")):
            # Adapters expose the tier under different keys (the SQLite adapter
            # uses `memory_type`, others may use `type`). The legacy path below
            # returns `type`, so normalize to keep that public field populated
            # for backward compatibility while retaining any adapter-specific
            # keys the record already carries.
            # mem0 lists the entries of one user, the others all of them.
            scope = {"user_id": self._default_user_id} if self.use_mem0 and self._default_user_id else {}
            return [
                {
                    **record,
                    "type": record.get("type") or record.get("memory_type"),
                }
                for record in self.memory_adapter.get_all_memories(**scope)
            ]

        all_memories = []
        
        try:
            # Get short-term memories
            conn = self._get_stm_conn()
            c = conn.cursor()
            rows = c.execute("SELECT id, content, meta, created_at FROM short_mem").fetchall()
            
            for row in rows:
                meta = json.loads(row[2] or "{}")
                all_memories.append({
                    "id": row[0],
                    "text": row[1],
                    "metadata": meta,
                    "created_at": row[3],
                    "type": "short_term"
                })
            
            # Get long-term memories
            conn = self._get_ltm_conn()
            c = conn.cursor()
            rows = c.execute("SELECT id, content, meta, created_at FROM long_mem").fetchall()
            
            for row in rows:
                meta = json.loads(row[2] or "{}")
                all_memories.append({
                    "id": row[0],
                    "text": row[1],
                    "metadata": meta,
                    "created_at": row[3],
                    "type": "long_term"
                })
            
            return all_memories
            
        except Exception as e:
            self._log_verbose(f"Error getting all memories: {e}", logging.ERROR)
            return []

    # -------------------------------------------------------------------------
    #                          Learn Integration
    # -------------------------------------------------------------------------
    @property
    def learn(self):
        """
        Get the LearnManager for continuous learning capabilities.
        
        Returns None if learn is not enabled in config.
        
        Usage:
            memory = Memory({"learn": True})
            memory.learn.capture_persona("User prefers concise responses")
            memory.learn.capture_insight("User works in data science")
        """
        if self._learn_manager is not None:
            return self._learn_manager
        
        if self._learn_config is None or self._learn_config is False:
            return None
        
        from .learn import LearnManager
        from ..config.feature_configs import LearnConfig
        
        if self._learn_config is True:
            config = LearnConfig()
        elif isinstance(self._learn_config, dict):
            config = LearnConfig(**self._learn_config)
        elif isinstance(self._learn_config, LearnConfig):
            config = self._learn_config
        else:
            return None
        
        user_id = self.cfg.get("user_id", "default")
        self._learn_manager = LearnManager(config=config, user_id=user_id)
        return self._learn_manager
    
    def get_learn_context(self) -> str:
        """
        Get learning context suitable for injection into system prompt.
        
        Returns empty string if learn is not enabled.
        """
        if self.learn is None:
            return ""
        return self.learn.to_system_prompt_context()

    def close_connections(self):
        """
        Close database connections.

        Closes only the calling thread's STM/LTM SQLite connections (and the
        process-wide MongoDB client, if any). Connections owned by other threads
        are left untouched so concurrent agents are not interfered with — each
        thread is responsible for calling this before terminating. For full
        process shutdown, use the adapter's own bulk-close path.
        """
        # Close current thread's connections
        if hasattr(self._local, 'stm_conn') and self._local.stm_conn:
            try:
                # Remove from registry before closing
                with self._connection_lock:
                    self._all_connections.discard(self._local.stm_conn)
                    self._sqlite_adapter._connection_owners.pop(self._local.stm_conn, None)
                self._local.stm_conn.close()
                self._local.stm_conn = None
            except Exception as e:
                logger.warning(f"Error closing current thread's STM connection: {e}")
        
        if hasattr(self._local, 'ltm_conn') and self._local.ltm_conn:
            try:
                # Remove from registry before closing
                with self._connection_lock:
                    self._all_connections.discard(self._local.ltm_conn)
                    self._sqlite_adapter._connection_owners.pop(self._local.ltm_conn, None)
                self._local.ltm_conn.close()
                self._local.ltm_conn = None
            except Exception as e:
                logger.warning(f"Error closing current thread's LTM connection: {e}")
        
        # NOTE: Only close THIS thread's connections, not ALL connections
        # Other active threads should manage their own connections
        # Only clear full registry in __del__ or explicit shutdown
        
        # Close memory adapter if it exists (protocol-driven path).
        #
        # SQLite is thread-scoped by contract (#1562/#1563): close only the
        # calling thread's adapter connections and KEEP the shared adapter so
        # other threads and subsequent same-thread searches keep using the
        # adapter's tables. Tearing it down here would make searches fall back
        # to legacy SQL against short_mem/long_mem (#5486).
        if hasattr(self, 'memory_adapter') and self.memory_adapter:
            if isinstance(self.memory_adapter, SqliteMemoryAdapter):
                try:
                    if hasattr(self.memory_adapter, 'close_thread_connections'):
                        self.memory_adapter.close_thread_connections()
                        logger.debug("SQLite adapter thread connections closed")
                except Exception as e:
                    logger.warning(f"Error closing SQLite adapter thread connections: {e}")
                # Intentionally preserve self.memory_adapter for reuse.
            else:
                try:
                    if hasattr(self.memory_adapter, 'close') and callable(self.memory_adapter.close):
                        self.memory_adapter.close()
                        logger.debug("Memory adapter closed successfully")
                except Exception as e:
                    logger.warning(f"Error closing memory adapter: {e}")
                finally:
                    self.memory_adapter = None
        
        # Close MongoDB client if it exists (legacy path)
        if hasattr(self, 'mongo_client') and self.mongo_client:
            try:
                self.mongo_client.close()
                self.mongo_client = None
                logger.debug("MongoDB client closed successfully")
            except Exception as e:
                logger.warning(f"Error closing MongoDB client: {e}")
    
    def __enter__(self):
        """Allow Memory to be used as a context manager."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Ensure connections are closed when leaving a context manager block."""
        self.close_connections()
    
    def _mem0_search(self, query, limit, scope=None, **kwargs) -> List[Dict[str, Any]]:
        """Search mem0 within the ids of ``scope`` and return plain records."""
        from .adapters.factories import mem0_records, mem0_scoped

        ids = {k: v for k in ("user_id", "agent_id", "run_id") if (v := (scope or {}).get(k)) is not None}
        # Without an id: the user that store_long_term() names for such a text.
        params = mem0_scoped({**ids, **kwargs, "query": query, "limit": limit}, self._default_user_id)
        return mem0_records(self._safe_mem0_search(self.mem0_client, **params))

    def _safe_mem0_search(self, mem0_client, **kwargs):
        """
        Defensive wrapper for mem0.search() to handle MongoDB vector store compatibility.

        Delegates to the shared ``safe_mem0_search`` helper so the workaround for the
        upstream mem0 bug (https://github.com/mem0ai/mem0/issues/3185) lives in a single
        place. Catches the TypeError about an unexpected 'vectors' kwarg and falls back
        gracefully; any other TypeError is re-raised.
        """
        from .adapters.factories import safe_mem0_search
        return safe_mem0_search(mem0_client, **kwargs)

    def __del__(self):
        """
        Attempt to clean up any open SQLite connections when this instance
        is garbage-collected. Errors are suppressed to avoid issues during
        interpreter shutdown.
        """
        try:
            self.close_connections()
        except Exception as e:
            # Best-effort cleanup during garbage collection
            logger.debug(f"Memory cleanup failed: {e}")
