import os
import tempfile
import logging
from praisonaiagents._logging import get_logger
from contextvars import ContextVar
from datetime import datetime
from ..errors import PraisonAIError
from .chunking import Chunking, normalize_chunker_type
from functools import cached_property


logger = get_logger(__name__)

# {"visible_to", "applied"} of the running search_knowledge() call. It reaches
# Knowledge.search() also through an override that does not pass visible_to on.
SEARCH_VISIBILITY: ContextVar = ContextVar("praisonai_knowledge_visibility", default=None)


def visible_rows(rows, visible_to):
    """``rows`` without those stored for an agent other than ``visible_to``."""
    def owner(row):
        get = row.get if isinstance(row, dict) else lambda key: getattr(row, key, None)
        metadata = get("metadata")
        return get("agent_id") or (metadata.get("agent_id") if isinstance(metadata, dict) else None)

    return [row for row in rows if owner(row) in (None, "", visible_to)]


class CustomMemory:
    @classmethod
    def from_config(cls, config):
        from mem0 import Memory
        return type('CustomMemory', (Memory,), {
            '_add_to_vector_store': cls._add_to_vector_store
        }).from_config(config)

    @staticmethod
    def _add_to_vector_store(self, messages, metadata=None, filters=None, infer=None):
        # Custom implementation that doesn't use LLM
        # Handle different message formats for backward compatibility
        if isinstance(messages, list):
            parsed_messages = "\n".join([msg.get("content", str(msg)) if isinstance(msg, dict) else str(msg) for msg in messages])
        else:
            parsed_messages = str(messages)
        
        # Create a simple fact without using LLM
        new_retrieved_facts = [parsed_messages]
        
        # Process embeddings and continue with vector store operations
        new_message_embeddings = {}
        for new_mem in new_retrieved_facts:
            messages_embeddings = self.embedding_model.embed(new_mem)
            new_message_embeddings[new_mem] = messages_embeddings
            
        # Create the memory
        memory_id = self._create_memory(
            data=parsed_messages,
            existing_embeddings=new_message_embeddings,
            metadata=metadata or {}
        )
        
        return [{
            "id": memory_id,
            "memory": parsed_messages,
            "event": "ADD"
        }]

# MongoDBMemory has been moved to adapters/mongodb_adapter.py
# This maintains backward compatibility while following protocol-driven architecture

from .cloud import is_cloud_source, fetch_cloud_source  # noqa: E402

DOCUMENT_EXTENSIONS = {
    'document': ('.pdf', '.ppt', '.pptx', '.doc', '.docx', '.xls', '.xlsx'),
    'media': ('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.mp3', '.wav', '.ogg', '.m4a'),
    'text': ('.txt', '.csv', '.json', '.xml', '.md', '.html', '.htm'),
    'archive': ('.zip',),
}
# The files that adding a directory picks up
SUPPORTED_EXTENSIONS = sum(DOCUMENT_EXTENSIONS.values(), ())


class EmptySourceError(ValueError, PraisonAIError):
    """A source was read, but there is no text in it."""


class Knowledge:
    # {agent.agent_id: {"user_id", "agent_id"}}, set by the Agent that owns this
    # store, so its per-instance id selects the rows it keeps under a stable key.
    _agent_partitions: dict = {}

    def _stored_ids(self, user_id, agent_id):
        """The ids the rows of ``agent_id`` are stored under, never another user's."""
        partition = self._agent_partitions.get(agent_id)
        return (user_id or partition["user_id"], partition["agent_id"]) if partition else (user_id, agent_id)

    def __init__(self, config=None, verbose=None):
        self._config = config
        self._verbose = verbose or 0
        os.environ.setdefault('ANONYMIZED_TELEMETRY', 'False')  # Chromadb; a host value wins (T-07)
        
        # Configure logging levels based on verbose setting
        if not self._verbose:
            # Suppress logs from all relevant dependencies
            for logger_name in [
                'mem0', 
                'chromadb', 
                'local_persistent_hnsw',
                '_client',
                'main'
            ]:
                get_logger(logger_name).setLevel(logging.WARNING)
            
            # Disable OpenAI API request logging
            get_logger('openai').setLevel(logging.WARNING)
            
        # Initialize provider using protocol-driven approach
        self._provider = None

    @cached_property 
    def _deps(self):
        """Lazy load dependencies only when needed (backward compatibility)."""
        # This is kept for backward compatibility with existing code
        # The new protocol-driven approach uses adapters via registry
        try:
            from markitdown import MarkItDown
            return {
                'markdown': MarkItDown()
            }
        except ImportError:
            raise ImportError(
                "Required packages not installed. Please install using: "
                'pip install "praisonaiagents[knowledge]"'
            )

    @cached_property
    def config(self):
        # Use deterministic collection name for persistence across restarts
        # Only generate unique name if explicitly requested via config
        default_collection = "praisonai_knowledge"
        # Default to an absolute, per-project ``.praisonai/knowledge/chroma``
        # directory so unrelated projects/harnesses don't share one on-disk
        # sqlite store (issue #4376). A user-supplied
        # vector_store.config.path still overrides this default below.
        from ..paths import get_project_knowledge_dir
        persist_dir = str(get_project_knowledge_dir() / "chroma")

        # Create persistent client config (protocol-driven)
        base_config = {
            "vector_store": {
                "provider": "chroma",
                "config": {
                    "collection_name": default_collection,
                    "path": persist_dir,
                    "host": None,
                    "port": None
                }
            },
            "version": "v1.1",
            "custom_prompt": "Return {{\"facts\": [text]}} where text is the exact input provided and json response",
            "reranker": {
                "enabled": False,
                "default_rerank": False
            }
        }

        # If config is provided, merge it with base config
        if self._config:
            # Merge version if provided
            if "version" in self._config:
                base_config["version"] = self._config["version"]
            
            # Merge vector_store config
            if "vector_store" in self._config:
                if "provider" in self._config["vector_store"]:
                    base_config["vector_store"]["provider"] = self._config["vector_store"]["provider"]
                    
                    # Special handling for MongoDB vector store
                    if self._config["vector_store"]["provider"] == "mongodb":
                        base_config["vector_store"] = {
                            "provider": "mongodb",
                            "config": {
                                "connection_string": self._config["vector_store"]["config"].get("connection_string", "mongodb://localhost:27017/"),
                                "database": self._config["vector_store"]["config"].get("database", "praisonai"),
                                "collection": self._config["vector_store"]["config"].get("collection", "knowledge_base"),
                                "use_vector_search": self._config["vector_store"]["config"].get("use_vector_search", True)
                            }
                        }
            
                if "config" in self._config["vector_store"] and self._config["vector_store"].get("provider") != "mongodb":
                    config_copy = self._config["vector_store"]["config"].copy()
                    # Only exclude client as it's managed internally
                    if "client" in config_copy:
                        del config_copy["client"]
                    base_config["vector_store"]["config"].update(config_copy)
            
            # Merge embedder config if provided
            if "embedder" in self._config:
                base_config["embedder"] = self._config["embedder"]
            
            # Merge llm config if provided
            if "llm" in self._config:
                base_config["llm"] = self._config["llm"]
            
            # Merge reranker config if provided
            if "reranker" in self._config:
                base_config["reranker"].update(self._config["reranker"])
            
            # Merge graph_store config if provided (for graph memory support)
            if "graph_store" in self._config:
                base_config["graph_store"] = self._config["graph_store"]

            # Merge chunker config if provided (consumed by self.chunker)
            if "chunker" in self._config:
                base_config["chunker"] = self._config["chunker"]
        return base_config

    def _prepare_mem0_config(self, config):
        """Prepare config for mem0 by removing PraisonAI-specific fields.
        
        mem0's RerankerConfig only accepts 'provider' and 'config' fields.
        PraisonAI adds 'enabled' and 'default_rerank' for internal use.
        """
        from .adapters.mem0_adapter import mem0_config
        
        return mem0_config(config)

    @cached_property
    def memory(self):
        """Initialize knowledge adapter using protocol-driven approach."""
        # Import registry functions
        from .adapters import (
            get_knowledge_adapter,
            get_first_available_knowledge_adapter,
            has_knowledge_adapter,
            list_knowledge_adapters,
        )
        
        # Determine provider preference. Distinguish an explicit user choice from
        # the implicit default so fallback diagnostics are only loud when a
        # configured backend degrades (see issue #2972 / PR #2982 review).
        # ``self.config`` is always merged with defaults, so use the raw
        # user-supplied ``_config`` to detect whether the provider was chosen.
        # Presence of the key (not truthiness) marks an explicit choice, so an
        # explicitly empty/null provider is treated as a misconfiguration and
        # surfaces the preset error instead of silently degrading to Mem0.
        provider_explicit = "provider" in (
            (self._config or {}).get("vector_store", {}) or {}
        )
        provider = self.config.get("vector_store", {}).get("provider", "mem0")
        self._log(f"Requested knowledge provider: {provider}")
        
        # Legacy provider aliases. Anything else is looked up in the adapter
        # registry, so adapters added with register_knowledge_adapter() are
        # reachable; only genuinely unknown names fall back (and say so).
        provider_mapping = {
            "chromadb": "chroma",
            "rag": "chroma",
        }

        adapter_name = provider_mapping.get(provider, provider)
        if not has_knowledge_adapter(adapter_name):
            from ..config.parse_utils import make_preset_error
            err = make_preset_error(
                "knowledge vector_store provider", provider,
                sorted(set(list_knowledge_adapters()) | set(provider_mapping)),
            )
            if provider_explicit:
                raise err
            self._log(f"{err} Falling back to 'mem0'.")
            adapter_name = "mem0"
        
        # Try to get preferred adapter, fallback to available ones
        try:
            adapter = get_knowledge_adapter(adapter_name, config=self.config, verbose=self._verbose)
        except Exception as e:
            if provider_explicit:
                logger.warning(
                    f"Knowledge provider '{adapter_name}' failed to initialize ({e}); "
                    f"falling back to a different backend. Retrieval quality may be reduced."
                )
            else:
                self._log(
                    f"Default knowledge provider '{adapter_name}' unavailable ({e}); "
                    f"falling back to a different backend."
                )
            adapter = None
        
        if adapter is None:
            # Fallback to first available adapter
            if provider_explicit:
                logger.warning(
                    f"Knowledge provider '{adapter_name}' not available; trying fallback backends. "
                    f"Retrieval quality may be reduced."
                )
            else:
                self._log(
                    f"Default knowledge provider '{adapter_name}' not available; "
                    f"trying fallback backends."
                )
            fallback_result = get_first_available_knowledge_adapter(
                preferences=["sqlite", "mem0"],
                config=self.config,
                verbose=self._verbose
            )
            if fallback_result:
                adapter_name, adapter = fallback_result
                self._log(f"Using fallback knowledge adapter: {adapter_name}")
            else:
                # Final fallback: try legacy mem0 approach for backward compatibility
                return self._init_legacy_memory()
        
        self._log(f"Initialized knowledge adapter: {adapter_name}")
        return adapter
        
    def _init_legacy_memory(self):
        """Legacy fallback memory initialization for backward compatibility."""
        # Prepare config for mem0 (strip PraisonAI-specific fields)
        mem0_config = self._prepare_mem0_config(self.config)
        
        # Default Mem0 memory
        try:
            return CustomMemory.from_config(mem0_config)
        except (NotImplementedError, ValueError) as e:
            if "list_collections" in str(e) or "Extra fields not allowed" in str(e):
                # Keep only allowed fields
                vector_store_config = {
                    "collection_name": mem0_config["vector_store"]["config"]["collection_name"],
                    "path": mem0_config["vector_store"]["config"]["path"]
                }
                mem0_config["vector_store"]["config"] = vector_store_config
                from mem0 import Memory
                return Memory.from_config(mem0_config)
            raise

    @cached_property
    def markdown(self):
        return self._deps['markdown']

    @cached_property
    def chunker(self):
        # Read from config; the previous hardcoded recursive/512/50 made
        # KnowledgeConfig.chunk_size / chunking_strategy / chunker inert.
        chunker_cfg = self.config.get("chunker") or {}
        return Chunking(
            chunker_type=normalize_chunker_type(chunker_cfg.get("type", "recursive")),
            chunk_size=chunker_cfg.get("chunk_size", 512),
            chunk_overlap=chunker_cfg.get("chunk_overlap", 50),
        )

    def _log(self, message, level=2):
        """Internal logging helper"""
        if self._verbose and self._verbose >= level:
            logger.info(message)

    def _emit_knowledge_event(self, event_type: str, query: str = "", results=None, 
                              agent_id: str = None, source: str = "", chunk_count: int = 0,
                              metadata: dict = None):
        """Emit knowledge trace event if tracing is enabled (zero overhead when disabled)."""
        try:
            from ..trace.context_events import get_context_emitter
            emitter = get_context_emitter()
            if not emitter.enabled:
                return
            agent_name = agent_id or "unknown"
            if event_type == "search":
                result_list = results if isinstance(results, list) else []
                sources = []
                top_score = None
                for r in result_list[:10]:
                    if isinstance(r, dict):
                        meta = r.get("metadata", {})
                        if meta and isinstance(meta, dict):
                            src = meta.get("source") or meta.get("filename", "")
                            if src:
                                sources.append(src)
                        if top_score is None:
                            top_score = r.get("score")
                emitter.knowledge_search(agent_name, query, len(result_list), sources, top_score)
            elif event_type == "add":
                emitter.knowledge_add(agent_name, source, chunk_count, metadata)
        except Exception:
            # Tracing must never break knowledge operations.
            logger.debug("Knowledge %s trace event failed", event_type, exc_info=True)

    def store(self, content, user_id=None, agent_id=None, run_id=None, metadata=None, is_content=False):
        """Store a memory.

        Args:
            is_content: When True, ``content`` is treated as literal text and the
                file-path heuristic is skipped. Callers that have already read a
                file's contents (e.g. chunks from ``_process_single_input``) must
                set this so a chunk ending in ``.txt``/``.pdf``/``.doc``/``.docx``
                is not mistaken for a path and re-dispatched to ``add()``.
        """
        user_id, agent_id = self._stored_ids(user_id, agent_id)
        if agent_id:
            # A search tells the entries of agents apart by this (_search_visible),
            # also in a custom store that does not report the id itself.
            metadata = {**(metadata or {}), "agent_id": agent_id}
        try:
            if isinstance(content, str):
                if not is_content and any(content.lower().endswith(ext) for ext in ['.pdf', '.doc', '.docx', '.txt']):
                    self._log(f"Content appears to be a file path, processing file: {content}")
                    return self.add(content, user_id=user_id, agent_id=agent_id, run_id=run_id, metadata=metadata)
                
                content = content.strip()
                if not content:
                    return []
                
            # Try new API format first, fall back to old format for backward compatibility
            try:
                # Convert content to messages format for mem0 API compatibility
                if isinstance(content, str):
                    messages = [{"role": "user", "content": content}]
                else:
                    messages = content if isinstance(content, list) else [{"role": "user", "content": str(content)}]
                
                result = self.memory.add(messages=messages, user_id=user_id, agent_id=agent_id, run_id=run_id, metadata=metadata)
            except TypeError as e:
                # Fallback to old API format if messages parameter is not supported
                if "unexpected keyword argument" in str(e) or "positional argument" in str(e):
                    self._log(f"Falling back to legacy API format due to: {e}")
                    result = self.memory.add(content, user_id=user_id, agent_id=agent_id, run_id=run_id, metadata=metadata)
                else:
                    raise
            self._log(f"Store operation result: {result}")
            return result
        except Exception as e:
            logger.error(f"Error storing content: {str(e)}")
            return []

    def get_all(self, user_id=None, agent_id=None, run_id=None):
        """Retrieve all memories."""
        user_id, agent_id = self._stored_ids(user_id, agent_id)
        return self.memory.get_all(user_id=user_id, agent_id=agent_id, run_id=run_id)

    def get(self, memory_id):
        """Retrieve a specific memory by ID."""
        return self.memory.get(memory_id)

    def search(self, query, user_id=None, agent_id=None, run_id=None, rerank=None, visible_to=None, **kwargs):
        """Search for memories related to a query.
        
        Args:
            query: The search query string
            user_id: Optional user ID for user-specific search
            agent_id: Optional agent ID for agent-specific search  
            run_id: Optional run ID for run-specific search
            rerank: Whether to use Mem0's advanced reranking. If None, uses config default
            visible_to: Without ``agent_id``: leave out the entries of agents other
                than this one ("" leaves out those of every agent)
            **kwargs: Additional search parameters to pass to Mem0 (keyword_search, filter_memories, etc.)
        
        Returns:
            List of search results, reranked if rerank=True
        """
        user_id, agent_id = self._stored_ids(user_id, agent_id)
        visibility = SEARCH_VISIBILITY.get()
        if visibility:
            visibility["applied"] = True
            if visible_to is None:
                visible_to = visibility["visible_to"]
        # Use config default if rerank not explicitly specified
        if rerank is None:
            rerank = self.config.get("reranker", {}).get("default_rerank", False)
        
        try:
            if visible_to is None or agent_id is not None:
                results = self.memory.search(query, user_id=user_id, agent_id=agent_id, run_id=run_id, rerank=rerank, **kwargs)
            else:
                results = self._search_visible(
                    query, visible_to, user_id=user_id, run_id=run_id, rerank=rerank, **kwargs)
        except TypeError as e:
            # Additional safeguard for mem0 MongoDB vector store issues
            error_msg = str(e).lower()
            if "unexpected keyword argument" in error_msg and "vectors" in error_msg:
                logger.warning(
                    "Knowledge search failed due to mem0 MongoDB vector store compatibility issue. "
                    "This is a known upstream bug: https://github.com/mem0ai/mem0/issues/3185. "
                    "Returning empty results."
                )
                results = []
            else:
                raise
        
        # Emit trace event for knowledge search
        self._emit_knowledge_event("search", query, results, agent_id)
        
        return results

    def _search_visible(self, query, visible_to, limit=None, **kwargs):
        """Search, leaving out rows whose ``agent_id`` is not ``visible_to``.

        Stores can only match an id, so the rows are filtered here. When that
        leaves too few, a wider search looks past the rows of other agents: up to
        1000 rows for more entries, and through the whole store for a first one.
        Without ``limit`` (a custom store may not take one) there is one search.
        """
        fetch = limit
        while True:
            found = self.memory.search(query, **({} if fetch is None else {"limit": fetch}), **kwargs)
            rows = (found.get("results") if isinstance(found, dict) else getattr(found, "results", found)) or []
            visible = visible_rows(rows, visible_to)
            if (fetch is None or len(visible) == len(rows) or len(visible) >= limit or len(rows) < fetch
                    or fetch >= (1000 if visible else 1_000_000)):
                return visible[:limit]
            fetch = min(fetch * 10, 1000) if fetch < 1000 else 1_000_000

    def update(self, memory_id, data):
        """Update a memory."""
        return self.memory.update(memory_id, data)

    def history(self, memory_id):
        """Get the history of changes for a memory."""
        if hasattr(self.memory, "history"):
            return self.memory.history(memory_id)
        raise NotImplementedError(
            f"{type(self.memory).__name__} does not support history()"
        )

    def delete(self, memory_id):
        """Delete a memory. False when the store did not delete it."""
        return self.memory.delete(memory_id)

    def delete_all(self, user_id=None, agent_id=None, run_id=None):
        """Delete all memories."""
        user_id, agent_id = self._stored_ids(user_id, agent_id)
        if hasattr(self.memory, "delete_all"):
            self.memory.delete_all(user_id=user_id, agent_id=agent_id, run_id=run_id)
            from .indexing import clear_partition_state
            clear_partition_state(self, {"user_id": user_id, "agent_id": agent_id, "run_id": run_id})
        else:
            raise NotImplementedError(
                f"{type(self.memory).__name__} does not support delete_all()"
            )

    def reset(self) -> bool:
        """Reset all memories.

        Returns:
            True if the backend actually reset, False if it has no ``reset``
            and the call was a no-op. Callers that report this operation to a
            user must not claim success on a False return: nothing was erased.
        """
        if hasattr(self.memory, "reset"):
            self.memory.reset()
            from .indexing import clear_partition_state
            clear_partition_state(self)
            return True
        logger.warning(
            f"{type(self.memory).__name__} does not support reset(); no-op"
        )
        return False

    def normalize_content(self, content):
        """Normalize content for consistent storage."""
        # Example normalization: strip whitespace, convert to lowercase
        return content.strip().lower()

    def add(self, file_path, user_id=None, agent_id=None, run_id=None, metadata=None):
        """Read file content and store it in memory.
        
        Args:
            file_path: Can be:
                - A string path to local file
                - A URL string
                - A list containing file paths and/or URLs
        """
        if isinstance(file_path, (list, tuple)):
            results = []
            errors = []
            failed_chunks = 0
            first_error = None
            for path in file_path:
                try:
                    result = self._process_single_input(path, user_id, agent_id, run_id, metadata and dict(metadata))
                except Exception as e:  # logged; one bad source does not cost the ones after it
                    first_error = first_error or e
                    continue
                results.extend(result.get('results', []))
                # Per-path failures (e.g. a directory whose files all failed to
                # embed) must survive aggregation; otherwise a list input hides
                # them behind the old success-shaped response.
                errors.extend(result.get('errors', []))
                failed_chunks += result.get('failed_chunks', 0)
            if first_error is not None:
                raise first_error
            return {'results': results, 'relations': [], 'errors': errors,
                    'failed_chunks': failed_chunks}
        
        return self._process_single_input(file_path, user_id, agent_id, run_id, metadata)

    def _process_single_input(self, input_path, user_id=None, agent_id=None, run_id=None, metadata=None):
        """Process a single input which can be a file path, directory, or URL."""
        try:
            # Cloud object storage (s3://, gs://, az://, Azure blob URL).
            # Checked BEFORE the http branch, because an Azure blob URL is https
            # and would otherwise be handed to the web fetcher. The object is
            # downloaded to a local temp file and then read by the SAME readers
            # as any local file, so PDF/DOCX parsing is not reimplemented per
            # provider.
            if isinstance(input_path, str) and is_cloud_source(input_path):
                self._log(f"Fetching cloud source: {input_path}")
                # Download into a TemporaryDirectory so the fetched document is
                # removed after indexing rather than accumulating on disk.
                with tempfile.TemporaryDirectory(prefix="praisonai-kb-") as tmp_dir:
                    local_path = fetch_cloud_source(input_path, dest_dir=tmp_dir)
                    # Persist the ORIGINAL uri in the stored chunk metadata, not
                    # the temp filename -- a temp path is meaningless in a
                    # citation, and two objects with the same basename would
                    # otherwise be indistinguishable.
                    cloud_metadata = dict(metadata or {})
                    cloud_metadata['source'] = input_path
                    result = self._process_single_input(
                        local_path, user_id, agent_id, run_id, cloud_metadata
                    )
                if isinstance(result, dict):
                    result['source'] = input_path
                return result

            # Check if input is URL
            if isinstance(input_path, str) and (input_path.startswith('http://') or input_path.startswith('https://')):
                self._log(f"Processing URL: {input_path}")
                return self._process_url(input_path, user_id, agent_id, run_id, metadata)
            
            # CRITICAL FIX: Check if input is a directory - recursively process all files
            if os.path.isdir(input_path):
                self._log(f"Processing directory: {input_path}")
                all_results = []
                # Per-file failures were logged at WARNING and dropped, so a
                # directory whose every file failed to embed still returned a
                # success-shaped {'results': [], 'relations': []} and the caller
                # believed the knowledge base was populated. Collect them and
                # hand them back.
                all_errors = []
                dir_failed_chunks = 0
                
                # Walk through directory and process all supported files that
                # its .praisonignore and .gitignore do not name, as in index().
                from .indexing import IgnoreMatcher
                ignored, left_out = IgnoreMatcher.from_directory(input_path).should_ignore, 0
                for root, dirs, files in os.walk(input_path):
                    for filename in files:
                        file_path = os.path.join(root, filename)
                        # Only process files with supported extensions
                        if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
                            continue
                        if ignored(os.path.relpath(file_path, input_path)):
                            left_out += 1
                        else:
                            try:
                                result = self._process_single_input(
                                    file_path, user_id, agent_id, run_id, metadata
                                )
                                all_results.extend(result.get('results', []))
                                dir_failed_chunks += result.get('failed_chunks', 0)
                            except Exception as e:
                                logger.warning(f"Failed to process file {file_path}: {e}")
                                all_errors.append({'file': file_path, 'error': str(e)})
                            except (KeyboardInterrupt, SystemExit, GeneratorExit):
                                # Interpreter control-flow signals must propagate
                                # untouched so a Ctrl+C / interpreter shutdown is
                                # not masked as a backend failure.
                                raise
                            except BaseException as e:
                                # A native backend (e.g. Chroma's rust bindings)
                                # can raise a pyo3 PanicException, which is a
                                # BaseException and would otherwise unwind and
                                # kill the process. Re-raise as a Python
                                # RuntimeError so callers stay alive (issue #4376).
                                logger.error(
                                    "Knowledge backend crashed while indexing %s: %s",
                                    file_path, e,
                                )
                                raise RuntimeError(
                                    f"Knowledge indexing backend crashed on {file_path}"
                                ) from e
                
                if not all_results:
                    if all_errors:
                        # Nothing was indexed and we know why. Saying "no
                        # supported files found" here would send the user
                        # looking for the wrong problem entirely.
                        logger.error(
                            "Indexed nothing from %s: all %d file(s) failed; first error: %s",
                            input_path, len(all_errors), all_errors[0]['error'],
                        )
                    else:
                        logger.warning("No supported files found in directory: %s%s", input_path,
                                       f" (its ignore files name all {left_out})" if left_out else "")
                
                return {'results': all_results, 'relations': [], 'errors': all_errors,
                        'failed_chunks': dir_failed_chunks}

            # Check if input ends with any supported extension
            is_supported_file = input_path.lower().endswith(SUPPORTED_EXTENSIONS)
            
            if is_supported_file:
                self._log(f"Processing as file path: {input_path}")
                if not os.path.exists(input_path):
                    logger.error(f"File not found: {input_path}")
                    raise FileNotFoundError(f"File not found: {input_path}")
                
                file_ext = '.' + input_path.lower().split('.')[-1]  # Get extension reliably
                
                # Process file based on type
                if file_ext in DOCUMENT_EXTENSIONS['text']:
                    with open(input_path, 'r', encoding='utf-8') as file:
                        content = file.read().strip()
                    if not content:
                        raise EmptySourceError("Empty text file")
                    # Chunk like every other branch. This one used to store the
                    # whole file as a single memory and lowercase it, so
                    # chunk_size/chunk_overlap were inert on .md/.txt/.csv/.json
                    # /.xml/.html -- the commonest sources -- while .pdf and an
                    # unlisted extension both chunked correctly. A 20 KB guide
                    # became one 20 KB memory that no retrieval could rank, and
                    # the case of every identifier and proper noun was lost on
                    # the way to the model.
                    chunks = self.chunker.chunk(content)
                    memories = [chunk.text.strip() if hasattr(chunk, 'text') else str(chunk).strip()
                                for chunk in chunks if chunk] or [content]
                else:
                    # Use MarkItDown for documents and media
                    result = self.markdown.convert(input_path)
                    content = result.text_content
                    if not content:
                        raise EmptySourceError("No content could be extracted from file")
                    chunks = self.chunker.chunk(content)
                    memories = [chunk.text.strip() if hasattr(chunk, 'text') else str(chunk).strip() 
                              for chunk in chunks if chunk]

                # Set metadata for file
                if not metadata:
                    metadata = {}
                metadata['file_type'] = file_ext.lstrip('.')
                metadata['filename'] = os.path.basename(input_path)
            elif os.path.isfile(input_path):
                # An existing file whose extension is not in the table above --
                # every source file: .py .js .ts .go .rs .java .yaml .toml .sh
                # .ipynb .rst. This used to fall through to the raw-text branch
                # below, which stored the PATH STRING as if it were content and
                # reported success, so indexing a codebase produced a knowledge
                # base of lowercased filenames. Read and chunk it like any other
                # text instead; a file that is not decodable as UTF-8 is skipped
                # loudly rather than stored as its own name.
                self._log(f"Processing as text file (unlisted extension): {input_path}")
                try:
                    with open(input_path, 'r', encoding='utf-8') as file:
                        content = file.read().strip()
                except (UnicodeDecodeError, OSError) as read_error:
                    raise ValueError(
                        f"Cannot read {input_path} as UTF-8 text: {read_error}"
                    ) from read_error
                if not content:
                    raise EmptySourceError("Empty text file")
                chunks = self.chunker.chunk(content)
                memories = [chunk.text.strip() if hasattr(chunk, 'text') else str(chunk).strip()
                            for chunk in chunks if chunk] or [content]
                if not metadata:
                    metadata = {}
                suffix = os.path.splitext(input_path)[1]
                metadata['file_type'] = suffix.lstrip('.') if suffix else ''
                metadata['filename'] = os.path.basename(input_path)
            else:
                # Genuinely raw text handed in instead of a path.
                memories = [self.normalize_content(input_path)]

            if metadata and 'source_hash' in metadata:
                # For index_source: fewer entries than this means it was cut short.
                metadata['chunks'] = sum(map(bool, memories))

            # Create progress display
            from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
            progress = Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                transient=True
            )

            with progress:
                store_task = progress.add_task(f"Adding to Knowledge from {os.path.basename(input_path)}", total=len(memories))
                stored = self._store_chunks(
                    memories, input_path, on_stored=lambda: progress.advance(store_task),
                    user_id=user_id, agent_id=agent_id, run_id=run_id, metadata=metadata)

            # Emit trace event for knowledge add
            self._emit_knowledge_event("add", source=input_path, chunk_count=len(memories), 
                                       metadata=metadata, agent_id=agent_id)
            
            return stored

        except Exception as e:
            logger.error(f"Error processing input {input_path}: {str(e)}", exc_info=True)
            raise

    def _store_chunks(self, memories, source, on_stored=None, **scope):
        """Store the chunks of one file, text or page.

        Raises when every chunk was lost. A *partial* loss is reported as
        ``failed_chunks``, so that callers do not take a half-indexed source
        for a whole one.
        """
        from .models import AddResult

        all_results = []
        attempted = failed_chunks = 0
        for memory in memories:
            if not memory:
                continue
            attempted += 1
            # memories here are already-read contents or literal text the caller
            # handed in -- never a path to re-open, so bypass store()'s file-path
            # heuristic (a chunk ending in ".txt"/".pdf"/".doc"/".docx" would
            # otherwise be mistaken for a filename and silently dropped).
            memory_result = self.store(memory, is_content=True, **scope)
            if not memory_result:
                # store() catches embedding/persistence exceptions and returns a
                # falsy empty list rather than raising, so a falsy result is the
                # one reliable signal that this chunk did not land -- distinct
                # from a truthy result that simply carries no 'results' ids (e.g.
                # mem0's {'ok': True} or a backend that echoes a bare id).
                failed_chunks += 1
                continue
            # Handle both dict and list formats for backward compatibility
            if isinstance(memory_result, dict):
                all_results.extend(memory_result.get('results', []))
            elif isinstance(memory_result, list):
                all_results.extend(memory_result)
            elif isinstance(memory_result, AddResult):
                if not memory_result.success:
                    raise RuntimeError(memory_result.message or "Failed to store chunk")
                # mem0 can make several entries of one chunk.
                raw = memory_result.metadata.get("raw_result")
                raw = raw.get("results") if isinstance(raw, dict) else raw
                all_results.extend(raw if raw and isinstance(raw, list) else [memory_result.id])
            elif isinstance(memory_result, str):  # a bare id, as MongoDB's
                all_results.append(memory_result)
            elif hasattr(memory_result, 'results'):
                all_results.extend(memory_result.results)
            else:
                # Log warning for unexpected types but don't break
                logger.warning(f"Unexpected memory_result type: {type(memory_result)}, skipping")
            if on_stored:
                on_stored()

        # If we tried to store real content and every chunk was swallowed, raise
        # so the directory walk records it in ``errors`` and a single-source
        # caller sees the failure instead of a false success (a wrong model,
        # revoked key, or exhausted quota).
        if attempted and failed_chunks == attempted:
            raise RuntimeError(
                f"Stored nothing from {source}: all {attempted} chunk(s) "
                f"failed (embedding/vector-store backend). See earlier logs."
            )
        return {
            'results': all_results,
            'relations': [],
            'failed_chunks': failed_chunks,
            'attempted_chunks': attempted,
        }

    def _process_url(self, url, user_id=None, agent_id=None, run_id=None, metadata=None):
        """Fetch a URL, extract its content, and store it in memory.

        Uses MarkItDown (already a dependency for document extraction) to fetch
        and convert the remote resource, then chunks and stores it through the
        same path as local files. Failures are surfaced to the caller so a
        single bad URL in a batch is visible, matching local-file behaviour.
        """
        import io
        import mimetypes
        from ..tools.url_safety import is_safe_http_url, safe_fetch
        if not is_safe_http_url(url):
            raise ValueError(f"Refusing to fetch unsafe URL: {url}")
        # Fetched here (pinned, every redirect re-checked), then converted.
        response = safe_fetch(url)
        response.raise_for_status()
        ctype = response.headers.get("content-type", "").split(";")[0].strip()
        result = self.markdown.convert_stream(
            io.BytesIO(response.content), url=str(response.url),
            file_extension=mimetypes.guess_extension(ctype) or os.path.splitext(response.url.path)[1] or None)
        content = getattr(result, 'text_content', None)
        if not content:
            raise ValueError(f"No content could be extracted from URL: {url}")

        chunks = self.chunker.chunk(content)
        memories = [
            chunk.text.strip() if hasattr(chunk, 'text') else str(chunk).strip()
            for chunk in chunks if chunk
        ]

        if not metadata:
            metadata = {}
        metadata['source_type'] = 'url'
        metadata['source'] = url

        stored = self._store_chunks(memories, url, user_id=user_id, agent_id=agent_id, run_id=run_id, metadata=metadata)
        self._emit_knowledge_event(
            "add", source=url, chunk_count=len(memories),
            metadata=metadata, agent_id=agent_id,
        )
        return stored

    def _delete_stale_chunks(self, ids, filepath):
        """Delete ``ids``; returns those that failed, to be tried again next time."""
        failed = []
        # KnowledgeStoreExistsProtocol, looked up on the class: exists() raises
        # when the store cannot be asked, unlike get().
        exists = getattr(type(self.memory), "exists", None)
        for old_id in ids:
            try:
                try:
                    # MongoDB also answers False for a chunk that is already gone
                    if self.delete(old_id) is False:
                        if exists(self.memory, old_id) if exists else self.memory.get(old_id) is not None:
                            raise RuntimeError("the store kept it")
                except Exception:
                    if not exists or exists(self.memory, old_id):
                        raise
            except Exception as e:
                failed.append(old_id)
                logger.warning(f"Failed to delete stale chunk {old_id} for {filepath}: {e}")
        return failed

    def _unshared_chunks(self, tracker, filepath, ids):
        """``ids`` without those another file's record (including sibling folders) holds too."""
        if not ids:
            return ids
        shared = tracker._other_memory_ids(filepath)
        return [i for i in ids if i not in shared]

    def _remove_gone_files(self, tracker, folder, ignore_matcher, skip_hashes=None):
        """Delete the chunks of files that were deleted from ``folder`` or are ignored now.

        Returns a message for each file whose chunks could not all be deleted.
        """
        errors = []
        for filepath in tracker.files():
            deleted = False
            try:
                os.lstat(filepath)
                gone = ignore_matcher.should_ignore(os.path.relpath(filepath, folder))
            except (FileNotFoundError, NotADirectoryError):
                gone = True
                deleted = True
            except OSError:
                gone = False  # not readable at the moment
            if not gone:
                continue
            if deleted and skip_hashes:
                tracked_hash = tracker._get_file_hash(filepath)
                if tracked_hash and tracked_hash in skip_hashes:
                    continue
            stale = self._unshared_chunks(tracker, filepath, tracker.get_memory_ids(filepath))
            kept = self._delete_stale_chunks(stale, filepath)
            if kept:
                tracker.mark_indexed(filepath, {"hash": None, "mtime": None}, memory_ids=kept)
                errors.append(f"{filepath}: {len(kept)} chunk(s) of the removed file could not be deleted")
            else:
                tracker.forget(filepath)
                logger.info("Removed %s from the knowledge store: it is deleted or ignored now", filepath)
        return errors

    def index(
        self,
        path: str,
        incremental: bool = True,
        force: bool = False,
        include_glob: list = None,
        exclude_glob: list = None,
        user_id: str = None,
        agent_id: str = None,
        run_id: str = None,
    ):
        """
        Index a directory or file for knowledge retrieval.
        
        Supports incremental indexing - only changed files are re-indexed. A run over
        a whole folder also removes the chunks of files that were deleted from it or
        that its ignore files name now. The record of what is indexed is kept for
        each store and scope.
        
        Args:
            path: Directory or file path to index
            incremental: If True, only index changed files (default: True)
            force: If True, re-index all files regardless of changes. Either way
                the new chunks of a file replace those of its last indexing.
                mem0 needs the old ones removed first: if storing then fails,
                the file has none until the next run, which indexes it again.
            include_glob: List of glob patterns to include (e.g., ["*.py", "*.md"])
            exclude_glob: List of glob patterns to exclude (e.g., ["*.log", "test_*"])
            user_id: Optional user ID for scoping
            agent_id: Optional agent ID for scoping
            run_id: Optional run ID for scoping
            
        Returns:
            IndexResult with indexing statistics
        """
        from .indexing import IndexResult, CorpusStats, IgnoreMatcher, load_file_tracker
        import time as time_module
        import fnmatch as fnmatch_module
        
        start_time = time_module.time()
        
        if not os.path.exists(path):
            return IndexResult(success=False, errors=[f"{path}: no such file or directory"])

        result = IndexResult()
        
        # Initialize file tracker for incremental indexing
        from ..paths import DEFAULT_DIR_NAME
        state_dir = os.path.join(os.path.dirname(path) if os.path.isfile(path) else path, DEFAULT_DIR_NAME)
        os.makedirs(state_dir, exist_ok=True)
        stored_user, stored_agent = self._stored_ids(user_id, agent_id)
        try:
            tracker = load_file_tracker(
                self, state_dir, {"user_id": stored_user, "agent_id": stored_agent, "run_id": run_id}
            )
        except RuntimeError as e:
            result.success = False
            result.errors.append(str(e))
            return result
        
        # Initialize ignore matcher
        ignore_matcher = IgnoreMatcher.from_directory(path if os.path.isdir(path) else os.path.dirname(path))
        
        # Collect files to index
        files_to_index = []
        
        if os.path.isfile(path):
            files_to_index = [path]
        else:
            for root, dirs, files in os.walk(path):
                # Skip hidden and ignored directories
                dirs[:] = [
                    d for d in dirs if not d.startswith('.')
                    and not ignore_matcher.can_skip_folder(os.path.relpath(os.path.join(root, d), path))
                ]
                
                for filename in files:
                    filepath = os.path.join(root, filename)
                    rel_path = os.path.relpath(filepath, path)
                    
                    # Check ignore patterns
                    if ignore_matcher.should_ignore(rel_path):
                        continue
                    
                    # Check include patterns
                    if include_glob:
                        matched = False
                        for pattern in include_glob:
                            if fnmatch_module.fnmatch(filename, pattern):
                                matched = True
                                break
                        if not matched:
                            continue
                    
                    # Check exclude patterns
                    if exclude_glob:
                        excluded = False
                        for pattern in exclude_glob:
                            if fnmatch_module.fnmatch(filename, pattern) or fnmatch_module.fnmatch(rel_path, pattern):
                                excluded = True
                                break
                        if excluded:
                            continue
                    
                    files_to_index.append(filepath)
        
        # Index files
        total_chunks = 0
        failed_hashes = set()
        merges_entries = getattr(self.memory, "merges_entries", False)
        gone_ids_by_hash = {}
        all_gone_ids = set()
        if merges_entries and os.path.isdir(path) and not include_glob and not exclude_glob:
            for tracked_path in tracker.files():
                gone = False
                try:
                    os.lstat(tracked_path)
                    gone = ignore_matcher.should_ignore(os.path.relpath(tracked_path, path))
                except (FileNotFoundError, NotADirectoryError):
                    gone = True
                except OSError as stat_err:
                    logger.debug("Could not stat tracked file %s: %s", tracked_path, stat_err)
                if gone:
                    tracked_ids = tracker.get_memory_ids(tracked_path)
                    if tracked_ids:
                        all_gone_ids.update(tracked_ids)
                        tracked_hash = tracker._get_file_hash(tracked_path)
                        if tracked_hash:
                            gone_ids_by_hash.setdefault(tracked_hash, []).extend(tracked_ids)
        saved = time_module.monotonic()
        for filepath in files_to_index:
            # A run that is killed keeps its record, except for the last second.
            if time_module.monotonic() - saved > 1:
                tracker.save()
                saved = time_module.monotonic()
            delete_first = False
            removed = False  # whether earlier text is gone before the new text is in
            try:
                # Old chunks that an earlier run could not delete: try them again,
                # also when the file has not changed since.
                pending = tracker.get_memory_ids(filepath, "stale_ids")
                if pending:
                    kept = self._delete_stale_chunks(
                        self._unshared_chunks(tracker, filepath, pending), filepath)
                    tracker._drop_memory_ids(filepath, [i for i in pending if i not in kept], kept)

                # Check if file has changed (for incremental indexing)
                if incremental and not force and not tracker.has_changed(filepath):
                    result.files_skipped += 1
                    continue

                # The new chunks replace the previous ones, which otherwise stay
                # retrievable next to them. They go last, so that a failed
                # indexing keeps them; mem0 may merge new text into an old
                # entry, so there they go first.
                old_ids = tracker.get_memory_ids(filepath)
                partial_ids = tracker.get_memory_ids(filepath, "partial_ids")
                complete_ids = [i for i in old_ids if i not in partial_ids]
                delete_first = bool(old_ids) and getattr(self.memory, "merges_entries", False)
                if delete_first:
                    stale = self._unshared_chunks(tracker, filepath, old_ids)
                    old_ids = self._delete_stale_chunks(stale, filepath)
                    removed = len(old_ids) < len(stale)
                    tracker.mark_indexed(filepath, {"hash": None, "mtime": None}, memory_ids=old_ids)

                # Index the file
                unembedded = getattr(self.memory, "unembedded", 0)
                add_result = self.add(
                    filepath,
                    user_id=user_id,
                    agent_id=agent_id,
                    run_id=run_id,
                )
                
                # Count chunks and collect the new memory IDs for this file
                new_memory_ids = []
                updated_memory_ids = []
                deleted_memory_ids = set()
                failed_chunks = 0
                if add_result and isinstance(add_result, dict):
                    results_list = add_result.get('results', [])
                    # Not the entries: mem0 can make or change several for one chunk.
                    stored = add_result.get('attempted_chunks', 0) - add_result.get('failed_chunks', 0)
                    total_chunks += stored or len(results_list)
                    for entry in results_list:
                        if isinstance(entry, dict) and entry.get('id') is not None:
                            # mem0 also names entries it only changed or deleted: maybe another file's.
                            event = str(entry.get('event') or 'ADD').upper()
                            if event == 'ADD':
                                new_memory_ids.append(entry['id'])
                            elif event in ('UPDATE', 'NONE'):
                                updated_memory_ids.append(entry['id'])
                            elif event == 'DELETE':
                                deleted_memory_ids.add(entry['id'])
                        elif entry and isinstance(entry, str):
                            new_memory_ids.append(entry)

                    # A file that stored only some of its chunks is indexed but
                    # incomplete; record it so ``success`` reflects the loss.
                    failed_chunks = add_result.get('failed_chunks', 0)
                    # MongoDB stores a chunk whose embedding failed, but a search won't find it.
                    failed_chunks += getattr(self.memory, "unembedded", 0) - unembedded
                    if failed_chunks:
                        attempted_chunks = add_result.get('attempted_chunks', 0)
                        result.errors.append(
                            f"{filepath}: {failed_chunks} of {attempted_chunks} "
                            f"chunk(s) failed to index"
                        )
                
                # A store that derives ids from the text can return an old one.
                old_ids = [i for i in old_ids if i not in new_memory_ids]
                if not delete_first:
                    # An incomplete run replaces only what an incomplete one left.
                    stale = [i for i in old_ids if not failed_chunks or i in partial_ids]
                    failed = self._delete_stale_chunks(self._unshared_chunks(tracker, filepath, stale), filepath)
                    old_ids = [i for i in old_ids if i not in stale or i in failed]

                # Mark as indexed (with memory IDs for future stale-chunk
                # cleanup). Any old IDs that failed to delete are retained so the
                # next run retries them rather than leaving orphaned chunks.
                file_info = tracker.get_file_info(filepath)
                if merges_entries and not failed_chunks and all_gone_ids:
                    # A merging store (e.g. mem0) can merge a renamed file into its
                    # gone predecessor's entry (UPDATE/NONE), returning no new ADD IDs.
                    # Carry those gone IDs onto the new path so _remove_gone_files does
                    # not delete the merged entry afterwards.
                    carried = []
                    if updated_memory_ids:
                        carried.extend(i for i in updated_memory_ids if i in all_gone_ids)
                    if not new_memory_ids:
                        carried.extend(
                            i for i in gone_ids_by_hash.get(file_info.get("hash"), ())
                            if i not in deleted_memory_ids
                        )
                    if carried:
                        new_memory_ids = list(dict.fromkeys(new_memory_ids + carried))
                if not delete_first and failed:
                    file_info["stale_ids"] = failed
                if failed_chunks:
                    original_hash = file_info.get("hash")
                    if original_hash:
                        failed_hashes.add(original_hash)
                    file_info["hash"] = None  # incomplete: index it again next time
                    file_info["partial_ids"] = [i for i in old_ids if i in partial_ids] + [
                        i for i in new_memory_ids if i not in complete_ids]
                tracker.mark_indexed(filepath, file_info, memory_ids=old_ids + new_memory_ids)
                
                result.files_indexed += 1
                
            except EmptySourceError as e:
                # The file no longer has any text, so its old chunks are outdated.
                stale = self._unshared_chunks(tracker, filepath, tracker.get_memory_ids(filepath))
                kept = self._delete_stale_chunks(stale, filepath)
                tracker.mark_indexed(filepath, {"hash": None, "mtime": None}, memory_ids=kept)
                result.errors.append(f"{filepath}: {str(e)}")
            except Exception as e:
                try:
                    failed_hash = tracker.get_file_info(filepath).get("hash")
                    if failed_hash:
                        failed_hashes.add(failed_hash)
                except OSError as hash_err:
                    logger.debug("Could not hash failed file %s: %s", filepath, hash_err)
                lost = ("; its earlier text was already removed (this store merges entries), "
                        "and the next run indexes it again") if removed else ""
                result.errors.append(f"{filepath}: {str(e)}{lost}")
            except BaseException:  # Ctrl+C
                tracker.save()
                raise

        # Only a run over the whole folder can tell which files are gone.
        # Run after indexing so a renamed file whose re-indexing failed keeps
        # its old chunks until a subsequent successful run.
        if os.path.isdir(path) and not include_glob and not exclude_glob:
            result.errors.extend(self._remove_gone_files(tracker, path, ignore_matcher, skip_hashes=failed_hashes))

        # Save tracker state
        tracker.save()
        
        # Calculate stats
        result.chunks_created = total_chunks
        result.duration_seconds = time_module.time() - start_time
        result.corpus_stats = CorpusStats(
            file_count=result.files_indexed + result.files_skipped,
            chunk_count=total_chunks,
            path=path,
            indexed_at=datetime.now().isoformat(),
        )
        
        # ``success`` was never assigned, so it kept the dataclass default of
        # True no matter what happened: a run where every file failed to embed
        # still returned success=True with files_indexed=0 and each failure
        # sitting in ``errors``, and a caller doing ``if result.success`` went on
        # believing the corpus was indexed.
        #
        # A partial failure counts. Losing one file out of ten from a knowledge
        # base is precisely the kind of loss that should not be silent, and the
        # caller still has ``errors`` and ``total_files`` for the detail.
        result.success = not result.errors

        # Store corpus stats for later retrieval
        self._corpus_stats = result.corpus_stats

        # success defaults to True on the dataclass and was never assigned, so
        # index() reported success even when every file failed to embed and
        # result.errors was full. Derive it from the errors already collected.
        result.success = not result.errors

        return result
    
    def get_corpus_stats(self):
        """
        Get statistics about the indexed corpus.
        
        Returns:
            CorpusStats with file count, chunk count, and strategy recommendation
        """
        from .indexing import CorpusStats
        
        if hasattr(self, '_corpus_stats') and self._corpus_stats:
            return self._corpus_stats
        
        # Return empty stats if not indexed
        return CorpusStats()