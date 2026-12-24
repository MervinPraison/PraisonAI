"""
RetrievalConfig - Unified configuration for Agent retrieval behavior.

This is the SINGLE configuration surface for all retrieval settings.
Replaces separate knowledge_config and rag_config parameters.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from enum import Enum


class RetrievalPolicy(str, Enum):
    """Policy for when to perform retrieval."""
    AUTO = "auto"      # Decide based on query heuristics
    ALWAYS = "always"  # Always retrieve
    NEVER = "never"    # Never retrieve (direct chat only)


class CitationsMode(str, Enum):
    """How to include citations in responses."""
    APPEND = "append"    # Append sources at end
    INLINE = "inline"    # Inline citation markers
    HIDDEN = "hidden"    # Include in metadata only, not in response text


# Choosing any of these makes the AUTO policy conditional.
_POLICY_FIELDS = ("policy", "auto_keywords", "auto_min_length")


@dataclass
class RetrievalConfig:
    """
    Unified configuration for Agent retrieval behavior.
    
    This is the SINGLE configuration surface that replaces:
    - knowledge_config
    - rag_config
    
    Attributes:
        enabled: Whether retrieval is enabled (default: True if knowledge provided)
        policy: When to retrieve (auto, always, never). Left unset it reads AUTO, but
            every turn retrieves, as if ALWAYS, unless auto_keywords or auto_min_length is set
        top_k: Number of chunks to retrieve
        min_score: Minimum relevance score threshold (0.0-1.0)
        max_context_tokens: Maximum tokens for retrieved context
        rerank: Whether to rerank results for better relevance
        hybrid: Whether to use hybrid retrieval (dense + keyword)
        citations: Whether to include source citations
        citations_mode: How to include citations (append, inline, hidden)
        
        # Vector store configuration
        vector_store_provider: Vector store provider (chroma, mongodb, etc.)
        vector_store_config: Provider-specific configuration
        collection_name: Collection/index name
        persist_path: Path for persistent storage
        
        # Embedding configuration
        embedder_provider: Embedding provider
        embedder_model: Embedding model name
        
        # Advanced options
        auto_keywords: Keywords that trigger retrieval in auto mode
        auto_min_length: Minimum query length for auto retrieval
        context_template: Template for formatting retrieved context
        system_separation: Whether to use system prompt separation for safety
    """
    # Core retrieval settings
    enabled: bool = True
    policy: RetrievalPolicy = RetrievalPolicy.AUTO
    top_k: int = 5
    min_score: float = 0.0
    max_context_tokens: int = 4000
    rerank: bool = False
    rerank_model: Optional[str] = None
    hybrid: bool = False
    citations: bool = True
    citations_mode: CitationsMode = CitationsMode.APPEND
    
    # Token budget settings (Phase 1)
    model_context_window: Optional[int] = None  # Auto-detect if None
    reserved_response_tokens: int = 4096
    dynamic_budget: bool = True  # Use dynamic budget calculation
    
    # Strategy selection (Phase 3)
    strategy: str = "auto"  # auto, direct, basic, hybrid, reranked, compressed, hierarchical
    
    # Compression settings (Phase 5)
    compress: bool = False
    compression_ratio: float = 0.5  # Target compression ratio
    
    # Filtering settings (Phase 4)
    include_glob: Optional[list] = None  # Glob patterns to include
    exclude_glob: Optional[list] = None  # Glob patterns to exclude
    path_filter: Optional[str] = None  # Regex for path filtering
    
    # Chunking configuration (applied when documents are ingested)
    chunking_strategy: str = "recursive"
    chunk_size: int = 512
    chunk_overlap: int = 50

    # Vector store configuration
    vector_store_provider: str = "chroma"
    vector_store_config: Dict[str, Any] = field(default_factory=dict)
    collection_name: Optional[str] = None
    persist_path: str = None  # Resolved to str(get_project_data_dir()) in __post_init__
    
    # Embedding configuration
    embedder_provider: Optional[str] = None
    embedder_model: Optional[str] = None
    embedder_config: Optional[Dict[str, Any]] = None  # Full mem0 embedder dict: {"provider": ..., "config": {...}}
    
    # Auto mode heuristics
    auto_keywords: frozenset = field(default_factory=lambda: frozenset({
        "what", "how", "why", "when", "where", "who", "which",
        "explain", "describe", "summarize", "find", "search",
        "tell me", "show me", "according to", "based on",
        "cite", "source", "reference", "document", "paper",
    }))
    auto_min_length: int = 10
    
    # Context formatting
    context_template: str = """<retrieved_context>
{context}
</retrieved_context>"""
    system_separation: bool = True  # Use system prompt separation for safety

    def __new__(cls, *args, **kwargs):
        config = super().__new__(cls)
        # The field cannot tell a chosen AUTO from the default one.
        config._policy_given = len(args) > 1 or not kwargs.keys().isdisjoint(_POLICY_FIELDS)
        return config

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in _POLICY_FIELDS and "_policy_chosen" in self.__dict__:
            self._policy_chosen = True  # set after construction

    def __post_init__(self):
        self._policy_chosen = self.__dict__.pop("_policy_given")
        if self.persist_path is None:
            from ..paths import get_project_data_dir
            self.persist_path = str(get_project_data_dir())
    
    def get_token_budget(self, model_name: Optional[str] = None):
        """
        Get TokenBudget instance for this config.
        
        Args:
            model_name: Optional model name for context window detection
            
        Returns:
            TokenBudget configured for this retrieval config
        """
        from .budget import TokenBudget, get_model_context_window
        
        # Use configured context window or auto-detect from model
        if self.model_context_window is not None:
            context_window = self.model_context_window
        elif model_name:
            context_window = get_model_context_window(model_name)
        else:
            context_window = 128000  # Default fallback
        
        return TokenBudget(
            model_max_tokens=context_window,
            reserved_response_tokens=self.reserved_response_tokens,
        )
    
    def get_strategy(self, corpus_stats=None):
        """
        Get retrieval strategy based on config and corpus stats.
        
        Args:
            corpus_stats: Optional CorpusStats for auto-selection
            
        Returns:
            RetrievalStrategy enum value
        """
        from .strategy import select_strategy, RetrievalStrategy
        
        if corpus_stats is None:
            # No stats, use explicit strategy or default
            if self.strategy and self.strategy != "auto":
                try:
                    return RetrievalStrategy(self.strategy.lower())
                except ValueError:
                    pass
            return RetrievalStrategy.BASIC
        
        return select_strategy(corpus_stats, override=self.strategy)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "policy": self.policy.value if isinstance(self.policy, RetrievalPolicy) else self.policy,
            "top_k": self.top_k,
            "min_score": self.min_score,
            "max_context_tokens": self.max_context_tokens,
            "rerank": self.rerank,
            "rerank_model": self.rerank_model,
            "hybrid": self.hybrid,
            "citations": self.citations,
            "citations_mode": self.citations_mode.value if isinstance(self.citations_mode, CitationsMode) else self.citations_mode,
            "model_context_window": self.model_context_window,
            "reserved_response_tokens": self.reserved_response_tokens,
            "dynamic_budget": self.dynamic_budget,
            "strategy": self.strategy,
            "compress": self.compress,
            "compression_ratio": self.compression_ratio,
            "include_glob": self.include_glob,
            "exclude_glob": self.exclude_glob,
            "path_filter": self.path_filter,
            "chunking_strategy": self.chunking_strategy,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "vector_store_provider": self.vector_store_provider,
            "vector_store_config": self.vector_store_config,
            "collection_name": self.collection_name,
            "persist_path": self.persist_path,
            "embedder_provider": self.embedder_provider,
            "embedder_model": self.embedder_model,
            "embedder_config": self.embedder_config,
            "auto_keywords": sorted(self.auto_keywords),
            "auto_min_length": self.auto_min_length,
            "policy_chosen": self._policy_chosen,
            "context_template": self.context_template,
            "system_separation": self.system_separation,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RetrievalConfig":
        """Create from dictionary."""
        chosen = {name: data[name] for name in ("policy", "auto_min_length") if name in data}
        if isinstance(chosen.get("policy"), str):
            chosen["policy"] = RetrievalPolicy(chosen["policy"])
        
        citations_mode = data.get("citations_mode", "append")
        if isinstance(citations_mode, str):
            citations_mode = CitationsMode(citations_mode)
        
        auto_keywords = data.get("auto_keywords")
        if auto_keywords is not None:
            if isinstance(auto_keywords, (list, set)):
                auto_keywords = frozenset(auto_keywords)
            chosen["auto_keywords"] = auto_keywords
        
        config = cls(
            enabled=data.get("enabled", True),
            top_k=data.get("top_k", 5),
            min_score=data.get("min_score", 0.0),
            max_context_tokens=data.get("max_context_tokens", 4000),
            rerank=data.get("rerank", False),
            rerank_model=data.get("rerank_model"),
            hybrid=data.get("hybrid", False),
            citations=data.get("citations", True),
            citations_mode=citations_mode,
            model_context_window=data.get("model_context_window"),
            reserved_response_tokens=data.get("reserved_response_tokens", 4096),
            dynamic_budget=data.get("dynamic_budget", True),
            strategy=data.get("strategy", "auto"),
            compress=data.get("compress", False),
            compression_ratio=data.get("compression_ratio", 0.5),
            include_glob=data.get("include_glob"),
            exclude_glob=data.get("exclude_glob"),
            path_filter=data.get("path_filter"),
            chunking_strategy=data.get("chunking_strategy", "recursive"),
            chunk_size=data.get("chunk_size", 512),
            chunk_overlap=data.get("chunk_overlap", 50),
            vector_store_provider=data.get("vector_store_provider", "chroma"),
            vector_store_config=data.get("vector_store_config", {}),
            collection_name=data.get("collection_name"),
            persist_path=data.get("persist_path"),
            embedder_provider=data.get("embedder_provider"),
            embedder_model=data.get("embedder_model"),
            embedder_config=data.get("embedder_config"),
            context_template=data.get("context_template", cls.__dataclass_fields__["context_template"].default),
            system_separation=data.get("system_separation", True),
            **chosen,
        )
        # to_dict() lists every field, so it also says whether the policy was chosen.
        config._policy_chosen = data.get("policy_chosen", config._policy_chosen)
        return config
    
    def to_knowledge_config(self) -> Dict[str, Any]:
        """Convert to Knowledge-compatible config."""
        config = {
            "vector_store": {
                "provider": self.vector_store_provider,
                "config": {
                    "path": self.persist_path,
                    **self.vector_store_config,
                }
            }
        }
        if self.collection_name:
            config["vector_store"]["config"]["collection_name"] = self.collection_name
        
        # Normalise embedder into mem0's {"provider": ..., "config": {...}} shape.
        # A full embedder_config dict (from KnowledgeConfig.embedder_config) takes
        # precedence; embedder_provider acts as a shorthand for the provider.
        if self.embedder_config:
            embedder = dict(self.embedder_config)
            if "provider" not in embedder and self.embedder_provider:
                embedder["provider"] = self.embedder_provider
            config["embedder"] = embedder
        elif self.embedder_provider or self.embedder_model:
            config["embedder"] = {}
            if self.embedder_provider:
                config["embedder"]["provider"] = self.embedder_provider
            if self.embedder_model:
                config["embedder"]["config"] = {"model": self.embedder_model}
        
        if self.rerank:
            config["reranker"] = {"enabled": True, "default_rerank": True}
            if self.rerank_model:
                # mem0's RerankerConfig needs a provider to instantiate the
                # reranker; a config with only {"model": ...} is dropped by
                # Knowledge._prepare_mem0_config and the request is silently
                # lost. Derive the provider from a "provider/model" prefix
                # (e.g. "cohere/rerank-v3" -> provider "cohere") so the model
                # is actionable; fall back to the model string as provider.
                model = self.rerank_model
                provider = model.split("/", 1)[0] if "/" in model else model
                config["reranker"]["provider"] = provider
                config["reranker"]["config"] = {"model": model}

        # Chunking must reach Knowledge, which otherwise hardcodes
        # recursive/512/50 and ignores the user's chunk settings entirely.
        config["chunker"] = {
            "type": self.chunking_strategy,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }

        return config
    
    def to_rag_config(self) -> Dict[str, Any]:
        """Convert to RAG pipeline config."""
        from .models import RetrievalStrategy
        
        strategy = RetrievalStrategy.HYBRID if self.hybrid else RetrievalStrategy.BASIC
        
        return {
            "top_k": self.top_k,
            "min_score": self.min_score,
            "max_context_tokens": self.max_context_tokens,
            "include_citations": self.citations,
            "retrieval_strategy": strategy,
            "rerank": self.rerank,
        }
    
    def should_retrieve(self, query: str, force: bool = False, skip: bool = False) -> bool:
        """
        Determine if retrieval should be performed for a query.
        
        Args:
            query: The user query
            force: Force retrieval regardless of policy
            skip: Skip retrieval regardless of policy
            
        Returns:
            True if retrieval should be performed
        """
        if not self.enabled:
            return False
        if skip:
            return False
        if force:
            return True
        
        if self.policy == RetrievalPolicy.ALWAYS:
            return True
        elif self.policy == RetrievalPolicy.NEVER:
            return False
        else:  # AUTO
            return not self._policy_chosen or self._needs_retrieval(query)
    
    def _needs_retrieval(self, query: str) -> bool:
        """Check if query needs retrieval based on heuristics."""
        # Check minimum length
        if len(query.strip()) < self.auto_min_length:
            return False
        
        # Check for keywords
        query_lower = query.lower()
        for keyword in self.auto_keywords:
            if keyword in query_lower:
                return True
        
        # Check for question marks
        if "?" in query:
            return True
        
        return False


# Convenience function to create config from legacy parameters
def create_retrieval_config(
    knowledge_config: Optional[Dict[str, Any]] = None,
    rag_config: Optional[Dict[str, Any]] = None,
    retrieval_config: Optional[Dict[str, Any]] = None,
) -> Optional[RetrievalConfig]:
    """
    Create RetrievalConfig from various input formats.
    
    Supports:
    - New unified retrieval_config dict
    - Legacy knowledge_config + rag_config dicts
    - RetrievalConfig instance passthrough
    
    Args:
        knowledge_config: Legacy knowledge configuration
        rag_config: Legacy RAG configuration
        retrieval_config: New unified configuration
        
    Returns:
        RetrievalConfig instance or None
    """
    if retrieval_config is not None:
        if isinstance(retrieval_config, RetrievalConfig):
            return retrieval_config
        return RetrievalConfig.from_dict(retrieval_config)
    
    if knowledge_config is None and rag_config is None:
        return None
    
    # Merge legacy configs
    merged = {}
    
    if knowledge_config:
        # Extract vector store settings
        vs = knowledge_config.get("vector_store", {})
        if vs:
            merged["vector_store_provider"] = vs.get("provider", "chroma")
            merged["vector_store_config"] = vs.get("config", {})
            if "collection_name" in vs.get("config", {}):
                merged["collection_name"] = vs["config"]["collection_name"]
            if "path" in vs.get("config", {}):
                merged["persist_path"] = vs["config"]["path"]
        
        # Extract embedder settings
        emb = knowledge_config.get("embedder", {})
        if emb:
            merged["embedder_provider"] = emb.get("provider")
            if "config" in emb and "model" in emb["config"]:
                merged["embedder_model"] = emb["config"]["model"]
    
    if rag_config:
        # Map RAG config fields
        if "top_k" in rag_config:
            merged["top_k"] = rag_config["top_k"]
        if "min_score" in rag_config:
            merged["min_score"] = rag_config["min_score"]
        if "max_context_tokens" in rag_config:
            merged["max_context_tokens"] = rag_config["max_context_tokens"]
        if "include_citations" in rag_config:
            merged["citations"] = rag_config["include_citations"]
        if "rerank" in rag_config:
            merged["rerank"] = rag_config["rerank"]
        if "retrieval_strategy" in rag_config:
            strategy = rag_config["retrieval_strategy"]
            if strategy == "hybrid":
                merged["hybrid"] = True
    
    return RetrievalConfig.from_dict(merged) if merged else RetrievalConfig()
