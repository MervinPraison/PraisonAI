"""
Smart Retriever for PraisonAI Agents (Phase 4).

Provides enhanced retrieval with:
- Hybrid retrieval (keyword + semantic)
- Metadata filtering
- Path/glob filtering
- Pluggable reranking

No heavy imports at module level.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Set, runtime_checkable

from .protocols import RerankerProtocol  # one definition; this import path still works

logger = logging.getLogger(__name__)


@runtime_checkable
class RetrieverProtocol(Protocol):
    """Protocol for retrieval implementations."""
    
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant chunks for query."""
        ...


@dataclass
class RetrievalResult:
    """Result of a retrieval operation."""
    chunks: List[Dict[str, Any]] = field(default_factory=list)
    total_found: int = 0
    strategy_used: str = "basic"
    reranked: bool = False
    filtered: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    #: True when the knowledge store raised instead of returning matches. An
    #: empty ``chunks`` list alone cannot tell a caller which happened, and the
    #: two mean opposite things: "nothing matched" is an answer, "the store is
    #: unreachable" means the agent is about to answer without its knowledge
    #: base and should say so.
    retrieval_failed: bool = False
    #: The store's error message when ``retrieval_failed`` is True.
    error: Optional[str] = None


class SmartRetriever:
    """
    Enhanced retriever with hybrid search, filtering, and reranking.
    
    Implements the retrieval ladder based on strategy:
    - DIRECT: Return all content
    - BASIC: Semantic search only
    - HYBRID: Keyword + semantic search
    - RERANKED: Hybrid + cross-encoder reranking
    """
    
    def __init__(
        self,
        knowledge=None,
        reranker: Optional[RerankerProtocol] = None,
        verbose: bool = False,
    ):
        """
        Initialize SmartRetriever.
        
        Args:
            knowledge: Knowledge instance for retrieval
            reranker: Optional reranker implementation
            verbose: Enable verbose logging
        """
        self._knowledge = knowledge
        self._reranker = reranker
        self._verbose = verbose
    
    def retrieve(
        self,
        query: str,
        strategy: str = "basic",
        top_k: int = 10,
        rerank_top_k: Optional[int] = None,
        include_glob: Optional[List[str]] = None,
        exclude_glob: Optional[List[str]] = None,
        path_filter: Optional[str] = None,
        metadata_filters: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> RetrievalResult:
        """
        Retrieve relevant chunks using specified strategy.
        
        Args:
            query: Search query
            strategy: Retrieval strategy (direct, basic, hybrid, reranked)
            top_k: Number of results to return
            rerank_top_k: Number of results after reranking
            include_glob: Glob patterns to include
            exclude_glob: Glob patterns to exclude
            path_filter: Regex for path filtering
            metadata_filters: Metadata key-value filters
            user_id: User ID for scoping
            agent_id: Agent ID for scoping
            
        Returns:
            RetrievalResult with chunks and metadata
        """
        result = RetrievalResult(strategy_used=strategy)
        
        if not self._knowledge:
            return result
        
        has_filters = bool(include_glob or exclude_glob or path_filter or metadata_filters)
        if path_filter:
            import re
            try:
                re.compile(path_filter)
            except re.error as e:
                # Fail closed: silently dropping the filter would return every
                # chunk while still reporting the result as filtered.
                raise ValueError(f"Invalid path_filter regex {path_filter!r}: {e}") from e
        
        # Filters are applied after the store truncates, so over-fetch when any
        # is set (same rule as Memory's metadata_filter search) -- otherwise a
        # filter whose matches sit just below the top_k cut returns nothing.
        fetch_k = top_k * 3 if strategy in ("reranked", "hybrid") else top_k
        if has_filters:
            fetch_k = max(fetch_k, top_k * 10)
        
        # Get initial results from knowledge store
        search_results, error = self._search(
            query=query,
            top_k=fetch_k,
            user_id=user_id,
            agent_id=agent_id,
        )
        # Surface a store failure on the result. Without this the caller sees an
        # empty chunk list and cannot tell whether the knowledge base had no
        # match or was never reached. The error is returned rather than stored
        # on self so concurrent calls on one retriever cannot see each other's.
        if error:
            result.retrieval_failed = True
            result.error = error
            result.metadata["retrieval_error"] = error
        
        chunks = self._normalize_results(search_results)
        result.total_found = len(chunks)
        
        # Apply filters
        if has_filters:
            chunks = self._apply_filters(
                chunks,
                include_glob=include_glob,
                exclude_glob=exclude_glob,
                path_filter=path_filter,
                metadata_filters=metadata_filters,
            )
            result.filtered = True

        for chunk in chunks:
            chunk.pop('_path_fallbacks', None)

        # Apply reranking if strategy requires it
        if strategy in ("reranked", "compressed", "hierarchical") and self._reranker:
            chunks = self._reranker.rerank(query, chunks, top_k=rerank_top_k or top_k)
            result.reranked = True
        
        # Limit to top_k
        result.chunks = chunks[:top_k]
        
        return result
    
    def _search(
        self,
        query: str,
        top_k: int,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> tuple:
        """Perform search on knowledge store. Returns ``(results, error)``."""
        try:
            results = self._knowledge.search(
                query,
                user_id=user_id,
                agent_id=agent_id,
                limit=top_k,
            )
            # mem0's adapter reports a failure in the result instead of raising.
            metadata = getattr(results, "metadata", None)  # a list with mem0's graph
            failure = metadata.get("error") if isinstance(metadata, dict) else None
            return results, None if failure is None else str(failure) or "The knowledge store failed without a reason"
        except Exception as e:
            # Record the failure rather than returning a bare [] that is
            # indistinguishable from "nothing matched". Knowledge.search itself
            # re-raises, so reaching here means the store really is broken --
            # misconfigured, unreachable, or refusing auth -- and the agent is
            # about to answer with no context at all.
            error = f"{type(e).__name__}: {e}"
            # Do not log the raw query: it may carry personal data, credentials
            # or proprietary text, and this line lands at ERROR in application
            # logs. The exception text is enough to diagnose the store; the
            # query length is enough to tell an empty probe from a real one.
            logger.error(
                "Knowledge retrieval failed (query length %d): %s. "
                "Returning no chunks; the answer will not use the knowledge base.",
                len(query or ""), error,
            )
            return [], error
    
    def _normalize_results(self, results: Any) -> List[Dict[str, Any]]:
        """Normalize search results to list of dicts."""
        if hasattr(results, 'to_dict'):  # SearchResult, as the built-in stores return
            results = results.to_dict()
        if not results:
            return []
        
        # Handle dict with 'results' key
        if isinstance(results, dict):
            if 'results' in results:
                items = results.get('results', [])
            else:
                items = [results]
        elif isinstance(results, list):
            items = results
        else:
            return []
        
        normalized = []
        for item in items:
            if item is None:
                continue
            if not isinstance(item, dict) and hasattr(item, 'to_dict'):
                item = item.to_dict()
            if isinstance(item, dict):
                text = item.get('text') or item.get('memory', '')
                metadata = item.get('metadata') or {}
                metadata = dict(metadata) if isinstance(metadata, dict) else {}
                chunk = {
                    'text': str(text),
                    'metadata': metadata,
                    'score': float(item.get('score', 0.0) or 0.0),
                }
                for key in ('source', 'filename'):
                    value = item.get(key)
                    if value:
                        metadata.setdefault(key, value)
                        if metadata[key] is None:
                            # Top-level provenance still works for path matching.
                            chunk.setdefault('_path_fallbacks', {})[key] = value
                normalized.append(chunk)
        
        return normalized
    
    def _apply_filters(
        self,
        chunks: List[Dict[str, Any]],
        include_glob: Optional[List[str]] = None,
        exclude_glob: Optional[List[str]] = None,
        path_filter: Optional[str] = None,
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Apply filters to chunks."""
        import fnmatch
        import re
        
        filtered = []
        
        for chunk in chunks:
            metadata = chunk.get('metadata', {})
            fallbacks = chunk.get('_path_fallbacks', {})
            filename = metadata.get('filename') or fallbacks.get('filename') or ''
            filepath = metadata.get('filepath') or metadata.get('source') or fallbacks.get('source') or ''
            
            # Check include patterns
            if include_glob:
                matched = False
                for pattern in include_glob:
                    if fnmatch.fnmatch(filename, pattern) or fnmatch.fnmatch(filepath, pattern):
                        matched = True
                        break
                if not matched:
                    continue
            
            # Check exclude patterns
            if exclude_glob:
                excluded = False
                for pattern in exclude_glob:
                    if fnmatch.fnmatch(filename, pattern) or fnmatch.fnmatch(filepath, pattern):
                        excluded = True
                        break
                if excluded:
                    continue
            
            # Check path filter regex
            if path_filter and not re.search(path_filter, filepath):
                continue
            
            # Check metadata filters
            if metadata_filters:
                match = True
                for key, value in metadata_filters.items():
                    if metadata.get(key) != value:
                        match = False
                        break
                if not match:
                    continue
            
            filtered.append(chunk)
        
        return filtered


# What stands between two words: spaces, brackets, quotes and sentence marks, but
# not the marks inside "$1,200.50", "10:30", "node.js" or "co-pay", nor those of
# "C++" and "C#".
_WORD_BREAK_RE = re.compile(
    r"""[\s!?;"“”„«»()\[\]{}<>|*`…—–¿¡。、，！？；：「」『』（）؟،؛।]+"""
    r"""|[.'’]+(?!\w)|(?<!\w)['‘]|(?<!\d)[,:/]|[,:/](?!\d)"""
)


def _words(text: str) -> Set[str]:
    """The lowercase words of ``text`` without the punctuation around them."""
    return {word for word in _WORD_BREAK_RE.split(text.lower()) if word}


class SimpleReranker:
    """
    Simple reranker using keyword matching.
    
    For production, use cross-encoder models like:
    - sentence-transformers/ms-marco-MiniLM-L-6-v2
    - Cohere Rerank API
    """
    
    name = "simple"
    
    def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Rerank results by keyword overlap with query."""
        from ..storage.sqlite import _SEARCH_STOP_WORDS

        # "What is the ...?" is in most passages; count the words asked about.
        query_words = _words(query)
        query_words = query_words - _SEARCH_STOP_WORDS or query_words
        
        scored = []
        for result in results:
            # Knowledge adapters may return SearchResultItem objects
            if not isinstance(result, dict) and hasattr(result, 'to_dict'):
                result = result.to_dict()
            text_words = _words(result.get('text') or result.get('memory') or '')
            
            # Calculate overlap score
            overlap = len(query_words & text_words)
            original_score = result.get('score', 0.0)
            
            # Combined score
            combined_score = original_score + (overlap * 0.1)
            
            scored.append({
                **result,
                'score': combined_score,
                '_rerank_overlap': overlap,
            })
        
        # Sort by combined score
        scored.sort(key=lambda x: x['score'], reverse=True)
        
        if top_k:
            return scored[:top_k]
        return scored
