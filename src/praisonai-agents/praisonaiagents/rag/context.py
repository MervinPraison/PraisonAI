"""
Context Building Utilities for RAG.

Provides token-aware context assembly with deduplication.
No heavy imports - only stdlib.
"""

import hashlib
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Union

from .budget import _truncate_to_tokens, estimate_tokens as _budget_estimate_tokens

if TYPE_CHECKING:
    from ..knowledge.models import SearchResultItem


ResultItem = Union[Dict[str, Any], "SearchResultItem"]


def _estimate_tokens(text: str) -> int:
    """
    Estimate token count for text.

    Delegates to the canonical rag heuristic in ``budget.estimate_tokens``.
    Preserves this module's historical behaviour of returning 1 for empty
    text (the budget estimator returns 0 for empty input).
    """
    if not text:
        return 1
    return _budget_estimate_tokens(text)


def _extract_value(item: ResultItem, key: str, default: Any = None) -> Any:
    """
    Extract value from either dict or object (e.g., SearchResultItem).
    
    Args:
        item: Dictionary or object with attributes
        key: Key/attribute name to extract
        default: Default value if key not found
        
    Returns:
        Extracted value or default
    """
    # A present-but-None value counts as absent. SearchResultItem declares
    # `source` (and friends) with a None default, so getattr(item, key,
    # default) always found the attribute and never returned the caller's
    # default -- callers asking for "unknown.pdf" got None instead.
    if isinstance(item, dict):
        value = item.get(key)
    else:
        value = getattr(item, key, None)
    return default if value is None else value


def _extract_metadata_value(
    item: ResultItem,
    metadata: Dict[str, Any],
    key: str,
    default: Any = "",
) -> Any:
    """
    Extract metadata value with fallback to top-level item attribute.
    """
    value = metadata.get(key)
    if value is None:
        # getattr's default only fires when the ATTRIBUTE IS ABSENT. Result
        # models declare these fields with a None default (SearchResultItem
        # has `source = None`), so the attribute exists and None came back --
        # defeating the fallback and handing callers None where they asked for
        # "". Treat a None value as absent, which is what "with fallback to
        # default" means.
        value = _extract_value(item, key, None)
    return default if value is None else value


def _chunk_hash(text: str, source: Optional[str] = None) -> str:
    """
    Generate stable hash for chunk deduplication.
    
    Args:
        text: Chunk text content
        source: Optional source identifier
        
    Returns:
        Hash string for deduplication
    """
    content = f"{source or ''}:{text}"
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def deduplicate_chunks(
    results: List[ResultItem],
    similarity_threshold: float = 0.9,
) -> List[ResultItem]:
    """
    Deduplicate chunks by content hash.
    
    Handles both dict format and SearchResultItem objects.
    
    Args:
        results: List of search results (dicts or SearchResultItem objects)
        similarity_threshold: Not used currently (hash-based dedup)
        
    Returns:
        Deduplicated list of results
    """
    seen_hashes: Set[str] = set()
    unique_results: List[ResultItem] = []
    
    for result in results:
        # Skip None results
        if result is None:
            continue
        
        # Handle different result formats (dict or SearchResultItem)
        text = _extract_value(result, "text") or _extract_value(result, "memory", "")
        
        # CRITICAL: Handle metadata=None from mem0 - ensure always dict
        metadata = _extract_value(result, "metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {}
        
        source = _extract_metadata_value(result, metadata, "source", "")
        
        chunk_id = _chunk_hash(text, source)
        
        if chunk_id not in seen_hashes:
            seen_hashes.add(chunk_id)
            unique_results.append(result)
    
    return unique_results


def truncate_context(
    text: str,
    max_tokens: int,
    suffix: str = "\n\n[Context truncated...]",
) -> str:
    """
    Truncate context to fit within token budget.
    
    Args:
        text: Context text to truncate
        max_tokens: Maximum tokens allowed
        suffix: Suffix to add when truncated
        
    Returns:
        Truncated text
    """
    estimated_tokens = _estimate_tokens(text)

    if estimated_tokens <= max_tokens:
        return text
    if max_tokens <= 0:
        return ""

    # Only include the marker when the budget can hold it alongside some text.
    suffix_tokens = _estimate_tokens(suffix) if suffix else 0
    marker = suffix if suffix and suffix_tokens < max_tokens else ""
    target_tokens = max_tokens - (_estimate_tokens(marker) if marker else 0)
    truncated = _truncate_to_tokens(text, target_tokens, _estimate_tokens)

    # Truncate at word boundary
    last_space = truncated.rfind(" ")
    if last_space > len(truncated) * 0.8:
        truncated = truncated[:last_space]

    result = truncated + marker
    while result and _estimate_tokens(result) > max_tokens:
        truncated = truncated[:-1]
        result = truncated + marker
    return result


def search_knowledge(
    knowledge: Any,
    query: str,
    *,
    top_k: int,
    min_score: float = 0.0,
    **scope: Any,
) -> List[ResultItem]:
    """
    Search ``knowledge`` within the caller's scope and limits.

    The one place that turns a retrieval request into a store search, so every
    path applies the same scope (user_id, agent_id, run_id), filters and limits.

    Args:
        knowledge: Knowledge instance to search
        query: Search query
        top_k: Maximum number of results, sent to the store as ``limit``
        min_score: Drop results scored below this (0 keeps everything)
        **scope: Scope ids, filters and backend options; None values are not sent

    Returns:
        List of search results (dicts or SearchResultItem objects)
    """
    options = {"limit": top_k, **{k: v for k, v in scope.items() if v is not None}}
    while True:
        try:
            results = knowledge.search(query=query, **options)
            break
        except TypeError as e:
            # A custom store may lack these; the scope ids are never dropped here.
            extra = [k for k in ("limit", "rerank") if k in options and f"unexpected keyword argument '{k}'" in str(e)]
            if not extra:
                raise
            del options[extra[0]]
    if isinstance(results, dict):
        results = results.get("results")
    elif isinstance(getattr(results, "results", None), list):
        results = results.results
    if not results:
        return []
    if not isinstance(results, (list, tuple)):
        results = [{"text": str(results), "metadata": {}}]
    if min_score > 0:
        results = [r for r in results if (_extract_value(r, "score") or 0) >= min_score]
    return list(results[:top_k])


def build_context(
    results: List[ResultItem],
    max_tokens: int = 4000,
    deduplicate: bool = True,
    separator: str = "\n\n---\n\n",
    include_source: bool = True,
) -> Tuple[str, List[ResultItem]]:
    """
    Build context string from retrieval results.
    
    Handles both dict format and SearchResultItem objects.
    
    Args:
        results: List of search results (dicts or SearchResultItem objects)
        max_tokens: Maximum tokens for context
        deduplicate: Whether to deduplicate chunks
        separator: Separator between chunks
        include_source: Whether to include source info
        
    Returns:
        Tuple of (context_string, used_results)
    """
    if not results:
        return "", []
    
    # Deduplicate if requested
    if deduplicate:
        results = deduplicate_chunks(results)
    
    context_parts: List[str] = []
    used_results: List[ResultItem] = []
    current_tokens = 0
    separator_tokens = _estimate_tokens(separator)
    
    for i, result in enumerate(results):
        # Skip None results
        if result is None:
            continue
        
        # Handle different result formats (dict or SearchResultItem)
        text = _extract_value(result, "text") or _extract_value(result, "memory", "")
        if not text:
            continue
        
        # Build chunk text with optional source
        if include_source:
            # CRITICAL: Handle metadata=None from mem0 - ensure always dict
            metadata = _extract_value(result, "metadata") or {}
            if not isinstance(metadata, dict):
                metadata = {}
            
            source = _extract_metadata_value(result, metadata, "source", "")
            filename = _extract_metadata_value(result, metadata, "filename", "")
            source_label = filename or source or f"Source {i + 1}"
            chunk_text = f"[{source_label}]\n{text}"
        else:
            chunk_text = text
        
        chunk_tokens = _estimate_tokens(chunk_text)
        
        # Check if we can fit this chunk
        if current_tokens + chunk_tokens + separator_tokens > max_tokens:
            # Try to fit partial chunk
            remaining_tokens = max_tokens - current_tokens - separator_tokens
            if remaining_tokens > 100:  # Only include if meaningful
                truncated = truncate_context(chunk_text, remaining_tokens, "...")
                context_parts.append(truncated)
                used_results.append(result)
            break
        
        context_parts.append(chunk_text)
        used_results.append(result)
        current_tokens += chunk_tokens + separator_tokens
    
    context = separator.join(context_parts)
    return context, used_results


class DefaultContextBuilder:
    """
    Default implementation of ContextBuilderProtocol.
    
    Provides token-aware context assembly with deduplication.
    """
    
    def __init__(
        self,
        separator: str = "\n\n---\n\n",
        include_source: bool = True,
    ):
        self.separator = separator
        self.include_source = include_source
    
    def build(
        self,
        results: List[ResultItem],
        max_tokens: int = 4000,
        deduplicate: bool = True,
    ) -> str:
        """Build context string from results.
        
        Handles both dict format and SearchResultItem objects.
        """
        context, _ = build_context(
            results=results,
            max_tokens=max_tokens,
            deduplicate=deduplicate,
            separator=self.separator,
            include_source=self.include_source,
        )
        return context
