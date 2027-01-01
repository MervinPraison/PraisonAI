"""
Context Aggregator for PraisonAI Agents.

Aggregates context from multiple memory sources concurrently.
Inspired by CrewAI's ContextualMemory pattern.
"""

import asyncio
import inspect
from praisonaiagents._logging import get_logger
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple, Union

logger = get_logger(__name__)

@dataclass
class AggregatedContext:
    """Result of context aggregation."""
    context: str = ""
    sources_used: List[str] = field(default_factory=list)
    tokens_used: int = 0
    fetch_times: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "context": self.context[:500] + "..." if len(self.context) > 500 else self.context,
            "sources_used": self.sources_used,
            "tokens_used": self.tokens_used,
            "fetch_times": self.fetch_times,
        }

class ContextAggregator:
    """
    Aggregates context from multiple memory sources concurrently.
    
    Implements the CrewAI ContextualMemory pattern for PraisonAI.
    Fetches from memory, knowledge, and RAG in parallel and merges results.
    
    Example:
        aggregator = ContextAggregator()
        
        # Register sources
        aggregator.register_source("memory", memory.search)
        aggregator.register_source("knowledge", knowledge.search)
        aggregator.register_source("rag", rag.retrieve)
        
        # Aggregate context
        result = await aggregator.aggregate("user query", max_tokens=4000)
        print(result.context)
    """
    
    def __init__(
        self,
        max_tokens: int = 4000,
        separator: str = "\n\n---\n\n",
        include_source_labels: bool = True,
    ):
        """
        Initialize context aggregator.
        
        Args:
            max_tokens: Maximum tokens for aggregated context
            separator: Separator between source contexts
            include_source_labels: Whether to label each source section
        """
        self.max_tokens = max_tokens
        self.separator = separator
        self.include_source_labels = include_source_labels
        
        # Registered context sources: name -> (fetch_fn, priority)
        self._sources: Dict[str, Tuple[Callable, int]] = {}
    
    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count via the canonical heuristic."""
        from .tokens import estimate_tokens_heuristic
        return estimate_tokens_heuristic(text)

    def _truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Return the longest prefix of ``text`` whose estimated tokens fit ``max_tokens``.

        Uses the canonical estimator so dense non-ASCII scripts (e.g. CJK) are
        truncated correctly rather than assuming a flat 4-chars-per-token ratio.
        """
        if max_tokens <= 0 or not text:
            return ""
        if self._estimate_tokens(text) <= max_tokens:
            return text
        # Binary search for the longest prefix within budget.
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._estimate_tokens(text[:mid]) <= max_tokens:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo]
    
    def register_source(
        self,
        name: str,
        fetch_fn: Callable[[str], Union[str, List[Dict[str, Any]], Awaitable[Any]]],
        priority: int = 50,
    ) -> None:
        """
        Register a context source.
        
        Args:
            name: Source name (e.g., "memory", "knowledge", "rag")
            fetch_fn: Function that takes query and returns context
            priority: Priority (lower = first, 0-100)
        """
        self._sources[name] = (fetch_fn, priority)
    
    def unregister_source(self, name: str) -> None:
        """Remove a registered source."""
        self._sources.pop(name, None)
    
    @property
    def sources(self) -> List[str]:
        """Get list of registered source names."""
        return list(self._sources.keys())
    
    async def _fetch_source(
        self,
        name: str,
        query: str,
    ) -> Tuple[str, Optional[str], float]:
        """
        Fetch context from a single source.
        
        Returns: (context_str, source_name, fetch_time)
        """
        import time
        
        fetch_fn, _ = self._sources.get(name, (None, 0))
        if not fetch_fn:
            return "", None, 0.0
        
        start = time.time()
        try:
            # Keep request context in worker threads. Async callable objects
            # and sync wrappers can return awaitables too.
            if asyncio.iscoroutinefunction(fetch_fn) or inspect.iscoroutinefunction(
                getattr(fetch_fn, "__call__", None)
            ):
                result = fetch_fn(query)
            else:
                result = await asyncio.to_thread(fetch_fn, query)
            if inspect.isawaitable(result):
                result = await result
            
            # Read the prompt-ready ContextPack text or SearchResult hits.
            # Stringifying either wrapper would also inject query and metadata.
            packed = getattr(result, "context", None)
            hits = result.get("results") if isinstance(result, dict) else getattr(result, "results", None)
            if isinstance(packed, str):
                result = packed
            elif isinstance(hits, list):
                result = hits

            if isinstance(result, str):
                context = result
            elif isinstance(result, list):
                # Handle list of results (e.g., from memory search)
                parts = []
                for item in result:
                    if isinstance(item, dict):
                        text = item.get("text") or item.get("memory") or item.get("content", "")
                        # FileMemory.search_short_term nests the record under "item".
                        if not text and isinstance(item.get("item"), dict):
                            text = item["item"].get("content")
                        if text:
                            parts.append(str(text))
                    elif isinstance(item, str):
                        parts.append(item)
                    else:
                        text = getattr(item, "text", None)
                        if isinstance(text, str) and text:
                            parts.append(text)
                context = "\n".join(parts)
            else:
                context = str(result) if result else ""
            
            elapsed = time.time() - start
            return context, name, elapsed
            
        except Exception as e:
            logger.warning(f"Failed to fetch from {name}: {e}")
            return "", None, time.time() - start
    
    async def aggregate(
        self,
        query: str,
        sources: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
    ) -> AggregatedContext:
        """
        Aggregate context from multiple sources concurrently.
        
        Args:
            query: Search query
            sources: Specific sources to use (default: all registered)
            max_tokens: Override max tokens
            
        Returns:
            AggregatedContext with merged results
        """
        max_tokens = max_tokens or self.max_tokens
        sources_to_use = sources or list(self._sources.keys())
        
        if not sources_to_use:
            return AggregatedContext()
        
        # Filter to registered sources only
        sources_to_use = [s for s in sources_to_use if s in self._sources]
        
        if not sources_to_use:
            return AggregatedContext()
        
        # Fetch from all sources concurrently
        tasks = [
            self._fetch_source(name, query)
            for name in sources_to_use
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        contexts: List[Tuple[str, str, float, int]] = []  # (context, name, time, priority)
        fetch_times: Dict[str, float] = {}
        
        for result in results:
            if isinstance(result, Exception):
                logger.warning(f"Source fetch failed: {result}")
                continue
            
            context, name, elapsed = result
            if context and name:
                _, priority = self._sources.get(name, (None, 50))
                contexts.append((context, name, elapsed, priority))
                fetch_times[name] = elapsed
        
        # Sort by priority (lower = first)
        contexts.sort(key=lambda x: x[3])
        
        # Counts add across labels, separators and content. Round only the
        # total, just as the canonical estimator does for the final string.
        from .tokens import _count_ascii, _estimate_tokens_from_char_counts

        merged_parts = []
        sources_used = []
        total_length = 0
        total_ascii = 0

        for context, name, _, _ in contexts:
            prefix = self.separator if merged_parts else ""
            if self.include_source_labels:
                prefix += f"**{name}**:\n"
            part = prefix + context
            part_length = len(part)
            part_ascii = _count_ascii(part)

            if _estimate_tokens_from_char_counts(
                total_length + part_length, total_ascii + part_ascii
            ) <= max_tokens:
                merged_parts.append(part)
                sources_used.append(name)
                total_length += part_length
                total_ascii += part_ascii
                continue

            # Try a partial prefix of this source and preserve priority order.
            current_tokens = _estimate_tokens_from_char_counts(total_length, total_ascii)
            separator_tokens = self._estimate_tokens(self.separator) if merged_parts else 0
            if max_tokens - current_tokens - separator_tokens > 100:
                ellipsis = "..."
                fixed_length = total_length + len(prefix) + len(ellipsis)
                fixed_ascii = total_ascii + _count_ascii(prefix) + len(ellipsis)
                lo, hi = 0, len(context)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if _estimate_tokens_from_char_counts(
                        fixed_length + mid, fixed_ascii + _count_ascii(context[:mid])
                    ) <= max_tokens:
                        lo = mid
                    else:
                        hi = mid - 1
                kept = context[:lo]
                final_length = fixed_length + len(kept)
                final_ascii = fixed_ascii + _count_ascii(kept)
                if _estimate_tokens_from_char_counts(final_length, final_ascii) <= max_tokens:
                    merged_parts.append(prefix + kept + ellipsis)
                    sources_used.append(name)
                    total_length = final_length
                    total_ascii = final_ascii
            break

        return AggregatedContext(
            context="".join(merged_parts),
            sources_used=sources_used,
            tokens_used=_estimate_tokens_from_char_counts(total_length, total_ascii),
            fetch_times=fetch_times,
        )

    def aggregate_sync(
        self,
        query: str,
        sources: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
    ) -> AggregatedContext:
        """
        Synchronous version of aggregate.
        
        Args:
            query: Search query
            sources: Specific sources to use
            max_tokens: Override max tokens
            
        Returns:
            AggregatedContext with merged results
        """
        # Shared bridge: copies contextvars and surfaces errors unchanged,
        # whether or not an event loop is already running on this thread.
        from ..utils.async_bridge import run_coroutine_from_any_context

        return run_coroutine_from_any_context(
            self.aggregate(query, sources, max_tokens), timeout=None
        )

def create_aggregator_from_config(
    memory = None,
    knowledge = None,
    rag = None,
    max_tokens: int = 4000,
) -> ContextAggregator:
    """
    Create a ContextAggregator with standard sources.
    
    Args:
        memory: Memory instance with search() method
        knowledge: Knowledge instance with search() method
        rag: RAG instance with retrieve() method
        max_tokens: Maximum tokens for aggregated context
        
    Returns:
        Configured ContextAggregator
    """
    aggregator = ContextAggregator(max_tokens=max_tokens)
    
    if memory and hasattr(memory, 'search_short_term'):
        aggregator.register_source("memory", memory.search_short_term, priority=10)
    
    if knowledge and hasattr(knowledge, 'search'):
        aggregator.register_source("knowledge", knowledge.search, priority=20)
    
    if rag and hasattr(rag, 'retrieve'):
        aggregator.register_source("rag", rag.retrieve, priority=30)
    
    return aggregator
