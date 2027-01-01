"""
Reranker Protocol for PraisonAI Agents.

This module defines the protocol for rerankers and a registry system.
NO heavy imports - only stdlib and typing.

Implementations are provided by praisonai-tools or wrapper layer.
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Set, runtime_checkable
from praisonaiagents._logging import get_logger
from praisonaiagents.utils._cjk import CJK_RUN_RE, cjk_terms
from ._factory_registry import SingletonFactoryRegistry

logger = get_logger(__name__)

@dataclass
class RerankResult:
    """
    Result from a reranking operation.
    
    Attributes:
        text: The text content
        score: Reranking score (higher is more relevant)
        original_index: Original position before reranking
        metadata: Optional metadata
    """
    text: str
    score: float
    original_index: int
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

@runtime_checkable
class RerankerProtocol(Protocol):
    """
    Protocol for rerankers.
    
    Implementations must provide a rerank method that takes a query
    and a list of documents and returns reranked results.
    """
    
    name: str
    
    def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        **kwargs
    ) -> List[RerankResult]:
        """
        Rerank documents based on relevance to query.
        
        Args:
            query: The search query
            documents: List of document texts to rerank
            top_k: Optional limit on results (None = return all)
            **kwargs: Additional reranker-specific options
            
        Returns:
            List of RerankResult objects sorted by relevance
        """
        ...
    
    async def arerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        **kwargs
    ) -> List[RerankResult]:
        """Async version of rerank."""
        ...

class RerankerRegistry(SingletonFactoryRegistry[RerankerProtocol]):
    """
    Registry for rerankers.
    """
    
    _kind = "reranker"
    _logger = logger
    
    def list_rerankers(self) -> List[str]:
        """List all registered reranker names. Thread-safe."""
        return self._names()

def get_reranker_registry() -> RerankerRegistry:
    """Get the global reranker registry instance."""
    return RerankerRegistry()


# What stands between two words: spaces, brackets, quotes and sentence marks, but
# not the marks inside "$1,200.50", "10:30", "node.js", "co-pay" or "HTTP/2",
# nor those of "C++" and "C#". A slash between a word and a digit joins a version
# or a fraction; other slashes ("and/or", "/2fa", "#/2fa") separate words.
_WORD_BREAK_RE = re.compile(
    r"""[\s!?;"“”„«»()\[\]{}<>|*`…—–¿¡。、，！？；：「」『』（）؟،؛।]+"""
    r"""|[.'’]+(?!\w)|(?<!\w)['‘]|(?<!\d)[,:]|[,:](?!\d)|(?<![\w+#])#*/|/(?!\d)"""
)


def _words(text: str) -> Set[str]:
    """The lowercase words of ``text`` without the punctuation around them.

    Han, kana and Hangul runs become bigrams: Chinese and Japanese use no spaces
    and Korean attaches particles to words.
    """
    words: Set[str] = set()
    text = CJK_RUN_RE.sub(r" \g<0> ", text.lower().replace("’", "'"))
    for word in _WORD_BREAK_RE.split(text):
        if CJK_RUN_RE.match(word):
            words.update(cjk_terms(word))
        elif word:
            words.add(word)
    return words


def _versioned_names(words: Set[str]) -> Set[str]:
    """The name before each version in a passage: "Python/3.11" is about Python.

    Only a passage gets the name, so a search for "HTTP/2" does not match "HTTP/3".
    A fraction such as "1/2" has no name.
    """
    names = {word.split("/", 1)[0] for word in words if "/" in word}
    return {name for name in names if any(char.isalpha() for char in name)}


def _document_words(text: str) -> Set[str]:
    """The words of a passage, with the names before its versions."""
    words = _words(text)
    return words | _versioned_names(words)


def _without_common_words(words: Set[str]) -> Set[str]:
    """``words`` without "what", "is" or "the", and without "what's".

    "can't" stays: it turns the meaning of the question around.
    """
    from ..storage.sqlite import _SEARCH_STOP_WORDS

    return {
        word for word in words
        if word.endswith("n't") or word.partition("'")[0] not in _SEARCH_STOP_WORDS
    }


class SimpleReranker:
    """
    Simple keyword-based reranker for testing and fallback.
    
    Uses term frequency overlap for scoring. No external dependencies.
    """
    
    name: str = "simple"
    
    def __init__(self, **kwargs):
        pass
    
    def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        **kwargs
    ) -> List[RerankResult]:
        """Rerank using simple term overlap."""
        # "What is the ...?" is in most passages; compare the other words, unless
        # the query has no others.
        query_terms = _words(query)
        asked_about = _without_common_words(query_terms)
        query_terms = asked_about or query_terms

        results = []
        for i, doc in enumerate(documents):
            doc_terms = _words(doc)
            if asked_about:
                doc_terms = _without_common_words(doc_terms)

            # Calculate Jaccard similarity
            if not query_terms or not doc_terms:
                score = 0.0
            else:
                # A versioned name can match, but does not make the passage longer.
                intersection = len(query_terms & (doc_terms | _versioned_names(doc_terms)))
                union = len(query_terms | doc_terms)
                score = intersection / union if union > 0 else 0.0
            
            results.append(RerankResult(
                text=doc,
                score=score,
                original_index=i
            ))
        
        # Sort by score descending
        results.sort(key=lambda x: x.score, reverse=True)
        
        if top_k is not None:
            results = results[:top_k]
        
        return results
    
    async def arerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        **kwargs
    ) -> List[RerankResult]:
        """Async version (just calls sync)."""
        return self.rerank(query, documents, top_k, **kwargs)

# Register the simple reranker by default
def _register_default_rerankers():
    """Register default rerankers."""
    registry = get_reranker_registry()
    registry.register("simple", SimpleReranker)

_register_default_rerankers()
