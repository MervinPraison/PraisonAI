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
# nor those of "C++" and "C#". A slash before a digit joins a version or a
# fraction to what precedes it; other slashes ("and/or") separate words.
_WORD_BREAK_RE = re.compile(
    r"""[\s!?;"“”„«»()\[\]{}<>|*`…—–¿¡。、，！？；：「」『』（）؟،؛।]+"""
    r"""|[.'’]+(?!\w)|(?<!\w)['‘]|(?<!\d)[,:]|[,:](?!\d)|/(?!\d)"""
)


def _words(text: str) -> Set[str]:
    """The lowercase words of ``text`` without the punctuation around them.

    Shared with the RAG SimpleReranker so both count the same words.
    """
    # "WHO's guidelines" is a possessive, not "who is": mark an acronym's
    # possessive with a modifier apostrophe so it is not read as a
    # contraction of the common word it happens to spell. Only an acronym
    # that spells a common word needs the mark; any other possessive
    # ("NASA's", "NASA'S", "nasa's") is the same word however it is
    # capitalised, so it stays on the normal lowercase path.
    from ..storage.sqlite import _SEARCH_STOP_WORDS

    def _possessive(match: "re.Match[str]") -> str:
        base = match.group(1)
        if base.lower() in _SEARCH_STOP_WORDS:
            return base + "ʼs"
        return base + "'s"

    text = re.sub(r"\b([A-Z]{2,})['’][sS]\b", _possessive, text)
    # A curly apostrophe is the same word as a straight one.
    text = text.replace("’", "'")
    return {word for word in _WORD_BREAK_RE.split(text.lower()) if word}


def _document_terms(text: str) -> Set[str]:
    """The words of a document, plus the name before a version.

    "Runs on Python/3.11" is about Python, so a search for "Python"
    must find it; but the prefix is added on the document side only,
    so a search for "HTTP/2" still does not match "HTTP/3".
    """
    terms = _words(text)
    return terms | {
        prefix
        for term in terms
        if re.search(r"/\d", term)
        and (prefix := term.split("/", 1)[0])
    }


# "what's" asks no more than "what": a contraction of a common word is common.
_CONTRACTIONS = ("'s", "'re", "'m", "'ve", "'ll", "'d")


def _without_common_words(terms: Set[str]) -> Set[str]:
    """``terms`` without the common words among them."""
    from ..storage.sqlite import _SEARCH_STOP_WORDS

    def common(term: str) -> bool:
        term = term.replace("’", "'")
        if term in _SEARCH_STOP_WORDS:
            return True
        return any(
            term.endswith(suffix) and term[: -len(suffix)] in _SEARCH_STOP_WORDS
            for suffix in _CONTRACTIONS
        )

    return {term for term in terms if not common(term)}


def _query_terms(query: str) -> Set[str]:
    """The words a query asks about, without the common words around them.

    Falls back to every word when the query is only common words, so such a
    question still matches them. Shared with the RAG SimpleReranker.
    """
    terms = _words(query)
    return _without_common_words(terms) or terms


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
        # "What is the ...?" is in most passages; count the words asked about,
        # whatever punctuation stands next to them ("deductible?" must match
        # "Deductible:"). Common words are left out of the document too, or
        # they only enlarge the union and dilute every score. A query of only
        # common words still matches them, so then nothing is left out.
        asked_about = _without_common_words(_words(query))
        query_terms = asked_about or _words(query)

        results = []
        for i, doc in enumerate(documents):
            doc_terms = _document_terms(doc)
            if asked_about:
                doc_terms = _without_common_words(doc_terms)
            
            # Calculate Jaccard similarity
            if not query_terms or not doc_terms:
                score = 0.0
            else:
                intersection = len(query_terms & doc_terms)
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
