"""
Rerank Capabilities Module

Provides document reranking functionality via LiteLLM.
"""

from dataclasses import dataclass, field
from typing import Optional, Union, List, Any, Dict

from ._callable_module import make_callable
from ._request import call_kwargs


@dataclass
class RerankResult:
    """Result from document reranking."""
    results: List[Dict[str, Any]]
    model: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _to_result(
    response: Any, return_documents: bool, model: str, metadata: Optional[Dict[str, Any]]
) -> RerankResult:
    def value(item, name, default=None):
        # LiteLLM gives each result as a dict
        return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)
    
    results = []
    for item in getattr(response, 'results', None) or []:
        result_dict = {
            'index': value(item, 'index', 0),
            'relevance_score': value(item, 'relevance_score', 0.0),
        }
        document = value(item, 'document')
        if return_documents and document is not None:
            result_dict['document'] = document
        results.append(result_dict)
    
    return RerankResult(
        results=results,
        model=model,
        metadata=metadata or {},
    )


def rerank(
    query: str,
    documents: List[Union[str, Dict[str, Any]]],
    model: str = "cohere/rerank-english-v3.0",
    top_n: Optional[int] = None,
    rank_fields: Optional[List[str]] = None,
    return_documents: bool = True,
    max_chunks_per_doc: Optional[int] = None,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> RerankResult:
    """
    Rerank documents based on relevance to a query.
    
    Args:
        query: The query to rank documents against
        documents: List of documents (strings or dicts with text field)
        model: Model name (e.g., "cohere/rerank-english-v3.0")
        top_n: Number of top results to return
        rank_fields: Fields to use for ranking (for dict documents)
        return_documents: Whether to return document content
        max_chunks_per_doc: Maximum chunks per document
        timeout: Request timeout in seconds
        api_key: Optional API key override
        api_base: Optional API base URL override
        metadata: Optional metadata for tracing
        
    Returns:
        RerankResult with ranked documents
        
    Example:
        >>> result = rerank("What is AI?", ["AI is...", "Machine learning..."])
        >>> for r in result.results:
        ...     print(r['index'], r['relevance_score'])
    """
    import litellm

    response = litellm.rerank(**call_kwargs(
        {
            'model': model,
            'query': query,
            'documents': documents,
            'return_documents': return_documents,
            'timeout': timeout,
        },
        {
            'top_n': top_n,
            'rank_fields': rank_fields,
            'max_chunks_per_doc': max_chunks_per_doc,
            'api_key': api_key,
            'api_base': api_base,
        },
        kwargs, metadata,
    ))
    return _to_result(response, return_documents, model, metadata)


async def arerank(
    query: str,
    documents: List[Union[str, Dict[str, Any]]],
    model: str = "cohere/rerank-english-v3.0",
    top_n: Optional[int] = None,
    rank_fields: Optional[List[str]] = None,
    return_documents: bool = True,
    max_chunks_per_doc: Optional[int] = None,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> RerankResult:
    """
    Async: Rerank documents based on relevance to a query.
    
    See rerank() for full documentation.
    """
    import litellm

    response = await litellm.arerank(**call_kwargs(
        {
            'model': model,
            'query': query,
            'documents': documents,
            'return_documents': return_documents,
            'timeout': timeout,
        },
        {
            'top_n': top_n,
            'rank_fields': rank_fields,
            'max_chunks_per_doc': max_chunks_per_doc,
            'api_key': api_key,
            'api_base': api_base,
        },
        kwargs, metadata,
    ))
    return _to_result(response, return_documents, model, metadata)


make_callable(__name__, rerank)
