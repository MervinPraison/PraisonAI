"""
RAG (Retrieval-Augmented Generation) Capabilities Module

Provides RAG functionality for document retrieval and generation.
"""

from dataclasses import dataclass, field
from typing import Optional, Any, Dict, List, Tuple

from ._openai_params import prepare_chat_options
from ._request import token_usage


@dataclass
class RAGResult:
    """Result from RAG operations."""
    answer: str
    sources: Optional[List[Dict[str, Any]]] = None
    model: Optional[str] = None
    usage: Optional[Dict[str, int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _build_prompt(
    query: str, search_result: Any, documents: Optional[List[str]], max_results: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """The chat messages with the context found, and the sources of that context."""
    sources = []
    context = ""
    
    if search_result is not None:
        for r in search_result.results:
            if 'content' in r:
                for c in r['content']:
                    text = c.get('text', '')
                    context += f"\n{text}"
                    sources.append({
                        'score': r.get('score', 0),
                        'text': text[:200],
                    })
    
    # If documents provided, use them as context
    if documents:
        for i, doc in enumerate(documents[:max_results]):
            context += f"\n{doc}"
            sources.append({
                'index': i,
                'text': doc[:200],
            })
    
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Answer the question based on the provided context. If the context doesn't contain relevant information, say so."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
    ]
    return messages, sources


def _to_result(
    response: Any, sources: List[Dict[str, Any]], model: str, metadata: Optional[Dict[str, Any]]
) -> RAGResult:
    answer = response.choices[0].message.content if response.choices and response.choices[0].message is not None else ""
    return RAGResult(
        answer=answer,
        sources=sources if sources else None,
        model=model,
        usage=token_usage(response),
        metadata=metadata or {},
    )


def rag_query(
    query: str,
    documents: Optional[List[str]] = None,
    vector_store_id: Optional[str] = None,
    model: str = "gpt-6-luna",
    max_results: int = 5,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> RAGResult:
    """
    Perform a RAG query.
    
    Args:
        query: Query string
        documents: Optional list of documents to search
        vector_store_id: Optional vector store ID to search
        model: Model to use for generation
        max_results: Maximum number of results to retrieve
        timeout: Request timeout in seconds
        api_key: Optional API key override
        api_base: Optional API base URL override
        metadata: Optional metadata for tracing
        
    Returns:
        RAGResult with answer and sources
        
    Example:
        >>> result = rag_query("What is AI?", documents=["AI is..."])
        >>> print(result.answer)
    """
    import litellm
    
    # If vector store provided, search it. A failed lookup propagates so the
    # caller never receives an answer generated without the requested context.
    search_result = None
    if vector_store_id:
        from .vector_stores import vector_store_search
        search_result = vector_store_search(
            vector_store_id=vector_store_id,
            query=query,
            max_num_results=max_results,
            api_key=api_key,
            api_base=api_base,
        )
    messages, sources = _build_prompt(query, search_result, documents, max_results)
    
    response = litellm.completion(**prepare_chat_options(dict(
        model=model,
        messages=messages,
        timeout=timeout,
        api_key=api_key,
        api_base=api_base,
        **kwargs
    )))
    return _to_result(response, sources, model, metadata)


async def arag_query(
    query: str,
    documents: Optional[List[str]] = None,
    vector_store_id: Optional[str] = None,
    model: str = "gpt-6-luna",
    max_results: int = 5,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> RAGResult:
    """
    Async: Perform a RAG query.
    
    See rag_query() for full documentation.
    """
    import litellm
    
    search_result = None
    if vector_store_id:
        from .vector_stores import avector_store_search
        search_result = await avector_store_search(
            vector_store_id=vector_store_id,
            query=query,
            max_num_results=max_results,
            api_key=api_key,
            api_base=api_base,
        )
    messages, sources = _build_prompt(query, search_result, documents, max_results)
    
    response = await litellm.acompletion(**prepare_chat_options(dict(
        model=model,
        messages=messages,
        timeout=timeout,
        api_key=api_key,
        api_base=api_base,
        **kwargs
    )))
    return _to_result(response, sources, model, metadata)
