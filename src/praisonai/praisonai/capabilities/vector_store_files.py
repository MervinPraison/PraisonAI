"""
Vector Store Files Capabilities Module

Provides vector store file management functionality via LiteLLM.
"""

from dataclasses import dataclass, field
from typing import Optional, Any, Dict, List

from ._request import call_kwargs, list_items
from ._response import as_object


@dataclass
class VectorStoreFileResult:
    """Result from vector store file operations."""
    id: str
    object: str = "vector_store.file"
    vector_store_id: Optional[str] = None
    status: Optional[str] = None
    created_at: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _to_result(
    response: Any, vector_store_id: str, metadata: Optional[Dict[str, Any]] = None
) -> VectorStoreFileResult:
    response = as_object(response)
    return VectorStoreFileResult(
        id=getattr(response, 'id', ''),
        object=getattr(response, 'object', 'vector_store.file'),
        vector_store_id=getattr(response, 'vector_store_id', vector_store_id),
        status=getattr(response, 'status', None),
        created_at=getattr(response, 'created_at', None),
        metadata=metadata or {},
    )


def vector_store_file_create(
    vector_store_id: str,
    file_id: str,
    chunking_strategy: Optional[Dict[str, Any]] = None,
    custom_llm_provider: str = "openai",
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> VectorStoreFileResult:
    """
    Add a file to a vector store.
    
    Args:
        vector_store_id: ID of the vector store
        file_id: ID of the file to add
        chunking_strategy: Chunking configuration
        custom_llm_provider: Provider ("openai")
        timeout: Request timeout in seconds
        api_key: Optional API key override
        api_base: Optional API base URL override
        metadata: Optional metadata for tracing
        
    Returns:
        VectorStoreFileResult with file info
        
    Example:
        >>> result = vector_store_file_create("vs-abc123", "file-xyz789")
        >>> print(result.id)
    """
    import litellm

    response = litellm.vector_store_file_create(**call_kwargs(
        {
            'vector_store_id': vector_store_id,
            'file_id': file_id,
            'custom_llm_provider': custom_llm_provider,
            'timeout': timeout,
        },
        {'chunking_strategy': chunking_strategy, 'api_key': api_key, 'api_base': api_base},
        kwargs,
    ))
    return _to_result(response, vector_store_id, metadata)


async def avector_store_file_create(
    vector_store_id: str,
    file_id: str,
    chunking_strategy: Optional[Dict[str, Any]] = None,
    custom_llm_provider: str = "openai",
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> VectorStoreFileResult:
    """
    Async: Add a file to a vector store.
    
    See vector_store_file_create() for full documentation.
    """
    import litellm

    response = await litellm.avector_store_file_create(**call_kwargs(
        {
            'vector_store_id': vector_store_id,
            'file_id': file_id,
            'custom_llm_provider': custom_llm_provider,
            'timeout': timeout,
        },
        {'chunking_strategy': chunking_strategy, 'api_key': api_key, 'api_base': api_base},
        kwargs,
    ))
    return _to_result(response, vector_store_id, metadata)


def vector_store_file_list(
    vector_store_id: str,
    custom_llm_provider: str = "openai",
    limit: int = 20,
    after: Optional[str] = None,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    **kwargs
) -> List[VectorStoreFileResult]:
    """
    List files in a vector store.
    
    Args:
        vector_store_id: ID of the vector store
        custom_llm_provider: Provider
        limit: Maximum number of files to return
        after: Cursor for pagination
        api_key: Optional API key override
        api_base: Optional API base URL override
        
    Returns:
        List of VectorStoreFileResult objects
    """
    import litellm

    response = litellm.vector_store_file_list(**call_kwargs(
        {
            'vector_store_id': vector_store_id,
            'custom_llm_provider': custom_llm_provider,
            'limit': limit,
        },
        {'after': after, 'api_key': api_key, 'api_base': api_base},
        kwargs,
    ))
    return [_to_result(item, vector_store_id) for item in list_items(as_object(response))]


async def avector_store_file_list(
    vector_store_id: str,
    custom_llm_provider: str = "openai",
    limit: int = 20,
    after: Optional[str] = None,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    **kwargs
) -> List[VectorStoreFileResult]:
    """
    Async: List files in a vector store.
    
    See vector_store_file_list() for full documentation.
    """
    import litellm

    response = await litellm.avector_store_file_list(**call_kwargs(
        {
            'vector_store_id': vector_store_id,
            'custom_llm_provider': custom_llm_provider,
            'limit': limit,
        },
        {'after': after, 'api_key': api_key, 'api_base': api_base},
        kwargs,
    ))
    return [_to_result(item, vector_store_id) for item in list_items(as_object(response))]


def vector_store_file_delete(
    vector_store_id: str,
    file_id: str,
    custom_llm_provider: str = "openai",
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    **kwargs
) -> bool:
    """
    Delete a file from a vector store.
    
    Args:
        vector_store_id: ID of the vector store
        file_id: ID of the file to delete
        custom_llm_provider: Provider
        api_key: Optional API key override
        api_base: Optional API base URL override
        
    Returns:
        True if deleted successfully
    """
    import litellm

    response = litellm.vector_store_file_delete(**call_kwargs(
        {
            'vector_store_id': vector_store_id,
            'file_id': file_id,
            'custom_llm_provider': custom_llm_provider,
        },
        {'api_key': api_key, 'api_base': api_base},
        kwargs,
    ))
    return getattr(as_object(response), 'deleted', False)


async def avector_store_file_delete(
    vector_store_id: str,
    file_id: str,
    custom_llm_provider: str = "openai",
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    **kwargs
) -> bool:
    """
    Async: Delete a file from a vector store.
    
    See vector_store_file_delete() for full documentation.
    """
    import litellm

    response = await litellm.avector_store_file_delete(**call_kwargs(
        {
            'vector_store_id': vector_store_id,
            'file_id': file_id,
            'custom_llm_provider': custom_llm_provider,
        },
        {'api_key': api_key, 'api_base': api_base},
        kwargs,
    ))
    return getattr(as_object(response), 'deleted', False)
