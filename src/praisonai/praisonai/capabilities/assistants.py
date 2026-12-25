"""
Assistants Capabilities Module

Provides OpenAI-style assistants functionality via LiteLLM.

OpenAI shut its Assistants API down on 2026-08-26 and points to the Responses API
instead (see ``responses_create``), so calls to ``custom_llm_provider="openai"``
are refused. The functions stay for other endpoints that still serve the API.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Any, Dict, Literal

from ._request import call_kwargs, list_items


@dataclass
class AssistantResult:
    """Result from assistant operations."""
    id: str
    object: str = "assistant"
    name: Optional[str] = None
    description: Optional[str] = None
    model: Optional[str] = None
    instructions: Optional[str] = None
    tools: Optional[List[Dict[str, Any]]] = None
    created_at: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _to_result(
    response: Any,
    name: Optional[str] = None,
    description: Optional[str] = None,
    model: Optional[str] = None,
    instructions: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    metadata: Optional[Dict[str, str]] = None,
) -> AssistantResult:
    return AssistantResult(
        id=getattr(response, 'id', ''),
        object=getattr(response, 'object', 'assistant'),
        name=getattr(response, 'name', name),
        description=getattr(response, 'description', description),
        model=getattr(response, 'model', model),
        instructions=getattr(response, 'instructions', instructions),
        tools=getattr(response, 'tools', tools),
        created_at=getattr(response, 'created_at', None),
        metadata=metadata or {},
    )


def assistant_create(
    model: str = "gpt-4o-mini",
    name: Optional[str] = None,
    description: Optional[str] = None,
    instructions: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    file_ids: Optional[List[str]] = None,
    custom_llm_provider: Literal["openai", "azure"] = "openai",
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    assistant_metadata: Optional[Dict[str, str]] = None,
    **kwargs
) -> AssistantResult:
    """
    Create an assistant.
    
    Args:
        model: Model (on Azure, deployment name) to use for the assistant
        name: Name of the assistant
        description: Description of the assistant
        instructions: System instructions for the assistant
        tools: List of tools (e.g., [{"type": "code_interpreter"}])
        file_ids: List of file IDs to attach
        custom_llm_provider: Provider ("openai", "azure")
        timeout: Request timeout in seconds
        api_key: Optional API key override
        api_base: Optional API base URL override
        assistant_metadata: Optional metadata for the assistant
        
    Returns:
        AssistantResult with assistant ID
        
    Example:
        >>> result = assistant_create(
        ...     name="Math Tutor",
        ...     instructions="You are a helpful math tutor."
        ... )
        >>> print(result.id)
    """
    import litellm

    response = litellm.create_assistants(**call_kwargs(
        {'model': model, 'custom_llm_provider': custom_llm_provider, 'timeout': timeout},
        {
            'name': name,
            'description': description,
            'instructions': instructions,
            'tools': tools,
            'file_ids': file_ids,
            'api_key': api_key,
            'api_base': api_base,
            'metadata': assistant_metadata,
        },
        kwargs,
    ))
    return _to_result(response, name, description, model, instructions, tools, assistant_metadata)


async def aassistant_create(
    model: str = "gpt-4o-mini",
    name: Optional[str] = None,
    description: Optional[str] = None,
    instructions: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    file_ids: Optional[List[str]] = None,
    custom_llm_provider: Literal["openai", "azure"] = "openai",
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    assistant_metadata: Optional[Dict[str, str]] = None,
    **kwargs
) -> AssistantResult:
    """
    Async: Create an assistant.
    
    See assistant_create() for full documentation.
    """
    import litellm

    response = await litellm.acreate_assistants(**call_kwargs(
        {'model': model, 'custom_llm_provider': custom_llm_provider, 'timeout': timeout},
        {
            'name': name,
            'description': description,
            'instructions': instructions,
            'tools': tools,
            'file_ids': file_ids,
            'api_key': api_key,
            'api_base': api_base,
            'metadata': assistant_metadata,
        },
        kwargs,
    ))
    return _to_result(response, name, description, model, instructions, tools, assistant_metadata)


def assistant_list(
    custom_llm_provider: Literal["openai", "azure"] = "openai",
    limit: int = 20,
    order: str = "desc",
    after: Optional[str] = None,
    before: Optional[str] = None,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    **kwargs
) -> List[AssistantResult]:
    """
    List assistants.
    
    Args:
        custom_llm_provider: Provider
        limit: Maximum number of assistants to return
        order: Sort order ("asc" or "desc")
        after: Cursor for pagination
        before: Cursor for pagination
        api_key: Optional API key override
        api_base: Optional API base URL override
        
    Returns:
        List of AssistantResult objects
    """
    import litellm

    response = litellm.get_assistants(**call_kwargs(
        {'custom_llm_provider': custom_llm_provider, 'limit': limit, 'order': order},
        {'after': after, 'before': before, 'api_key': api_key, 'api_base': api_base},
        kwargs,
    ))
    return [_to_result(item) for item in list_items(response)]


async def aassistant_list(
    custom_llm_provider: Literal["openai", "azure"] = "openai",
    limit: int = 20,
    order: str = "desc",
    after: Optional[str] = None,
    before: Optional[str] = None,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    **kwargs
) -> List[AssistantResult]:
    """
    Async: List assistants.
    
    See assistant_list() for full documentation.
    """
    import litellm

    response = await litellm.aget_assistants(**call_kwargs(
        {'custom_llm_provider': custom_llm_provider, 'limit': limit, 'order': order},
        {'after': after, 'before': before, 'api_key': api_key, 'api_base': api_base},
        kwargs,
    ))
    return [_to_result(item) for item in list_items(response)]
