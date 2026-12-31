"""
Fine-tuning Capabilities Module

Provides model fine-tuning functionality via LiteLLM.

OpenAI removed its self-serve fine-tuning API on 2026-12-15 (HTTP 410), so
creating a job with ``custom_llm_provider="openai"`` is refused. The functions
stay for other endpoints that still serve the API.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Any, Dict, Literal

from ._request import call_kwargs, list_items


@dataclass
class FineTuningResult:
    """Result from fine-tuning operations."""
    id: str
    object: str = "fine_tuning.job"
    model: Optional[str] = None
    status: Optional[str] = None
    training_file: Optional[str] = None
    validation_file: Optional[str] = None
    fine_tuned_model: Optional[str] = None
    created_at: Optional[int] = None
    finished_at: Optional[int] = None
    trained_tokens: Optional[int] = None
    error: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _to_result(
    response: Any,
    model: Optional[str] = None,
    training_file: Optional[str] = None,
    validation_file: Optional[str] = None,
) -> FineTuningResult:
    error = None
    if hasattr(response, 'error') and response.error:
        error = {
            'code': getattr(response.error, 'code', None),
            'message': getattr(response.error, 'message', None),
        }
    
    return FineTuningResult(
        id=getattr(response, 'id', ''),
        object=getattr(response, 'object', 'fine_tuning.job'),
        model=getattr(response, 'model', model),
        status=getattr(response, 'status', None),
        training_file=getattr(response, 'training_file', training_file),
        validation_file=getattr(response, 'validation_file', validation_file),
        fine_tuned_model=getattr(response, 'fine_tuned_model', None),
        created_at=getattr(response, 'created_at', None),
        finished_at=getattr(response, 'finished_at', None),
        trained_tokens=getattr(response, 'trained_tokens', None),
        error=error,
    )


def fine_tuning_create(
    training_file: str,
    model: str = "gpt-4o-mini-2024-07-18",
    validation_file: Optional[str] = None,
    hyperparameters: Optional[Dict[str, Any]] = None,
    suffix: Optional[str] = None,
    custom_llm_provider: Literal["openai", "azure"] = "openai",
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    **kwargs
) -> FineTuningResult:
    """
    Create a fine-tuning job.
    
    Args:
        training_file: ID of the training file
        model: Base model to fine-tune; pass one your endpoint supports
        validation_file: Optional validation file ID
        hyperparameters: Training hyperparameters
        suffix: Suffix for the fine-tuned model name
        custom_llm_provider: Provider ("openai", "azure")
        timeout: Request timeout in seconds
        api_key: Optional API key override
        api_base: Optional API base URL override
        
    Returns:
        FineTuningResult with job ID
        
    Example:
        >>> result = fine_tuning_create("file-abc123")
        >>> print(result.id, result.status)
    """
    import litellm

    response = litellm.create_fine_tuning_job(**call_kwargs(
        {
            'training_file': training_file,
            'model': model,
            'custom_llm_provider': custom_llm_provider,
            'timeout': timeout,
        },
        {
            'validation_file': validation_file,
            'hyperparameters': hyperparameters,
            'suffix': suffix,
            'api_key': api_key,
            'api_base': api_base,
        },
        kwargs,
    ))
    return _to_result(response, model, training_file, validation_file)


async def afine_tuning_create(
    training_file: str,
    model: str = "gpt-4o-mini-2024-07-18",
    validation_file: Optional[str] = None,
    hyperparameters: Optional[Dict[str, Any]] = None,
    suffix: Optional[str] = None,
    custom_llm_provider: Literal["openai", "azure"] = "openai",
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    **kwargs
) -> FineTuningResult:
    """
    Async: Create a fine-tuning job.
    
    See fine_tuning_create() for full documentation.
    """
    import litellm

    response = await litellm.acreate_fine_tuning_job(**call_kwargs(
        {
            'training_file': training_file,
            'model': model,
            'custom_llm_provider': custom_llm_provider,
            'timeout': timeout,
        },
        {
            'validation_file': validation_file,
            'hyperparameters': hyperparameters,
            'suffix': suffix,
            'api_key': api_key,
            'api_base': api_base,
        },
        kwargs,
    ))
    return _to_result(response, model, training_file, validation_file)


def fine_tuning_list(
    custom_llm_provider: Literal["openai", "azure"] = "openai",
    after: Optional[str] = None,
    limit: int = 20,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    **kwargs
) -> List[FineTuningResult]:
    """
    List fine-tuning jobs.
    
    Args:
        custom_llm_provider: Provider
        after: Cursor for pagination
        limit: Maximum number of jobs to return
        api_key: Optional API key override
        api_base: Optional API base URL override
        
    Returns:
        List of FineTuningResult objects
    """
    import litellm

    response = litellm.list_fine_tuning_jobs(**call_kwargs(
        {'custom_llm_provider': custom_llm_provider, 'limit': limit},
        {'after': after, 'api_key': api_key, 'api_base': api_base},
        kwargs,
    ))
    return [_to_result(item) for item in list_items(response)]


async def afine_tuning_list(
    custom_llm_provider: Literal["openai", "azure"] = "openai",
    after: Optional[str] = None,
    limit: int = 20,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    **kwargs
) -> List[FineTuningResult]:
    """
    Async: List fine-tuning jobs.
    
    See fine_tuning_list() for full documentation.
    """
    import litellm

    response = await litellm.alist_fine_tuning_jobs(**call_kwargs(
        {'custom_llm_provider': custom_llm_provider, 'limit': limit},
        {'after': after, 'api_key': api_key, 'api_base': api_base},
        kwargs,
    ))
    return [_to_result(item) for item in list_items(response)]
