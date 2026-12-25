"""
Completions Capabilities Module

Provides chat/completions and text completions functionality via LiteLLM.
"""

from dataclasses import dataclass, field
from typing import Optional, Any, Dict, List, Union

from ._openai_params import prepare_chat_options
from ._request import call_kwargs, token_usage


_DEFAULT_CHAT_MODEL = "gpt-6-luna"
_DEFAULT_TEXT_COMPLETION_MODEL = "gpt-5.6-terra"
_OPENAI_TEXT_COMPLETION_MODEL = f"openai/{_DEFAULT_TEXT_COMPLETION_MODEL}"


@dataclass
class CompletionResult:
    """Result from completion operations."""
    id: str
    content: Optional[str] = None
    role: str = "assistant"
    model: Optional[str] = None
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, int]] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _chat_kwargs(
    messages, model, temperature, max_tokens, tools, tool_choice, stream, timeout, api_key, api_base, metadata, extra
) -> Dict[str, Any]:
    required = {
        'model': model,
        'messages': messages,
        'stream': stream,
        'timeout': timeout,
    }
    if temperature is not None:
        required['temperature'] = temperature
    return call_kwargs(
        required,
        {
            'max_tokens': max_tokens,
            'tools': tools,
            'tool_choice': tool_choice,
            'api_key': api_key,
            'api_base': api_base,
        },
        extra, metadata,
    )


def _to_chat_result(
    response: Any, model: str, metadata: Optional[Dict[str, Any]]
) -> CompletionResult:
    choice = response.choices[0] if response.choices else None
    message = choice.message if choice else None
    
    tool_calls = None
    if message and hasattr(message, 'tool_calls') and message.tool_calls:
        tool_calls = []
        for tc in message.tool_calls:
            tool_calls.append({
                'id': getattr(tc, 'id', ''),
                'type': getattr(tc, 'type', 'function'),
                'function': {
                    'name': getattr(tc.function, 'name', ''),
                    'arguments': getattr(tc.function, 'arguments', '{}'),
                }
            })
    
    return CompletionResult(
        id=getattr(response, 'id', ''),
        content=getattr(message, 'content', None) if message else None,
        role=getattr(message, 'role', 'assistant') if message else 'assistant',
        model=getattr(response, 'model', model),
        finish_reason=getattr(choice, 'finish_reason', None) if choice else None,
        usage=token_usage(response),
        tool_calls=tool_calls,
        metadata=metadata or {},
    )


def chat_completion(
    messages: List[Dict[str, Any]],
    model: str = _DEFAULT_CHAT_MODEL,
    temperature: Optional[float] = 1.0,
    max_tokens: Optional[int] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[str] = None,
    stream: bool = False,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> CompletionResult:
    """
    Create a chat completion.
    
    Args:
        messages: List of messages [{"role": "user", "content": "..."}]
        model: Model to use
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        tools: List of tools
        tool_choice: Tool choice mode
        stream: Whether to stream
        timeout: Request timeout in seconds
        api_key: Optional API key override
        api_base: Optional API base URL override
        metadata: Optional metadata for tracing
        
    Returns:
        CompletionResult with response
        
    Example:
        >>> result = chat_completion([{"role": "user", "content": "Hello"}])
        >>> print(result.content)
    """
    import litellm

    response = litellm.completion(**prepare_chat_options(_chat_kwargs(
        messages, model, temperature, max_tokens, tools, tool_choice, stream, timeout, api_key, api_base, metadata, kwargs
    )))
    return _to_chat_result(response, model, metadata)


async def achat_completion(
    messages: List[Dict[str, Any]],
    model: str = _DEFAULT_CHAT_MODEL,
    temperature: Optional[float] = 1.0,
    max_tokens: Optional[int] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[str] = None,
    stream: bool = False,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> CompletionResult:
    """
    Async: Create a chat completion.
    
    See chat_completion() for full documentation.
    """
    import litellm

    response = await litellm.acompletion(**prepare_chat_options(_chat_kwargs(
        messages, model, temperature, max_tokens, tools, tool_choice, stream, timeout, api_key, api_base, metadata, kwargs
    )))
    return _to_chat_result(response, model, metadata)


def _chat_text_completion_options(prompt, temperature, options):
    # Older LiteLLM versions do not know this model's sampling capabilities.
    # Pass temperature to OpenAI directly and disable reasoning by default so
    # a small legacy token limit still leaves room for visible output.
    extra_body = dict(options.pop("extra_body", None) or {})
    extra_body.setdefault("temperature", temperature)
    return {
        "messages": [{"role": "user", "content": prompt}],
        "model": _OPENAI_TEXT_COMPLETION_MODEL,
        "temperature": None,
        "reasoning_effort": "none",
        **options,
        "extra_body": extra_body,
    }


def _to_text_result(
    response: Any, model: str, metadata: Optional[Dict[str, Any]]
) -> CompletionResult:
    choice = response.choices[0] if response.choices else None
    
    return CompletionResult(
        id=getattr(response, 'id', ''),
        content=getattr(choice, 'text', None) if choice else None,
        role='assistant',
        model=getattr(response, 'model', model),
        finish_reason=getattr(choice, 'finish_reason', None) if choice else None,
        usage=token_usage(response),
        metadata=metadata or {},
    )


def text_completion(
    prompt: str,
    model: str = _DEFAULT_TEXT_COMPLETION_MODEL,
    temperature: float = 1.0,
    max_tokens: Optional[int] = None,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> CompletionResult:
    """
    Create a text completion. The default OpenAI model uses Chat Completions.
    
    Args:
        prompt: Text prompt
        model: Model to use
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        timeout: Request timeout in seconds
        api_key: Optional API key override
        api_base: Optional API base URL override
        metadata: Optional metadata for tracing
        
    Returns:
        CompletionResult with response
    """
    if model in (_DEFAULT_TEXT_COMPLETION_MODEL, _OPENAI_TEXT_COMPLETION_MODEL):
        return chat_completion(
            max_tokens=max_tokens, timeout=timeout, api_key=api_key, api_base=api_base,
            metadata=metadata, **_chat_text_completion_options(prompt, temperature, kwargs),
        )

    import litellm

    response = litellm.text_completion(**call_kwargs(
        {'model': model, 'prompt': prompt, 'temperature': temperature, 'timeout': timeout},
        {'max_tokens': max_tokens, 'api_key': api_key, 'api_base': api_base},
        kwargs, metadata,
    ))
    return _to_text_result(response, model, metadata)


async def atext_completion(
    prompt: str,
    model: str = _DEFAULT_TEXT_COMPLETION_MODEL,
    temperature: float = 1.0,
    max_tokens: Optional[int] = None,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> CompletionResult:
    """
    Async: Create a text completion.
    
    See text_completion() for full documentation.
    """
    if model in (_DEFAULT_TEXT_COMPLETION_MODEL, _OPENAI_TEXT_COMPLETION_MODEL):
        return await achat_completion(
            max_tokens=max_tokens, timeout=timeout, api_key=api_key, api_base=api_base,
            metadata=metadata, **_chat_text_completion_options(prompt, temperature, kwargs),
        )

    import litellm

    response = await litellm.atext_completion(**call_kwargs(
        {'model': model, 'prompt': prompt, 'temperature': temperature, 'timeout': timeout},
        {'max_tokens': max_tokens, 'api_key': api_key, 'api_base': api_base},
        kwargs, metadata,
    ))
    return _to_text_result(response, model, metadata)
