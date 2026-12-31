"""
LLM Provider Protocols for PraisonAI Agents.

Defines minimal protocol interfaces for LLM providers to enable
extensibility without vendor lock-in to litellm or any specific provider.

No heavy imports - only stdlib and typing.
"""

from typing import Any, AsyncIterator, Dict, Iterator, List, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

from ..errors import PraisonAIError


@runtime_checkable
class LLMProviderProtocol(Protocol):
    """
    Protocol defining the interface that LLM clients must implement.
    
    This enables switching between different LLM backends (litellm, openai,
    anthropic, local models, etc.) without modifying core agent code.
    
    Implementations must provide both sync and async variants for
    production flexibility.
    """
    
    model: str
    
    def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> Union[Dict[str, Any], Iterator[Dict[str, Any]]]:
        """
        Generate chat completion.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            tools: Optional list of tool schemas for function calling
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            stream: Whether to return streaming iterator
            **kwargs: Provider-specific options
            
        Returns:
            Single response dict or streaming iterator of response chunks
        """
        ...
    
    async def achat(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> Union[Dict[str, Any], AsyncIterator[Dict[str, Any]]]:
        """
        Async version of chat.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            tools: Optional list of tool schemas for function calling
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            stream: Whether to return async streaming iterator
            **kwargs: Provider-specific options
            
        Returns:
            Single response dict or async streaming iterator of response chunks
        """
        ...
    
    def get_token_count(self, text: str) -> int:
        """
        Count tokens in text for the current model.
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Number of tokens
        """
        ...
    
    def get_context_length(self) -> int:
        """
        Get maximum context length for the current model.
        
        Returns:
            Maximum context length in tokens
        """
        ...


@runtime_checkable
class ModelCapabilitiesProtocol(Protocol):
    """
    Protocol for querying model capabilities.
    
    Enables runtime capability detection for different models
    without hardcoded capability tables.
    """
    
    def supports_streaming(self, model: str) -> bool:
        """Check if model supports streaming responses."""
        ...
    
    def supports_function_calling(self, model: str) -> bool:
        """Check if model supports function/tool calling."""
        ...
    
    def supports_structured_output(self, model: str) -> bool:
        """Check if model supports structured JSON output."""
        ...
    
    def supports_vision(self, model: str) -> bool:
        """Check if model supports vision/image inputs."""
        ...
    
    def get_max_tokens(self, model: str) -> Optional[int]:
        """Get maximum context length for model."""
        ...


@runtime_checkable
class LLMRateLimiterProtocol(Protocol):
    """
    Protocol for LLM request rate limiting.
    
    Enables different rate limiting strategies without
    coupling to specific implementations.
    """
    
    async def acquire(self, tokens: int = 1) -> None:
        """
        Acquire permission to make request.
        
        Args:
            tokens: Number of tokens in the request
            
        Raises:
            RateLimitError: If rate limit would be exceeded
        """
        ...
    
    def can_proceed(self, tokens: int = 1) -> bool:
        """
        Check if request can proceed without blocking.
        
        Args:
            tokens: Number of tokens in the request
            
        Returns:
            True if request can proceed immediately
        """
        ...
    
    def get_wait_time(self, tokens: int = 1) -> float:
        """
        Get seconds to wait before request can proceed.
        
        Args:
            tokens: Number of tokens in the request
            
        Returns:
            Seconds to wait (0.0 if can proceed immediately)
        """
        ...


@runtime_checkable
class LLMFailoverProtocol(Protocol):
    """
    Protocol for LLM failover strategies.
    
    Enables automatic fallback to alternative models
    when primary models fail or are unavailable.
    """
    
    def get_fallback_model(self, failed_model: str, error: Exception) -> Optional[str]:
        """
        Get fallback model for failed request.
        
        Args:
            failed_model: Model that failed
            error: Exception that occurred
            
        Returns:
            Alternative model name or None if no fallback available
        """
        ...
    
    def should_retry(self, error: Exception) -> bool:
        """
        Check if error indicates retryable failure.
        
        Args:
            error: Exception that occurred
            
        Returns:
            True if should retry with fallback
        """
        ...
    
    def get_retry_delay(self, attempt: int) -> float:
        """
        Get delay before retry attempt.
        
        Args:
            attempt: Retry attempt number (1-based)
            
        Returns:
            Seconds to wait before retry
        """
        ...


class LLMProviderError(Exception):
    """Base exception for LLM provider errors."""
    
    def __init__(self, message: str, provider: Optional[str] = None, model: Optional[str] = None):
        self.provider = provider
        self.model = model
        super().__init__(message)


class RateLimitError(LLMProviderError):
    """Raised when rate limit is exceeded."""
    
    def __init__(self, message: Optional[str] = None, retry_after: Optional[float] = None, provider: Optional[str] = None, model: Optional[str] = None):
        self.retry_after = retry_after
        super().__init__(message or "Rate limit exceeded", provider=provider, model=model)


class ModelNotAvailableError(LLMProviderError):
    """Raised when requested model is not available."""
    
    def __init__(self, model: str, provider: Optional[str] = None):
        message = f"Model '{model}' is not available{f' from provider {provider}' if provider else ''}"
        super().__init__(message, provider=provider, model=model)


class ContextLengthExceededError(LLMProviderError):
    """Raised when input exceeds model's context length."""
    
    def __init__(self, tokens: int, max_tokens: int, provider: Optional[str] = None, model: Optional[str] = None):
        self.tokens = tokens
        self.max_tokens = max_tokens
        super().__init__(f"Input length ({tokens} tokens) exceeds model limit ({max_tokens} tokens)", provider=provider, model=model)


class LLMTransportError(RuntimeError, PraisonAIError):
    """A transport could not complete one HTTP attempt (raise it ``from`` the OS error).

    ``kind`` names the httpx error the openai SDK would see: ``connect``,
    ``connect_timeout``, ``read_timeout``, ``write_timeout``, ``pool_timeout``,
    ``read``, ``write`` or ``protocol``.
    """

    def __init__(self, kind: str, message: str = ""):
        super().__init__(message or kind)
        self.kind = kind


@runtime_checkable
class LLMTransportProtocol(Protocol):
    """Sends one OpenAI-wire HTTP request; not used with ``PRAISONAI_NATIVE=0``.

    One attempt, no retries (the caller owns them). Redirects are followed as
    httpx does. ``timeout`` is ``(connect, read)`` seconds, each per phase
    (``None`` = no limit). Non-2xx answers are returned, not raised; failures
    to get any answer raise :class:`LLMTransportError`.

    A transport that reads proxy and CA variables (``HTTP(S)_PROXY``,
    ``ALL_PROXY``, ``NO_PROXY``, ``SSL_CERT_FILE``, ``SSL_CERT_DIR``) itself also
    defines ``env_reason(url) -> Optional[str]``: why a request must go to the
    SDK instead, or ``None``. Without it, any of those variables means the SDK.
    An :class:`LLMTransportError` whose ``retryable`` attribute is ``False`` is
    raised to the caller at once instead of being retried.

    Streaming is optional: a transport that also has ``open_stream`` and
    ``aopen_stream`` (the arguments of ``send``) serves chat completion streams.
    Both return ``(status, headers, body)`` with the body unread: ``read_chunk()``
    gives its bytes as they arrive and ``b""`` at the end, ``close()`` drops it,
    ``drain()`` reads the rest, and ``sock`` (sync only, optional) is the socket.
    Without them streams use the SDK.
    """

    def send(self, method: str, url: str, headers: Dict[str, str], json_body: bytes,
             timeout: Tuple[Optional[float], Optional[float]]) -> Tuple[int, Sequence[Tuple[str, str]], bytes]:
        """Return ``(status, headers, body)``."""
        ...

    async def asend(self, method: str, url: str, headers: Dict[str, str], json_body: bytes,
                    timeout: Tuple[Optional[float], Optional[float]]) -> Tuple[int, Sequence[Tuple[str, str]], bytes]:
        """Async twin of :meth:`send`; must not block the event loop."""
        ...


@runtime_checkable
class LLMProviderAdapterProtocol(Protocol):
    """
    Protocol for provider-specific LLM adaptations.
    
    This replaces scattered provider dispatch logic throughout the core.
    Each provider implements these hooks to handle provider-specific quirks
    without requiring if/elif branching in the core chat loop.
    
    Example:
        ```python
        class OllamaAdapter:
            def supports_prompt_caching(self) -> bool:
                return False
            
            def should_summarize_tools(self, iter_count: int) -> bool:
                return iter_count >= 1  # Ollama-specific threshold
            
            def handle_empty_response_with_tools(self, state) -> bool:
                # Ollama tends to return empty content after tool execution
                return bool(state.get('accumulated_tool_results')
                            and not state.get('response_text', '').strip())
            
            def recover_tool_calls_from_text(self, response_text, tools):
                # Small local models often emit the call as JSON content
                return _recover_json_tool_calls(response_text, tools)
        ```
    """
    
    def supports_prompt_caching(self) -> bool:
        """Check if this provider supports prompt caching."""
        ...
    
    def should_summarize_tools(self, iter_count: int) -> bool:
        """Check if tools should be summarized at this iteration count."""
        ...
    
    
    
    
    def supports_streaming(self) -> bool:
        """Check if provider supports streaming responses."""
        ...
    
    def supports_streaming_with_tools(self) -> bool:
        """Check if provider supports streaming with tools enabled."""
        ...
    
    
    def format_tool_result_message(self, function_name: str, tool_result: Any, tool_call_id: Optional[str] = None) -> Dict[str, Any]:
        """Format tool result message for this provider's requirements."""
        ...
    
    def handle_empty_response_with_tools(self, state: Dict[str, Any]) -> bool:
        """Handle provider-specific empty response with tools logic."""
        ...
    
    def get_default_settings(self) -> Dict[str, Any]:
        """Get provider-specific default settings."""
        ...
    
    
    
    def recover_tool_calls_from_text(self, response_text: str, tools: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
        """Attempt to recover tool calls from response text for providers that don't format them properly."""
        ...
    
    


@runtime_checkable  
class UnifiedLLMProtocol(Protocol):
    """
    Unified protocol for LLM dispatch that consolidates the dual execution paths.
    
    This replaces the separate custom-LLM path (LLM.get_response) and OpenAI path 
    (OpenAIClient) with a single async-first protocol that all providers implement.
    
    Sync implementations must not call asyncio.run() from library internals.
    Provide native sync implementations or convert streaming responses
    to real Iterator[Dict[str, Any]] objects.
    """
    
    async def achat_completion(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> Union[Dict[str, Any], AsyncIterator[Dict[str, Any]]]:
        """
        Primary async chat completion method.
        All LLM interactions go through this single path.
        """
        ...
    
    def chat_completion(
        self,
        messages: List[Dict[str, Any]], 
        **kwargs: Any
    ) -> Union[Dict[str, Any], Iterator[Dict[str, Any]]]:
        """
        Synchronous chat completion entry point.
        For streaming, implementations must return a real Iterator[Dict[str, Any]].
        """
        ...