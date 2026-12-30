"""
Videos Capabilities Module

Provides video generation functionality via LiteLLM.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Any, Dict


# Same as VideoAgent.DEFAULT_MODEL; a test keeps them equal.
_DEFAULT_MODEL = "vertex_ai/veo-3.1-fast-generate-001"
_DEFAULT_MODEL_SECONDS = "4"


@dataclass
class VideoResult:
    """Result from video generation."""
    url: Optional[str] = None
    id: Optional[str] = None
    status: Optional[str] = None
    model: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _build_call_kwargs(
    model: Optional[str],
    prompt: str,
    duration: Optional[int],
    aspect_ratio: Optional[str],
    timeout: float,
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """Build litellm.video_generation kwargs without unset or non-spec fields.

    LiteLLM's video providers read ``seconds`` and ``size`` (OpenAI Videos API
    names). Unknown keys such as ``duration`` are forwarded verbatim, and
    strict OpenAI-compatible servers reject the request when they are
    present. Map ``duration`` to ``seconds`` and drop anything left unset.
    """
    call_kwargs: Dict[str, Any] = {
        'model': model or _DEFAULT_MODEL,
        'prompt': prompt,
        'timeout': timeout,
    }
    if duration is not None and 'seconds' not in kwargs:
        call_kwargs['seconds'] = str(duration)
    elif 'seconds' not in kwargs and not model:
        # Veo makes, and bills, 8 seconds when no length is sent. A caller who
        # names the model keeps that provider default.
        call_kwargs['seconds'] = _DEFAULT_MODEL_SECONDS
    if aspect_ratio is not None:
        call_kwargs['aspect_ratio'] = aspect_ratio
    call_kwargs.update(kwargs)
    try:
        from praisonaiagents.agent.video_agent import veo_request_options
    except ImportError:  # praisonaiagents without this function
        return call_kwargs
    return veo_request_options(call_kwargs)


def _raise_if_google_auth_missing(error: Exception) -> None:
    try:
        from praisonaiagents.agent.video_agent import google_setup_error
    except ImportError:  # praisonaiagents 1.10.0 and older
        return

    setup_error = google_setup_error(error)
    if setup_error:
        raise setup_error from error


def video_generate(
    prompt: str,
    model: Optional[str] = None,
    duration: Optional[int] = None,
    aspect_ratio: Optional[str] = None,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> VideoResult:
    """
    Generate a video from a text prompt.
    
    Args:
        prompt: Text description of the video to generate
        model: Model name. When None, "vertex_ai/veo-3.1-fast-generate-001".
        duration: Video duration in seconds. Sent as ``seconds`` (the OpenAI
            Videos API field) unless ``seconds`` is passed explicitly.
            When None, a call without a model makes 4 seconds, and a named
            model uses its provider's default.
        aspect_ratio: Aspect ratio (e.g., "16:9", "9:16"). Only forwarded
            when set. Veo makes "16:9" and "9:16"; OpenAI-style providers
            take ``size`` instead, and ``size`` wins when both are given.
        timeout: Request timeout in seconds
        api_key: Optional API key override
        api_base: Optional API base URL override
        metadata: Optional metadata for tracing
        **kwargs: More options for the provider. With a ``vertex_ai/`` model
            the names listed in ``VideoAgent.generate`` work, for example
            ``last_frame``, ``reference_images`` and ``generate_audio``.
        
    Returns:
        VideoResult with video URL or ID
        
    Example:
        >>> result = video_generate("A sunset over the ocean")
        >>> print(result.url)
    """
    import litellm
    
    call_kwargs = _build_call_kwargs(model, prompt, duration, aspect_ratio, timeout, kwargs)
    
    if api_key:
        call_kwargs['api_key'] = api_key
    if api_base:
        call_kwargs['api_base'] = api_base
    
    if metadata:
        call_kwargs['metadata'] = metadata
    
    # Try to use video generation if available
    try:
        response = litellm.video_generation(**call_kwargs)
        
        return VideoResult(
            url=getattr(response, 'url', None),
            id=getattr(response, 'id', None),
            status=getattr(response, 'status', 'completed'),
            model=call_kwargs['model'],
            metadata=metadata or {},
        )
    except AttributeError:
        # Fallback if video_generation not available
        raise NotImplementedError(
            "Video generation is not yet fully supported. "
            "Please check LiteLLM documentation for available video models."
        )
    except Exception as error:
        _raise_if_google_auth_missing(error)
        raise


async def avideo_generate(
    prompt: str,
    model: Optional[str] = None,
    duration: Optional[int] = None,
    aspect_ratio: Optional[str] = None,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> VideoResult:
    """
    Async: Generate a video from a text prompt.
    
    See video_generate() for full documentation.
    """
    import litellm
    
    call_kwargs = _build_call_kwargs(model, prompt, duration, aspect_ratio, timeout, kwargs)
    
    if api_key:
        call_kwargs['api_key'] = api_key
    if api_base:
        call_kwargs['api_base'] = api_base
    
    if metadata:
        call_kwargs['metadata'] = metadata
    
    try:
        response = await litellm.avideo_generation(**call_kwargs)
        
        return VideoResult(
            url=getattr(response, 'url', None),
            id=getattr(response, 'id', None),
            status=getattr(response, 'status', 'completed'),
            model=call_kwargs['model'],
            metadata=metadata or {},
        )
    except AttributeError:
        raise NotImplementedError(
            "Video generation is not yet fully supported. "
            "Please check LiteLLM documentation for available video models."
        )
    except Exception as error:
        _raise_if_google_auth_missing(error)
        raise
