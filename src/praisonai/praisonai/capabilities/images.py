"""
Images Capabilities Module

Provides image generation and editing functionality via LiteLLM.
"""

from dataclasses import dataclass, field
from typing import Optional, Union, List, Any, Dict


@dataclass
class ImageResult:
    """Result from image generation or editing."""
    url: Optional[str] = None
    b64_json: Optional[str] = None
    revised_prompt: Optional[str] = None
    model: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def save(self, path: str) -> str:
        """Save image to file (from base64 or download from URL)."""
        if self.b64_json:
            import base64
            with open(path, 'wb') as f:
                f.write(base64.b64decode(self.b64_json))
        elif self.url:
            _download_image(self.url, path)
        else:
            raise ValueError("No image data available")
        return path


_IMAGE_DOWNLOAD_TIMEOUT = 30.0
_IMAGE_DOWNLOAD_MAX_BYTES = 50 * 1024 * 1024


def _download_image(url: str, path: str) -> None:
    """Download a provider-returned image URL safely.

    The URL is untrusted: only http(s) is allowed (no ``file://``), the host is
    screened against loopback/private/metadata addresses, redirects are
    refused (they would bypass the screen), and the read is bounded by a
    timeout and a size cap.
    """
    from praisonaiagents.tools.url_safety import safe_stream

    data = b""
    with safe_stream(url, timeout=_IMAGE_DOWNLOAD_TIMEOUT, allow_local=False, max_redirects=0) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_bytes():
            data += chunk
            if len(data) > _IMAGE_DOWNLOAD_MAX_BYTES:
                break
    if len(data) > _IMAGE_DOWNLOAD_MAX_BYTES:
        raise ValueError("Image exceeds maximum download size")
    with open(path, 'wb') as f:
        f.write(data)


# dall-e-2/dall-e-3 were retired by OpenAI on 2026-05-12; gpt-image-1 on 2026-10-23.
DEFAULT_IMAGE_MODEL = "gpt-image-2.5-flare"


def _reject_markup(kwargs: Dict[str, Any]) -> None:
    """Fail loudly: LiteLLM uploads only ``image``/``mask`` as files, so ``markup``
    would be dropped or sent as plain text and silently ignored by the edit."""
    if kwargs.get('markup') is not None:
        raise ValueError(
            "'markup' is not supported through LiteLLM's image_edit yet (it is not "
            "uploaded as a file). Use 'mask' or call the OpenAI SDK's images.edit directly."
        )


def _model_rejects_response_format(model: str) -> bool:
    """Return True when the target OpenAI image model rejects ``response_format``.

    Current OpenAI image routes reject ``response_format`` outright:

    - ``gpt-image-*`` models never accept it (they always return base64) and
      LiteLLM raises ``UnsupportedParamsError`` before the request is sent.
    - The current ``dall-e-3`` images route returns HTTP 400
      ``Unknown parameter: 'response_format'``.

    LiteLLM's own ``drop_params`` does *not* strip ``response_format`` for these
    models because its per-model param table still lists it as supported, so we
    must drop it here. ``dall-e-2`` and non-OpenAI providers still accept it and
    are left untouched.
    """
    name = model.lower().rsplit('/', 1)[-1]
    return name.startswith('gpt-image') or name.startswith('dall-e-3')


def _finalize_image_kwargs(call_kwargs: Dict[str, Any], model: str) -> None:
    """Normalise kwargs before dispatching to LiteLLM.

    Drops ``response_format`` for models that reject it entirely (``gpt-image-*``
    and the current ``dall-e-3`` route) and scopes ``drop_params`` to this call
    so LiteLLM strips any other unsupported params instead of failing. The global
    ``litellm.drop_params`` is left untouched; callers may override ``drop_params``.
    """
    if _model_rejects_response_format(model):
        call_kwargs.pop('response_format', None)
    # Bare OpenAI image names newer than LiteLLM's model map (e.g.
    # gpt-image-2.6-flare) otherwise fail with "LLM Provider NOT provided".
    # Prefix the model rather than set custom_llm_provider: aimage_generation
    # resolves the provider from the model name alone.
    if ('/' not in model and 'custom_llm_provider' not in call_kwargs
            and model.lower().startswith(('gpt-image', 'dall-e'))):
        import litellm
        try:
            litellm.get_llm_provider(model=model, api_base=call_kwargs.get('api_base'))
        except Exception:
            call_kwargs['model'] = f'openai/{model}'
    call_kwargs.setdefault('drop_params', True)


def image_generate(
    prompt: str,
    model: str = DEFAULT_IMAGE_MODEL,
    n: int = 1,
    size: str = "1024x1024",
    quality: Optional[str] = None,
    style: Optional[str] = None,
    response_format: str = "url",
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> List[ImageResult]:
    """
    Generate images from a text prompt using LiteLLM.
    
    Args:
        prompt: Text description of the image to generate
        model: Model name (e.g., "gpt-image-2.5-flare", "gpt-image-2.6-flare", "stability/...")
        n: Number of images to generate
        size: Image size (e.g., "1024x1024", "1792x1024", "1024x1792")
        quality: Image quality, sent only when set (gpt-image: "low", "medium",
            "high", "xhigh", "max", "auto")
        style: Image style ("vivid" or "natural"; dall-e-3 only)
        response_format: "url" or "b64_json"
        timeout: Request timeout in seconds
        api_key: Optional API key override
        api_base: Optional API base URL override
        metadata: Optional metadata for tracing
        
    Returns:
        List of ImageResult objects
        
    Example:
        >>> results = image_generate("A sunset over mountains")
        >>> results[0].save("sunset.png")
    """
    import litellm
    
    call_kwargs = {
        'model': model,
        'prompt': prompt,
        'n': n,
        'size': size,
        'response_format': response_format,
        'timeout': timeout,
    }
    
    if quality is not None:
        call_kwargs['quality'] = quality
    # Only dall-e-3 accepts style
    if style and 'dall-e-3' in model.lower():
        call_kwargs['style'] = style
    if api_key:
        call_kwargs['api_key'] = api_key
    if api_base:
        call_kwargs['api_base'] = api_base
    
    call_kwargs.update(kwargs)
    
    if metadata:
        call_kwargs['metadata'] = metadata
    
    _finalize_image_kwargs(call_kwargs, model)
    response = litellm.image_generation(**call_kwargs)
    
    results = []
    if hasattr(response, 'data'):
        for item in response.data:
            results.append(ImageResult(
                url=getattr(item, 'url', None),
                b64_json=getattr(item, 'b64_json', None),
                revised_prompt=getattr(item, 'revised_prompt', None),
                model=model,
                metadata=metadata or {},
            ))
    
    return results


async def aimage_generate(
    prompt: str,
    model: str = DEFAULT_IMAGE_MODEL,
    n: int = 1,
    size: str = "1024x1024",
    quality: Optional[str] = None,
    style: Optional[str] = None,
    response_format: str = "url",
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> List[ImageResult]:
    """
    Async: Generate images from a text prompt using LiteLLM.
    
    See image_generate() for full documentation.
    """
    import litellm
    
    call_kwargs = {
        'model': model,
        'prompt': prompt,
        'n': n,
        'size': size,
        'response_format': response_format,
        'timeout': timeout,
    }
    
    if quality is not None:
        call_kwargs['quality'] = quality
    # Only dall-e-3 accepts style
    if style and 'dall-e-3' in model.lower():
        call_kwargs['style'] = style
    if api_key:
        call_kwargs['api_key'] = api_key
    if api_base:
        call_kwargs['api_base'] = api_base
    
    call_kwargs.update(kwargs)
    
    if metadata:
        call_kwargs['metadata'] = metadata
    
    _finalize_image_kwargs(call_kwargs, model)
    response = await litellm.aimage_generation(**call_kwargs)
    
    results = []
    if hasattr(response, 'data'):
        for item in response.data:
            results.append(ImageResult(
                url=getattr(item, 'url', None),
                b64_json=getattr(item, 'b64_json', None),
                revised_prompt=getattr(item, 'revised_prompt', None),
                model=model,
                metadata=metadata or {},
            ))
    
    return results


def image_edit(
    image: Union[str, bytes],
    prompt: str,
    model: str = DEFAULT_IMAGE_MODEL,
    mask: Optional[Union[str, bytes]] = None,
    n: int = 1,
    size: str = "1024x1024",
    response_format: str = "url",
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> List[ImageResult]:
    """
    Edit an image using a text prompt.
    
    Args:
        image: Path to image file or image bytes
        prompt: Text description of the edit
        model: Model name
        mask: Optional mask image (transparent areas will be edited)
        n: Number of images to generate
        size: Output image size
        response_format: "url" or "b64_json"
        timeout: Request timeout in seconds
        api_key: Optional API key override
        api_base: Optional API base URL override
        metadata: Optional metadata for tracing
        
    Returns:
        List of ImageResult objects
    """
    _reject_markup(kwargs)
    import litellm
    
    # Handle file paths
    image_file = image
    if isinstance(image, str):
        image_file = open(image, 'rb')
    
    mask_file = mask
    if mask and isinstance(mask, str):
        mask_file = open(mask, 'rb')
    
    try:
        call_kwargs = {
            'model': model,
            'image': image_file,
            'prompt': prompt,
            'n': n,
            'size': size,
            'response_format': response_format,
            'timeout': timeout,
        }
        
        if mask_file:
            call_kwargs['mask'] = mask_file
        if api_key:
            call_kwargs['api_key'] = api_key
        if api_base:
            call_kwargs['api_base'] = api_base
        
        call_kwargs.update(kwargs)
        
        if metadata:
            call_kwargs['metadata'] = metadata
        
        _finalize_image_kwargs(call_kwargs, model)
        response = litellm.image_edit(**call_kwargs)
        
        results = []
        if hasattr(response, 'data'):
            for item in response.data:
                results.append(ImageResult(
                    url=getattr(item, 'url', None),
                    b64_json=getattr(item, 'b64_json', None),
                    model=model,
                    metadata=metadata or {},
                ))
        
        return results
    finally:
        if isinstance(image, str) and hasattr(image_file, 'close'):
            image_file.close()
        if mask and isinstance(mask, str) and hasattr(mask_file, 'close'):
            mask_file.close()


async def aimage_edit(
    image: Union[str, bytes],
    prompt: str,
    model: str = DEFAULT_IMAGE_MODEL,
    mask: Optional[Union[str, bytes]] = None,
    n: int = 1,
    size: str = "1024x1024",
    response_format: str = "url",
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> List[ImageResult]:
    """
    Async: Edit an image using a text prompt.
    
    See image_edit() for full documentation.
    """
    _reject_markup(kwargs)
    import asyncio
    import litellm

    # Open paths off the event loop
    image_file = image
    if isinstance(image, str):
        image_file = await asyncio.to_thread(open, image, 'rb')

    mask_file = mask
    if mask and isinstance(mask, str):
        mask_file = await asyncio.to_thread(open, mask, 'rb')
    
    try:
        call_kwargs = {
            'model': model,
            'image': image_file,
            'prompt': prompt,
            'n': n,
            'size': size,
            'response_format': response_format,
            'timeout': timeout,
        }
        
        if mask_file:
            call_kwargs['mask'] = mask_file
        if api_key:
            call_kwargs['api_key'] = api_key
        if api_base:
            call_kwargs['api_base'] = api_base
        
        call_kwargs.update(kwargs)
        
        if metadata:
            call_kwargs['metadata'] = metadata
        
        _finalize_image_kwargs(call_kwargs, model)
        response = await litellm.aimage_edit(**call_kwargs)
        
        results = []
        if hasattr(response, 'data'):
            for item in response.data:
                results.append(ImageResult(
                    url=getattr(item, 'url', None),
                    b64_json=getattr(item, 'b64_json', None),
                    model=model,
                    metadata=metadata or {},
                ))
        
        return results
    finally:
        if isinstance(image, str) and hasattr(image_file, 'close'):
            image_file.close()
        if mask and isinstance(mask, str) and hasattr(mask_file, 'close'):
            mask_file.close()
