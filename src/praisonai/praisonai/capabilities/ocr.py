"""
OCR Capabilities Module

Provides optical character recognition functionality via LiteLLM.
"""

import asyncio
import os
from dataclasses import dataclass, field
from typing import Optional, Union, List, Any, Dict

from ._callable_module import make_callable
from ._request import call_kwargs


@dataclass
class OCRResult:
    """Result from OCR processing."""
    text: str
    pages: Optional[List[Dict[str, Any]]] = None
    model: Optional[str] = None
    usage: Optional[Dict[str, int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


# Not from ``mimetypes``: its table depends on the system, and some lack WebP.
_IMAGE_TYPES = {
    '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.gif': 'image/gif', '.webp': 'image/webp',
}


def _to_document(document: Union[str, Dict[str, str]]) -> Dict[str, str]:
    """The document as LiteLLM takes it: a URL as it is, a local file as base64.

    Reads the file and encodes it, so async code runs this in a thread.
    """
    if not isinstance(document, str):
        return document
    url = document
    if document.startswith('data:'):
        is_image = document.startswith('data:image/')
    else:
        is_url = document.startswith(('http://', 'https://'))
        path = document.split('?', 1)[0].split('#', 1)[0] if is_url else document
        image_type = _IMAGE_TYPES.get(os.path.splitext(path)[1].lower())
        is_image = image_type is not None
        if not is_url:
            import base64
            with open(document, 'rb') as f:
                content = base64.b64encode(f.read()).decode('utf-8')
            url = f"data:{image_type or 'application/pdf'};base64,{content}"
    if is_image:
        return {"type": "image_url", "image_url": url}
    return {"type": "document_url", "document_url": url}


def _to_result(response: Any, model: str, metadata: Optional[Dict[str, Any]]) -> OCRResult:
    # Extract text from pages
    text_parts = []
    pages_data = []
    if hasattr(response, 'pages'):
        for page in response.pages:
            page_text = getattr(page, 'markdown', '') or getattr(page, 'text', '')
            text_parts.append(page_text)
            pages_data.append({
                'index': getattr(page, 'index', 0),
                'markdown': getattr(page, 'markdown', ''),
                'images': getattr(page, 'images', []),
            })
    
    usage = None
    if hasattr(response, 'usage_info'):
        usage = {
            'pages_processed': getattr(response.usage_info, 'pages_processed', 0),
            'doc_size_bytes': getattr(response.usage_info, 'doc_size_bytes', 0),
        }
    
    return OCRResult(
        text='\n\n'.join(text_parts),
        pages=pages_data if pages_data else None,
        model=model,
        usage=usage,
        metadata=metadata or {},
    )


def ocr(
    document: Union[str, Dict[str, str]],
    model: str = "mistral/mistral-ocr-latest",
    include_image_base64: bool = False,
    pages: Optional[List[int]] = None,
    image_limit: Optional[int] = None,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> OCRResult:
    """
    Extract text from documents or images using OCR.
    
    Args:
        document: Document URL, file path, or dict with type and URL
            - String: treated as URL or file path
            - Dict: {"type": "document_url", "document_url": "https://..."} or
                   {"type": "image_url", "image_url": "https://..."}
        model: Model name (e.g., "mistral/mistral-ocr-latest")
        include_image_base64: Whether to include base64 images in response
        pages: Specific pages to process (for PDFs)
        image_limit: Maximum number of images to process
        timeout: Request timeout in seconds
        api_key: Optional API key override
        api_base: Optional API base URL override
        metadata: Optional metadata for tracing
        
    Returns:
        OCRResult with extracted text
        
    Example:
        >>> result = ocr("https://example.com/document.pdf")
        >>> print(result.text)
        
        >>> result = ocr({"type": "image_url", "image_url": "https://example.com/image.png"})
    """
    import litellm

    response = litellm.ocr(**call_kwargs(
        {'model': model, 'document': _to_document(document), 'timeout': timeout},
        {
            'include_image_base64': include_image_base64,
            'pages': pages,
            'image_limit': image_limit,
            'api_key': api_key,
            'api_base': api_base,
        },
        kwargs, metadata,
    ))
    return _to_result(response, model, metadata)


async def aocr(
    document: Union[str, Dict[str, str]],
    model: str = "mistral/mistral-ocr-latest",
    include_image_base64: bool = False,
    pages: Optional[List[int]] = None,
    image_limit: Optional[int] = None,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> OCRResult:
    """
    Async: Extract text from documents or images using OCR.
    
    See ocr() for full documentation.
    """
    import asyncio

    import litellm

    # Reading a local file would block the event loop.
    doc = await asyncio.to_thread(_to_document, document)
    response = await litellm.aocr(**call_kwargs(
        {'model': model, 'document': doc, 'timeout': timeout},
        {
            'include_image_base64': include_image_base64,
            'pages': pages,
            'image_limit': image_limit,
            'api_key': api_key,
            'api_base': api_base,
        },
        kwargs, metadata,
    ))
    return _to_result(response, model, metadata)


make_callable(__name__, ocr)
