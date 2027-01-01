"""
Token Estimation for PraisonAI Agents.

Provides fast, offline token estimation with optional accurate tokenizer support.
"""

import base64
import binascii
from functools import lru_cache
import json
import math
import struct
from typing import List, Dict, Any, Optional, Tuple


# Token estimation constants (based on OpenAI tokenizer patterns)
MESSAGE_ARRAY_OVERHEAD = 3
ASCII_TOKENS_PER_CHAR = 0.25  # ~4 chars per token for ASCII
NON_ASCII_TOKENS_PER_CHAR = 1.3  # CJK and other scripts are denser
_INLINE_IMAGE_TYPES = ("image_url", "image")
_INLINE_IMAGE_TOKEN_ESTIMATE = 85  # Base estimate, independent of encoded payload size
_INLINE_IMAGE_TILE_TOKENS = 170  # Per 512x512 vision tile
_INLINE_IMAGE_MAX_TOKENS = 2048  # Upper cap for tile-aware image token estimates
_MAX_HEADER_B64_CHARS = 32_768  # ~24 KB prefix scan for JPEG SOF/PNG IHDR headers

_JPEG_SOF_MARKERS = frozenset({
    0xC0, 0xC1, 0xC2, 0xC3,
    0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB,
    0xCD, 0xCE, 0xCF,
})


def _parse_image_dimensions(header: bytes) -> Optional[Tuple[int, int]]:
    """Parse ``(width, height)`` from PNG or JPEG header bytes using stdlib only."""
    if not header:
        return None

    # PNG: 8-byte signature + 4-byte length + "IHDR" + 4-byte width + 4-byte height
    if len(header) >= 24 and header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR":
        width, height = struct.unpack(">II", header[16:24])
        if width > 0 and height > 0:
            return (width, height)
        return None

    # JPEG: SOI (0xFFD8) followed by marker segments until SOF*
    if len(header) >= 4 and header[:2] == b"\xff\xd8":
        pos = 2
        length = len(header)
        while pos < length:
            if header[pos] != 0xFF:
                pos += 1
                continue
            while pos < length and header[pos] == 0xFF:
                pos += 1
            if pos >= length:
                break
            marker = header[pos]
            pos += 1
            if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
                if marker == 0xD9:  # EOI
                    break
                continue
            if marker == 0xDA:  # SOS
                break
            if pos + 2 > length:
                break
            seg_len = struct.unpack(">H", header[pos:pos + 2])[0]
            if seg_len < 2:
                break
            if marker in _JPEG_SOF_MARKERS:
                if pos + 7 <= length:
                    height, width = struct.unpack(">HH", header[pos + 3:pos + 7])
                    if width > 0 and height > 0:
                        return (width, height)
                break
            pos += seg_len

    return None


def _decode_b64_prefix(payload: str) -> bytes:
    """Decode only the small base64 prefix needed for image header inspection."""
    if not payload:
        return b""
    # Strip data URI prefix if present (e.g. "data:image/png;base64,...")
    if payload.startswith("data:"):
        marker = ";base64,"
        idx = payload.find(marker)
        if idx == -1:
            return b""
        payload = payload[idx + len(marker):]
    # Fast-path for PNG: IHDR lives in the first 24 bytes (32 base64 chars)
    limit = 32 if payload.startswith("iVBOR") else _MAX_HEADER_B64_CHARS
    chunk = payload[:limit].strip()
    if not chunk:
        return b""
    # Align length to a multiple of 4 for clean prefix decoding
    if len(payload) > limit:
        chunk = chunk[: (len(chunk) // 4) * 4]
    else:
        rem = len(chunk) % 4
        if rem:
            chunk += "=" * (4 - rem)
    if not chunk:
        return b""
    try:
        return base64.b64decode(chunk, validate=False)
    except (ValueError, binascii.Error):
        return b""


def _positive_dims(mapping: Any) -> Optional[Tuple[int, int]]:
    if not isinstance(mapping, dict):
        return None
    w = mapping.get("width")
    h = mapping.get("height")
    if (
        not isinstance(w, bool)
        and not isinstance(h, bool)
        and isinstance(w, (int, float))
        and isinstance(h, (int, float))
        and w > 0
        and h > 0
    ):
        return (int(w), int(h))
    return None


def _extract_image_dimensions(part: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    """Extract ``(width, height)`` from explicit metadata or PNG/JPEG header bytes."""
    image_url = part.get("image_url")
    source = part.get("source")

    for container in (part, image_url, source, part.get("metadata")):
        dims = _positive_dims(container)
        if dims is not None:
            return dims

    # Locate raw bytes or base64 payload across OpenAI / Anthropic / PraisonAI part shapes
    raw_bytes: Optional[bytes] = None
    b64_str: Optional[str] = None

    if isinstance(image_url, dict):
        url = image_url.get("url")
        if isinstance(url, str) and url.startswith("data:"):
            b64_str = url
    elif isinstance(image_url, str) and image_url.startswith("data:"):
        b64_str = image_url

    if raw_bytes is None and b64_str is None and isinstance(source, dict):
        data = source.get("data")
        if isinstance(data, (bytes, bytearray)):
            raw_bytes = bytes(data[:24_576])
        elif isinstance(data, str):
            b64_str = data

    if raw_bytes is None and b64_str is None:
        data = part.get("data")
        if isinstance(data, (bytes, bytearray)):
            raw_bytes = bytes(data[:24_576])
        elif isinstance(data, str):
            b64_str = data
        else:
            url = part.get("url")
            if isinstance(url, str) and url.startswith("data:"):
                b64_str = url

    header = raw_bytes if raw_bytes is not None else (_decode_b64_prefix(b64_str) if b64_str else b"")
    return _parse_image_dimensions(header)


def estimate_image_tokens(part: Dict[str, Any]) -> int:
    """Estimate vision token cost for an image content part.

    - ``detail="low"`` returns ``_INLINE_IMAGE_TOKEN_ESTIMATE`` (85).
    - When explicit ``width``/``height`` or PNG/JPEG header dimensions are
      available, computes tile-aware vision tokens (``85 + 170 * tiles_512``)
      capped at ``2048`` (and ``<= 768`` for cruising ``1280x720`` auto detail).
    - Falls back to ``_INLINE_IMAGE_TOKEN_ESTIMATE`` (85) when dimensions are
      unavailable.
    """
    if not isinstance(part, dict):
        return _INLINE_IMAGE_TOKEN_ESTIMATE

    image_url = part.get("image_url")
    detail = part.get("detail")
    if detail is None and isinstance(image_url, dict):
        detail = image_url.get("detail")
    detail_norm = str(detail).strip().lower() if detail is not None else "auto"

    if detail_norm == "low":
        return _INLINE_IMAGE_TOKEN_ESTIMATE

    dims = _extract_image_dimensions(part)
    if dims is None:
        return _INLINE_IMAGE_TOKEN_ESTIMATE

    width, height = dims
    if width <= 0 or height <= 0:
        return _INLINE_IMAGE_TOKEN_ESTIMATE

    max_edge = 2048.0 if detail_norm == "high" else 1024.0
    w = float(width)
    h = float(height)
    longest = max(w, h)
    if longest > max_edge:
        scale = max_edge / longest
        w *= scale
        h *= scale

    tiles_x = max(1, math.ceil(w / 512.0))
    tiles_y = max(1, math.ceil(h / 512.0))
    tokens = _INLINE_IMAGE_TOKEN_ESTIMATE + _INLINE_IMAGE_TILE_TOKENS * (tiles_x * tiles_y)
    return min(_INLINE_IMAGE_MAX_TOKENS, tokens)

# Optional tokenizer cache
_tokenizer_cache: Dict[str, Any] = {}


def _count_ascii(text: str) -> int:
    return len(text) if text.isascii() else len(text.encode("ascii", "ignore"))


def _estimate_tokens_from_char_counts(length: int, ascii_count: int) -> int:
    if not length:
        return 0
    total = (ascii_count * ASCII_TOKENS_PER_CHAR
             + (length - ascii_count) * NON_ASCII_TOKENS_PER_CHAR)
    return max(1, int(total))


def estimate_tokens_heuristic(text: str) -> int:
    """
    Estimate token count using character-based heuristic.
    
    Fast and works offline. Accuracy: ~85-95% for English text.
    
    Args:
        text: Text to estimate tokens for
        
    Returns:
        Estimated token count
    """
    if not text:
        return 0
    
    # C-speed counting instead of a per-character Python loop
    if text.isascii():
        return max(1, int(len(text) * ASCII_TOKENS_PER_CHAR))
    return _estimate_tokens_from_char_counts(len(text), len(text.encode("ascii", "ignore")))


def _get_tiktoken_encoder(model: str):
    """Return a cached tiktoken encoder for ``model``, or None if unavailable.

    Failures (tiktoken missing, vocab download blocked) are negatively cached
    so we never retry a failing load on every message.
    """
    cache_key = model.lower()
    if cache_key in _tokenizer_cache:
        return _tokenizer_cache[cache_key]
    enc = None
    try:
        import tiktoken
        try:
            enc = tiktoken.encoding_for_model(model)
        except Exception:
            # Unknown model (or failed load): cl100k_base is a close match for
            # GPT-4/3.5/Claude-style tokenisation
            enc = tiktoken.get_encoding("cl100k_base")
    except Exception:
        enc = None
    _tokenizer_cache[cache_key] = enc
    return enc


def estimate_tokens_accurate(text: str, model: str = "gpt-4") -> int:
    """
    Estimate tokens using tiktoken if available, else fallback to heuristic.
    
    Args:
        text: Text to estimate tokens for
        model: Model name for tokenizer selection
        
    Returns:
        Token count
    """
    if _get_tiktoken_encoder(model) is None:
        return estimate_tokens_heuristic(text)
    if len(text) > _COUNT_CACHE_MAX_CHARS:
        # Don't pin large tool outputs in the cache
        return _count_tiktoken_tokens.__wrapped__(text, model)
    return _count_tiktoken_tokens(text, model)


# Bounds the memo to ~16M chars so it can't retain unbounded text
_COUNT_CACHE_MAX_CHARS = 16_384


@lru_cache(maxsize=1024)
def _count_tiktoken_tokens(text: str, model: str) -> int:
    # History messages are re-counted several times per turn; memoise them.
    try:
        return len(_get_tiktoken_encoder(model).encode(text))
    except Exception:
        # Fallback on any tokenization error
        return estimate_tokens_heuristic(text)


def estimate_message_tokens(message: Dict[str, Any], use_accurate: bool = False) -> int:
    """
    Estimate tokens for a single message.
    
    Handles various message formats including tool calls and multi-part content.
    
    Args:
        message: Message dict with role and content
        use_accurate: Use tiktoken if available
        
    Returns:
        Estimated token count
    """
    estimate_fn = estimate_tokens_accurate if use_accurate else estimate_tokens_heuristic
    
    total = 0
    
    # Role overhead (~4 tokens for role markers)
    total += 4
    
    # Content
    content = message.get("content", "")
    if isinstance(content, str):
        total += estimate_fn(content)
    elif isinstance(content, list):
        # Multi-part content (text, images, etc.)
        for part in content:
            if isinstance(part, dict):
                if "text" in part:
                    total += estimate_fn(str(part["text"]))
                elif "type" in part:
                    # Image or other media - estimate based on type
                    if part.get("type") in _INLINE_IMAGE_TYPES:
                        total += estimate_image_tokens(part)
                    else:
                        total += estimate_fn(json.dumps(part))
            else:
                total += estimate_fn(str(part))
    
    # Tool calls
    # ``tool_calls`` may be present but None (e.g. OpenAI SDK ``model_dump()``),
    # and some providers return ``arguments`` as a dict rather than a JSON string.
    for tool_call in message.get("tool_calls") or []:
        # SDK calls can reach the estimator before serialization.
        if isinstance(tool_call, dict):
            func = tool_call.get("function") or {}
        else:
            func = getattr(tool_call, "function", None)
            if func is None:
                continue
        if isinstance(func, dict):
            name = func.get("name")
            arguments = func.get("arguments")
        else:
            name = getattr(func, "name", None)
            arguments = getattr(func, "arguments", None)
        total += estimate_fn(str(name or ""))
        if arguments is None:
            arguments = ""
        elif not isinstance(arguments, str):
            arguments = json.dumps(arguments, default=str)
        total += estimate_fn(arguments)
        total += 10  # Overhead for tool call structure

    # Tool call ID (for tool responses)
    if "tool_call_id" in message:
        total += 10
    
    # Name field
    if "name" in message:
        total += estimate_fn(message["name"])
    
    return total


def estimate_messages_tokens(
    messages: List[Dict[str, Any]],
    use_accurate: bool = False
) -> int:
    """
    Estimate total tokens for a list of messages.
    
    Args:
        messages: List of message dicts
        use_accurate: Use tiktoken if available
        
    Returns:
        Total estimated token count
    """
    if not messages:
        return 0
    
    total = 0
    for msg in messages:
        total += estimate_message_tokens(msg, use_accurate)
    
    # Add overhead for message array structure
    total += MESSAGE_ARRAY_OVERHEAD  # Array markers
    
    return total


_JSON_SERIALIZABLE_TYPES = (dict, list, tuple, str, int, float, bool, type(None))


def _estimate_tool_schema_tokens_per_tool(tools: List[Any], estimate_fn) -> int:
    """Estimate tokens per tool entry without failing on non-JSON-serializable items."""
    total = 0
    for tool in tools:
        if isinstance(tool, dict):
            try:
                tool_json = json.dumps(tool)
            except (TypeError, ValueError):
                total += 100  # Unserializable schema dict; use default estimate.
            else:
                total += estimate_fn(tool_json)
        else:
            total += 100  # Default estimate per tool
    return total


def estimate_tool_schema_tokens(
    tools: List[Dict[str, Any]],
    use_accurate: bool = False
) -> int:
    """
    Estimate tokens for tool/function schemas.
    
    Args:
        tools: List of tool definitions
        use_accurate: Use tiktoken if available
        
    Returns:
        Estimated token count
    """
    if not tools:
        return 0
    
    estimate_fn = estimate_tokens_accurate if use_accurate else estimate_tokens_heuristic

    # Fast path: when any entry is a non-JSON-serializable object (e.g. raw
    # Python callables or BaseTool instances), skip the doomed batch
    # json.dumps(tools) call so we do not raise/catch TypeError on every turn.
    if not all(isinstance(tool, _JSON_SERIALIZABLE_TYPES) for tool in tools):
        return _estimate_tool_schema_tokens_per_tool(tools, estimate_fn)

    # Serialize tools to JSON and estimate
    try:
        tools_json = json.dumps(tools)
        return estimate_fn(tools_json)
    except (TypeError, ValueError):
        return _estimate_tool_schema_tokens_per_tool(tools, estimate_fn)


class TokenEstimatorImpl:
    """
    Token estimator implementation.
    
    Provides both heuristic and accurate estimation methods.
    """
    
    def __init__(self, use_accurate: bool = False, model: str = "gpt-4"):
        """
        Initialize estimator.
        
        Args:
            use_accurate: Use tiktoken if available
            model: Model name for tokenizer selection
        """
        self.use_accurate = use_accurate
        self.model = model
    
    def estimate(self, text: str) -> int:
        """Estimate tokens for text."""
        if self.use_accurate:
            return estimate_tokens_accurate(text, self.model)
        return estimate_tokens_heuristic(text)
    
    def estimate_messages(self, messages: List[Dict[str, Any]]) -> int:
        """Estimate tokens for messages."""
        return estimate_messages_tokens(messages, self.use_accurate)
    
    def estimate_tools(self, tools: List[Dict[str, Any]]) -> int:
        """Estimate tokens for tool schemas."""
        return estimate_tool_schema_tokens(tools, self.use_accurate)


# Default estimator instance
_default_estimator: Optional[TokenEstimatorImpl] = None


def get_estimator(use_accurate: bool = False, model: str = "gpt-4") -> TokenEstimatorImpl:
    """Get or create a token estimator."""
    global _default_estimator
    
    estimator = _default_estimator
    if estimator is None or estimator.use_accurate != use_accurate or estimator.model != model:
        estimator = TokenEstimatorImpl(use_accurate, model)
        _default_estimator = estimator
    return estimator
