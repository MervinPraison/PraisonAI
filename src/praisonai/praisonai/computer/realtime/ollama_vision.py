"""Stdlib-only native Ollama vision, streaming DSL, System-1 decider, and motor clients.

Zero third-party dependencies: uses Python stdlib ``urllib.request``, ``json``,
``base64``, ``struct``, ``zlib``, and ``asyncio.to_thread`` to speak Ollama's
native ``/api/chat``, ``/api/generate``, ``/api/show``, and ``/api/ps``
endpoints directly while enforcing ``apply_local_quirk_guards``,
``GPUInferenceSemaphore``, raw->PNG encoding, pinned-prefix hysteresis
compaction (90% -> 65%), and actionable error messages.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from praisonaiagents.computer.protocols import (
    A11yNode,
    A11yTree,
    ActionChunk,
    ComputerAction,
    ComputerDriverProtocol,
    DisplayGeometry,
    FrameEnvelope,
    RealtimeEvent,
)

from ..engine.local_profiles import GPUInferenceSemaphore, apply_local_quirk_guards
from ..privacy import PRIVACY_UNTRUSTED_HEADER, redact_a11y_tree
from .streaming_vlm import StreamingVLMLoop, parse_action_line

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
DEFAULT_COMPACTION_HIGH_WATER: float = 0.90
DEFAULT_COMPACTION_LOW_WATER: float = 0.65
DEFAULT_ESCALATE_THINKING_AFTER: int = 2
_EST_IMAGE_TOKENS: int = 768

DEFAULT_OLLAMA_VISION_SYSTEM_PROMPT: str = (
    "You are a desktop computer-use controller. "
    "Use normalized NORM1000 coordinates in [0, 1000] where (0, 0) is top-left "
    "and (1000, 1000) is bottom-right. "
    "When the Accessibility Tree includes @(x,y) coordinates for a matching control, "
    "prefer those exact coordinates over visual estimation. "
    "Output ONLY one compact action line per step (no markdown fences, no commentary) "
    "using one of: "
    "click X Y | double_click X Y | right_click X Y | drag X1 Y1 X2 Y2 | move X Y | "
    'scroll down|up|left|right [AMOUNT] | type "TEXT" | press KEY | hotkey MOD+KEY | '
    'launch "APP_NAME" | wait MS | confirm "REASON" | stop. '
    'Use `launch "APP_NAME"` to open or switch to an application. '
    "Emit `stop` when the goal is complete."
)

DEFAULT_OLLAMA_MOTOR_SYSTEM_PROMPT: str = (
    "You are a UI visual grounding model. "
    "Locate the requested UI element in normalized NORM1000 coordinates [0, 1000] "
    "where (0, 0) is top-left and (1000, 1000) is bottom-right. "
    'Respond ONLY with strict JSON: {"point": [x, y]} if visible, '
    'or {"status": "not_found"} if the target is not visible on screen.'
)

DEFAULT_OLLAMA_UITARS_SYSTEM_PROMPT: str = (
    "You are a UI-TARS visual grounding model. "
    "Locate the requested UI element in normalized NORM1000 coordinates [0, 1000]. "
    "Respond ONLY with a single call expression: "
    "click(start_box='(x, y)') if visible, or finished() if not found."
)

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", re.MULTILINE)
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_RAW_MIME_FORMATS = {
    "raw/rgb": ("rgb", 3),
    "image/x-raw-rgb": ("rgb", 3),
    "raw/bgr": ("bgr", 3),
    "image/x-raw-bgr": ("bgr", 3),
    "raw/rgba": ("rgba", 4),
    "image/x-raw-rgba": ("rgba", 4),
    "raw/bgra": ("bgra", 4),
    "image/x-raw-bgra": ("bgra", 4),
    "image/x-raw": ("rgb", 3),
}


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _encode_raw_to_png_stdlib(
    raw: bytes,
    width: int,
    height: int,
    pixel_format: str = "rgb",
) -> bytes:
    """Pure-stdlib zlib PNG encoder for raw RGB/BGR/RGBA/BGRA pixel buffers (zero PIL)."""
    fmt = (pixel_format or "rgb").strip().lower()
    if fmt in ("rgb", "bgr"):
        channels = 3
        color_type = 2  # Truecolor RGB
    elif fmt in ("rgba", "bgra"):
        channels = 4
        color_type = 6  # Truecolor + Alpha
    else:
        raise ValueError(f"Unsupported raw pixel format for PNG encoding: {pixel_format!r}")

    expected = width * height * channels
    if width <= 0 or height <= 0 or len(raw) < expected:
        raise ValueError(
            f"Raw buffer length {len(raw)} smaller than {width}x{height}x{channels}={expected}"
        )

    swap_br = fmt in ("bgr", "bgra")
    row_bytes = width * channels
    scanlines = bytearray()
    mv = memoryview(raw)

    for y in range(height):
        scanlines.append(0)  # Filter type 0 (None)
        row = mv[y * row_bytes : (y + 1) * row_bytes]
        if not swap_br:
            scanlines.extend(row)
        else:
            out_row = bytearray(row)
            if channels == 3:
                out_row[0::3], out_row[2::3] = row[2::3], row[0::3]
            else:
                out_row[0::4], out_row[2::4] = row[2::4], row[0::4]
            scanlines.extend(out_row)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    idat = zlib.compress(bytes(scanlines), level=6)
    return (
        _PNG_SIG
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _is_encoded_image_bytes(data: bytes) -> bool:
    return (
        data.startswith(_PNG_SIG)
        or data.startswith(b"\xff\xd8\xff")
        or data.startswith(b"GIF8")
        or (len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )


def ensure_ollama_image_bytes(
    frame: Optional[Union[FrameEnvelope, bytes]],
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    pixel_format: Optional[str] = None,
) -> Optional[bytes]:
    """Ensure raw RGB/RGBA/BGRA pixel frames are encoded as valid PNG before Base64.

    Delegates to ``praisonai.computer.perception.image_codec.ensure_png_or_jpeg``
    when available, falling back to the pure-stdlib zlib PNG encoder (zero PIL).
    Already-encoded PNG/JPEG bytes and opaque test payloads pass through untouched.
    """
    if frame is None:
        return None

    mime = ""
    if isinstance(frame, FrameEnvelope):
        raw = bytes(frame.image_bytes)
        w = frame.width if width is None else int(width)
        h = frame.height if height is None else int(height)
        mime = (frame.mime_type or "").strip().lower()
    elif isinstance(frame, (bytes, bytearray, memoryview)):
        raw = bytes(frame)
        w = int(width) if width is not None else 0
        h = int(height) if height is not None else 0
    else:
        raise TypeError(f"Unsupported frame type for Ollama vision: {type(frame).__name__}")

    if not raw:
        return None
    if _is_encoded_image_bytes(raw):
        return raw

    # Determine if this buffer is a raw pixel matrix (tight or page-aligned padded).
    inferred_fmt: Optional[str] = pixel_format.strip().lower() if pixel_format else None
    if inferred_fmt is None and mime in _RAW_MIME_FORMATS:
        inferred_fmt = _RAW_MIME_FORMATS[mime][0]
    is_raw_mime = mime.startswith("image/x-raw") or mime.startswith("raw/")
    if w > 0 and h > 0:
        if len(raw) == w * h * 4:
            if inferred_fmt not in ("rgba", "bgra"):
                inferred_fmt = "bgra" if "bgra" in mime else "rgba"
        elif len(raw) == w * h * 3:
            if inferred_fmt not in ("rgb", "bgr"):
                inferred_fmt = "bgr" if "bgr" in mime else "rgb"
        elif is_raw_mime or pixel_format is not None:
            if inferred_fmt in ("rgba", "bgra") and len(raw) >= w * h * 4:
                raw = raw[: w * h * 4]
            elif (
                inferred_fmt in ("rgb", "bgr")
                and mime != "image/x-raw"
                and len(raw) >= w * h * 3
            ):
                raw = raw[: w * h * 3]
            elif len(raw) >= w * h * 4:
                inferred_fmt = "bgra" if "bgra" in mime else "rgba"
                raw = raw[: w * h * 4]
            elif len(raw) >= w * h * 3:
                inferred_fmt = "bgr" if "bgr" in mime else "rgb"
                raw = raw[: w * h * 3]
            else:
                return raw
        else:
            # Not a raw pixel buffer (e.g. opaque mock bytes in unit tests).
            return raw
    else:
        return raw

    # Prefer perception.image_codec.ensure_png_or_jpeg if available.
    try:
        from ..perception.image_codec import ensure_png_or_jpeg  # type: ignore[import-not-found]

        codec_mime = f"image/x-raw-{inferred_fmt}" if inferred_fmt else (mime or "image/x-raw-rgb")
        if isinstance(frame, FrameEnvelope):
            if (
                frame.image_bytes == raw
                and frame.width == w
                and frame.height == h
                and (frame.mime_type or "").strip().lower() == codec_mime
            ):
                codec_frame = frame
            else:
                codec_frame = FrameEnvelope(
                    image_bytes=raw,
                    mime_type=codec_mime,
                    width=w,
                    height=h,
                    generation_id=frame.generation_id,
                    capture_ntp_ms=frame.capture_ntp_ms,
                    geometry=frame.geometry,
                    display_id=frame.display_id,
                )
        else:
            codec_frame = FrameEnvelope(
                image_bytes=raw,
                mime_type=codec_mime,
                width=w,
                height=h,
                generation_id=0,
                capture_ntp_ms=0,
                geometry=DisplayGeometry(
                    display_id="0",
                    x=0.0,
                    y=0.0,
                    width_pt=float(w),
                    height_pt=float(h),
                    width_px=w,
                    height_px=h,
                ),
            )
        encoded = ensure_png_or_jpeg(codec_frame)
        if isinstance(encoded, tuple):
            encoded_bytes = bytes(encoded[0])
        else:
            encoded_bytes = bytes(encoded)
        if _is_encoded_image_bytes(encoded_bytes):
            return encoded_bytes
    except Exception as exc:
        logger.debug("perception.image_codec.ensure_png_or_jpeg fallback to stdlib PNG: %s", exc)

    return _encode_raw_to_png_stdlib(raw, w, h, pixel_format=inferred_fmt or "rgb")


def normalize_ollama_model(model: str) -> str:
    """Strip optional ``ollama/`` or ``ollama_chat/`` provider prefix from ``model``."""
    raw = str(model or "").strip()
    lowered = raw.lower()
    for prefix in ("ollama_chat/", "ollama/"):
        if lowered.startswith(prefix):
            return raw[len(prefix) :].strip()
    return raw


def resolve_ollama_base_url(base_url: Optional[str] = None) -> str:
    """Resolve and validate the Ollama HTTP base URL (rejecting non-http/https schemes)."""
    raw = str(base_url).strip() if base_url is not None else ""
    if not raw:
        raw = os.environ.get("OLLAMA_HOST", "").strip()
    if not raw:
        return DEFAULT_OLLAMA_BASE_URL

    if "://" in raw:
        parsed_raw = urllib.parse.urlparse(raw)
        scheme = (parsed_raw.scheme or "").lower()
        if scheme not in _ALLOWED_SCHEMES:
            raise ValueError(
                f"Unsupported URL scheme for Ollama base_url: {parsed_raw.scheme!r} "
                "(only http and https are allowed)"
            )
        if not parsed_raw.hostname:
            raise ValueError(f"Invalid Ollama base_url (missing host): {raw!r}")

    resolved: Optional[str] = None
    try:
        from praisonaiagents.local import parse_ollama_host

        resolved = parse_ollama_host(raw)
    except Exception as exc:
        logger.debug("praisonaiagents.local.parse_ollama_host unavailable: %s", exc)

    if not resolved:
        if "://" in raw:
            resolved = raw.rstrip("/")
        elif raw.isdigit():
            resolved = f"http://127.0.0.1:{raw}"
        elif raw.startswith(":") and raw[1:].isdigit():
            resolved = f"http://127.0.0.1{raw}"
        elif ":" in raw and not raw.startswith("["):
            resolved = f"http://{raw}"
        else:
            resolved = f"http://{raw}:11434"

    parsed = urllib.parse.urlparse(resolved)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise ValueError(
            f"Unsupported URL scheme for Ollama base_url: {parsed.scheme!r} "
            "(only http and https are allowed)"
        )
    if not parsed.hostname:
        raise ValueError(f"Invalid Ollama base_url (missing host): {resolved!r}")
    return resolved.rstrip("/")


def _encode_image_b64(
    frame: Optional[Union[FrameEnvelope, bytes]],
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    pixel_format: Optional[str] = None,
) -> Optional[str]:
    """Encode image bytes (converting raw RGB/RGBA/BGRA -> PNG first) to raw Base64."""
    img_bytes = ensure_ollama_image_bytes(
        frame,
        width=width,
        height=height,
        pixel_format=pixel_format,
    )
    if not img_bytes:
        return None
    return base64.b64encode(img_bytes).decode("ascii")


def _estimate_ollama_message_tokens(msg: Mapping[str, Any]) -> int:
    """Estimate token count for one native Ollama chat message (text + images)."""
    tokens = 4
    content = msg.get("content", "")
    if isinstance(content, str):
        tokens += max(1, len(content) // 4) if content else 0
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, Mapping):
                if part.get("type") == "text":
                    txt = str(part.get("text", ""))
                    tokens += max(1, len(txt) // 4) if txt else 0
                else:
                    tokens += _EST_IMAGE_TOKENS
    images = msg.get("images")
    if isinstance(images, (list, tuple)):
        tokens += len(images) * _EST_IMAGE_TOKENS
    return tokens


def compact_ollama_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    num_ctx: int = 8192,
    max_retained_images: int = 1,
    anchor_prefix_count: int = 1,
    high_water_ratio: float = DEFAULT_COMPACTION_HIGH_WATER,
    low_water_ratio: float = DEFAULT_COMPACTION_LOW_WATER,
) -> Tuple[List[Dict[str, Any]], int]:
    """Compact Ollama chat history with ``evict_old_images`` + pinned-prefix hysteresis (90% -> 65%).

    Preserves all leading ``role="system"`` messages plus ``anchor_prefix_count``
    opening messages immediately following them so Ollama's KV-cache prefix stays
    immutable. When estimated tokens exceed ``high_water_ratio * num_ctx`` (90%),
    evicts oldest non-pinned images and middle turns until tokens drop to
    ``<= low_water_ratio * num_ctx`` (65%), always preserving the pinned prefix
    and the newest message.
    """
    if not messages:
        return [], 0

    work: List[Dict[str, Any]] = [dict(m) for m in messages]
    compacted_count = 0

    # Step 1: Delegate OpenAI-style multimodal content lists to praisonaiagents evict_old_images.
    has_list_content = any(isinstance(m.get("content"), list) for m in work)
    if has_list_content:
        try:
            from praisonaiagents.context.optimizer import evict_old_images

            work, evicted_parts = evict_old_images(
                work,
                max_retained_images=max_retained_images,
                anchor_prefix_count=anchor_prefix_count,
                high_water_ratio=high_water_ratio,
                low_water_ratio=low_water_ratio,
                token_budget=num_ctx,
            )
            compacted_count += evicted_parts
        except Exception as exc:
            logger.debug("evict_old_images helper unavailable: %s", exc)

    # Step 2: Compute immutable pinned prefix boundary (system + opening anchor).
    prefix_end = 0
    while prefix_end < len(work) and work[prefix_end].get("role") == "system":
        prefix_end += 1
    prefix_end = min(len(work), prefix_end + max(0, int(anchor_prefix_count)))

    # Step 3: Enforce rolling cap on native Ollama "images" outside pinned prefix.
    image_indices = [
        idx
        for idx, m in enumerate(work)
        if idx >= prefix_end and m.get("role") != "system" and m.get("images")
    ]
    keep_imgs = max(0, int(max_retained_images))
    if len(image_indices) > keep_imgs:
        for idx in image_indices[: len(image_indices) - keep_imgs]:
            msg_copy = dict(work[idx])
            msg_copy.pop("images", None)
            work[idx] = msg_copy
            compacted_count += 1

    # Step 4: Hysteresis token budget check (90% high-water -> compact down to 65% low-water).
    budget = max(256, int(num_ctx))
    high_water = int(budget * high_water_ratio)
    low_water = int(budget * low_water_ratio)
    total_tokens = sum(_estimate_ollama_message_tokens(m) for m in work)
    if total_tokens <= high_water:
        return work, compacted_count

    # Drop oldest middle messages strictly between pinned prefix and latest message.
    # Always preserve work[:prefix_end] AND work[-1] (current turn).
    while total_tokens > low_water and len(work) > prefix_end + 1:
        dropped = work.pop(prefix_end)
        total_tokens -= _estimate_ollama_message_tokens(dropped)
        compacted_count += 1

    return work, compacted_count


_A11Y_CONTAINER_ROLES = frozenset(
    {
        "axgroup",
        "axsplitgroup",
        "axscrollarea",
        "axlayoutarea",
        "axtoolbar",
        "axunknown",
        "axgeneric",
        "group",
        "generic",
        "pane",
    }
)
_A11Y_INTERACTIVE_ROLES = frozenset(
    {
        "axbutton",
        "axlink",
        "axtextfield",
        "axtextarea",
        "axsearchfield",
        "axmenuitem",
        "axmenubaritem",
        "axcheckbox",
        "axradiobutton",
        "axpopupbutton",
        "axcombobox",
        "axtab",
        "axstatictext",
        "button",
        "link",
        "textfield",
        "text_field",
        "textbox",
        "textarea",
        "searchfield",
        "searchbox",
        "menuitem",
        "menu_item",
        "menubaritem",
        "checkbox",
        "radiobutton",
        "radio",
        "popupbutton",
        "combobox",
        "tab",
        "statictext",
        "text",
        "edit",
    }
)
_A11Y_SECURE_ROLES = frozenset(
    {"axsecuretextfield", "securetextfield", "password", "passwordfield"}
)


def _is_secret_a11y_node(node: A11yNode) -> bool:
    role_low = (node.role or "").strip().lower()
    subrole_low = (node.subrole or "").strip().lower()
    return (
        bool(node.secure)
        or role_low in _A11Y_SECURE_ROLES
        or "password" in role_low
        or "secure" in role_low
        or "password" in subrole_low
        or "secure" in subrole_low
    )


def _format_a11y_summary(a11y_tree: Optional[A11yTree], *, max_nodes: int = 50) -> str:
    """Format a compact, secret-redacted, interactive-first A11y tree with ``PRIVACY_UNTRUSTED_HEADER``."""
    if a11y_tree is None:
        return ""
    safe_tree = redact_a11y_tree(a11y_tree)
    lines: List[str] = [PRIVACY_UNTRUSTED_HEADER]
    if safe_tree.app_name:
        lines.append(f"App: {safe_tree.app_name}")

    visible_interactive: List[A11yNode] = []
    other_interactive: List[A11yNode] = []
    other_nodes: List[A11yNode] = []

    walk_limit = max(200, int(max_nodes) * 20)
    visited = 0
    stack = list(reversed(safe_tree.nodes))
    while stack and visited < walk_limit:
        node = stack.pop()
        visited += 1
        if node.children:
            stack.extend(reversed(node.children))

        role_low = (node.role or "").strip().lower()
        name_clean = (node.name or "").strip()
        is_secret = _is_secret_a11y_node(node)
        val_clean = "" if is_secret else " ".join(str(node.value or "").split())

        if (
            role_low in _A11Y_CONTAINER_ROLES
            and not name_clean
            and not val_clean
            and not node.focused
        ):
            continue

        is_interactive = role_low in _A11Y_INTERACTIVE_ROLES or bool(node.focused)
        has_visible_bounds = (
            node.bounds is not None
            and node.bounds.width > 0.0
            and node.bounds.height > 0.0
        )
        if is_interactive and has_visible_bounds:
            visible_interactive.append(node)
        elif is_interactive:
            other_interactive.append(node)
        else:
            other_nodes.append(node)

    selected = (visible_interactive + other_interactive + other_nodes)[:max_nodes]

    for node in selected:
        parts = [f"[{node.ref_id}]", node.role]
        if node.name:
            parts.append(f'"{node.name}"')
        if node.value and not _is_secret_a11y_node(node):
            val_clean = " ".join(str(node.value).split())
            if val_clean and val_clean != (node.name or "").strip():
                if len(val_clean) > 40:
                    val_clean = val_clean[:37] + "..."
                parts.append(f'val="{val_clean}"')
        if node.bounds is not None:
            center = node.bounds.center()
            parts.append(f"@({int(round(center.x))},{int(round(center.y))})")
        if node.focused:
            parts.append("[focused]")
        if not node.enabled:
            parts.append("(disabled)")
        lines.append(" ".join(parts))

    return "\n".join(lines)


def _strip_code_fences(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    return cleaned


def _base_origin(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return url


def _format_http_error(
    url: str,
    exc: urllib.error.HTTPError,
    err_body: str,
    model: str = "",
) -> str:
    if exc.code == 404:
        target_model = model.strip()
        if not target_model and err_body:
            m = re.search(r"model ['\"]([^'\"]+)['\"]", err_body, re.IGNORECASE)
            if m:
                target_model = m.group(1)
        if target_model:
            return (
                f"Model '{target_model}' not found in Ollama. "
                f"Pull it with: ollama pull {target_model}"
            )
    return f"Ollama HTTP {exc.code} for {url}: {err_body or exc.reason}"


def _format_url_error(url: str, exc: urllib.error.URLError) -> str:
    origin = _base_origin(url)
    return (
        f"Cannot reach Ollama at {origin}. "
        f"Start it with: ollama serve ({exc.reason})"
    )


def _http_post_json(
    url: str,
    payload: Optional[Mapping[str, Any]],
    *,
    method: str = "POST",
    timeout_s: float = 60.0,
    model: str = "",
) -> Dict[str, Any]:
    """Perform a stdlib HTTP JSON request and return the decoded object."""
    body: Optional[bytes] = None
    headers = {"Accept": "application/json"}
    req_model = model or (str(payload.get("model", "")) if isinstance(payload, Mapping) else "")
    if payload is not None:
        body = json.dumps(dict(payload)).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception as read_exc:
            logger.debug("Failed reading Ollama HTTPError body: %s", read_exc)
        raise RuntimeError(_format_http_error(url, exc, err_body, model=req_model)) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(_format_url_error(url, exc)) from exc

    if not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Ollama returned invalid JSON from {url}: {exc}") from exc

    if isinstance(data, Mapping) and data.get("error"):
        raise RuntimeError(f"Ollama error from {url}: {data['error']}")
    return dict(data) if isinstance(data, Mapping) else {"result": data}


@dataclass
class OllamaVisionConfig:
    """Configuration for native Ollama vision control loops."""

    model: str = "qwen3-vl:8b"
    base_url: Optional[str] = None
    num_ctx: int = 8192
    keep_alive: str = "10m"
    temperature: float = 0.0
    max_tokens: int = 256
    disable_thinking: bool = True
    escalate_thinking_after: int = DEFAULT_ESCALATE_THINKING_AFTER
    timeout_s: float = 60.0
    system_prompt: str = DEFAULT_OLLAMA_VISION_SYSTEM_PROMPT


class OllamaVisionClient:
    """Native Ollama ``/api/chat`` client with KV-cache prefix reuse and NDJSON streaming."""

    def __init__(
        self,
        config: Optional[OllamaVisionConfig] = None,
        *,
        semaphore: Optional[GPUInferenceSemaphore] = None,
    ) -> None:
        self.config = config or OllamaVisionConfig()
        self.model = normalize_ollama_model(self.config.model)
        self.base_url = resolve_ollama_base_url(self.config.base_url)
        self.semaphore = semaphore
        self._capabilities_cache: Dict[str, Dict[str, Any]] = {}
        self._cache_lock = threading.Lock()
        self.compaction_evictions: int = 0

    def probe_capabilities(
        self,
        model: Optional[str] = None,
        *,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Call ``POST /api/show`` (and optional ``GET /api/ps``) and cache model capabilities."""
        target_model = normalize_ollama_model(model or self.model)
        with self._cache_lock:
            if not force and target_model in self._capabilities_cache:
                return dict(self._capabilities_cache[target_model])

        show_data = _http_post_json(
            f"{self.base_url}/api/show",
            {"model": target_model},
            method="POST",
            timeout_s=min(float(self.config.timeout_s), 15.0),
            model=target_model,
        )
        raw_caps = show_data.get("capabilities")
        caps_set = {
            str(c).strip().lower()
            for c in (raw_caps if isinstance(raw_caps, list) else [])
            if str(c).strip()
        }

        context_length: Optional[int] = None
        # Optional live context_length lookup from GET /api/ps
        try:
            ps_data = _http_post_json(
                f"{self.base_url}/api/ps",
                None,
                method="GET",
                timeout_s=min(float(self.config.timeout_s), 5.0),
            )
            models = ps_data.get("models")
            if isinstance(models, list):
                for entry in models:
                    if not isinstance(entry, Mapping):
                        continue
                    name = str(entry.get("model") or entry.get("name") or "")
                    if name == target_model or name.startswith(f"{target_model}:"):
                        ctx_val = entry.get("context_length")
                        if isinstance(ctx_val, int) and ctx_val > 0:
                            context_length = ctx_val
                            break
        except Exception as exc:
            logger.debug("Optional Ollama /api/ps probe skipped for %s: %s", target_model, exc)

        if context_length is None and isinstance(show_data.get("model_info"), Mapping):
            for k, v in show_data["model_info"].items():
                if str(k).endswith("context_length") and isinstance(v, int) and v > 0:
                    context_length = v
                    break

        info: Dict[str, Any] = {
            "model": target_model,
            "capabilities": tuple(sorted(caps_set)),
            "vision": "vision" in caps_set,
            "tools": "tools" in caps_set,
            "thinking": "thinking" in caps_set,
            "completion": "completion" in caps_set,
            "context_length": context_length,
            "raw_show": show_data,
        }
        with self._cache_lock:
            self._capabilities_cache[target_model] = info
        return dict(info)

    def _should_disable_thinking(
        self,
        target_model: str,
        *,
        disable_thinking: Optional[bool] = None,
        consecutive_no_change: int = 0,
    ) -> Optional[bool]:
        """Resolve ``think`` guard honoring explicit override & reasoning escalation."""
        with self._cache_lock:
            cached = self._capabilities_cache.get(target_model)
        if cached is not None and cached.get("thinking") is False:
            return False

        if disable_thinking is not None:
            return bool(disable_thinking)
        if (
            self.config.escalate_thinking_after > 0
            and int(consecutive_no_change) >= self.config.escalate_thinking_after
        ):
            return False
        return bool(self.config.disable_thinking)

    def build_chat_payload(
        self,
        instruction: str,
        frame: Optional[Union[FrameEnvelope, bytes]] = None,
        a11y_tree: Optional[A11yTree] = None,
        *,
        stream: bool = True,
        history: Optional[Sequence[Mapping[str, Any]]] = None,
        model: Optional[str] = None,
        disable_thinking: Optional[bool] = None,
        consecutive_no_change: int = 0,
    ) -> Dict[str, Any]:
        """Build a native Ollama ``/api/chat`` payload with pinned-prefix hysteresis compaction."""
        target_model = normalize_ollama_model(model or self.model)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.config.system_prompt}
        ]

        if history:
            for item in history:
                if not isinstance(item, Mapping):
                    continue
                role = str(item.get("role", "user"))
                content = item.get("content", "")
                entry: Dict[str, Any] = {
                    "role": role,
                    "content": content if isinstance(content, list) else str(content),
                }
                if item.get("images"):
                    entry["images"] = list(item["images"])
                messages.append(entry)

        user_parts: List[str] = []
        if a11y_tree is not None:
            a11y_text = _format_a11y_summary(a11y_tree)
            if a11y_text:
                user_parts.append(a11y_text)
        user_parts.append(f"Goal: {instruction}")

        user_msg: Dict[str, Any] = {
            "role": "user",
            "content": "\n\n".join(user_parts),
        }
        b64_img = _encode_image_b64(frame)
        if b64_img:
            user_msg["images"] = [b64_img]
        messages.append(user_msg)

        # Pinned-prefix hysteresis compaction (90% -> 65%) + evict_old_images
        messages, evicted = compact_ollama_messages(
            messages,
            num_ctx=int(self.config.num_ctx),
            max_retained_images=1,
            anchor_prefix_count=1,
            high_water_ratio=DEFAULT_COMPACTION_HIGH_WATER,
            low_water_ratio=DEFAULT_COMPACTION_LOW_WATER,
        )
        self.compaction_evictions += evicted

        raw_payload: Dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": bool(stream),
            "keep_alive": self.config.keep_alive,
            "options": {
                "num_ctx": int(self.config.num_ctx),
                "temperature": float(self.config.temperature),
                "num_predict": int(self.config.max_tokens),
            },
        }

        should_disable = self._should_disable_thinking(
            target_model,
            disable_thinking=disable_thinking,
            consecutive_no_change=consecutive_no_change,
        )
        payload = apply_local_quirk_guards(
            raw_payload,
            engine="ollama",
            model=target_model,
            api_style="ollama_native",
            num_ctx=int(self.config.num_ctx),
            disable_thinking=bool(should_disable),
        )
        # When reasoning escalation explicitly enables thinking (disable_thinking=False
        # or consecutive_no_change >= threshold) and model supports thinking, set think=True.
        with self._cache_lock:
            cached = self._capabilities_cache.get(target_model)
        thinking_unsupported = cached is not None and cached.get("thinking") is False
        if not thinking_unsupported and should_disable is False and (
            disable_thinking is False
            or (
                self.config.escalate_thinking_after > 0
                and int(consecutive_no_change) >= self.config.escalate_thinking_after
            )
        ):
            payload["think"] = True
        return payload

    async def stream_chat_tokens(
        self,
        instruction: str,
        frame: Optional[Union[FrameEnvelope, bytes]] = None,
        a11y_tree: Optional[A11yTree] = None,
        *,
        history: Optional[Sequence[Mapping[str, Any]]] = None,
        cancel_event: Optional[threading.Event] = None,
        disable_thinking: Optional[bool] = None,
        consecutive_no_change: int = 0,
    ) -> AsyncIterator[str]:
        """Stream NDJSON content chunks from ``POST {base_url}/api/chat``."""
        payload = self.build_chat_payload(
            instruction,
            frame,
            a11y_tree=a11y_tree,
            stream=True,
            history=history,
            disable_thinking=disable_thinking,
            consecutive_no_change=consecutive_no_change,
        )
        url = f"{self.base_url}/api/chat"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/x-ndjson, application/json",
            },
            method="POST",
        )

        async def _iter_response() -> AsyncIterator[str]:
            try:
                resp = await asyncio.to_thread(
                    urllib.request.urlopen, req, timeout=float(self.config.timeout_s)
                )
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")
                except Exception as read_exc:
                    logger.debug("Failed reading Ollama stream HTTPError body: %s", read_exc)
                raise RuntimeError(
                    _format_http_error(url, exc, err_body, model=self.model)
                ) from exc
            except urllib.error.URLError as exc:
                raise RuntimeError(_format_url_error(url, exc)) from exc

            try:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    raw_line = await asyncio.to_thread(resp.readline)
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        chunk_obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(
                            f"Malformed NDJSON line from Ollama {url}: {line!r}"
                        ) from exc

                    if isinstance(chunk_obj, Mapping) and chunk_obj.get("error"):
                        raise RuntimeError(f"Ollama stream error: {chunk_obj['error']}")

                    if isinstance(chunk_obj, Mapping):
                        msg = chunk_obj.get("message")
                        if isinstance(msg, Mapping):
                            content = msg.get("content", "")
                            if content:
                                yield str(content)
                        elif isinstance(chunk_obj.get("response"), str) and chunk_obj["response"]:
                            yield chunk_obj["response"]

                        if chunk_obj.get("done") is True:
                            break
            finally:
                try:
                    await asyncio.to_thread(resp.close)
                except Exception as close_exc:
                    logger.debug("Ignoring Ollama stream response close error: %s", close_exc)

        if self.semaphore is not None:
            async with self.semaphore:
                async for token in _iter_response():
                    yield token
        else:
            async for token in _iter_response():
                yield token

    async def stream_actions(
        self,
        instruction: str,
        frame: Optional[Union[FrameEnvelope, bytes]] = None,
        a11y_tree: Optional[A11yTree] = None,
        *,
        loop: Optional[StreamingVLMLoop] = None,
        history: Optional[Sequence[Mapping[str, Any]]] = None,
        cancel_event: Optional[threading.Event] = None,
        disable_thinking: Optional[bool] = None,
        consecutive_no_change: int = 0,
    ) -> AsyncIterator[ActionChunk]:
        """Pipe ``stream_chat_tokens`` directly into :class:`StreamingVLMLoop`."""
        vlm_loop = loop or StreamingVLMLoop()
        token_stream = self.stream_chat_tokens(
            instruction,
            frame,
            a11y_tree=a11y_tree,
            history=history,
            cancel_event=cancel_event,
            disable_thinking=disable_thinking,
            consecutive_no_change=consecutive_no_change,
        )
        async for chunk in vlm_loop.stream_actions(token_stream):
            yield chunk

    def plan_action(
        self,
        instruction: str,
        frame: Optional[FrameEnvelope] = None,
        a11y_tree: Optional[A11yTree] = None,
        *,
        history: Optional[Sequence[Mapping[str, Any]]] = None,
        disable_thinking: Optional[bool] = None,
        consecutive_no_change: int = 0,
    ) -> Optional[ComputerAction]:
        """Sync Tier-3 ``planner_fn`` returning the first valid ``ComputerAction``."""
        payload = self.build_chat_payload(
            instruction,
            frame,
            a11y_tree=a11y_tree,
            stream=False,
            history=history,
            disable_thinking=disable_thinking,
            consecutive_no_change=consecutive_no_change,
        )
        url = f"{self.base_url}/api/chat"
        if self.semaphore is not None:
            with self.semaphore:
                data = _http_post_json(
                    url, payload, timeout_s=float(self.config.timeout_s), model=self.model
                )
        else:
            data = _http_post_json(
                url, payload, timeout_s=float(self.config.timeout_s), model=self.model
            )

        content = ""
        msg = data.get("message")
        if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
            content = msg["content"]
        elif isinstance(data.get("response"), str):
            content = data["response"]

        frame_disp = (
            (frame.display_id or (frame.geometry.display_id if frame.geometry is not None else None))
            if frame is not None
            else None
        )

        cleaned = _strip_code_fences(content)
        # Try whole-block parse first (handles multi-line Qwen3-VL JSON / <tool_call>).
        whole_action = parse_action_line(cleaned)
        if whole_action is not None:
            if frame is not None and whole_action.generation_id is None:
                whole_action.generation_id = frame.generation_id
            if frame_disp and not getattr(whole_action, "display_id", None):
                whole_action.display_id = frame_disp
            whole_action.metadata.setdefault("source", "ollama")
            whole_action.metadata.setdefault("model", self.model)
            return whole_action

        for line in cleaned.splitlines():
            action = parse_action_line(line)
            if action is not None:
                if frame is not None and action.generation_id is None:
                    action.generation_id = frame.generation_id
                if frame_disp and not getattr(action, "display_id", None):
                    action.display_id = frame_disp
                action.metadata.setdefault("source", "ollama")
                action.metadata.setdefault("model", self.model)
                return action
        return None


class OllamaVisionSession:
    """Local Ollama vision session implementing ``RealtimeSessionProtocol``."""

    def __init__(
        self,
        config: Optional[OllamaVisionConfig] = None,
        *,
        client: Optional[OllamaVisionClient] = None,
        semaphore: Optional[GPUInferenceSemaphore] = None,
        stt_fn: Optional[Callable[[bytes, int], Any]] = None,
        driver: Optional[ComputerDriverProtocol] = None,
        frame_gate: Optional[Any] = None,
        probe_on_connect: bool = False,
        max_history_messages: int = 20,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.client = client or OllamaVisionClient(config, semaphore=semaphore)
        self.config = self.client.config
        self._stt_fn = stt_fn
        self._driver = driver
        self._frame_gate = frame_gate
        self._probe_on_connect = bool(probe_on_connect)
        self._max_history_messages = max(2, int(max_history_messages))
        self._clock = clock

        self.state: str = "disconnected"
        self._callbacks: List[Callable[[Any], Any]] = []
        self._latest_image: Optional[bytes] = None
        self._latest_mime: str = "image/jpeg"
        self._latest_a11y: Optional[A11yTree] = None
        self._last_image_digest: Optional[str] = None
        self._last_image_ts: Optional[float] = None
        self.dropped_frames_static: int = 0
        self.compaction_evictions: int = 0
        self._history: List[Dict[str, Any]] = []
        self._cancel_event = threading.Event()
        self._active_loop: Optional[StreamingVLMLoop] = None

    async def _emit_event(self, event: RealtimeEvent) -> None:
        for cb in list(self._callbacks):
            try:
                res = cb(event)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as exc:
                logger.warning("OllamaVisionSession event callback failed: %s", exc)

    def _append_history(self, role: str, content: str) -> None:
        if not content:
            return
        self._history.append({"role": role, "content": content})
        # Pinned-prefix hysteresis compaction (90% -> 65%) preserving opening anchor [0]
        compacted, evicted = compact_ollama_messages(
            self._history,
            num_ctx=int(self.config.num_ctx),
            max_retained_images=1,
            anchor_prefix_count=1,
            high_water_ratio=DEFAULT_COMPACTION_HIGH_WATER,
            low_water_ratio=DEFAULT_COMPACTION_LOW_WATER,
        )
        self._history = compacted
        self.compaction_evictions += evicted
        # Hard message count bound while keeping opening anchor [0] pinned.
        if len(self._history) > self._max_history_messages:
            excess = len(self._history) - self._max_history_messages
            del self._history[1 : 1 + excess]

    async def connect(self) -> None:
        """Mark the local Ollama vision session connected (optionally probing ``/api/show``)."""
        self.state = "connecting"
        self._cancel_event.clear()
        if self._probe_on_connect:
            await asyncio.to_thread(self.client.probe_capabilities)
        self.state = "connected"
        await self._emit_event(RealtimeEvent(kind="connected", text=self.client.model))

    async def disconnect(self) -> None:
        """Cancel any active stream, clear frame state, and release held OS modifiers."""
        await self.cancel_response()
        self._latest_image = None
        self._latest_a11y = None
        if self._driver is not None:
            try:
                self._driver.release_all_modifiers()
            except Exception as exc:
                logger.warning("Failed to release modifiers on OllamaVisionSession disconnect: %s", exc)
        self.state = "disconnected"
        await self._emit_event(RealtimeEvent(kind="disconnected"))

    async def send_text(
        self,
        text: str,
        *,
        disable_thinking: Optional[bool] = None,
        consecutive_no_change: int = 0,
    ) -> None:
        """Run a streaming Ollama vision turn against the latest stored frame."""
        self._cancel_event.clear()
        vlm_loop = StreamingVLMLoop()
        self._active_loop = vlm_loop
        accumulated: List[str] = []

        try:
            async for chunk in self.client.stream_actions(
                text,
                self._latest_image,
                a11y_tree=self._latest_a11y,
                loop=vlm_loop,
                history=list(self._history),
                cancel_event=self._cancel_event,
                disable_thinking=disable_thinking,
                consecutive_no_change=consecutive_no_change,
            ):
                if chunk.state == "delta" and chunk.delta:
                    accumulated.append(chunk.delta)
                    await self._emit_event(
                        RealtimeEvent(
                            kind="text",
                            text=chunk.delta,
                            raw={"action_id": chunk.action_id, "state": chunk.state},
                        )
                    )
                elif chunk.state == "ready" and chunk.action is not None:
                    await self._emit_event(
                        RealtimeEvent(
                            kind="action",
                            text=str(chunk.action.metadata.get("raw", chunk.verb)),
                            tool_name=chunk.verb,
                            tool_call_id=chunk.action_id,
                            tool_args={"verb": chunk.verb, "action": chunk.action},
                            raw={"action": chunk.action, "chunk": chunk},
                        )
                    )
                elif chunk.state == "cancelled":
                    await self._emit_event(
                        RealtimeEvent(
                            kind="interrupted",
                            text="cancelled",
                            raw={"action_id": chunk.action_id},
                        )
                    )
        except Exception as exc:
            await self._emit_event(
                RealtimeEvent(kind="error", text=str(exc), raw={"error": str(exc)})
            )
            raise
        finally:
            self._active_loop = None

        self._append_history("user", text)
        if accumulated:
            self._append_history("assistant", "".join(accumulated).strip())

    async def send_audio(self, pcm_bytes: bytes, sample_rate: int = 16000) -> None:
        """Transcribe raw PCM audio via optional local ``stt_fn`` and submit as a text turn."""
        if not pcm_bytes:
            return
        if self._stt_fn is None:
            logger.debug("OllamaVisionSession.send_audio ignored: no local stt_fn configured")
            return
        res = self._stt_fn(pcm_bytes, sample_rate)
        if asyncio.iscoroutine(res):
            transcript = await res
        else:
            transcript = res
        text = str(transcript or "").strip()
        if text:
            await self.send_text(text)

    def _frame_gate_allows(
        self,
        image_bytes: bytes,
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
        pixel_format: str = "rgb",
        raw_frame: Any = None,
    ) -> bool:
        if self._frame_gate is None:
            return True
        now = float(self._clock())
        if raw_frame is not None:
            dec = self._frame_gate.evaluate(
                raw_frame,
                width=width,
                height=height,
                pixel_format=pixel_format,
                timestamp=now,
            )
            return bool(dec.emit)
        if width is not None and height is not None:
            dec = self._frame_gate.evaluate(
                image_bytes,
                width=width,
                height=height,
                pixel_format=pixel_format,
                timestamp=now,
            )
            return bool(dec.emit)
        try:
            dec = self._frame_gate.evaluate(image_bytes, timestamp=now)
            return bool(dec.emit)
        except (TypeError, ValueError):
            digest = hashlib.sha256(image_bytes).hexdigest()
            heartbeat_s = float(getattr(self._frame_gate, "heartbeat_s", 0.0) or 0.0)
            heartbeat_due = (
                heartbeat_s > 0.0
                and self._last_image_ts is not None
                and (now - self._last_image_ts) >= heartbeat_s
            )
            if self._last_image_digest is not None and digest == self._last_image_digest and not heartbeat_due:
                return False
            self._last_image_digest = digest
            self._last_image_ts = now
            return True

    async def send_image(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
        pixel_format: str = "rgb",
        raw_frame: Any = None,
    ) -> None:
        """Replace the latest buffered frame (gating static frames via optional ``FrameGate``)."""
        if not image_bytes:
            self._latest_image = None
            return
        if not self._frame_gate_allows(
            image_bytes,
            width=width,
            height=height,
            pixel_format=pixel_format,
            raw_frame=raw_frame,
        ):
            self.dropped_frames_static += 1
            return
        converted = ensure_ollama_image_bytes(
            image_bytes,
            width=width,
            height=height,
            pixel_format=pixel_format if (width is not None and height is not None) else None,
        )
        self._latest_image = converted if converted is not None else bytes(image_bytes)
        self._latest_mime = (
            "image/png"
            if self._latest_image.startswith(_PNG_SIG)
            else str(mime_type or "image/jpeg")
        )

    async def send_tool_result(self, tool_call_id: str, output: Any) -> None:
        """Record a tool execution outcome into text history and emit a ``tool_result`` event."""
        output_str = output if isinstance(output, str) else json.dumps(output, default=str)
        self._append_history("user", f"[tool_result {tool_call_id}]: {output_str}")
        await self._emit_event(
            RealtimeEvent(
                kind="tool_result",
                text=output_str,
                tool_call_id=tool_call_id,
                raw={"tool_call_id": tool_call_id, "output": output},
            )
        )

    async def cancel_response(self) -> None:
        """Cancel any active streaming turn immediately."""
        self._cancel_event.set()
        if self._active_loop is not None:
            self._active_loop.cancel()

    def on_event(self, callback: Callable[[Any], Any]) -> None:
        """Register a listener for incoming :class:`RealtimeEvent`s."""
        self._callbacks.append(callback)


class OllamaDeciderClient:
    """Native Ollama ``/api/generate`` 1-token ``top_logprobs`` client for ``System1Decider``."""

    def __init__(
        self,
        model: str = "qwen3:0.6b",
        *,
        base_url: Optional[str] = None,
        num_ctx: int = 2048,
        keep_alive: str = "10m",
        top_logprobs: int = 20,
        disable_thinking: bool = True,
        timeout_s: float = 30.0,
        semaphore: Optional[GPUInferenceSemaphore] = None,
    ) -> None:
        self.model = normalize_ollama_model(model)
        self.base_url = resolve_ollama_base_url(base_url)
        self.num_ctx = int(num_ctx)
        self.keep_alive = str(keep_alive)
        self.top_logprobs = int(top_logprobs)
        self.disable_thinking = bool(disable_thinking)
        self.timeout_s = float(timeout_s)
        self.semaphore = semaphore

    def predict(
        self,
        prompt: str,
        symbols: Optional[Sequence[str]] = None,
        **_extra: Any,
    ) -> Dict[str, Any]:
        """Request 1 token with ``logprobs=True`` from ``POST /api/generate``."""
        raw_payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "logprobs": True,
            "top_logprobs": self.top_logprobs,
            "keep_alive": self.keep_alive,
            "options": {
                "num_predict": 1,
                "temperature": 0,
                "num_ctx": self.num_ctx,
            },
        }
        payload = apply_local_quirk_guards(
            raw_payload,
            engine="ollama",
            model=self.model,
            api_style="ollama_native",
            num_ctx=self.num_ctx,
            disable_thinking=self.disable_thinking,
        )
        url = f"{self.base_url}/api/generate"
        if self.semaphore is not None:
            with self.semaphore:
                return _http_post_json(
                    url, payload, timeout_s=self.timeout_s, model=self.model
                )
        return _http_post_json(url, payload, timeout_s=self.timeout_s, model=self.model)

    def __call__(
        self,
        prompt: str,
        symbols: Optional[Sequence[str]] = None,
        **extra: Any,
    ) -> Dict[str, Any]:
        return self.predict(prompt, symbols, **extra)


class OllamaMotorClient:
    """Native Ollama ``/api/chat`` grounding client for ``DeixisMotorAdapter`` / ``UITarsMotorAdapter``."""

    def __init__(
        self,
        model: str = "mertkayacs/deixis-4b",
        *,
        base_url: Optional[str] = None,
        num_ctx: int = 4096,
        keep_alive: str = "10m",
        disable_thinking: bool = True,
        timeout_s: float = 60.0,
        semaphore: Optional[GPUInferenceSemaphore] = None,
        system_prompt: Optional[str] = None,
    ) -> None:
        self.model = normalize_ollama_model(model)
        self.base_url = resolve_ollama_base_url(base_url)
        self.num_ctx = int(num_ctx)
        self.keep_alive = str(keep_alive)
        self.disable_thinking = bool(disable_thinking)
        self.timeout_s = float(timeout_s)
        self.semaphore = semaphore
        self.system_prompt = system_prompt or DEFAULT_OLLAMA_MOTOR_SYSTEM_PROMPT

    def predict(
        self,
        instruction: str,
        frame: Union[FrameEnvelope, bytes],
        resized_hw: Optional[Tuple[int, int]] = None,
    ) -> str:
        """Locate ``instruction`` on ``frame`` via native Ollama ``/api/chat``."""
        b64_img = _encode_image_b64(frame)
        user_msg: Dict[str, Any] = {
            "role": "user",
            "content": f"Locate: {instruction}",
        }
        if b64_img:
            user_msg["images"] = [b64_img]

        raw_payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                user_msg,
            ],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": 0,
            },
        }
        payload = apply_local_quirk_guards(
            raw_payload,
            engine="ollama",
            model=self.model,
            api_style="ollama_native",
            num_ctx=self.num_ctx,
            disable_thinking=self.disable_thinking,
        )
        url = f"{self.base_url}/api/chat"
        if self.semaphore is not None:
            with self.semaphore:
                data = _http_post_json(
                    url, payload, timeout_s=self.timeout_s, model=self.model
                )
        else:
            data = _http_post_json(url, payload, timeout_s=self.timeout_s, model=self.model)

        msg = data.get("message")
        if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
            return _strip_code_fences(msg["content"])
        if isinstance(data.get("response"), str):
            return _strip_code_fences(data["response"])
        return ""

    def __call__(
        self,
        instruction: str,
        frame: Union[FrameEnvelope, bytes],
        resized_hw: Optional[Tuple[int, int]] = None,
    ) -> str:
        return self.predict(instruction, frame, resized_hw)


__all__ = [
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_COMPACTION_HIGH_WATER",
    "DEFAULT_COMPACTION_LOW_WATER",
    "DEFAULT_ESCALATE_THINKING_AFTER",
    "DEFAULT_OLLAMA_VISION_SYSTEM_PROMPT",
    "DEFAULT_OLLAMA_MOTOR_SYSTEM_PROMPT",
    "DEFAULT_OLLAMA_UITARS_SYSTEM_PROMPT",
    "ensure_ollama_image_bytes",
    "compact_ollama_messages",
    "normalize_ollama_model",
    "resolve_ollama_base_url",
    "OllamaVisionConfig",
    "OllamaVisionClient",
    "OllamaVisionSession",
    "OllamaDeciderClient",
    "OllamaMotorClient",
]
