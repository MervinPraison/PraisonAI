"""MCP tool registration for ``praisonai.computer``.

Exposes seven desktop visual-guidance and computer-use tools on an
:class:`~praisonai_mcp.mcp_server.server.MCPServer`:

- ``computer_observe`` (read-only; returns ``[TextContent, ImageContent]`` when image bytes present)
- ``computer_guide`` (non-destructive overlay guidance)
- ``computer_act`` (``destructiveHint: True`` — mutates OS input state)
- ``computer_annotate`` (non-destructive single or batch visual overlay annotation, up to 16 shapes)
- ``computer_stop`` (emergency stop — releases modifiers and clears overlays)
- ``computer_decide`` (read-only next-step / tier decision)
- ``computer_set_mode`` (switch execution mode within host-configured max_mode policy)

``praisonai.computer`` is imported lazily at call time so ``praisonai-mcp``
keeps zero PyPI dependency on ``praisonai`` (preserving the Tier 2
dependency direction enforced by ``test_tier_dependencies.py``).
"""

from __future__ import annotations

import base64
import dataclasses
import functools
import importlib
import inspect
import json
import logging
import shlex
import threading
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_INSTALL_ERROR = (
    "Error: praisonai.computer is not installed. "
    "Install with: pip install praisonai"
)

MAX_ANNOTATE_SHAPES: int = 16

_VALID_MODES: Tuple[str, ...] = ("dry-run", "guide", "review", "background", "drive")
_MODE_ALIASES: Dict[str, str] = {"act": "drive"}
_MODE_RANK: Dict[str, int] = {
    "dry-run": 0,
    "guide": 1,
    "review": 2,
    "background": 3,
    "drive": 4,
}


def _normalize_mode(value: Any) -> str:
    """Normalize a mode enum or string into its canonical lowercase form."""
    if isinstance(value, Enum):
        raw = str(value.value)
    else:
        raw = str(value or "")
    norm = raw.strip().lower().replace("_", "-")
    return _MODE_ALIASES.get(norm, norm)

_ENCODED_IMAGE_MIMES = frozenset(
    {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/gif"}
)
_IMAGE_BYTES_KEYS: Tuple[str, ...] = (
    "image_bytes",
    "image",
    "png_bytes",
    "jpeg_bytes",
    "frame_bytes",
)

COMPUTER_TOOL_NAMES: Tuple[str, ...] = (
    "computer_observe",
    "computer_guide",
    "computer_act",
    "computer_annotate",
    "computer_stop",
    "computer_decide",
    "computer_set_mode",
)


def _serialize_result(value: Any) -> Any:
    """Convert dataclass or custom return values into JSON-safe primitives."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, bytes):
        return {"bytes_len": len(value)}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _serialize_result(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _serialize_result(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_result(v) for v in value]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _serialize_result(to_dict())
    return str(value)


def _detect_image_mime(raw: bytes, declared_mime: Optional[str] = None) -> Optional[str]:
    """Identify encoded image MIME type from magic bytes or declared MIME."""
    if not raw:
        return None
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if raw.startswith(b"RIFF") and len(raw) >= 12 and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    norm_mime = (declared_mime or "").strip().lower()
    if norm_mime == "image/jpg":
        return "image/jpeg"
    if norm_mime in _ENCODED_IMAGE_MIMES:
        return norm_mime
    return None


def _make_text_content(text: str) -> Any:
    """Build an MCP ``TextContent`` block (falls back to plain dict if mcp absent)."""
    try:
        from mcp.types import TextContent

        return TextContent(type="text", text=text)
    except ImportError:
        return {"type": "text", "text": text}


def _make_image_content(mime_type: str, b64_data: str) -> Any:
    """Build an MCP ``ImageContent`` block (falls back to plain dict if mcp absent)."""
    try:
        from mcp.types import ImageContent

        return ImageContent(type="image", mimeType=mime_type, data=b64_data)
    except ImportError:
        return {"type": "image", "mimeType": mime_type, "data": b64_data}


def _extract_image_from_part(part: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Extract ``(mime_type, base64_data)`` from a ``ToolResult`` image content part."""
    raw_data = part.get("data")
    declared_mime = part.get("mime") or part.get("mimeType")
    if isinstance(raw_data, (bytes, bytearray)):
        raw_bytes = bytes(raw_data)
        mime = _detect_image_mime(raw_bytes, declared_mime)
        if mime is not None:
            return mime, base64.b64encode(raw_bytes).decode("ascii")
        return None
    if isinstance(raw_data, str) and raw_data:
        b64_str = raw_data
        mime = (declared_mime or "").strip().lower()
        if b64_str.startswith("data:") and ";base64," in b64_str:
            header, b64_str = b64_str.split(";base64,", 1)
            mime = mime or header[5:].strip().lower()
        if mime == "image/jpg":
            mime = "image/jpeg"
        if mime in _ENCODED_IMAGE_MIMES and b64_str:
            return mime, b64_str
    return None


def _format_observe_result(raw: Any, include_image: bool) -> Any:
    """Format an observe result into MCP ``[TextContent, ImageContent]`` when image bytes exist.

    Explicitly omits ``structuredContent`` on image-bearing responses for strict
    MCP client (e.g. Codex CLI) compatibility.
    """
    content_parts = getattr(raw, "content", None)
    has_tool_result_shape = isinstance(content_parts, list) and hasattr(raw, "output")

    if has_tool_result_shape:
        meta = _serialize_result(raw.output)
        if meta is None:
            for part in content_parts:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_val = part.get("text", "")
                    try:
                        meta = json.loads(text_val)
                    except (TypeError, ValueError):
                        meta = {"text": text_val}
                    break
            if meta is None:
                meta = {}

        if include_image:
            for part in content_parts:
                if isinstance(part, dict) and part.get("type") == "image":
                    extracted = _extract_image_from_part(part)
                    if extracted is not None:
                        mime_type, b64_data = extracted
                        return [
                            _make_text_content(json.dumps(meta)),
                            _make_image_content(mime_type, b64_data),
                        ]
        return meta

    if isinstance(raw, dict) and include_image:
        declared_mime = raw.get("mime_type") or raw.get("mime")
        for key in _IMAGE_BYTES_KEYS:
            val = raw.get(key)
            if isinstance(val, (bytes, bytearray)):
                raw_bytes = bytes(val)
                mime = _detect_image_mime(raw_bytes, declared_mime)
                if mime is not None:
                    meta_dict = {
                        k: v for k, v in raw.items() if k != key
                    }
                    meta_dict.setdefault("mime_type", mime)
                    meta_dict.setdefault("image_bytes_len", len(raw_bytes))
                    meta_serialized = _serialize_result(meta_dict)
                    b64_data = base64.b64encode(raw_bytes).decode("ascii")
                    return [
                        _make_text_content(json.dumps(meta_serialized)),
                        _make_image_content(mime, b64_data),
                    ]

    return _serialize_result(raw)


def _invoke_matching(method: Callable[..., Any], kwargs: Dict[str, Any]) -> Any:
    """Call ``method`` forwarding only accepted keyword arguments."""
    filtered = {k: v for k, v in kwargs.items() if v is not None}
    try:
        sig = inspect.signature(method)
    except (TypeError, ValueError):
        return method(**filtered)

    params = sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_var_kw:
        return method(**filtered)

    accepted = {k: v for k, v in filtered.items() if k in params}
    return method(**accepted)


def _format_action_instruction(
    *,
    verb: str,
    x: Optional[float] = None,
    y: Optional[float] = None,
    end_x: Optional[float] = None,
    end_y: Optional[float] = None,
    delta_x: Optional[int] = None,
    delta_y: Optional[int] = None,
    text: Optional[str] = None,
    key: Optional[str] = None,
    keys: Optional[List[str]] = None,
    target_ref: Optional[str] = None,
) -> str:
    """Format structured MCP action arguments into a compact ``ComputerTools.perform_action`` line."""
    verb_norm = (verb or "").strip().lower()
    if verb_norm in ("key", "key_press"):
        verb_norm = "press"

    if verb_norm == "drag":
        if x is not None and y is not None and end_x is not None and end_y is not None:
            return f"drag {x} {y} {end_x} {end_y}"
        if x is not None and y is not None:
            return f"drag {x} {y}"
        return "drag"

    if verb_norm in {"click", "double_click", "right_click", "move"}:
        if x is not None and y is not None:
            parts = [verb_norm, str(x), str(y)]
            if text:
                parts.append(shlex.quote(text))
            return " ".join(parts)
        if target_ref:
            return f"{verb_norm} ref={target_ref}"
        return verb_norm

    if verb_norm in {"type", "paste", "spotlight", "confirm", "launch"}:
        if text is not None:
            return f"{verb_norm} {shlex.quote(text)}"
        return verb_norm

    if verb_norm == "press":
        target_key = key or text or ""
        return f"press {target_key}".strip()

    if verb_norm == "hotkey":
        if keys:
            return f"hotkey {'+'.join(str(k) for k in keys)}"
        if key or text:
            return f"hotkey {key or text}"
        return "hotkey"

    if verb_norm == "scroll":
        if delta_x is not None or delta_y is not None:
            dx = int(delta_x or 0)
            dy = int(delta_y or 0)
            return f"scroll {dx} {dy}"
        if x is not None and y is not None:
            return f"scroll {int(x)} {int(y)}"
        if text:
            return f"scroll {text}"
        return "scroll down"

    if verb_norm == "wait":
        return f"wait {text}" if text else "wait 500"

    parts = [verb_norm]
    if x is not None and y is not None:
        parts.extend([str(x), str(y)])
    if text:
        parts.append(shlex.quote(text))
    if key:
        parts.append(str(key))
    if keys:
        parts.append("+".join(str(k) for k in keys))
    if target_ref:
        parts.append(f"ref={target_ref}")
    return " ".join(p for p in parts if p)


def register_computer_mcp_tools(
    server: Any,
    mode: str = "guide",
    driver: Any = None,
    max_mode: Optional[str] = None,
    mode_approval_cb: Optional[Callable[[str, str], bool]] = None,
) -> List[str]:
    """Register computer-use tools on an MCP server or tool registry.

    Args:
        server: An :class:`~praisonai_mcp.mcp_server.server.MCPServer` (uses
            ``server._tool_registry``) or any registry exposing ``register()``.
        mode: ComputerTools mode (default ``"guide"``).
        driver: Optional driver instance forwarded to ``ComputerTools``.
        max_mode: Host-configured mode ceiling (defaults to the initial ``mode``).
            Escalations above ``max_mode`` are rejected by ``computer_set_mode``.
        mode_approval_cb: Optional ``(current_mode, target_mode) -> bool`` callback
            required to approve escalations into ``"drive"`` mode.

    Returns:
        List of registered MCP tool names.
    """
    registry = getattr(server, "_tool_registry", server)
    state: Dict[str, Any] = {"tools": None}
    initial_mode_norm = _normalize_mode(mode)
    if max_mode is None:
        ceiling_mode = initial_mode_norm if initial_mode_norm in _MODE_RANK else "guide"
    else:
        ceiling_mode = _normalize_mode(max_mode)
        if ceiling_mode not in _MODE_RANK:
            raise ValueError(
                f"Invalid max_mode {max_mode!r}. Expected one of {', '.join(_VALID_MODES)}."
            )
    ceiling_rank = _MODE_RANK[ceiling_mode]

    # Calls made as MCP tasks run in worker threads. The backend expects one call
    # at a time: a second one could change the mode under a running action. Only
    # computer_stop may overlap. A busy lock is an error, never a wait, because
    # an inline call runs on the event loop.
    in_use = threading.Lock()
    backend_lock = threading.Lock()

    def _one_at_a_time(handler: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(handler)
        def guarded(*args: Any, **kwargs: Any) -> Any:
            if not in_use.acquire(blocking=False):
                return "Error: another computer tool call is still running"
            try:
                return handler(*args, **kwargs)
            finally:
                in_use.release()

        return guarded

    def _resolve_backend() -> Tuple[Optional[Any], Optional[str]]:
        with backend_lock:  # one backend, also when a stop meets the first call
            return _load_backend()

    def _load_backend() -> Tuple[Optional[Any], Optional[str]]:
        if state["tools"] is not None:
            return state["tools"], None
        try:
            mod = importlib.import_module("praisonai.computer")
            computer_tools_cls = getattr(mod, "ComputerTools")
        except (ImportError, AttributeError):
            return None, _INSTALL_ERROR

        init_kwargs: Dict[str, Any] = {"mode": mode}
        if driver is not None:
            init_kwargs["driver"] = driver
        instance = _invoke_matching(computer_tools_cls, init_kwargs)
        state["tools"] = instance
        return instance, None

    def _dispatch_raw(
        method_candidates: Tuple[str, ...],
        *,
        fallback: Optional[Tuple[str, Callable[[], Dict[str, Any]]]] = None,
        **kwargs: Any,
    ) -> Tuple[Any, Optional[str]]:
        backend, err = _resolve_backend()
        if err is not None:
            return None, err
        for candidate in method_candidates:
            fn = getattr(backend, candidate, None)
            if callable(fn):
                return _invoke_matching(fn, kwargs), None
        if fallback is not None:
            fb_name, fb_kwargs_fn = fallback
            fb_fn = getattr(backend, fb_name, None)
            if callable(fb_fn):
                return _invoke_matching(fb_fn, fb_kwargs_fn()), None
            tried = method_candidates + (fb_name,)
        else:
            tried = method_candidates
        return None, f"Error: ComputerTools does not expose any of {tried}"

    def _dispatch(
        method_candidates: Tuple[str, ...],
        *,
        fallback: Optional[Tuple[str, Callable[[], Dict[str, Any]]]] = None,
        **kwargs: Any,
    ) -> Any:
        raw, err = _dispatch_raw(method_candidates, fallback=fallback, **kwargs)
        if err is not None:
            return err
        return _serialize_result(raw)

    def _dispatch_single_annotation(
        backend: Any,
        *,
        kind: str,
        x: Optional[float] = None,
        y: Optional[float] = None,
        width: Optional[float] = None,
        height: Optional[float] = None,
        label: Optional[str] = None,
        color: Optional[str] = None,
        ttl_ms: Optional[int] = None,
        points: Optional[List[Any]] = None,
    ) -> Any:
        ann_kwargs = {
            "kind": kind,
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "label": label,
            "color": color,
            "ttl_ms": ttl_ms,
            "points": points,
        }
        for candidate in ("annotate", "computer_annotate"):
            fn = getattr(backend, candidate, None)
            if callable(fn):
                return _serialize_result(_invoke_matching(fn, ann_kwargs))
        fb_fn = getattr(backend, "guide_highlight", None)
        if callable(fb_fn):
            return _serialize_result(
                _invoke_matching(
                    fb_fn,
                    {
                        "x": 500.0 if x is None else x,
                        "y": 500.0 if y is None else y,
                        "label": label if label is not None else "",
                        "kind": kind,
                        "ttl_ms": ttl_ms,
                    },
                )
            )
        return "Error: ComputerTools does not expose annotate or guide_highlight"

    def computer_observe(
        display_id: Optional[str] = None,
        include_a11y: bool = True,
        include_image: bool = True,
    ) -> Any:
        """Capture the current desktop frame and accessibility snapshot."""
        raw, err = _dispatch_raw(
            ("observe", "observe_screen", "computer_observe"),
            display_id=display_id,
            include_a11y=include_a11y,
            return_image=include_image,
            include_image=include_image,
        )
        if err is not None:
            return err
        return _format_observe_result(raw, include_image=bool(include_image))

    def computer_guide(
        instruction: str,
        target_ref: Optional[str] = None,
        x: Optional[float] = None,
        y: Optional[float] = None,
        label: Optional[str] = None,
    ) -> Any:
        """Guide the user visually on screen without executing input actions."""
        return _dispatch(
            ("guide", "computer_guide"),
            fallback=(
                "guide_highlight",
                lambda: {
                    "x": 500.0 if x is None else x,
                    "y": 500.0 if y is None else y,
                    "label": label if label is not None else instruction,
                },
            ),
            instruction=instruction,
            target_ref=target_ref,
            x=x,
            y=y,
            label=label,
        )

    def computer_act(
        verb: str,
        x: Optional[float] = None,
        y: Optional[float] = None,
        end_x: Optional[float] = None,
        end_y: Optional[float] = None,
        delta_x: Optional[int] = None,
        delta_y: Optional[int] = None,
        text: Optional[str] = None,
        key: Optional[str] = None,
        keys: Optional[List[str]] = None,
        target_ref: Optional[str] = None,
        generation_id: Optional[int] = None,
    ) -> Any:
        """Execute a gated mouse or keyboard action on the desktop."""
        verb_norm = (verb or "").strip().lower()
        if verb_norm in ("key", "key_press"):
            verb_norm = "press"
        return _dispatch(
            ("act", "computer_act"),
            fallback=(
                "perform_action",
                lambda: {
                    "instruction": _format_action_instruction(
                        verb=verb_norm,
                        x=x,
                        y=y,
                        end_x=end_x,
                        end_y=end_y,
                        delta_x=delta_x,
                        delta_y=delta_y,
                        text=text,
                        key=key,
                        keys=keys,
                        target_ref=target_ref,
                    ),
                    "target_ref": target_ref,
                },
            ),
            verb=verb_norm,
            x=x,
            y=y,
            end_x=end_x,
            end_y=end_y,
            delta_x=delta_x,
            delta_y=delta_y,
            text=text,
            key=key,
            keys=keys,
            target_ref=target_ref,
            generation_id=generation_id,
        )

    def computer_annotate(
        kind: Optional[str] = None,
        x: Optional[float] = None,
        y: Optional[float] = None,
        width: Optional[float] = None,
        height: Optional[float] = None,
        label: Optional[str] = None,
        color: Optional[str] = None,
        ttl_ms: Optional[int] = None,
        shapes: Optional[List[Dict[str, Any]]] = None,
    ) -> Any:
        """Render a single or batched (up to 16) visual overlay annotation."""
        backend, err = _resolve_backend()
        if err is not None:
            return err

        if shapes is not None:
            if not isinstance(shapes, list) or len(shapes) == 0:
                return "Error: 'shapes' must be a non-empty list of annotation objects"
            batch = shapes[:MAX_ANNOTATE_SHAPES]
            rendered: List[Any] = []
            for shape in batch:
                if not isinstance(shape, dict):
                    return "Error: each entry in 'shapes' must be an object"
                shape_kind = str(shape.get("kind") or shape.get("type") or kind or "box")
                res = _dispatch_single_annotation(
                    backend,
                    kind=shape_kind,
                    x=shape.get("x"),
                    y=shape.get("y"),
                    width=shape.get("width"),
                    height=shape.get("height"),
                    label=shape.get("label") if shape.get("label") is not None else label,
                    color=shape.get("color") if shape.get("color") is not None else color,
                    ttl_ms=shape.get("ttl_ms") if shape.get("ttl_ms") is not None else ttl_ms,
                    points=shape.get("points"),
                )
                rendered.append(res)
            return {
                "count": len(rendered),
                "truncated": len(shapes) > MAX_ANNOTATE_SHAPES,
                "annotations": rendered,
            }

        if not kind:
            return "Error: provide either 'kind' or a non-empty 'shapes' list"

        return _dispatch_single_annotation(
            backend,
            kind=kind,
            x=x,
            y=y,
            width=width,
            height=height,
            label=label,
            color=color,
            ttl_ms=ttl_ms,
        )

    def computer_stop(reason: Optional[str] = None) -> Any:
        """Immediately stop the computer session, release modifiers, and clear overlays."""
        res = _dispatch(
            ("stop", "stop_computer_session", "computer_stop"),
            reason=reason,
        )
        if isinstance(res, dict) and reason is not None and "reason" not in res:
            res["reason"] = reason
        return res

    def computer_decide(
        instruction: str,
        target_ref: Optional[str] = None,
        options: Optional[List[str]] = None,
    ) -> Any:
        """Evaluate the next computer action or decision without mutating OS state."""
        backend, err = _resolve_backend()
        if err is not None:
            return err

        for candidate in ("decide", "computer_decide"):
            fn = getattr(backend, candidate, None)
            if callable(fn):
                return _serialize_result(
                    _invoke_matching(
                        fn,
                        {
                            "instruction": instruction,
                            "target_ref": target_ref,
                            "options": options,
                        },
                    )
                )

        engine = getattr(backend, "engine", None)
        resolve_action = getattr(engine, "resolve_action", None)
        if callable(resolve_action):
            action, tier = resolve_action(
                instruction,
                frame=getattr(backend, "_last_frame", None),
                a11y_tree=getattr(backend, "_last_a11y", None),
                target_ref=target_ref,
            )
            cur_mode = getattr(backend, "mode", None)
            mode_val = cur_mode.value if isinstance(cur_mode, Enum) else str(cur_mode or "")
            return {
                "instruction": instruction,
                "mode": mode_val,
                "tier": tier,
                "resolved": action is not None,
                "action": _serialize_result(action) if action is not None else None,
                "options": list(options) if options else [],
            }

        return "Error: ComputerTools does not expose decide or engine.resolve_action"

    def computer_set_mode(mode: str) -> Any:
        """Switch the active computer execution mode within host-configured policy."""
        backend, err = _resolve_backend()
        if err is not None:
            return err

        norm = _normalize_mode(mode)
        if norm not in _VALID_MODES:
            return (
                f"Error: invalid computer mode {mode!r}. "
                f"Expected one of {', '.join(_VALID_MODES)}."
            )

        current = getattr(backend, "mode", None)
        previous_mode = (
            _normalize_mode(current)
            if current is not None
            else (initial_mode_norm if initial_mode_norm in _MODE_RANK else "guide")
        )
        prev_rank = _MODE_RANK.get(previous_mode, _MODE_RANK["guide"])
        target_rank = _MODE_RANK[norm]

        if target_rank > ceiling_rank:
            return {
                "ok": False,
                "error": "mode_escalation_blocked",
                "reason": (
                    f"Cannot escalate computer mode from {previous_mode!r} to {norm!r}: "
                    f"exceeds host max_mode ceiling {ceiling_mode!r}."
                ),
                "previous_mode": previous_mode,
                "requested_mode": norm,
                "mode": previous_mode,
                "max_mode": ceiling_mode,
            }

        if norm == "drive" and target_rank > prev_rank:
            approved = False
            if callable(mode_approval_cb):
                try:
                    approved = mode_approval_cb(previous_mode, norm) is True
                except Exception as exc:
                    logger.warning(
                        "mode_approval_cb failed for %r -> %r: %s",
                        previous_mode,
                        norm,
                        exc,
                    )
                    approved = False
            if not approved:
                return {
                    "ok": False,
                    "error": "mode_escalation_blocked",
                    "reason": (
                        f"Escalating computer mode from {previous_mode!r} to 'drive' "
                        "requires host approval."
                    ),
                    "previous_mode": previous_mode,
                    "requested_mode": norm,
                    "mode": previous_mode,
                    "max_mode": ceiling_mode,
                }

        for candidate in ("set_mode", "computer_set_mode"):
            fn = getattr(backend, candidate, None)
            if callable(fn):
                res = _invoke_matching(fn, {"mode": norm})
                if isinstance(res, dict):
                    return _serialize_result(res)
                resolved_mode = _normalize_mode(res) if res is not None else norm
                return {
                    "ok": True,
                    "previous_mode": previous_mode,
                    "mode": resolved_mode,
                    "stopped": bool(getattr(backend, "stopped", False)),
                }

        if isinstance(current, Enum):
            new_mode_obj: Any = type(current)(norm)
        else:
            new_mode_obj = norm

        backend.mode = new_mode_obj
        engine = getattr(backend, "engine", None)
        if engine is not None and hasattr(engine, "mode"):
            engine.mode = new_mode_obj

        return {
            "ok": True,
            "previous_mode": previous_mode,
            "mode": norm,
            "stopped": bool(getattr(backend, "stopped", False)),
        }

    registry.register(
        name="computer_observe",
        handler=_one_at_a_time(computer_observe),
        description="Capture the current desktop frame and accessibility tree snapshot.",
        input_schema={
            "type": "object",
            "properties": {
                "display_id": {"type": "string", "description": "Optional display identifier."},
                "include_a11y": {"type": "boolean", "description": "Include accessibility tree."},
                "include_image": {"type": "boolean", "description": "Include captured display frame."},
            },
        },
        annotations={
            "title": "Observe Desktop",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    )

    registry.register(
        name="computer_guide",
        handler=_one_at_a_time(computer_guide),
        description="Guide the user visually on screen without driving mouse or keyboard input.",
        input_schema={
            "type": "object",
            "properties": {
                "instruction": {"type": "string", "description": "Step-by-step guidance text for the user."},
                "target_ref": {"type": "string", "description": "Optional accessibility node ref_id."},
                "x": {"type": "number", "description": "Normalized X coordinate (0..1000)."},
                "y": {"type": "number", "description": "Normalized Y coordinate (0..1000)."},
                "label": {"type": "string", "description": "Short caption for the visual highlight."},
            },
            "required": ["instruction"],
        },
        annotations={
            "title": "Guide Desktop",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
    )

    registry.register(
        name="computer_act",
        handler=_one_at_a_time(computer_act),
        description="Execute a gated mouse or keyboard action on the desktop.",
        input_schema={
            "type": "object",
            "properties": {
                "verb": {
                    "type": "string",
                    "description": "Action verb (click, double_click, right_click, type, press, key, hotkey, scroll, drag).",
                },
                "x": {"type": "number", "description": "Normalized X coordinate (0..1000)."},
                "y": {"type": "number", "description": "Normalized Y coordinate (0..1000)."},
                "end_x": {"type": "number", "description": "Normalized end X coordinate (0..1000) for verb='drag'."},
                "end_y": {"type": "number", "description": "Normalized end Y coordinate (0..1000) for verb='drag'."},
                "delta_x": {"type": "integer", "description": "Horizontal scroll delta for verb='scroll'."},
                "delta_y": {"type": "integer", "description": "Vertical scroll delta for verb='scroll'."},
                "text": {"type": "string", "description": "Text to type for verb='type'."},
                "key": {"type": "string", "description": "Single key name for verb='press'/'key'."},
                "keys": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Key chord for verb='hotkey'.",
                },
                "target_ref": {"type": "string", "description": "Optional accessibility ref_id."},
                "generation_id": {"type": "integer", "description": "Display frame generation fence."},
            },
            "required": ["verb"],
        },
        annotations={
            "title": "Execute Computer Action",
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": True,
        },
    )

    registry.register(
        name="computer_annotate",
        handler=_one_at_a_time(computer_annotate),
        description=(
            "Render a single or batched (up to 16 shapes) visual overlay annotation "
            "(box, arrow, pulse, circle, ellipse, point, ink, cursor, caption) on screen."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "description": (
                        "Overlay annotation kind: box, arrow, pulse, circle, ellipse, "
                        "point, ink, cursor, caption."
                    ),
                },
                "x": {"type": "number", "description": "Normalized X coordinate (0..1000)."},
                "y": {"type": "number", "description": "Normalized Y coordinate (0..1000)."},
                "width": {"type": "number", "description": "Normalized width (0..1000)."},
                "height": {"type": "number", "description": "Normalized height (0..1000)."},
                "label": {"type": "string", "description": "Optional annotation label."},
                "color": {"type": "string", "description": "Hex accent color (e.g. #38BDF8)."},
                "ttl_ms": {"type": "integer", "description": "Overlay duration in milliseconds."},
                "shapes": {
                    "type": "array",
                    "maxItems": MAX_ANNOTATE_SHAPES,
                    "description": "Optional batch of up to 16 overlay shape objects to draw together.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string"},
                            "x": {"type": "number"},
                            "y": {"type": "number"},
                            "width": {"type": "number"},
                            "height": {"type": "number"},
                            "label": {"type": "string"},
                            "color": {"type": "string"},
                            "ttl_ms": {"type": "integer"},
                            "points": {"type": "array"},
                        },
                    },
                },
            },
        },
        annotations={
            "title": "Annotate Desktop Overlay",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
    )

    registry.register(
        name="computer_stop",
        handler=computer_stop,
        description="Stop the active computer session, release held modifiers, and clear visual overlays.",
        input_schema={
            "type": "object",
            "properties": {
                "reason": {"type": "string", "description": "Optional reason for stopping the session."},
            },
        },
        annotations={
            "title": "Stop Computer Session",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    )

    registry.register(
        name="computer_decide",
        handler=_one_at_a_time(computer_decide),
        description="Read-only evaluation of the next computer action or decision without mutating OS state.",
        input_schema={
            "type": "object",
            "properties": {
                "instruction": {"type": "string", "description": "Instruction or question to evaluate."},
                "target_ref": {"type": "string", "description": "Optional accessibility node ref_id."},
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional candidate choices to evaluate.",
                },
            },
            "required": ["instruction"],
        },
        annotations={
            "title": "Decide Computer Step",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    )

    registry.register(
        name="computer_set_mode",
        handler=_one_at_a_time(computer_set_mode),
        description="Switch the computer execution mode (dry-run, guide, review, background, or drive) within host policy.",
        input_schema={
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(_VALID_MODES),
                    "description": "Target execution mode.",
                },
            },
            "required": ["mode"],
        },
        annotations={
            "title": "Set Computer Mode",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    )

    logger.debug("Registered %d computer MCP tools (mode=%s)", len(COMPUTER_TOOL_NAMES), mode)
    return list(COMPUTER_TOOL_NAMES)


__all__ = [
    "COMPUTER_TOOL_NAMES",
    "MAX_ANNOTATE_SHAPES",
    "register_computer_mcp_tools",
]
