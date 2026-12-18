"""Motor grounding adapters: Deixis (native not_found), Holo, Dexter WS v106, and UI-TARS."""

from __future__ import annotations

import ast
import json
import logging
import math
import re
import struct
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Tuple, runtime_checkable

from praisonaiagents.computer.protocols import (
    ComputerAction,
    FrameEnvelope,
    NormPoint,
    NormRect,
)

logger = logging.getLogger(__name__)

IMAGE_FACTOR: int = 28
MIN_PIXELS: int = 4 * IMAGE_FACTOR * IMAGE_FACTOR
MAX_PIXELS: int = 16384 * IMAGE_FACTOR * IMAGE_FACTOR
DEXTER_PROTOCOL_VERSION: int = 106


@dataclass(frozen=True)
class MotorPrediction:
    """Coordinate grounding prediction from a motor adapter."""

    point: Optional[NormPoint] = None
    rect: Optional[NormRect] = None
    found: bool = False
    confidence: float = 0.0
    raw: Any = None


@runtime_checkable
class MotorAdapter(Protocol):
    """Protocol for visual element grounding / motor adapters."""

    def locate(
        self,
        instruction: str,
        frame: FrameEnvelope,
        **kwargs: Any,
    ) -> MotorPrediction:
        """Locate the UI element described by ``instruction`` inside ``frame``."""
        ...


def first_json(text: str) -> Any:
    """Extract the first valid JSON object or array from prose or code-fenced text.

    Uses ``json.JSONDecoder().raw_decode`` so surrounding prose, markdown fences,
    and trailing commentary never break structured motor grounding parsing.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    decoder = json.JSONDecoder()
    n = len(text)
    idx = 0
    while idx < n:
        ch = text[idx]
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(text, idx)
                return obj
            except json.JSONDecodeError:
                idx += 1
                continue
        idx += 1
    return None


def _valid_number(value: Any) -> Optional[float]:
    """Coerce numeric scalar, strictly rejecting ``bool`` and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval):
        return None
    return fval


class DeixisMotorAdapter:
    """Grounding adapter with native ``not_found`` refusal support."""

    def __init__(
        self,
        predict_fn: Optional[Callable[[str, FrameEnvelope], Any]] = None,
        *,
        coordinate_space: str = "norm1000",
    ) -> None:
        self._predict_fn = predict_fn
        self.coordinate_space = coordinate_space

    @classmethod
    def for_ollama(
        cls,
        model: str = "mertkayacs/deixis-4b",
        base_url: Optional[str] = None,
        num_ctx: int = 4096,
        semaphore: Any = None,
    ) -> "DeixisMotorAdapter":
        """Build a ``DeixisMotorAdapter`` backed by a local Ollama ``/api/chat`` model."""
        from ..realtime.ollama_vision import OllamaMotorClient

        client = OllamaMotorClient(
            model=model,
            base_url=base_url,
            num_ctx=num_ctx,
            semaphore=semaphore,
        )
        return cls(predict_fn=client.predict, coordinate_space="norm1000")

    def _in_range_x(self, x: float, frame: FrameEnvelope) -> bool:
        if self.coordinate_space == "pixels":
            return frame.width > 0 and 0.0 <= x <= float(frame.width)
        return 0.0 <= x <= 1000.0

    def _in_range_y(self, y: float, frame: FrameEnvelope) -> bool:
        if self.coordinate_space == "pixels":
            return frame.height > 0 and 0.0 <= y <= float(frame.height)
        return 0.0 <= y <= 1000.0

    def parse_response(self, raw: Any, frame: FrameEnvelope) -> MotorPrediction:
        """Parse a Deixis/Qwen3-VL payload, honoring ``not_found`` and rejecting invalid coords."""
        if raw is None:
            return MotorPrediction(found=False, confidence=0.0, raw=raw)

        payload: Any = raw
        if isinstance(raw, str):
            stripped = raw.strip()
            if not stripped or stripped.lower() in {"not_found", "none", "null", "refused"}:
                return MotorPrediction(found=False, confidence=0.0, raw=raw)
            payload = first_json(stripped)
            if payload is None:
                return MotorPrediction(found=False, confidence=0.0, raw=raw)

        # Handle list-wrapped single detection e.g. [{"bbox_2d": [x1, y1, x2, y2]}]
        if isinstance(payload, list) and payload and isinstance(payload[0], Mapping):
            payload = payload[0]

        if isinstance(payload, Mapping):
            status = str(payload.get("status", "")).strip().lower()
            if (
                payload.get("found") is False
                or payload.get("not_found") is True
                or status == "not_found"
            ):
                return MotorPrediction(found=False, confidence=0.0, raw=raw)

            raw_conf = payload.get("confidence", 1.0)
            conf = _valid_number(raw_conf)
            if conf is None:
                return MotorPrediction(found=False, confidence=0.0, raw=raw)
            confidence = max(0.0, min(1.0, conf))

            for box_key in ("bbox_2d", "bbox", "rect"):
                if box_key in payload and payload[box_key] is not None:
                    box = payload[box_key]
                    if not isinstance(box, (list, tuple)) or len(box) != 4:
                        return MotorPrediction(found=False, confidence=0.0, raw=raw)
                    vals = [_valid_number(v) for v in box]
                    if any(v is None for v in vals):
                        return MotorPrediction(found=False, confidence=0.0, raw=raw)
                    x1, y1, x2, y2 = vals[0], vals[1], vals[2], vals[3]
                    assert x1 is not None and y1 is not None and x2 is not None and y2 is not None
                    if x2 < x1 or y2 < y1:
                        return MotorPrediction(found=False, confidence=0.0, raw=raw)
                    if not (
                        self._in_range_x(x1, frame)
                        and self._in_range_x(x2, frame)
                        and self._in_range_y(y1, frame)
                        and self._in_range_y(y2, frame)
                    ):
                        return MotorPrediction(found=False, confidence=0.0, raw=raw)
                    rect = self._to_norm_rect(x1, y1, x2, y2, frame)
                    return MotorPrediction(
                        point=rect.center(),
                        rect=rect,
                        found=True,
                        confidence=confidence,
                        raw=raw,
                    )

            if "point" in payload and payload["point"] is not None:
                pt_raw = payload["point"]
                if not isinstance(pt_raw, (list, tuple)) or len(pt_raw) != 2:
                    return MotorPrediction(found=False, confidence=0.0, raw=raw)
                px = _valid_number(pt_raw[0])
                py = _valid_number(pt_raw[1])
                if px is None or py is None:
                    return MotorPrediction(found=False, confidence=0.0, raw=raw)
                if not (self._in_range_x(px, frame) and self._in_range_y(py, frame)):
                    return MotorPrediction(found=False, confidence=0.0, raw=raw)
                pt = self._to_norm_point(px, py, frame)
                return MotorPrediction(point=pt, found=True, confidence=confidence, raw=raw)

            if "x" in payload and "y" in payload:
                px = _valid_number(payload["x"])
                py = _valid_number(payload["y"])
                if px is None or py is None:
                    return MotorPrediction(found=False, confidence=0.0, raw=raw)
                if not (self._in_range_x(px, frame) and self._in_range_y(py, frame)):
                    return MotorPrediction(found=False, confidence=0.0, raw=raw)
                pt = self._to_norm_point(px, py, frame)
                return MotorPrediction(point=pt, found=True, confidence=confidence, raw=raw)

        return MotorPrediction(found=False, confidence=0.0, raw=raw)

    def _to_norm_point(self, x: float, y: float, frame: FrameEnvelope) -> NormPoint:
        if self.coordinate_space == "pixels":
            return NormPoint.from_pixels(x, y, frame.width, frame.height)
        return NormPoint(x=x, y=y).clamped()

    def _to_norm_rect(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        frame: FrameEnvelope,
    ) -> NormRect:
        if self.coordinate_space == "pixels":
            p1 = NormPoint.from_pixels(x1, y1, frame.width, frame.height)
            p2 = NormPoint.from_pixels(x2, y2, frame.width, frame.height)
            return NormRect(
                x=min(p1.x, p2.x),
                y=min(p1.y, p2.y),
                width=abs(p2.x - p1.x),
                height=abs(p2.y - p1.y),
            ).clamped()
        return NormRect(
            x=min(x1, x2),
            y=min(y1, y2),
            width=abs(x2 - x1),
            height=abs(y2 - y1),
        ).clamped()

    def locate(
        self,
        instruction: str,
        frame: FrameEnvelope,
        **kwargs: Any,
    ) -> MotorPrediction:
        if self._predict_fn is None:
            return MotorPrediction(found=False, confidence=0.0, raw={"status": "not_found"})
        raw = self._predict_fn(instruction, frame)
        return self.parse_response(raw, frame)


def _fallback_msgpack_encode(obj: Any) -> bytes:
    """Minimal MsgPack encoder used only when optional ``msgpack`` is uninstalled."""
    if obj is None:
        return b"\xc0"
    if obj is False:
        return b"\xc2"
    if obj is True:
        return b"\xc3"
    if isinstance(obj, int):
        if 0 <= obj <= 0x7F:
            return bytes([obj])
        if -32 <= obj < 0:
            return struct.pack("b", obj)
        if obj >= 0:
            if obj <= 0xFF:
                return b"\xcc" + struct.pack(">B", obj)
            if obj <= 0xFFFF:
                return b"\xcd" + struct.pack(">H", obj)
            if obj <= 0xFFFFFFFF:
                return b"\xce" + struct.pack(">I", obj)
            return b"\xcf" + struct.pack(">Q", obj)
        if obj >= -0x80:
            return b"\xd0" + struct.pack(">b", obj)
        if obj >= -0x8000:
            return b"\xd1" + struct.pack(">h", obj)
        if obj >= -0x80000000:
            return b"\xd2" + struct.pack(">i", obj)
        return b"\xd3" + struct.pack(">q", obj)
    if isinstance(obj, float):
        return b"\xcb" + struct.pack(">d", obj)
    if isinstance(obj, bytes):
        n = len(obj)
        if n <= 0xFF:
            return b"\xc4" + struct.pack(">B", n) + obj
        if n <= 0xFFFF:
            return b"\xc5" + struct.pack(">H", n) + obj
        return b"\xc6" + struct.pack(">I", n) + obj
    if isinstance(obj, str):
        raw = obj.encode("utf-8")
        n = len(raw)
        if n <= 31:
            return bytes([0xA0 | n]) + raw
        if n <= 0xFF:
            return b"\xd9" + struct.pack(">B", n) + raw
        if n <= 0xFFFF:
            return b"\xda" + struct.pack(">H", n) + raw
        return b"\xdb" + struct.pack(">I", n) + raw
    if isinstance(obj, (list, tuple)):
        n = len(obj)
        if n <= 15:
            head = bytes([0x90 | n])
        elif n <= 0xFFFF:
            head = b"\xdc" + struct.pack(">H", n)
        else:
            head = b"\xdd" + struct.pack(">I", n)
        return head + b"".join(_fallback_msgpack_encode(x) for x in obj)
    if isinstance(obj, Mapping):
        n = len(obj)
        if n <= 15:
            head = bytes([0x80 | n])
        elif n <= 0xFFFF:
            head = b"\xde" + struct.pack(">H", n)
        else:
            head = b"\xdf" + struct.pack(">I", n)
        parts = [head]
        for k, v in obj.items():
            parts.append(_fallback_msgpack_encode(k))
            parts.append(_fallback_msgpack_encode(v))
        return b"".join(parts)
    raise TypeError(f"Unsupported MsgPack type: {type(obj).__name__}")


def _pack_msgpack(payload: Mapping[str, Any]) -> bytes:
    try:
        import msgpack  # type: ignore

        return msgpack.packb(dict(payload), use_bin_type=True)
    except ImportError:
        return _fallback_msgpack_encode(dict(payload))


def rasterize_synthetic_cursor(
    width: int,
    height: int,
    point: NormPoint,
    *,
    radius_px: int = 6,
    rgba_buffer: Optional[bytes] = None,
    color_rgba: Tuple[int, int, int, int] = (255, 59, 48, 255),
) -> Dict[str, Any]:
    """Compute synthetic cursor pixel overlay for background/virtual-display frames."""
    px_f, py_f = point.to_pixels(width, height)
    cx = max(0, min(max(width - 1, 0), int(round(px_f))))
    cy = max(0, min(max(height - 1, 0), int(round(py_f))))
    r = max(1, int(radius_px))

    pixels_drawn = 0
    out_bytes: Optional[bytes] = None
    if rgba_buffer is not None:
        expected = width * height * 4
        if len(rgba_buffer) != expected:
            raise ValueError(
                f"Expected RGBA buffer of {expected} bytes ({width}x{height}x4), got {len(rgba_buffer)}"
            )
        buf = bytearray(rgba_buffer)
        cr, cg, cb, ca = color_rgba
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                x = cx + dx
                y = cy + dy
                if 0 <= x < width and 0 <= y < height:
                    dist_sq = dx * dx + dy * dy
                    on_cross = (dx == 0 or dy == 0) and dist_sq <= r * r
                    on_ring = (r - 1) * (r - 1) <= dist_sq <= r * r
                    if on_cross or on_ring:
                        idx = (y * width + x) * 4
                        buf[idx] = cr
                        buf[idx + 1] = cg
                        buf[idx + 2] = cb
                        buf[idx + 3] = ca
                        pixels_drawn += 1
        out_bytes = bytes(buf)

    return {
        "x_px": cx,
        "y_px": cy,
        "radius_px": r,
        "norm_point": point.clamped(),
        "pixels_drawn": pixels_drawn,
        "rgba_bytes": out_bytes,
    }


@dataclass
class DexterWarmSession:
    """Cached warm session state for Dexter WebSocket v106 streaming."""

    session_id: str = field(default_factory=lambda: f"dexter-{uuid.uuid4().hex[:12]}")
    protocol_version: int = DEXTER_PROTOCOL_VERSION
    warm: bool = False
    seq: int = 0
    last_cursor: Optional[NormPoint] = None
    last_generation_id: Optional[int] = None


class DexterWSAdapter:
    """Binary MsgPack ``v106`` wire-protocol adapter with warm session cache."""

    PROTOCOL_VERSION = DEXTER_PROTOCOL_VERSION

    def __init__(
        self,
        endpoint: str = "ws://127.0.0.1:8765/dexter",
        *,
        session: Optional[DexterWarmSession] = None,
        transport_fn: Optional[Callable[[bytes], Any]] = None,
    ) -> None:
        self.endpoint = endpoint
        self.session = session or DexterWarmSession()
        self._transport_fn = transport_fn

    def mark_warm(self, session_id: Optional[str] = None) -> DexterWarmSession:
        if session_id:
            self.session.session_id = session_id
        self.session.warm = True
        return self.session

    def build_frame_envelope(
        self,
        frame: FrameEnvelope,
        instruction: str = "",
        *,
        cursor: Optional[NormPoint] = None,
    ) -> Dict[str, Any]:
        """Build the structured ``v106`` payload dict and advance warm session seq."""
        self.session.seq += 1
        self.session.last_generation_id = frame.generation_id
        effective_cursor = cursor or self.session.last_cursor
        if cursor is not None:
            self.session.last_cursor = cursor.clamped()

        cursor_meta: Optional[Dict[str, Any]] = None
        if effective_cursor is not None:
            stamp = rasterize_synthetic_cursor(frame.width, frame.height, effective_cursor)
            cursor_meta = {
                "x_px": stamp["x_px"],
                "y_px": stamp["y_px"],
                "norm_x": effective_cursor.clamped().x,
                "norm_y": effective_cursor.clamped().y,
            }

        return {
            "v": self.PROTOCOL_VERSION,
            "type": "frame",
            "session_id": self.session.session_id,
            "warm": self.session.warm,
            "seq": self.session.seq,
            "generation_id": frame.generation_id,
            "display_id": frame.display_id or frame.geometry.display_id,
            "width": frame.width,
            "height": frame.height,
            "mime_type": frame.mime_type,
            "image": frame.image_bytes,
            "instruction": instruction,
            "cursor": cursor_meta,
        }

    def encode_frame_packet(
        self,
        frame: FrameEnvelope,
        instruction: str = "",
        *,
        cursor: Optional[NormPoint] = None,
    ) -> bytes:
        """Encode a ``v106`` frame packet to binary MsgPack bytes."""
        envelope = self.build_frame_envelope(frame, instruction=instruction, cursor=cursor)
        return _pack_msgpack(envelope)

    def locate(
        self,
        instruction: str,
        frame: FrameEnvelope,
        **kwargs: Any,
    ) -> MotorPrediction:
        cursor = kwargs.get("cursor")
        packet = self.encode_frame_packet(frame, instruction=instruction, cursor=cursor)
        if self._transport_fn is None:
            return MotorPrediction(found=False, confidence=0.0, raw={"packet_bytes": len(packet)})
        reply = self._transport_fn(packet)
        self.session.warm = True
        if isinstance(reply, Mapping) and reply.get("found", True) and "x" in reply and "y" in reply:
            pt = NormPoint(x=float(reply["x"]), y=float(reply["y"])).clamped()
            return MotorPrediction(
                point=pt,
                found=True,
                confidence=float(reply.get("confidence", 1.0)),
                raw=reply,
            )
        return MotorPrediction(found=False, confidence=0.0, raw=reply)


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> Tuple[int, int]:
    """Qwen2.5-VL / UI-TARS smart resize keeping dimensions divisible by ``factor`` (28)."""
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive (got {height}x{width})")
    if factor <= 0:
        raise ValueError(f"factor must be positive (got {factor})")
    if max(height, width) / float(min(height, width)) > 200.0:
        raise ValueError(f"Absolute aspect ratio must be <= 200 (got {height}x{width})")

    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / float(max_pixels))
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / (height * width))
        h_bar = max(factor, math.ceil(height / beta / factor) * factor)
        w_bar = max(factor, math.ceil(width / beta / factor) * factor)

    return int(h_bar), int(w_bar)


_ALLOWED_UITARS_FUNCS = frozenset(
    {
        "click",
        "left_double",
        "right_single",
        "drag",
        "move",
        "scroll",
        "type",
        "hotkey",
        "press",
        "wait",
        "finished",
        "call_user",
    }
)
_COORD_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _safe_eval_literal(node: ast.AST) -> Any:
    """Strictly evaluate constant/container AST nodes (NEVER calls ``eval()``)."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (str, int, float, bool, type(None))):
            return node.value
        raise ValueError(f"Unsupported constant type in UI-TARS action: {type(node.value).__name__}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _safe_eval_literal(node.operand)
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise ValueError("Unary operator only permitted on numeric literals")
        return -val if isinstance(node.op, ast.USub) else +val
    if isinstance(node, (ast.Tuple, ast.List)):
        items = [_safe_eval_literal(elt) for elt in node.elts]
        return tuple(items) if isinstance(node, ast.Tuple) else items
    raise ValueError(f"Disallowed AST node in UI-TARS expression: {type(node).__name__}")


def _extract_point_pair(value: Any) -> Optional[Tuple[float, float]]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return float(value[0]), float(value[1])
    if isinstance(value, str):
        nums = _COORD_NUM_RE.findall(value)
        if len(nums) >= 2:
            return float(nums[0]), float(nums[1])
    return None


def parse_uitars_action(text: str, *, clamp: bool = True) -> ComputerAction:
    """Safely parse a UI-TARS call expression via ``ast.parse(..., mode='eval')``.

    Strictly rejects arbitrary function names, attribute access, subscripts,
    comprehensions, and non-literal arguments so untrusted VLM text can never
    execute code.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Empty UI-TARS action string")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Malformed UI-TARS action syntax: {cleaned!r}") from exc

    call = tree.body
    if not isinstance(call, ast.Call):
        raise ValueError(f"Expected function call in UI-TARS action, got {type(call).__name__}")
    if not isinstance(call.func, ast.Name):
        raise ValueError("Attribute/dynamic callables are forbidden in UI-TARS actions")

    func_name = call.func.id
    if func_name not in _ALLOWED_UITARS_FUNCS:
        raise ValueError(f"Unsupported UI-TARS action function: {func_name!r}")

    pos_args = [_safe_eval_literal(arg) for arg in call.args]
    kw_args: Dict[str, Any] = {}
    for kw in call.keywords:
        if kw.arg is None:
            raise ValueError("**kwargs unpacking is forbidden in UI-TARS actions")
        kw_args[kw.arg] = _safe_eval_literal(kw.value)

    verb_map = {
        "left_double": "double_click",
        "right_single": "right_click",
        "finished": "stop",
        "call_user": "confirm",
    }
    verb = verb_map.get(func_name, func_name)

    point: Optional[NormPoint] = None
    end_point: Optional[NormPoint] = None
    raw_point: Optional[Tuple[float, float]] = None
    raw_end_point: Optional[Tuple[float, float]] = None
    start_raw = kw_args.get("start_box") or kw_args.get("point") or (pos_args[0] if pos_args else None)
    if start_raw is not None:
        pair = _extract_point_pair(start_raw)
        if pair is not None:
            raw_point = pair
            pt = NormPoint(x=pair[0], y=pair[1])
            point = pt.clamped() if clamp else pt
    end_raw = kw_args.get("end_box") or kw_args.get("end_point")
    if end_raw is not None:
        pair = _extract_point_pair(end_raw)
        if pair is not None:
            raw_end_point = pair
            ept = NormPoint(x=pair[0], y=pair[1])
            end_point = ept.clamped() if clamp else ept

    text_val = str(kw_args.get("content", kw_args.get("text", "")))
    key_val = str(kw_args.get("key", ""))
    keys_val: Tuple[str, ...] = ()
    if func_name == "hotkey" and key_val:
        keys_val = tuple(k.strip() for k in re.split(r"[\s+]+", key_val) if k.strip())

    delta_y = 0
    direction = str(kw_args.get("direction", "")).lower()
    if direction == "down":
        delta_y = -300
    elif direction == "up":
        delta_y = 300

    meta: Dict[str, Any] = {"source": "ui_tars", "raw": cleaned, "kwargs": kw_args}
    if raw_point is not None:
        meta["raw_point"] = raw_point
    if raw_end_point is not None:
        meta["raw_end_point"] = raw_end_point

    return ComputerAction(
        verb=verb,
        point=point,
        end_point=end_point,
        text=text_val,
        key=key_val,
        keys=keys_val,
        delta_y=delta_y,
        metadata=meta,
    )


class UITarsMotorAdapter:
    """UI-TARS motor adapter with Qwen2.5-VL ``smart_resize`` and safe AST parsing."""

    IMAGE_FACTOR = IMAGE_FACTOR

    def __init__(
        self,
        predict_fn: Optional[Callable[[str, FrameEnvelope, Tuple[int, int]], str]] = None,
        *,
        coordinate_mode: str = "auto",
    ) -> None:
        mode = str(coordinate_mode or "auto").strip().lower()
        if mode not in ("auto", "normalized", "absolute"):
            raise ValueError(
                f"coordinate_mode must be 'auto', 'normalized', or 'absolute' (got {coordinate_mode!r})"
            )
        self._predict_fn = predict_fn
        self.coordinate_mode = mode

    @classmethod
    def for_ollama(
        cls,
        model: str = "qwen3-vl:8b",
        base_url: Optional[str] = None,
        num_ctx: int = 8192,
        semaphore: Any = None,
        coordinate_mode: str = "auto",
    ) -> "UITarsMotorAdapter":
        """Build a ``UITarsMotorAdapter`` backed by a local Ollama ``/api/chat`` model."""
        from ..realtime.ollama_vision import (
            DEFAULT_OLLAMA_UITARS_SYSTEM_PROMPT,
            OllamaMotorClient,
        )

        client = OllamaMotorClient(
            model=model,
            base_url=base_url,
            num_ctx=num_ctx,
            semaphore=semaphore,
            system_prompt=DEFAULT_OLLAMA_UITARS_SYSTEM_PROMPT,
        )
        return cls(predict_fn=client.predict, coordinate_mode=coordinate_mode)

    def target_dimensions(self, frame: FrameEnvelope) -> Tuple[int, int]:
        """Return ``(resized_height, resized_width)`` aligned to ``IMAGE_FACTOR=28``."""
        return smart_resize(frame.height, frame.width, factor=self.IMAGE_FACTOR)

    def locate(
        self,
        instruction: str,
        frame: FrameEnvelope,
        **kwargs: Any,
    ) -> MotorPrediction:
        resized_h, resized_w = self.target_dimensions(frame)
        resized_hw = (resized_h, resized_w)
        if self._predict_fn is None:
            return MotorPrediction(found=False, confidence=0.0, raw={"resized_hw": resized_hw})
        raw_text = self._predict_fn(instruction, frame, resized_hw)
        action = parse_uitars_action(raw_text, clamp=False)
        if action.point is None:
            return MotorPrediction(found=False, confidence=0.0, raw=raw_text)

        raw_x, raw_y = float(action.point.x), float(action.point.y)
        if raw_x < 0.0 or raw_y < 0.0 or not (math.isfinite(raw_x) and math.isfinite(raw_y)):
            return MotorPrediction(found=False, confidence=0.0, raw=raw_text)

        mode = str(kwargs.get("coordinate_mode", self.coordinate_mode) or "auto").strip().lower()
        use_absolute = mode == "absolute" or (
            mode == "auto" and (raw_x > 1000.0 or raw_y > 1000.0)
        )
        if use_absolute:
            if resized_w <= 0 or resized_h <= 0:
                return MotorPrediction(found=False, confidence=0.0, raw=raw_text)
            nx = (raw_x / float(resized_w)) * 1000.0
            ny = (raw_y / float(resized_h)) * 1000.0
            if nx > 1000.0 or ny > 1000.0:
                return MotorPrediction(found=False, confidence=0.0, raw=raw_text)
            pt = NormPoint(x=nx, y=ny).clamped()
        else:
            if raw_x > 1000.0 or raw_y > 1000.0:
                return MotorPrediction(found=False, confidence=0.0, raw=raw_text)
            pt = NormPoint(x=raw_x, y=raw_y).clamped()

        return MotorPrediction(
            point=pt,
            found=True,
            confidence=1.0,
            raw=raw_text,
        )


_HOLO_CLICK_RE = re.compile(
    r"(?:click|point|tap|move)\s*\(\s*(?:x\s*=\s*)?(-?\d+(?:\.\d+)?)\s*,\s*(?:y\s*=\s*)?(-?\d+(?:\.\d+)?)\s*\)",
    re.IGNORECASE,
)


class HoloMotorAdapter:
    """H Company Holo-3.1 / Holo4 ``[0, 1000]`` visual grounding adapter."""

    def __init__(
        self,
        predict_fn: Optional[Callable[[str, FrameEnvelope], Any]] = None,
        *,
        model: str = "holo-3.1",
    ) -> None:
        self._predict_fn = predict_fn
        self.model = str(model or "holo-3.1")
        self._deixis = DeixisMotorAdapter(coordinate_space="norm1000")

    @classmethod
    def for_ollama(
        cls,
        model: str = "holo-3.1",
        base_url: Optional[str] = None,
        num_ctx: int = 4096,
        semaphore: Any = None,
    ) -> "HoloMotorAdapter":
        """Build a ``HoloMotorAdapter`` backed by a local Ollama vision server."""
        from ..realtime.ollama_vision import OllamaMotorClient

        client = OllamaMotorClient(
            model=model,
            base_url=base_url,
            num_ctx=num_ctx,
            semaphore=semaphore,
        )
        return cls(predict_fn=client.predict, model=model)

    def parse_response(self, raw: Any, frame: FrameEnvelope) -> MotorPrediction:
        """Parse Holo ``[0, 1000]`` JSON or ``Click(x, y)`` grounding payloads."""
        if raw is None:
            return MotorPrediction(found=False, confidence=0.0, raw=raw)

        payload: Any = raw
        if isinstance(raw, str):
            stripped = raw.strip()
            if not stripped or stripped.lower() in {"not_found", "none", "null", "refused"}:
                return MotorPrediction(found=False, confidence=0.0, raw=raw)
            parsed = first_json(stripped)
            if parsed is not None:
                payload = parsed
            else:
                match = _HOLO_CLICK_RE.search(stripped)
                if match:
                    px = float(match.group(1))
                    py = float(match.group(2))
                    if 0.0 <= px <= 1000.0 and 0.0 <= py <= 1000.0:
                        return MotorPrediction(
                            point=NormPoint(x=px, y=py),
                            found=True,
                            confidence=1.0,
                            raw=raw,
                        )
                return MotorPrediction(found=False, confidence=0.0, raw=raw)

        if isinstance(payload, Mapping) and "coordinates" in payload and "point" not in payload:
            remapped = dict(payload)
            remapped["point"] = remapped["coordinates"]
            pred = self._deixis.parse_response(remapped, frame)
            return MotorPrediction(
                point=pred.point,
                rect=pred.rect,
                found=pred.found,
                confidence=pred.confidence,
                raw=raw,
            )

        pred = self._deixis.parse_response(payload, frame)
        return MotorPrediction(
            point=pred.point,
            rect=pred.rect,
            found=pred.found,
            confidence=pred.confidence,
            raw=raw,
        )

    def locate(
        self,
        instruction: str,
        frame: FrameEnvelope,
        **kwargs: Any,
    ) -> MotorPrediction:
        if self._predict_fn is None:
            return MotorPrediction(found=False, confidence=0.0, raw={"status": "not_found"})
        raw = self._predict_fn(instruction, frame)
        return self.parse_response(raw, frame)


__all__ = [
    "IMAGE_FACTOR",
    "DEXTER_PROTOCOL_VERSION",
    "first_json",
    "MotorPrediction",
    "MotorAdapter",
    "DeixisMotorAdapter",
    "HoloMotorAdapter",
    "DexterWarmSession",
    "DexterWSAdapter",
    "UITarsMotorAdapter",
    "smart_resize",
    "parse_uitars_action",
    "rasterize_synthetic_cursor",
]
