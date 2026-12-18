"""Compact action-line DSL / Qwen3-VL JSON-XML parser and StreamingVLMLoop."""

from __future__ import annotations

import json
import logging
import re
import shlex
import uuid
from typing import Any, AsyncIterator, Mapping, Optional, Sequence, Tuple, Union

from praisonaiagents.computer.protocols import ActionChunk, ComputerAction, NormPoint

from ..engine.stream_guard import StreamDivergedError, StreamGuard

logger = logging.getLogger(__name__)

SUPPORTED_VERBS = frozenset(
    {
        "click",
        "double_click",
        "right_click",
        "drag",
        "move",
        "scroll",
        "type",
        "press",
        "hotkey",
        "paste",
        "launch",
        "spotlight",
        "space_left",
        "space_right",
        "wait",
        "screenshot",
        "annotate",
        "confirm",
        "stop",
        "inspect",
        "zoom",
        "circle",
        "ellipse",
        "point",
    }
)

VERB_ALIASES: dict[str, str] = {
    "left_click": "click",
    "single_click": "click",
    "middle_click": "click",
    "tap": "click",
    "left_double_click": "double_click",
    "doubleclick": "double_click",
    "left_triple_click": "double_click",
    "rightclick": "right_click",
    "context_click": "right_click",
    "mouse_move": "move",
    "move_to": "move",
    "hover": "move",
    "left_click_drag": "drag",
    "key": "press",
    "key_press": "press",
    "key_combo": "hotkey",
    "type_text": "type",
    "write": "type",
    "terminate": "stop",
    "finish": "stop",
    "finished": "stop",
    "done": "stop",
}
_VERB_ALIASES = VERB_ALIASES

_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?\s*```$", re.DOTALL)


def _is_num(token: str) -> bool:
    return bool(_NUM_RE.match(token))


def _coerce_point(coords: Any) -> Optional[NormPoint]:
    if isinstance(coords, (list, tuple)) and len(coords) >= 2:
        try:
            return NormPoint(x=float(coords[0]), y=float(coords[1])).clamped()
        except (TypeError, ValueError):
            return None
    if isinstance(coords, Mapping) and "x" in coords and "y" in coords:
        try:
            return NormPoint(x=float(coords["x"]), y=float(coords["y"])).clamped()
        except (TypeError, ValueError):
            return None
    return None


def _bbox_center(bbox: Any) -> Optional[NormPoint]:
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        try:
            x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            return NormPoint(x=(x1 + x2) / 2.0, y=(y1 + y2) / 2.0).clamped()
        except (TypeError, ValueError):
            return None
    return None


def _parse_json_action_obj(obj: Any, raw: str) -> Optional[ComputerAction]:
    """Parse Qwen3-VL ``bbox_2d``, tool-call ``arguments``, or structured ``action`` JSON."""
    if isinstance(obj, list):
        for item in obj:
            act = _parse_json_action_obj(item, raw)
            if act is not None:
                return act
        return None

    if not isinstance(obj, Mapping):
        return None

    # Unwrap {"name": "computer_use", "arguments": {...}} tool-call envelope.
    if "arguments" in obj and ("name" in obj or "function" in obj):
        args_val = obj["arguments"]
        if isinstance(args_val, str):
            try:
                args_val = json.loads(args_val)
            except json.JSONDecodeError:
                return None
        if isinstance(args_val, Mapping):
            inner = dict(args_val)
            if "action" not in inner and "bbox_2d" not in inner:
                fn_name = str(obj.get("name", "")).strip().lower()
                mapped_fn = _VERB_ALIASES.get(fn_name, fn_name)
                if mapped_fn in SUPPORTED_VERBS:
                    inner["action"] = mapped_fn
            act = _parse_json_action_obj(inner, raw)
            if act is not None:
                act.metadata.setdefault("tool_name", str(obj.get("name", "")))
                return act
        return None

    # Qwen3-VL grounding format: {"bbox_2d": [x1, y1, x2, y2], "label": "..."}
    if "bbox_2d" in obj and "action" not in obj:
        center = _bbox_center(obj.get("bbox_2d"))
        if center is None:
            return None
        label = str(obj.get("label") or obj.get("text") or obj.get("text_content") or "")
        meta: dict[str, Any] = {"raw": raw, "bbox_2d": list(obj["bbox_2d"])}
        if label:
            meta["target_label"] = label
        return ComputerAction(verb="click", point=center, text=label, metadata=meta)

    raw_verb = str(obj.get("action") or obj.get("verb") or obj.get("type") or "").strip().lower()
    if not raw_verb:
        # Handle {"point": [x, y]} shorthand
        if "point" in obj or "coordinate" in obj:
            pt = _coerce_point(obj.get("point") or obj.get("coordinate"))
            if pt is not None:
                return ComputerAction(
                    verb="click",
                    point=pt,
                    text=str(obj.get("label", "")),
                    metadata={"raw": raw},
                )
        return None

    verb = _VERB_ALIASES.get(raw_verb, raw_verb)
    if verb not in SUPPORTED_VERBS:
        return None

    meta = {"raw": raw}
    if raw_verb != verb:
        meta["raw_verb"] = raw_verb
    if "label" in obj and obj["label"]:
        meta["target_label"] = str(obj["label"])

    if verb in {"stop", "screenshot", "space_left", "space_right"}:
        return ComputerAction(verb=verb, text=str(obj.get("status", "")), metadata=meta)

    if verb == "wait":
        ms_val = obj.get("duration_ms")
        if ms_val is None and "time" in obj:
            try:
                t = float(obj["time"])
                ms_val = int(t * 1000.0) if t <= 60.0 else int(t)
            except (TypeError, ValueError):
                ms_val = 500
        elif ms_val is None and "seconds" in obj:
            try:
                ms_val = int(float(obj["seconds"]) * 1000.0)
            except (TypeError, ValueError):
                ms_val = 500
        ms = int(float(ms_val)) if ms_val is not None else 500
        return ComputerAction(verb="wait", duration_ms=max(0, ms), metadata=meta)

    if verb in {"click", "double_click", "right_click", "move", "point"}:
        pt = (
            _coerce_point(obj.get("coordinate"))
            or _coerce_point(obj.get("point"))
            or _bbox_center(obj.get("bbox_2d"))
        )
        if pt is None and "x" in obj and "y" in obj:
            pt = _coerce_point({"x": obj["x"], "y": obj["y"]})
        if pt is not None:
            if "bbox_2d" in obj:
                meta["bbox_2d"] = list(obj["bbox_2d"])
            return ComputerAction(
                verb=verb,
                point=pt,
                text=str(obj.get("label") or obj.get("text") or ""),
                metadata=meta,
            )
        ref = obj.get("target_ref") or obj.get("ref")
        if ref:
            return ComputerAction(verb=verb, target_ref=str(ref), metadata=meta)
        return None

    if verb in {"inspect", "zoom"}:
        bbox = obj.get("bbox_2d") or obj.get("bbox") or obj.get("rect")
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            try:
                x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                meta["bbox"] = [x1, y1, x2, y2]
                return ComputerAction(
                    verb=verb,
                    point=NormPoint(x=x1, y=y1).clamped(),
                    end_point=NormPoint(x=x2, y=y2).clamped(),
                    metadata=meta,
                )
            except (TypeError, ValueError):
                return None
        pt = _coerce_point(obj.get("coordinate") or obj.get("point"))
        if pt is not None:
            return ComputerAction(verb=verb, point=pt, metadata=meta)
        return None

    if verb in {"circle", "ellipse"}:
        pt = _coerce_point(obj.get("coordinate") or obj.get("point")) or _bbox_center(
            obj.get("bbox_2d")
        )
        if pt is None and "x" in obj and "y" in obj:
            pt = _coerce_point({"x": obj["x"], "y": obj["y"]})
        if pt is None:
            return None
        for extra_k in ("radius", "rx", "ry", "bbox_2d"):
            if extra_k in obj:
                meta[extra_k] = obj[extra_k]
        return ComputerAction(
            verb=verb,
            point=pt,
            text=str(obj.get("label") or obj.get("text") or ""),
            metadata=meta,
        )

    if verb == "drag":
        p1 = _coerce_point(obj.get("start_coordinate") or obj.get("start") or obj.get("coordinate"))
        p2 = _coerce_point(obj.get("end_coordinate") or obj.get("end") or obj.get("coordinate2"))
        if p1 is not None and p2 is not None:
            return ComputerAction(verb="drag", point=p1, end_point=p2, metadata=meta)
        return None

    if verb == "scroll":
        dx = int(float(obj.get("delta_x", 0)))
        dy = int(float(obj.get("delta_y", 0)))
        direction = str(obj.get("direction", "")).strip().lower()
        amount = int(float(obj.get("pixels") or obj.get("amount") or 300))
        if direction == "down":
            dy = -abs(amount)
        elif direction == "up":
            dy = abs(amount)
        elif direction == "left":
            dx = -abs(amount)
        elif direction == "right":
            dx = abs(amount)
        pt = _coerce_point(obj.get("coordinate") or obj.get("point"))
        return ComputerAction(verb="scroll", point=pt, delta_x=dx, delta_y=dy, metadata=meta)

    if verb in {"type", "paste", "spotlight", "confirm"}:
        return ComputerAction(verb=verb, text=str(obj.get("text", "")), metadata=meta)

    if verb == "launch":
        app = str(obj.get("app_name") or obj.get("app") or obj.get("text") or "")
        return ComputerAction(verb="launch", app_name=app, text=app, metadata=meta)

    if verb == "press":
        key = str(obj.get("key") or obj.get("text") or "").strip().lower()
        if not key:
            keys_val = obj.get("keys")
            if isinstance(keys_val, Sequence) and not isinstance(keys_val, str) and keys_val:
                if len(keys_val) == 1:
                    key = str(keys_val[0]).strip().lower()
                else:
                    return ComputerAction(
                        verb="hotkey",
                        keys=tuple(str(k).strip().lower() for k in keys_val if str(k).strip()),
                        metadata=meta,
                    )
        if not key:
            return None
        return ComputerAction(verb="press", key=key, metadata=meta)

    if verb == "hotkey":
        keys_val = obj.get("keys") or obj.get("key")
        parts: list[str] = []
        if isinstance(keys_val, str):
            parts.extend(p.strip().lower() for p in keys_val.split("+") if p.strip())
        elif isinstance(keys_val, Sequence):
            for tok in keys_val:
                parts.extend(p.strip().lower() for p in str(tok).split("+") if p.strip())
        if not parts:
            return None
        return ComputerAction(verb="hotkey", keys=tuple(parts), metadata=meta)

    if verb == "annotate":
        pt = _coerce_point(obj.get("coordinate") or obj.get("point"))
        return ComputerAction(
            verb="annotate",
            point=pt,
            text=str(obj.get("label") or obj.get("text") or ""),
            metadata=meta,
        )

    return None


def _split_call_args(inner: str) -> list[str]:
    """Split call-style comma-separated arguments while preserving quoted commas."""
    parts: list[str] = []
    buf: list[str] = []
    quote: Optional[str] = None
    escape = False
    for ch in inner:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if ch == "\\" and quote is not None:
            buf.append(ch)
            escape = True
            continue
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == ",":
            seg = "".join(buf).strip()
            if seg:
                parts.append(seg)
            buf.clear()
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)

    tokens: list[str] = []
    for part in parts:
        try:
            tokens.extend(shlex.split(part))
        except ValueError:
            tokens.append(part)
    return tokens


def _tokenize_line(line: str) -> list[str]:
    # Support optional call-style syntax like `click(500, 300)` as well as `click 500 300`.
    stripped = line.strip()
    m = re.match(r"^([a-z_]+)\((.*)\)$", stripped)
    if m:
        verb = m.group(1)
        rest = _split_call_args(m.group(2))
        return [verb] + rest
    try:
        return shlex.split(stripped)
    except ValueError:
        return stripped.split()


def _unwrap_markup(text: str) -> str:
    """Strip markdown code fences and ``<tool_call>...</tool_call>`` XML wrappers."""
    s = (text or "").strip()
    m_fence = _CODE_FENCE_RE.match(s)
    if m_fence:
        s = m_fence.group(1).strip()
    m_tc = _TOOL_CALL_RE.search(s)
    if m_tc:
        s = m_tc.group(1).strip()
        m_inner_fence = _CODE_FENCE_RE.match(s)
        if m_inner_fence:
            s = m_inner_fence.group(1).strip()
    return s


def parse_action_line(line: str) -> Optional[ComputerAction]:
    """Parse compact DSL, Qwen3-VL ``bbox_2d``, ``<tool_call>`` XML, or JSON into ``ComputerAction``.

    Supports all 24 clean desktop verbs (including ``inspect``, ``zoom``,
    ``circle``, ``ellipse``, ``point``), ``left_click`` aliases, Qwen3-VL
    ``bbox_2d`` JSON/lists, ``{"name": "computer_use", "arguments": ...}``,
    ``<tool_call>...</tool_call>``, and markdown code-fenced JSON.
    """
    cleaned = (line or "").strip()
    if not cleaned or cleaned.startswith("#"):
        return None

    unwrapped = _unwrap_markup(cleaned)
    if not unwrapped or unwrapped.startswith("#"):
        return None

    # JSON / Qwen3-VL / tool_call fast-path
    if unwrapped[0] in ("{", "["):
        try:
            parsed_json = json.loads(unwrapped)
        except json.JSONDecodeError:
            parsed_json = None
        if parsed_json is not None:
            act = _parse_json_action_obj(parsed_json, cleaned)
            if act is not None:
                return act

    tokens = _tokenize_line(unwrapped)
    if not tokens:
        return None

    raw_verb = tokens[0].lower()
    verb = _VERB_ALIASES.get(raw_verb, raw_verb)
    args = tokens[1:]
    if verb not in SUPPORTED_VERBS:
        return None

    meta: dict[str, Any] = {"raw": cleaned}
    if raw_verb != verb:
        meta["raw_verb"] = raw_verb

    if verb in {"stop", "screenshot", "space_left", "space_right"}:
        return ComputerAction(verb=verb, metadata=meta)

    if verb == "wait":
        ms = int(float(args[0])) if args and _is_num(args[0]) else 500
        return ComputerAction(verb="wait", duration_ms=max(0, ms), metadata=meta)

    if verb in {"click", "double_click", "right_click", "move", "point"}:
        if len(args) >= 2 and _is_num(args[0]) and _is_num(args[1]):
            pt = NormPoint(x=float(args[0]), y=float(args[1])).clamped()
            label = " ".join(args[2:]) if len(args) > 2 else ""
            return ComputerAction(verb=verb, point=pt, text=label, metadata=meta)
        if args and (args[0].startswith("ref=") or args[0].startswith("@")):
            ref = args[0].split("=", 1)[1] if args[0].startswith("ref=") else args[0]
            return ComputerAction(verb=verb, target_ref=ref, metadata=meta)
        return None

    if verb in {"inspect", "zoom"}:
        nums = [float(tok) for tok in args if _is_num(tok)]
        if len(nums) >= 4:
            meta["bbox"] = nums[:4]
            return ComputerAction(
                verb=verb,
                point=NormPoint(x=nums[0], y=nums[1]).clamped(),
                end_point=NormPoint(x=nums[2], y=nums[3]).clamped(),
                metadata=meta,
            )
        if len(nums) >= 2:
            return ComputerAction(
                verb=verb,
                point=NormPoint(x=nums[0], y=nums[1]).clamped(),
                metadata=meta,
            )
        return None

    if verb == "circle":
        if len(args) >= 2 and _is_num(args[0]) and _is_num(args[1]):
            pt = NormPoint(x=float(args[0]), y=float(args[1])).clamped()
            rest_idx = 2
            if len(args) >= 3 and _is_num(args[2]):
                meta["radius"] = float(args[2])
                rest_idx = 3
            label = " ".join(args[rest_idx:]) if len(args) > rest_idx else ""
            return ComputerAction(verb="circle", point=pt, text=label, metadata=meta)
        return None

    if verb == "ellipse":
        if len(args) >= 2 and _is_num(args[0]) and _is_num(args[1]):
            pt = NormPoint(x=float(args[0]), y=float(args[1])).clamped()
            rest_idx = 2
            if len(args) >= 4 and _is_num(args[2]) and _is_num(args[3]):
                meta["rx"] = float(args[2])
                meta["ry"] = float(args[3])
                rest_idx = 4
            label = " ".join(args[rest_idx:]) if len(args) > rest_idx else ""
            return ComputerAction(verb="ellipse", point=pt, text=label, metadata=meta)
        return None

    if verb == "drag":
        nums = [float(tok) for tok in args if _is_num(tok)]
        if len(nums) >= 4:
            return ComputerAction(
                verb="drag",
                point=NormPoint(x=nums[0], y=nums[1]).clamped(),
                end_point=NormPoint(x=nums[2], y=nums[3]).clamped(),
                metadata=meta,
            )
        return None

    if verb == "scroll":
        dx, dy = 0, 0
        if len(args) >= 2 and _is_num(args[0]) and _is_num(args[1]):
            dx, dy = int(float(args[0])), int(float(args[1]))
        elif args:
            direction = args[0].lower()
            amount = int(float(args[1])) if len(args) >= 2 and _is_num(args[1]) else 300
            if direction == "down":
                dy = -amount
            elif direction == "up":
                dy = amount
            elif direction == "left":
                dx = -amount
            elif direction == "right":
                dx = amount
            elif _is_num(direction):
                dy = int(float(direction))
        return ComputerAction(verb="scroll", delta_x=dx, delta_y=dy, metadata=meta)

    if verb in {"type", "paste", "spotlight", "confirm"}:
        text = " ".join(args)
        return ComputerAction(verb=verb, text=text, metadata=meta)

    if verb == "launch":
        app = " ".join(args)
        return ComputerAction(verb="launch", app_name=app, text=app, metadata=meta)

    if verb == "press":
        key = args[0].lower() if args else ""
        if not key:
            return None
        return ComputerAction(verb="press", key=key, metadata=meta)

    if verb == "hotkey":
        if not args:
            return None
        parts: list[str] = []
        for tok in args:
            parts.extend(p.strip().lower() for p in tok.split("+") if p.strip())
        if not parts:
            return None
        return ComputerAction(verb="hotkey", keys=tuple(parts), metadata=meta)

    if verb == "annotate":
        if len(args) >= 2 and _is_num(args[0]) and _is_num(args[1]):
            pt = NormPoint(x=float(args[0]), y=float(args[1])).clamped()
            label = " ".join(args[2:])
            return ComputerAction(verb="annotate", point=pt, text=label, metadata=meta)
        return ComputerAction(verb="annotate", text=" ".join(args), metadata=meta)

    return None


StreamItem = Union[str, Tuple[int, str], Tuple[int, int, str]]


class StreamingVLMLoop:
    """Turns any async token stream into verified incremental :class:`ActionChunk`s.

    Works identically across LiteLLM, OpenAI, Anthropic, DeepSeek, Ollama, and
    MLX streams by wrapping :class:`StreamGuard` and :func:`parse_action_line`.
    """

    def __init__(
        self,
        *,
        max_pending: int = 256,
        stream_guard: Optional[StreamGuard] = None,
    ) -> None:
        self.stream_guard = stream_guard or StreamGuard(max_pending=max_pending)
        self._cancelled: bool = False

    def cancel(self) -> None:
        """Cancel the active streaming loop (emits a ``cancelled`` chunk)."""
        self._cancelled = True

    def reset(self) -> None:
        self._cancelled = False
        self.stream_guard.reset()

    async def stream_actions(
        self,
        token_stream: AsyncIterator[StreamItem],
    ) -> AsyncIterator[ActionChunk]:
        """Yield ``begin`` / ``delta`` / ``ready`` / ``cancelled`` :class:`ActionChunk`s."""
        self.reset()
        current_id: Optional[str] = None
        block_buf: list[str] = []
        in_block: Optional[str] = None  # "tool_call" | "fence" | "json" | None

        async for item in token_stream:
            if self._cancelled:
                yield ActionChunk(
                    action_id=current_id or f"act-{uuid.uuid4().hex[:8]}",
                    state="cancelled",
                )
                return

            attempt: Optional[int] = None
            offset: Optional[int] = None
            if isinstance(item, tuple):
                if len(item) == 2:
                    attempt, text_chunk = int(item[0]), str(item[1])
                else:
                    attempt, offset, text_chunk = int(item[0]), int(item[1]), str(item[2])
            else:
                text_chunk = str(item)

            if not text_chunk:
                continue

            try:
                completed_lines = self.stream_guard.feed(
                    text_chunk,
                    attempt=attempt,
                    offset=offset,
                )
            except StreamDivergedError as exc:
                logger.warning("StreamingVLMLoop aborted on diverged retry: %s", exc)
                yield ActionChunk(
                    action_id=current_id or f"act-{uuid.uuid4().hex[:8]}",
                    state="cancelled",
                    delta=str(exc),
                )
                raise

            if current_id is None:
                current_id = f"act-{uuid.uuid4().hex[:8]}"
                yield ActionChunk(action_id=current_id, state="begin")

            yield ActionChunk(action_id=current_id, state="delta", delta=text_chunk)

            for line in completed_lines:
                stripped = line.strip()
                action: Optional[ComputerAction] = None
                if in_block is not None:
                    block_buf.append(line)
                    closed = (
                        (in_block == "tool_call" and "</tool_call>" in stripped.lower())
                        or (in_block == "fence" and stripped == "```")
                        or (in_block == "json" and stripped.endswith(("}", "]")))
                    )
                    if closed:
                        action = parse_action_line("\n".join(block_buf))
                        block_buf.clear()
                        in_block = None
                else:
                    action = parse_action_line(line)
                    if action is None:
                        if "<tool_call>" in stripped.lower() and "</tool_call>" not in stripped.lower():
                            in_block = "tool_call"
                            block_buf = [line]
                        elif stripped.startswith("```") and not stripped.endswith("```"):
                            in_block = "fence"
                            block_buf = [line]
                        elif stripped in ("{", "["):
                            in_block = "json"
                            block_buf = [line]

                if action is not None:
                    if current_id is None:
                        current_id = f"act-{uuid.uuid4().hex[:8]}"
                        yield ActionChunk(action_id=current_id, state="begin")
                    yield ActionChunk(
                        action_id=current_id,
                        state="ready",
                        verb=action.verb,
                        action=action,
                    )
                    current_id = None

        if self._cancelled:
            yield ActionChunk(
                action_id=current_id or f"act-{uuid.uuid4().hex[:8]}",
                state="cancelled",
            )
            return

        for tail_line in self.stream_guard.flush():
            if in_block is not None:
                block_buf.append(tail_line)
                continue
            action = parse_action_line(tail_line)
            if action is not None:
                if current_id is None:
                    current_id = f"act-{uuid.uuid4().hex[:8]}"
                    yield ActionChunk(action_id=current_id, state="begin")
                yield ActionChunk(
                    action_id=current_id,
                    state="ready",
                    verb=action.verb,
                    action=action,
                )
                current_id = None

        if block_buf:
            action = parse_action_line("\n".join(block_buf))
            if action is not None:
                if current_id is None:
                    current_id = f"act-{uuid.uuid4().hex[:8]}"
                    yield ActionChunk(action_id=current_id, state="begin")
                yield ActionChunk(
                    action_id=current_id,
                    state="ready",
                    verb=action.verb,
                    action=action,
                )


__all__ = [
    "SUPPORTED_VERBS",
    "VERB_ALIASES",
    "parse_action_line",
    "StreamingVLMLoop",
]
