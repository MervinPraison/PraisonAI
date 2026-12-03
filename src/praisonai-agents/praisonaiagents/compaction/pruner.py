"""
Default model-free tool-result pruner for ContextCompactor.

Implements ``ToolResultPrunerProtocol`` with deterministic head+tail slicing
so oversized tool outputs are trimmed *before* LLM summarization without
external dependencies or model calls.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..context.tokens import _INLINE_IMAGE_TYPES


def _is_image_block(block: Any) -> bool:
    """Return True if *block* is an inline multimodal image payload."""
    return isinstance(block, dict) and block.get("type") in _INLINE_IMAGE_TYPES


def _image_offload_placeholder(block: Dict[str, Any]) -> Dict[str, str]:
    """Replace an inline image block with a compact text placeholder."""
    ref = block.get("path") or block.get("filename")
    if isinstance(ref, str) and ref.strip():
        return {"type": "text", "text": f"[image offloaded: {ref.strip()}]"}
    return {"type": "text", "text": "[image offloaded]"}


def _prune_text(text: str, max_size: int, head_ratio: float = 0.75) -> Tuple[str, bool]:
    """Trim *text* to at most *max_size* characters, preserving head and tail."""
    total = len(text)
    if total <= max_size:
        return text, False

    marker_template = "\n... [pruned {omitted} chars] ...\n"
    # Reserve space for the marker; fall back to hard slice for tiny budgets.
    est_marker = len(marker_template.format(omitted=total))
    available = max_size - est_marker
    if available < 16:
        return text[:max_size], True

    head_len = max(1, int(available * head_ratio))
    tail_len = max(0, available - head_len)
    omitted = total - head_len - tail_len
    if omitted <= 0:
        return text, False

    marker = marker_template.format(omitted=omitted)
    head = text[:head_len]
    tail = text[-tail_len:] if tail_len > 0 else ""
    return f"{head}{marker}{tail}", True


class DefaultToolResultPruner:
    """Deterministic, model-free head+tail implementation of ``ToolResultPrunerProtocol``."""

    def __init__(self, head_ratio: float = 0.75, max_inline_images: Optional[int] = None):
        if not 0.0 <= head_ratio <= 1.0:
            raise ValueError("head_ratio must be between 0.0 and 1.0")
        if max_inline_images is not None and max_inline_images < 0:
            raise ValueError("max_inline_images must be >= 0")
        self.head_ratio = head_ratio
        self.max_inline_images = max_inline_images

    def prune(
        self,
        messages: List[Dict[str, Any]],
        max_tool_result_size: int = 500,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Prune oversized ``role == 'tool'`` payloads and optionally offload older inline images.

        Image replacement runs before tool-text budgeting so placeholder text
        introduced into tool results stays within ``max_tool_result_size``.
        Caller dictionaries are never mutated.
        """
        if not messages or (max_tool_result_size <= 0 and self.max_inline_images is None):
            return list(messages), 0

        working: List[Dict[str, Any]] = list(messages)
        pruned_indices: set[int] = set()

        # 1. Offload older inline images before applying tool-text budgets.
        if self.max_inline_images is not None:
            image_positions: List[Tuple[int, int]] = []
            for msg_idx, msg in enumerate(working):
                content = msg.get("content")
                if isinstance(content, list):
                    for block_idx, block in enumerate(content):
                        if _is_image_block(block):
                            image_positions.append((msg_idx, block_idx))

            overflow = len(image_positions) - self.max_inline_images
            if overflow > 0:
                to_offload: Dict[int, set[int]] = {}
                for msg_idx, block_idx in image_positions[:overflow]:
                    to_offload.setdefault(msg_idx, set()).add(block_idx)
                for msg_idx, block_idxs in to_offload.items():
                    msg = working[msg_idx]
                    blocks = [
                        _image_offload_placeholder(block) if idx in block_idxs else block
                        for idx, block in enumerate(msg["content"])
                    ]
                    working[msg_idx] = {**msg, "content": blocks}
                    pruned_indices.add(msg_idx)

        if max_tool_result_size <= 0:
            return working, len(pruned_indices)

        # 2. Prune oversized role == 'tool' text payloads.
        out: List[Dict[str, Any]] = []
        for msg_idx, msg in enumerate(working):
            if msg.get("role") != "tool":
                out.append(msg)
                continue

            content = msg.get("content")
            if isinstance(content, str):
                new_text, changed = _prune_text(content, max_tool_result_size, self.head_ratio)
                if changed:
                    pruned_indices.add(msg_idx)
                    out.append({**msg, "content": new_text})
                else:
                    out.append(msg)
                continue

            if isinstance(content, list):
                text_total = sum(
                    len(b.get("text", ""))
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
                )
                if text_total <= max_tool_result_size:
                    out.append(msg)
                    continue

                # Allocate integer shares from cumulative lengths so rounding
                # cannot exceed the per-result budget across many tiny blocks.
                seen = allocated = 0
                new_blocks: List[Any] = []
                for block in content:
                    if (
                        isinstance(block, dict)
                        and block.get("type") == "text"
                        and isinstance(block.get("text"), str)
                    ):
                        raw = block["text"]
                        seen += len(raw)
                        total_share = max_tool_result_size * seen // text_total
                        text, changed = _prune_text(raw, total_share - allocated, self.head_ratio)
                        allocated = total_share
                        if changed:
                            block = {**block, "text": text}
                    new_blocks.append(block)

                pruned_indices.add(msg_idx)
                out.append({**msg, "content": new_blocks})
                continue

            out.append(msg)

        return out, len(pruned_indices)
