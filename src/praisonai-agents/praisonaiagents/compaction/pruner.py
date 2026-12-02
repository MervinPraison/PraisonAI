"""
Default model-free tool-result pruner for ContextCompactor.

Implements ``ToolResultPrunerProtocol`` with deterministic head+tail slicing
so oversized tool outputs are trimmed *before* LLM summarization without
external dependencies or model calls.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple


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

    def __init__(self, head_ratio: float = 0.75):
        if not 0.0 <= head_ratio <= 1.0:
            raise ValueError("head_ratio must be between 0.0 and 1.0")
        self.head_ratio = head_ratio

    def prune(
        self,
        messages: List[Dict[str, Any]],
        max_tool_result_size: int = 500,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Prune oversized ``role == 'tool'`` message payloads in *messages*.

        Non-tool messages and tool messages within budget are returned as-is
        without mutating caller dictionaries.
        """
        if not messages or max_tool_result_size <= 0:
            return list(messages), 0

        out: List[Dict[str, Any]] = []
        pruned_count = 0

        for msg in messages:
            if msg.get("role") != "tool":
                out.append(msg)
                continue

            content = msg.get("content")
            if isinstance(content, str):
                new_text, changed = _prune_text(content, max_tool_result_size, self.head_ratio)
                if changed:
                    pruned_count += 1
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

                pruned_count += 1
                out.append({**msg, "content": new_blocks})
                continue

            out.append(msg)

        return out, pruned_count
