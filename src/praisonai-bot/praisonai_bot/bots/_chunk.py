"""
Markdown-aware message chunking for PraisonAI bots.

Splits long bot responses at paragraph boundaries while preserving
code fences and markdown structure.  Inspired by OpenClaw's chunk.ts
but kept minimal (~120 lines).

Usage::

    from praisonai_bot.bots._chunk import chunk_message

    chunks = chunk_message(text, max_length=4096, preserve_fences=True)
    for chunk in chunks:
        await bot.send_message(channel_id, chunk)
"""

from __future__ import annotations

import re
from typing import List, Tuple

# A code fence line: the backticks, then the language hint (empty on a close).
_FENCE_LINE = re.compile(r"\s*(`{3,})([^`]*)$")


def _calculate_length(text: str, unit: str = "codepoints") -> int:
    """Calculate text length based on the specified unit.
    
    Args:
        text: The text to measure
        unit: "codepoints" (default) or "utf16"
        
    Returns:
        Length of text in the specified unit
    """
    if unit == "utf16":
        # UTF-16 length (used by Telegram)
        return len(text.encode('utf-16-le')) // 2
    else:
        # Default to codepoints (regular Python len)
        return len(text)


def chunk_message(
    text: str,
    max_length: int = 4096,
    preserve_fences: bool = True,
    length_unit: str = "codepoints",
) -> List[str]:
    """Split *text* into chunks of at most *max_length* characters.

    Splitting strategy (in priority order):
    1. **Paragraph boundaries** (blank lines ``\\n\\n``)
    2. **Sentence boundaries** (``. `` followed by uppercase or newline)
    3. **Hard split** at *max_length* (last resort)

    When *preserve_fences* is True, code fence blocks are never split
    even if they exceed *max_length*.

    Args:
        text: The message text to split.
        max_length: Maximum characters per chunk.
        preserve_fences: Keep code fences intact (default True).
        length_unit: Unit for length calculation ("codepoints" or "utf16").

    Returns:
        List of text chunks.
    """
    if not text:
        return [""]

    if _calculate_length(text, length_unit) <= max_length:
        return [text]

    chunks: List[str] = []
    current = ""

    for separator, para in _split_blocks(text, preserve_fences):
        candidate = (current + separator + para) if current else para

        # If the candidate is small enough, accumulate
        if _calculate_length(candidate, length_unit) <= max_length:
            current = candidate
            continue

        # Candidate too long — flush current first
        if current:
            chunks.append(current.strip())
            current = ""

        # Now handle the paragraph itself
        if _calculate_length(para, length_unit) <= max_length:
            current = para
        elif preserve_fences and _is_fence_block(para):
            # Code fence block — keep intact even if over limit
            chunks.append(para.strip())
        else:
            # Paragraph too long — split at sentences or hard-split
            sub_chunks = _split_long_paragraph(para, max_length, length_unit)
            chunks.extend(sub_chunks[:-1])
            current = sub_chunks[-1] if sub_chunks else ""

    if current.strip():
        chunks.append(current.strip())

    return chunks if chunks else [""]


def _split_blocks(text: str, preserve_fences: bool) -> List[Tuple[str, str]]:
    """Split *text* into ``(separator, block)`` pairs.

    A block is a paragraph or, when *preserve_fences* is True, a whole code
    fence including any blank lines inside it. ``separator`` holds the newlines
    between the previous block and this one.
    """
    blocks: List[Tuple[str, str]] = []
    lines: List[str] = []
    separator = ""
    fence = ""  # Backticks that opened the current fence, "" outside one.

    for line in text.split("\n"):
        marker = _FENCE_LINE.match(line) if preserve_fences and not fence else None
        opens = marker is not None
        if lines and (opens or (not line and not fence)):
            blocks.append((separator, "\n".join(lines)))
            lines, separator = [], "\n"
        if not line and not fence:
            separator += "\n"
            continue
        lines.append(line)
        if opens:
            fence = marker.group(1)
        elif fence and _closes_fence(line, fence):
            blocks.append((separator, "\n".join(lines)))
            lines, separator, fence = [], "\n", ""

    if lines:
        blocks.append((separator, "\n".join(lines)))
    return blocks


def _closes_fence(line: str, fence: str) -> bool:
    """True if *line* closes a fence opened with the backticks in *fence*."""
    marker = _FENCE_LINE.match(line)
    return bool(marker and len(marker.group(1)) >= len(fence) and not marker.group(2).strip())


def enforce_hard_cap(
    chunks: List[str],
    max_length: int,
    length_unit: str = "codepoints",
) -> List[str]:
    """Guarantee every chunk fits within *max_length*.

    ``chunk_message`` intentionally emits an over-cap chunk when a single code
    fence exceeds *max_length* (``preserve_fences``). No platform client splits
    an oversized payload, so sending such a chunk raises "message too long" and
    the whole reply is lost. Callers apply this final pass so delivery always
    succeeds: any over-cap chunk is hard-split, and a split fence has its
    ``` markers re-balanced so each piece stays valid markdown (Issue #4319).

    Returns:
        A list of chunks each at most *max_length* long.
    """
    result: List[str] = []
    for chunk in chunks:
        if _calculate_length(chunk, length_unit) <= max_length:
            result.append(chunk)
            continue

        if _is_pure_fence_block(chunk):
            result.extend(_split_fence_block(chunk, max_length, length_unit))
        else:
            result.extend(_split_long_paragraph(chunk, max_length, length_unit))
    return result


def _split_fence_block(
    text: str, max_length: int, length_unit: str = "codepoints"
) -> List[str]:
    """Hard-split an over-cap code fence, re-balancing ``` on each piece.

    Only ever called on a *pure* fence block (see ``_is_pure_fence_block``):
    a single opening fence, an optional trailing close, and no close in between.
    Wrapping the body in a fresh fence per piece is therefore safe and
    never turns prose into code (Issue #4319).
    """
    lines = text.strip().split("\n")
    # Opening fence line carries the optional language hint (e.g. ```python).
    opener = _FENCE_LINE.match(lines[0])
    fence = opener.group(1) if opener else "```"
    reopen = fence + (opener.group(2).strip() if opener else "")

    # Reserve room for the wrapping fences on each emitted piece.
    inner_cap = max_length - _calculate_length(f"{reopen}\n\n{fence}", length_unit)
    if inner_cap < 1:
        # The opening line alone fills the cap, so it cannot be repeated.
        return _split_long_paragraph(text, max_length, length_unit)

    # Body excludes the opening fence and a trailing closing fence if present.
    body_lines = lines[1:]
    if body_lines and _closes_fence(body_lines[-1], fence):
        body_lines = body_lines[:-1]
    body = "\n".join(body_lines)

    pieces = _split_lines(body, inner_cap, length_unit)
    return [f"{reopen}\n{piece}\n{fence}" for piece in pieces if piece]


def _split_lines(text: str, max_length: int, length_unit: str = "codepoints") -> List[str]:
    """Split at line ends, so code keeps its newlines and indentation."""
    chunks: List[str] = []
    current: List[str] = []
    for line in text.split("\n"):
        if current and _calculate_length("\n".join([*current, line]), length_unit) > max_length:
            chunks.append("\n".join(current))
            current = []
        if _calculate_length(line, length_unit) > max_length:
            chunks.extend(_hard_split(line, max_length, length_unit))
        else:
            current.append(line)
    if current:
        chunks.append("\n".join(current))
    return chunks


def _is_fence_block(text: str) -> bool:
    """Check if text starts with a code fence marker."""
    stripped = text.strip()
    return stripped.startswith("```")


def _is_pure_fence_block(text: str) -> bool:
    """True only for a single, self-contained code fence.

    A pure fence opens on its first line and is closed on its last line or not
    at all. Shorter or labelled fence lines inside it are code. Mixed content —
    a closed fence followed by prose, or multiple fences — is NOT pure: wrapping
    it in a fresh fence would render prose as code and corrupt the reply. Such
    chunks are hard-split as plain text instead (Issue #4319).
    """
    lines = text.strip().split("\n")
    opener = _FENCE_LINE.match(lines[0])
    if not opener:
        return False
    return not any(_closes_fence(line, opener.group(1)) for line in lines[1:-1])


def _split_long_paragraph(text: str, max_length: int, length_unit: str = "codepoints") -> List[str]:
    """Split a long paragraph at sentence boundaries, then hard-split."""
    # Try sentence boundaries first
    sentences = re.split(r"(?<=[.!?])\s+", text)

    if len(sentences) > 1:
        chunks: List[str] = []
        current = ""
        for sentence in sentences:
            candidate = (current + " " + sentence) if current else sentence
            if _calculate_length(candidate, length_unit) <= max_length:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())
                if _calculate_length(sentence, length_unit) <= max_length:
                    current = sentence
                else:
                    # Sentence itself too long — hard split
                    chunks.extend(_hard_split(sentence, max_length, length_unit))
                    current = ""
        if current.strip():
            chunks.append(current.strip())
        return chunks if chunks else [""]

    # No sentence boundaries — hard split
    return _hard_split(text, max_length, length_unit)


def _hard_split(text: str, max_length: int, length_unit: str = "codepoints") -> List[str]:
    """Last-resort character-level split."""
    if length_unit == "utf16":
        # For UTF-16, we need to be more careful about splitting
        chunks = []
        start = 0
        while start < len(text):
            # Find the longest substring that fits
            end = start + max_length
            while end > start:
                chunk = text[start:end]
                if _calculate_length(chunk, length_unit) <= max_length:
                    chunks.append(chunk)
                    start = end
                    break
                end -= 1
            else:
                # Single character exceeds limit (shouldn't happen)
                chunks.append(text[start:start+1])
                start += 1
        return chunks
    else:
        # Simple codepoint split
        return [text[i:i + max_length] for i in range(0, len(text), max_length)]
