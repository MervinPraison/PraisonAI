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
from typing import Any, List, Optional, Tuple

# The indentation and list markers that a line starts with.
_LINE_PREFIX = re.compile(r"(?:\s|[-*+]\s|\d{1,9}[.)]\s)*")
# A code fence line: that prefix, the backticks, then the language hint (empty
# on a close).
_FENCE_LINE = re.compile(rf"({_LINE_PREFIX.pattern})(`{{3,}})([^`]*)$")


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
            # Code fence block — keep intact even if over limit. The indentation
            # stays, because enforce_hard_cap needs it to find the closing fence.
            chunks.append(para.rstrip())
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
    fence = None  # Match of the line that opened the current fence.
    column = 0  # Where the content of the current list item starts.

    for line in text.split("\n"):
        if line and not fence:
            column = _list_column(line, column)
        opener = _FENCE_LINE.match(line) if preserve_fences and not fence else None
        if lines and (opener or (not line and not fence)):
            blocks.append((separator, "\n".join(lines)))
            lines, separator = [], "\n"
        if not line and not fence:
            separator += "\n"
            continue
        lines.append(line)
        if opener:
            fence = opener
        elif fence and _closes_fence(line, fence, column):
            blocks.append((separator, "\n".join(lines)))
            lines, separator, fence = [], "\n", None

    if lines:
        blocks.append((separator, "\n".join(lines)))
    return blocks


def _list_column(line: str, column: int = 0) -> int:
    """Column where the content of the list item that holds *line* starts.

    *column* is the value for the line before. It is 0 outside a list.
    """
    prefix = _LINE_PREFIX.match(line).group()
    width = len(prefix.expandtabs(4))
    return width if prefix.strip() else min(column, width)


def _closes_fence(line: str, opener: re.Match, column: int) -> bool:
    """True if *line* closes the fence that *opener* (a ``_FENCE_LINE`` match) began.

    As in CommonMark, a line indented more than three spaces is code. In a list
    item the spaces count from *column*, where the content of the item starts.
    """
    close = _FENCE_LINE.match(line)
    if not close or close.group(1).strip() or close.group(3).strip():
        return False
    indent, opener_indent = (len(m.group(1).expandtabs(4)) for m in (close, opener))
    return indent <= max(column + 3, opener_indent) and len(close.group(2)) >= len(opener.group(2))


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
    lines = text.strip("\n").rstrip().split("\n")
    # Opening fence line carries the optional language hint (e.g. ```python).
    opener = _FENCE_LINE.match(lines[0])
    if not opener:
        return _split_long_paragraph(text, max_length, length_unit)
    marker = opener.group(1).lstrip()  # "- " for a fence on a list item's line.
    width = len(marker.expandtabs(4))
    fence = opener.group(2)
    reopen = fence + opener.group(3).strip()

    # Reserve room for the wrapping fences on each emitted piece.
    wrapper = f"{marker}{reopen}\n\n{' ' * width}{fence}"
    inner_cap = max_length - _calculate_length(wrapper, length_unit)
    if inner_cap < 1:
        # The opening line alone fills the cap, so it cannot be repeated.
        return _split_long_paragraph(text, max_length, length_unit)

    # Body excludes the opening fence and a trailing closing fence if present.
    body_lines = lines[1:]
    indent = len(opener.group(1).expandtabs(4))
    if body_lines and _closes_fence(body_lines[-1], opener, indent):
        body_lines = body_lines[:-1]
    # As in Markdown, code indented along with its fence loses that indentation.
    # The first piece keeps the marker's width, because it stays in the list.
    body = "\n".join(_dedent(_expand_indent(line, indent), indent - width) for line in body_lines)

    # An all-blank block still gives one piece to send.
    pieces = _split_lines(body if body.strip() else "", inner_cap, length_unit, width)
    blocks = [f"{reopen}\n{piece}\n{fence}" for piece in pieces]
    if marker:
        blocks[0] = f"{marker}{reopen}\n{pieces[0]}\n{' ' * width}{fence}"
    if any(_calculate_length(block, length_unit) > max_length for block in blocks):
        # One character can take two UTF-16 units where only one is left.
        return _split_long_paragraph(text, max_length, length_unit)
    return blocks


def _expand_indent(line: str, width: int) -> str:
    """Turn tabs that begin in the first *width* columns of *line* into spaces."""
    end = column = 0
    while end < len(line) and column < width and line[end] in " \t":
        column += 4 - column % 4 if line[end] == "\t" else 1
        end += 1
    return " " * column + line[end:]


def _dedent(line: str, width: int) -> str:
    """Remove up to *width* leading spaces from *line*."""
    return line[min(width, len(line) - len(line.lstrip(" "))):]


def _split_lines(
    text: str, max_length: int, length_unit: str = "codepoints", list_width: int = 0
) -> List[str]:
    """Split at line ends, so code keeps its newlines and indentation.

    Lines after the first piece lose the *list_width* spaces of their list item.
    """
    chunks: List[str] = []
    current: List[str] = []
    size = 0  # Length of the joined lines in current.
    has_text = False
    for line in text.split("\n"):
        in_first = not chunks
        if not in_first:
            line = _dedent(line, list_width)
        length = _calculate_length(line, length_unit)
        # Blank lines stay with the next line: on their own they are an empty block.
        if has_text and size + 1 + length > max_length:
            chunks.append("\n".join(current))
            current, size, has_text = [], 0, False
            if in_first and list_width:
                line = _dedent(line, list_width)
                length = _calculate_length(line, length_unit)
        size += length + (1 if current else 0)
        current.append(line)
        has_text = has_text or bool(line.strip())
        if size > max_length:
            *full, rest = _hard_split("\n".join(current), max_length, length_unit)
            # Spaces cut from inside a line are code. Empty lines alone are not sent.
            chunks.extend(piece for piece in full if piece.strip("\n"))
            current, size = [rest], _calculate_length(rest, length_unit)
            has_text = bool(rest.strip())
    if has_text or not chunks:
        chunks.append("\n".join(current))
    return chunks


def _is_fence_block(text: str) -> bool:
    """Check if text starts with a code fence line."""
    return bool(_FENCE_LINE.match(text.split("\n", 1)[0]))


def _is_pure_fence_block(text: str) -> bool:
    """True only for a single, self-contained code fence.

    A pure fence opens on its first line and is closed on its last line or not
    at all. Shorter or labelled fence lines inside it are code. Mixed content —
    a closed fence followed by prose, or multiple fences — is NOT pure: wrapping
    it in a fresh fence would render prose as code and corrupt the reply. Such
    chunks are hard-split as plain text instead (Issue #4319).
    """
    lines = text.strip("\n").rstrip().split("\n")
    opener = _FENCE_LINE.match(lines[0])
    if not opener:
        return False
    column = _list_column(lines[0])
    return not any(_closes_fence(line, opener, column) for line in lines[1:-1])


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


def should_upload_as_file(
    chunks: List[str],
    caps: Any,
    *,
    enabled: bool = True,
    max_split_messages: Optional[int] = None,
) -> bool:
    """Return True when a chunked reply exceeds the platform's split ceiling
    and should be collapsed into a single file attachment instead.

    Args:
        chunks: Pre-split message chunks.
        caps: Platform capabilities descriptor (``PlatformCapabilities`` or
            compatible object exposing ``supports_media`` and
            ``max_split_messages``).
        enabled: Caller-level toggle (defaults to True).
        max_split_messages: Optional explicit split-message ceiling overriding
            ``caps.max_split_messages`` (``0`` disables file collapse).

    Returns:
        True iff ``enabled`` is True, ``caps.supports_media`` is True, the
        effective ceiling is greater than 0, and ``len(chunks) > ceiling``.
    """
    if not enabled or caps is None:
        return False
    if not bool(getattr(caps, "supports_media", False)):
        return False
    cap = (
        max_split_messages
        if max_split_messages is not None
        else getattr(caps, "max_split_messages", 0)
    )
    if not isinstance(cap, int) or isinstance(cap, bool) or cap <= 0:
        return False
    return len(chunks) > cap


def build_platform_capabilities(**kwargs: Any) -> Any:
    """Construct ``PlatformCapabilities`` safely across core versions.

    Filters optional newer fields (such as ``max_split_messages``) when an
    older installed ``praisonaiagents`` core does not declare them yet.
    """
    from praisonaiagents.bots import PlatformCapabilities

    fields = getattr(PlatformCapabilities, "__dataclass_fields__", None)
    if fields is not None:
        kwargs = {k: v for k, v in kwargs.items() if k in fields}
    return PlatformCapabilities(**kwargs)
