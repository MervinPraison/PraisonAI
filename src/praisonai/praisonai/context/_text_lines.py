"""Read the end of a text file, and search one with context lines."""

from pathlib import Path
from typing import Callable, List, Optional

from praisonaiagents.context.artifacts import GrepMatch


def strip_line_ending(line: str) -> str:
    """Remove a single trailing LF or CRLF line terminator."""
    if line.endswith("\n"):
        line = line[:-1]
        if line.endswith("\r"):
            line = line[:-1]
    return line


def tail_lines(path: Path, lines: int) -> str:
    """Return the last ``lines`` lines without reading the whole file.

    A final newline ends the last line, CRLF comes back as LF, and
    ``lines <= 0`` returns an empty string.
    """
    if lines <= 0:
        return ""
    
    # Efficient tail reading raw bytes from EOF so UTF-8 sequences across
    # chunk boundaries are not split before decoding.
    with open(path, "rb") as f:
        f.seek(0, 2)
        file_size = f.tell()
        if file_size == 0:
            return ""
        
        f.seek(file_size - 1)
        ends_with_newline = f.read(1) == b"\n"
        # A trailing newline terminates the last line rather than starting
        # an extra empty line; require one more newline before stopping early
        # so any leading partial line can be discarded safely.
        target_newlines = lines + (1 if ends_with_newline else 0)
        
        chunk_size = 8192
        chunks: List[bytes] = []
        newline_count = 0
        position = file_size
        
        while position > 0 and newline_count < target_newlines:
            read_size = min(chunk_size, position)
            position -= read_size
            f.seek(position)
            chunk = f.read(read_size)
            chunks.append(chunk)
            newline_count += chunk.count(b"\n")
    
    data = b"".join(reversed(chunks))
    if ends_with_newline:
        data = data[:-1]
        if data.endswith(b"\r"):
            data = data[:-1]
    if position > 0:
        first_nl = data.find(b"\n")
        if first_nl != -1:
            data = data[first_nl + 1:]
    
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    return "\n".join(text.split("\n")[-lines:])


def grep_lines(
    path: Path,
    is_match: Callable[[str], object],
    *,
    context_lines: int,
    max_matches: int,
    errors: str = "replace",
    newline: Optional[str] = None,
) -> List[GrepMatch]:
    """Return each line that ``is_match`` accepts, with the lines around it.

    ``is_match`` gets the line as read, ending included. ``errors`` and
    ``newline`` are passed to ``open``.
    """
    with open(path, "r", encoding="utf-8", errors=errors, newline=newline) as f:
        all_lines = f.readlines()
    stripped = [strip_line_ending(line) for line in all_lines]
    matches: List[GrepMatch] = []
    for i, line in enumerate(all_lines):
        if is_match(line):
            matches.append(GrepMatch(
                line_number=i + 1,
                line_content=stripped[i],
                context_before=stripped[max(0, i - context_lines):i],
                context_after=stripped[i + 1:i + context_lines + 1],
            ))
            if len(matches) >= max_matches:
                break
    return matches
