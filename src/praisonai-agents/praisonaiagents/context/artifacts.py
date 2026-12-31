"""
Artifact Types and Protocols for Dynamic Context Discovery.

This module provides lightweight types and protocols for artifact-based
context management. Implementations live in the wrapper (praisonai).

Zero Performance Impact:
- Pure dataclasses and protocols
- No heavy imports
- No I/O at import time

Usage:
    from praisonaiagents.context.artifacts import ArtifactRef, ArtifactStoreProtocol
    
    # Create a reference to a stored artifact
    ref = ArtifactRef(
        path="/path/to/artifact.json",
        summary="API response with 50,000 records",
        size_bytes=1_200_000,
        mime_type="application/json",
    )
    
    # Implement the protocol in wrapper
    class FileSystemArtifactStore:
        def store(self, content, metadata): ...
        def load(self, ref): ...
"""

import re
import json
import time
import hashlib
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Union, runtime_checkable

from praisonaiagents._logging import get_logger

logger = get_logger(__name__)


@dataclass
class ArtifactRef:
    """
    Reference to a stored artifact.
    
    Used to replace large tool outputs in context with a lightweight pointer.
    The agent can then use tail/grep/load operations to access content on demand.
    
    Attributes:
        path: Absolute path to the artifact file
        summary: Brief description or first ~200 chars of content
        size_bytes: Original content size in bytes
        mime_type: Content type (e.g., "application/json", "text/plain")
        checksum: SHA256 hash for integrity verification
        created_at: Unix timestamp when artifact was created
        artifact_id: Unique identifier for the artifact
        agent_id: ID of the agent that created this artifact
        run_id: ID of the run/session this artifact belongs to
        tool_name: Name of the tool that produced this output (if applicable)
        turn_id: Conversation turn number when artifact was created
    """
    path: str
    summary: str
    size_bytes: int
    mime_type: str = "application/octet-stream"
    checksum: str = ""
    created_at: float = field(default_factory=time.time)
    artifact_id: str = ""
    agent_id: str = ""
    run_id: str = ""
    tool_name: Optional[str] = None
    turn_id: int = 0
    
    def to_inline(self) -> str:
        """
        Generate inline representation for context.
        
        Returns a compact string that can be included in the conversation
        context, allowing the agent to reference the artifact.
        """
        size_str = self._format_size(self.size_bytes)
        tool_info = f" from {self.tool_name}" if self.tool_name else ""
        return f"[Artifact{tool_info}: {self.path} ({size_str}) - {self.summary}]"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "path": self.path,
            "summary": self.summary,
            "size_bytes": self.size_bytes,
            "mime_type": self.mime_type,
            "checksum": self.checksum,
            "created_at": self.created_at,
            "artifact_id": self.artifact_id,
            "agent_id": self.agent_id,
            "run_id": self.run_id,
            "tool_name": self.tool_name,
            "turn_id": self.turn_id,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArtifactRef":
        """Create from dictionary."""
        return cls(
            path=data.get("path", ""),
            summary=data.get("summary", ""),
            size_bytes=data.get("size_bytes", 0),
            mime_type=data.get("mime_type", "application/octet-stream"),
            checksum=data.get("checksum", ""),
            created_at=data.get("created_at", time.time()),
            artifact_id=data.get("artifact_id", ""),
            agent_id=data.get("agent_id", ""),
            run_id=data.get("run_id", ""),
            tool_name=data.get("tool_name"),
            turn_id=data.get("turn_id", 0),
        )
    
    @staticmethod
    def _format_size(size_bytes: int) -> str:
        """Format size in human-readable form."""
        if size_bytes < 1024:
            return f"{size_bytes} B"
        elif size_bytes < 1024 * 1024:
            return f"{size_bytes / 1024:.1f} KB"
        elif size_bytes < 1024 * 1024 * 1024:
            return f"{size_bytes / (1024 * 1024):.1f} MB"
        else:
            return f"{size_bytes / (1024 * 1024 * 1024):.1f} GB"


@dataclass
class ArtifactMetadata:
    """
    Metadata for artifact creation and tracking.
    
    Passed to ArtifactStore.store() to provide context about the artifact.
    """
    agent_id: str = ""
    run_id: str = ""
    tool_name: Optional[str] = None
    turn_id: int = 0
    content_type: str = "auto"  # auto, json, text, binary
    tags: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "run_id": self.run_id,
            "tool_name": self.tool_name,
            "turn_id": self.turn_id,
            "content_type": self.content_type,
            "tags": self.tags,
            "extra": self.extra,
        }


@dataclass
class GrepMatch:
    """A single match from grep operation."""
    line_number: int
    line_content: str
    context_before: List[str] = field(default_factory=list)
    context_after: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "line_number": self.line_number,
            "line_content": self.line_content,
            "context_before": self.context_before,
            "context_after": self.context_after,
        }


@runtime_checkable
class ArtifactStoreProtocol(Protocol):
    """
    Protocol for artifact storage backends.
    
    Implementations should handle:
    - Storing content to persistent storage
    - Loading content back
    - Efficient tail/grep operations for large files
    - Checksum verification
    - Secret redaction (if enabled)
    
    Example implementation in wrapper:
        class FileSystemArtifactStore:
            def store(self, content, metadata):
                # Write to ~/.praisonai/runs/{run_id}/artifacts/
                ...
    """
    
    def store(
        self,
        content: Any,
        metadata: ArtifactMetadata,
    ) -> ArtifactRef:
        """
        Store content as an artifact.
        
        Args:
            content: The content to store (will be serialized)
            metadata: Metadata about the artifact
            
        Returns:
            ArtifactRef pointing to the stored artifact
        """
        ...
    
    def load(self, ref: ArtifactRef) -> Any:
        """
        Load full content from an artifact.
        
        Args:
            ref: Reference to the artifact
            
        Returns:
            The deserialized content
        """
        ...
    
    def tail(self, ref: ArtifactRef, lines: int = 50) -> str:
        """
        Get the last N lines of an artifact.
        
        Args:
            ref: Reference to the artifact
            lines: Number of lines to return
            
        Returns:
            String containing the last N lines
        """
        ...
    
    def head(self, ref: ArtifactRef, lines: int = 50) -> str:
        """
        Get the first N lines of an artifact.
        
        Args:
            ref: Reference to the artifact
            lines: Number of lines to return
            
        Returns:
            String containing the first N lines
        """
        ...
    
    def grep(
        self,
        ref: ArtifactRef,
        pattern: str,
        context_lines: int = 2,
        max_matches: int = 50,
    ) -> List[GrepMatch]:
        """
        Search for pattern in artifact content.
        
        Args:
            ref: Reference to the artifact
            pattern: Regex pattern to search for
            context_lines: Number of context lines before/after match
            max_matches: Maximum number of matches to return
            
        Returns:
            List of GrepMatch objects
        """
        ...
    
    def chunk(
        self,
        ref: ArtifactRef,
        start_line: int = 1,
        end_line: Optional[int] = None,
    ) -> str:
        """
        Get a chunk of lines from an artifact.
        
        Args:
            ref: Reference to the artifact
            start_line: Starting line number (1-indexed)
            end_line: Ending line number (inclusive), None for end of file
            
        Returns:
            String containing the requested lines
        """
        ...
    
    def delete(self, ref: ArtifactRef) -> bool:
        """
        Delete an artifact.
        
        Args:
            ref: Reference to the artifact
            
        Returns:
            True if deleted successfully
        """
        ...
    
    def list_artifacts(
        self,
        run_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        tool_name: Optional[str] = None,
    ) -> List[ArtifactRef]:
        """
        List artifacts matching filters.
        
        Args:
            run_id: Filter by run ID
            agent_id: Filter by agent ID
            tool_name: Filter by tool name
            
        Returns:
            List of matching ArtifactRef objects
        """
        ...


@runtime_checkable
class HistoryStoreProtocol(Protocol):
    """
    Protocol for conversation history storage.
    
    Enables loss recovery during summarization by persisting
    full conversation history to artifacts.
    """
    
    def append(
        self,
        message: Dict[str, Any],
        agent_id: str,
        run_id: str,
    ) -> None:
        """
        Append a message to history.
        
        Args:
            message: The message dict (role, content, etc.)
            agent_id: ID of the agent
            run_id: ID of the run/session
        """
        ...
    
    def get_ref(self, agent_id: str, run_id: str) -> Optional[ArtifactRef]:
        """
        Get artifact reference for history file.
        
        Args:
            agent_id: ID of the agent
            run_id: ID of the run/session
            
        Returns:
            ArtifactRef if history exists, None otherwise
        """
        ...
    
    def search(
        self,
        query: str,
        agent_id: str,
        run_id: str,
        max_results: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Search history for matching messages.
        
        Args:
            query: Search query (supports regex)
            agent_id: ID of the agent
            run_id: ID of the run/session
            max_results: Maximum results to return
            
        Returns:
            List of matching message dicts
        """
        ...
    
    def get_messages(
        self,
        agent_id: str,
        run_id: str,
        start_turn: int = 0,
        end_turn: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get messages from history.
        
        Args:
            agent_id: ID of the agent
            run_id: ID of the run/session
            start_turn: Starting turn number
            end_turn: Ending turn number (None for all)
            
        Returns:
            List of message dicts
        """
        ...


@runtime_checkable
class TerminalLoggerProtocol(Protocol):
    """
    Protocol for terminal session logging.
    
    Captures shell command outputs to artifacts for later retrieval.
    """
    
    def log_command(
        self,
        command: str,
        output: str,
        exit_code: int,
        agent_id: str,
        run_id: str,
    ) -> ArtifactRef:
        """
        Log a command execution.
        
        Args:
            command: The command that was executed
            output: Combined stdout/stderr output
            exit_code: Command exit code
            agent_id: ID of the agent
            run_id: ID of the run/session
            
        Returns:
            ArtifactRef to the logged output
        """
        ...
    
    def get_session_ref(self, agent_id: str, run_id: str) -> Optional[ArtifactRef]:
        """
        Get artifact reference for terminal session log.
        
        Args:
            agent_id: ID of the agent
            run_id: ID of the run/session
            
        Returns:
            ArtifactRef if session exists, None otherwise
        """
        ...
    
    def tail_session(
        self,
        agent_id: str,
        run_id: str,
        lines: int = 100,
    ) -> str:
        """
        Get last N lines from terminal session.
        
        Args:
            agent_id: ID of the agent
            run_id: ID of the run/session
            lines: Number of lines to return
            
        Returns:
            String containing the last N lines
        """
        ...
    
    def grep_session(
        self,
        pattern: str,
        agent_id: str,
        run_id: str,
        max_matches: int = 50,
    ) -> List[GrepMatch]:
        """
        Search terminal session for pattern.
        
        Args:
            pattern: Regex pattern to search for
            agent_id: ID of the agent
            run_id: ID of the run/session
            max_matches: Maximum matches to return
            
        Returns:
            List of GrepMatch objects
        """
        ...


# Patterns masked in stored artifacts, on top of the credential shapes known to
# ``praisonaiagents.secrets``. All are matched case-insensitively.
DEFAULT_SECRET_PATTERNS = (
    r'(?:api[_-]?key|secret|password|passwd|pwd|token|bearer|auth|authorization)'
    r'["\']?\s*[:=]\s*["\']?(?:(?:Bearer|Basic|Token|Digest)[ \t]+)?'
    r'(?:(?<=": ")(?!\[REDACTED\]")(?:[^"\\\r\n]|\\.)+|[\w\-][^\s"\'<>,;&()\[\]{}\\]*)',  # a JSON string, or a word
    r'sk-[a-zA-Z0-9]{20,}',  # OpenAI keys
    r'gh[po]_[a-zA-Z0-9]{36}',  # GitHub tokens
    r'xox[baprs]-[a-zA-Z0-9\-]+',  # Slack tokens
)

_MASK = "[REDACTED]"
# The strings, numbers and constants of a JSON text.
_JSON_TOKEN = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|[^\s\[\]{}:,"]+')
_COLON = re.compile(r"\s*:")
_CONSTANTS = ("null", "true", "false")
_JSON_PART = re.compile(_JSON_TOKEN.pattern + r"|[\[\]{}]")
# A list under such a key holds tokenizer output or scopes, not credentials: only custom patterns apply.
_READABLE_LIST_KEY = re.compile(r'(?:token|auth|authorization|bearer)"$', re.IGNORECASE)


def _in_mask(match: "re.Match") -> bool:
    """Whether the match is part of a mask that is already in the text."""
    size = len(_MASK)
    return match.string.find(_MASK, max(0, match.end() - size), match.start() + size) >= 0


def _is_key(text: str, token: "re.Match") -> bool:
    return _COLON.match(text, token.end()) is not None


def _mask_tokens(text: str, mask_text: Any, keys: bool) -> str:
    """Apply ``mask_text`` to each decoded key, or to each decoded value, of a JSON text."""
    done: Dict[str, str] = {}  # keys and small values repeat across rows

    def token(match: "re.Match") -> str:
        raw = match[0]
        if raw in _CONSTANTS or _is_key(text, match) != keys:
            return raw
        if raw not in done:
            plain = json.loads(raw) if raw[0] == '"' else raw
            masked = mask_text(plain)
            done[raw] = raw if masked == plain else json.dumps(masked)
        return done[raw]

    return _JSON_TOKEN.sub(token, text)


def _mask_fields(text: str, values: str, mask_field: Any) -> str:
    """Apply ``mask_field`` to each value of a JSON text together with its key.

    ``values`` is the text after :func:`_mask_tokens`, whose masks are kept.
    The items of a list count as values of the list's key; ``mask_field`` is told
    when that key is one of a list that is readable by default.
    """
    key, readable = "", False  # the key of the next value, and whether that is an item of a readable list
    outer: List[Any] = []  # the same for the open lists and objects
    parts = _JSON_PART.finditer(values)

    def part(match: "re.Match") -> str:
        nonlocal key, readable
        raw, masked = match[0], next(parts)[0]
        if raw in ("[", "{"):
            outer.append((key, readable))
            if raw == "{":
                key = ""
            readable = _READABLE_LIST_KEY.search(key) is not None
        elif raw in ("]", "}"):
            key, readable = outer.pop()
        elif _is_key(text, match):
            key, readable = raw, False
        elif key and raw != '""' and raw not in _CONSTANTS:
            return mask_field(key, raw, masked, readable)
        return masked

    return _JSON_PART.sub(part, text)


def _hidden_spans(raw: str, masked: str) -> List[Any]:
    """The spans of ``raw`` that ``masked`` does not show.

    A visible piece that could stand in more than one place, because a masked
    value contains the same text, counts as hidden. If the pieces do not fit
    the raw text at all, everything does.
    """
    first, *middle, last = masked.split(_MASK)
    end = len(raw) - len(last)
    if len(first) > end or not raw.startswith(first) or not raw.endswith(last):
        return [(0, len(raw))]
    middle = [piece for piece in middle if piece]
    earliest, position = [], len(first)
    for piece in middle:
        start = raw.find(piece, position, end)
        if start < 0:
            return [(0, len(raw))]
        earliest.append(start)
        position = start + len(piece)
    latest, position = [], end
    for piece in reversed(middle):
        position = raw.rfind(piece, 0, position)
        latest.append(position)
    spans, position = [], len(first)
    for piece, start, other in zip(middle, earliest, reversed(latest)):
        if start == other:
            spans.append((position, start))
            position = start + len(piece)
    return spans + [(position, end)]


def _mask_spans(text: str, spans: Sequence[Any]) -> str:
    """The text with each span, or run of overlapping spans, replaced by the mask."""
    pieces, position = [], 0
    for start, end in sorted(spans):
        if start >= position:
            pieces += [text[position:start], _MASK]
        position = max(position, end)
    return "".join(pieces) + text[position:]


def _mask_matches(text: str, compiled: Sequence["re.Pattern"], masked: Optional[str] = None) -> str:
    """Mask the pattern matches in a JSON text, which stays valid JSON.

    ``masked`` is a copy of the text with some values masked already; they are
    masked in the result, too.

    A match inside one string is replaced. A match that also covers a key, the
    quotes or a neighbour masks each value it touches as a whole; a key is
    masked only by a match that touches no value.
    """
    tokens: List[Any] = []
    hits: Dict[int, List[Any]] = {}  # token index -> matched spans
    ready: Dict[int, str] = {}  # token index -> the value as ``masked`` has it
    hidden: Dict[int, List[Any]] = {}  # token index -> the spans that ``masked`` surely does not show
    if masked not in (None, text):
        tokens = list(_JSON_TOKEN.finditer(text))
        for i, match in enumerate(_JSON_TOKEN.finditer(masked)):
            raw, first = tokens[i][0], tokens[i].start()
            if match[0] != raw:
                spans = _hidden_spans(raw, match[0]) if raw[0] == '"' else [(0, len(raw))]
                hits[i], ready[i] = [(first + start, first + end) for start, end in spans], match[0]
                if _mask_spans(raw, spans) == match[0]:  # otherwise ``masked`` may show a part of them
                    hidden[i] = list(hits[i])

    def is_hidden(i: int, start: int, end: int) -> bool:
        """Whether ``masked`` hides all that the match covers inside the quotes of the value."""
        first, last = tokens[i].span()
        quote = int(text[first] == '"')
        spans = hidden.get(i, [])
        at = bisect_right(spans, (max(start, first + quote), len(text)))
        return at > 0 and spans[at - 1][1] >= min(end, last - quote)

    for regex in compiled:
        index = 0
        for match in regex.finditer(text):
            start, end = match.span()
            if start == end or _in_mask(match):
                continue
            tokens = tokens or list(_JSON_TOKEN.finditer(text))
            while index < len(tokens) and tokens[index].end() <= start:
                index += 1
            last = index
            while last < len(tokens) and tokens[last].start() < end:
                last += 1
            touched = range(index, last)
            values = [i for i in touched if not _is_key(text, tokens[i])]
            if len(touched) == 1 and is_hidden(index, start, end):
                continue
            for i in values or touched:
                ready.pop(i, None)
                hits.setdefault(i, []).append((start, end))

    parts, done = [], 0
    for i in sorted(hits):
        raw, (first, last) = tokens[i][0], tokens[i].span()
        if i in ready:
            parts += [text[done:first], ready[i]]
            done = last
            continue
        quote = int(raw[0] == '"')
        spans = [s for s in sorted(hits[i]) if s[0] < last - quote and s[1] > first + quote]
        if not spans or raw in _CONSTANTS:
            continue
        value = json.dumps(_MASK)
        if quote and all(first < start and end < last for start, end in spans):
            inner = _mask_spans(raw, [(start - first, end - first) for start, end in spans])
            try:
                json.loads(inner)
                value = inner
            except ValueError:
                pass  # the match cuts an escape such as \n in two
        parts += [text[done:first], value]
        done = last
    return "".join(parts) + text[done:]


def _number_masked_keys(pairs: List[Any]) -> Dict[str, Any]:
    """The pairs of a JSON object as a dict; keys that became equal by masking are numbered."""
    result: Dict[str, Any] = {}
    count: Dict[str, int] = {}
    for key, value in pairs:
        new = key
        while _MASK in key and new in result:
            count[key] = count.get(key, 1) + 1
            new = f"{key} {count[key]}"
        result[new] = value
    return result


def redact_content(content: Any, patterns: Optional[Sequence[str]] = None) -> Any:
    """Mask secrets in artifact content, keeping its structure.

    ``patterns`` replaces :data:`DEFAULT_SECRET_PATTERNS`; the credential shapes
    of :func:`praisonaiagents.secrets.redact_outbound` always apply, and with the
    default patterns its assignments too. Structured content is masked in its
    serialized form, so nesting depth does not matter: each decoded value, each
    value and list item with its key, and the JSON text itself, where a pattern
    also sees keys, quotes and escapes. Custom patterns and registered values are
    looked up in the original text each time, so that one mask does not hide a
    match of another. Decoded keys come last. The result is the JSON data, or
    ``content`` itself if there was nothing to mask.
    With the default patterns, JSON held as text is masked in the same way.
    Content that is itself bytes is returned as it is.
    """
    from ..secrets import _redaction_values, mask_credential_items, redact_outbound

    compiled, own = [], []  # ``own``: those that are not default patterns
    for pattern in DEFAULT_SECRET_PATTERNS if patterns is None else patterns:
        try:
            compiled.append(re.compile(pattern, re.IGNORECASE))
            if pattern not in DEFAULT_SECRET_PATTERNS:
                own.append(compiled[-1])
        except re.error:
            logger.warning("Invalid regex pattern: %s", pattern)

    custom = patterns is not None and tuple(patterns) != DEFAULT_SECRET_PATTERNS
    secret_keys: Dict[str, bool] = {}  # keys repeat across rows

    def registered(text: str) -> List[str]:
        """The registered values in the text that can reach over more than one JSON value."""
        return [value for value in _redaction_values.copy() if value in text and re.search(r'[\[\]{}:,"]', value)]

    def mask_json(text: str) -> str:
        rules = [re.compile(re.escape(value)) for value in registered(text)] + (compiled if custom else [])
        masked = _mask_fields(text, _mask_tokens(text, mask_text, keys=False), mask_field)
        masked = _mask_matches(text, rules, masked)
        if not custom:  # these keep a value that is masked already
            masked = mask_credential_items(_mask_matches(masked, compiled))
        return _mask_tokens(masked, mask_text, keys=True)

    def mask_text(value: str) -> str:
        if not custom and value.lstrip()[:1] in ("{", "["):
            try:
                json.loads(value)
                masked = mask_json(value)  # JSON held as text stays JSON
                for secret in registered(masked):  # one without a value to mask, such as {"name": null}
                    masked = masked.replace(secret, json.dumps(_MASK))
                return masked
            except (ValueError, RecursionError):
                pass
        if custom:
            spans = [m.span() for regex in compiled for m in regex.finditer(value) if m[0] and not _in_mask(m)]
            visible = redact_outbound(value)
            return _mask_spans(value, spans + (_hidden_spans(value, visible) if visible != value else []))
        value = redact_outbound(value, assignments=True)
        for regex in compiled:
            value = regex.sub(lambda m: m[0] if _in_mask(m) else _MASK, value)
        return value

    def mask_field(key: str, raw: str, masked: str, readable: bool) -> str:
        if custom:
            rules = own if readable else compiled
            return _JSON_TOKEN.findall(_mask_matches(f"{key}: {raw}", rules, f"{key}: {masked}"))[-1]
        if readable:
            return masked
        if key not in secret_keys:
            probe = '"Xx0Xx0Xx0"'
            secret_keys[key] = not redact_outbound(f"{key}: {probe}", assignments=True).endswith(probe)
        return json.dumps(_MASK) if secret_keys[key] else masked

    if isinstance(content, bytes):
        return content
    if isinstance(content, str):
        return mask_text(content)

    objects = []

    def as_text(value: Any) -> str:  # read once: what is checked is what is stored
        objects.append(str(value))
        return objects[-1]

    text = json.dumps(content, indent=2, default=as_text)
    masked = mask_json(text)
    if masked == text and not objects:
        return content
    return json.loads(masked, object_pairs_hook=_number_masked_keys)


@dataclass
class QueueConfig:
    """
    Configuration for tool output queuing.
    
    Controls when and how large tool outputs are queued to artifacts
    instead of being included inline in the context.
    """
    enabled: bool = True
    inline_max_bytes: int = 32 * 1024  # 32KB default
    redact_secrets: bool = True
    summary_max_chars: int = 200
    checksum_algorithm: str = "sha256"
    
    # Secret patterns to redact (regex)
    secret_patterns: List[str] = field(default_factory=lambda: list(DEFAULT_SECRET_PATTERNS))
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "inline_max_bytes": self.inline_max_bytes,
            "redact_secrets": self.redact_secrets,
            "summary_max_chars": self.summary_max_chars,
            "checksum_algorithm": self.checksum_algorithm,
            "secret_patterns": self.secret_patterns,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QueueConfig":
        return cls(
            enabled=data.get("enabled", True),
            inline_max_bytes=data.get("inline_max_bytes", 32 * 1024),
            redact_secrets=data.get("redact_secrets", True),
            summary_max_chars=data.get("summary_max_chars", 200),
            checksum_algorithm=data.get("checksum_algorithm", "sha256"),
            secret_patterns=data.get("secret_patterns", cls().secret_patterns),
        )





def compute_checksum(content: Union[str, bytes], algorithm: str = "sha256") -> str:
    """
    Compute checksum of content.
    
    Args:
        content: String or bytes to hash
        algorithm: Hash algorithm (sha256, md5, etc.)
        
    Returns:
        Hex digest of the hash
    """
    if isinstance(content, str):
        content = content.encode("utf-8")
    
    hasher = hashlib.new(algorithm)
    hasher.update(content)
    return hasher.hexdigest()


def generate_summary(content: Any, max_chars: int = 200) -> str:
    """
    Generate a brief summary of content.
    
    Args:
        content: Content to summarize
        max_chars: Maximum characters in summary
        
    Returns:
        Brief summary string
    """
    if isinstance(content, (dict, list)):
        # For structured data, describe the structure
        if isinstance(content, dict):
            keys = list(content.keys())[:5]
            key_str = ", ".join(str(k) for k in keys)
            if len(content) > 5:
                key_str += f", ... ({len(content)} total keys)"
            return f"Dict with keys: {key_str}"[:max_chars]
        else:
            if len(content) > 0:
                first_type = type(content[0]).__name__
                return f"List of {len(content)} {first_type} items"[:max_chars]
            return "Empty list"
    
    # For strings, take first N chars
    text = str(content)
    if len(text) <= max_chars:
        return text
    return text[:max_chars - 3] + "..."
