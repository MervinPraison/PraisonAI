"""
Incremental Indexing Infrastructure for PraisonAI Agents.

Provides:
- CorpusStats: Statistics about indexed corpus
- IndexResult: Result of indexing operation
- IgnoreMatcher: .praisonignore pattern matching
- FileTracker: File hash/mtime tracking for incremental updates
- index_source: Restart-safe indexing of an agent's sources, tracked in the store

No heavy imports - only stdlib.
"""

import fnmatch
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

# Strategy thresholds based on corpus size
STRATEGY_THRESHOLDS = {
    10: "direct",        # < 10 files: load all
    100: "basic",        # < 100 files: semantic search only
    1000: "hybrid",      # < 1000 files: keyword + semantic
    10000: "reranked",   # < 10000 files: hybrid + rerank
    100000: "compressed", # < 100000 files: reranked + compression
}
DEFAULT_STRATEGY = "hierarchical"  # > 100000 files


@dataclass
class CorpusStats:
    """
    Statistics about an indexed corpus.
    
    Used for strategy selection and monitoring.
    
    Attributes:
        file_count: Number of files in corpus
        chunk_count: Number of chunks created
        total_tokens: Estimated total tokens
        indexed_at: Timestamp of last indexing
        path: Path to corpus root
        strategy_recommendation: Recommended retrieval strategy
    """
    file_count: int = 0
    chunk_count: int = 0
    total_tokens: int = 0
    indexed_at: Optional[str] = None
    path: Optional[str] = None
    
    @property
    def strategy_recommendation(self) -> str:
        """Recommend retrieval strategy based on corpus size."""
        for threshold, strategy in sorted(STRATEGY_THRESHOLDS.items()):
            if self.file_count < threshold:
                return strategy
        return DEFAULT_STRATEGY
    
    @classmethod
    def from_directory(
        cls,
        path: str,
        extensions: Optional[List[str]] = None,
    ) -> "CorpusStats":
        """
        Create CorpusStats from directory scan.
        
        Args:
            path: Directory path to scan
            extensions: Optional list of extensions to include
            
        Returns:
            CorpusStats with file count and token estimate
        """
        if extensions is None:
            extensions = [
                ".txt", ".md", ".py", ".js", ".ts", ".json", ".yaml", ".yml",
                ".html", ".css", ".csv", ".xml", ".rst", ".pdf", ".docx",
            ]
        
        file_count = 0
        total_tokens = 0
        
        for root, _, files in os.walk(path):
            for filename in files:
                ext = os.path.splitext(filename)[1].lower()
                if ext in extensions:
                    file_count += 1
                    filepath = os.path.join(root, filename)
                    try:
                        size = os.path.getsize(filepath)
                        # Rough estimate: 4 chars per token
                        total_tokens += size // 4
                    except OSError:
                        pass
        
        return cls(
            file_count=file_count,
            total_tokens=total_tokens,
            path=path,
            indexed_at=datetime.now().isoformat(),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "file_count": self.file_count,
            "chunk_count": self.chunk_count,
            "total_tokens": self.total_tokens,
            "indexed_at": self.indexed_at,
            "path": self.path,
            "strategy_recommendation": self.strategy_recommendation,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CorpusStats":
        """Create from dictionary."""
        return cls(
            file_count=data.get("file_count", 0),
            chunk_count=data.get("chunk_count", 0),
            total_tokens=data.get("total_tokens", 0),
            indexed_at=data.get("indexed_at"),
            path=data.get("path"),
        )


@dataclass
class IndexResult:
    """
    Result of an indexing operation.
    
    Attributes:
        success: Whether indexing succeeded
        files_indexed: Number of files indexed
        files_skipped: Number of files skipped (unchanged)
        chunks_created: Number of chunks created
        errors: List of error messages
        duration_seconds: Time taken for indexing
        corpus_stats: Stats about the indexed corpus
    """
    success: bool = True
    files_indexed: int = 0
    files_skipped: int = 0
    chunks_created: int = 0
    errors: List[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    corpus_stats: Optional[CorpusStats] = None
    
    @property
    def total_files(self) -> int:
        """Total files processed (indexed + skipped)."""
        return self.files_indexed + self.files_skipped
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "success": self.success,
            "files_indexed": self.files_indexed,
            "files_skipped": self.files_skipped,
            "chunks_created": self.chunks_created,
            "total_files": self.total_files,
            "errors": self.errors,
            "duration_seconds": self.duration_seconds,
            "corpus_stats": self.corpus_stats.to_dict() if self.corpus_stats else None,
        }


class IgnoreMatcher:
    """
    Matcher for .praisonignore patterns.
    
    Supports gitignore-style patterns:
    - * matches any sequence of characters
    - ** matches any path segments
    - ! negates a pattern
    - # starts a comment
    """
    
    def __init__(self, patterns: Optional[List[str]] = None):
        """
        Initialize with patterns.
        
        Args:
            patterns: List of gitignore-style patterns
        """
        self._include_patterns: List[str] = []
        self._exclude_patterns: List[str] = []
        
        if patterns:
            for pattern in patterns:
                pattern = pattern.strip()
                if not pattern or pattern.startswith("#"):
                    continue
                if pattern.startswith("!"):
                    self._include_patterns.append(pattern[1:])
                else:
                    self._exclude_patterns.append(pattern)
    
    def should_ignore(self, path: str) -> bool:
        """
        Check if path should be ignored.
        
        Args:
            path: Path to check (relative or absolute)
            
        Returns:
            True if path should be ignored
        """
        # Normalize path
        path = path.replace("\\", "/")
        basename = os.path.basename(path)
        
        # Check exclude patterns
        ignored = False
        for pattern in self._exclude_patterns:
            if self._rule_matches(path, basename, pattern):
                ignored = True
                break
        
        # Check include patterns (negation)
        if ignored:
            for pattern in self._include_patterns:
                if self._rule_matches(path, basename, pattern):
                    return False
        
        return ignored
    
    def _rule_matches(self, path: str, basename: str, pattern: str) -> bool:
        """Check a rule against the path and, unless it is anchored, the basename."""
        if self._matches(path, pattern):
            return True
        # A leading slash anchors the rule to the root, as in gitignore, so
        # "/build" must not match a nested "src/build" by its basename.
        return not pattern.startswith("/") and self._matches(basename, pattern)

    def _matches(self, path: str, pattern: str) -> bool:
        """Check if path matches pattern."""
        if "**" in pattern or pattern.startswith("/"):
            return self._matches_recursive(path, pattern)

        # Handle trailing slash for directories
        if pattern.endswith("/"):
            pattern = pattern[:-1]
            return path == pattern or path.startswith(pattern + "/") or ("/" + pattern + "/") in ("/" + path + "/")
        
        # Standard fnmatch - check full path and basename
        if fnmatch.fnmatch(path, pattern):
            return True
        if fnmatch.fnmatch(os.path.basename(path), pattern):
            return True
        # Also check if pattern matches any path segment
        for segment in path.split("/"):
            if fnmatch.fnmatch(segment, pattern):
                return True
        return False
    
    @staticmethod
    def _matches_recursive(path: str, pattern: str) -> bool:
        """Match a recursive pattern against a path or one of its directories."""
        while path.startswith("./"):
            path = path[2:]
        pattern = pattern[1:] if pattern.startswith("/") else pattern
        directory_only = pattern.endswith("/")
        if directory_only:
            pattern = pattern[:-1]

        tokens = []
        i = 0
        while i < len(pattern):
            char = pattern[i]
            if pattern.startswith("**", i):
                if (i == 0 or pattern[i - 1] == "/") and pattern.startswith("**/", i):
                    tokens.append(("directories", ""))
                    i += 3
                else:
                    tokens.append(("globstar", ""))
                    i += 2
                continue
            if char == "[":
                start = i + 1
                if pattern[start:start + 1] == "!":
                    start += 1
                if pattern[start:start + 1] == "]":
                    start += 1
                end = pattern.find("]", start)
                if end != -1:
                    tokens.append(("class", pattern[i:end + 1]))
                    i = end + 1
                    continue
            kind = "star" if char == "*" else "wildcard" if char == "?" else "literal"
            tokens.append((kind, char))
            i += 1

        # A row records which path suffixes match the remaining tokens. An
        # ignored directory also ignores its descendants, so either a slash
        # or (for a non-directory pattern) the end of the path can end a match.
        size = len(path)
        reachable = [char == "/" for char in path] + [not directory_only]
        for kind, value in reversed(tokens):
            row = [False] * (size + 1)
            if kind == "directories":
                row[size] = reachable[size]
                through_directory = False
                for j in range(size - 1, -1, -1):
                    if path[j] == "/":
                        through_directory = through_directory or reachable[j + 1]
                    row[j] = reachable[j] or through_directory
            elif kind in ("star", "globstar"):
                row[size] = reachable[size]
                for j in range(size - 1, -1, -1):
                    can_consume = kind == "globstar" or path[j] != "/"
                    row[j] = reachable[j] or (can_consume and row[j + 1])
            else:
                for j, char in enumerate(path):
                    if not reachable[j + 1]:
                        continue
                    if kind == "literal":
                        row[j] = char == value
                    elif char != "/":
                        row[j] = kind == "wildcard" or fnmatch.fnmatchcase(char, value)
            reachable = row

        if reachable[0]:
            return True
        # Absolute paths are documented inputs. Accept matches beginning at
        # their component boundaries while keeping relative paths anchored.
        absolute = path.startswith("/") or re.match(r"[A-Za-z]:/", path)
        return bool(absolute and any(
            char == "/" and reachable[j + 1] for j, char in enumerate(path[:-1])
        ))

    @classmethod
    def from_file(cls, filepath: str) -> "IgnoreMatcher":
        """
        Load patterns from file.
        
        Args:
            filepath: Path to .praisonignore file
            
        Returns:
            IgnoreMatcher with loaded patterns
        """
        patterns = []
        try:
            with open(filepath, "r", encoding="utf-8-sig") as f:
                patterns = f.read().splitlines()
        except (OSError, IOError):
            pass
        return cls(patterns=patterns)
    
    @classmethod
    def from_directory(cls, directory: str) -> "IgnoreMatcher":
        """
        Auto-detect and load .praisonignore from directory.
        
        Also checks for .gitignore as fallback.
        
        Args:
            directory: Directory to search
            
        Returns:
            IgnoreMatcher with loaded patterns
        """
        patterns = []
        
        # Check for .praisonignore
        praison_ignore = os.path.join(directory, ".praisonignore")
        if os.path.exists(praison_ignore):
            try:
                with open(praison_ignore, "r", encoding="utf-8-sig", errors="replace") as f:
                    patterns.extend(f.read().splitlines())
            except (OSError, IOError):
                pass
        
        # Also check .gitignore
        git_ignore = os.path.join(directory, ".gitignore")
        if os.path.exists(git_ignore):
            try:
                with open(git_ignore, "r", encoding="utf-8-sig", errors="replace") as f:
                    patterns.extend(f.read().splitlines())
            except (OSError, IOError):
                pass
        
        return cls(patterns=patterns)


class FileTracker:
    """
    Track file hashes and modification times for incremental indexing.
    
    Persists state to a JSON file for cross-session tracking.
    """
    
    def __init__(self, state_file: Optional[str] = None):
        """
        Initialize tracker.
        
        Args:
            state_file: Path to state file for persistence
        """
        self._state_file = state_file
        self._tracked: Dict[str, Dict[str, Any]] = {}
    
    def get_file_info(self, filepath: str) -> Dict[str, Any]:
        """
        Get file information (hash, mtime, size).
        
        Args:
            filepath: Path to file
            
        Returns:
            Dict with path, hash, mtime, size
        """
        stat = os.stat(filepath)
        
        # Calculate hash for small files, use mtime+size for large files
        if stat.st_size < 1024 * 1024:  # 1MB
            with open(filepath, "rb") as f:
                file_hash = hashlib.sha256(f.read()).hexdigest()
        else:
            # For large files, use mtime + size as proxy
            file_hash = f"{stat.st_mtime}:{stat.st_size}"
        
        return {
            "path": filepath,
            "hash": file_hash,
            "mtime": stat.st_mtime,
            "size": stat.st_size,
        }
    
    def mark_indexed(self, filepath: str, info: Dict[str, Any], memory_ids: Optional[List[str]] = None) -> None:
        """
        Mark file as indexed.
        
        Args:
            filepath: Path to file
            info: File info from get_file_info()
            memory_ids: Optional list of vector-store memory IDs produced for this
                file, so a later re-index can delete stale chunks before re-adding.
        """
        record = dict(info)
        if memory_ids is not None:
            record["memory_ids"] = list(memory_ids)
        self._tracked[filepath] = record

    def get_memory_ids(self, filepath: str, key: str = "memory_ids") -> List[str]:
        """Return the memory IDs previously stored for a file (empty if none).

        ``key="partial_ids"``: only those that an incomplete run left.
        """
        tracked = self._tracked.get(filepath)
        if not tracked:
            return []
        return list(tracked.get(key, []))
    
    def has_changed(self, filepath: str) -> bool:
        """
        Check if file has changed since last indexing.
        
        Args:
            filepath: Path to file
            
        Returns:
            True if file is new or changed
        """
        if filepath not in self._tracked:
            return True
        
        try:
            current = self.get_file_info(filepath)
            tracked = self._tracked[filepath]
            
            # Compare hash
            if current["hash"] != tracked["hash"]:
                return True
            
            # Compare mtime as backup
            if current["mtime"] != tracked["mtime"]:
                return True
            
            return False
        except OSError:
            return True
    
    def save(self) -> None:
        """Save state to file."""
        if not self._state_file:
            return
        
        try:
            os.makedirs(os.path.dirname(self._state_file) or ".", exist_ok=True)
            from ..utils.atomic_io import atomic_write_json
            atomic_write_json(self._state_file, self._tracked, indent=2)
        except (OSError, IOError) as e:
            logger.warning("Failed to save index state %s: %s", self._state_file, e)
    
    def load(self) -> None:
        """Load state from file."""
        if not self._state_file or not os.path.exists(self._state_file):
            return
        
        try:
            with open(self._state_file, "r", encoding="utf-8") as f:
                self._tracked = json.load(f)
        except (OSError, IOError, json.JSONDecodeError) as e:
            # Surface this: an empty state forces a full (costly) re-index.
            logger.warning("Index state %s unreadable (%s); re-indexing", self._state_file, e)
            self._tracked = {}
    
    def clear(self) -> None:
        """Clear all tracked files."""
        self._tracked = {}
        if self._state_file and os.path.exists(self._state_file):
            try:
                os.remove(self._state_file)
            except OSError:
                pass


def _find_stored_files(paths: List[str], entries: list) -> Set[str]:
    """Those of ``paths`` that ``entries`` come from. For records without ids.

    An entry names its file but not the folder, so its text has to stand in the
    file, and in only one of that name. That is no proof that the entry is not
    from another folder, so nothing may be deleted because of it.
    """
    from .knowledge import DOCUMENT_EXTENSIONS
    named: Dict[str, Set[str]] = {}
    for entry in entries:
        named.setdefault(entry.metadata.get("filename"), set()).add(entry.text)
    files: Dict[str, Dict[str, str]] = {}
    for path in paths:
        name = os.path.basename(path)
        if name in named:
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    files.setdefault(name, {})[path] = f.read()
            except OSError:
                continue  # gone: there is nothing to skip
    converted = tuple(e for kind, ends in DOCUMENT_EXTENSIONS.items() if kind != "text" for e in ends)
    found: Set[str] = set()
    for name, contents in files.items():
        if len(contents) == 1 and name.lower().endswith(converted):
            found.update(contents)  # the text of a PDF is not in the file as it is
        for text in filter(None, named[name]):
            owners = [path for path, content in contents.items() if text in content]
            if len(owners) == 1:
                found.update(owners)
    return found


def load_file_tracker(knowledge: Any, state_dir: str, scope: Dict[str, Any]) -> FileTracker:
    """The state of the folder's files as indexed for one scope (user, agent, run).

    Older versions kept one state for all scopes. A file in it counts for this
    scope only if the store holds its chunks here, and only those are taken over:
    the chunks of a record are deleted when the file is indexed again. Chunks of a
    record without ids therefore stay.
    """
    scope = {key: value or None for key, value in scope.items()}
    key = hashlib.sha256(json.dumps(scope, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    tracker = FileTracker(os.path.join(state_dir, f".index_state-{key}.json"))
    if os.path.exists(tracker._state_file):
        tracker.load()
        return tracker
    shared = FileTracker(os.path.join(state_dir, ".index_state.json"))
    shared.load()
    if not shared._tracked:
        return tracker
    entries = _list_entries(knowledge, scope)
    if entries is None:
        raise RuntimeError("The stored knowledge could not be listed, so nothing is indexed now")
    # A search for a user also finds what that user stored for one agent or run.
    own = [e for e in entries if not any(e.metadata.get(k) for k, value in scope.items() if value is None)]
    stored = {e.id for e in own}
    ids = {path: [i for i in record.get("memory_ids") or [] if i] for path, record in shared._tracked.items()}
    found = _find_stored_files([path for path in ids if not ids[path]], own)
    for path, record in shared._tracked.items():
        recorded = ids[path]
        held = [i for i in recorded if i in stored]
        if len(held) < len(recorded):
            record = {**record, "hash": None}  # not complete here: index it again
        if held or path in found:
            tracker._tracked[path] = {**record, "memory_ids": held}
    return tracker


def _content_hash(path: str) -> str:
    """Digest of the whole file, read in blocks: about 4 ms per MB, far less than embedding it.

    ``FileTracker`` only looks at the time and size of a large file.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _source_id(source: Any) -> str:
    """Identity of a source that survives edits: its path, or a digest of raw text."""
    source = str(source)
    if os.path.exists(source):
        return os.path.abspath(source)
    return f"text:{hashlib.sha256(source.encode('utf-8')).hexdigest()}"


def partition_key(name: Optional[str], sources: List[Any]) -> str:
    """Agent id to store an agent's own sources under; the same after a restart."""
    key = json.dumps([name, sorted(_source_id(s) for s in sources)])
    return f"kb-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:32]}"


def _list_entries(knowledge: Any, scope: Dict[str, Any]) -> Optional[list]:
    """All entries in ``scope``; None when the store failed to list them."""
    from .models import SearchResult, normalize_search_result
    try:
        found = knowledge.memory.get_all(**scope, limit=1_000_000)
    except (AttributeError, TypeError, NotImplementedError) as e:
        logger.debug("The knowledge store cannot list its entries: %s", e)
        return []
    except Exception as e:
        found = SearchResult(metadata={"error": str(e)})
    if not isinstance(found, SearchResult):
        found = normalize_search_result(found)
    if isinstance(found.metadata, dict) and found.metadata.get("error") is not None:  # a list with mem0's graph
        logger.warning("Could not list the stored knowledge: %s", found.metadata["error"] or "no reason given")
        return None
    return found.results


def stored_entries(knowledge: Any, scope: Dict[str, Any]) -> Optional[Dict[str, Optional[list]]]:
    """Group the entries that ``index_source`` stored in ``scope`` by source id.

    Returns None when the store failed to list them, which does not mean it is empty.
    """
    entries = _list_entries(knowledge, scope)
    if entries is None:
        logger.warning("The stored knowledge is unknown, so nothing is indexed now")
        return None
    stored: Dict[str, Optional[list]] = {}
    for entry in entries:
        source_id = (entry.metadata or {}).get("knowledge_source")
        if source_id:
            stored.setdefault(source_id, []).append(entry)
    return stored


def index_source(knowledge: Any, source: str, scope: Dict[str, Any], stored: Dict[str, Optional[list]]) -> None:
    """Store a file, the files of a folder or raw text, replacing outdated entries.

    The ``.praisonignore`` and ``.gitignore`` of a folder count, as in ``Knowledge.index``.
    ``stored`` comes from ``stored_entries``. A source found there unchanged and
    complete is skipped; ``None`` marks one that this run has already handled.
    """
    if not os.path.isdir(source):
        return _index_one(knowledge, source, scope, stored)
    from .knowledge import SUPPORTED_EXTENSIONS
    root = os.path.abspath(source)
    for source_id in [s for s in stored if s.startswith(os.path.join(root, "")) and not os.path.exists(s)]:
        _delete_entries(knowledge, stored.pop(source_id))
    ignored = IgnoreMatcher.from_directory(root).should_ignore
    paths, left_out = [], []
    for folder, _, names in os.walk(root):
        for name in names:
            path = os.path.join(folder, name)
            if name.lower().endswith(SUPPORTED_EXTENSIONS):
                (left_out if ignored(os.path.relpath(path, root)) else paths).append(path)
    if any(stored.get(path) for path in left_out):
        logger.warning("%s: files that its ignore files name are still in the knowledge store, from an earlier "
                       "run or another source; clear the store if they should not be there", root)
    if not paths:
        logger.warning("No supported files found in directory: %s", root)
    for path in paths:
        try:
            _index_one(knowledge, path, scope, stored)
        except Exception as e:
            logger.warning("Failed to process file %s: %s", path, e)


def _index_one(knowledge: Any, source: str, scope: Dict[str, Any], stored: Dict[str, Optional[list]]) -> None:
    from .cloud import is_cloud_source
    from .knowledge import EmptySourceError
    is_file, is_cloud = os.path.exists(source), is_cloud_source(source)
    source_id = _source_id(source)
    entries = stored.get(source_id, [])
    if entries is None:
        return
    # Settings that shape the stored chunks count too, so changing one indexes again.
    config = getattr(knowledge, "config", None) or {}
    embedder = config.get("embedder") or {}
    source_hash = hashlib.sha256(json.dumps([
        _content_hash(source) if is_file else source_id,
        config.get("chunker"),
        embedder.get("provider"), (embedder.get("config") or {}).get("model")
        or os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),  # as Chroma does
    ], sort_keys=True, default=str).encode("utf-8")).hexdigest()
    # The object behind a cloud URI can change while the URI does not: always fetch it.
    if entries and not is_cloud \
            and all(e.metadata.get("source_hash") == source_hash for e in entries) \
            and len(entries) >= entries[0].metadata.get("chunks", 1):
        return
    stored[source_id] = None
    # Old entries stay readable until the new ones are stored. mem0 may instead
    # merge new text into an old entry, so there they have to go first. So does what
    # a cut-short run left (two such halves would count as a whole) and what has no
    # hash because its embedding failed.
    store = getattr(knowledge, "memory", None)
    merges = getattr(store, "merges_entries", False)
    unembedded = getattr(store, "unembedded", 0)
    first, later = [], []
    for e in entries:
        entry_hash = e.metadata.get("source_hash")
        incomplete = entry_hash is None or (not is_cloud and entry_hash == source_hash)
        (first if merges or incomplete else later).append(e)
    if not _delete_entries(knowledge, first):
        raise RuntimeError(f"Could not remove outdated entries of {source_id}; trying again on the next start")
    entries = later
    metadata = {"knowledge_source": source_id, "source_hash": source_hash}
    try:
        result = (knowledge.add if is_file or is_cloud else knowledge.store)(source, metadata=metadata, **scope)
    except EmptySourceError:
        _delete_entries(knowledge, entries)  # the file no longer has any text to read
        raise
    except (Exception, KeyboardInterrupt, SystemExit, GeneratorExit):
        raise
    except BaseException as e:
        # A native backend's panic must not end the process (issue #4376).
        raise RuntimeError(f"Knowledge indexing backend crashed on {source}") from e
    failed = result.get("failed_chunks") if isinstance(result, dict) else not getattr(result, "success", True)
    failed = failed or getattr(store, "unembedded", 0) != unembedded
    if result and not failed:
        _delete_entries(knowledge, entries)
    elif entries:
        logger.warning("Could not update %s in the knowledge store; keeping its old entries", source_id)


def _delete_entries(knowledge: Any, entries: Optional[list]) -> bool:
    """Delete ``entries``; False when the store kept any of them."""
    failed = [entry.id for entry in entries or [] if knowledge.memory.delete(entry.id) is False]
    if failed:
        logger.warning("Could not delete outdated knowledge entries %s", failed)
    return not failed


class _Listing:
    """The ``knowledge`` that ``stored_entries`` reads, noting whether its store can list at all.

    A lost connection, a timeout or a locked SQLite file passes; any other error
    of ``get_all`` is taken as the store having no listing.
    """

    supported = True

    def __init__(self, knowledge: Any):
        self._knowledge, self.memory = knowledge, self

    def get_all(self, **kwargs: Any) -> Any:
        import sqlite3
        store = self._knowledge.memory  # An error on opening the store says nothing about its listing
        try:
            return store.get_all(**kwargs)
        except (OSError, sqlite3.OperationalError):
            raise
        except Exception as e:
            self.supported = False
            if not isinstance(e, (AttributeError, TypeError, NotImplementedError)):
                logger.warning("The knowledge store cannot list its entries, so each start indexes again: %s", e)
            raise NotImplementedError(str(e)) from e


def partition_entries(knowledge: Any, partition: Dict[str, Any], agent_id: str) -> Optional[Dict[str, Optional[list]]]:
    """``stored_entries`` of an agent's own ``partition``.

    In a store that cannot list, the copies of earlier starts are neither skipped
    nor replaced. ``partition`` then moves to ``agent_id``, which is new for every
    ``Agent``, so that a search does not return them all. A partition that the user
    named is ``agent_id`` already and keeps them, which the log says.
    """
    listing = _Listing(knowledge)
    stored = stored_entries(listing, partition)
    if not listing.supported:
        if partition["agent_id"] == agent_id:  # Named by the user, maybe shared: it cannot move
            logger.warning("Knowledge partition %r keeps the copies of earlier starts, also outdated ones, "
                           "because its store cannot list them. Delete them there after a source changed.", agent_id)
        partition["agent_id"] = agent_id
    return stored
