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
from glob import escape, glob
from typing import Any, Dict, List, Optional, Set, Tuple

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
    - * matches any sequence of characters except /
    - ** matches any path segments
    - / at the start or in the middle ties a pattern to the root folder
    - a pattern that matches a folder covers everything in it
    - \\ makes the next character plain
    - ! negates a pattern
    - # starts a comment
    """
    
    # Windows does not tell "A" from "a" in file names, and neither does git there.
    _ignore_case = os.path.normcase("A") == "a"
    
    def __init__(self, patterns: Optional[List[str]] = None):
        """
        Initialize with patterns.
        
        Args:
            patterns: List of gitignore-style patterns
        """
        self._rules: List[str] = []
        for line in patterns or []:
            # Spaces at the end do not count, except one after a backslash
            body = line.strip()
            if (len(body) - len(body.rstrip("\\"))) % 2 and line.lstrip().startswith(body + " "):
                body += " "
            if not body.startswith("#") and body not in ("", "!", "/", "!/"):
                self._rules.append(body)
    
    def should_ignore(self, path: str, is_folder: bool = False) -> bool:
        """
        Check if path should be ignored.
        
        Follows gitignore semantics: ancestor directories are checked top-down
        (once a parent directory is ignored, nothing inside it can be
        re-included), and the last matching rule for each path decides.
        
        Args:
            path: Path to check (relative or absolute)
            is_folder: The path names a folder, so a rule such as "build/" matches it
            
        Returns:
            True if path should be ignored
        """
        if not self._rules:
            return False
        # Normalize path
        path = path.replace("\\", "/")
        while path.startswith("./"):
            path = path[2:]
        if path.endswith("/") and len(path) > 1:
            path = path.rstrip("/")
            is_folder = True
        if not path or path == "/":
            return False

        # As in git, once any parent directory is ignored, nothing inside it can
        # be re-included by a later negation rule.
        idx = path.find("/")
        while idx != -1:
            ancestor = path[:idx]
            if ancestor and not ancestor.endswith("/") and not (len(ancestor) == 2 and ancestor[1] == ":"):
                if self._matches_rules(ancestor, is_folder=True):
                    return True
            idx = path.find("/", idx + 1)

        return self._matches_rules(path, is_folder=is_folder)

    def _matches_rules(self, path: str, is_folder: bool) -> bool:
        """Whether the last rule directly matching ``path`` ignores it."""
        for rule in reversed(self._rules):
            keeps, pattern = rule.startswith("!"), rule.removeprefix("!")
            if self._matches(path, pattern, is_folder):
                return not keeps
        return False

    def can_skip_folder(self, folder: str) -> bool:
        """Whether nothing in the folder can be wanted, so that it need not be read."""
        return self.should_ignore(folder, is_folder=True)

    def _matches(self, path: str, pattern: str, is_folder: bool) -> bool:
        """Check if the pattern directly matches the path."""
        if self._ignore_case:
            path, pattern = path.lower(), pattern.lower()
        if "/" not in pattern[:-1]:
            # As in git, only a pattern without a slash matches at every depth.
            pattern = "**/" + pattern
        return self._matches_recursive(path, pattern, is_folder)
    
    @staticmethod
    def _matches_recursive(path: str, pattern: str, is_folder: bool = False) -> bool:
        """Match an anchored pattern directly against a path (not its descendants)."""
        while path.startswith("./"):
            path = path[2:]
        pattern = pattern[1:] if pattern.startswith("/") else pattern
        directory_only = pattern.endswith("/")
        if directory_only:
            if not is_folder:
                return False
            pattern = pattern[:-1]

        tokens = []
        i = 0
        while i < len(pattern):
            char = pattern[i]
            if char == "\\":
                # No path holds a backslash, so one at the very end matches nothing.
                tokens.append(("literal", pattern[i + 1:i + 2] or char))
                i += 2
                continue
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

        # A row records which path suffixes match the remaining tokens. Only the
        # end of the path can complete a direct match; ancestor directories are
        # checked separately by should_ignore().
        size = len(path)
        reachable = [False] * size + [True]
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
        Load the .gitignore and .praisonignore of a directory.
        
        A rule in .praisonignore wins over one in .gitignore. A .gitignore that
        only keeps the whole directory out of git ("*") says nothing about its
        files, so that rule does not count; its other rules do.
        
        Args:
            directory: Directory to search
            
        Returns:
            IgnoreMatcher with loaded patterns
        """
        patterns = []
        for name in (".gitignore", ".praisonignore"):
            try:
                with open(os.path.join(directory, name), "r", encoding="utf-8-sig", errors="replace") as f:
                    rules = cls(patterns=f.read().splitlines())._rules
            except OSError:
                continue
            if name == ".gitignore" and all(rule.startswith(("!.", "!/.")) for rule in rules if rule.startswith("!")):
                rules = [rule for rule in rules if rule not in ("*", "/*", "**", "/**")]
            patterns.extend(rules)
        
        return cls(patterns=patterns)


class FileTracker:
    """
    Track file hashes and modification times for incremental indexing.
    
    Persists state to a JSON file for cross-session tracking.
    """
    
    def __init__(self, state_file: Optional[str] = None, root: Optional[str] = None):
        """
        Initialize tracker.
        
        Args:
            state_file: Path to state file for persistence
            root: Folder that the records name their files from, so that they
                still count after a move or when the path is written differently.
                Without it a file is known by its path as given.
        """
        self._state_file = state_file
        self._root = root
        self._registry_file: Optional[str] = None
        self._registered = False
        self._sibling_ids_cache: Optional[Set[str]] = None
        self._tracked: Dict[str, Dict[str, Any]] = {}
    
    def _key(self, filepath: str) -> str:
        return os.path.relpath(filepath, self._root) if self._root else filepath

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
        self._tracked[self._key(filepath)] = record

    def _drop_memory_ids(self, filepath: str, deleted: List[str], still_stale: List[str]) -> None:
        """Take ``deleted`` out of the file's record; ``still_stale`` are to be tried again."""
        record = self._tracked.get(self._key(filepath))
        if record is not None:
            record["memory_ids"] = [i for i in record.get("memory_ids") or [] if i not in deleted]
            record["stale_ids"] = list(still_stale)

    def forget(self, filepath: str) -> None:
        """Drop the record of a file."""
        self._tracked.pop(self._key(filepath), None)

    def files(self) -> List[str]:
        """The path of every file that has a record."""
        return [os.path.join(self._root, key) if self._root else key for key in self._tracked]

    def get_memory_ids(self, filepath: str, key: str = "memory_ids") -> List[str]:
        """Return the memory IDs previously stored for a file (empty if none).

        ``key="partial_ids"``: only those that an incomplete run left.
        """
        tracked = self._tracked.get(self._key(filepath))
        if not tracked:
            return []
        return list(tracked.get(key, []))
    
    def _get_file_hash(self, filepath: str) -> Optional[str]:
        """Return the last recorded content hash for a tracked file, if any."""
        tracked = self._tracked.get(self._key(filepath))
        if not tracked:
            return None
        return tracked.get("hash")

    def _other_memory_ids(self, filepath: str) -> Set[str]:
        """The memory IDs that the records of all other files hold (including sibling folders)."""
        own = self._key(filepath)
        shared = {
            i for key, record in self._tracked.items()
            if key != own for i in record.get("memory_ids") or ()
        }
        if self._registry_file and self._state_file:
            if self._sibling_ids_cache is None:
                self._sibling_ids_cache = _sibling_memory_ids(self._registry_file, self._state_file)
            shared.update(self._sibling_ids_cache)
        return shared

    def has_changed(self, filepath: str) -> bool:
        """
        Check if file has changed since last indexing.
        
        Args:
            filepath: Path to file
            
        Returns:
            True if file is new or changed
        """
        if self._key(filepath) not in self._tracked:
            return True
        
        try:
            current = self.get_file_info(filepath)
            tracked = self._tracked[self._key(filepath)]
            
            # Compare hash
            if current["hash"] != tracked.get("hash"):
                return True
            
            # Compare mtime as backup
            if current["mtime"] != tracked.get("mtime"):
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
            if self._registry_file and not self._registered:
                _register_folder_state(self._registry_file, self._state_file)
                self._registered = True
            self._sibling_ids_cache = None
        except (OSError, IOError) as e:
            logger.warning("Failed to save index state %s: %s", self._state_file, e)
    
    def load(self) -> None:
        """Load state from file."""
        if not self._state_file or not os.path.exists(self._state_file):
            return
        
        try:
            with open(self._state_file, "r", encoding="utf-8") as f:
                tracked = json.load(f)
            if not isinstance(tracked, dict) or not all(isinstance(r, dict) for r in tracked.values()):
                raise ValueError("not a record of files")
            self._tracked = tracked
        except (OSError, ValueError) as e:
            # Surface this: an empty state forces a full (costly) re-index.
            logger.warning("Index state %s unreadable (%s); re-indexing", self._state_file, e)
            self._tracked = {}
    
    def clear(self) -> None:
        """Clear all tracked files."""
        self._tracked = {}
        self._registered = False
        self._sibling_ids_cache = None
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


# A setting whose name ends like this holds a secret; "keyspace" or "tokenizer" do not
_SECRET_SETTING = re.compile(
    "(password|passwd|secrets?|credentials?|token|(api|access|account|private|secret)[_-]?key(_id)?|^key)$", re.I)


_SECRET_PARAMETER = re.compile(_SECRET_SETTING.pattern + "|^auth|(auth|signature)$|^sig$", re.I)


def _store_identity(knowledge: Any) -> Any:
    """The settings of the knowledge store without its secrets."""
    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()
                    if not _SECRET_SETTING.search(str(k))}
        # An address can hold a user and password, also as parameters
        if "://" not in str(value):
            return value
        address = re.sub(r"(?<=://)[^/@]*@", "", str(value))
        # Only the parameters that log in; others, as a schema, can select another store
        address = re.sub(r"(?<=[?&])([^=&]*)=[^&]*&?",
                         lambda m: "" if _SECRET_PARAMETER.search(m.group(1)) else m.group(0), address)
        return address.rstrip("?&")
    return clean((getattr(knowledge, "config", None) or {}).get("vector_store"))


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _name_from_root(path: str, root: str) -> str:
    """An older record names a file as the caller wrote it, maybe before the folder moved."""
    try:
        name = os.path.relpath(path, root)
    except ValueError:  # another drive
        name = os.pardir
    if name.split(os.sep)[0] != os.pardir:
        return name
    parts = os.path.normpath(path).split(os.sep)
    ends = (os.path.join(*parts[i:]) for i in range(1, len(parts)))
    return next((end for end in ends if os.path.exists(os.path.join(root, end))), path)


def _folder_registry_file(knowledge: Any, scope: Dict[str, Any]) -> str:
    """Path to the per-(store, scope) folder-state registry under ``get_state_dir()/knowledge``."""
    normalized = {key: value or None for key, value in scope.items()}
    store_digest = _digest(_partition_store_identity(knowledge))
    return os.path.join(_partition_state_dir(), f".folder_registry-{store_digest}-{_digest(normalized)}.json")


def _register_folder_state(registry_file: str, state_file: str) -> None:
    """Record ``state_file`` in the per-(store, scope) folder registry atomically."""
    from ..utils.atomic_io import update_json

    abs_state = os.path.abspath(state_file)

    def _validate(data: Any) -> None:
        if not isinstance(data, dict) or (
            "state_files" in data and not isinstance(data["state_files"], list)
        ):
            raise ValueError("not a folder registry")

    def _mutate(data: Dict[str, Any]) -> None:
        existing = data.get("state_files")
        files = [p for p in (existing if isinstance(existing, list) else []) if isinstance(p, str)]
        pruned = [p for p in files if p == abs_state or os.path.exists(p)]
        if abs_state not in pruned:
            pruned.append(abs_state)
        data["state_files"] = pruned

    try:
        os.makedirs(os.path.dirname(registry_file) or ".", exist_ok=True)
        update_json(
            registry_file,
            _mutate,
            default=lambda: {"state_files": []},
            validate=_validate,
            indent=2,
        )
    except (OSError, IOError, ValueError) as e:
        logger.debug("Could not update knowledge folder registry %s: %s", registry_file, e)


def _prune_folder_registry(registry_file: str, missing: Set[str]) -> None:
    """Lazily remove missing sibling state file paths from ``registry_file``."""
    from ..utils.atomic_io import update_json

    def _validate(data: Any) -> None:
        if not isinstance(data, dict) or (
            "state_files" in data and not isinstance(data["state_files"], list)
        ):
            raise ValueError("not a folder registry")

    def _mutate(data: Dict[str, Any]) -> None:
        existing = data.get("state_files")
        if not isinstance(existing, list):
            return
        data["state_files"] = [
            p for p in existing
            if isinstance(p, str) and (p not in missing or os.path.exists(p))
        ]

    try:
        update_json(
            registry_file,
            _mutate,
            default=lambda: {"state_files": []},
            validate=_validate,
            indent=2,
        )
    except (OSError, IOError, ValueError) as e:
        logger.debug("Could not prune knowledge folder registry %s: %s", registry_file, e)


def _sibling_memory_ids(registry_file: str, own_state_file: str) -> Set[str]:
    """Return memory IDs referenced by sibling folders indexed into the same store and scope."""
    if not registry_file or not os.path.exists(registry_file):
        return set()
    try:
        with open(registry_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        logger.debug("Could not read knowledge folder registry %s: %s", registry_file, e)
        return set()
    entries = data.get("state_files") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return set()
    abs_own = os.path.abspath(own_state_file)
    shared: Set[str] = set()
    missing: Set[str] = set()
    for path in entries:
        if not isinstance(path, str):
            continue
        abs_path = os.path.abspath(path)
        if abs_path == abs_own:
            continue
        if not os.path.exists(abs_path):
            missing.add(path)
            continue
        try:
            with open(abs_path, "r", encoding="utf-8") as f:
                tracked = json.load(f)
        except (OSError, ValueError) as e:
            logger.debug("Could not read sibling index state %s: %s", abs_path, e)
            continue
        if isinstance(tracked, dict):
            for record in tracked.values():
                if isinstance(record, dict):
                    shared.update(i for i in (record.get("memory_ids") or ()) if i)
    if missing:
        _prune_folder_registry(registry_file, missing)
    return shared


def load_file_tracker(knowledge: Any, state_dir: str, scope: Dict[str, Any]) -> FileTracker:
    """The state of the folder's files as indexed for one scope (user, agent, run) of one store.

    Older versions kept one state for all stores or even all scopes, and the
    address of a store changes when its project moves. A file in such a state
    counts here only if this store holds its chunks in this scope, and only those
    are taken over: the chunks of a record are deleted when the file is indexed
    again. Chunks of a record without ids therefore stay.
    """
    scope = {key: value or None for key, value in scope.items()}
    root = os.path.dirname(os.path.abspath(state_dir))
    of_scope = os.path.join(state_dir, f".index_state-{_digest(scope)}")
    registry_file = _folder_registry_file(knowledge, scope)
    tracker = FileTracker(f"{of_scope}-{_digest(_store_identity(knowledge))}.json", root)
    tracker._registry_file = registry_file
    if os.path.exists(tracker._state_file):
        tracker.load()
        _register_folder_state(registry_file, tracker._state_file)
        tracker._registered = True
        if any(record.get("memory_ids") for record in tracker._tracked.values()):
            _forget_lost(knowledge, tracker, scope)
        return tracker
    others = sorted(glob(f"{escape(of_scope)}-*.json"), key=os.path.getmtime, reverse=True)
    entries = None
    for state_file in [*others, f"{of_scope}.json", os.path.join(state_dir, ".index_state.json")]:  # newest first
        older = FileTracker(state_file, root)
        older.load()
        if not older._tracked:
            continue
        if entries is None:
            entries = _list_entries(knowledge, scope)
        if entries is None:
            raise RuntimeError("The stored knowledge could not be listed, so nothing is indexed now")
        if entries is not _CANNOT_LIST:
            _take_over(tracker, older, entries, scope)
        elif state_file == f"{of_scope}.json":  # Its only state until now: nothing better is known
            tracker._tracked = {_name_from_root(p, root): record for p, record in older._tracked.items()}
        if tracker._tracked:
            break
    return tracker


def _forget_lost(knowledge: Any, tracker: FileTracker, scope: Dict[str, Any]) -> None:
    """Index again the files whose chunks are no longer in the store.

    A store that merges entries can drop individual chunks by design, so a file
    with recorded IDs is considered lost when none of its IDs remain (or when
    the scope is empty).
    """
    merges = getattr(getattr(knowledge, "memory", None), "merges_entries", False)
    entries = _list_entries(knowledge, scope)
    if entries is None or entries is _CANNOT_LIST:
        return
    stored = {entry.id for entry in entries}
    lost = []
    for record in tracker._tracked.values():
        ids = [i for i in record.get("memory_ids") or [] if i]
        if merges:
            ok = any(i in stored for i in ids) if ids else bool(stored)
        else:
            ok = stored.issuperset(ids)
        if not ok:
            lost.append(record)
    if lost:
        logger.warning("The knowledge store lost chunks of %d file(s) in %s; indexing them again",
                       len(lost), tracker._root)
        for record in lost:
            record["hash"] = None


def _take_over(tracker: FileTracker, older: FileTracker, entries: list, scope: Dict[str, Any]) -> None:
    """Copy the records of ``older`` whose chunks are among ``entries``."""
    # A search for a user also finds what that user stored for one agent or run.
    own = [e for e in entries if not any(e.metadata.get(k) for k, value in scope.items() if value is None)]
    stored = {e.id for e in own}
    ids: Dict[str, List[str]] = {}
    records: Dict[str, Dict[str, Any]] = {}
    for path, record in older._tracked.items():
        path = os.path.join(tracker._root, _name_from_root(path, tracker._root)
                            if os.path.basename(older._state_file).count("-") < 2 else path)
        recorded = [i for i in record.get("memory_ids") or [] if i]
        if path in records:  # indexed once for each way to write its path: replace all of that
            recorded, record = ids[path] + recorded, {**record, "hash": None}
        ids[path], records[path] = recorded, record
    found = _find_stored_files([path for path in ids if not ids[path]], own)
    for path, record in records.items():
        held = [i for i in ids[path] if i in stored]
        if len(held) < len(ids[path]):
            record = {**record, "hash": None}  # not complete here: index it again
        if held or path in found:
            tracker.mark_indexed(path, record, memory_ids=held)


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


_CANNOT_LIST: list = []  # what ``_list_entries`` returns for a store without a listing


def _list_entries(knowledge: Any, scope: Dict[str, Any], limit: int = 1_000_000) -> Optional[list]:
    """The entries in ``scope``; None when the store failed to list them."""
    from .models import SearchResult, normalize_search_result
    try:
        found = knowledge.memory.get_all(**scope, limit=limit)
    except (AttributeError, TypeError, NotImplementedError) as e:
        logger.debug("The knowledge store cannot list its entries: %s", e)
        return _CANNOT_LIST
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


def _source_hash(knowledge: Any, source: str, is_file: bool, source_id: str) -> str:
    """Hash of a source's contents together with chunker/embedder settings."""
    config = getattr(knowledge, "config", None) or {}
    embedder = config.get("embedder") or {}
    return hashlib.sha256(json.dumps([
        _content_hash(source) if is_file else source_id,
        config.get("chunker"),
        embedder.get("provider"), (embedder.get("config") or {}).get("model")
        or os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),  # as Chroma does
    ], sort_keys=True, default=str).encode("utf-8")).hexdigest()


def index_source(knowledge: Any, source: str, scope: Dict[str, Any], stored: Dict[str, Optional[list]]) -> Optional[str]:
    """Store a file, the files of a folder or raw text, replacing outdated entries.

    The ``.praisonignore`` and ``.gitignore`` of a folder count, as in ``Knowledge.index``.
    ``stored`` comes from ``stored_entries``. A source found there unchanged and
    complete is skipped; ``None`` marks one that this run has already handled.
    Returns None on success or a short failure summary for ingestion errors that
    the indexer catches internally.
    """
    if not os.path.isdir(source):
        ok, _, _ = _index_one(knowledge, source, scope, stored)
        return None if ok else "Ingestion failed"
    from .knowledge import EmptySourceError, SUPPORTED_EXTENSIONS
    root = os.path.abspath(source)
    state = stored if isinstance(stored, _PartitionState) else None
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
        logger.warning("No supported files found in directory: %s%s", root,
                       f" (its ignore files name all {len(left_out)})" if left_out else "")
    failed_hashes: Set[str] = set()
    failed_paths: List[str] = []
    preserved_hashes: Set[str] = set()
    added_ids: Set[str] = set()
    touched_ids: Set[str] = set()
    merges = getattr(getattr(knowledge, "memory", None), "merges_entries", False)
    root_prefix = os.path.join(root, "")
    all_gone_ids: Set[str] = set()
    gone_ids_by_hash: Dict[str, List[str]] = {}
    if merges:
        for sid, gone_list in list(stored.items()):
            if not sid.startswith(root_prefix) or os.path.exists(sid):
                continue
            for entry in (gone_list or ()):
                eid = getattr(entry, "id", None)
                if not eid:
                    continue
                all_gone_ids.add(eid)
                ehash = (getattr(entry, "metadata", None) or {}).get("source_hash")
                if ehash:
                    gone_ids_by_hash.setdefault(ehash, []).append(eid)
    for path in paths:
        try:
            ok, path_added, path_touched = _index_one(
                knowledge, path, scope, stored,
                gone_ids=all_gone_ids if (merges and state is not None) else None,
                gone_ids_by_hash=gone_ids_by_hash if (merges and state is not None) else None,
            )
        except EmptySourceError as e:
            logger.warning("Failed to process file %s: %s", path, e)
            continue
        except Exception as e:
            logger.warning("Failed to process file %s: %s", path, e)
            ok, path_added, path_touched = False, [], []
        added_ids.update(path_added)
        touched_ids.update(path_touched)
        if not ok:
            failed_paths.append(path)
            try:
                failed_hashes.add(_source_hash(knowledge, path, True, _source_id(path)))
            except OSError as hash_err:
                logger.debug("Could not hash failed file %s: %s", path, hash_err)
        elif merges and not path_added and state is None:
            # A listable merging store (e.g. mem0) may deduplicate a renamed file into its
            # existing entry via UPDATE/NONE without returning a new ADD id.
            try:
                preserved_hashes.add(_source_hash(knowledge, path, True, _source_id(path)))
            except OSError as hash_err:
                logger.debug("Could not hash merged file %s: %s", path, hash_err)
    keep_ids = added_ids | touched_ids
    skip_hashes = failed_hashes | preserved_hashes
    for source_id in [s for s in list(stored) if s.startswith(root_prefix) and not os.path.exists(s)]:
        gone_entries = list(stored.get(source_id) or [])
        if skip_hashes and any(
            (getattr(e, "metadata", None) or {}).get("source_hash") in skip_hashes
            for e in gone_entries
        ):
            continue
        to_delete = [e for e in (stored.pop(source_id) or []) if getattr(e, "id", None) not in keep_ids]
        if state is not None:
            seen = {e.id for e in to_delete} | keep_ids
            to_delete.extend(e for e in state.stale_entries(source_id) if e.id not in seen)
        kept = _delete_kept(knowledge, to_delete)
        if state is not None:
            state.set_record(source_id, entries=kept, stale_ids=[])
    if failed_paths:
        return f"{len(failed_paths)} file(s) failed to ingest in {source}"
    return None


def _index_one(
    knowledge: Any,
    source: str,
    scope: Dict[str, Any],
    stored: Dict[str, Optional[list]],
    *,
    gone_ids: Optional[Set[str]] = None,
    gone_ids_by_hash: Optional[Dict[str, List[str]]] = None,
) -> Tuple[bool, List[str], List[str]]:
    from .cloud import is_cloud_source
    from .knowledge import EmptySourceError
    from .models import SearchResultItem
    is_file, is_cloud = os.path.exists(source), is_cloud_source(source)
    source_id = _source_id(source)
    entries = stored.get(source_id, [])
    if entries is None:
        return True, [], []
    state = stored if isinstance(stored, _PartitionState) else None
    if state is not None:
        pending_stale = state.stale_entries(source_id)
        if pending_stale:
            state.set_record(source_id, stale_ids=[e.id for e in _delete_kept(knowledge, pending_stale)])
    # Settings that shape the stored chunks count too, so changing one indexes again.
    source_hash = _source_hash(knowledge, source, is_file, source_id)
    # The object behind a cloud URI can change while the URI does not: always fetch it.
    if entries and not is_cloud \
            and all(e.metadata.get("source_hash") == source_hash for e in entries) \
            and len(entries) >= entries[0].metadata.get("chunks", 1):
        return True, [e.id for e in entries if getattr(e, "id", None)], []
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
    kept_first = _delete_kept(knowledge, first)
    if state is not None and first:
        state.set_record(source_id, entries=kept_first + later)
    if kept_first:
        raise RuntimeError(f"Could not remove outdated entries of {source_id}; trying again on the next start")
    entries = later
    metadata = {"knowledge_source": source_id, "source_hash": source_hash}
    try:
        result = (knowledge.add if is_file or is_cloud else knowledge.store)(source, metadata=metadata, **scope)
    except EmptySourceError:
        kept = _delete_kept(knowledge, entries)  # the file no longer has any text to read
        if state is not None:
            state.set_record(source_id, entries=kept)
        raise
    except (Exception, KeyboardInterrupt, SystemExit, GeneratorExit):
        raise
    except BaseException as e:
        # A native backend's panic must not end the process (issue #4376).
        raise RuntimeError(f"Knowledge indexing backend crashed on {source}") from e
    failed = result.get("failed_chunks") if isinstance(result, dict) else not getattr(result, "success", True)
    failed = failed or getattr(store, "unembedded", 0) != unembedded
    new_ids, touched_ids, deleted_ids = _extract_result_ids(result)
    if result and not failed:
        carried: List[str] = []
        if merges and state is not None and gone_ids:
            if touched_ids:
                carried.extend(i for i in touched_ids if i in gone_ids)
            if not new_ids and gone_ids_by_hash:
                carried.extend(
                    i for i in gone_ids_by_hash.get(source_hash, ())
                    if i not in deleted_ids
                )
            if carried:
                carried = list(dict.fromkeys(carried))
        recorded_ids = list(dict.fromkeys(new_ids + carried)) if carried else new_ids
        keep_set = set(recorded_ids) | set(touched_ids)
        to_delete = [e for e in entries if e.id not in keep_set] if keep_set else entries
        kept_later = _delete_kept(knowledge, to_delete)
        if state is not None:
            if recorded_ids:
                meta = {"knowledge_source": source_id, "source_hash": source_hash, "chunks": len(recorded_ids)}
                new_entries = [SearchResultItem(id=i, metadata=dict(meta)) for i in recorded_ids]
                stale = [i for i in state.stale_ids(source_id) + [e.id for e in kept_later] if i not in keep_set]
                state.set_record(source_id, entries=new_entries, stale_ids=stale)
            else:
                state.warn_untracked(source_id, kept_later)
        return True, recorded_ids, touched_ids
    else:
        if state is not None and new_ids:
            existing = {e.id for e in entries}
            meta = {"knowledge_source": source_id, "source_hash": None, "chunks": metadata.get("chunks", 1)}
            partial = [SearchResultItem(id=i, metadata=dict(meta)) for i in new_ids if i not in existing]
            if partial:
                state.set_record(source_id, entries=list(entries) + partial)
        if entries:
            logger.warning("Could not update %s in the knowledge store; keeping its old entries", source_id)
        return False, new_ids, touched_ids


def _extract_result_ids(result: Any) -> Tuple[List[str], List[str], Set[str]]:
    """Extract ``(added_ids, touched_ids, deleted_ids)`` from a ``Knowledge.add`` or ``Knowledge.store`` result.

    ``touched_ids`` collects ``UPDATE`` and ``NONE`` events (never ``DELETE``).
    """
    from .models import AddResult
    added: List[str] = []
    touched: List[str] = []
    deleted: Set[str] = set()

    def collect(item: Any) -> None:
        if isinstance(item, str) and item:
            added.append(item)
        elif isinstance(item, AddResult) and item.success:
            raw = (item.metadata or {}).get("raw_result")
            raw = raw.get("results") if isinstance(raw, dict) else raw
            if isinstance(raw, list) and raw:
                collect(raw)
            elif item.id:
                added.append(str(item.id))
        elif isinstance(item, dict):
            if isinstance(item.get("results"), list):
                collect(item["results"])
            elif item.get("id") is not None:
                event = str(item.get("event") or "ADD").upper()
                if event == "ADD":
                    added.append(str(item["id"]))
                elif event in ("UPDATE", "NONE"):
                    touched.append(str(item["id"]))
                elif event == "DELETE":
                    deleted.add(str(item["id"]))
        elif isinstance(item, (list, tuple)):
            for entry in item:
                collect(entry)
        elif isinstance(getattr(item, "results", None), (list, tuple)):
            collect(item.results)
        elif getattr(item, "id", None) is not None:
            added.append(str(item.id))

    if result:
        collect(result)
    return list(dict.fromkeys(added)), list(dict.fromkeys(touched)), deleted


def _result_ids(result: Any) -> List[str]:
    """Extract newly added entry IDs from a ``Knowledge.add`` or ``Knowledge.store`` result."""
    return _extract_result_ids(result)[0]


def _delete_kept(knowledge: Any, entries: Optional[list]) -> list:
    """Delete ``entries`` and return those the store kept."""
    if not entries:
        return []
    store = getattr(knowledge, "memory", None)
    if store is None or not callable(getattr(store, "delete", None)):
        kept = list(entries)
        logger.warning("Could not delete outdated knowledge entries %s", [e.id for e in kept])
        return kept
    kept = []
    exists = getattr(type(store), "exists", None)
    for entry in entries:
        try:
            if store.delete(entry.id) is False:
                still_there = exists(store, entry.id) if exists else (
                    store.get(entry.id) is not None if hasattr(store, "get") else True
                )
                if still_there:
                    kept.append(entry)
        except Exception as e:
            try:
                if exists and not exists(store, entry.id):
                    continue
            except Exception as check_err:
                logger.debug("Could not verify deletion of %s: %s", entry.id, check_err)
            kept.append(entry)
            logger.debug("Failed to delete knowledge entry %s: %s", entry.id, e)
    if kept:
        logger.warning("Could not delete outdated knowledge entries %s", [e.id for e in kept])
    return kept


def _delete_entries(knowledge: Any, entries: Optional[list]) -> bool:
    """Delete ``entries``; False when the store kept any of them."""
    return not _delete_kept(knowledge, entries)


def _partition_state_dir() -> str:
    from ..paths import get_state_dir
    return os.path.join(str(get_state_dir()), "knowledge")


def _partition_store_identity(knowledge: Any) -> Any:
    """Store identity with relative local paths resolved so cwd changes cannot collide."""
    identity = _store_identity(knowledge)
    if isinstance(identity, dict) and isinstance(identity.get("config"), dict):
        cfg = dict(identity["config"])
        for key in ("path", "db_path"):
            val = cfg.get(key)
            if isinstance(val, str) and val and "://" not in val and not os.path.isabs(val):
                cfg[key] = os.path.abspath(val)
        identity = {**identity, "config": cfg}
    return identity


def clear_partition_state(knowledge: Any, scope: Optional[Dict[str, Any]] = None) -> None:
    """Drop persisted local partition state for ``knowledge`` (optionally filtered by ``scope``)."""
    state_dir = _partition_state_dir()
    if not os.path.isdir(state_dir):
        return
    store_digest = _digest(_partition_store_identity(knowledge))
    for state_file in glob(os.path.join(state_dir, f".partition_state-{escape(store_digest)}-*.json")):
        if scope is not None:
            try:
                with open(state_file, "r", encoding="utf-8") as f:
                    file_scope = (json.load(f) or {}).get("scope")
                if not isinstance(file_scope, dict) or any(
                    v is not None and file_scope.get(k) != v for k, v in scope.items()
                ):
                    continue
            except (OSError, ValueError) as e:
                logger.debug("Could not inspect partition state %s: %s", state_file, e)
                continue
        try:
            os.remove(state_file)
        except OSError as e:
            logger.debug("Could not remove partition state %s: %s", state_file, e)


class _EmptyPartitionState(Exception):
    """Internal control-flow signal: merged partition state is empty and was removed."""


class _PartitionState(dict):
    """Local record of entries in a named partition whose store cannot list."""

    def __init__(self, state_file: str, scope: Dict[str, Any], partition_name: str):
        super().__init__()
        self._state_file, self._scope, self._partition_name = state_file, scope, partition_name
        self._records: Dict[str, Dict[str, Any]] = {}
        self._touched: Set[str] = set()
        self._warned_untracked = False

    @classmethod
    def load(cls, knowledge: Any, partition: Dict[str, Any]) -> "_PartitionState":
        from .models import SearchResultItem
        scope = {key: value or None for key, value in partition.items()}
        state_file = os.path.join(
            _partition_state_dir(),
            f".partition_state-{_digest(_partition_store_identity(knowledge))}-{_digest(scope)}.json",
        )
        state = cls(state_file, scope, str(partition.get("agent_id", "")))
        if not os.path.exists(state_file):
            return state
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                sources = (json.load(f) or {}).get("sources")
            if not isinstance(sources, dict):
                raise ValueError("not a partition state record")
            for source_id, record in sources.items():
                if not isinstance(record, dict):
                    continue
                valid = [
                    {"id": str(e["id"]), "source_hash": e.get("source_hash"), "chunks": e.get("chunks", 1)}
                    for e in (record.get("entries") or ())
                    if isinstance(e, dict) and e.get("id")
                ]
                stale = [str(i) for i in (record.get("stale_ids") or ()) if i]
                if valid or stale:
                    state._records[source_id] = {"entries": valid, "stale_ids": stale}
                    state[source_id] = [
                        SearchResultItem(
                            id=e["id"],
                            metadata={"knowledge_source": source_id, "source_hash": e["source_hash"], "chunks": e["chunks"]},
                        )
                        for e in valid
                    ]
        except (OSError, ValueError) as e:
            logger.warning("Partition state %s unreadable (%s); starting fresh", state_file, e)
            state._records.clear()
            state.clear()
        return state

    def stale_ids(self, source_id: str) -> List[str]:
        return list((self._records.get(source_id) or {}).get("stale_ids") or ())

    def stale_entries(self, source_id: str) -> list:
        from .models import SearchResultItem
        return [SearchResultItem(id=i, metadata={}) for i in self.stale_ids(source_id)]

    def set_record(self, source_id: str, *, entries: Optional[list] = None, stale_ids: Optional[List[str]] = None) -> None:
        current = self._records.get(source_id) or {"entries": [], "stale_ids": []}
        new_entries = current["entries"] if entries is None else [
            {
                "id": str(e.id),
                "source_hash": (getattr(e, "metadata", None) or {}).get("source_hash"),
                "chunks": (getattr(e, "metadata", None) or {}).get("chunks", 1),
            }
            for e in entries if getattr(e, "id", None)
        ]
        new_stale = current["stale_ids"] if stale_ids is None else list(dict.fromkeys(i for i in stale_ids if i))
        if new_entries or new_stale:
            self._records[source_id] = {"entries": new_entries, "stale_ids": new_stale}
        else:
            self._records.pop(source_id, None)
        self._touched.add(source_id)
        self.save()

    def warn_untracked(self, source_id: str, kept_later: list) -> None:
        if not self._warned_untracked:
            self._warned_untracked = True
            logger.warning(
                "Knowledge partition %r keeps the copies of earlier starts, also outdated ones, "
                "because its store cannot list them and returned no entry ids. "
                "Delete them there after a source changed.",
                self._partition_name,
            )
        self.set_record(source_id, entries=kept_later)

    def save(self) -> None:
        if not self._touched:
            return
        from ..utils.atomic_io import update_json

        touched = set(self._touched)
        snapshot = {s: self._records[s] for s in touched if s in self._records}

        def _validate(data: Any) -> None:
            if not isinstance(data, dict) or (
                "sources" in data and not isinstance(data["sources"], dict)
            ):
                raise ValueError("not a partition state record")

        def _mutate(data: Dict[str, Any]) -> None:
            sources = data.get("sources")
            merged = dict(sources) if isinstance(sources, dict) else {}
            for source_id in touched:
                if source_id in snapshot:
                    merged[source_id] = snapshot[source_id]
                else:
                    merged.pop(source_id, None)
            if not merged:
                try:
                    os.remove(self._state_file)
                except FileNotFoundError:
                    pass
                raise _EmptyPartitionState
            data.clear()
            data["scope"] = self._scope
            data["sources"] = merged

        try:
            try:
                update_json(
                    self._state_file,
                    _mutate,
                    default=lambda: {"scope": self._scope, "sources": {}},
                    validate=_validate,
                    indent=2,
                )
            except _EmptyPartitionState:
                pass
            self._touched.clear()
        except (OSError, IOError) as e:
            logger.warning("Failed to save partition state %s: %s", self._state_file, e)


class _Listing:
    """The ``knowledge`` that ``stored_entries`` reads, noting whether its store can list at all.

    A lost connection, a timeout or a locked SQLite file passes; any other error
    of ``get_all`` is taken as the store having no listing.
    """

    supported = True
    error: Optional[Exception] = None

    def __init__(self, knowledge: Any):
        self._knowledge, self.memory = knowledge, self

    def get_all(self, **kwargs: Any) -> Any:
        import sqlite3
        store = self._knowledge.memory  # An error on opening the store says nothing about its listing
        try:
            result = store.get_all(**kwargs)
        except (OSError, sqlite3.OperationalError):
            raise
        except Exception as e:
            self.supported = False
            self.error = e
            raise NotImplementedError(str(e)) from e
        if result is None:
            self.supported = False
            raise NotImplementedError("get_all() returned None")
        return result


def partition_entries(knowledge: Any, partition: Dict[str, Any], agent_id: str) -> Optional[Dict[str, Optional[list]]]:
    """``stored_entries`` of an agent's own ``partition``.

    In a store that cannot list, an unnamed partition moves to ``agent_id`` (new
    for every ``Agent``), while a named partition tracks its stored entry IDs
    locally in ``_PartitionState`` so unchanged sources are skipped and outdated
    copies are deleted.
    """
    listing = _Listing(knowledge)
    stored = stored_entries(listing, partition)
    if not listing.supported:
        unexpected = listing.error is not None and not isinstance(
            listing.error, (AttributeError, TypeError, NotImplementedError)
        )
        if partition["agent_id"] == agent_id:  # Named by the user, maybe shared: it cannot move
            if not callable(getattr(getattr(knowledge, "memory", None), "delete", None)):
                logger.warning(
                    "Knowledge partition %r keeps the copies of earlier starts, also outdated ones, "
                    "because its store cannot list or delete them. Delete them there after a source changed.",
                    agent_id,
                )
            elif unexpected:
                logger.warning(
                    "The knowledge store cannot list its entries; tracking partition %r locally: %s",
                    agent_id, listing.error,
                )
            return _PartitionState.load(knowledge, partition)
        if unexpected:
            logger.warning(
                "The knowledge store cannot list its entries, so each start indexes again: %s",
                listing.error,
            )
        partition["agent_id"] = agent_id
    return stored
