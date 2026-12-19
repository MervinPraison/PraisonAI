"""
Incremental Indexing Infrastructure for PraisonAI Agents.

Provides:
- CorpusStats: Statistics about indexed corpus
- IndexResult: Result of indexing operation
- IgnoreMatcher: .praisonignore pattern matching
- FileTracker: File hash/mtime tracking for incremental updates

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
from typing import Any, Dict, List, Optional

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
            if self._matches(path, pattern) or self._matches(basename, pattern):
                ignored = True
                break
        
        # Check include patterns (negation)
        if ignored:
            for pattern in self._include_patterns:
                if self._matches(path, pattern) or self._matches(basename, pattern):
                    return False
        
        return ignored
    
    def _matches(self, path: str, pattern: str) -> bool:
        """Check if path matches pattern."""
        # Handle ** for recursive matching
        if "**" in pattern:
            # Translate to an anchored regex: ** spans zero or more
            # directories, so "**/*.log" also matches a root-level "a.log"
            # while "docs/**" does not match "mydocs/a.txt" and a trailing
            # ".bak" does not slip through an unanchored search.
            if pattern.startswith("/"):
                pattern = pattern[1:]
            # Leading ./ is the same relative path. Absolute paths
            # (documented as accepted) are matched at component
            # boundaries below, so "private/**" still excludes
            # "/workspace/private/report.txt".
            while path.startswith("./"):
                path = path[2:]
            # Collapse adjacent recursive components: each **/ would
            # otherwise emit its own (?:.*/)? and backtrack badly.
            pattern = re.sub(r"(?:\*\*/)+(?=\*\*/|\*\*$|[^*])", "**/", pattern)
            pattern = re.sub(r"/\*\*(?:/\*\*)+$", "/**", pattern)
            # A trailing slash means directory-only: everything under
            # the matched directory is ignored too.
            directory_only = len(pattern) > 1 and pattern.endswith("/")
            if directory_only:
                pattern = pattern[:-1]
            parts = []
            i = 0
            while i < len(pattern):
                if pattern.startswith("/**/", i):
                    parts.append(r"/(?:.*/)?")
                    i += 4
                elif pattern.startswith("**/", i):
                    # Zero directories only when ** is a standalone
                    # component; after literal text ("public**/") the
                    # separator is required.
                    parts.append(r"(?:.*/)?" if i == 0 else r".*/")
                    i += 3
                elif pattern.startswith("/**", i) and i + 3 == len(pattern):
                    parts.append(r"/.*")
                    i += 3
                elif pattern.startswith("**", i):
                    parts.append(r".*")
                    i += 2
                elif pattern[i] == "*":
                    parts.append(r"[^/]*")
                    i += 1
                elif pattern[i] == "?":
                    parts.append(r"[^/]")
                    i += 1
                elif pattern[i] == "[":
                    # Glob class: only ! negates (^ is literal) and a ]
                    # right after [ or [! is a literal member.
                    j = i + 1
                    if j < len(pattern) and pattern[j] == "!":
                        j += 1
                    if j < len(pattern) and pattern[j] == "]":
                        j += 1
                    end = pattern.find("]", j)
                    if end == -1:
                        parts.append(re.escape(pattern[i]))
                        i += 1
                    else:
                        inner = pattern[i + 1:end]
                        negated = inner.startswith("!")
                        if negated:
                            inner = inner[1:]
                        inner = inner.replace("\\", r"\\").replace("]", r"\]")
                        if negated:
                            # A class matches within one component only.
                            # Escape a leading - so it stays literal
                            # instead of ranging from the separator.
                            if inner.startswith("-"):
                                inner = "\\" + inner
                            parts.append(f"[^/{inner}]")
                        else:
                            if inner.startswith("^"):
                                inner = "\\" + inner
                            # Positive classes stay in one component
                            # too: a range like [.-0] spans /.
                            parts.append(f"(?:(?![/])[{inner}])")
                        i = end + 1
                else:
                    parts.append(re.escape(pattern[i]))
                    i += 1
            if directory_only:
                # Require a descendant so a regular file with the
                # directory's name is not skipped.
                parts.append(r"/.*")
            regex = "".join(parts)
            try:
                # Absolute paths match at any component boundary;
                # relative paths stay anchored at the corpus root.
                candidates = [path]
                if path.startswith("/") or re.match(r"[A-Za-z]:/", path):
                    segments = path.split("/")
                    candidates += [
                        "/".join(segments[i:])
                        for i in range(1, len(segments))
                    ]
                for candidate in candidates:
                    if re.fullmatch(regex, candidate, re.DOTALL):
                        return True
                    # A matched directory excludes everything under it,
                    # so also test ancestor prefixes at component
                    # boundaries (callers check file paths only).
                    segments = candidate.split("/")
                    if any(
                        re.fullmatch(regex, "/".join(segments[:i]), re.DOTALL)
                        for i in range(1, len(segments))
                    ):
                        return True
                return False
            except re.error:
                return False
        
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
            with open(filepath, "r", encoding="utf-8") as f:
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
                with open(praison_ignore, "r", encoding="utf-8") as f:
                    patterns.extend(f.read().splitlines())
            except (OSError, IOError):
                pass
        
        # Also check .gitignore
        git_ignore = os.path.join(directory, ".gitignore")
        if os.path.exists(git_ignore):
            try:
                with open(git_ignore, "r", encoding="utf-8") as f:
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

    def get_memory_ids(self, filepath: str) -> List[str]:
        """Return the memory IDs previously stored for a file (empty if none)."""
        tracked = self._tracked.get(filepath)
        if not tracked:
            return []
        return list(tracked.get("memory_ids", []))
    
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
