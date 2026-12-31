"""
File-based Memory System for PraisonAI Agents.

Zero-dependency memory implementation using JSON files.
Provides short-term, long-term, entity, and episodic memory
without requiring any external packages.

Storage Structure:
    .praisonai/memory/{user_id}/
    ├── config.json           # Memory configuration
    ├── short_term.json       # Rolling buffer (recent context)
    ├── long_term.json        # Persistent facts/knowledge
    ├── entities.json         # Named entities
    ├── episodic/             # Date-based memories
    │   └── {date}.json
    └── summaries.json        # LLM-generated summaries
"""

import os
import json
import re
import time
import sys
import hashlib
import logging
from praisonaiagents._logging import get_logger
from praisonaiagents.utils._cjk import CJK_RUN_RE, cjk_terms
from praisonaiagents.utils.safe_path import safe_child
import threading
import unicodedata
import weakref
from collections import Counter
from pathlib import Path
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set
from dataclasses import dataclass, asdict, field

# fcntl is Unix-only; on Windows, skip file locking (acceptable for single-process usage)
if sys.platform != 'win32':
    import fcntl
    _HAS_FCNTL = True
else:
    _HAS_FCNTL = False

logger = get_logger(__name__)

_store_locks = weakref.WeakValueDictionary()
_store_locks_guard = threading.Lock()


class _StoreLock:
    """Reentrant lock on one store, held against other threads and other processes."""

    def __init__(self, path):
        from ..session.store import FileLock
        self._thread_lock = threading.RLock()
        self._file_lock = FileLock(str(path / ".store"))
        self._timeout = self._file_lock.timeout
        self.depth = 0

    def acquire(self):
        self._thread_lock.acquire()
        try:
            if not self.depth:
                # A lock file that stays busy or cannot be opened is logged. The call
                # then goes on without it, and the next one waits only briefly.
                self._file_lock.timeout = self._timeout if self._file_lock.acquire() else 0.1
            self.depth += 1
        except BaseException:
            self._thread_lock.release()
            raise

    def release(self):
        self.depth -= 1
        try:
            if not self.depth:
                self._file_lock.release()
        finally:
            self._thread_lock.release()


def _shared_store_lock(path):
    """Share in-process transactions for instances targeting the same store."""
    key = os.path.normcase(str(path.resolve()))
    with _store_locks_guard:
        lock = _store_locks.get(key)
        if lock is None:
            lock = _StoreLock(path)
            _store_locks[key] = lock
        return lock


# Two texts have no word in common because of the endings of "she'll", "we're" and "I've",
# or because "won't" and "can't" start with "won" and "can".
_CONTRACTION_RE = re.compile("(?:\\b\\w*n't|'(?:ll|re|ve))$")


def _without_punctuation(word: str) -> Set[str]:
    """``word`` without the punctuation around it, and its parts of two or more characters.

    "alice?" gives "alice", "alice's" gives "alice's" and "alice", "c++?" gives "c++".
    """
    marks = {c for c in word if unicodedata.category(c)[0] in "PS"}
    # The marks at the end of "C++" and "C#" are part of the name.
    core = word.lstrip("".join(marks)).rstrip("".join(marks - {"+", "#"}))
    parts = "".join(" " if c in marks else c for c in _CONTRACTION_RE.sub("", core)).split()
    return {core, *(part for part in parts if len(part) > 1)} - {""}


def _match_terms(text: str, as_written: bool = False) -> Set[str]:
    """Whitespace words with and without punctuation, plus bigrams of Han, kana and Hangul runs.

    A question ends in "?" and a fact in ".", so "alice?" has to match "alice"
    and "alice:". The word as written stays a term.
    ``as_written`` leaves out the words without punctuation.

    Korean attaches particles to words ("서울에") and Chinese and Japanese use
    no spaces, so a query word is usually only part of a written word. The
    bigrams let "서울" match "서울에" and "東京" match "東京に住んでいる".
    Text without punctuation and those scripts yields exactly ``set(text.split())``.
    """
    if not as_written:
        text = text.replace("\u2019", "'")  # typed and typeset text use different apostrophes
    terms: Set[str] = set()
    for word in text.split():
        terms.add(word)
        if not as_written and not word.isalnum():
            terms.update(_without_punctuation(word))
        for run in CJK_RUN_RE.findall(word):
            terms.update(cjk_terms(run))
    return terms


class _Transaction:
    """``with memory._lock:`` holds the store and first loads what others wrote to it."""

    def __init__(self, memory, store_lock):
        self._memory = weakref.ref(memory)
        self._store_lock = store_lock

    def __enter__(self):
        self._store_lock.acquire()
        try:
            if self._store_lock.depth == 1:
                self._memory()._load_changed()
        except BaseException:
            self._store_lock.release()
            raise

    def __exit__(self, *exc_info):
        self._store_lock.release()


@dataclass
class MemoryItem:
    """A single memory item."""
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    access_count: int = 0
    importance: float = 0.5  # 0.0 to 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'MemoryItem':
        return cls(**data)

@dataclass
class EntityItem:
    """An entity memory item (person, place, concept)."""
    id: str
    name: str
    entity_type: str  # person, place, organization, concept, etc.
    attributes: Dict[str, Any] = field(default_factory=dict)
    relationships: List[Dict[str, str]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EntityItem':
        return cls(**data)

class FileMemory:
    """
    Zero-dependency file-based memory system.
    
    Uses JSON files for persistence with support for:
    - Short-term memory (rolling buffer)
    - Long-term memory (persistent facts)
    - Entity memory (people, places, concepts)
    - Episodic memory (date-based interactions)
    - Memory summarization (optional, requires LLM)
    
    Example:
        ```python
        memory = FileMemory(user_id="user123")
        
        # Store short-term memory
        memory.add_short_term("User prefers dark mode")
        
        # Store long-term memory
        memory.add_long_term("User's name is John", importance=0.9)
        
        # Store entity
        memory.add_entity("John", "person", {"role": "developer"})
        
        # Search memories
        results = memory.search("John")
        
        # Get context for LLM
        context = memory.get_context(query="What does John prefer?")
        ```
    """
    
    DEFAULT_CONFIG = {
        "short_term_limit": 100,      # Max items in short-term memory
        "long_term_limit": 1000,      # Max items in long-term memory
        "episodic_retention_days": 30, # Days to keep episodic memories
        "enable_summarization": False, # Requires LLM
        "summarization_threshold": 50, # Summarize after N items
        "importance_threshold": 0.7,   # Min importance for long-term
        "auto_promote": True,          # Auto-promote important short-term to long-term
    }

    @staticmethod
    def _sanitise_user_id(user_id: str) -> str:
        """Reject path traversal in user_id before using it as a directory name."""
        if not user_id or not isinstance(user_id, str):
            return "default"
        if ".." in user_id or "/" in user_id or "\\" in user_id:
            raise ValueError("user_id must not contain path separators or parent references")
        safe = user_id.strip()
        return safe or "default"

    def _episodic_file(self, date: str) -> Path:
        """Map a YYYY-MM-DD date to its episodic file, rejecting anything else."""
        try:
            # Normalise so "2026-3-5" lands in the same file recent reads look for
            date = datetime.strptime(date, "%Y-%m-%d").strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            raise ValueError(f"date must be YYYY-MM-DD, got {date!r}") from None
        return safe_child(self.episodic_path, date, ".json")
    
    def __init__(
        self,
        user_id: str = "default",
        base_path: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        verbose: int = 0
    ):
        """
        Initialize FileMemory.
        
        Args:
            user_id: Unique identifier for the user/session
            base_path: Base directory for memory storage (default: .praisonai/memory)
            config: Configuration overrides
            verbose: Verbosity level (0=quiet, 1=info, 2+=debug)
        """
        self.user_id = self._sanitise_user_id(user_id)
        self.verbose = verbose
        
        # Set up paths
        if base_path:
            self.base_path = Path(base_path)
        else:
            from ..paths import get_project_data_dir
            self.base_path = get_project_data_dir() / "memory"
        
        self.user_path = self.base_path / self.user_id
        self.episodic_path = self.user_path / "episodic"
        
        # Create directories
        self.user_path.mkdir(parents=True, exist_ok=True)
        self.episodic_path.mkdir(parents=True, exist_ok=True)
        
        # File paths
        self.config_file = self.user_path / "config.json"
        self.short_term_file = self.user_path / "short_term.json"
        self.long_term_file = self.user_path / "long_term.json"
        self.entities_file = self.user_path / "entities.json"
        self.summaries_file = self.user_path / "summaries.json"
        
        # Load or create config
        self._loaded_files: Dict[Path, Any] = {}
        self.config = self._load_config(config)
        
        # Every access to the stores below goes through this lock
        self._lock = _Transaction(self, _shared_store_lock(self.user_path))
        self._short_term: List[MemoryItem] = []
        self._long_term: List[MemoryItem] = []
        self._entities: Dict[str, EntityItem] = {}
        self._summaries: List[Dict[str, Any]] = []
        
        # Load existing data
        self._load_all()
        
        self._log(f"FileMemory initialized for user '{user_id}' at {self.user_path}")
    
    def _log(self, msg: str, level: int = logging.INFO):
        """Log message; warnings and errors are always logged regardless of verbose."""
        if level >= logging.WARNING or self.verbose >= 1:
            logger.log(level, msg)
    
    def _emit_memory_event(self, event_type: str, memory_type: str, 
                           content_length: int = 0, query: str = "", 
                           result_count: int = 0, top_score: float = None,
                           metadata: Dict[str, Any] = None):
        """Emit memory trace event if tracing is enabled (zero overhead when disabled)."""
        try:
            from ..trace.context_events import get_context_emitter
            emitter = get_context_emitter()
            if not emitter.enabled:
                return
            agent_name = self.user_id or "unknown"
            if event_type == "store":
                emitter.memory_store(agent_name, memory_type, content_length, metadata)
            elif event_type == "search":
                emitter.memory_search(agent_name, query, result_count, memory_type, top_score)
        except Exception:
            # Tracing must never break memory operations.
            logger.debug("Could not emit memory %s trace event", event_type, exc_info=True)
    
    def _generate_id(self, content: str) -> str:
        """Generate a unique ID for content."""
        timestamp = str(time.time())
        hash_input = f"{content}{timestamp}{self.user_id}"
        return hashlib.sha256(hash_input.encode()).hexdigest()[:16]
    
    # -------------------------------------------------------------------------
    #                          File Operations
    # -------------------------------------------------------------------------
    
    def _read_json(self, filepath: Path, default: Any = None) -> Any:
        """Read JSON file with file locking (Unix only)."""
        if not filepath.exists():
            return default if default is not None else []
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                if _HAS_FCNTL:
                    fcntl.flock(f.fileno(), fcntl.LOCK_SH)
                try:
                    data = json.load(f)
                finally:
                    if _HAS_FCNTL:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                return data
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as e:
            logger.warning("Error reading %s: %s", filepath, e)
            if isinstance(e, OSError):
                self._loaded_files.pop(filepath, None)  # not read: try again at the next access
            return default if default is not None else []

    
    def _write_json(self, filepath: Path, data: Any) -> bool:
        """Write JSON file atomically, with file locking (Unix only).

        Writes to a uniquely-named temp file in the same directory and atomically
        renames it into place via os.replace so a crash mid-write cannot leave the
        memory store truncated (open(path, 'w') truncates before any lock can be
        acquired). tempfile.mkstemp guarantees a distinct temp name per write, so
        concurrent writers in the same process (multiple threads or FileMemory
        instances) cannot clobber each other's temp file (matches the atomic-write
        pattern used across the SDK, e.g. storage/base.py and session/store.py).
        """
        import tempfile
        tmp_path: Optional[Path] = None
        try:
            tmp_fd, tmp_name = tempfile.mkstemp(
                dir=str(filepath.parent), prefix=f".{filepath.name}.", suffix=".tmp"
            )
            tmp_path = Path(tmp_name)
            with os.fdopen(tmp_fd, 'w', encoding='utf-8') as f:
                if _HAS_FCNTL:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                    f.flush()
                    os.fsync(f.fileno())
                finally:
                    if _HAS_FCNTL:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            os.replace(tmp_path, filepath)
            return True
        except OSError as e:
            logger.warning("Error writing %s: %s", filepath, e)
            return False
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def commit_memory_batch(
        self,
        writes: List[tuple[str, tuple[Any, ...], Dict[str, Any]]],
        *,
        deadline: float,
        commit_guard: Any,
    ) -> None:
        """Atomically persist a staged batch before ``deadline``.

        A batch may target short- or long-term memory, but not both because they
        live in separate files. The complete JSON payload is prepared in a
        temporary file; the cancellation guard protects the single
        ``os.replace`` that makes the batch visible. A short-term overflow that
        would require cross-file auto-promotion is rejected before either file
        changes; batch commits never silently skip configured promotion.
        """
        import tempfile

        kinds = {
            "store_short_term": "short_term",
            "add_short_term": "short_term",
            "store_long_term": "long_term",
            "add_long_term": "long_term",
        }
        normalized = []
        for name, args, kwargs in writes:
            memory_type = kinds.get(name)
            if memory_type is None or not args:
                raise ValueError(f"Unsupported staged memory write {name!r}")
            metadata = kwargs.get(
                "metadata", args[1] if len(args) > 1 else None
            )
            default_importance = 0.5 if memory_type == "short_term" else 0.8
            importance = kwargs.get(
                "importance", args[2] if len(args) > 2 else default_importance
            )
            normalized.append(
                (memory_type, str(args[0]), metadata or {}, float(importance))
            )

        memory_types = {item[0] for item in normalized}
        if len(memory_types) != 1:
            raise ValueError(
                "Atomic memory batches cannot span short- and long-term files"
            )
        if time.monotonic() >= deadline or commit_guard.cancelled:
            raise TimeoutError("Memory batch deadline expired before preparation")

        memory_type = normalized[0][0]
        if memory_type == "short_term" and self.config["short_term_limit"] <= 0:
            raise ValueError("Short-term memory has no capacity for this atomic batch")
        filepath = (
            self.short_term_file
            if memory_type == "short_term"
            else self.long_term_file
        )
        tmp_path = None
        committed_items = []
        try:
            with self._lock:
                items = [
                    MemoryItem.from_dict(item)
                    for item in self._read_json(filepath, [])
                ]
                for _, content, metadata, importance in normalized:
                    item = MemoryItem(
                        id=self._generate_id(content),
                        content=content,
                        metadata=metadata,
                        importance=importance,
                    )
                    items.append(item)
                    committed_items.append(item)

                limit_key = f"{memory_type}_limit"
                limit = self.config[limit_key]
                if len(items) > limit:
                    if memory_type == "short_term":
                        if self.config["auto_promote"]:
                            raise ValueError(
                                "Atomic short-term batch would require "
                                "cross-file auto-promotion"
                            )
                        items = items[-limit:]
                    else:
                        items.sort(key=lambda item: item.importance, reverse=True)
                        items = items[:limit]

                tmp_fd, tmp_name = tempfile.mkstemp(
                    dir=str(filepath.parent),
                    prefix=f".{filepath.name}.",
                    suffix=".tmp",
                )
                tmp_path = Path(tmp_name)
                with os.fdopen(tmp_fd, "w", encoding="utf-8") as handle:
                    json.dump(
                        [item.to_dict() for item in items],
                        handle,
                        indent=2,
                        ensure_ascii=False,
                    )
                    handle.flush()
                    os.fsync(handle.fileno())

                if time.monotonic() >= deadline or commit_guard.cancelled:
                    raise TimeoutError(
                        "Memory batch deadline expired before atomic commit"
                    )
                if not commit_guard.commit(
                    lambda: os.replace(tmp_path, filepath),
                    deadline=deadline,
                ):
                    raise TimeoutError("Memory batch was cancelled")
                tmp_path = None
                if memory_type == "short_term":
                    self._short_term = items
                else:
                    self._long_term = items
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        for item in committed_items:
            self._emit_memory_event(
                "store",
                memory_type,
                len(item.content),
                metadata=item.metadata,
            )

    
    def _load_config(self, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Load or create configuration."""
        config = self.DEFAULT_CONFIG.copy()
        config_exists = self.config_file.exists()
        config_unreadable = False

        # Load existing config
        if config_exists:
            read_failed = object()
            saved_config = self._read_json(self.config_file, read_failed)
            if saved_config is read_failed:
                config_unreadable = True
                logger.warning(
                    "Preserving unreadable or corrupt config file %s and using defaults in memory",
                    self.config_file,
                )
            elif not isinstance(saved_config, dict):
                config_unreadable = True
                logger.warning(
                    "Preserving invalid config file %s (expected JSON object, got %s) and using defaults in memory",
                    self.config_file,
                    type(saved_config).__name__,
                )
            else:
                config.update(saved_config)

        # Apply overrides
        if overrides:
            config.update(overrides)

        # Never overwrite an existing unreadable/corrupt config file on disk.
        if not config_unreadable and (not config_exists or overrides):
            self._write_json(self.config_file, config)

        return config
    
    def _load_all(self):
        """Load all memory data from files."""
        self._loaded_files.clear()
        with self._lock:
            self._log(f"Loaded {len(self._short_term)} short-term, {len(self._long_term)} long-term, {len(self._entities)} entities")
    
    def _load_changed(self):
        """Load each file that changed since this instance last read it (lock held)."""
        if self._changed(self.short_term_file):
            self._short_term = [MemoryItem.from_dict(item) for item in self._read_json(self.short_term_file, [])]
        if self._changed(self.long_term_file):
            self._long_term = [MemoryItem.from_dict(item) for item in self._read_json(self.long_term_file, [])]
        if self._changed(self.entities_file):
            entities_data = self._read_json(self.entities_file, {})
            self._entities = {k: EntityItem.from_dict(v) for k, v in entities_data.items()}
        if self._changed(self.summaries_file):
            self._summaries = self._read_json(self.summaries_file, [])
    
    def _changed(self, filepath: Path) -> bool:
        """Whether ``filepath`` is not the version seen last; remembers the current one."""
        try:
            stat = filepath.stat()
            version = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        except FileNotFoundError:
            version = None
        if filepath in self._loaded_files and self._loaded_files[filepath] == version:
            return False
        self._loaded_files[filepath] = version
        return True
    
    def _save_short_term(self):
        """Save short-term memory to file."""
        data = [item.to_dict() for item in self._short_term]
        return self._write_json(self.short_term_file, data)
    
    def _save_long_term(self):
        """Save long-term memory to file."""
        data = [item.to_dict() for item in self._long_term]
        return self._write_json(self.long_term_file, data)
    
    def _save_entities(self):
        """Save entities to file."""
        data = {k: v.to_dict() for k, v in self._entities.items()}
        return self._write_json(self.entities_file, data)
    
    def _save_summaries(self):
        """Save summaries to file."""
        self._write_json(self.summaries_file, self._summaries)
    
    # -------------------------------------------------------------------------
    #                          Short-Term Memory
    # -------------------------------------------------------------------------
    
    def add_short_term(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        importance: float = 0.5
    ) -> str:
        """
        Add item to short-term memory.
        
        Args:
            content: The memory content
            metadata: Optional metadata dict
            importance: Importance score (0.0 to 1.0)
            
        Returns:
            The generated memory ID
        """
        with self._lock:
            # Re-read the current on-disk state before mutating so a concurrent
            # writer sharing the same files (e.g. another agent with the same
            # user_id) doesn't get its entries silently discarded by this save.
            self._short_term = [
                MemoryItem.from_dict(i)
                for i in self._read_json(self.short_term_file, [])
            ]
            item = MemoryItem(
                id=self._generate_id(content),
                content=content,
                metadata=metadata or {},
                importance=importance
            )
            
            previous_items = self._short_term
            limit = self.config["short_term_limit"]
            if limit <= 0:
                if not self.config["auto_promote"] or importance < self.config["importance_threshold"]:
                    raise ValueError("Short-term memory has no capacity for this item")
                # Promote eligible retained records before clearing the old
                # short-term file when switching to zero capacity.
                self._short_term = previous_items + [item]
                try:
                    retained_ids = self._auto_promote_to_long_term()
                    if item.id not in retained_ids:
                        raise ValueError("Long-term memory has no capacity for this item")
                except Exception:
                    self._short_term = previous_items
                    raise

                self._short_term = []
                try:
                    if previous_items and self._save_short_term() is False:
                        raise OSError("Could not clear the previous short-term memory")
                except OSError as exc:
                    # The new item is already durable in long-term. Do not
                    # report a failed insert and cause it to be written twice.
                    self._short_term = previous_items
                    logger.warning("Stored memory in long-term, but short-term cleanup is pending: %s", exc)
                stored_type = "long_term"
            else:
                self._short_term = previous_items + [item]
                promoted_ids = set()
                try:
                    if len(self._short_term) > limit:
                        if self.config["auto_promote"]:
                            try:
                                promoted_ids = self._auto_promote_to_long_term()
                            except OSError as exc:
                                # Make room only by discarding records that
                                # could not have been promoted. Preserve the
                                # new insert and eligible existing records.
                                required = len(self._short_term) - limit
                                threshold = self.config["importance_threshold"]
                                candidates = [
                                    i for i, existing in enumerate(previous_items)
                                    if existing.importance < threshold
                                ][:required]
                                if len(candidates) != required:
                                    raise
                                excluded = set(candidates)
                                self._short_term = [
                                    existing for i, existing in enumerate(self._short_term)
                                    if i not in excluded
                                ]
                                logger.warning("Could not auto-promote short-term memory: %s", exc)
                        self._short_term = self._short_term[-limit:]
                    if self._save_short_term() is False:
                        raise OSError("Failed to persist short-term memory")
                    stored_type = "short_term"
                except OSError:
                    self._short_term = previous_items
                    if item.id not in promoted_ids:
                        raise
                    stored_type = "long_term"
                except Exception:
                    self._short_term = previous_items
                    raise

            self._log(f"Added {stored_type} memory: {content[:50]}...")
            self._emit_memory_event("store", stored_type, len(content), metadata=metadata)
            return item.id

    def get_short_term(self, limit: Optional[int] = None) -> List[MemoryItem]:
        """Get short-term memories, most recent first."""
        with self._lock:
            items = list(reversed(self._short_term))
            if limit:
                items = items[:limit]
            return items
    
    def _auto_promote_to_long_term(self):
        """Promote high-importance short-term memories to long-term."""
        # Note: This method is called within _lock context from add_short_term
        # Re-read long-term from disk before appending so concurrent writers
        # sharing the same files aren't overwritten by the promotion save.
        self._long_term = [
            MemoryItem.from_dict(i)
            for i in self._read_json(self.long_term_file, [])
        ]
        previous_items = self._long_term
        threshold = self.config["importance_threshold"]
        existing_ids = {item.id for item in previous_items}
        promoted = []
        for item in self._short_term:
            if item.importance >= threshold and item.id not in existing_ids:
                promoted.append(item)
                existing_ids.add(item.id)

        if promoted:
            # Apply the long-term limit to the proposed view before committing it.
            limit = self.config["long_term_limit"]
            items = previous_items + promoted
            if len(items) > limit:
                items.sort(key=lambda item: (item.importance, item.created_at), reverse=True)
                items = items[:limit]
            self._long_term = items
            try:
                if self._save_long_term() is False:
                    raise OSError("Failed to persist auto-promoted long-term memory")
            except Exception:
                self._long_term = previous_items
                raise
            retained = {item.id for item in items}
            promoted_ids = {item.id for item in promoted if item.id in retained}
            self._log(f"Auto-promoted {len(promoted_ids)} items to long-term memory")
            return promoted_ids
        return set()
    
    # -------------------------------------------------------------------------
    #                          Long-Term Memory
    # -------------------------------------------------------------------------
    
    def add_long_term(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        importance: float = 0.8
    ) -> str:
        """
        Add item to long-term memory.
        
        Args:
            content: The memory content
            metadata: Optional metadata dict
            importance: Importance score (0.0 to 1.0)
            
        Returns:
            The generated memory ID
        """
        with self._lock:
            # Re-read the current on-disk state before mutating so a concurrent
            # writer sharing the same files (e.g. another agent with the same
            # user_id) doesn't get its entries silently discarded by this save.
            self._long_term = [
                MemoryItem.from_dict(i)
                for i in self._read_json(self.long_term_file, [])
            ]
            item = MemoryItem(
                id=self._generate_id(content),
                content=content,
                metadata=metadata or {},
                importance=importance
            )
            
            previous_items = self._long_term[:]
            self._long_term.append(item)
            
            # Enforce limit
            limit = self.config["long_term_limit"]
            if len(self._long_term) > limit:
                # Remove lowest importance items. Break equal-importance ties by
                # recency (newer first) so a freshly appended turn is not
                # discarded in favour of an older equally-weighted one — raw
                # conversation turns all share the default importance, and a
                # later agent must still be able to prefetch the newest facts.
                self._long_term.sort(
                    key=lambda x: (x.importance, x.created_at), reverse=True
                )
                self._long_term = self._long_term[:limit]
            
            try:
                saved = self._save_long_term()
            except Exception:
                self._long_term = previous_items
                raise
            if saved is False:
                self._long_term = previous_items
                raise OSError("Failed to persist long-term memory")
            self._log(f"Added long-term memory: {content[:50]}...")
            
            # Emit trace event
            self._emit_memory_event("store", "long_term", len(content), metadata=metadata)
            
            return item.id
    
    def get_long_term(self, limit: Optional[int] = None) -> List[MemoryItem]:
        """Get long-term memories, sorted by importance, newest first on ties."""
        with self._lock:
            items = sorted(
                self._long_term, key=lambda x: (x.importance, x.created_at), reverse=True
            )
            if limit:
                items = items[:limit]
            return items
    
    # -------------------------------------------------------------------------
    #                          Entity Memory
    # -------------------------------------------------------------------------
    
    def add_entity(
        self,
        name: str,
        entity_type: str,
        attributes: Optional[Dict[str, Any]] = None,
        relationships: Optional[List[Dict[str, str]]] = None
    ) -> str:
        """
        Add or update an entity.
        
        Args:
            name: Entity name
            entity_type: Type (person, place, organization, concept)
            attributes: Entity attributes
            relationships: List of relationships [{type, target}]
            
        Returns:
            The entity ID
        """
        with self._lock:
            # Re-read the current on-disk state before mutating so a concurrent
            # writer sharing the same files (e.g. another agent with the same
            # user_id) doesn't get its entries silently discarded by this save.
            self._entities = {
                k: EntityItem.from_dict(v)
                for k, v in self._read_json(self.entities_file, {}).items()
            }
            from copy import deepcopy
            previous_entities = deepcopy(self._entities)
            entity_id = self._generate_id(f"{name}:{entity_type}")
            
            # Check if entity exists
            existing = self._find_entity_by_name(name, entity_type)
            if existing:
                # Update existing entity
                existing.attributes.update(attributes or {})
                if relationships:
                    existing.relationships.extend(relationships)
                existing.updated_at = time.time()
                entity_id = existing.id
            else:
                # Create new entity
                entity = EntityItem(
                    id=entity_id,
                    name=name,
                    entity_type=entity_type,
                    attributes=attributes or {},
                    relationships=relationships or []
                )
                self._entities[entity_id] = entity
            
            try:
                saved = self._save_entities()
            except Exception:
                self._entities = previous_entities
                raise
            if saved is False:
                self._entities = previous_entities
                raise OSError("Failed to persist entity memory")
            self._log(f"Added/updated entity: {name} ({entity_type})")
            
            return entity_id
    
    def get_entity(self, name: str, entity_type: Optional[str] = None) -> Optional[EntityItem]:
        """Get entity by name and optionally type."""
        with self._lock:
            return self._find_entity_by_name(name, entity_type)
    
    def get_all_entities(self, entity_type: Optional[str] = None) -> List[EntityItem]:
        """Get all entities, optionally filtered by type."""
        with self._lock:
            entities = list(self._entities.values())
            if entity_type:
                entities = [e for e in entities if e.entity_type == entity_type]
            return entities
    
    def _find_entity_by_name(self, name: str, entity_type: Optional[str] = None) -> Optional[EntityItem]:
        """Find entity by name."""
        name_lower = name.lower()
        for entity in self._entities.values():
            if entity.name.lower() == name_lower:
                if entity_type is None or entity.entity_type == entity_type:
                    return entity
        return None
    
    # -------------------------------------------------------------------------
    #                          Episodic Memory
    # -------------------------------------------------------------------------
    
    def add_episodic(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        date: Optional[str] = None
    ) -> str:
        """
        Add episodic memory (date-based).
        
        Args:
            content: The memory content
            metadata: Optional metadata
            date: Date string (YYYY-MM-DD), defaults to today
            
        Returns:
            The memory ID
        """
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")
        
        episodic_file = self._episodic_file(date)
        
        # Create new item
        item = MemoryItem(
            id=self._generate_id(content),
            content=content,
            metadata=metadata or {}
        )
        
        # Read-modify-write under the store lock so concurrent adds are not lost
        with self._lock:
            episodes = self._read_json(episodic_file, [])
            episodes.append(item.to_dict())
            self._write_json(episodic_file, episodes)
        
        self._log(f"Added episodic memory for {date}: {content[:50]}...")
        
        return item.id
    
    def get_episodic(
        self,
        date: Optional[str] = None,
        days_back: int = 7
    ) -> List[MemoryItem]:
        """
        Get episodic memories.
        
        Args:
            date: Specific date (YYYY-MM-DD), or None for recent
            days_back: Number of days to look back if date is None
            
        Returns:
            List of episodic memories
        """
        if date:
            episodic_file = self._episodic_file(date)
            data = self._read_json(episodic_file, [])
            return [MemoryItem.from_dict(item) for item in data]
        
        # Get memories from last N days
        all_episodes = []
        for i in range(days_back):
            check_date = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
            episodic_file = self.episodic_path / f"{check_date}.json"
            if episodic_file.exists():
                data = self._read_json(episodic_file, [])
                all_episodes.extend([MemoryItem.from_dict(item) for item in data])
        
        return all_episodes
    
    def cleanup_episodic(self):
        """Remove old episodic memories based on retention policy."""
        retention_days = self.config["episodic_retention_days"]
        cutoff_date = datetime.now() - timedelta(days=retention_days)
        
        removed = 0
        for episodic_file in self.episodic_path.glob("*.json"):
            try:
                file_date = datetime.strptime(episodic_file.stem, "%Y-%m-%d")
                if file_date < cutoff_date:
                    with self._lock:
                        episodic_file.unlink(missing_ok=True)
                    removed += 1
            except ValueError:
                continue
        
        if removed:
            self._log(f"Cleaned up {removed} old episodic memory files")
        
        return removed
    
    # -------------------------------------------------------------------------
    #                          Search & Retrieval
    # -------------------------------------------------------------------------
    
    def search(
        self,
        query: str,
        memory_types: Optional[List[str]] = None,
        limit: int = 10,
        as_written: bool = False,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Search across all memory types.
        
        Args:
            query: Search query
            memory_types: List of types to search (short_term, long_term, entity, episodic)
            limit: Maximum results
            as_written: Compare words with the punctuation next to them
            **kwargs: Accepted and ignored, as in the other search methods. This
                store is one directory per instance and does not filter by user
            
        Returns:
            List of matching memories with scores
        """
        if memory_types is None:
            memory_types = ["short_term", "long_term", "entity", "episodic"]
        
        results = []
        query_lower = query.lower()
        query_words = _match_terms(query_lower, as_written)
        single_cjk = {
            word for word in query_words
            if len(word) == 1 and CJK_RUN_RE.fullmatch(word)
        }
        
        def score_match(text: str) -> float:
            """Simple relevance scoring."""
            text_lower = text.lower()
            
            # Exact match
            if query_lower in text_lower:
                return 1.0
            
            # Word overlap
            text_words = _match_terms(text_lower, as_written)
            overlap = len(query_words & text_words)
            if single_cjk:
                # Stored runs have bigrams, so check singleton query terms directly.
                overlap += sum(word in text_lower for word in single_cjk - text_words)
            if overlap > 0:
                return overlap / len(query_words) * 0.8
            
            return 0.0
        
        # Search short-term
        if "short_term" in memory_types:
            with self._lock:
                short_term_items = list(self._short_term)  # Create snapshot
            for item in short_term_items:
                score = score_match(item.content)
                if score > 0:
                    results.append({
                        "type": "short_term",
                        "item": item.to_dict(),
                        "score": score * item.importance
                    })
        
        # Search long-term
        if "long_term" in memory_types:
            with self._lock:
                long_term_items = list(self._long_term)  # Create snapshot
            for item in long_term_items:
                score = score_match(item.content)
                if score > 0:
                    results.append({
                        "type": "long_term",
                        "item": item.to_dict(),
                        "score": score * item.importance
                    })
        
        # Search entities
        if "entity" in memory_types:
            with self._lock:
                entity_items = list(self._entities.values())  # Create snapshot
            for entity in entity_items:
                score = max(
                    score_match(entity.name),
                    score_match(str(entity.attributes))
                )
                if score > 0:
                    results.append({
                        "type": "entity",
                        "item": entity.to_dict(),
                        "score": score
                    })
        
        # Search episodic (recent only)
        if "episodic" in memory_types:
            episodes = self.get_episodic(days_back=7)
            for item in episodes:
                score = score_match(item.content)
                if score > 0:
                    results.append({
                        "type": "episodic",
                        "item": item.to_dict(),
                        "score": score
                    })
        
        # Sort by score and limit
        results.sort(key=lambda x: x["score"], reverse=True)
        final_results = results[:limit]
        
        # Emit trace event for search
        top_score = final_results[0]["score"] if final_results else None
        self._emit_memory_event("search", "all", query=query, 
                               result_count=len(final_results), top_score=top_score)
        
        return final_results
    
    def get_context(
        self,
        query: Optional[str] = None,
        include_short_term: bool = True,
        include_long_term: bool = True,
        include_entities: bool = True,
        include_episodic: bool = False,
        max_tokens: int = 2000
    ) -> str:
        """
        Build context string for LLM from memories.
        
        Args:
            query: Optional query to focus context
            include_short_term: Include short-term memories
            include_long_term: Include long-term memories
            include_entities: Include entity information
            include_episodic: Include recent episodic memories
            max_tokens: Approximate max tokens (chars / 4)
            
        Returns:
            Formatted context string
        """
        context_parts = []
        char_limit = max_tokens * 4  # Rough estimate
        
        # If query provided, use search
        if query:
            memory_types = []
            if include_short_term:
                memory_types.append("short_term")
            if include_long_term:
                memory_types.append("long_term")
            if include_entities:
                memory_types.append("entity")
            if include_episodic:
                memory_types.append("episodic")
            
            results = self.search(query, memory_types, limit=20)
            
            if results:
                context_parts.append("## Relevant Memories")
                for r in results:
                    if r["type"] == "entity":
                        item = r["item"]
                        context_parts.append(f"- {item['name']} ({item['entity_type']}): {item['attributes']}")
                    else:
                        context_parts.append(f"- {r['item']['content']}")
        else:
            # No query - include recent/important memories
            if include_long_term:
                long_term = self.get_long_term(limit=10)
                if long_term:
                    context_parts.append("## Important Facts")
                    for item in long_term:
                        context_parts.append(f"- {item.content}")
            
            if include_entities:
                entities = self.get_all_entities()
                if entities:
                    context_parts.append("## Known Entities")
                    for entity in entities[:10]:
                        attrs = ", ".join(f"{k}={v}" for k, v in entity.attributes.items())
                        context_parts.append(f"- {entity.name} ({entity.entity_type}): {attrs}")
            
            if include_short_term:
                short_term = self.get_short_term(limit=10)
                if short_term:
                    context_parts.append("## Recent Context")
                    for item in short_term:
                        context_parts.append(f"- {item.content}")
            
            if include_episodic:
                episodes = self.get_episodic(days_back=3)
                if episodes:
                    context_parts.append("## Recent Interactions")
                    for item in episodes[:10]:
                        context_parts.append(f"- {item.content}")
        
        # Join and truncate
        context = "\n".join(context_parts)
        if len(context) > char_limit:
            context = context[:char_limit] + "\n... (truncated)"
        
        return context
    
    # -------------------------------------------------------------------------
    #                          Summarization
    # -------------------------------------------------------------------------
    
    def add_summary(
        self,
        summary: str,
        source_type: str,
        source_count: int,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Add a summary (typically LLM-generated).
        
        Args:
            summary: The summary text
            source_type: What was summarized (short_term, episodic, etc.)
            source_count: Number of items summarized
            metadata: Optional metadata
        """
        with self._lock:
            self._summaries.append({
                "id": self._generate_id(summary),
                "summary": summary,
                "source_type": source_type,
                "source_count": source_count,
                "metadata": metadata or {},
                "created_at": time.time()
            })
            
            self._save_summaries()
            self._log(f"Added summary for {source_count} {source_type} items")
    
    def get_summaries(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Get recent summaries."""
        with self._lock:
            return list(reversed(self._summaries))[:limit]
    
    # -------------------------------------------------------------------------
    #                          Utility Methods
    # -------------------------------------------------------------------------
    
    def clear_short_term(self):
        """Clear all short-term memory."""
        with self._lock:
            self._short_term = []
            self._save_short_term()
            self._log("Cleared short-term memory")
    
    def clear_all(self):
        """Clear all memory for this user."""
        with self._lock:
            self._short_term = []
            self._long_term = []
            self._entities = {}
            self._summaries = []
            
            self._save_short_term()
            self._save_long_term()
            self._save_entities()
            self._save_summaries()
            
            # Clear episodic
            for f in self.episodic_path.glob("*.json"):
                f.unlink()
            
            self._log("Cleared all memory")
    
    # -------------------------------------------------------------------------
    #                          Selective Deletion
    # -------------------------------------------------------------------------
    
    def delete_short_term(self, memory_id: str) -> bool:
        """
        Delete a specific short-term memory by ID.
        
        Args:
            memory_id: The unique ID of the memory to delete
            
        Returns:
            True if memory was found and deleted, False otherwise
        """
        with self._lock:
            self._short_term = [
                MemoryItem.from_dict(item)
                for item in self._read_json(self.short_term_file, [])
            ]
            for i, item in enumerate(self._short_term):
                if item.id == memory_id:
                    del self._short_term[i]
                    self._save_short_term()
                    self._log(f"Deleted short-term memory: {memory_id}")
                    return True
            return False
    
    def delete_long_term(self, memory_id: str) -> bool:
        """
        Delete a specific long-term memory by ID.
        
        Args:
            memory_id: The unique ID of the memory to delete
            
        Returns:
            True if memory was found and deleted, False otherwise
        """
        with self._lock:
            self._long_term = [
                MemoryItem.from_dict(item)
                for item in self._read_json(self.long_term_file, [])
            ]
            for i, item in enumerate(self._long_term):
                if item.id == memory_id:
                    del self._long_term[i]
                    self._save_long_term()
                    self._log(f"Deleted long-term memory: {memory_id}")
                    return True
            return False
    
    def delete_entity(self, name: str) -> bool:
        """
        Delete an entity by name.
        
        Args:
            name: The name of the entity to delete
            
        Returns:
            True if entity was found and deleted, False otherwise
        """
        with self._lock:
            self._entities = {
                key: EntityItem.from_dict(value)
                for key, value in self._read_json(self.entities_file, {}).items()
            }
            # Find entity by name using existing helper
            entity = self._find_entity_by_name(name)
            if entity:
                # Delete by entity's ID (which is the dict key)
                if entity.id in self._entities:
                    del self._entities[entity.id]
                    self._save_entities()
                    self._log(f"Deleted entity: {name}")
                    return True
            
            # Try direct ID match as fallback (in case name IS the ID)
            if name in self._entities:
                del self._entities[name]
                self._save_entities()
                self._log(f"Deleted entity by ID: {name}")
                return True
            
            return False
    
    def delete_episodic(self, memory_id: str, date: Optional[str] = None) -> bool:
        """
        Delete a specific episodic memory by ID.
        
        Args:
            memory_id: The unique ID of the memory to delete
            date: Optional date string (YYYY-MM-DD) to narrow search
            
        Returns:
            True if memory was found and deleted, False otherwise
        """
        from datetime import datetime, timedelta
        
        # Determine which files to search
        if date:
            dates_to_check = [date]
        else:
            # Check last 30 days
            dates_to_check = [
                (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
                for i in range(30)
            ]
        
        with self._lock:
            for check_date in dates_to_check:
                episodic_file = self._episodic_file(check_date)
                if episodic_file.exists():
                    data = self._read_json(episodic_file, [])
                    for i, item in enumerate(data):
                        if item.get("id") == memory_id:
                            del data[i]
                            self._write_json(episodic_file, data)
                            self._log(f"Deleted episodic memory: {memory_id}")
                            return True
        
        return False
    
    def delete_memory(
        self, 
        memory_id: str, 
        memory_type: Optional[str] = None
    ) -> bool:
        """
        Delete a specific memory by ID.
        
        This is the unified deletion method that searches across all memory types.
        Use this when you have a memory ID but don't know its type.
        
        Particularly useful for:
        - Cleaning up image-based memories after processing to free context window
        - Removing outdated or incorrect information
        - Privacy compliance (selective erasure)
        
        Args:
            memory_id: The unique ID of the memory to delete
            memory_type: Optional type hint to narrow search:
                        'short_term', 'long_term', 'entity', 'episodic'
                        If None, searches all types.
            
        Returns:
            True if memory was found and deleted, False otherwise
        
        Example:
            # Delete a specific memory after processing an image
            memory.delete_memory("abc123def456")
            
            # Delete with type hint for faster lookup
            memory.delete_memory("abc123", memory_type="short_term")
        """
        # If type specified, only search that type
        if memory_type == "short_term":
            return self.delete_short_term(memory_id)
        elif memory_type == "long_term":
            return self.delete_long_term(memory_id)
        elif memory_type == "entity":
            return self.delete_entity(memory_id)
        elif memory_type == "episodic":
            return self.delete_episodic(memory_id)
        
        # Search all types
        if self.delete_short_term(memory_id):
            return True
        if self.delete_long_term(memory_id):
            return True
        if self.delete_entity(memory_id):
            return True
        if self.delete_episodic(memory_id):
            return True
        
        return False
    
    def delete_memories(self, memory_ids: List[str]) -> int:
        """
        Delete multiple memories by their IDs.
        
        Args:
            memory_ids: List of memory IDs to delete
            
        Returns:
            Number of memories successfully deleted
        """
        count = 0
        for memory_id in memory_ids:
            if self.delete_memory(memory_id):
                count += 1
        return count
    
    def delete_memories_matching(
        self, 
        query: str, 
        memory_types: Optional[List[str]] = None,
        limit: int = 10
    ) -> int:
        """
        Delete memories matching a search query.
        
        Useful for bulk cleanup of related memories, e.g., all image-related
        context after finishing an image analysis session.
        
        Args:
            query: Search query to match memories
            memory_types: Optional list of types to search
            limit: Maximum number of memories to delete
            
        Returns:
            Number of memories deleted
        """
        # A deleted memory is gone, so match strictly: "Alice's birthday" must not take "Alice: ..."
        results = self.search(query, memory_types=memory_types, limit=limit, as_written=True)
        
        # Extract IDs and delete
        deleted = 0
        for result in results:
            item = result.get("item", {})
            memory_id = item.get("id")
            memory_type = result.get("type")
            
            if memory_id:
                if self.delete_memory(memory_id, memory_type=memory_type):
                    deleted += 1
        
        if deleted:
            self._log(f"Deleted {deleted} memories matching '{query}'")
        
        return deleted
    
    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        episodic_count = sum(1 for _ in self.episodic_path.glob("*.json"))
        
        with self._lock:
            return {
                "user_id": self.user_id,
                "short_term_count": len(self._short_term),
                "long_term_count": len(self._long_term),
                "entity_count": len(self._entities),
                "episodic_days": episodic_count,
                "summary_count": len(self._summaries),
                "storage_path": str(self.user_path)
            }
    
    # -------------------------------------------------------------------------
    #                    MemoryProtocol Compliance Aliases
    # -------------------------------------------------------------------------
    
    def store_short_term(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> str:
        """Protocol-compliant alias for add_short_term."""
        importance = kwargs.get("importance")
        return self.add_short_term(
            text, metadata, importance=0.5 if importance is None else float(importance)
        )
    
    def store_long_term(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> str:
        """Protocol-compliant alias for add_long_term."""
        importance = kwargs.get("importance")
        return self.add_long_term(
            text, metadata, importance=0.8 if importance is None else float(importance)
        )
    
    def search_short_term(
        self,
        query: str,
        limit: int = 5,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Protocol-compliant alias for search (short_term only)."""
        return self.search(query, memory_types=["short_term"], limit=limit)
    
    def search_long_term(
        self,
        query: str,
        limit: int = 5,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Protocol-compliant alias for search (long_term only)."""
        return self.search(query, memory_types=["long_term"], limit=limit)
    
    def get_all_memories(self, **kwargs) -> List[Dict[str, Any]]:
        """Get all memories from short-term and long-term stores."""
        with self._lock:
            all_memories = []
            for item in self._short_term:
                all_memories.append({"type": "short_term", **item.to_dict()})
            for item in self._long_term:
                all_memories.append({"type": "long_term", **item.to_dict()})
            return all_memories
    
    def export(self) -> Dict[str, Any]:
        """Export all memory data."""
        with self._lock:
            return {
                "user_id": self.user_id,
                "config": self.config,
                "short_term": [item.to_dict() for item in self._short_term],
                "long_term": [item.to_dict() for item in self._long_term],
                "entities": {k: v.to_dict() for k, v in self._entities.items()},
                "summaries": list(self._summaries),
                "exported_at": time.time()
            }
    
    def import_data(self, data: Dict[str, Any]):
        """Import memory data from export."""
        with self._lock:
            if "short_term" in data:
                self._short_term = [MemoryItem.from_dict(item) for item in data["short_term"]]
                self._save_short_term()
            
            if "long_term" in data:
                self._long_term = [MemoryItem.from_dict(item) for item in data["long_term"]]
                self._save_long_term()
            
            if "entities" in data:
                self._entities = {k: EntityItem.from_dict(v) for k, v in data["entities"].items()}
                self._save_entities()
            
            if "summaries" in data:
                self._summaries = data["summaries"]
                self._save_summaries()
            
            self._log("Imported memory data")
    
    # -------------------------------------------------------------------------
    #                          Session Management
    # -------------------------------------------------------------------------
    
    def save_session(
        self,
        name: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Save current session state for later resumption.
        
        Similar to Gemini CLI's /chat save command.
        
        Args:
            name: Session name (used as filename)
            conversation_history: Optional conversation messages to save
            metadata: Optional additional metadata
            
        Returns:
            Path to saved session file
        """
        sessions_path = self.user_path / "sessions"
        sessions_path.mkdir(parents=True, exist_ok=True)
        
        session_file = safe_child(sessions_path, name, ".json")
        
        # Take snapshots under lock for consistent session data
        with self._lock:
            short_term_data = [item.to_dict() for item in self._short_term]
            long_term_snapshot = [item.to_dict() for item in self._long_term[-50:]]  # Last 50
            entity_ids = list(self._entities.keys())
        
        session_data = {
            "name": name,
            "user_id": self.user_id,
            "saved_at": time.time(),
            "saved_at_iso": datetime.now().isoformat(),
            "short_term": short_term_data,
            "long_term_snapshot": long_term_snapshot,
            "entity_ids": entity_ids,
            "conversation_history": conversation_history or [],
            "metadata": metadata or {},
            "config": self.config
        }
        
        self._write_json(session_file, session_data)
        self._log(f"Saved session '{name}' to {session_file}")
        
        return str(session_file)
    
    def resume_session(self, name: str) -> Dict[str, Any]:
        """
        Resume a previously saved session.
        
        Similar to Gemini CLI's /chat resume command.
        
        Args:
            name: Session name to resume
            
        Returns:
            Session data including conversation history
        """
        sessions_path = self.user_path / "sessions"
        session_file = safe_child(sessions_path, name, ".json")
        
        if not session_file.exists():
            raise FileNotFoundError(f"Session '{name}' not found")
        
        session_data = self._read_json(session_file, {})
        
        # Restore short-term memory from session
        if "short_term" in session_data:
            with self._lock:
                self._short_term = [MemoryItem.from_dict(item) for item in session_data["short_term"]]
                self._save_short_term()
        
        self._log(f"Resumed session '{name}'")
        
        return session_data
    
    def list_sessions(self) -> List[Dict[str, Any]]:
        """
        List all saved sessions.
        
        Similar to Gemini CLI's /chat list command.
        
        Returns:
            List of session info dicts
        """
        sessions_path = self.user_path / "sessions"
        
        if not sessions_path.exists():
            return []
        
        sessions = []
        for session_file in sessions_path.glob("*.json"):
            try:
                data = self._read_json(session_file, {})
                sessions.append({
                    "name": data.get("name", session_file.stem),
                    "saved_at": data.get("saved_at_iso", ""),
                    "short_term_count": len(data.get("short_term", [])),
                    "has_conversation": len(data.get("conversation_history", [])) > 0,
                    "file_path": str(session_file)
                })
            except Exception as e:
                logger.warning("Skipping unreadable session file %s: %s", session_file, e)
                continue
        
        # Sort by saved_at descending
        sessions.sort(key=lambda x: x.get("saved_at", ""), reverse=True)
        return sessions
    
    def delete_session(self, name: str) -> bool:
        """Delete a saved session."""
        sessions_path = self.user_path / "sessions"
        session_file = safe_child(sessions_path, name, ".json")
        
        if session_file.exists():
            session_file.unlink()
            self._log(f"Deleted session '{name}'")
            return True
        return False
    
    # -------------------------------------------------------------------------
    #                          Context Compression
    # -------------------------------------------------------------------------
    
    def compress(
        self,
        llm_func: Optional[callable] = None,
        max_items: int = 10
    ) -> str:
        """
        Compress short-term memory into a summary.
        
        Similar to Gemini CLI's /compress command.
        
        Args:
            llm_func: Optional LLM function for summarization.
                      Should accept (prompt: str) -> str. May be called again
                      if concurrent turnover removes selected records.
            max_items: Max snapshot items to keep after compression. Records
                       added while summarizing are also retained.
            
        Returns:
            The persisted summary, or an empty string if no compression commits.
        """
        # Check length and gather content under lock
        with self._lock:
            self._short_term = [
                MemoryItem.from_dict(item)
                for item in self._read_json(self.short_term_file, [])
            ]
            if len(self._short_term) <= max_items:
                return ""  # No compression needed
            
            # Gather content to compress while holding lock
            items_to_compress = self._short_term[:-max_items] if max_items else self._short_term[:]
        
        # Generate summary OUTSIDE lock (LLM call may be slow)
        while items_to_compress:
            content_list = [item.content for item in items_to_compress]
            if llm_func:
                prompt = f"""Summarize the following conversation context into key points.
Preserve important facts, decisions, and context.
Be concise but comprehensive.

Context to summarize:
{chr(10).join(f'- {c}' for c in content_list)}

Summary:"""
                summary = llm_func(prompt)
                # A persisted "[Session Summary]" prefix alone cannot replace the source records.
                if not isinstance(summary, str) or not summary.strip():
                    return ""
            else:
                # Simple concatenation if no LLM
                summary = "Compressed context: " + " | ".join(content_list) + "..."
        
            # Commit a still-current snapshot under the shared store lock. The LLM
            # stays outside it; overlapping calls must not commit duplicate summaries.
            with self._lock:
                current = self._read_json(self.short_term_file, [])
                # A survivor is a selected record still present with unchanged
                # content. Evicted records (turnover) and same-id replacements
                # (import_data) are both excluded so we never summarize stale
                # content and then delete the record that replaced it.
                available = Counter((item["id"], item["content"]) for item in current)
                survivors = []
                for item in items_to_compress:
                    key = (item.id, item.content)
                    if available[key]:
                        survivors.append(item)
                        available[key] -= 1
                if len(survivors) != len(items_to_compress):
                    # Summarize the survivors afresh, never records added during
                    # this call. Every retry drops at least one record, so retries
                    # are finite; a peer that consumed the whole snapshot
                    # produces no duplicate.
                    items_to_compress = survivors
                    continue
                summary_id = self.add_long_term(
                    content=f"[Session Summary] {summary}",
                    metadata={"type": "compression_summary", "items_compressed": len(items_to_compress)},
                    importance=0.9,
                )
                retained = self._read_json(self.long_term_file, [])
                if not any(item["id"] == summary_id for item in retained):
                    return ""
                # Remove sources only after verifying their summary survived retention.
                remaining = Counter((item.id, item.content) for item in items_to_compress)
                self._short_term = []
                for item in self._read_json(self.short_term_file, []):
                    key = (item["id"], item["content"])
                    if remaining[key]:
                        remaining[key] -= 1
                    else:
                        self._short_term.append(MemoryItem.from_dict(item))
                self._save_short_term()
        
            self._log(f"Compressed {len(items_to_compress)} items into summary")
        
            return summary
        return ""
    
    def auto_compress_if_needed(
        self,
        threshold_percent: float = 0.7,
        llm_func: Optional[callable] = None
    ) -> Optional[str]:
        """
        Auto-compress if short-term memory exceeds threshold.
        
        Args:
            threshold_percent: Compress when STM is this % full (0.0-1.0)
            llm_func: Optional LLM function for summarization
            
        Returns:
            Summary if compressed, None otherwise
        """
        limit = self.config["short_term_limit"]
        threshold = int(limit * threshold_percent)
        
        with self._lock:
            used = len(self._short_term)
        if used >= threshold:
            return self.compress(llm_func=llm_func, max_items=int(limit * 0.3))
        
        return None
    
    # -------------------------------------------------------------------------
    #                          Checkpointing
    # -------------------------------------------------------------------------
    
    def create_checkpoint(
        self,
        name: Optional[str] = None,
        include_files: Optional[List[str]] = None
    ) -> str:
        """
        Create a checkpoint of current memory state.
        
        Similar to Gemini CLI's checkpoint before destructive operations.
        
        Args:
            name: Optional checkpoint name (auto-generated if not provided)
            include_files: Optional list of file paths to snapshot
            
        Returns:
            Checkpoint ID
        """
        checkpoints_path = self.user_path / "checkpoints"
        checkpoints_path.mkdir(parents=True, exist_ok=True)
        
        from uuid import uuid4
        checkpoint_id = name or f"checkpoint_{int(time.time())}_{uuid4().hex}"
        checkpoint_file = safe_child(checkpoints_path, checkpoint_id, ".json")
        
        checkpoint_data = {
            "id": checkpoint_id,
            "created_at": time.time(),
            "created_at_iso": datetime.now().isoformat(),
            "memory_export": self.export(),
            "file_snapshots": {}
        }
        
        # Optionally snapshot files (only inside the working directory)
        from praisonaiagents.tools.path_safety import resolve_within_root
        if include_files:
            for file_path in include_files:
                try:
                    path = Path(file_path)
                    if resolve_within_root(file_path) is None:
                        self._log(f"Skipped {file_path}: outside the working directory", logging.WARNING)
                    elif path.exists() and path.is_file():
                        checkpoint_data["file_snapshots"][file_path] = path.read_text(encoding="utf-8")
                except Exception as e:
                    self._log(f"Could not snapshot file {file_path}: {e}", logging.WARNING)
        
        self._write_json(checkpoint_file, checkpoint_data)
        self._log(f"Created checkpoint '{checkpoint_id}'")
        
        return checkpoint_id
    
    def restore_checkpoint(self, checkpoint_id: str, restore_files: bool = False) -> bool:
        """
        Restore memory state from a checkpoint.
        
        Args:
            checkpoint_id: Checkpoint ID to restore
            restore_files: Whether to restore file snapshots
            
        Returns:
            True if restored successfully
        """
        checkpoints_path = self.user_path / "checkpoints"
        checkpoint_file = safe_child(checkpoints_path, checkpoint_id, ".json")
        
        if not checkpoint_file.exists():
            self._log(f"Checkpoint '{checkpoint_id}' not found", logging.ERROR)
            return False
        
        checkpoint_data = self._read_json(checkpoint_file, {})
        
        # Restore memory
        if "memory_export" in checkpoint_data:
            self.import_data(checkpoint_data["memory_export"])
        
        # Optionally restore files (only inside the working directory)
        from praisonaiagents.tools.path_safety import resolve_within_root
        if restore_files and "file_snapshots" in checkpoint_data:
            for file_path, content in checkpoint_data["file_snapshots"].items():
                try:
                    if resolve_within_root(file_path) is None:
                        raise ValueError("outside the working directory")
                    Path(file_path).write_text(content, encoding="utf-8")
                    self._log(f"Restored file: {file_path}")
                except Exception as e:
                    self._log(f"Could not restore file {file_path}: {e}", logging.WARNING)
        
        self._log(f"Restored checkpoint '{checkpoint_id}'")
        return True
    
    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """List all checkpoints."""
        checkpoints_path = self.user_path / "checkpoints"
        
        if not checkpoints_path.exists():
            return []
        
        checkpoints = []
        for checkpoint_file in checkpoints_path.glob("*.json"):
            try:
                data = self._read_json(checkpoint_file, {})
                checkpoints.append({
                    "id": data.get("id", checkpoint_file.stem),
                    "created_at": data.get("created_at_iso", ""),
                    "has_file_snapshots": len(data.get("file_snapshots", {})) > 0,
                    "file_path": str(checkpoint_file)
                })
            except Exception as e:
                logger.warning("Skipping unreadable checkpoint file %s: %s", checkpoint_file, e)
                continue
        
        # Sort by created_at descending
        checkpoints.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return checkpoints
    
    def delete_checkpoint(self, checkpoint_id: str) -> bool:
        """Delete a checkpoint."""
        checkpoints_path = self.user_path / "checkpoints"
        checkpoint_file = safe_child(checkpoints_path, checkpoint_id, ".json")
        
        if checkpoint_file.exists():
            checkpoint_file.unlink()
            self._log(f"Deleted checkpoint '{checkpoint_id}'")
            return True
        return False
    
    # -------------------------------------------------------------------------
    #                          Memory Commands (Slash Commands)
    # -------------------------------------------------------------------------
    
    def handle_command(self, command: str) -> Dict[str, Any]:
        """
        Handle slash commands like /memory show, /memory add, etc.
        
        Similar to Gemini CLI's /memory commands.
        
        Args:
            command: Full command string (e.g., "/memory show" or "/memory add User likes Python")
            
        Returns:
            Command result dict
        """
        parts = command.strip().split(maxsplit=2)
        
        if len(parts) < 2:
            return {"error": "Invalid command. Use: /memory <action> [args]"}
        
        action = parts[1].lower()
        args = parts[2] if len(parts) > 2 else ""
        
        if action == "show":
            return {
                "action": "show",
                "stats": self.get_stats(),
                "short_term": [item.content for item in self.get_short_term(limit=10)],
                "long_term": [item.content for item in self.get_long_term(limit=10)]
            }
        
        elif action == "add":
            if not args:
                return {"error": "Usage: /memory add <content>"}
            mem_id = self.add_long_term(args, importance=0.8)
            return {"action": "add", "id": mem_id, "content": args}
        
        elif action == "clear":
            target = args.lower() if args else "short"
            if target == "all":
                self.clear_all()
                return {"action": "clear", "target": "all"}
            elif target == "short":
                self.clear_short_term()
                return {"action": "clear", "target": "short_term"}
            else:
                return {"error": "Usage: /memory clear [short|all]"}
        
        elif action == "delete":
            if not args:
                return {"error": "Usage: /memory delete <id> or /memory delete --query <search_query>"}
            
            # Handle --query flag for bulk deletion
            if args.startswith("--query "):
                query = args[8:]  # Remove "--query " prefix
                if not query:
                    return {"error": "Usage: /memory delete --query <search_query>"}
                deleted = self.delete_memories_matching(query, limit=10)
                return {
                    "action": "delete", 
                    "type": "query", 
                    "query": query, 
                    "deleted_count": deleted
                }
            
            # Single ID deletion
            success = self.delete_memory(args)
            return {
                "action": "delete", 
                "type": "single",
                "id": args, 
                "success": success
            }
        
        elif action == "list":
            # List memories with IDs for easy deletion reference
            memory_type = args.lower() if args else "all"
            items = []
            
            if memory_type in ("all", "short", "short_term"):
                for item in self.get_short_term(limit=20):
                    items.append({
                        "type": "short_term",
                        "id": item.id,
                        "content": item.content[:100] + "..." if len(item.content) > 100 else item.content,
                        "importance": item.importance
                    })
            
            if memory_type in ("all", "long", "long_term"):
                for item in self.get_long_term(limit=20):
                    items.append({
                        "type": "long_term",
                        "id": item.id,
                        "content": item.content[:100] + "..." if len(item.content) > 100 else item.content,
                        "importance": item.importance
                    })
            
            if memory_type in ("all", "entity", "entities"):
                with self._lock:
                    entities_snapshot = dict(self._entities)
                for name, entity in entities_snapshot.items():
                    items.append({
                        "type": "entity",
                        "id": name,
                        "name": entity.name,
                        "entity_type": entity.entity_type
                    })
            
            return {"action": "list", "filter": memory_type, "items": items}
        
        elif action == "search":
            if not args:
                return {"error": "Usage: /memory search <query>"}
            results = self.search(args, limit=10)
            return {"action": "search", "query": args, "results": results}
        
        elif action == "save":
            if not args:
                return {"error": "Usage: /memory save <session_name>"}
            path = self.save_session(args)
            return {"action": "save", "session": args, "path": path}
        
        elif action == "resume":
            if not args:
                return {"error": "Usage: /memory resume <session_name>"}
            try:
                self.resume_session(args)
                return {"action": "resume", "session": args, "restored": True}
            except FileNotFoundError:
                return {"error": f"Session '{args}' not found"}
        
        elif action == "sessions":
            sessions = self.list_sessions()
            return {"action": "sessions", "sessions": sessions}
        
        elif action == "compress":
            summary = self.compress()
            return {"action": "compress", "summary": summary}
        
        elif action == "checkpoint":
            checkpoint_id = self.create_checkpoint(args if args else None)
            return {"action": "checkpoint", "id": checkpoint_id}
        
        elif action == "restore":
            if not args:
                return {"error": "Usage: /memory restore <checkpoint_id>"}
            success = self.restore_checkpoint(args)
            return {"action": "restore", "checkpoint": args, "success": success}
        
        elif action == "checkpoints":
            checkpoints = self.list_checkpoints()
            return {"action": "checkpoints", "checkpoints": checkpoints}
        
        elif action == "refresh":
            self._load_all()
            return {"action": "refresh", "message": "Memory reloaded from disk"}
        
        elif action == "help":
            return {
                "action": "help",
                "commands": {
                    "/memory show": "Display memory stats and recent items",
                    "/memory list [short|long|entity]": "List memories with IDs for deletion",
                    "/memory add <content>": "Add to long-term memory",
                    "/memory delete <id>": "Delete a specific memory by ID",
                    "/memory delete --query <q>": "Delete memories matching query",
                    "/memory clear [short|all]": "Clear all memory (bulk)",
                    "/memory search <query>": "Search memories",
                    "/memory save <name>": "Save session",
                    "/memory resume <name>": "Resume session",
                    "/memory sessions": "List saved sessions",
                    "/memory compress": "Compress short-term memory",
                    "/memory checkpoint [name]": "Create checkpoint",
                    "/memory restore <id>": "Restore checkpoint",
                    "/memory checkpoints": "List checkpoints",
                    "/memory refresh": "Reload from disk"
                }
            }
        
        else:
            return {"error": f"Unknown action: {action}. Use /memory help for available commands."}

# Convenience function for simple usage
def create_memory(
    user_id: str = "default",
    **kwargs
) -> FileMemory:
    """
    Create a FileMemory instance.
    
    Args:
        user_id: User identifier
        **kwargs: Additional configuration
        
    Returns:
        FileMemory instance
    """
    return FileMemory(user_id=user_id, **kwargs)
