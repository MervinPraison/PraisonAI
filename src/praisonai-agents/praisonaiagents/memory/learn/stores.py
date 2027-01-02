"""
Learning Stores - Storage backends for different learning capabilities.

Each store handles a specific type of learning data:
- PersonaStore: User preferences and profile
- InsightStore: Observations and learnings
- ThreadStore: Session/conversation context
- PatternStore: Reusable knowledge patterns
- DecisionStore: Decision logging
- FeedbackStore: Outcome signals
- ImprovementStore: Self-improvement proposals
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

# DRY: Import base storage for thread safety
from ...storage.base import BaseJSONStore
from ...utils.safe_path import folder_of_id, name_of_id
from ..scope import _GeneratedUserId

if TYPE_CHECKING:
    from ...storage.protocols import StorageBackendProtocol


_SAID: set = set()  # places that a warning has named


@dataclass
class LearnEntry:
    """Base entry for all learning stores."""
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    use_count: int = 0
    last_used: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "use_count": self.use_count,
            "last_used": self.last_used,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LearnEntry":
        return cls(
            id=data["id"],
            content=data["content"],
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
            updated_at=data.get("updated_at", datetime.now(timezone.utc).isoformat()),
            use_count=data.get("use_count", 0),
            last_used=data.get("last_used"),
        )


class BaseStore(ABC):
    """
    Abstract base class for learning stores.
    
    DRY: Uses BaseJSONStore internally for thread-safe, file-locked storage.
    Supports pluggable backends (file, sqlite, etc.) via the backend parameter.
    """
    
    def __init__(
        self,
        store_path: Optional[str] = None,
        user_id: Optional[str] = None,
        scope: str = "private",
        backend: Optional["StorageBackendProtocol"] = None,
        max_entries: int = 0,
        retention_days: int = 0,
        store_dir: Optional[str] = None,
    ):
        self.user_id = "default" if user_id is None else str(user_id)
        self.scope = scope
        self._backend = backend
        # Retention policy: 0 disables (permissive default — backward-compatible)
        self.max_entries = max_entries or 0
        self.retention_days = retention_days or 0
        # A store_dir or a backend has a place for each user. Without a user, or shared, it is one for all.
        self._store_dir = store_dir
        shared = scope in ("shared", "global")
        owned = not (store_path or shared or user_id is None or isinstance(user_id, _GeneratedUserId))
        self.store_path = store_path or self._default_path(owned)
        key = "/".join((scope, name_of_id(self.user_id), self.store_name)) if owned else None
        self._entries: Dict[str, LearnEntry] = {}
        self._was_updated: bool = False
        
        # DRY: Use BaseJSONStore for thread-safe storage
        # Fall back to FILE backend if connection fails (e.g., Redis unavailable)
        try:
            self._store = BaseJSONStore(
                storage_path=self.store_path,
                backend=backend,
                storage_key=key,
            )
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Failed to connect to backend: {e}. Falling back to FILE.")
            self._backend = None
            self._store = BaseJSONStore(
                storage_path=self.store_path,
                backend=None,
            )
        self._load()
        if owned and not self._entries:
            self._mention_unowned()
    
    @property
    @abstractmethod
    def store_name(self) -> str:
        """Name of the store (used for file naming)."""
        pass
    
    @property
    def was_updated(self) -> bool:
        """Whether this store has been modified since last reset."""
        return self._was_updated
    
    def reset_updated(self) -> None:
        """Reset the was_updated flag."""
        self._was_updated = False
    
    def _default_path(self, owned: bool = True) -> str:
        """Default storage path (uses centralized paths - DRY)."""
        from ...paths import get_learn_dir
        if not self._store_dir:
            base = folder_of_id(get_learn_dir() / self.scope, self.user_id)
        else:
            base = Path(self._store_dir, *((self.scope, name_of_id(self.user_id)) if owned else ()))
        return str(base / f"{self.store_name}.json")

    def _mention_unowned(self) -> None:
        """A user starts empty. Say once where the entries are that were saved without one."""
        file = self._store_dir and os.path.join(self._store_dir, f"{self.store_name}.json")
        try:
            there = self._backend.exists(self.store_name) if self._backend else file and os.path.exists(file)
        except Exception:
            return  # it is only a hint
        place = f"the key {self.store_name} of {getattr(self._backend, 'db_path', 'the database')}" if self._backend else file
        if there and place not in _SAID:
            _SAID.add(place)
            logging.getLogger(__name__).warning(
                'What was learned in %s was saved without a user, so it is not used for one. '
                'Set scope="shared" in LearnConfig to use it for everyone%s.', place,
                "" if self._backend else f", or move it to {os.path.join(self._store_dir, self.scope, '<user>', '')} for one user")
    
    def _load(self, *, strict: bool = False) -> None:
        """Load entries from storage using BaseJSONStore."""
        data = self._store._load_strict() if strict else self._store.load()
        self._entries = {
            k: LearnEntry.from_dict(v) for k, v in data.items()
        }
    
    def _save(self) -> None:
        """Save entries to storage using BaseJSONStore."""
        self._store.save({k: v.to_dict() for k, v in self._entries.items()})
    
    def add(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> LearnEntry:
        """Add a new entry with deduplication.
        
        Checks for exact content matches to prevent duplicate learnings.
        If a duplicate is found, returns the existing entry instead of creating a new one.
        """
        # Re-read the current on-disk state before mutating so a concurrent
        # writer sharing the same store (e.g. another agent with the same
        # user_id) isn't silently overwritten by this save.
        self._load(strict=True)
        # Deduplication: Check for exact content match
        content_normalized = content.strip().lower()
        for existing_entry in self._entries.values():
            if existing_entry.content.strip().lower() == content_normalized:
                # Update metadata if provided, but don't create duplicate
                if metadata:
                    existing_entry.metadata.update(metadata)
                    existing_entry.updated_at = datetime.now(timezone.utc).isoformat()
                    self._save()
                    self._was_updated = True
                return existing_entry
        
        # No duplicate found, create new entry
        entry_id = f"{self.store_name}_{len(self._entries)}_{datetime.now(timezone.utc).timestamp()}"
        entry = LearnEntry(
            id=entry_id,
            content=content,
            metadata=metadata or {},
        )
        self._entries[entry_id] = entry
        # Bounded retention: prune stale/excess entries on write (no-op if unconfigured).
        # Protect the entry we just added so a full store never evicts the new
        # learning and returns a value that is no longer retrievable.
        self.prune(save=False, protect_id=entry_id)
        self._save()
        self._was_updated = True
        return entry
    
    def _touch(self, entries: List[LearnEntry]) -> None:
        """Record usage telemetry for retrieved entries.
        
        Bumps use_count/last_used so value is observable and retention is
        usage-aware. Persisted only when entries were actually touched.
        """
        if not entries:
            return
        now = datetime.now(timezone.utc).isoformat()
        for entry in entries:
            entry.use_count += 1
            entry.last_used = now
        self._save()
        self._was_updated = True
    
    def get(self, entry_id: str) -> Optional[LearnEntry]:
        """Get entry by ID."""
        return self._entries.get(entry_id)

    def _refresh_for_retrieval(self) -> bool:
        """Refresh before telemetry writes; use cached entries on backend outage."""
        try:
            self._load(strict=True)
            return True
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            # Unreadable source: retain the cache without persisting telemetry.
            refresh_error = exc
        except (KeyError, TypeError, ValueError, AttributeError):
            # Invalid records are data errors, not temporary backend outages.
            raise
        except Exception as exc:
            refresh_error = exc
        import logging
        logging.getLogger(__name__).warning("Failed to refresh learning store; using read-only cached entries: %s", refresh_error)
        return False
    
    def search(self, query: str, limit: int = 10) -> List[LearnEntry]:
        """Simple text search (can be overridden for semantic search)."""
        # Retrieval persists usage telemetry, so refresh before selecting entries.
        refreshed = self._refresh_for_retrieval()
        query_lower = query.lower()
        results = [
            entry for entry in self._entries.values()
            if query_lower in entry.content.lower()
        ]
        results = results[:limit]
        if refreshed:
            self._touch(results)
        return results
    
    def list_all(self, limit: int = 100) -> List[LearnEntry]:
        """List all entries."""
        refreshed = self._refresh_for_retrieval()
        entries = list(self._entries.values())
        entries.sort(key=lambda x: self._timestamp_sort_key(x.updated_at), reverse=True)
        entries = entries[:limit]
        if refreshed:
            self._touch(entries)
        return entries
    
    def update(self, entry_id: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> Optional[LearnEntry]:
        """Update an existing entry."""
        self._load(strict=True)
        if entry_id not in self._entries:
            return None
        entry = self._entries[entry_id]
        entry.content = content
        if metadata:
            entry.metadata.update(metadata)
        entry.updated_at = datetime.now(timezone.utc).isoformat()
        self._save()
        self._was_updated = True
        return entry
    
    def delete(self, entry_id: str) -> bool:
        """Delete an entry."""
        self._load(strict=True)
        if entry_id in self._entries:
            del self._entries[entry_id]
            self._save()
            self._was_updated = True
            return True
        return False
    
    def clear(self) -> int:
        """Clear all entries."""
        count = len(self._entries)
        self._store._reset({})
        self._entries = {}
        self._was_updated = True
        return count
    
    def _archive_path(self) -> Path:
        """Path to the recoverable archive file for this store."""
        return Path(self.store_path).with_suffix(".archive.json")
    
    def _archive(self, entries: List[LearnEntry]) -> bool:
        """Append evicted entries to a recoverable archive (never hard-delete).

        Returns True only when the entries were durably written, so callers can
        keep the active store and archive consistent (no silent data loss when
        the sidecar is unwritable).
        """
        if not entries:
            return True
        try:
            from ...storage.base import FileLock
            from ...utils.atomic_io import atomic_write_json, quarantine_corrupt_file

            archive_path = self._archive_path()
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(archive_path, timeout=10):
                existing: Any = []
                if archive_path.exists():
                    try:
                        with open(archive_path, "r", encoding="utf-8") as f:
                            existing = json.load(f)
                    except (json.JSONDecodeError, ValueError):
                        existing = None
                    if not isinstance(existing, list):
                        # Keep the bad bytes as a sidecar and keep evicting.
                        quarantine_corrupt_file(str(archive_path))
                        existing = []
                existing.extend(e.to_dict() for e in entries)
                atomic_write_json(str(archive_path), existing, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Failed to archive pruned entries: {e}")
            return False
    
    def _is_stale(self, entry: LearnEntry, now: datetime) -> bool:
        """Whether an entry exceeds the retention window (usage-driven, deterministic)."""
        if self.retention_days <= 0:
            return False
        reference = entry.last_used or entry.updated_at or entry.created_at
        try:
            ref_dt = datetime.fromisoformat(reference)
        except (ValueError, TypeError):
            return False
        if ref_dt.tzinfo is None:
            ref_dt = ref_dt.replace(tzinfo=timezone.utc)
        age_days = (now - ref_dt).total_seconds() / 86400.0
        return age_days > self.retention_days

    @staticmethod
    def _timestamp_sort_key(value: str) -> tuple:
        """Comparable key that orders ISO timestamps chronologically in UTC.

        Naive values are treated as UTC (matching how older stores were written).
        Missing or unparseable values sort as the oldest instant, so prune()
        evicts them first (an entry never used sorts before used ones, as it did
        under the previous raw-string sort) and list_all() lists them last. A
        datetime is never compared against a string, so mixed data never raises.
        """
        try:
            parsed = datetime.fromisoformat(value)
        except (ValueError, TypeError):
            return (-1, value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return (0, parsed.astimezone(timezone.utc))

    def prune(self, save: bool = True, protect_id: Optional[str] = None) -> int:
        """Archive stale and least-used/oldest excess entries.
        
        Deterministic, usage-driven retention (no LLM judgment):
        - Entries unused beyond ``retention_days`` are archived as stale.
        - When more than ``max_entries`` remain, the least-used (then oldest)
          are archived until the cap is met.
        
        Archival is recoverable (entries moved to a ``.archive.json`` sidecar);
        never a silent hard-delete. Returns the number of entries archived.
        No-op (returns 0) when neither limit is configured — backward-compatible.
        
        Args:
            save: Persist the active store after pruning.
            protect_id: Entry id that must never be evicted (e.g. a learning
                just added), so a full store cannot discard the new value.
        """
        if self.max_entries <= 0 and self.retention_days <= 0:
            return 0
        
        now = datetime.now(timezone.utc)
        evicted: List[LearnEntry] = []
        
        # 1. Staleness: archive entries beyond the retention window
        if self.retention_days > 0:
            for entry_id, entry in list(self._entries.items()):
                if entry_id == protect_id:
                    continue
                if self._is_stale(entry, now):
                    evicted.append(self._entries.pop(entry_id))
        
        # 2. Cap: archive least-used (then oldest) beyond max_entries
        if self.max_entries > 0 and len(self._entries) > self.max_entries:
            candidates = [
                e for e in self._entries.values() if e.id != protect_id
            ]
            remaining = sorted(
                candidates,
                key=lambda e: (
                    e.use_count,
                    self._timestamp_sort_key(e.last_used or ""),
                    self._timestamp_sort_key(e.created_at),
                ),
            )
            overflow = len(self._entries) - self.max_entries
            for entry in remaining[:overflow]:
                evicted.append(self._entries.pop(entry.id))
        
        if evicted:
            # Recoverable archival is mandatory: if the sidecar write fails,
            # restore the evicted entries rather than silently losing them.
            if not self._archive(evicted):
                for entry in evicted:
                    self._entries[entry.id] = entry
                return 0
            self._was_updated = True
            if save:
                self._save()
        return len(evicted)


class PersonaStore(BaseStore):
    """Store for user preferences and profile information."""
    
    @property
    def store_name(self) -> str:
        return "persona"
    
    def add_preference(self, preference: str, category: str = "general") -> LearnEntry:
        """Add a user preference."""
        return self.add(preference, {"category": category, "type": "preference"})
    
    def add_profile(self, profile_data: str, aspect: str = "general") -> LearnEntry:
        """Add profile information."""
        return self.add(profile_data, {"aspect": aspect, "type": "profile"})


class InsightStore(BaseStore):
    """Store for observations and learnings."""
    
    @property
    def store_name(self) -> str:
        return "insights"
    
    def add_insight(self, insight: str, source: str = "interaction") -> LearnEntry:
        """Add an insight."""
        return self.add(insight, {"source": source, "type": "insight"})
    
    def add_observation(self, observation: str, context: str = "") -> LearnEntry:
        """Add an observation."""
        return self.add(observation, {"context": context, "type": "observation"})


class ThreadStore(BaseStore):
    """Store for session/conversation context."""
    
    @property
    def store_name(self) -> str:
        return "threads"
    
    def add_thread_summary(self, summary: str, thread_id: str) -> LearnEntry:
        """Add a thread summary."""
        return self.add(summary, {"thread_id": thread_id, "type": "summary"})
    
    def add_context(self, context: str, thread_id: str) -> LearnEntry:
        """Add thread context."""
        return self.add(context, {"thread_id": thread_id, "type": "context"})


class PatternStore(BaseStore):
    """Store for reusable knowledge patterns."""
    
    @property
    def store_name(self) -> str:
        return "patterns"
    
    def add_pattern(self, pattern: str, pattern_type: str = "general") -> LearnEntry:
        """Add a knowledge pattern."""
        return self.add(pattern, {"pattern_type": pattern_type, "type": "pattern"})


class DecisionStore(BaseStore):
    """Store for decision logging."""
    
    @property
    def store_name(self) -> str:
        return "decisions"
    
    def add_decision(
        self,
        decision: str,
        reasoning: str = "",
        outcome: str = "",
    ) -> LearnEntry:
        """Add a decision record."""
        return self.add(decision, {
            "reasoning": reasoning,
            "outcome": outcome,
            "type": "decision",
        })


class FeedbackStore(BaseStore):
    """Store for outcome signals and feedback."""
    
    @property
    def store_name(self) -> str:
        return "feedback"
    
    def add_feedback(
        self,
        feedback: str,
        rating: Optional[int] = None,
        source: str = "user",
    ) -> LearnEntry:
        """Add feedback."""
        metadata = {"source": source, "type": "feedback"}
        if rating is not None:
            metadata["rating"] = rating
        return self.add(feedback, metadata)


class ImprovementStore(BaseStore):
    """Store for self-improvement proposals."""
    
    @property
    def store_name(self) -> str:
        return "improvements"
    
    def add_improvement(
        self,
        proposal: str,
        area: str = "general",
        priority: str = "medium",
    ) -> LearnEntry:
        """Add an improvement proposal."""
        return self.add(proposal, {
            "area": area,
            "priority": priority,
            "type": "improvement",
        })
