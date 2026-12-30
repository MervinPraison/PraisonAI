"""
Session Hierarchy for PraisonAI Agents.

Extends the session system with parent-child relationships,
forking, and revert capabilities.
"""

import copy
import hashlib
import json
import logging
from praisonaiagents._logging import get_logger
import os
import threading
import time
import uuid
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .store import (
    SessionData,
    SessionMessage,
    DefaultSessionStore,
    FileLock,
    _LRUSessionCache,
    _session_file_exists,
)

logger = get_logger(__name__)

@dataclass
class SessionSnapshot:
    """A transcript snapshot; old records may contain only a message index.

    Durable records pool repeated transcript entries; portable exports inline them.
    Legacy records cannot recover history already discarded before upgrading.
    """
    
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str = ""
    message_index: int = 0  # Index of last message in snapshot
    created_at: float = field(default_factory=time.time)
    label: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    transcript: Optional[Dict[str, Any]] = None
    invalidated: bool = False
    
    def _header_dict(self) -> Dict[str, Any]:
        data = {
            "id": self.id,
            "session_id": self.session_id,
            "message_index": self.message_index,
            "created_at": self.created_at,
            "label": self.label,
            "metadata": self.metadata,
        }
        if self.invalidated:
            data["invalidated"] = True
        return data

    def to_dict(self) -> Dict[str, Any]:
        data = self._header_dict()
        if self.transcript is not None:
            data["transcript"] = copy.deepcopy(self.transcript)
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SessionSnapshot":
        return cls(
            id=data.get("id", str(uuid.uuid4())),
            session_id=data.get("session_id", ""),
            message_index=data.get("message_index", 0),
            created_at=data.get("created_at", time.time()),
            label=data.get("label"),
            metadata=data.get("metadata", {}),
            transcript=copy.deepcopy(data.get("transcript")),
            invalidated=data.get("invalidated", False),
        )

@dataclass
class ExtendedSessionData(SessionData):
    """Extended session data with hierarchy support."""
    
    parent_id: Optional[str] = None
    forked_from_message_id: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    snapshots: List[SessionSnapshot] = field(default_factory=list)
    is_shared: bool = False
    title: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update({
            "parent_id": self.parent_id,
            "forked_from_message_id": self.forked_from_message_id,
            "children_ids": self.children_ids,
            "snapshots": [s.to_dict() for s in self.snapshots],
            "is_shared": self.is_shared,
            "title": self.title,
        })
        return d

    def _to_storage_dict(self) -> Dict[str, Any]:
        """Pool snapshot records in the atomic session file, not portable exports."""
        data = super().to_dict()
        data.update({
            "parent_id": self.parent_id,
            "forked_from_message_id": self.forked_from_message_id,
            "children_ids": self.children_ids,
            "is_shared": self.is_shared,
            "title": self.title,
        })
        records = {}
        record_ids = {}

        def intern(value):
            # Most transcript records contain text plus scalar fields and empty
            # metadata. Reuse hashes of their immutable strings rather than
            # re-encoding every archived text for every snapshot on each write.
            if isinstance(value, dict) and all(
                item is None or isinstance(item, (str, bool, int, float))
                or isinstance(item, (dict, list)) and not item
                for item in value.values()
            ):
                identity = ("flat", tuple(
                    (name, type(item), None if isinstance(item, (dict, list)) else item)
                    for name, item in value.items()
                ))
            else:
                identity = ("json", json.dumps(value, ensure_ascii=False,
                                               separators=(",", ":")))
            key = record_ids.get(identity)
            if key is None:
                key = str(len(records))
                record_ids[identity] = key
                records[key] = copy.deepcopy(value)
            return key

        snapshots = []
        for snapshot in self.snapshots:
            saved = snapshot._header_dict()
            required = {"messages", "archived_messages", "last_compaction"}
            if (snapshot.transcript is not None and required <= snapshot.transcript.keys()
                    and all(isinstance(snapshot.transcript[name], list)
                            and all(isinstance(item, dict) for item in snapshot.transcript[name])
                            for name in ("messages", "archived_messages"))
                    and (snapshot.transcript["last_compaction"] is None
                         or isinstance(snapshot.transcript["last_compaction"], dict))):
                refs = {}
                for name, value in snapshot.transcript.items():
                    if name in ("messages", "archived_messages") and isinstance(value, list):
                        refs[name] = {"items": [intern(item) for item in value]}
                    else:
                        refs[name] = {"value": intern(value)}
                saved["transcript_refs"] = refs
                # Readers that only understand positional/inline snapshots
                # must reject this record instead of restoring a stale index.
                saved["invalidated"] = True
                saved["transcript_invalidated"] = snapshot.invalidated
            elif snapshot.transcript is not None:
                # Preserve legacy inline shapes rather than encoding an
                # incomplete transcript as a valid pooled snapshot.
                saved["transcript"] = copy.deepcopy(snapshot.transcript)
            snapshots.append(saved)
        data["snapshots"] = snapshots
        if any("transcript_refs" in snapshot for snapshot in snapshots):
            data["snapshot_storage"] = {"version": 1, "records": records}
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExtendedSessionData":
        base = SessionData.from_dict(data)
        own = {descriptor.name for descriptor in fields(cls)} | {"snapshot_storage"}
        base._extra = {key: value for key, value in base._extra.items() if key not in own}
        snapshots = []
        for raw in data.get("snapshots", []):
            if "transcript_refs" in raw:
                storage = data.get("snapshot_storage")
                if (not isinstance(storage, dict) or storage.get("version") != 1
                        or not isinstance(storage.get("records"), dict)
                        or not isinstance(raw["transcript_refs"], dict)
                        or "transcript" in raw):
                    raise ValueError("invalid snapshot storage")
                records = storage["records"]
                if not {"messages", "archived_messages", "last_compaction"} <= raw["transcript_refs"].keys():
                    raise ValueError("incomplete snapshot transcript references")
                transcript = {}

                def clone_record(value):
                    # JSON object keys/scalars are immutable. Copy mutable
                    # fields without traversing every archived text again.
                    if isinstance(value, dict):
                        return {key: copy.deepcopy(item) if isinstance(item, (dict, list)) else item
                                for key, item in value.items()}
                    return copy.deepcopy(value)

                try:
                    for name, ref in raw["transcript_refs"].items():
                        if not isinstance(ref, dict):
                            raise ValueError("invalid snapshot reference")
                        if name in ("messages", "archived_messages") and (
                                set(ref) != {"items"} or not isinstance(ref["items"], list)):
                            raise ValueError("invalid snapshot message references")
                        if name == "last_compaction" and set(ref) != {"value"}:
                            raise ValueError("invalid snapshot checkpoint reference")
                        if set(ref) == {"items"} and isinstance(ref["items"], list):
                            transcript[name] = [clone_record(records[key]) for key in ref["items"]]
                        elif set(ref) == {"value"}:
                            transcript[name] = clone_record(records[ref["value"]])
                        else:
                            raise ValueError("invalid snapshot reference")
                        if name in ("messages", "archived_messages") and not all(
                                isinstance(item, dict) for item in transcript[name]):
                            raise ValueError("invalid snapshot message record")
                        if name == "last_compaction" and transcript[name] is not None and not isinstance(transcript[name], dict):
                            raise ValueError("invalid snapshot checkpoint record")
                except (KeyError, TypeError) as exc:
                    raise ValueError("missing snapshot record") from exc
                snapshot = SessionSnapshot.from_dict({
                    **raw, "invalidated": raw.get("transcript_invalidated", False),
                })
                snapshot.transcript = transcript
            else:
                snapshot = SessionSnapshot.from_dict(raw)
            snapshots.append(snapshot)
        return cls(
            **{descriptor.name: getattr(base, descriptor.name) for descriptor in fields(SessionData)},
            parent_id=data.get("parent_id"),
            forked_from_message_id=data.get("forked_from_message_id"),
            children_ids=data.get("children_ids", []),
            snapshots=snapshots,
            is_shared=data.get("is_shared", False),
            title=data.get("title"),
        )
    
    @classmethod
    def from_session_data(cls, session: SessionData) -> "ExtendedSessionData":
        """Convert a basic SessionData to ExtendedSessionData."""
        if session._extra:  # may hold the fields of a hierarchical session
            return cls.from_dict(session.to_dict())
        return cls(
            **{descriptor.name: getattr(session, descriptor.name) for descriptor in fields(SessionData)},
        )

class HierarchicalSessionStore(DefaultSessionStore):
    """
    Session store with hierarchy, forking, and revert support.
    
    Extends DefaultSessionStore with:
    - Parent-child session relationships
    - Session forking from any message
    - Snapshot creation and revert
    - Session sharing
    
    Usage:
        store = HierarchicalSessionStore()
        
        # Create parent session
        parent_id = store.create_session(title="Main conversation")
        
        # Fork from a message
        child_id = store.fork_session(parent_id, from_message_index=5)
        
        # Create snapshot
        snapshot_id = store.create_snapshot(parent_id, label="Before refactor")
        
        # Revert to snapshot
        store.revert_to_snapshot(parent_id, snapshot_id)
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cache_fingerprints: Dict[str, Tuple[ExtendedSessionData, bytes]] = {}
        # Bound the extended-session cache with the same LRU policy (and
        # maxsize) as the base ``_cache`` so a long-lived process using this
        # subclass does not retain every session it has ever loaded in RAM.
        # Disk stays the source of truth, so an eviction just reloads on next
        # access. When an entry is evicted its companion mtime is dropped too so
        # ``_cache_mtimes`` stays bounded alongside the cache.
        self._cache_mtimes: Dict[str, float] = {}  # Track file modification times
        self._extended_cache: Dict[str, ExtendedSessionData] = _LRUSessionCache(
            getattr(self._cache, "maxsize", 0),
            on_evict=lambda key: (
                self._cache_mtimes.pop(key, None),
                self._cache_fingerprints.pop(key, None),
            ),
        )


    def _load_session_from_disk(self, session_id: str, filepath: str) -> ExtendedSessionData:
        """Load extended session JSON from disk (caller must hold FileLock).

        Mirrors the base :meth:`DefaultSessionStore._load_session_from_disk`
        contract so the write-abort protection is honoured here too:

        * File does not exist → fresh empty session.
        * Malformed JSON → quarantine the corrupt file aside and surface the
          event before starting fresh, so its raw bytes are not silently
          overwritten by the next write (Issue #3715).
        * Transient ``OSError`` on an existing file → re-raise so the write
          paths (``_modify_session_locked``) abort instead of overwriting real
          history with an empty session. Previously this override swallowed
          ``IOError`` (an alias of ``OSError``) and returned an empty session,
          silently bypassing the base-class read-error safeguard.
        """
        if not _session_file_exists(filepath):
            return ExtendedSessionData(session_id=session_id)
        try:
            with open(filepath, "rb") as f:
                raw = f.read()
            data = json.loads(raw.decode("utf-8"))
            session = ExtendedSessionData.from_dict(data)
            if not self._owns_file(session_id, filepath, session):
                return ExtendedSessionData(session_id=session_id)
            # Bind the fingerprint to this parsed object and these exact bytes.
            # A later writer must not certify an older payload via its stats.
            with self._lock:
                self._cache_fingerprints[session_id] = (session, hashlib.sha256(raw).digest())
            return session
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            # Invalid UTF-8 (``UnicodeDecodeError``) is handled alongside
            # malformed JSON so a corrupt binary file is quarantined here too
            # rather than propagating and matching the base-store contract.
            quarantine_path = self._quarantine_corrupt(filepath)
            logger.error(
                "Session file %s contains invalid JSON; quarantined to %s and "
                "starting fresh: %s",
                filepath,
                quarantine_path or "<quarantine failed>",
                e,
            )
            self._fire_corruption_hook(session_id, str(e), quarantine_path)
            return ExtendedSessionData(session_id=session_id)
        except OSError as e:
            logger.error(
                f"Transient read error loading session {filepath}; "
                f"refusing to overwrite existing data: {e}"
            )
            raise
        except ValueError as e:
            # Unsupported/damaged references must not turn into a fresh record
            # or a legacy positional snapshot that restores unrelated history.
            raise OSError("invalid snapshot storage; preserving session") from e

    def _session_to_storage(self, session: SessionData) -> Dict[str, Any]:
        if isinstance(session, ExtendedSessionData):
            return session._to_storage_dict()
        return super()._session_to_storage(session)

    def _dump_session_json(self, data: Any, stream) -> None:
        if isinstance(data, dict) and "snapshot_storage" in data:
            stream.write(json.JSONEncoder(ensure_ascii=False, separators=(",", ":")).encode(data))
        else:
            super()._dump_session_json(data, stream)

    def _modify_session_locked(
        self,
        session_id: str,
        mutator,
        *,
        error_label: str = "modify session",
        apply_retention: bool = True,
        touch: bool = True,
    ) -> bool:
        """Locked read-modify-write preserving extended session fields."""
        try:
            filepath = self._get_session_path(session_id, strict=True)
        except OSError:
            logger.error("Failed to %s %s: could not migrate existing session", error_label, session_id)
            return False
        with FileLock(filepath, self.lock_timeout):
            try:
                session = self._load_session_from_disk(session_id, filepath)
            except OSError:
                logger.error("Failed to %s %s: could not read existing session", error_label, session_id)
                return False
            recovered = self._fold_spill(session_id, session)
            before = session.messages[:]
            if mutator(session) is False:
                return False
            self._invalidate_legacy_snapshots(session, before)
            if touch:
                session.updated_at = datetime.now(timezone.utc).isoformat()
            if apply_retention:
                self._enforce_window(session)
            if not self._atomic_write_json(filepath, self._session_to_storage(session)):
                logger.error("Failed to %s %s", error_label, session_id)
                return False
            self._settle_spill(session, recovered, filepath)
            self._cache_written_session(session, filepath)
            return True

    def _enforce_window(self, session: SessionData) -> None:
        before = session.messages[:]
        super()._enforce_window(session)
        self._invalidate_legacy_snapshots(session, before)

    @staticmethod
    def _invalidate_legacy_snapshots(session: SessionData, before: List[SessionMessage]) -> None:
        if isinstance(session, ExtendedSessionData):
            for snapshot in session.snapshots:
                index = snapshot.message_index
                if snapshot.transcript is None and index >= 0 and (
                    index >= len(session.messages)
                    or before[:index + 1] != session.messages[:index + 1]
                ):
                    snapshot.invalidated = True

    def _cache_written_session(self, session: ExtendedSessionData, filepath: str) -> None:
        """Bind the written object to exact bytes while the caller holds FileLock."""
        try:
            with open(filepath, "rb") as f:
                fingerprint = hashlib.sha256(f.read()).digest()
        except OSError:
            # The write succeeded; unavailable validation bytes only disable reuse.
            fingerprint = None
        with self._lock:
            self._cache[session.session_id] = session
            self._extended_cache[session.session_id] = session
            if fingerprint is None:
                self._cache_fingerprints.pop(session.session_id, None)
            else:
                self._cache_fingerprints[session.session_id] = (session, fingerprint)

    def _is_cache_valid(self, session_id: str) -> Optional[bool]:
        """Validate cached bytes; None means a transient validation failure."""
        with self._lock:
            if session_id not in self._extended_cache:
                return False
        filepath = self._get_session_path(session_id)
        try:
            with FileLock(filepath, self.lock_timeout):
                with open(filepath, "rb") as f:
                    fingerprint = hashlib.sha256(f.read()).digest()
                if self._spill_files(session_id):
                    return False  # a refused turn waits outside this file
                with self._lock:
                    cached = self._cache_fingerprints.get(session_id)
                    return (
                        cached is not None
                        and cached[0] is self._extended_cache.get(session_id)
                        and cached[1] == fingerprint
                    )
        except FileNotFoundError:
            return False
        except OSError:
            return None
    
    def _read_session_fresh(self, session_id: str) -> ExtendedSessionData:
        """Reload from disk and keep _cache and _extended_cache in sync."""
        session = super()._read_session_fresh(session_id)
        if not isinstance(session, ExtendedSessionData):
            session = ExtendedSessionData.from_session_data(session)
            with self._lock:
                self._cache[session_id] = session
        
        with self._lock:
            self._extended_cache[session_id] = session
        
        return session
    
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        tool_call_id: Optional[str] = None,
    ) -> bool:
        """
        Add a message to a session, preserving extended fields.
        
        Overrides parent to preserve extended session data. Accepts the
        optional ``tool_calls`` / ``tool_call_id`` fields (Issue #3089) so a
        tool-using session resumed from a hierarchical store replays the same
        transcript the model saw before.
        """

        message = SessionMessage(
            role=role,
            content=content,
            timestamp=time.time(),
            metadata=metadata or {},
            tool_calls=tool_calls,
            tool_call_id=tool_call_id,
        )

        return self._append_rows(session_id, [message], error_label="add message to session")
    
    def _load_extended_session(self, session_id: str, force_reload: bool = False) -> ExtendedSessionData:
        """Reuse parsed extended data only when its source bytes are unchanged."""
        # Force reload bypasses cache validation
        if force_reload:
            return self._read_session_fresh(session_id)
        valid = self._is_cache_valid(session_id)
        if valid is False:
            return self._read_session_fresh(session_id)
        
        # Invalidation may have raced with the content check.
        with self._lock:
            cached = self._extended_cache.get(session_id)
        if cached is not None:
            return cached
        return self._read_session_fresh(session_id)
    
    def _save_extended_session(
        self, session: ExtendedSessionData, *, apply_retention: bool = True
    ) -> bool:
        """Save extended session to disk."""
        try:
            filepath = self._get_session_path(session.session_id, strict=True)
        except OSError as exc:
            logger.error(f"Failed to save session {session.session_id}: {exc}")
            return False
        session.updated_at = datetime.now(timezone.utc).isoformat()
        
        # Match the inherited retention policy, including non-destructive
        # compaction and tool-exchange-aware truncation.
        if apply_retention:
            self._enforce_window(session)
        
        with FileLock(filepath, self.lock_timeout):
            try:
                import tempfile
                dir_path = os.path.dirname(filepath)
                os.makedirs(dir_path, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=dir_path,
                    delete=False,
                    suffix=".tmp"
                ) as f:
                    self._dump_session_json(self._session_to_storage(session), f)
                    temp_path = f.name
                
                os.replace(temp_path, filepath)
                
                self._cache_written_session(session, filepath)
                
                return True
            except (IOError, OSError) as e:
                logger.error(f"Failed to save session {session.session_id}: {e}")
                try:
                    if 'temp_path' in locals():
                        os.remove(temp_path)
                except (IOError, OSError):
                    pass
                return False
    
    def create_session(
        self,
        session_id: Optional[str] = None,
        title: Optional[str] = None,
        parent_id: Optional[str] = None,
        agent_name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Create a new session.
        
        Args:
            session_id: Optional custom session ID
            title: Optional session title
            parent_id: Optional parent session ID
            agent_name: Optional agent name
            metadata: Optional metadata
            
        Returns:
            The session ID

        Raises:
            ValueError: The session would be its own parent.
            OSError: Saving the session or registering its parent failed.
                A saved child is retained if parent registration fails.
        """
        sid = session_id or str(uuid.uuid4())
        if parent_id == sid:
            raise ValueError(f"Session {sid} cannot be its own parent")
        
        session = ExtendedSessionData(
            session_id=sid,
            title=title,
            parent_id=parent_id,
            agent_name=agent_name,
            metadata=metadata or {},
        )
        
        # Persist the child first so the parent never lists a child that was
        # never written to disk (Issue #5527).
        if not self._save_extended_session(session):
            raise OSError(f"Failed to save session {sid}")

        # Register only after the child exists on disk. The child is already
        # persisted, so any parent-registration failure — a ``False`` return or
        # an ``OSError`` raised while acquiring the parent's lock — must surface
        # the saved child's ID rather than leak a raw lock error (Issue #5527),
        # so a retry recovers the existing child instead of creating a duplicate.
        if parent_id:
            def _apply(parent_session: SessionData) -> None:
                assert isinstance(parent_session, ExtendedSessionData)
                if sid not in parent_session.children_ids:
                    parent_session.children_ids.append(sid)
            try:
                registered = self._modify_session_locked(
                    parent_id, _apply, error_label="update parent children"
                )
            except OSError as exc:
                raise OSError(
                    f"Session {sid} was saved; registration with parent {parent_id} "
                    "raised an error and may already be committed"
                ) from exc
            if not registered:
                raise OSError(
                    f"Session {sid} was saved but registration with parent "
                    f"{parent_id} failed"
                )
        
        return sid
    
    def fork_session(
        self,
        session_id: str,
        from_message_index: Optional[int] = None,
        title: Optional[str] = None,
    ) -> str:
        """
        Fork a session from a specific message.
        
        Args:
            session_id: The session to fork from
            from_message_index: Zero-based, inclusive message index to fork from
                (None = all messages, including an empty session).
            title: Optional title for the forked session
            
        Returns:
            The new forked session ID

        Raises:
            ValueError: The explicit message index is outside the parent history.
            OSError: Saving the fork or registering it with the parent failed.
                A saved fork is retained if parent registration fails.
        """
        # Force reload to get latest messages from disk
        parent = self._load_extended_session(session_id, force_reload=True)

        if from_message_index is not None and (
            from_message_index < 0 or from_message_index >= len(parent.messages)
        ):
            raise ValueError(f"Invalid message index {from_message_index}")
        
        # Determine which messages to copy
        if from_message_index is None:
            messages_to_copy = copy.deepcopy(parent.messages)
            fork_msg_id = None
        else:
            messages_to_copy = copy.deepcopy(parent.messages[:from_message_index + 1])
            fork_msg_id = str(from_message_index)
        
        # Create new session
        new_id = str(uuid.uuid4())
        forked_title = title or f"Fork of {parent.title or session_id}"
        
        forked = ExtendedSessionData(
            session_id=new_id,
            messages=messages_to_copy,
            parent_id=session_id,
            forked_from_message_id=fork_msg_id,
            title=forked_title,
            agent_name=parent.agent_name,
            # The parent keeps what it spent; the fork counts its own turns.
            metadata={
                key: copy.deepcopy(value) for key, value in parent.metadata.items()
                if key not in ("total_tokens", "token_count", "cost", "usage", "tool_stats")
            },
        )
        
        # Persist the fork first so the parent never lists a child that was
        # never written to disk (Issue #5527).
        if not self._save_extended_session(forked):
            raise OSError(f"Failed to save forked session {new_id}")

        def _register_fork(parent: SessionData) -> None:
            if new_id not in parent.children_ids:
                parent.children_ids.append(new_id)

        # The fork is already persisted, so any parent-registration failure —
        # a ``False`` return or an ``OSError`` raised while acquiring the
        # parent's lock — must surface the saved fork's ID rather than leak a
        # raw lock error (Issue #5527), so a retry recovers the existing fork
        # instead of creating a duplicate.
        try:
            registered = self._modify_session_locked(
                session_id, _register_fork, error_label="register forked session"
            )
        except OSError as exc:
            raise OSError(
                f"Forked session {new_id} was saved; registration with parent {session_id} "
                "raised an error and may already be committed"
            ) from exc
        if not registered:
            raise OSError(
                f"Forked session {new_id} was saved but registration with "
                f"parent {session_id} failed"
            )
        
        return new_id
    
    def get_children(self, session_id: str) -> List[str]:
        """Get all child session IDs."""
        session = self._load_extended_session(session_id)
        return session.children_ids.copy()
    
    def get_parent(self, session_id: str) -> Optional[str]:
        """Get parent session ID."""
        session = self._load_extended_session(session_id)
        return session.parent_id
    
    def get_session_tree(self, session_id: str) -> Dict[str, Any]:
        """
        Get the full session tree starting from a session.

        Returns a nested dictionary representing the tree structure.

        Uses an explicit traversal stack instead of recursion so deep
        parent-child chains built via :meth:`create_session` no longer raise
        ``RecursionError`` once they exceed Python's recursion limit.

        A repeated ID on the current ancestor path is treated as a cycle and
        rejected with ``ValueError``; a global visited set is intentionally not
        used so a descendant shared across different branches is preserved.
        """
        root_session = self._load_extended_session(session_id)
        root = {
            "session_id": root_session.session_id,
            "title": root_session.title,
            "message_count": len(root_session.messages),
            "children": [],
        }

        # A single active-path set holds the ancestor ids on the branch
        # currently being descended. Ids are added when a frame is pushed and
        # removed when it is popped, so the set only ever reflects the current
        # root-to-node path (O(depth) memory, not O(depth^2)). This still lets a
        # descendant shared across sibling branches be visited more than once,
        # while a repeat on the active path is reported as a cycle.
        path = {root_session.session_id}
        # Stack items: (node_dict, iterator over child ids, own session id).
        stack = [(root, iter(root_session.children_ids), root_session.session_id)]

        while stack:
            node, child_iter, node_id = stack[-1]
            child_id = next(child_iter, None)
            if child_id is None:
                stack.pop()
                path.discard(node_id)
                continue

            if child_id in path:
                raise ValueError(
                    f"Cycle detected in session tree at '{child_id}'"
                )

            child_session = self._load_extended_session(child_id)
            child_node = {
                "session_id": child_session.session_id,
                "title": child_session.title,
                "message_count": len(child_session.messages),
                "children": [],
            }
            node["children"].append(child_node)
            path.add(child_id)
            stack.append(
                (child_node, iter(child_session.children_ids), child_id)
            )

        return root
    
    def create_snapshot(
        self,
        session_id: str,
        label: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Create a snapshot of the current session state.

        Persist the active messages, archive and compaction checkpoint so
        later retention cannot move the snapshot's restore point.
        
        Args:
            session_id: The session to snapshot
            label: Optional label for the snapshot
            metadata: Optional metadata
            
        Returns:
            The snapshot ID

        Raises:
            OSError: The snapshot could not be persisted.
        """
        snapshot = SessionSnapshot(
            session_id=session_id,
            message_index=-1,  # Set from fresh session inside locked write
            label=label,
            metadata=metadata or {},
        )

        def _record_snapshot(session: SessionData) -> None:
            # The caller already holds the session write lock. Read the base
            # transcript schema so existing durable checkpoint fields are not
            # lost through the hierarchy's partial legacy field conversion.
            captured = DefaultSessionStore._load_session_from_disk(
                self, session_id, self._get_session_path(session_id)
            )
            self._fold_spill(session_id, captured)  # as ``session`` already has them
            snapshot.message_index = (
                len(captured.messages) - 1 if captured.messages else -1
            )
            snapshot.transcript = copy.deepcopy({
                "messages": [message.to_dict() for message in captured.messages],
                "archived_messages": [message.to_dict() for message in captured.archived_messages],
                "last_compaction": captured.last_compaction.to_dict() if captured.last_compaction else None,
            })
            session.last_compaction = captured.last_compaction
            session.snapshots.append(snapshot)

        # Recording a snapshot must not compact or truncate an imported live
        # transcript, so skip retention on this write. Raise on a failed
        # durable write instead of returning a success-shaped ID (Issue #5527).
        if not self._modify_session_locked(
            session_id, _record_snapshot, error_label="create snapshot",
            apply_retention=False,
        ):
            raise OSError(f"Failed to save snapshot {snapshot.id} for session {session_id}")
        
        return snapshot.id
    
    def get_snapshots(self, session_id: str) -> List[SessionSnapshot]:
        """Get all snapshots for a session."""
        session = self._load_extended_session(session_id)
        return session.snapshots.copy()
    
    def revert_to_snapshot(self, session_id: str, snapshot_id: str) -> bool:
        """
        Revert a session to a snapshot.
        
        Args:
            session_id: The session to revert
            snapshot_id: The snapshot to revert to
            
        Returns:
            True if successful; False for missing or invalidated legacy snapshots.
        """
        def _apply(session: SessionData) -> None:
            assert isinstance(session, ExtendedSessionData)
            
            # Find the snapshot
            snapshot = None
            for s in session.snapshots:
                if s.id == snapshot_id:
                    snapshot = s
                    break
            
            if snapshot is None:
                logger.warning(f"Snapshot {snapshot_id} not found")
                raise ValueError(f"Snapshot {snapshot_id} not found")
            
            if snapshot.invalidated:
                raise ValueError("Legacy snapshot position was invalidated by retention")
            if snapshot.transcript is not None:
                restored = SessionData.from_dict({"session_id": session_id, **snapshot.transcript})
                session.messages = restored.messages
                session.archived_messages = restored.archived_messages
                session.last_compaction = restored.last_compaction
            elif snapshot.message_index >= len(session.messages):
                raise ValueError("Legacy snapshot position is outside the retained history")
            else:
                session._truncate_messages(max(0, snapshot.message_index + 1))
                
        try:
            return self._modify_session_locked(
                session_id, _apply, error_label="revert to snapshot",
                apply_retention=False,
            )
        except ValueError:
            return False
    
    def revert_to_message(self, session_id: str, message_index: int) -> bool:
        """
        Revert a session to a specific message index.
        
        Args:
            session_id: The session to revert
            message_index: The message index to revert to
            
        Returns:
            True if successful
        """
        def _apply(session: SessionData) -> None:
            assert isinstance(session, ExtendedSessionData)
            
            if message_index < 0 or message_index >= len(session.messages):
                logger.warning(f"Invalid message index {message_index}")
                raise ValueError(f"Invalid message index {message_index}")
            
            session._truncate_messages(message_index + 1)
            
        try:
            return self._modify_session_locked(session_id, _apply, error_label="revert to message")
        except ValueError:
            return False
    
    def share_session(self, session_id: str) -> bool:
        """Mark a session as shared."""
        def _apply(session: SessionData) -> None:
            assert isinstance(session, ExtendedSessionData)
            session.is_shared = True
        return self._modify_session_locked(session_id, _apply, error_label="share session")
    
    def unshare_session(self, session_id: str) -> bool:
        """Mark a session as not shared."""
        def _apply(session: SessionData) -> None:
            assert isinstance(session, ExtendedSessionData)
            session.is_shared = False
        return self._modify_session_locked(session_id, _apply, error_label="unshare session")
    
    def is_shared(self, session_id: str) -> bool:
        """Check if a session is shared."""
        session = self._load_extended_session(session_id)
        return session.is_shared
    
    def set_title(self, session_id: str, title: str) -> bool:
        """Set session title."""
        def _apply(session: SessionData) -> None:
            assert isinstance(session, ExtendedSessionData)
            session.title = title
        return self._modify_session_locked(session_id, _apply, error_label="set session title")
    
    async def auto_title(self, session_id: str) -> bool:
        """Generate and set title automatically from first exchange.
        
        Args:
            session_id: Session to generate title for
            
        Returns:
            True if title was generated and set, False otherwise
        """
        import asyncio
        
        # Load session in thread to avoid blocking event loop
        session = await asyncio.to_thread(self._load_extended_session, session_id)
        
        # Skip if already has a title
        if session.title and session.title.strip():
            return False
            
        # Need at least one user and one assistant message
        messages = session.messages
        if not messages or len(messages) < 2:
            return False
            
        # Find first user message and first assistant response
        user_msg = None
        assistant_msg = None
        
        for msg in messages:
            # Handle both SessionMessage dataclass and dict formats
            if hasattr(msg, 'role'):
                role = msg.role
                content = msg.content
            else:
                role = msg.get("role")
                content = msg.get("content", "")
                
            if role == "user" and not user_msg:
                if isinstance(content, str) and content.strip():
                    user_msg = content
            elif role == "assistant" and not assistant_msg and user_msg:
                if isinstance(content, str) and content.strip():
                    assistant_msg = content
                    break
        
        if not user_msg or not assistant_msg:
            return False
            
        try:
            # Generate title using title module
            from .title import generate_title_async
            title = await generate_title_async(user_msg, assistant_msg)
            
            if title and title.strip():
                # Use locked read-modify-write to avoid overwriting concurrent updates
                def _apply(fresh_session: SessionData) -> None:
                    assert isinstance(fresh_session, ExtendedSessionData)
                    # Only set title if it's still empty
                    if not fresh_session.title or not fresh_session.title.strip():
                        fresh_session.title = title.strip()
                        
                return await asyncio.to_thread(
                    self._modify_session_locked, 
                    session_id, 
                    _apply, 
                    error_label="auto-title session"
                )
                
        except Exception as e:
            # Title generation failed - log with context instead of silent failure
            import logging
            logger = logging.getLogger(__name__)
            logger.debug("Auto title generation failed for session %s: %s", session_id, str(e))
            
        return False
    
    def get_extended_session(self, session_id: str,
                             force_reload: bool = False) -> ExtendedSessionData:
        """Get extended data, reusing parsed data when the JSON bytes match.

        Pass force_reload=True to reload regardless of content validation.
        """
        return self._load_extended_session(session_id, force_reload=force_reload)

    def invalidate_cache(self, session_id: Optional[str] = None) -> None:
        """Invalidate base and extended in-memory caches atomically."""
        with self._lock:
            if session_id:
                self._cache.pop(session_id, None)
                self._extended_cache.pop(session_id, None)
                self._cache_fingerprints.pop(session_id, None)
                self._cache_mtimes.pop(session_id, None)
            else:
                self._cache.clear()
                self._extended_cache.clear()
                self._cache_fingerprints.clear()
                self._cache_mtimes.clear()
    
    def export_session(self, session_id: str) -> Dict[str, Any]:
        """
        Export a session to a portable format.
        
        Returns a dictionary that can be serialized to JSON.
        """
        # Force reload to get latest data
        session = self._load_extended_session(session_id, force_reload=True)
        return session.to_dict()
    
    def import_session(
        self,
        data: Dict[str, Any],
        new_session_id: Optional[str] = None,
    ) -> str:
        """
        Import a session from exported data.
        
        Args:
            data: The exported session data
            new_session_id: Optional new session ID (generates one if not provided)
            
        Returns:
            The imported session ID

        Raises:
            OSError: The imported session could not be persisted.
        """
        session = ExtendedSessionData.from_dict(data)
        
        if new_session_id:
            session.session_id = new_session_id
        else:
            session.session_id = str(uuid.uuid4())
        
        # Clear hierarchy references since this is an import
        session.parent_id = None
        session.children_ids = []
        session.forked_from_message_id = None
        
        # Restore the exported record in full, independent of the destination
        # window. Retention applies to subsequent ordinary writes. Raise on a
        # failed durable write rather than returning a success ID (Issue #5527).
        if not self._save_extended_session(session, apply_retention=False):
            raise OSError(f"Failed to save imported session {session.session_id}")
        return session.session_id

# Global hierarchical store instance
_hierarchical_store: Optional[HierarchicalSessionStore] = None
_hierarchical_lock = threading.Lock()

def get_hierarchical_session_store() -> HierarchicalSessionStore:
    """Get the global hierarchical session store instance."""
    global _hierarchical_store
    
    if _hierarchical_store is None:
        with _hierarchical_lock:
            if _hierarchical_store is None:
                _hierarchical_store = HierarchicalSessionStore()
    
    return _hierarchical_store
