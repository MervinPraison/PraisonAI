"""
DbSessionAdapter — bridges PraisonDB (DbAdapter) to SessionStoreProtocol.

Allows managed agents to persist session data (messages, metadata, usage,
compute refs) to any database supported by PraisonDB: PostgreSQL, SQLite,
MySQL, Redis, etc.

Usage::

    from praisonai.db import PraisonDB
    from praisonai.integrations.db_session_adapter import DbSessionAdapter

    db = PraisonDB(database_url="postgresql://localhost/praisonai")
    store = DbSessionAdapter(db)
    # store satisfies SessionStoreProtocol
"""

import logging
import threading
import time
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


class DbSessionAdapter:
    """Wraps a PraisonDB (DbAdapter) to satisfy SessionStoreProtocol.

    Stores chat messages via the DbAdapter's on_user_message / on_agent_message
    hooks, and stores metadata (agent IDs, usage, compute refs) in an in-memory
    dict that is flushed to the DB session metadata on every mutation.

    This class satisfies ``SessionStoreProtocol`` via structural subtyping
    (duck typing) — it implements all five required methods.
    """

    def __init__(self, db: Any):
        self._db = db
        self._sessions: Set[str] = set()
        self._metadata: Dict[str, Dict[str, Any]] = {}
        self._history_cache: Dict[str, List[Dict[str, str]]] = {}
        self._cleared_sessions: Set[str] = set()
        # Guards the four in-memory containers above. DB I/O is kept outside
        # the lock (it may be slow or re-enter this adapter).
        self._lock = threading.RLock()
        # Per-session init locks serialise the (non-idempotent) on_agent_start
        # call so two threads racing on first access don't both hit the DB.
        self._init_locks: Dict[str, threading.Lock] = {}

    def _conversation_store(self) -> Any:
        """Optional ConversationStore behind the DbAdapter (if present)."""
        init = getattr(self._db, "_init_stores", None)
        if callable(init):
            try:
                init()
            except Exception as e:
                logger.debug("[db_session_adapter] _init_stores failed: %s", e)

        for obj in (self._db, getattr(self._db, "_orchestrator", None)):
            if obj is None:
                continue
            conv = getattr(obj, "conversation", None)
            if conv is not None:
                return conv
            conv = getattr(obj, "_conversation_store", None)
            if conv is not None:
                return conv
        return None

    def _load_metadata_from_db(self, session_id: str) -> Dict[str, Any]:
        """Load persisted session metadata after a process restart."""
        conv = self._conversation_store()
        if conv is None or not hasattr(conv, "get_session"):
            return {}
        try:
            session = conv.get_session(session_id)
            if session is not None and getattr(session, "metadata", None):
                return dict(session.metadata)
        except Exception as e:
            logger.warning(
                "[db_session_adapter] load metadata failed for %s: %s",
                session_id,
                e,
            )
        return {}

    def _persist_metadata_to_db(self, session_id: str) -> None:
        """Flush in-memory metadata to the conversation session row."""
        meta = self._metadata.get(session_id)
        if not meta:
            return
        conv = self._conversation_store()
        if conv is None or not hasattr(conv, "get_session"):
            return
        try:
            from ..persistence.conversation.base import ConversationSession

            session = conv.get_session(session_id)
            if session is None:
                conv.create_session(
                    ConversationSession(session_id=session_id, metadata=dict(meta))
                )
            else:
                session.metadata = {**(session.metadata or {}), **meta}
                # Not every store refreshes this itself, and it orders list_sessions().
                session.updated_at = time.time()
                conv.update_session(session)
        except Exception as e:
            logger.warning(
                "[db_session_adapter] persist metadata failed for %s: %s",
                session_id,
                e,
            )

    def _purge_persisted_messages(self, session_id: str) -> None:
        """Remove persisted messages when the session is cleared or deleted."""
        conv = self._conversation_store()
        if conv is not None and hasattr(conv, "delete_messages"):
            try:
                conv.delete_messages(session_id, None)
            except Exception as e:
                logger.warning(
                    "[db_session_adapter] delete_messages failed for %s: %s",
                    session_id,
                    e,
                )

    def _purge_persisted_metadata(self, session_id: str) -> None:
        """Remove persisted metadata when the session is deleted."""
        conv = self._conversation_store()
        if conv is None:
            return
        try:
            if hasattr(conv, "delete_session"):
                conv.delete_session(session_id)
            elif hasattr(conv, "get_session") and hasattr(conv, "update_session"):
                session = conv.get_session(session_id)
                if session is not None:
                    session.metadata = {}
                    conv.update_session(session)
        except Exception as e:
            logger.warning(
                "[db_session_adapter] purge metadata failed for %s: %s",
                session_id,
                e,
            )

    def _ensure_session(self, session_id: str, agent_name: str = "ManagedAgent") -> None:
        """Ensure session exists in the DB adapter."""
        with self._lock:
            if session_id in self._sessions:
                return
            # Grab (or create) a per-session init lock while holding the shared
            # lock so all racers agree on the same lock object.
            init_lock = self._init_locks.setdefault(session_id, threading.Lock())
        # Serialise first-time initialisation: only one thread calls the
        # non-idempotent on_agent_start; the rest see _sessions populated and
        # return early. The DB call stays outside the shared lock (it may be
        # slow or re-enter this adapter).
        with init_lock:
            with self._lock:
                if session_id in self._sessions:  # initialised while we waited
                    return
                skip_history = session_id in self._cleared_sessions
                if skip_history:
                    self._cleared_sessions.discard(session_id)
            try:
                msgs = self._db.on_agent_start(agent_name, session_id)
            except Exception as e:
                logger.warning("[db_session_adapter] on_agent_start failed: %s", e)
                with self._lock:
                    self._sessions.add(session_id)
                return
            with self._lock:
                if msgs and not skip_history:
                    self._history_cache[session_id] = [
                        {"role": m.role, "content": m.content} for m in msgs
                    ]
                elif skip_history:
                    self._history_cache[session_id] = []
                if session_id not in self._metadata:
                    loaded = self._load_metadata_from_db(session_id)
                    if loaded:
                        self._metadata[session_id] = loaded
                self._sessions.add(session_id)

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Add a message to a session."""
        self._ensure_session(session_id)
        try:
            if role == "user":
                self._db.on_user_message(session_id, content, metadata=metadata)
            elif role == "assistant":
                self._db.on_agent_message(session_id, content, metadata=metadata)
            elif role == "tool":
                self._db.on_tool_call(
                    session_id,
                    tool_name=metadata.get("tool_name", "unknown") if metadata else "unknown",
                    args=metadata.get("args", {}) if metadata else {},
                    result=content,
                    metadata=metadata,
                )
            else:
                self._db.on_user_message(session_id, content, metadata={"role": role, **(metadata or {})})

            with self._lock:
                self._history_cache.setdefault(session_id, []).append(
                    {"role": role, "content": content}
                )
            return True
        except Exception as e:
            logger.warning("[db_session_adapter] add_message failed: %s", e)
            return False

    def get_chat_history(
        self,
        session_id: str,
        max_messages: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """Get chat history in LLM-compatible format."""
        self._ensure_session(session_id)
        with self._lock:
            history = list(self._history_cache.get(session_id, []))
        if max_messages:
            return history[-max_messages:]
        return history

    def clear_session(self, session_id: str) -> bool:
        """Clear all messages from a session."""
        with self._lock:
            exists = session_id in self._sessions
        if exists:
            try:
                self._db.on_agent_end(session_id)
            except Exception as e:
                logger.warning("[db_session_adapter] on_agent_end failed: %s", e)
        self._purge_persisted_messages(session_id)
        with self._lock:
            self._history_cache[session_id] = []
            self._sessions.discard(session_id)
            self._cleared_sessions.add(session_id)
        return True

    def delete_session(self, session_id: str) -> bool:
        """Delete a session completely."""
        self._purge_persisted_messages(session_id)
        self._purge_persisted_metadata(session_id)
        with self._lock:
            self._history_cache.pop(session_id, None)
            self._metadata.pop(session_id, None)
            self._sessions.discard(session_id)
            self._cleared_sessions.discard(session_id)
            self._init_locks.pop(session_id, None)
        try:
            self._db.on_agent_end(session_id)
        except Exception:
            pass
        return True

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List stored sessions, most recently updated first.

        Reads the database, so sessions saved by other processes are included.

        Raises:
            RuntimeError: If the database cannot be opened or read. The message
                leaves out the driver's text, which can hold the database URL.
        """
        conv = self._conversation_store()
        if conv is None:
            raise RuntimeError(
                "Cannot open the session database. Check the database URL, that "
                "the database is reachable and that its driver is installed."
            )
        try:
            return [
                {
                    "session_id": row.session_id,
                    "title": row.name,
                    "updated_at": row.updated_at,
                    "metadata": dict(row.metadata or {}),
                }
                for row in conv.list_sessions(limit=limit)
            ]
        except Exception as e:
            raise RuntimeError(
                f"Cannot read the session database ({type(e).__name__})."
            ) from e

    def session_exists(self, session_id: str) -> bool:
        """Check if a session exists."""
        with self._lock:
            return session_id in self._sessions

    # ------------------------------------------------------------------
    # Extended metadata API (beyond SessionStoreProtocol minimum)
    # ------------------------------------------------------------------

    def set_metadata(self, session_id: str, metadata: Dict[str, Any]) -> None:
        """Store metadata for a session (agent IDs, usage, compute refs)."""
        with self._lock:
            self._metadata.setdefault(session_id, {}).update(metadata)
        self._persist_metadata_to_db(session_id)

    def get_metadata(self, session_id: str) -> Dict[str, Any]:
        """Retrieve metadata for a session."""
        with self._lock:
            if session_id in self._metadata:
                return dict(self._metadata[session_id])
        loaded = self._load_metadata_from_db(session_id)
        if loaded:
            with self._lock:
                self._metadata[session_id] = loaded
        return dict(loaded)

    # ------------------------------------------------------------------
    # Session data access (used by DefaultSessionStore-compatible code)
    # ------------------------------------------------------------------

    def get_session(self, session_id: str) -> Any:
        """Return a session-like object with .metadata for compatibility.

        Returns None if session doesn't exist.
        """
        with self._lock:
            if session_id not in self._sessions:
                return None

        class _SessionProxy:
            def __init__(self, sid, meta):
                self.session_id = sid
                self.metadata = meta
        return _SessionProxy(session_id, self.get_metadata(session_id))

    def update_session_metadata(self, session_id: str, **fields: Any) -> None:
        """Update session metadata fields (DefaultSessionStore-compatible)."""
        if not fields:
            return
        with self._lock:
            meta = self._metadata.setdefault(session_id, {})
            for key, value in fields.items():
                if value is not None:
                    meta[key] = value
