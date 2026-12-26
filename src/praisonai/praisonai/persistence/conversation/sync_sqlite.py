"""
Synchronous SQLite implementation of ConversationStore.

Provides blocking database operations using the standard sqlite3 library.
Safe for multi-agent use via per-operation connection locking.

Schema and CRUD logic live in the shared
``_sqlite_base._SQLiteConversationStoreBase``; this subclass owns only the
connection-acquisition strategy (a fresh connection per call, guarded by a
re-entrant lock) plus an explicit ``init()`` for table creation.

Example:
    store = SyncSQLiteConversationStore(path="./conversations.db")
    store.init()
"""

import logging
import sqlite3
import threading
from contextlib import contextmanager
from typing import Iterator

from .base import validate_identifier
from ._sqlite_base import _SQLiteConversationStoreBase

logger = logging.getLogger(__name__)


class SyncSQLiteConversationStore(_SQLiteConversationStoreBase):
    """
    Synchronous SQLite conversation store using sqlite3.
    
    Provides blocking database operations with per-call locking
    for multi-agent safety.
    """
    
    #: This store refreshes updated_at on update for multi-agent consistency.
    _refresh_updated_at_on_update = True
    
    def __init__(
        self,
        path: str = "praisonai_conversations.db",
        table_prefix: str = "praison_",
    ):
        """
        Initialize sync SQLite store.
        
        Args:
            path: Path to SQLite database file
            table_prefix: Prefix for table names
        """
        self.path = path
        validate_identifier(table_prefix, "table_prefix")
        self.table_prefix = table_prefix
        self._lock = threading.RLock()
        self._initialized = False
        # An in-memory database lives as long as its connection: keep one.
        self._memory_conn = None
    
    def init(self):
        """Initialize connection and create tables."""
        with self._lock:
            if self._initialized:
                return
            
            conn = self._new_connection()
            try:
                self._create_tables(conn)
                self._initialized = True
            finally:
                self._release(conn)
    
    def _new_connection(self) -> sqlite3.Connection:
        """Create a sqlite3 connection, or return the one of an in-memory database."""
        if self._memory_conn is not None:
            return self._memory_conn
        in_memory = self.path == ":memory:"
        # The store lock serialises every use of the shared in-memory connection.
        conn = sqlite3.connect(self.path, check_same_thread=not in_memory)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.row_factory = sqlite3.Row
        if in_memory:
            self._memory_conn = conn
        return conn
    
    def _release(self, conn: sqlite3.Connection) -> None:
        """End one use of ``conn``: drop what was not committed, close a file."""
        if conn is self._memory_conn:
            conn.rollback()
        else:
            conn.close()
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get a thread-safe connection."""
        if not self._initialized:
            self.init()
        return self._new_connection()
    
    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a fresh per-call connection under the store lock."""
        with self._lock:
            conn = self._get_connection()
            try:
                yield conn
            finally:
                self._release(conn)
    
    def clear_session(self, session_id: str) -> bool:
        """Clear all messages from a session (keep session metadata)."""
        return self.delete_messages(session_id) > 0
    
    def close(self) -> None:
        """Close an in-memory database; a file has no connection open between calls."""
        with self._lock:
            if self._memory_conn is not None:
                self._memory_conn.close()
                self._memory_conn = None
                self._initialized = False
