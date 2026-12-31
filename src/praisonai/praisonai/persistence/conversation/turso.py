"""
Turso/libSQL implementation of ConversationStore.

Requires: libsql
Install: pip install libsql
"""

import logging
import os
from contextlib import nullcontext
from typing import Any, Optional

from .base import ConversationStore, ConversationSession, ConversationMessage, validate_identifier  # noqa: F401
from ._sqlite_base import _SQLiteConversationStoreBase

logger = logging.getLogger(__name__)

try:
    import libsql
except ImportError:
    libsql = None


class TursoConversationStore(_SQLiteConversationStoreBase):
    """
    Turso/libSQL-based conversation store.
    
    Uses Turso's SQLite-compatible edge database with optional embedded replicas.
    
    Example:
        store = TursoConversationStore(
            url="libsql://mydb-user.turso.io",
            auth_token="eyJ..."
        )
    """
    
    _backend_name = "Turso"
    
    def __init__(
        self,
        url: Optional[str] = None,
        auth_token: Optional[str] = None,
        local_path: str = "praisonai_turso.db",
        table_prefix: str = "praison_",
        auto_create_tables: bool = True,
        sync_on_write: bool = True,
    ):
        """
        Initialize Turso conversation store.
        
        Args:
            url: Turso database URL (libsql://...)
            auth_token: Turso authentication token
            local_path: Local SQLite file for embedded replica
            table_prefix: Prefix for table names
            auto_create_tables: Create tables if they don't exist
            sync_on_write: Sync to remote after writes (embedded replica mode)
        """
        if libsql is None:
            raise ImportError(
                "libsql is required for Turso support. "
                "Install with: pip install libsql"
            )
        
        self._url = url or os.getenv("TURSO_DATABASE_URL")
        self._auth_token = auth_token or os.getenv("TURSO_AUTH_TOKEN")
        validate_identifier(table_prefix, "table_prefix")
        self.table_prefix = table_prefix
        self._sync_on_write = sync_on_write
        
        # Connect — remote or embedded replica
        if self._url and self._auth_token:
            self._conn = libsql.connect(
                local_path,
                sync_url=self._url,
                auth_token=self._auth_token,
            )
            # Initial sync from remote
            self._conn.sync()
            logger.info(f"Turso connected (embedded replica): {self._url}")
        elif self._url:
            # Remote-only (no local replica)
            self._conn = libsql.connect(
                local_path,
                sync_url=self._url,
                auth_token=self._auth_token or "",
            )
            logger.info(f"Turso connected (remote): {self._url}")
        else:
            # Local-only mode (useful for testing)
            self._conn = libsql.connect(local_path)
            self._sync_on_write = False
            logger.info(f"Turso connected (local only): {local_path}")
        
        if auto_create_tables:
            self._create_tables(self._conn)
    
    def _sync(self):
        """Sync local replica to remote if in embedded replica mode."""
        if self._sync_on_write:
            try:
                self._conn.sync()
            except Exception as e:
                logger.warning(f"Turso sync failed: {e}")
    
    def _connection(self) -> Any:
        """Lend the one open connection."""
        return nullcontext(self._conn)
    
    def _commit(self, conn: Any) -> None:
        """Commit one write and sync it to the remote."""
        conn.commit()
        self._sync()
    
    def close(self) -> None:
        """Close the store and release resources."""
        if self._conn:
            self._conn.close()
            self._conn = None
