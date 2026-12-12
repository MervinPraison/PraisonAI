"""
Durable run-control store for gateway ``SessionRunControl``.

Implements ``RunControlStoreProtocol`` on SQLite (stdlib) so a user's run
claim and merged pending follow-up survive a restart and are shared by every
worker that opens the same database file. A claim left by a crashed worker is
reclaimable after ``lease_seconds``.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Iterator, Optional, Union

_DEFAULT_LEASE_SECONDS = 900.0  # matches the inbound idempotency inflight lease


class SqliteRunControlStore:
    """SQLite-backed :class:`RunControlStoreProtocol`.

    Args:
        path: SQLite file path. Created if missing; parent dirs created.
        lease_seconds: A run claim older than this is treated as abandoned
            (its worker crashed) and can be re-claimed.
    """

    def __init__(
        self,
        path: Union[str, Path],
        *,
        lease_seconds: float = _DEFAULT_LEASE_SECONDS,
    ) -> None:
        self.path = Path(path).expanduser()
        self.lease_seconds = float(lease_seconds)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._txn() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS run_claims("
                "user_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, ts REAL NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS run_pending("
                "user_id TEXT PRIMARY KEY, text TEXT NOT NULL)"
            )

    @contextmanager
    def _txn(self) -> Iterator[sqlite3.Connection]:
        """One ``BEGIN IMMEDIATE`` write transaction, atomic across processes."""
        with self._lock, closing(
            sqlite3.connect(str(self.path), timeout=30, isolation_level=None)
        ) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    def mark_running(self, user_id: str, run_id: str) -> bool:
        now = time.time()
        with self._txn() as conn:
            conn.execute(
                "DELETE FROM run_claims WHERE user_id = ? AND ? - ts > ?",
                (user_id, now, self.lease_seconds),
            )
            conn.execute(
                "INSERT OR IGNORE INTO run_claims(user_id, run_id, ts) VALUES (?, ?, ?)",
                (user_id, run_id, now),
            )
            row = conn.execute(
                "SELECT run_id FROM run_claims WHERE user_id = ?", (user_id,)
            ).fetchone()
        return row is not None and row[0] == run_id

    def append_pending(self, user_id: str, text: str) -> bool:
        with self._txn() as conn:
            row = conn.execute(
                "SELECT text FROM run_pending WHERE user_id = ?", (user_id,)
            ).fetchone()
            merged = f"{row[0]}\n{text}" if row else text
            conn.execute(
                "INSERT OR REPLACE INTO run_pending(user_id, text) VALUES (?, ?)",
                (user_id, merged),
            )
        return row is not None

    def take_pending(self, user_id: str) -> Optional[str]:
        with self._txn() as conn:
            row = conn.execute(
                "SELECT text FROM run_pending WHERE user_id = ?", (user_id,)
            ).fetchone()
            if row:
                conn.execute("DELETE FROM run_pending WHERE user_id = ?", (user_id,))
        return row[0] if row else None

    def clear(self, user_id: str, run_id: str) -> None:
        with self._txn() as conn:
            conn.execute(
                "DELETE FROM run_claims WHERE user_id = ? AND run_id = ?",
                (user_id, run_id),
            )
