"""
Durable interactive callback-payload store for PraisonAI bots.

A ``reply``/``select`` value too long for a channel's inline callback cap
(e.g. Telegram's 64 bytes) is stored under a short ``@<ref>`` and resolved back
on click. The core ``InMemoryCallbackPayloadStore`` is per-process, so a button
rendered before a restart or a dormancy/wake cycle stops working. This
SQLite-backed store keeps those refs on disk, like the outbox, DLQ and approval
store already do.

Storage schema::

    callback_payloads(
        ref TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        expires_at REAL NOT NULL,  -- epoch seconds
        ts REAL NOT NULL           -- insert time, for FIFO eviction
    )

Refs are content-addressed (hash of scope + value), so bots sharing one file
cannot collide on different values.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)

_DEFAULT_MAX_ENTRIES = 4096  # matches InMemoryCallbackPayloadStore


class SqliteCallbackPayloadStore:
    """SQLite-backed durable :class:`CallbackPayloadStoreProtocol`.

    Args:
        path: SQLite file path. Created if missing; parent dirs created.
        max_entries: Maximum entries kept; oldest inserted are evicted first.
    """

    def __init__(
        self,
        path: Union[str, Path],
        *,
        max_entries: int = _DEFAULT_MAX_ENTRIES,
    ) -> None:
        self.path = Path(path).expanduser()
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=30)
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS callback_payloads(
                    ref TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    ts REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_callback_payloads_ts "
                "ON callback_payloads(ts)"
            )
            conn.commit()

    def put(self, ref: str, value: str, *, expires_at: float) -> None:
        """Persist ``value`` under ``ref`` until ``expires_at`` (epoch seconds)."""
        now = time.time()
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                "DELETE FROM callback_payloads WHERE expires_at <= ?", (now,)
            )
            conn.execute(
                "INSERT INTO callback_payloads(ref, value, expires_at, ts) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(ref) DO UPDATE SET value = excluded.value, "
                "expires_at = excluded.expires_at, ts = excluded.ts",
                (ref, value, float(expires_at), now),
            )
            row = conn.execute("SELECT COUNT(*) FROM callback_payloads").fetchone()
            excess = (int(row[0]) if row else 0) - self.max_entries
            if excess > 0:
                conn.execute(
                    "DELETE FROM callback_payloads WHERE ref IN ("
                    "SELECT ref FROM callback_payloads ORDER BY ts ASC, rowid ASC "
                    "LIMIT ?)",
                    (excess,),
                )
            conn.commit()

    def get(self, ref: str) -> Optional[str]:
        """Return the value stored for ``ref``, or ``None`` if unknown/expired."""
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT value, expires_at FROM callback_payloads WHERE ref = ?",
                (ref,),
            ).fetchone()
            if row is None:
                return None
            value, expires_at = row
            now = time.time()
            if float(expires_at) <= now:
                conn.execute(
                    "DELETE FROM callback_payloads WHERE ref = ? AND expires_at <= ?",
                    (ref, now),
                )
                conn.commit()
                return None
            return value

    async def aget(self, ref: str) -> Optional[str]:
        """Look up a callback without blocking the platform event loop."""
        return await asyncio.to_thread(self.get, ref)


def build_callback_store(platform: str, *, account_id: str = ""):
    """Return the callback-payload store scoped to a platform and bot account.

    Durable by default: a :class:`SqliteCallbackPayloadStore` at
    ``<PRAISONAI_HOME or ~/.praisonai>/state/<platform>/``, under an account
    subdirectory when a bot account is supplied. If that store
    cannot be opened, logs a warning and falls back to the core in-memory store
    so rendering keeps working.
    """
    try:
        from ._session import resolve_durable_store_dir

        directory = resolve_durable_store_dir(platform)
        if account_id:
            directory = directory / hashlib.sha256(account_id.encode("utf-8")).hexdigest()
        path = directory / "callback_payloads.sqlite"
        return SqliteCallbackPayloadStore(path)
    except Exception as e:
        logger.warning(
            "Durable callback payload store unavailable, using in-memory store "
            "(over-cap buttons will not survive a restart): %s",
            e,
        )
        from praisonaiagents.bots import InMemoryCallbackPayloadStore

        return InMemoryCallbackPayloadStore()
