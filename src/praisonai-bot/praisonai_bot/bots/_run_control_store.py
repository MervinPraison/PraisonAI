"""
Shared run-control store for gateway ``SessionRunControl``.

SQLite (stdlib) keeps one run claim and one merged pending follow-up per user,
shared by every worker that opens the same database file. Each transition is a
single ``BEGIN IMMEDIATE`` transaction, so a follow-up can never land in the
pending slot after its owner released the claim:

* :meth:`claim_or_enqueue` either claims the slot or appends to pending.
* :meth:`release_or_handoff` either hands pending to the holder (claim kept)
  or releases the claim.

A claim left by a crashed worker is reclaimable after ``lease_seconds``.
Calls block on disk I/O; ``SessionRunControl`` runs them in a worker thread.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Iterator, Optional, Union

_DEFAULT_LEASE_SECONDS = 900.0  # matches the inbound idempotency inflight lease
_BUSY_TIMEOUT_SECONDS = 5.0


class SqliteRunControlStore:
    """SQLite-backed shared run claim and pending slot.

    Args:
        path: SQLite file path. Created if missing; parent dirs created.
        lease_seconds: A claim not renewed for this long is treated as
            abandoned (its worker crashed) and can be re-claimed. Set it above
            the longest expected run.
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
            sqlite3.connect(
                str(self.path), timeout=_BUSY_TIMEOUT_SECONDS, isolation_level=None
            )
        ) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    @staticmethod
    def _holder(conn: sqlite3.Connection, user_id: str) -> Optional[str]:
        row = conn.execute(
            "SELECT run_id FROM run_claims WHERE user_id = ?", (user_id,)
        ).fetchone()
        return row[0] if row else None

    @staticmethod
    def _append(conn: sqlite3.Connection, user_id: str, text: str) -> bool:
        row = conn.execute(
            "SELECT text FROM run_pending WHERE user_id = ?", (user_id,)
        ).fetchone()
        conn.execute(
            "INSERT OR REPLACE INTO run_pending(user_id, text) VALUES (?, ?)",
            (user_id, f"{row[0]}\n{text}" if row else text),
        )
        return row is not None

    @staticmethod
    def _claim(conn: sqlite3.Connection, user_id: str, run_id: str) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO run_claims(user_id, run_id, ts) VALUES (?, ?, ?)",
            (user_id, run_id, time.time()),
        )

    def claim_or_enqueue(self, user_id: str, run_id: str, text: str) -> str:
        """Claim the run slot for ``run_id`` or append ``text`` to pending.

        Returns ``"run"`` when claimed (the caller runs ``text`` now), else
        ``"queued"`` or ``"merged"``.
        """
        with self._txn() as conn:
            conn.execute(
                "DELETE FROM run_claims WHERE user_id = ? AND ts < ?",
                (user_id, time.time() - self.lease_seconds),
            )
            holder = self._holder(conn, user_id)
            if holder is None or holder == run_id:
                self._claim(conn, user_id, run_id)
                return "run"
            return "merged" if self._append(conn, user_id, text) else "queued"

    def enqueue(self, user_id: str, text: str) -> bool:
        """Append ``text`` to pending; ``True`` if merged into existing text."""
        with self._txn() as conn:
            return self._append(conn, user_id, text)

    def release_or_handoff(self, user_id: str, run_id: str) -> Optional[str]:
        """Hand pending text to ``run_id`` (claim renewed) or release the claim.

        Returns ``None`` without touching state when another run holds the
        claim (this one's lease expired and was taken over).
        """
        with self._txn() as conn:
            holder = self._holder(conn, user_id)
            if holder is not None and holder != run_id:
                return None
            row = conn.execute(
                "SELECT text FROM run_pending WHERE user_id = ?", (user_id,)
            ).fetchone()
            if row is None:
                conn.execute("DELETE FROM run_claims WHERE user_id = ?", (user_id,))
                return None
            conn.execute("DELETE FROM run_pending WHERE user_id = ?", (user_id,))
            self._claim(conn, user_id, run_id)
            return row[0]

    def release_and_drop(self, user_id: str, run_id: str) -> None:
        """Release ``run_id``'s claim and discard pending (``/stop``), atomically.

        No-op when another run holds the claim, so its queue is left intact.
        """
        with self._txn() as conn:
            holder = self._holder(conn, user_id)
            if holder is not None and holder != run_id:
                return
            conn.execute("DELETE FROM run_pending WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM run_claims WHERE user_id = ?", (user_id,))
