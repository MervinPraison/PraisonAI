"""
Shared run-control store for gateway ``SessionRunControl``.

SQLite (stdlib) keeps one run claim and one merged pending follow-up per user,
shared by every worker that opens the same database file. Each transition is a
single ``BEGIN IMMEDIATE`` transaction, so a follow-up can never land in the
pending slot after its owner released the claim:

* :meth:`claim_or_enqueue` either claims the slot or appends to pending.
* :meth:`release_or_handoff` either hands pending to the holder (claim kept,
  text kept on the claim row) or releases the claim.
* :meth:`consume_handoff` marks the handed-off text as started, only for the
  current holder.

A claim left by a crashed worker is reclaimable after ``lease_seconds``; an
unconsumed handoff on it goes back to pending. Calls block on disk I/O;
``SessionRunControl`` runs them in a worker thread.

Experimental: opt-in from Python only (``SessionRunControl(store=...)``); no
bot, CLI or YAML path constructs it yet.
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
                "user_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, ts REAL NOT NULL, "
                "handoff TEXT)"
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
        # Only called when the slot is free or already ``run_id``'s, so an
        # existing row (and its handoff) belongs to ``run_id``; just renew it.
        conn.execute(
            "INSERT INTO run_claims(user_id, run_id, ts) VALUES (?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET ts = excluded.ts",
            (user_id, run_id, time.time()),
        )

    def _expire(self, conn: sqlite3.Connection, user_id: str) -> None:
        """Drop an abandoned claim, returning its unconsumed handoff to pending."""
        row = conn.execute(
            "SELECT handoff FROM run_claims WHERE user_id = ? AND ts < ?",
            (user_id, time.time() - self.lease_seconds),
        ).fetchone()
        if row is None:
            return
        if row[0] is not None:
            # The handoff predates anything queued since, so it goes first.
            pending = conn.execute(
                "SELECT text FROM run_pending WHERE user_id = ?", (user_id,)
            ).fetchone()
            conn.execute(
                "INSERT OR REPLACE INTO run_pending(user_id, text) VALUES (?, ?)",
                (user_id, f"{row[0]}\n{pending[0]}" if pending else row[0]),
            )
        conn.execute("DELETE FROM run_claims WHERE user_id = ?", (user_id,))

    def claim_or_enqueue(self, user_id: str, run_id: str, text: str) -> str:
        """Claim the run slot for ``run_id`` or append ``text`` to pending.

        Returns ``"run"`` when claimed (the caller runs ``text`` now), else
        ``"queued"`` or ``"merged"``. A holder re-claiming keeps its handoff.
        """
        with self._txn() as conn:
            self._expire(conn, user_id)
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

        The handed-off text stays on the claim row until
        :meth:`consume_handoff`, so it survives the worker dying before it
        starts the follow-up (the lease expiry returns it to pending).
        Returns ``None`` without touching state unless ``run_id`` holds the
        claim (e.g. this one's lease expired and was taken over).
        """
        with self._txn() as conn:
            claim = conn.execute(
                "SELECT run_id, handoff FROM run_claims WHERE user_id = ?", (user_id,)
            ).fetchone()
            if claim is None or claim[0] != run_id:
                return None
            row = conn.execute(
                "SELECT text FROM run_pending WHERE user_id = ?", (user_id,)
            ).fetchone()
            parts = [t for t in (claim[1], row[0] if row else None) if t is not None]
            if not parts:
                conn.execute("DELETE FROM run_claims WHERE user_id = ?", (user_id,))
                return None
            text = "\n".join(parts)
            conn.execute("DELETE FROM run_pending WHERE user_id = ?", (user_id,))
            conn.execute(
                "UPDATE run_claims SET handoff = ?, ts = ? WHERE user_id = ?",
                (text, time.time(), user_id),
            )
            return text

    def consume_handoff(self, user_id: str, run_id: str) -> bool:
        """Mark ``run_id``'s handoff as started; ``False`` if it lost the claim.

        On ``False`` the handoff was already returned to pending by whoever
        took over the expired claim, so the caller must not run it.
        """
        with self._txn() as conn:
            cur = conn.execute(
                "UPDATE run_claims SET handoff = NULL, ts = ? "
                "WHERE user_id = ? AND run_id = ?",
                (time.time(), user_id, run_id),
            )
            return cur.rowcount == 1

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
