"""Session-specific batch claims on the bot outbox. Never replay ambiguous sends."""

from __future__ import annotations

import json
import os
import sqlite3
import stat as filemode
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path

from praisonai_bot.bots._outbox import OutboundQueue


class SessionOutbox(OutboundQueue):
    """One private file per destination. Route fingerprints isolate source policy."""

    def __init__(self, directory: Path, destination: str, route: str):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.is_symlink() or (
            os.name == "posix"
            and (
                directory.stat().st_uid != os.getuid()
                or directory.stat().st_mode & 0o077
            )
        ):
            raise ValueError("Use an owner-only bridge directory (0700)")
        path = directory / (destination + ".sqlite")
        self._ensure_private(path)
        self._dispatch_path = directory / (destination + ".dispatch")
        self.route = route
        # Do not recover another worker's claims. Receipt lookup owns recovery.
        super().__init__(path, read_only=True, ttl_seconds=7 * 86400)
        with self.transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS batches (id TEXT PRIMARY KEY, "
                "route TEXT, started REAL, state TEXT, turn TEXT)"
            )

            db.execute(
                "CREATE TABLE IF NOT EXISTS replies (route TEXT, message TEXT, "
                "started REAL, receipt TEXT, PRIMARY KEY(route,message))"
            )
            self._evict_expired_locked(db)

    @staticmethod
    def _ensure_private(path):
        if path.is_symlink():
            raise ValueError("Refusing symlinked bridge storage")
        fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            stat = os.fstat(fd)
            if (
                not filemode.S_ISREG(stat.st_mode)
                or stat.st_nlink != 1
                or (
                    os.name == "posix"
                    and (stat.st_uid != os.getuid() or stat.st_mode & 0o077)
                )
            ):
                raise ValueError("Use a private bridge database")
        finally:
            os.close(fd)

    def try_dispatch_lock(self):
        """A crash releases this separate writer lock without blocking intake."""
        self._ensure_private(self._dispatch_path)
        db = sqlite3.connect(self._dispatch_path, timeout=0, check_same_thread=False)
        try:
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            db.close()
            if "locked" in str(exc):
                return None
            raise
        return db

    def _evict_expired_locked(self, conn):
        # Remove abandoned bodies as well as terminal receipts. Never release
        # an ambiguous batch automatically, even when its text expires.
        cutoff = time.time() - self.ttl_seconds
        conn.execute("DELETE FROM replies WHERE started<?", (cutoff,))
        conn.execute(
            "UPDATE outbound_queue SET payload='{}' WHERE ts<? AND "
            "status='uncertain' AND payload!='{}'",
            (cutoff,),
        )
        conn.execute(
            "DELETE FROM outbound_queue WHERE ts<? AND status IN ('failed','pending')",
            (cutoff,),
        )
        return super()._evict_expired_locked(conn)

    @contextmanager
    def transaction(self):
        with closing(self._connect()) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            yield db

    def status(self):
        with closing(self._connect()) as db:
            return dict(
                db.execute(
                    "SELECT status, count(*) FROM outbound_queue "
                    "WHERE target=? GROUP BY status",
                    (self.route,),
                )
            )

    def current(self, *, previous_route=False):
        comparison = "!=" if previous_route else "="
        with closing(self._connect()) as db:
            db.row_factory = sqlite3.Row
            return db.execute(
                f"SELECT id, state, turn FROM batches WHERE route{comparison}? "
                "AND state IN ('uncertain','submitted')",
                (self.route,),
            ).fetchone()

    def take(self, size: int, limit: int):
        with self.transaction() as db:
            self._evict_expired_locked(db)
            now = time.time()
            db.execute(
                "DELETE FROM batches WHERE started < ? AND state IN ('sent','failed')",
                (now - 7 * 86400,),
            )
            if db.execute(
                "SELECT 1 FROM batches WHERE state IN ('uncertain','submitted')"
            ).fetchone():
                return None
            if (
                db.execute(
                    "SELECT count(*) FROM batches WHERE started>?", (now - 86400,)
                ).fetchone()[0]
                >= limit
            ):
                return None
            rows = db.execute(
                "SELECT id,payload FROM outbound_queue WHERE target=? "
                "AND status='pending' AND (last_attempt IS NULL OR last_attempt + 10*attempts <= ?) "
                "ORDER BY id LIMIT ?",
                (self.route, now, size),
            ).fetchall()
            if not rows:
                return None
            batch = uuid.uuid4().hex
            db.execute(
                "INSERT INTO batches VALUES (?,?,?,'uncertain',NULL)",
                (batch, self.route, now),
            )
            db.executemany(
                "UPDATE outbound_queue SET status='uncertain', lane_key=? WHERE id=?",
                [(batch, row["id"]) for row in rows],
            )
            return batch, [json.loads(row["payload"]) for row in rows]

    def release_unsubmitted(self, batch: str):
        """Undo a claim when access changed before the first transport call."""
        with self.transaction() as db:
            if db.execute(
                "DELETE FROM batches WHERE id=? AND route=? AND state='uncertain'",
                (batch, self.route),
            ).rowcount:
                db.execute(
                    "UPDATE outbound_queue SET status='pending',lane_key=target "
                    "WHERE lane_key=? AND target=? AND status='uncertain'",
                    (batch, self.route),
                )

    def reject(self, batch: str) -> bool:
        """Retry only confirmed refusals. A bad batch must not starve later updates."""
        with self.transaction() as db:
            updated = db.execute(
                "UPDATE batches SET state='failed' WHERE id=? AND route=? "
                "AND state='uncertain'",
                (batch, self.route),
            )
            if not updated.rowcount:
                return False
            db.execute(
                "UPDATE outbound_queue SET attempts=attempts+1,last_attempt=?,lane_key=target,"
                "status=CASE WHEN attempts>=2 THEN 'failed' ELSE 'pending' END,"
                "payload=CASE WHEN attempts>=2 THEN '{}' ELSE payload END "
                "WHERE lane_key=? AND target=? AND status='uncertain'",
                (time.time(), batch, self.route),
            )
            return True

    def reply_target(self, message: str, *, reserve=False) -> str:
        with self.transaction() as db:
            row = db.execute(
                "SELECT metadata FROM outbound_queue WHERE target=? "
                "AND idempotency_key=? AND status='sent'",
                (self.route, message),
            ).fetchone()
            if not row:
                raise ValueError("No delivered message on this route")
            parent = json.loads(row["metadata"])["parent"]
            if (
                reserve
                and not db.execute(
                    "INSERT OR IGNORE INTO replies VALUES(?,?,?,NULL)",
                    (self.route, message, time.time()),
                ).rowcount
            ):
                raise ValueError("Reply already attempted. Check the original thread.")
            return parent

    def release_reply(self, message: str):
        with self.transaction() as db:
            db.execute(
                "DELETE FROM replies WHERE route=? AND message=? AND receipt IS NULL",
                (self.route, message),
            )

    def replied(self, message: str, receipt: str):
        with self.transaction() as db:
            db.execute(
                "UPDATE replies SET receipt=? WHERE route=? AND message=?",
                (receipt, self.route, message),
            )

    def dismiss(self, batch: str, turn: str | None, *, previous_route=False) -> bool:
        route = self.route
        if previous_route:
            with closing(self._connect()) as db:
                row = db.execute(
                    "SELECT route FROM batches WHERE id=? AND route!=?",
                    (batch, self.route),
                ).fetchone()
                if not row:
                    return False
                route = row[0]
        # Require the operator to name a known remote turn. A stale operation
        # must not dismiss a batch that advanced while the prompt was open.
        return self.transition(
            batch,
            "failed",
            turn or "operator-dismissed",
            expected="submitted" if turn else "uncertain",
            route=route,
        )

    def transition(
        self,
        batch: str,
        state: str,
        turn: str,
        *,
        expected: str | None = None,
        route: str | None = None,
    ) -> bool:
        route = route or self.route
        if not isinstance(turn, str) or not turn.strip():
            raise ValueError("Missing delivery receipt")
        with self.transaction() as db:
            saved = db.execute(
                "UPDATE batches SET state=?,turn=? WHERE id=? AND route=? AND "
                "(? IS NULL OR state=?) AND "
                "(state='uncertain' OR (state='submitted' AND turn=? AND ?!='submitted'))",
                (state, turn, batch, route, expected, expected, turn, state),
            )
            if not saved.rowcount:
                return False
            # Remove message bodies as soon as the session takes responsibility.
            db.execute(
                "UPDATE outbound_queue SET status=?,payload='{}',sent_at=? "
                "WHERE lane_key=? AND target=?",
                (state, time.time(), batch, route),
            )
            return True
