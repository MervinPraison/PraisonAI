"""Single-attempt deliveries shared by a schedule tick and its local gateway."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

from praisonaiagents.scheduler.models import DeliveryTarget

if TYPE_CHECKING:
    from praisonaiagents.gateway.protocols import HandoffRow


class SQLiteHandoff:
    def __init__(self, home: Path):
        self._home = home
        self.path = home / "state" / "delivery_handoff.sqlite"

    @contextmanager
    def _db(self, *, timeout: float = 5.0):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # SQLite inherits the database mode for its WAL and shared memory.
        if not self.path.exists():
            self.path.touch(mode=0o600)
        if os.name == "posix":
            for suffix in ("", "-wal", "-shm"):
                path = Path(str(self.path) + suffix)
                try:
                    if path.stat().st_mode & 0o077:
                        path.chmod(0o600)
                except FileNotFoundError:
                    if not suffix:
                        raise
        with closing(sqlite3.connect(self.path, timeout=timeout)) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS deliveries (
                    key TEXT PRIMARY KEY, channel TEXT COLLATE NOCASE NOT NULL,
                    payload TEXT, owner TEXT, status TEXT NOT NULL DEFAULT 'pending'
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS waiting_by_route ON deliveries(channel COLLATE BINARY) "
                       "WHERE status='pending'")
            db.execute("CREATE TABLE IF NOT EXISTS gateway (id INTEGER PRIMARY KEY, identity TEXT, routes TEXT)")
            yield db

    @staticmethod
    def _identity(lock: dict) -> str:
        return json.dumps([lock.get(k) for k in ("pid", "create_time", "timestamp")])

    def publish_routes(self, lock: dict, routes: dict) -> None:
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO gateway VALUES (1, ?, ?)",
                       (self._identity(lock), json.dumps(routes)))

    @staticmethod
    def _bound(account: str) -> str:
        # Keep these keys distinct from unbound platform names in the same index.
        return json.dumps([account])

    def _routes(self) -> Optional[dict]:
        """An offline gateway has no routes. During startup they may still be unknown."""
        from ..gateway.port_utils import state_lock

        lock = state_lock(self._home).get_lock_info() if self._home.is_dir() else None
        if not lock or not lock["is_running"]:
            return {}
        if not self.path.is_file():
            return None
        with self._db() as db:
            row = db.execute("SELECT routes FROM gateway WHERE identity=?", (self._identity(lock),)).fetchone()
        return json.loads(row[0]) if row else None

    def enqueue(self, target: DeliveryTarget, text: str, *, idempotency_key: str,
                media: Optional[Sequence[str]] = None, authored_by: str = "agent") -> str:
        self._offer(target, text, idempotency_key, authored_by, media=media)
        return idempotency_key

    def _offer(self, target, text, key, authored_by, *, standalone=False, media=None) -> bool:
        routes = self._routes()
        account = (routes or {}).get(target.channel.lower())
        if standalone and routes is not None and not account:
            # A previous attempt may already have handed off this occurrence.
            return self.status(key) is not None
        # Bound rows match only the named account, even after alias changes.
        route = self._bound(account) if account else target.channel.lower()
        payload = json.dumps(dict(target=target.to_dict(), text=text, media=list(media or ()),
                                  authored_by=authored_by))
        with self._db() as db:
            db.execute("""
                INSERT INTO deliveries(key, channel, payload) VALUES (?, ?, ?)
                ON CONFLICT(key) DO NOTHING
            """, (key, route, payload))
        return True

    def _reserve_direct(self, key: str, channel: str, owner: str) -> bool:
        """Claim the same key as queued delivery before calling a direct sender."""
        with self._db() as db:
            return db.execute("""
                INSERT INTO deliveries(key, channel, owner, status) VALUES (?, ?, ?, 'unknown')
                ON CONFLICT(key) DO NOTHING
            """, (key, channel, owner)).rowcount == 1

    def status(self, key: str) -> Optional[str]:
        if not self.path.is_file():
            return None
        with self._db() as db:
            row = db.execute("SELECT status FROM deliveries WHERE key=?", (key,)).fetchone()
            return row[0] if row else None

    def claim_next(self, *, owner: str, channels: Sequence[str]) -> Optional[HandoffRow]:
        if not channels or not self.path.is_file():
            return None
        slots = ",".join("?" for _ in channels)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(f"""
                SELECT key, channel, payload FROM deliveries
                WHERE status='pending' AND channel COLLATE BINARY IN ({slots}) ORDER BY rowid LIMIT 1
            """, channels).fetchone()
            if row is None:
                return None
            key, route, payload = row
            # Commit before network I/O. If this owner dies, the outcome stays
            # unknown and no other process can claim or replay the payload.
            db.execute("UPDATE deliveries SET status='unknown', owner=? WHERE key=?",
                       (owner, key))
        data = json.loads(payload)
        return dict(key=key, route=route, target=DeliveryTarget.from_dict(data["target"]), text=data["text"],
                    media=data["media"], authored_by=data["authored_by"])

    def settle(self, key: str, outcome: str, *, owner: str) -> None:
        # The gateway budgets release retries against its shutdown deadline.
        with self._db(timeout=0 if outcome == "pending" else 5.0) as db:
            # Only the claiming worker can release an unstarted send.
            db.execute("""
                UPDATE deliveries SET status=?, owner=NULL,
                    payload=CASE WHEN ?='pending' THEN payload END
                WHERE key=? AND owner=?
            """, (outcome, outcome, key, owner))
