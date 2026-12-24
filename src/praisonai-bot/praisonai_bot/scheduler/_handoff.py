"""Single-attempt deliveries shared by a schedule tick and its local gateway."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

from praisonaiagents.scheduler.models import DeliveryTarget

if TYPE_CHECKING:
    from praisonaiagents.gateway.protocols import HandoffRow


logger = logging.getLogger(__name__)

# A gateway started much later must not send old news.
_PENDING_TTL = 24 * 3600
# A running gateway that has not announced its channels by now does not read this queue.
_STARTUP_GRACE = 60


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
                    payload TEXT, owner TEXT, status TEXT NOT NULL DEFAULT 'pending', created_at REAL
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
    def _bound(*names: str) -> str:
        # Keep these keys distinct from unbound platform names in the same index.
        return json.dumps(names)

    @classmethod
    def _route(cls, target: DeliveryTarget) -> str:
        channel = target.channel.lower()
        account = getattr(target, "account", None)
        if account and "/" not in channel:
            return cls._bound(channel, account.strip().lower())
        return channel

    def _routes(self) -> Optional[dict]:
        """An offline gateway has no routes. During startup they may still be unknown."""
        from ..gateway.port_utils import state_lock

        lock = state_lock(self._home).get_lock_info() if self._home.is_dir() else None
        if not lock or not lock["is_running"]:
            return {}
        routes = self._last_routes(self._identity(lock))
        if routes is None and time.time() - lock["timestamp"] > _STARTUP_GRACE:
            return {}
        return routes

    def _last_routes(self, identity: Optional[str] = None) -> Optional[dict]:
        """Routes announced by one gateway, or by the last one that ran."""
        if not self.path.is_file():
            return None
        with self._db() as db:
            row = db.execute("SELECT routes FROM gateway WHERE ? IS NULL OR identity=?", (identity, identity)).fetchone()
        return json.loads(row[0]) if row else None

    def _check_destination(self, target: DeliveryTarget) -> None:
        """Reject a destination that no gateway could serve, instead of queuing it."""
        from ..bots._registry import list_platforms

        routes = self._last_routes()
        route = self._route(target)
        if route in (routes or {}):
            return
        platform, _, account = target.channel.lower().partition("/")
        account = getattr(target, "account", None) or account
        if platform not in list_platforms():
            raise ValueError(
                f"Unknown channel {target.channel!r}: it is not a supported platform and no gateway has "
                "announced a channel with that name. Check the spelling, or start the gateway that has it"
            )
        if account and routes is not None:
            raise ValueError(
                f"Account {account!r} on {platform!r} is not configured. "
                "Check the name, or run the gateway that has this account"
            )
        if not account and any(key.startswith(self._bound(platform, "")[:-2]) for key in routes or ()):
            raise ValueError(f"{platform!r} has several accounts. Use '{platform}/<account>' to choose one")

    def enqueue(self, target: DeliveryTarget, text: str, *, idempotency_key: str,
                media: Optional[Sequence[str]] = None, authored_by: str = "agent") -> str:
        self._insert(target, text, idempotency_key, authored_by, self._routes(), media)
        return idempotency_key

    def _offer(self, target, text, key, authored_by, *, standalone=False) -> Optional[str]:
        """Queue one result and return its status. None leaves it to the direct sender."""
        routes = self._routes()
        if routes is not None and self._route(target) not in routes:
            if standalone:
                # A previous attempt may already have handed off this occurrence.
                return self.status(key)
            self._check_destination(target)
        return "pending" if self._insert(target, text, key, authored_by, routes) else self.status(key)

    def _insert(self, target, text, key, authored_by, routes, media=None) -> bool:
        # Bound rows match only the named channel, even after alias changes.
        route = self._route(target)
        name = (routes or {}).get(route)
        if name:
            route = self._bound(name)
        payload = json.dumps(dict(target=target.to_dict(), text=text, media=list(media or ()),
                                  authored_by=authored_by))
        with self._db() as db:
            return db.execute("""
                INSERT INTO deliveries(key, channel, payload, created_at) VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO NOTHING
            """, (key, route, payload, time.time())).rowcount == 1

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
        cutoff = time.time() - _PENDING_TTL
        with self._db() as db:
            # The gateway polls every two seconds. Take the write lock only for work.
            if not db.execute(f"""
                SELECT 1 FROM deliveries WHERE status='pending'
                AND (created_at < ? OR channel COLLATE BINARY IN ({slots})) LIMIT 1
            """, (cutoff, *channels)).fetchone():
                return None
            db.execute("BEGIN IMMEDIATE")
            expired = db.execute("UPDATE deliveries SET status='expired', payload=NULL "
                                 "WHERE status='pending' AND created_at < ?", (cutoff,)).rowcount
            if expired:
                logger.warning("Dropped %d scheduled result(s) that waited over %d hours for a gateway",
                               expired, _PENDING_TTL // 3600)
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
