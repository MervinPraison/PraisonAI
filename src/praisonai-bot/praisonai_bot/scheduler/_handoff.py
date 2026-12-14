"""Single-attempt deliveries shared by a schedule tick and its local gateway."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

from praisonaiagents.scheduler.models import DeliveryTarget

if TYPE_CHECKING:
    from praisonaiagents.gateway.protocols import HandoffRow


class SQLiteHandoff:
    def __init__(self, home: Path):
        self.path = home / "state" / "delivery_handoff.sqlite"

    @contextmanager
    def _db(self):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS deliveries (
                    key TEXT PRIMARY KEY, channel TEXT COLLATE NOCASE NOT NULL,
                    payload TEXT, owner TEXT, status TEXT NOT NULL DEFAULT 'pending'
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS waiting ON deliveries(channel) WHERE status='pending'")
            yield db

    def enqueue(self, target: DeliveryTarget, text: str, *, idempotency_key: str,
                media: Optional[Sequence[str]] = None, authored_by: str = "agent") -> str:
        payload = json.dumps(dict(target=target.to_dict(), text=text, media=media or [],
                                  authored_by=authored_by))
        with self._db() as db:
            db.execute("""
                INSERT INTO deliveries(key, channel, payload) VALUES (?, ?, ?)
                ON CONFLICT(key) DO NOTHING
            """, (idempotency_key, target.channel, payload))
        return idempotency_key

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
                SELECT key, payload FROM deliveries
                WHERE status='pending' AND channel IN ({slots}) ORDER BY rowid LIMIT 1
            """, channels).fetchone()
            if row is None:
                return None
            key, payload = row
            # Commit before network I/O. If this owner dies, the outcome stays
            # unknown and no other process can claim or replay the payload.
            db.execute("UPDATE deliveries SET status='unknown', owner=?, payload=NULL WHERE key=?",
                       (owner, key))
        data = json.loads(payload)
        return dict(key=key, target=DeliveryTarget.from_dict(data["target"]), text=data["text"],
                    media=data["media"], authored_by=data["authored_by"])

    def settle(self, key: str, outcome: str, *, owner: str) -> None:
        with self._db() as db:
            db.execute("UPDATE deliveries SET status=?, owner=NULL WHERE key=? AND owner=?",
                       (outcome, key, owner))
