"""Local SQLite handoff from a scheduler process to the resident gateway.

The gateway already owns an exclusive lock on its state directory. Only
the gateway holding that lock may abandon a previous gateway's claims.
A claim is committed before dispatch. Only a known unattempted claim can
return to pending.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import time

from praisonaiagents.scheduler.models import DeliveryTarget
from praisonaiagents.utils.atomic_io import atomic_write_json


@dataclass(frozen=True)
class ScheduledDelivery:
    key: str
    target: DeliveryTarget
    text: str
    authored_by: str


class ScheduledDeliveryHandoff:
    def __init__(self, state_dir: Path):
        self.path = state_dir / "scheduled-delivery" / "handoff.sqlite"
        self._channels_path = self.path.with_suffix(".channels.json")

    @staticmethod
    def _gateway_identity(lock_info: dict) -> list:
        return [lock_info.get(key) for key in ("pid", "create_time", "timestamp")]

    def publish_channels(self, lock_info: dict, channels: tuple[str, ...]) -> None:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        atomic_write_json(str(self._channels_path), {
            "gateway": self._gateway_identity(lock_info),
            "channels": list(channels),
        })

    def gateway_owns(self, lock_info: dict | None, channel: str) -> bool:
        if not lock_info or not lock_info.get("is_running"):
            return False
        try:
            snapshot = json.loads(self._channels_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(snapshot, dict) or snapshot.get("gateway") != self._gateway_identity(lock_info):
            return False
        channels = snapshot.get("channels")
        return isinstance(channels, list) and channel.lower() in channels

    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            # A reader can see the file before the first writer creates the table.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS handoff (
                    key TEXT PRIMARY KEY,
                    channel TEXT NOT NULL,
                    target TEXT,
                    text TEXT,
                    authored_by TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS handoff_pending ON handoff(channel)
                WHERE status = 'pending'
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS standalone_claim (
                    key TEXT PRIMARY KEY, expires_at REAL NOT NULL
                )
            """)
            yield conn

    def enqueue(self, key: str, target: DeliveryTarget, text: str, authored_by: str) -> str:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self._db() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("""
                INSERT INTO handoff (key, channel, target, text, authored_by)
                VALUES (?, ?, ?, ?, ?) ON CONFLICT(key) DO NOTHING
            """, (key, target.channel.lower(), json.dumps(target.to_dict()), text, authored_by))
            return conn.execute("SELECT status FROM handoff WHERE key = ?", (key,)).fetchone()[0]

    def status(self, key: str) -> str | None:
        return self.statuses((key,)).get(key)

    def statuses(self, keys: tuple[str, ...]) -> dict[str, str]:
        if not keys or not self.path.is_file():
            return {}
        placeholders = ", ".join("?" for _ in keys)
        with self._db() as conn:
            return dict(conn.execute(
                f"""
                    SELECT h.key, CASE WHEN c.expires_at <= ? THEN 'unknown' ELSE h.status END
                    FROM handoff h LEFT JOIN standalone_claim c ON c.key = h.key
                    WHERE h.key IN ({placeholders})
                """, (time.time(), *keys),
            ))

    def recover_claims(self) -> int:
        now = time.time()
        with self._db() as conn:
            changed = conn.execute("""
                UPDATE handoff SET status = 'unknown', target = NULL, text = NULL
                WHERE status = 'claimed' AND key NOT IN (
                    SELECT key FROM standalone_claim WHERE expires_at > ?
                )
            """, (now,)).rowcount
            conn.execute("DELETE FROM standalone_claim WHERE expires_at <= ?", (now,))
            return changed

    def claim_next(self, channels: tuple[str, ...]) -> ScheduledDelivery | None:
        if not channels:
            return None
        placeholders = ", ".join("?" for _ in channels)
        with self._db() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(f"""
                SELECT key, target, text, authored_by FROM handoff
                WHERE status = 'pending' AND channel IN ({placeholders})
                ORDER BY rowid LIMIT 1
            """, channels).fetchone()
            return self._claim(conn, row)

    def claim_standalone(self, key: str) -> ScheduledDelivery | None:
        with self._db() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("""
                SELECT key, target, text, authored_by FROM handoff
                WHERE status = 'pending' AND key = ?
            """, (key,)).fetchone()
            delivery = self._claim(conn, row)
            if delivery is not None:
                conn.execute(
                    "INSERT INTO standalone_claim (key, expires_at) VALUES (?, ?)",
                    (key, time.time() + 60),
                )
            return delivery

    @staticmethod
    def _claim(conn, row) -> ScheduledDelivery | None:
        if row is None:
            return None
        key, target, text, authored_by = row
        delivery = ScheduledDelivery(
            key, DeliveryTarget.from_dict(json.loads(target)), text, authored_by,
        )
        conn.execute("UPDATE handoff SET status = 'claimed' WHERE key = ?", (key,))
        return delivery

    def release_unattempted_claim(self, key: str) -> None:
        with self._db() as conn:
            conn.execute(
                "UPDATE handoff SET status = 'pending' WHERE key = ? AND status = 'claimed'",
                (key,),
            )
            conn.execute("DELETE FROM standalone_claim WHERE key = ?", (key,))

    def settle(self, key: str, status: str) -> None:
        with self._db() as conn:
            conn.execute("""
                UPDATE handoff SET status = ?, target = NULL, text = NULL
                WHERE key = ? AND status = 'claimed'
            """, (status, key))
            conn.execute("DELETE FROM standalone_claim WHERE key = ?", (key,))
