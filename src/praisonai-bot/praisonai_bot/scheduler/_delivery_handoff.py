"""Local SQLite handoff from a scheduler process to the resident gateway.

The gateway already owns an exclusive lock on its state directory. Only
the gateway holding that lock may abandon a previous gateway's claims.
A claim is committed before dispatch. Only an unstarted send can be released.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sqlite3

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
        self.state_dir = state_dir
        self.path = state_dir / "scheduled-delivery" / "handoff.sqlite"
        self._channels_path = self.path.with_suffix(".channels.json")

    @staticmethod
    def _gateway_identity(lock_info: dict) -> list:
        return [lock_info.get(key) for key in ("pid", "create_time", "timestamp")]

    def publish_channels(self, lock_info: dict, channels: tuple[str, ...] | dict[str, str]) -> None:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        atomic_write_json(str(self._channels_path), {
            "gateway": self._gateway_identity(lock_info),
            "channels": channels,
        })

    def _gateway_routes(self, lock_info: dict | None) -> dict[str, str]:
        if not lock_info or not lock_info.get("is_running"):
            return {}
        try:
            snapshot = json.loads(self._channels_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(snapshot, dict) or snapshot.get("gateway") != self._gateway_identity(lock_info):
            return {}
        channels = snapshot.get("channels")
        if isinstance(channels, list):
            return {key: key for key in channels if isinstance(key, str)}
        return channels if isinstance(channels, dict) else {}

    def gateway_owns(self, lock_info: dict | None, channel: str) -> bool:
        routes = self._gateway_routes(lock_info)
        return channel in routes or channel.lower() in routes

    @staticmethod
    def _bound_route(route: str, account: str) -> str:
        # Reuse the indexed queue partition. A reload must not move an
        # accepted platform alias to a different configured account.
        return json.dumps([route, account])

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
            yield conn

    def route_result(
        self, key: str, target: DeliveryTarget, text: str, authored_by: str,
        *, standalone: bool, fresh: bool,
    ) -> str | None:
        """Return the handoff status, or None to use the standalone sender."""
        from ..gateway.port_utils import state_lock

        lock = state_lock(self.state_dir).get_lock_info() if self.state_dir.is_dir() else None
        routes = self._gateway_routes(lock)
        route = target.channel if target.channel in routes else target.channel.lower()
        account = routes.get(route)
        if isinstance(account, str) and account:
            target = replace(target, channel=route)
            route = self._bound_route(route, account)
        elif standalone:
            # A fresh standalone send may proceed without SQLite. Recoverable
            # one-shots still need to reserve their key before dispatch.
            try:
                return self.status(key)
            except (sqlite3.Error, OSError):
                if not fresh:
                    raise
                return None
        return self._enqueue(key, target, text, authored_by, route)

    def enqueue(self, key: str, target: DeliveryTarget, text: str, authored_by: str) -> str:
        return self._enqueue(key, target, text, authored_by, target.channel.lower())

    def _enqueue(self, key: str, target: DeliveryTarget, text: str, authored_by: str, route: str) -> str:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self._db() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("""
                INSERT INTO handoff (key, channel, target, text, authored_by)
                VALUES (?, ?, ?, ?, ?) ON CONFLICT(key) DO NOTHING
            """, (key, route, json.dumps(target.to_dict()), text, authored_by))
            return conn.execute("SELECT status FROM handoff WHERE key = ?", (key,)).fetchone()[0]

    def status(self, key: str) -> str | None:
        return self.statuses((key,)).get(key)

    def statuses(self, keys: tuple[str, ...]) -> dict[str, str]:
        if not keys or not self.path.is_file():
            return {}
        placeholders = ", ".join("?" for _ in keys)
        with self._db() as conn:
            return dict(conn.execute(
                f"SELECT key, status FROM handoff WHERE key IN ({placeholders})", keys,
            ))

    def _reserve_direct(self, key: str, channel: str, authored_by: str) -> bool:
        """Reserve before sending. A crash leaves an uncertain, non-retryable receipt.

        Direct sends can outlive a gateway restart, so they never participate
        in recovery of the gateway worker's claimed rows.
        """
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self._db() as conn:
            return conn.execute("""
                INSERT INTO handoff (key, channel, authored_by, status)
                VALUES (?, ?, ?, 'unknown') ON CONFLICT(key) DO NOTHING
            """, (key, channel.lower(), authored_by)).rowcount == 1

    def _defer_direct(self, key: str, target: DeliveryTarget, text: str) -> None:
        """Keep the original payload when cancellation wins before dispatch."""
        with self._db() as conn:
            conn.execute("""
                UPDATE handoff SET status = 'pending', target = ?, text = ?
                WHERE key = ? AND status = 'unknown'
            """, (json.dumps(target.to_dict()), text, key))

    def _settle_direct(self, key: str, status: str) -> None:
        with self._db() as conn:
            conn.execute("UPDATE handoff SET status = ? WHERE key = ? AND status = 'unknown'", (status, key))

    def recover_claims(self) -> int:
        with self._db() as conn:
            return conn.execute("""
                UPDATE handoff SET status = 'unknown', target = NULL, text = NULL
                WHERE status = 'claimed'
            """).rowcount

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
            if row is None:
                return None
            key, target, text, authored_by = row
            delivery = ScheduledDelivery(
                key, DeliveryTarget.from_dict(json.loads(target)), text, authored_by,
            )
            conn.execute("UPDATE handoff SET status = 'claimed' WHERE key = ?", (key,))
        return delivery

    def settle(self, key: str, status: str) -> None:
        with self._db() as conn:
            if status == "pending":
                conn.execute("""
                    UPDATE handoff SET status = 'pending'
                    WHERE key = ? AND status = 'claimed' AND target IS NOT NULL
                """, (key,))
                return
            conn.execute("""
                UPDATE handoff SET status = ?, target = NULL, text = NULL
                WHERE key = ? AND status = 'claimed'
            """, (status, key))
