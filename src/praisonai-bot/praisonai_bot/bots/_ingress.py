"""
Inbound Message Journal for PraisonAI bot adapters.

Provides durable inbound message processing with deduplication, persistent
ingress journal, and idempotent replay to prevent duplicate agent runs and
silent message loss during crashes or webhook redeliveries.

Design constraints (per PraisonAI principles):
  - Wrapper-only — heavy implementation stays out of core SDK
  - Lazy: sqlite3 is stdlib so no extra dependency  
  - Optional: BotSessionManager works exactly as before unless journal is provided
  - Bounded: TTL + max_size prevent unbounded disk growth
  - Thread-safe: per-instance threading.Lock guards SQLite writes
  - Atomic: claim/complete mechanism ensures at-least-once with effective exactly-once

Storage schema::

    ingress_journal(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts REAL,
        platform TEXT, 
        account TEXT,
        channel_id TEXT, 
        message_id TEXT,
        payload TEXT,
        status TEXT,  -- 'pending', 'claimed', 'completed', 'quarantined'
        claimed_at REAL,
        completed_at REAL,
        attempts INTEGER DEFAULT 0,
        owner TEXT,  -- process that works on a claimed entry
        UNIQUE(platform, account, channel_id, message_id)
    )

Poison-message quarantine: an inbound entry that repeatedly fails to
complete (e.g. it crashes the process during handling) is re-claimed on
each boot. To avoid an infinite boot->replay->crash loop, ``replay()``
caps ``attempts`` at ``max_attempts``; once exhausted the entry is routed
to an optional ``InboundDLQ`` and marked ``quarantined`` instead of being
reset to ``pending``. This mirrors the outbound ``OutboundQueue``
``permanent_failure`` semantics.

Public API:
  - InboundJournal(path, *, max_size=50_000, ttl_seconds=30*86400,
                   claim_timeout=300, max_attempts=5, dlq=None)
  - receive(platform, account, channel_id, message_id, payload) -> Optional[str]
  - claim(key) -> ClaimContext  
  - complete(key)
  - replay() -> int
  - lost() -> list of entries whose process ended during the turn
"""

from __future__ import annotations

import json
import logging
import os
import socket
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

from praisonaiagents.gateway import AttemptAndAgeDeadLetterPolicy

logger = logging.getLogger(__name__)

# 30 days default — long enough for ops to investigate, short enough not to blow up disk
_DEFAULT_TTL_SECONDS = 30 * 86400
_DEFAULT_MAX_SIZE = 50_000
_DEFAULT_CLAIM_TIMEOUT = 300  # 5 minutes
# Cap on inbound claim attempts before an entry is quarantined. Mirrors the
# outbound queue's max_attempts so a poison message cannot loop the gateway.
_DEFAULT_MAX_ATTEMPTS = 5
# Issue #3519: an attempt-exhausted entry must also be at least this old before
# it is quarantined/dead-lettered, so a transient outage that burns attempts
# quickly does not permanently drop a deliverable inbound message. 6h ≫ any
# realistic channel incident yet well under the 30-day retention TTL.
_DEFAULT_DEAD_LETTER_MIN_AGE_SECONDS = 6 * 3600
# Tells this process from an earlier one that had the same process id.
_PROCESS = uuid.uuid4().hex


if TYPE_CHECKING:
    from praisonaiagents.gateway.protocols import ToolPolicy


@dataclass(frozen=True)
class _AdmittedTurn:
    """Tool policy data persisted with an inbound journal or dead-letter row."""

    agent: str = ""
    tool_policy: Optional[ToolPolicy] = None

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe form for durable storage."""
        policy = self.tool_policy
        return {
            "agent": self.agent,
            "tool_policy": None if policy is None else {
                "allow_tools": None if policy.allow_tools is None else sorted(policy.allow_tools),
                "deny_tools": sorted(policy.deny_tools),
                "deny_substrings": list(policy.deny_substrings),
            },
        }

    @classmethod
    def from_dict(cls, data: Any) -> Optional["_AdmittedTurn"]:
        """Rebuild a grant; ``None`` when absent or malformed (legacy entry)."""
        if not isinstance(data, dict):
            return None
        raw = data.get("tool_policy")
        if raw is not None and not isinstance(raw, dict):
            return None
        policy = None
        if raw is not None:
            from praisonaiagents.gateway.protocols import ToolPolicy

            def _names(value: Any) -> Optional[List[str]]:
                if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                    return None
                return value

            allow = raw.get("allow_tools")
            fields = {k: _names([] if raw.get(k) is None else raw[k])
                      for k in ("deny_tools", "deny_substrings")}
            allow_names = None if allow is None else _names(allow)
            if None in fields.values() or (allow is not None and allow_names is None):
                return None
            policy = ToolPolicy(
                allow_tools=None if allow_names is None else set(allow_names),
                deny_tools=set(fields["deny_tools"]),
                deny_substrings=list(fields["deny_substrings"]),
            )
        return cls(agent=str(data.get("agent") or ""), tool_policy=policy)


@dataclass(frozen=True)
class JournalEntry:
    """A journaled inbound message."""
    
    id: int
    ts: float
    platform: str
    account: str  
    channel_id: str
    message_id: str
    payload: str
    status: str
    claimed_at: Optional[float]
    completed_at: Optional[float]  
    attempts: int
    owner: Optional[str] = None


class ClaimContext:
    """Context manager for claiming/releasing journal entries."""
    
    def __init__(self, journal: "InboundJournal", key: str):
        self._journal = journal
        self._key = key
        
    def __enter__(self):
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        # No longer needed - release is handled by the outer context managers
        pass
        
    async def __aenter__(self):
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        # No longer needed - release is handled by the outer context managers
        pass


class InboundJournal:
    """SQLite-backed inbound message journal for durable bot processing.
    
    Args:
        path: SQLite file path. Created if missing; parent dirs created.
        max_size: Maximum entries kept; oldest completed entries evicted when exceeded.
        ttl_seconds: Completed entries older than this are evicted.
        claim_timeout: Claimed entries older than this are considered stale for replay.
        max_attempts: Maximum claim attempts before an entry is quarantined
            instead of replayed. Prevents a poison message from looping the
            gateway forever. Mirrors the outbound queue's ``max_attempts``.
        dlq: Optional ``InboundDLQ`` (or any object with a compatible
            ``enqueue(...)``). Quarantined entries are routed here so an
            operator can inspect or replay them. If ``None``, exhausted
            entries are still marked ``quarantined`` (never replayed) but not
            copied to a dead-letter store.
    
    Example::
    
        from praisonai_bot.bots import InboundJournal, BotSessionManager
        
        journal = InboundJournal(path="~/.praisonai/state/ingress.sqlite")
        session_mgr = BotSessionManager(platform="telegram", ingress_journal=journal)
        
        # In message handler:
        key = journal.receive("telegram", "bot123", chat_id, update.message.message_id, payload)
        if key is None:
            return  # duplicate redelivery
        async with journal.claim(key):
            response = await session_mgr.chat(agent, user_id, text)
        journal.complete(key)
    """
    
    def __init__(
        self,
        path: Union[str, Path],
        *,
        max_size: int = _DEFAULT_MAX_SIZE,
        ttl_seconds: int = _DEFAULT_TTL_SECONDS,
        claim_timeout: int = _DEFAULT_CLAIM_TIMEOUT,
        max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
        dlq: Optional[Any] = None,
        dead_letter_min_age: float = _DEFAULT_DEAD_LETTER_MIN_AGE_SECONDS,
        dead_letter_policy: Optional[Any] = None,
    ) -> None:
        self.path = Path(path).expanduser()
        self.max_size = int(max_size)
        self.ttl_seconds = int(ttl_seconds)
        self.claim_timeout = int(claim_timeout)
        self.max_attempts = max(1, int(max_attempts))
        self._dlq = dlq
        # Issue #3519: quarantine an exhausted entry only once it is also old
        # enough, so a transient outage no longer permanently drops inbound
        # messages. An explicit policy wins; otherwise use the core default.
        self.dead_letter_min_age = max(0.0, float(dead_letter_min_age))
        if dead_letter_policy is not None:
            self._dead_letter_policy = dead_letter_policy
        else:
            self._dead_letter_policy = AttemptAndAgeDeadLetterPolicy(
                max_attempts=self.max_attempts,
                min_age_seconds=self.dead_letter_min_age,
            )
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
    
    # ── Schema ──────────────────────────────────────────────────────
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn
    
    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ingress_journal (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    platform TEXT NOT NULL,
                    account TEXT NOT NULL,
                    channel_id TEXT NOT NULL,
                    message_id TEXT NOT NULL, 
                    payload TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    claimed_at REAL,
                    completed_at REAL,
                    attempts INTEGER DEFAULT 0,
                    UNIQUE(platform, account, channel_id, message_id)
                )
            """)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(ingress_journal)")}
            if "owner" not in columns:
                try:
                    conn.execute("ALTER TABLE ingress_journal ADD COLUMN owner TEXT")
                except sqlite3.OperationalError as e:
                    if "duplicate column" not in str(e):  # another process added it
                        raise
            conn.execute("CREATE INDEX IF NOT EXISTS idx_status ON ingress_journal(status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ts ON ingress_journal(ts)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_claimed_at ON ingress_journal(claimed_at)")
    
    # ── Core API ────────────────────────────────────────────────────
    def receive(
        self,
        platform: str,
        account: str,  
        channel_id: str,
        message_id: str,
        payload: Dict[str, Any] = None
    ) -> Optional[str]:
        """Journal an inbound message for durable processing.
        
        Args:
            platform: Bot platform ("telegram", "discord", "slack", etc.)
            account: Bot account/instance identifier  
            channel_id: Platform channel/chat identifier
            message_id: Platform message identifier
            payload: Message data to store (will be JSON-serialized)
            
        Returns:
            str: Unique key for claim/complete, or None if duplicate
        """
        if payload is None:
            payload = {}
            
        with self._lock, self._connect() as conn:
            try:
                conn.execute("BEGIN IMMEDIATE")
                self._evict_expired_locked(conn)
                
                # Try to insert - will fail on duplicate (platform, account, channel_id, message_id)
                cur = conn.execute("""
                    INSERT INTO ingress_journal(ts, platform, account, channel_id, 
                                               message_id, payload, status)
                    VALUES (?, ?, ?, ?, ?, ?, 'pending')
                """, (
                    time.time(), platform, account, channel_id, 
                    message_id, json.dumps(payload)
                ))
                
                entry_id = cur.lastrowid
                self._evict_overflow_locked(conn)
                conn.commit()
                
                # Return a key for claim/complete operations
                return self._make_key(
                    platform, account, channel_id, message_id, entry_id
                )
                
            except sqlite3.IntegrityError:
                # Duplicate message_id — return key only if still unprocessed
                conn.rollback()
                key, quarantined = self._key_for_existing_locked(
                    conn, platform, account, channel_id, message_id
                )
            except Exception:
                conn.rollback() 
                raise

        # Route a poison entry quarantined on the redelivery path to the DLQ
        # outside the journal lock, mirroring replay(). Done here so operators
        # relying on DLQ alerting still see entries quarantined by receive().
        if quarantined is not None:
            self._route_to_dlq(quarantined)
        return key
    
    @contextmanager
    def claim(self, key: str):
        """Claim a journal entry for processing."""
        self._claim_entry(key)
        try:
            yield ClaimContext(self, key)
        finally:
            # Release claim if not completed
            self._release_claim(key)
    
    @asynccontextmanager  
    async def aclaim(self, key: str):
        """Async claim a journal entry for processing."""
        self._claim_entry(key)
        try:
            yield ClaimContext(self, key)
        finally:
            # Release claim if not completed
            self._release_claim(key)
    
    def complete(self, key: str) -> None:
        """Mark a journal entry as completed."""
        entry_id = self._extract_id_from_key(key)
        
        with self._lock, self._connect() as conn:
            conn.execute("""
                UPDATE ingress_journal 
                SET status = 'completed', completed_at = ?
                WHERE id = ?
            """, (time.time(), entry_id))
    
    def complete_lost(self, entry: JournalEntry) -> bool:
        """Settle a lost claim only while its original owner and timestamp still match."""
        with self._lock, self._connect() as conn:
            updated = conn.execute(
                """UPDATE ingress_journal SET status = 'completed', completed_at = ?
                   WHERE id = ? AND status = 'claimed' AND owner = ? AND claimed_at IS ?""",
                (time.time(), entry.id, entry.owner, entry.claimed_at),
            )
            return updated.rowcount == 1

    def disown(self, key: str) -> None:
        """Keep a claim whose turn was cancelled on purpose out of :meth:`lost`."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE ingress_journal SET owner = NULL WHERE id = ?",
                (self._extract_id_from_key(key),),
            )

    def lost(self) -> List[JournalEntry]:
        """Return the entries whose process ended during the turn, oldest first.

        Entries from before the ``owner`` column are not returned; ``replay()``
        handles them as before.
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute("""
                SELECT id, ts, platform, account, channel_id, message_id,
                       payload, status, claimed_at, completed_at, attempts, owner
                FROM ingress_journal
                WHERE status = 'claimed' AND owner IS NOT NULL
                ORDER BY id
            """).fetchall()
        # One that used up its attempts waits for replay(), which quarantines it.
        return [e for e in (JournalEntry(*row) for row in rows)
                if self._owner_gone(e) and not self._should_quarantine(e)]

    def still_lost(self, entries: Sequence[JournalEntry]) -> List[JournalEntry]:
        """Filter *entries* to those still holding the same lost claim.

        Uses a bounded primary-key lookup (``WHERE id IN (...)``) so callers
        re-verifying one chat's entries do O(len(entries)) work instead of
        rescanning the entire journal.
        """
        if not entries:
            return []
        ids = [entry.id for entry in entries]
        live: Dict[int, Tuple[str, Optional[str], Optional[float]]] = {}
        with self._lock, self._connect() as conn:
            for start in range(0, len(ids), 500):
                batch = ids[start:start + 500]
                placeholders = ",".join("?" * len(batch))
                for row in conn.execute(
                    f"""SELECT id, status, owner, claimed_at
                        FROM ingress_journal
                        WHERE id IN ({placeholders})""",
                    batch,
                ).fetchall():
                    live[row[0]] = (row[1], row[2], row[3])
        return [
            entry
            for entry in entries
            if entry.owner is not None
            and live.get(entry.id) == ("claimed", entry.owner, entry.claimed_at)
            and not self._should_quarantine(entry)
        ]

    def get_authority(self, key: str) -> Optional[Dict[str, Any]]:
        """Return the authority frozen with this entry at admission, if any.

        Recovered/redelivered turns re-apply it instead of re-deriving scope
        from the live config (Issue #7159). ``None`` for legacy entries.
        """
        entry_id = self._extract_id_from_key(key)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload FROM ingress_journal WHERE id = ?", (entry_id,)
            ).fetchone()
        try:
            payload = json.loads(row[0]) if row and row[0] else {}
        except (ValueError, TypeError):
            return None
        authority = payload.get("authority") if isinstance(payload, dict) else None
        return authority if isinstance(authority, dict) else None

    def _account_for_redelivery(
        self, platform: str, account: str, legacy_account: str,
        channel_id: str, message_id: str,
    ) -> str:
        """Keep a persisted message on its pre-normalization journal identity."""
        cutoff = time.time() - self.ttl_seconds
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT account FROM ingress_journal
                WHERE platform = ? AND account IN (?, ?) AND channel_id = ? AND message_id = ?
                  AND (status != 'completed' OR completed_at > ? OR completed_at IS NULL)
                  AND (status != 'quarantined' OR ts > ?)
                """,
                (platform, account, legacy_account, channel_id, message_id, cutoff, cutoff),
            ).fetchall()
        accounts = {row[0] for row in rows}
        if account not in accounts and legacy_account in accounts:
            return legacy_account
        return account

    def is_handled(
        self, platform: str, account: str, channel_id: str, message_id: str
    ) -> bool:
        """Whether ``receive()`` would reject this message, without recording it."""
        with self._lock, self._connect() as conn:
            known = conn.execute(
                "SELECT 1 FROM ingress_journal WHERE platform = ? AND account = ? "
                "AND channel_id = ? AND message_id = ?",
                (platform, account, channel_id, message_id),
            ).fetchone()
        return known is not None and self._key_for_existing(
            platform, account, channel_id, message_id
        ) is None

    # ── Internal Implementation ────────────────────────────────────
    def _owner_gone(self, entry: JournalEntry) -> bool:
        """Whether the process that claimed *entry* has ended."""
        if not entry.owner:
            return False
        host, pid, process = entry.owner.rsplit("|", 2)
        if host != socket.gethostname():
            # A new container has a new host name, and its processes cannot be
            # looked up from here: rely on the age of the claim.
            return time.time() - (entry.claimed_at or 0) > self.claim_timeout
        if int(pid) == os.getpid():
            return process != _PROCESS
        from ..gateway.port_utils import is_process_running

        return not is_process_running(int(pid))

    def _claim_entry(self, key: str) -> None:
        """Mark entry as claimed for processing."""
        entry_id = self._extract_id_from_key(key)
        
        with self._lock, self._connect() as conn:
            conn.execute("""
                UPDATE ingress_journal
                SET status = 'claimed', claimed_at = ?, attempts = attempts + 1, owner = ?
                WHERE id = ? AND status IN ('pending', 'claimed')
            """, (time.time(), f"{socket.gethostname()}|{os.getpid()}|{_PROCESS}", entry_id))
    
    def _release_claim(self, key: str) -> None:
        """Release claim without completing (for crash recovery)."""
        entry_id = self._extract_id_from_key(key)
        
        with self._lock, self._connect() as conn:
            conn.execute("""
                UPDATE ingress_journal
                SET status = 'pending', claimed_at = NULL
                WHERE id = ? AND status = 'claimed'
            """, (entry_id,))
    
    def _extract_id_from_key(self, key: str) -> int:
        """Extract entry ID from journal key."""
        try:
            return int(key.split(":")[-1])
        except (ValueError, IndexError):
            raise ValueError(f"Invalid journal key format: {key}")

    def _make_key(
        self,
        platform: str,
        account: str,
        channel_id: str,
        message_id: str,
        entry_id: int,
    ) -> str:
        return f"{platform}:{account}:{channel_id}:{message_id}:{entry_id}"

    def _key_for_existing_locked(
        self,
        conn: sqlite3.Connection,
        platform: str,
        account: str,
        channel_id: str,
        message_id: str,
    ) -> tuple[Optional[str], Optional[JournalEntry]]:
        """Return (key, quarantined_entry) for an uncompleted duplicate.

        Caller holds the journal lock. ``key`` is the journal key when the
        entry may be (re)processed, else ``None``. ``quarantined_entry`` is a
        :class:`JournalEntry` when this call transitioned an exhausted poison
        message to ``quarantined`` and it should be routed to the DLQ *outside*
        the lock; otherwise ``None``.
        """
        row = conn.execute(
            """
            SELECT id, ts, platform, account, channel_id, message_id,
                   payload, status, claimed_at, completed_at, attempts, owner
            FROM ingress_journal
            WHERE platform = ? AND account = ? AND channel_id = ? AND message_id = ?
            """,
            (platform, account, channel_id, message_id),
        ).fetchone()
        if not row:
            return None, None

        entry = JournalEntry(*row)
        entry_id, status, claimed_at, attempts = (
            entry.id, entry.status, entry.claimed_at, entry.attempts
        )
        # Completed or already quarantined (poison) entries are never
        # reprocessed on redelivery.
        if status in ("completed", "quarantined"):
            return None, None

        # Exhausted-attempts guard applies to both stale 'claimed' entries
        # (crash loop) and 'pending' entries (a handler that keeps raising,
        # which _release_claim resets to 'pending'). Either way a redelivered
        # poison message must not bypass the cap.
        stale_claim = (
            status == "claimed"
            and claimed_at is not None
            and (
                time.time() - claimed_at > self.claim_timeout
                or self._owner_gone(entry)
            )
        )
        if status == "claimed" and not stale_claim:
            # Active claim still within timeout — do not disturb it.
            return None, None

        # Dead-letter decision (Issue #3519): quarantine a redelivered
        # exhausted entry only once it is BOTH attempt-exhausted AND genuinely
        # old, so a transient outage that burns attempts quickly keeps being
        # reprocessed instead of permanently dropping a deliverable message. A
        # true poison message still quarantines once it ages past the floor.
        if self._should_quarantine(entry):
            conn.execute(
                """
                UPDATE ingress_journal
                SET status = 'quarantined', claimed_at = NULL
                WHERE id = ?
                """,
                (entry_id,),
            )
            conn.commit()
            return None, entry

        if stale_claim:
            conn.execute(
                """
                UPDATE ingress_journal
                SET status = 'pending', claimed_at = NULL
                WHERE id = ?
                """,
                (entry_id,),
            )
            conn.commit()

        return self._make_key(platform, account, channel_id, message_id, entry_id), None

    def _key_for_existing(
        self,
        platform: str,
        account: str,
        channel_id: str,
        message_id: str,
    ) -> Optional[str]:
        """Return journal key for an uncompleted duplicate, else None if done/in-flight."""
        with self._lock, self._connect() as conn:
            key, quarantined = self._key_for_existing_locked(
                conn, platform, account, channel_id, message_id
            )
        if quarantined is not None:
            self._route_to_dlq(quarantined)
        return key
    
    # ── Maintenance ─────────────────────────────────────────────────
    def _evict_expired_locked(self, conn: sqlite3.Connection) -> int:
        """Remove completed or quarantined entries older than ttl_seconds.

        Quarantined (poison) entries are inert — they are never replayed — so
        they must also age out under the TTL, otherwise a stream of distinct
        poison messages accumulates forever and eventually crowds out healthy
        traffic. They have no ``completed_at`` so we key their TTL on ``ts``.
        """
        cutoff = time.time() - self.ttl_seconds
        cur = conn.execute("""
            DELETE FROM ingress_journal
            WHERE (status = 'completed' AND completed_at <= ?)
               OR (status = 'quarantined' AND ts <= ?)
        """, (cutoff, cutoff))
        return int(cur.rowcount or 0)
    
    def _evict_overflow_locked(self, conn: sqlite3.Connection) -> int:
        """Remove oldest entries if over max_size.

        Eviction cascade prefers inert rows so healthy in-flight work is shed
        last: completed → quarantined → oldest pending. Including quarantined
        ahead of pending prevents accumulated poison messages from crowding
        out real traffic once the journal fills up.
        """
        n = conn.execute("SELECT COUNT(*) FROM ingress_journal").fetchone()[0]
        if n <= self.max_size:
            return 0
            
        excess = n - self.max_size
        deleted = 0

        # Cascade through inert-then-active statuses, oldest first.
        for status, order_col in (
            ("completed", "completed_at"),
            ("quarantined", "ts"),
            ("pending", "ts"),
        ):
            remaining = excess - deleted
            if remaining <= 0:
                break
            cur = conn.execute(f"""
                DELETE FROM ingress_journal WHERE id IN (
                    SELECT id FROM ingress_journal
                    WHERE status = '{status}'
                    ORDER BY {order_col} ASC
                    LIMIT ?
                )
            """, (remaining,))
            deleted += int(cur.rowcount or 0)

        return deleted
    
    def _should_quarantine(self, entry: JournalEntry) -> bool:
        """Whether a stale claimed entry should be quarantined now.

        Consults the injected dead-letter policy (Issue #3519): an entry is
        only dead-lettered once it is BOTH attempt-exhausted AND genuinely old.
        Inbound claim failures carry no per-entry error classification, so the
        transient path is used; a truly poisoned entry still quarantines once
        it ages past the floor.
        """
        decision = self._dead_letter_policy.should_dead_letter(
            attempts=entry.attempts,
            first_seen_epoch=entry.ts,
            now_epoch=time.time(),
            error_class="",
        )
        return bool(decision.dead_letter)

    def replay(self, *, keep_lost: bool = False) -> int:
        """Find and replay stale claimed entries. Returns count replayed.

        ``keep_lost=True`` leaves the entries that :meth:`lost` returns as they
        are, for a caller that tells their chats.

        Entries whose ``attempts`` have reached ``max_attempts`` are NOT
        reset to ``pending``. Instead they are routed to the optional
        ``InboundDLQ`` and marked ``quarantined`` so a poison message can
        never loop the gateway forever. This mirrors the outbound queue's
        ``attempts >= max_attempts -> permanent_failure`` behaviour.

        Returns the number of entries reset to ``pending`` for replay
        (quarantined entries are excluded from the count).
        """
        stale_cutoff = time.time() - self.claim_timeout

        replay_ids: List[int] = []
        quarantine_ids: List[int] = []
        quarantine_entries: List[JournalEntry] = []

        with self._lock, self._connect() as conn:
            # Find stale claimed entries, capturing attempts to decide fate.
            cur = conn.execute("""
                SELECT id, ts, platform, account, channel_id, message_id,
                       payload, status, claimed_at, completed_at, attempts, owner
                FROM ingress_journal
                WHERE status = 'claimed' AND claimed_at <= ?
            """, (stale_cutoff,))
            stale = [JournalEntry(*row) for row in cur.fetchall()]
            if keep_lost:
                # One that used up its attempts is still quarantined below.
                stale = [e for e in stale if not self._owner_gone(e) or self._should_quarantine(e)]

            for entry in stale:
                # Quarantine decision (Issue #3519): an exhausted entry is only
                # dead-lettered once it is BOTH attempt-exhausted AND genuinely
                # old, so a transient outage that burns attempts quickly keeps
                # replaying under the claim timeout instead of permanently
                # dropping a deliverable inbound message. A true poison message
                # still quarantines once it is old enough.
                if self._should_quarantine(entry):
                    quarantine_ids.append(entry.id)
                    quarantine_entries.append(entry)
                else:
                    replay_ids.append(entry.id)

            if replay_ids:
                placeholders = ",".join("?" * len(replay_ids))
                conn.execute(f"""
                    UPDATE ingress_journal
                    SET status = 'pending', claimed_at = NULL
                    WHERE id IN ({placeholders})
                """, replay_ids)
                logger.info(
                    "InboundJournal: reset %d stale claimed entries for replay",
                    len(replay_ids),
                )

            if quarantine_ids:
                placeholders = ",".join("?" * len(quarantine_ids))
                conn.execute(f"""
                    UPDATE ingress_journal
                    SET status = 'quarantined', claimed_at = NULL
                    WHERE id IN ({placeholders})
                """, quarantine_ids)
                logger.warning(
                    "InboundJournal: quarantined %d poison entries after %d attempts",
                    len(quarantine_ids), self.max_attempts,
                )

        # Route quarantined entries to the DLQ outside the journal lock so we
        # never hold two store locks at once (the DLQ has its own lock).
        for entry in quarantine_entries:
            self._route_to_dlq(entry)

        return len(replay_ids)

    def _route_to_dlq(self, entry: JournalEntry) -> None:
        """Best-effort copy of a quarantined entry into the inbound DLQ."""
        if self._dlq is None:
            return
        try:
            payload = json.loads(entry.payload) if entry.payload else {}
        except (ValueError, TypeError):
            payload = {}
        try:
            from ._dlq import enqueue_inbound

            authority = payload.get("authority") if isinstance(payload, dict) else None
            enqueue_inbound(
                self._dlq,
                authority=json.dumps(authority) if isinstance(authority, dict) else "",
                platform=entry.platform,
                user_id=str(payload.get("user_id", entry.channel_id)),
                prompt=str(payload.get("text", payload.get("prompt", entry.payload))),
                error=f"Max inbound attempts exceeded ({entry.attempts})",
                chat_id=str(entry.channel_id),
                thread_id=str(payload.get("thread_id", "")),
                user_name=str(payload.get("user_name", "")),
            )
        except Exception as e:  # pragma: no cover — defensive, DLQ is best-effort
            logger.warning(
                "InboundJournal: failed to route quarantined entry %d to DLQ: %s",
                entry.id, e,
            )

    def quarantined_count(self) -> int:
        """Return number of quarantined (poison) entries awaiting review."""
        with self._lock, self._connect() as conn:
            return int(conn.execute(
                "SELECT COUNT(*) FROM ingress_journal WHERE status = 'quarantined'"
            ).fetchone()[0])
    
    def size(self) -> int:
        """Return total number of entries."""
        with self._lock, self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM ingress_journal").fetchone()[0])
    
    def pending_count(self) -> int:
        """Return number of pending entries."""  
        with self._lock, self._connect() as conn:
            return int(conn.execute(
                "SELECT COUNT(*) FROM ingress_journal WHERE status = 'pending'"
            ).fetchone()[0])
    
    def purge(self) -> int:
        """Delete all entries. Returns count removed."""
        with self._lock, self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) FROM ingress_journal").fetchone()[0]
            conn.execute("DELETE FROM ingress_journal")
            return int(n)
    
    def __repr__(self) -> str:
        return (
            f"InboundJournal(path={str(self.path)!r}, "
            f"size={self.size()}, pending={self.pending_count()}, "
            f"max_size={self.max_size}, ttl={self.ttl_seconds}s)"
        )


__all__ = ["InboundJournal", "JournalEntry", "ClaimContext"]