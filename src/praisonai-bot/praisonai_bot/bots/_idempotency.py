"""
Durable inbound webhook/trigger idempotency store for the PraisonAI gateway.

The gateway's inbound HTTP hook surface deduplicates provider redeliveries so a
webhook that re-POSTs an already-processed event does not start a second agent
run (a duplicate reply, or a duplicate tool action). The core in-memory store
(``InMemoryIdempotencyStore``) is per-process and empty after a restart, so this
SQLite-backed store — selected by default (Issue #4339) — persists the dedup key,
mirroring the durability the
``InboundJournal`` and ``OutboundQueue`` already provide — so the dedup window
survives a restart within a provider's retry window and, when the same DB file
is shared, across replicas.

Design constraints (per PraisonAI principles):
  - Wrapper-only — heavy implementation stays out of core SDK
  - Lazy: sqlite3 is stdlib so no extra dependency
  - Optional: memory remains available for ephemeral runs
  - Bounded: TTL + max_size prevent unbounded disk growth
  - Thread-safe: per-instance threading.Lock guards SQLite writes
  - Atomic: reserve is a durable ``UNIQUE`` insert, so "already seen or in
    flight" is a single crash-safe claim (an inbound analogue of the outbound
    queue's ``UNIQUE idempotency_key``)

Storage schema::

    hook_idempotency(
        key TEXT PRIMARY KEY,
        ts REAL,          -- reservation/record time (seconds)
        status TEXT,      -- 'inflight' | 'recorded' | 'immediate' or a coalesced receipt
        batch TEXT        -- unique burst id for coalesced events
    )

Public API mirrors ``IdempotencyStoreProtocol``:
  - reserve(key) -> bool   # False if seen-or-in-flight (durable)
  - record(key) -> None    # commit after a successful run
  - release(key) -> None   # allow retry after a failed run
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Union
from uuid import uuid4

logger = logging.getLogger(__name__)

_DEFAULT_MAX_SIZE = 10_000
_MAX_PENDING_BYTES = 64 * 1024 * 1024  # combined rendered messages and session keys
_CLAIM_SECONDS = 30.0  # no effect yet: another worker may recover a stalled admission
_DEFAULT_TTL_SECONDS = 86_400.0  # 24h, matching the in-memory default
# An ``inflight`` reservation whose run neither recorded nor released it — the
# only durable cause is a process crash *during* the hook — is reclaimable after
# this lease. It bounds how long a crashed delivery is (wrongly) deduplicated
# before the provider's retry can re-run it, while staying long enough that a
# genuinely slow in-flight run is never stolen by a concurrent duplicate. Only
# ``inflight`` rows are reclaimed; a ``recorded`` key dedups until its TTL.
_DEFAULT_INFLIGHT_LEASE_SECONDS = 900.0  # 15 min

# Bounded retries for the non-Lua ``WATCH``/``MULTI`` fallback so a persistently
# contended key can never spin forever; on exhaustion the caller treats it as a
# degraded fact (the claim self-heals via the inflight lease).
_WATCH_RETRIES = 8


class _NoWatchError(Exception):
    """Stable sentinel used in place of ``redis.WatchError`` when the redis
    package is unavailable, so a real connection error inside the watched-
    transaction fallback is *not* misread as a transaction abort and retried."""


def _watch_error_type():
    """The ``redis.WatchError`` type when redis is installed, else the stable
    :class:`_NoWatchError` sentinel (one shared class so ``except`` in the store
    and a raise in tests reference the same type)."""
    try:
        from redis import WatchError

        return WatchError
    except Exception:  # pragma: no cover - redis present in this package's deps
        return _NoWatchError


def hook_db_path() -> Path:
    from .._paths import resolve_home_path

    return resolve_home_path("state", "hook_idempotency.sqlite", migrate_legacy=True)


def _owner_only(path: Path, mode: int) -> None:
    if path.is_symlink():
        raise PermissionError("Hook state must not be a symlink")
    if path.stat().st_mode & 0o777 == mode:
        return
    path.chmod(mode)
    if path.stat().st_mode & 0o077:
        raise PermissionError("Cannot restrict hook state to its owner")


class SqliteIdempotencyStore:
    """SQLite-backed durable :class:`IdempotencyStoreProtocol`.

    Args:
        path: SQLite file path. Created if missing; parent dirs created.
        max_size: Maximum recorded entries kept; oldest recorded entries evicted
            when exceeded.
        ttl_seconds: Entries older than this are pruned lazily on ``reserve``.
        inflight_lease_seconds: A stale ``inflight`` reservation (crash between
            reserve and record/release) is reclaimable after this lease so the
            provider's retry can re-run rather than being deduplicated for the
            full ``ttl_seconds``.
    """

    def __init__(
        self,
        path: Union[str, Path],
        *,
        max_size: int = _DEFAULT_MAX_SIZE,
        ttl_seconds: float = _DEFAULT_TTL_SECONDS,
        inflight_lease_seconds: float = _DEFAULT_INFLIGHT_LEASE_SECONDS,
    ) -> None:
        self.path = Path(path).expanduser()
        self.max_size = max(1, int(max_size))
        self.ttl_seconds = float(ttl_seconds)
        self.inflight_lease_seconds = float(inflight_lease_seconds)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _protect_hook_input(self) -> None:
        """Require private storage for rendered input, not ordinary dedup keys."""
        if os.name != "posix":
            return
        # Never change permissions on a caller-supplied shared directory.
        if self.path == hook_db_path():
            _owner_only(self.path.parent, 0o700)
        _owner_only(self.path, 0o600)
        # New sidecars inherit the database mode. Restrict existing ones on upgrade.
        for suffix in ("-wal", "-shm"):
            try:
                _owner_only(Path(str(self.path) + suffix), 0o600)
            except FileNotFoundError:
                continue  # disappears when the last connection closes

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hook_idempotency(
                    key TEXT PRIMARY KEY,
                    ts REAL NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_hook_idem_ts "
                "ON hook_idempotency(ts)"
            )
            if "batch" not in {r[1] for r in conn.execute("PRAGMA table_info(hook_idempotency)")}:
                conn.execute("ALTER TABLE hook_idempotency ADD COLUMN batch TEXT")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_hook_batch ON hook_idempotency(batch)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_hook_state ON hook_idempotency(status,ts)")
            # A short, fenced claim covers admission. Only begin_hook marks
            # the execution boundary, after which replay would be unsafe.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS hook_pending(
                    batch TEXT PRIMARY KEY, group_key TEXT NOT NULL, path TEXT NOT NULL,
                    policy TEXT NOT NULL, session TEXT NOT NULL, message TEXT NOT NULL,
                    input_bytes INTEGER NOT NULL, count INTEGER NOT NULL,
                    first_at REAL NOT NULL, due REAL NOT NULL,
                    claim TEXT, available REAL DEFAULT 0
                )
            """)
            if "claim" not in {r[1] for r in conn.execute("PRAGMA table_info(hook_pending)")}:
                conn.execute("ALTER TABLE hook_pending ADD COLUMN claim TEXT")
                conn.execute("ALTER TABLE hook_pending ADD COLUMN available REAL DEFAULT 0")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_hook_group ON hook_pending(group_key)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_hook_due ON hook_pending(due)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_hook_ready ON hook_pending(max(due,available))")
            conn.commit()

    def _prune(self, conn: sqlite3.Connection, now: float) -> None:
        conn.execute(
            "DELETE FROM hook_idempotency WHERE ts < ? AND status NOT IN ('accepted', 'executing')",
            (now - self.ttl_seconds,),
        )
        # Reclaim stale ``inflight`` reservations: a durable ``inflight`` row that
        # outlives the lease can only be a crash between reserve and
        # record/release (a live run records or releases well within the lease).
        # Dropping it lets the provider's post-restart retry re-run instead of
        # being deduplicated for the full TTL. ``recorded`` rows are untouched.
        conn.execute(
            "DELETE FROM hook_idempotency "
            "WHERE status = 'inflight' AND ? - ts > ?",
            (now, self.inflight_lease_seconds),
        )
        # Enforce max size on recorded entries (drop oldest).
        row = conn.execute(
            "SELECT COUNT(*) FROM hook_idempotency WHERE status IN ('recorded','immediate')"
        ).fetchone()
        count = int(row[0]) if row else 0
        if count > self.max_size:
            excess = count - self.max_size
            conn.execute(
                """
                DELETE FROM hook_idempotency WHERE key IN (
                    SELECT key FROM hook_idempotency
                    WHERE status IN ('recorded','immediate')
                    ORDER BY ts ASC LIMIT ?
                )
                """,
                (excess,),
            )

    @contextmanager
    def _batch_write(self):
        with self._lock, closing(self._connect()) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            self._prune(db, now)
            # A worker may have completed a remote effect before disappearing.
            # Never turn an expired execution lease back into runnable work.
            expired = db.execute(
                "UPDATE hook_idempotency SET status='uncertain', ts=? "
                "WHERE status='executing' AND ts < ?",
                (now, now - self.inflight_lease_seconds),
            )
            if expired.rowcount:
                db.execute(
                    "DELETE FROM hook_pending WHERE batch IN "
                    "(SELECT batch FROM hook_idempotency WHERE status='uncertain')"
                )
            cutoff = now - self.ttl_seconds
            db.execute(
                "UPDATE hook_idempotency SET status='failed', ts=? WHERE batch IN "
                "(SELECT batch FROM hook_pending WHERE available IS NOT NULL AND due < ?)", (now, cutoff),
            )
            db.execute("DELETE FROM hook_pending WHERE available IS NOT NULL AND due < ?", (cutoff,))
            yield db, now

    @staticmethod
    def _receipt(db, key):
        return db.execute(
            "SELECT status, CASE WHEN status='accepted' THEN count END AS count, batch "
            "FROM hook_idempotency LEFT JOIN hook_pending USING(batch) "
            "WHERE key=?", (key,),
        ).fetchone()

    @staticmethod
    def _duplicate(row):
        # Pre-upgrade recorded keys alone cannot prove execution.
        state = "uncertain" if row["status"] == "recorded" else row["status"]
        return state, row["count"], True

    def hook_receipt(self, key: str, *, groups_only: bool = False):
        """Look up an unexpired receipt without reserving an unseen ID."""
        with self._batch_write() as (db, _):
            row = self._receipt(db, key)
            if row and (row["batch"] or not groups_only):
                return self._duplicate(row)
            return None

    def accept_hook(
        self, key: str, group: str, hook, policy: str, session: str, message: str,
        max_groups: int = _DEFAULT_MAX_SIZE,
    ) -> tuple[str, int | None, bool] | None:
        """Atomically update a burst and its receipt, or refuse without reserving."""
        size = len(session.encode()) + len(message.encode())
        with self._batch_write() as (db, now):
            old = self._receipt(db, key)
            if old:
                return self._duplicate(old)

            self._protect_hook_input()
            row = db.execute(
                "SELECT batch, first_at, count, input_bytes FROM hook_pending "
                "WHERE group_key=? AND policy=? AND due > ? AND claim IS NULL", (group, policy, now),
            ).fetchone()
            batch, first_at, count, prior = row or (uuid4().hex, now, 0, 0)
            groups, used = db.execute(
                "SELECT count(*), coalesce(sum(input_bytes), 0) FROM hook_pending"
            ).fetchone()
            if (not row and groups >= max_groups) or used - prior + size > _MAX_PENDING_BYTES:
                return None

            # Bound event IDs as well as groups, including one very hot key.
            # Don't evict unresolved work or uncertainty to make room.
            receipts = db.execute(
                "SELECT count(*) FROM hook_idempotency WHERE batch IS NOT NULL"
            ).fetchone()[0]
            if receipts >= self.max_size:
                removed = db.execute(
                    "DELETE FROM hook_idempotency WHERE key IN "
                    "(SELECT key FROM hook_idempotency WHERE status IN ('completed', 'failed') "
                    "ORDER BY ts LIMIT ?)", (receipts - self.max_size + 1,),
                ).rowcount
                if receipts - removed >= self.max_size:
                    return None

            due = hook.coalesce.deadline(first_at, now)
            db.execute(
                "INSERT INTO hook_pending(batch,group_key,path,policy,session,message,"
                "input_bytes,count,first_at,due) VALUES (?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(batch) DO UPDATE SET session=excluded.session, "
                "message=excluded.message, input_bytes=excluded.input_bytes, "
                "count=excluded.count, due=excluded.due",
                (batch, group, hook.path, policy, session, message, size, count + 1, first_at, due),
            )
            db.execute(
                "INSERT INTO hook_idempotency(key,ts,status,batch) VALUES (?,?,'accepted',?)",
                (key, now, batch),
            )
            return "accepted", count + 1, False

    def claim_due_hook(self) -> sqlite3.Row | float | None:
        """Claim one burst or return seconds until the next check (None when idle)."""
        with self._batch_write() as (db, now):
            row = db.execute(
                "SELECT batch, max(due,available) AS ready FROM hook_pending "
                "WHERE available IS NOT NULL ORDER BY ready LIMIT 1"
            ).fetchone()
            if not row:
                active = db.execute("SELECT 1 FROM hook_idempotency WHERE status='executing' LIMIT 1")
                return 30.0 if active.fetchone() else None
            self._protect_hook_input()
            batch, due = row
            if due > now:
                return min(due - now, 30.0)
            db.execute(
                "UPDATE hook_pending SET claim=?, available=? WHERE batch=?",
                (uuid4().hex, now + _CLAIM_SECONDS, batch),
            )
            return db.execute("SELECT * FROM hook_pending WHERE batch=?", (batch,)).fetchone()

    def begin_hook(self, work: sqlite3.Row) -> bool:
        """Fence a stale waiter and discard the input only at execution.

        Keep charging its bytes until completion or execution lease expiry.
        """
        with self._batch_write() as (db, now):
            if not db.execute(
                "UPDATE hook_pending SET available=NULL, session='', message='' "
                "WHERE batch=? AND claim=? AND available IS NOT NULL",
                (work["batch"], work["claim"]),
            ).rowcount:
                return False
            db.execute(
                "UPDATE hook_idempotency SET status='executing', ts=? WHERE batch=?",
                (now, work["batch"]),
            )
            return True

    def renew_hook(self, work: sqlite3.Row) -> bool:
        """Refresh only the current owner's active execution, never a terminal receipt."""
        with self._lock, closing(self._connect()) as db, db:
            return bool(db.execute(
                "UPDATE hook_idempotency SET ts=? WHERE status='executing' AND batch IN "
                "(SELECT batch FROM hook_pending WHERE batch=? AND claim=?)",
                (time.time(), work["batch"], work["claim"]),
            ).rowcount)

    def finish_hook(self, work: sqlite3.Row, state: str, delay: float = 0) -> None:
        """Return an unstarted burst to the queue or resolve its receipts."""
        owner = work["batch"], work["claim"]
        with self._lock, closing(self._connect()) as db, db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            if state == "accepted":
                changed = db.execute(
                    "UPDATE hook_pending SET claim=NULL, available=?, session=?, message=? "
                    "WHERE batch=? AND claim=?",
                    (now + delay, work["session"], work["message"], *owner),
                )
            else:
                changed = db.execute("DELETE FROM hook_pending WHERE batch=? AND claim=?", owner)
            if changed.rowcount:
                db.execute(
                    "UPDATE hook_idempotency SET status=?, ts=? WHERE batch=?",
                    (state, now, work["batch"]),
                )

    def reserve(self, key: str) -> bool:
        """Claim a fresh key, reclaiming stale in-flight reservations first."""
        return self.reserve_hook(key)[0]

    def reserve_hook(self, key: str) -> tuple[bool, tuple[str, int | None, bool] | None]:
        """Return a duplicate batch receipt in the same transaction as reservation."""
        stamp, receipt = self._reserve_with_stamp(key)
        return stamp is not None, receipt

    def _reserve_with_stamp(self, key: str):
        """Keep the reservation time so cancellation cannot release a later lease."""
        with self._batch_write() as (db, now):
            row = self._receipt(db, key)
            if row:
                return None, (row["status"], row["count"], True) if row["batch"] else None
            db.execute(
                "INSERT INTO hook_idempotency(key, ts, status) VALUES (?, ?, 'inflight')",
                (key, now),
            )
            return now, None

    def record(self, key: str, *, immediate: bool = False) -> None:
        """Commit ``key`` as processed after a successful run."""
        now = time.time()
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO hook_idempotency(key, ts, status) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET ts = excluded.ts, "
                "status = excluded.status WHERE hook_idempotency.batch IS NULL",
                (key, now, "immediate" if immediate else "recorded"),
            )
            conn.commit()

    def release(self, key: str, *, reserved_at: float | None = None) -> None:
        """Drop an in-flight reservation so a failed delivery can be retried."""
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                "DELETE FROM hook_idempotency WHERE key=? AND status='inflight' "
                "AND (? IS NULL OR ts=?)",
                (key, reserved_at, reserved_at),
            )
            conn.commit()


class RedisIdempotencyStore:
    """Cluster-wide inbound-dedup :class:`IdempotencyStoreProtocol` (Issue #5154).

    The SQLite store only dedups across replicas when every replica shares one
    state file; without a shared volume the *same* webhook fanned to two
    replicas is admitted on each and processed twice. This store keeps the
    exactly-once claim in Redis so admission is cluster-wide by construction,
    keyed on the deterministic idempotency key ``(platform, account,
    channel_id, message_id)``.

    It reuses the proven ``RedisTurnLock`` lease shape: ``reserve`` is a single
    ``SET NX PX`` (atomic claim + owner token + TTL), so both a redelivery and a
    concurrent duplicate on another replica are rejected crash-safely; a claim
    orphaned by a crash between ``reserve`` and ``record``/``release`` expires
    after ``inflight_lease_seconds`` and the provider's retry re-runs — the same
    self-healing the SQLite store gets from its inflight lease, here for free via
    the key TTL. ``record`` upgrades the claim to a long-lived ``recorded`` value
    (TTL ``ttl_seconds``); ``release`` drops the claim only if we still own it
    (compare-and-del), so a reclaimed lease is never deleted out from under a
    replica that took over.

    The heavy Redis client lives in the wrapper (as with ``RedisTurnLock``);
    core owns only the protocol. This store is *synchronous* to match the
    synchronous :class:`IdempotencyStoreProtocol` seam, so it takes a
    synchronous ``redis.Redis`` client, not the async one the turn lock uses.
    """

    _RECORDED = "recorded"

    # Lua: delete only if the stored value still equals our token, so we never
    # release a claim another replica reclaimed after our lease expired.
    _RELEASE_LUA = (
        "if redis.call('get', KEYS[1]) == ARGV[1] then "
        "return redis.call('del', KEYS[1]) else return 0 end"
    )

    # Lua: commit ``recorded`` only if the key is still our in-flight token *or*
    # is already this same ``recorded`` value (idempotent re-record) *or* is
    # gone. If another replica reclaimed the key after our lease expired (its
    # own token), we must NOT overwrite its live claim — doing so would admit a
    # second run for the same delivery and break exactly-once. In that case the
    # commit is a no-op and this replica's now-orphaned run does not clobber the
    # replica that legitimately took over.
    _RECORD_LUA = (
        "local v = redis.call('get', KEYS[1]); "
        "if v == false or v == ARGV[1] or v == ARGV[2] then "
        "redis.call('set', KEYS[1], ARGV[2], 'PX', ARGV[3]); return 1 "
        "else return 0 end"
    )

    def __init__(
        self,
        client,
        *,
        prefix: str = "praison:hookidem:",
        ttl_seconds: float = _DEFAULT_TTL_SECONDS,
        inflight_lease_seconds: float = _DEFAULT_INFLIGHT_LEASE_SECONDS,
    ) -> None:
        import uuid

        self._client = client
        self._prefix = prefix
        self._ttl_ms = max(1, int(float(ttl_seconds) * 1000))
        self._inflight_ms = max(1, int(float(inflight_lease_seconds) * 1000))
        # A per-instance owner token distinguishes *our* in-flight claim from a
        # ``recorded`` value and from another replica's claim, so ``release`` is
        # a safe compare-and-del.
        self._token = uuid.uuid4().hex

    def _redis_key(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def reserve(self, key: str) -> bool:
        """Atomically claim ``key`` cluster-wide via ``SET NX PX``.

        Returns ``False`` when the key is already recorded *or* currently claimed
        by any replica — the ``NX`` insert fails, rejecting both a redelivery and
        a concurrent duplicate. A claim orphaned by a crash expires after the
        inflight lease, after which a retry's ``reserve`` succeeds again.

        A *runtime* Redis outage (the client was reachable at build time but has
        since dropped) must not 500 the inbound hook path. It **fails open** —
        admits the delivery and records the degraded fact — mirroring the
        turn-lock's fail-open: cross-replica dedup is temporarily best-effort
        until Redis recovers, but ingress keeps working instead of wedging.
        """
        try:
            admitted = bool(
                self._client.set(
                    self._redis_key(key),
                    self._token,
                    nx=True,
                    px=self._inflight_ms,
                )
            )
            self._mark_runtime_recovered()
            return admitted
        except Exception as e:
            self._mark_runtime_degraded("reserve", e)
            return True

    def record(self, key: str) -> None:
        """Commit ``key`` as processed (long-lived ``recorded`` value, TTL).

        Owner-checked: only overwrites the key when it is still our in-flight
        token, already this same ``recorded`` value, or gone. If our inflight
        lease expired and another replica reclaimed the key (its token), the
        commit is a no-op so we never clobber the replica that took over — the
        exactly-once fix for the stale-owner race.
        """
        redis_key = self._redis_key(key)
        try:
            self._client.eval(
                self._RECORD_LUA,
                1,
                redis_key,
                self._token,
                self._RECORDED,
                self._ttl_ms,
            )
            self._mark_runtime_recovered()
        except Exception as e:
            # Fallback for clients without ``eval``: an *atomic* owner-checked
            # compare-and-set via a ``WATCH``/``MULTI`` optimistic transaction,
            # so a concurrent reclaim between the ownership read and the write
            # aborts the commit (``WatchError``) instead of clobbering the new
            # owner. A raw Redis outage is swallowed as a degraded fact — a
            # missed ``record`` self-heals via the inflight lease expiring,
            # after which a redelivery re-runs.
            if self._record_via_watch(redis_key):
                self._mark_runtime_recovered()
            else:
                self._mark_runtime_degraded("record", e)

    def _record_via_watch(self, redis_key: str) -> bool:
        """Owner-checked commit without Lua, atomic via ``WATCH``/``MULTI``.

        Returns ``True`` when the commit completed (or was a legitimate no-op
        because another owner reclaimed the key), ``False`` when the client
        cannot support a watched transaction or Redis is unreachable — the
        caller then treats it as a runtime-degraded fact. The optimistic
        transaction guarantees the same exactly-once safety as ``_RECORD_LUA``:
        if the value changes under us between ``WATCH`` and ``EXEC`` the
        transaction aborts, so we never overwrite a replica that reclaimed the
        key after our lease expired.
        """
        pipeline = getattr(self._client, "pipeline", None)
        if pipeline is None:
            return False
        WatchError = _watch_error_type()
        try:
            with pipeline() as pipe:
                for _ in range(_WATCH_RETRIES):
                    try:
                        pipe.watch(redis_key)
                        current = pipe.get(redis_key)
                        if current not in (None, self._token, self._RECORDED):
                            # Another owner reclaimed the key: legitimate no-op.
                            pipe.unwatch()
                            return True
                        pipe.multi()
                        pipe.set(redis_key, self._RECORDED, px=self._ttl_ms)
                        pipe.execute()
                        return True
                    except WatchError:
                        # Value changed under us; re-read and re-decide.
                        continue
        except Exception:
            return False
        return False

    def release(self, key: str) -> None:
        """Drop our in-flight claim so a failed delivery can be retried.

        Compare-and-del on our owner token: a ``recorded`` value or a claim a
        replica reclaimed after our lease expired is a harmless no-op, never
        another replica's live claim. A runtime Redis outage is swallowed as a
        degraded fact — the orphaned claim self-heals via the inflight lease.
        """
        redis_key = self._redis_key(key)
        try:
            self._client.eval(self._RELEASE_LUA, 1, redis_key, self._token)
            self._mark_runtime_recovered()
        except Exception as e:
            # Fallback for clients without ``eval``: an *atomic* owner-checked
            # compare-and-del via a ``WATCH``/``MULTI`` optimistic transaction,
            # so a concurrent reclaim between the ownership read and the delete
            # aborts instead of dropping the new owner's live claim.
            if self._release_via_watch(redis_key):
                self._mark_runtime_recovered()
            else:
                self._mark_runtime_degraded("release", e)

    def _release_via_watch(self, redis_key: str) -> bool:
        """Owner-checked delete without Lua, atomic via ``WATCH``/``MULTI``.

        Returns ``True`` when the delete completed (or was a legitimate no-op
        because we no longer own the key), ``False`` when the client cannot
        support a watched transaction or Redis is unreachable. Like
        :meth:`_record_via_watch`, the optimistic transaction aborts if the
        value changes under us, so we never delete a claim a replica reclaimed
        after our lease expired.
        """
        pipeline = getattr(self._client, "pipeline", None)
        if pipeline is None:
            return False
        WatchError = _watch_error_type()
        try:
            with pipeline() as pipe:
                for _ in range(_WATCH_RETRIES):
                    try:
                        pipe.watch(redis_key)
                        if pipe.get(redis_key) != self._token:
                            pipe.unwatch()
                            return True  # not ours: legitimate no-op
                        pipe.multi()
                        pipe.delete(redis_key)
                        pipe.execute()
                        return True
                    except WatchError:
                        continue
        except Exception:
            return False
        return False

    def _mark_runtime_recovered(self) -> None:
        """Clear a prior *runtime* degradation after a successful Redis op.

        The build-time / runtime degraded fact must not stick after Redis
        recovers, or ``gateway status`` / ``doctor`` would keep reporting
        best-effort dedup indefinitely and a later outage would emit no fresh
        warning (Greptile P2). A successful ``reserve``/``record``/``release``
        proves the client is reachable again, so we reset the flag and clear the
        registry entry (idempotent — a no-op when never degraded).
        """
        if not getattr(self, "_runtime_degraded", False):
            return
        self._runtime_degraded = False
        logger.info(
            "Redis idempotency store recovered; cross-replica dedup restored."
        )
        try:
            from ._session import clear_durability_degraded

            clear_durability_degraded("idempotency")
        except Exception as e:  # pragma: no cover - registry is best-effort
            logger.debug("Failed to clear idempotency runtime degradation: %s", e)

    def _mark_runtime_degraded(self, op: str, error: Exception) -> None:
        """Record a *runtime* Redis outage once (Issue #5154 fail-open).

        Distinct from the build-time fallback in :func:`build_idempotency_store`:
        the client was reachable at construction but has since dropped. Rather
        than propagating the error through the HTTP hook path (a 500, or a
        processed-but-unrecorded run that the provider retries into a duplicate),
        we degrade to best-effort dedup and surface the fact via the durability
        registry so ``gateway status`` / ``doctor`` report it — never silent.
        """
        if getattr(self, "_runtime_degraded", False):
            return
        self._runtime_degraded = True
        logger.warning(
            "Redis idempotency store degraded at runtime during %s (%s); "
            "inbound dedup is best-effort until Redis recovers.",
            op,
            error,
        )
        try:
            from ._session import record_durability_degraded

            record_durability_degraded(
                "idempotency",
                reason=(
                    "redis idempotency backend unreachable at runtime "
                    "(dedup best-effort until it recovers)"
                ),
            )
        except Exception as e:  # pragma: no cover - registry is best-effort
            logger.debug("Failed to record idempotency runtime degradation: %s", e)


def _build_redis_client(redis_config, url):
    """Construct a synchronous ``redis.Redis`` client, or ``None`` on failure.

    Mirrors ``build_turn_lock``'s client construction but for the *sync* client
    (the idempotency seam is synchronous). Any missing dependency or connection
    failure returns ``None`` so the caller can fail open to the durable SQLite
    store rather than wedging inbound delivery.
    """
    try:
        import redis
    except ImportError:
        logger.warning(
            "Idempotency store_backend='redis' selected but the redis package "
            "is not installed; falling back to durable SQLite. "
            "Install with: pip install redis"
        )
        return None
    try:
        if url:
            client = redis.from_url(url, decode_responses=True)
        elif redis_config is not None and getattr(redis_config, "url", None):
            client = redis.from_url(redis_config.url, decode_responses=True)
        elif redis_config is not None:
            client = redis.Redis(
                host=getattr(redis_config, "host", "localhost"),
                port=getattr(redis_config, "port", 6379),
                db=getattr(redis_config, "db", 0),
                password=getattr(redis_config, "password", None),
                decode_responses=True,
            )
        else:
            logger.warning(
                "Idempotency store_backend='redis' selected but no Redis URL or "
                "RedisConfig is available; falling back to durable SQLite."
            )
            return None
        # Verify connectivity up front so an unreachable Redis fails open at
        # build time (surfaced as a degraded fact) rather than on first reserve.
        client.ping()
        return client
    except Exception as e:  # pragma: no cover - construction is defensive
        logger.warning(
            "Failed to build Redis idempotency store, falling back to durable "
            "SQLite: %s",
            e,
        )
        return None


def _sqlite_candidate(path, max_size, ttl_seconds, inflight_lease_seconds=_DEFAULT_INFLIGHT_LEASE_SECONDS):
    """Build without publishing health: a gateway reload may discard this result."""
    try:
        return SqliteIdempotencyStore(
            path or hook_db_path(), max_size=max_size, ttl_seconds=ttl_seconds,
            inflight_lease_seconds=inflight_lease_seconds,
        )
    except Exception as exc:
        from praisonaiagents.gateway import InMemoryIdempotencyStore

        logger.warning("Could not open SQLite inbound deduplication store: %s", exc)
        return InMemoryIdempotencyStore(max_entries=max_size, ttl_seconds=ttl_seconds)


def _publish_sqlite_health(store) -> None:
    from ._session import clear_durability_degraded, record_durability_degraded

    if isinstance(store, SqliteIdempotencyStore):
        clear_durability_degraded("idempotency")
    else:
        # Keep filesystem paths and other exception details out of health().
        record_durability_degraded(
            "idempotency", reason="durable idempotency store unavailable (running in-memory)",
        )


def build_idempotency_store(
    backend: Union[str, None] = None,
    *,
    path: Union[str, Path, None] = None,
    max_size: int = _DEFAULT_MAX_SIZE,
    ttl_seconds: float = _DEFAULT_TTL_SECONDS,
    inflight_lease_seconds: float = _DEFAULT_INFLIGHT_LEASE_SECONDS,
    redis_config=None,
    redis_url: Union[str, None] = None,
):
    """Build an idempotency store for the given ``backend``.

    Durable by default (Issue #4339): when ``backend`` is unset (``None``) a
    durable :class:`SqliteIdempotencyStore` is chosen so an out-of-box gateway
    survives a restart within a provider's retry window rather than silently
    re-processing a redelivered webhook. ``"memory"`` stays available as an
    **explicit** opt-in for tests / ephemeral runs, and ``"sqlite"`` forces the
    durable store. ``"redis"`` selects the cluster-wide
    :class:`RedisIdempotencyStore` (Issue #5154) so a webhook fanned to multiple
    replicas is admitted exactly once, reusing the gateway's ``RedisConfig`` (or
    the ``redis_url`` override) exactly as ``build_turn_lock`` does. If the
    durable store genuinely cannot be initialised — or, for ``"redis"``, if
    Redis is unreachable — this records a *durability-degraded* fact (surfaced
    by ``gateway doctor`` / ``gateway status``) and falls back (Redis→durable
    SQLite→in-memory) so inbound delivery keeps working — degradation is
    reported, not silent.
    """
    from praisonaiagents.gateway import InMemoryIdempotencyStore

    def _memory():
        return InMemoryIdempotencyStore(
            max_entries=max_size, ttl_seconds=ttl_seconds
        )

    def _sqlite():
        """Build the durable SQLite store, returning ``(store, durable)``.

        ``durable`` is ``True`` when the SQLite store came up, ``False`` when it
        could not be initialised and this fell back to the in-memory store (and
        recorded the more severe ``running in-memory`` degraded fact). Callers
        that layer their own degraded fact (e.g. the redis fallback) must not
        overwrite that in-memory fact when ``durable`` is ``False``.
        """
        store = _sqlite_candidate(path, max_size, ttl_seconds, inflight_lease_seconds)
        _publish_sqlite_health(store)
        return store, isinstance(store, SqliteIdempotencyStore)

    # ``None`` means "no explicit choice" → durable by default. ``"memory"``
    # must be asked for; only then do we run non-durably by intent.
    if backend is None:
        backend = "sqlite"
    backend = (backend or "memory").lower()
    if backend == "memory":
        return _memory()
    if backend == "sqlite":
        store, _durable = _sqlite()
        return store
    if backend == "redis":
        # Cross-replica exactly-once admission (Issue #5154). Try the real
        # cluster-wide store first; only if Redis is unreachable / the package
        # is missing do we fall back — and never *silently*: the operator asked
        # for cross-replica dedup and would otherwise see a green health surface
        # while duplicate deliveries run the same turn twice (the "silent
        # failure > crash" trap, #4768). So on fallback we mirror the
        # SQLite-failure path and record the degraded fact.
        client = _build_redis_client(redis_config, redis_url)
        if client is not None:
            prefix = (
                getattr(redis_config, "prefix", "praison:")
                if redis_config is not None
                else "praison:"
            )
            store = RedisIdempotencyStore(
                client,
                prefix=f"{prefix}hookidem:",
                ttl_seconds=ttl_seconds,
                inflight_lease_seconds=inflight_lease_seconds,
            )
            # Cross-replica dedup is now active: clear any prior idempotency
            # degradation so a recovered gateway stops reporting a downgrade.
            from ._session import clear_durability_degraded

            clear_durability_degraded("idempotency")
            return store
        logger.warning(
            "Idempotency store_backend='redis' selected but Redis is "
            "unavailable; inbound dedup falls back per-replica (durable SQLite). "
            "A message delivered to multiple replicas that do not share the "
            "state file may be processed more than once until Redis recovers."
        )
        # Build the SQLite fallback first: its success path clears any prior
        # idempotency degradation, so we must record the redis-unavailable fact
        # *after* it, or the just-recorded fact would be cleared immediately.
        store, durable = _sqlite()
        if durable:
            # SQLite came up: dedup is durable (cross-restart, and cross-replica
            # with a shared state file) but still not the requested cross-replica
            # Redis backend — record the per-replica downgrade.
            from ._session import record_durability_degraded

            record_durability_degraded(
                "idempotency",
                reason="redis idempotency backend not available (running per-replica)",
            )
        # If SQLite *also* failed, ``_sqlite()`` already recorded the more severe
        # "running in-memory" fact (dedup is process-local and lost on restart).
        # Do NOT overwrite it with the milder "per-replica" reason, which would
        # mask the loss of restart durability from health / gateway status (#4768).
        return store
    logger.debug(
        "Idempotency store_backend %r not available; using in-memory default",
        backend,
    )
    return _memory()
