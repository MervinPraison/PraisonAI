"""
Inbound Dead-Letter Queue (N4) for PraisonAI bot adapters.

When ``BotSessionManager.chat()`` raises (LLM 5xx, transient timeout,
provider rate-limit, etc.) the user message is normally lost. This
module persists those failed inbound messages so an operator can
inspect, retry, or purge them later.

Design constraints (per PraisonAI principles):
  - Wrapper-only — heavy code stays out of the core SDK.
  - Lazy: ``sqlite3`` is stdlib so no extra dependency.
  - Default OFF — ``BotSessionManager`` works exactly as before unless
    a ``dlq=InboundDLQ(...)`` is passed.
  - Bounded: TTL + ``max_size`` prevent unbounded disk growth.
  - Thread-safe: a per-instance ``threading.Lock`` guards SQLite writes
    (sqlite3 connections are not thread-safe by default).
  - Reuses ``_resilience.BackoffPolicy`` for retry timing on replay.

Storage schema::

    entries(id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL,
            platform TEXT, user_id TEXT, prompt TEXT,
            chat_id TEXT, thread_id TEXT, user_name TEXT,
            error TEXT,
            attempts INTEGER DEFAULT 0)

Public API:
  - ``InboundDLQ(path, *, max_size=10_000, ttl_seconds=7*86400)``
  - ``enqueue(platform, user_id, prompt, error, ...)``
  - ``size()`` / ``list(limit=100)`` / ``purge()``
  - ``evict_expired()``
  - ``replay(handler)`` — async, drops entries handler returns ``True`` for.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Awaitable, Callable, Generic, List, Optional, Sequence, Type, TypeVar, Union

logger = logging.getLogger(__name__)


# 7 days default — long enough for ops to notice and act, short enough
# not to blow up disk on chronic LLM failures.
_DEFAULT_TTL_SECONDS = 7 * 86400
_DEFAULT_MAX_SIZE = 10_000

# Starts a reply that is sent again after a restart.
RECOVERED_NOTE = "\u267b\ufe0f Recovered after restart — this reply may be a duplicate.\n\n"

# Current and legacy lost-message restart notices sent after an unexpected stop.
LOST_MESSAGE_NOTICE = (
    "I was restarted before I could answer your message. Please send it again. "
    "Check first whether part of it was already done."
)
_RESTART_NOTICE_TEXTS: tuple[str, ...] = (
    LOST_MESSAGE_NOTICE,
    "I was restarted before I could answer your message. Please send it again.",
)

@dataclass
class _ActiveRedelivery:
    """Task-scoped state for an in-flight ``OutboundDLQ.redeliver()`` entry."""

    dlq: "OutboundDLQ"
    entry_id: int
    platform: str
    channel_id: str
    thread_id: str
    sig: tuple[str, str, str, str]
    reply_text: str = ""


# Active in-flight redelivery context for the current coroutine task.
# Scopes nested chunk/remainder updates and park suppression to the exact
# redelivering task while isolating concurrent redeliveries and letting
# unrelated sends create their own DLQ rows.
_ACTIVE_REDELIVERY: contextvars.ContextVar[Optional[_ActiveRedelivery]] = (
    contextvars.ContextVar("_active_dlq_redelivery", default=None)
)

# (file, row id) of the outbound rows this process is sending. Shared, because
# two bots can open the same file.
_sending: set[tuple[str, int]] = set()
_sending_lock = threading.Lock()
# A row of another running process counts as being sent for this long after its
# last attempt or wait. After that its pid may belong to an unrelated program.
_OWNER_TRUST_SECONDS = 600

_EntryT = TypeVar("_EntryT")


@dataclass(frozen=True)
class DLQEntry:
    """A single failed inbound message awaiting replay."""

    id: int
    ts: float
    platform: str
    user_id: str
    prompt: str
    chat_id: str
    thread_id: str
    user_name: str
    error: str
    attempts: int
    # JSON ``_AdmittedTurn`` frozen at admission (Issue #7159); "" for legacy
    # entries. Replay with ``_AdmittedTurn.from_dict(json.loads(...))``.
    authority: str = ""


def enqueue_inbound(dlq: Any, *, authority: str = "", **fields: Any) -> Any:
    """Enqueue on ``dlq``, passing ``authority`` only if it accepts it.

    Custom duck-typed DLQs predating Issue #7159 keep working unchanged.
    """
    if authority:
        import inspect

        try:
            params = inspect.signature(dlq.enqueue).parameters.values()
        except (TypeError, ValueError):
            params = ()
        params = list(params)
        if any(p.name == "authority" for p in params):
            return dlq.enqueue(authority=authority, **fields)
        if not params or any(p.kind is p.VAR_KEYWORD for p in params):
            try:  # cannot tell from the signature; try, then fall back
                return dlq.enqueue(authority=authority, **fields)
            except TypeError as e:
                if "authority" not in str(e):
                    raise
        logger.debug("DLQ %r does not accept authority; storing without it", dlq)
    return dlq.enqueue(**fields)


# Replay handler signature: takes an entry, returns True on success
# (entry will be deleted) or False to keep it for later retry.
ReplayHandler = Callable[[DLQEntry], Awaitable[bool]]


class _DeadLetterStore(Generic[_EntryT]):
    """Housekeeping of a dead-letter table; subclasses own its schema and enqueue."""

    _table: str
    _columns: str
    _entry: Type[_EntryT]

    def __init__(
        self,
        path: Union[str, Path],
        *,
        max_size: int = _DEFAULT_MAX_SIZE,
        ttl_seconds: int = _DEFAULT_TTL_SECONDS,
    ) -> None:
        self.path = Path(path).expanduser()
        self.max_size = int(max_size)
        self.ttl_seconds = int(ttl_seconds)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def purge(self) -> int:
        """Delete all entries. Returns count removed."""
        with self._lock, self._connect() as conn:
            n = conn.execute(f"SELECT COUNT(*) FROM {self._table}").fetchone()[0]
            conn.execute(f"DELETE FROM {self._table}")
            return int(n)

    def evict_expired(self) -> int:
        """Drop entries older than ``ttl_seconds``. Returns count removed."""
        with self._lock, self._connect() as conn:
            return self._evict_expired_locked(conn)

    def _evict_expired_locked(self, conn: sqlite3.Connection) -> int:
        cutoff = time.time() - self.ttl_seconds
        cur = conn.execute(f"DELETE FROM {self._table} WHERE ts <= ?", (cutoff,))
        return int(cur.rowcount or 0)

    def _evict_overflow_locked(self, conn: sqlite3.Connection) -> int:
        n = conn.execute(f"SELECT COUNT(*) FROM {self._table}").fetchone()[0]
        if n <= self.max_size:
            return 0
        excess = n - self.max_size
        cur = conn.execute(
            f"DELETE FROM {self._table} WHERE id IN "
            f"(SELECT id FROM {self._table} ORDER BY ts ASC LIMIT ?)",
            (excess,),
        )
        return int(cur.rowcount or 0)

    def size(self) -> int:
        with self._lock, self._connect() as conn:
            return int(conn.execute(f"SELECT COUNT(*) FROM {self._table}").fetchone()[0])

    def _select(self, order: str, limit: int) -> List[_EntryT]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT {self._columns} FROM {self._table} ORDER BY ts {order} LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._entry(*r) for r in rows]

    def list(self, limit: int = 100) -> List[_EntryT]:
        """Return up to ``limit`` entries, newest first."""
        return self._select("DESC", limit)

    def _list_oldest_first(self, limit: int = 100) -> List[_EntryT]:
        """Return up to ``limit`` entries, oldest first for replay."""
        return self._select("ASC", limit)

    def _delete(self, entry_id: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(f"DELETE FROM {self._table} WHERE id = ?", (entry_id,))

    def _increment_attempts(self, entry_id: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                f"UPDATE {self._table} SET attempts = attempts + 1 WHERE id = ?",
                (entry_id,),
            )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(path={str(self.path)!r}, "
            f"size={self.size()}, "
            f"max_size={self.max_size}, ttl={self.ttl_seconds}s)"
        )


class InboundDLQ(_DeadLetterStore[DLQEntry]):
    """SQLite-backed dead-letter queue for failed inbound bot messages.

    Args:
        path: SQLite file path. Created if missing; parent dirs created.
        max_size: Maximum entries kept; oldest evicted when exceeded.
        ttl_seconds: Entries older than this are evicted on the next
            ``enqueue()`` or ``evict_expired()`` call.

    Example::

        from praisonai_bot.bots import InboundDLQ, BotSessionManager
        from praisonai_bot.bots._turn_outcome import may_repeat

        dlq = InboundDLQ(path="~/.praisonai/dlq.sqlite")
        mgr = BotSessionManager(platform="telegram", dlq=dlq)

        # Later, an admin replays:
        async def my_handler(entry):
            try:
                await mgr.chat(agent, entry.user_id, entry.prompt)
                return True
            except Exception as exc:
                return not may_repeat(exc)  # keep it, unless a tool has run
        await dlq.replay(my_handler)
    """

    _table = "entries"
    _columns = (
        "id, ts, platform, user_id, prompt, chat_id, thread_id, user_name, "
        "error, attempts, COALESCE(authority, '')"
    )
    _entry = DLQEntry

    # ── Schema ──────────────────────────────────────────────────────
    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    platform TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    chat_id TEXT DEFAULT '',
                    thread_id TEXT DEFAULT '',
                    user_name TEXT DEFAULT '',
                    error TEXT DEFAULT '',
                    attempts INTEGER DEFAULT 0,
                    authority TEXT DEFAULT ''
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ts ON entries(ts)")
            cols = {r[1] for r in conn.execute("PRAGMA table_info(entries)")}
            if "authority" not in cols:  # migrate pre-#7159 databases
                try:
                    conn.execute("ALTER TABLE entries ADD COLUMN authority TEXT DEFAULT ''")
                except sqlite3.OperationalError as e:  # another process migrated first
                    if "duplicate column" not in str(e).lower():
                        raise

    # ── Mutations ───────────────────────────────────────────────────
    def enqueue(
        self,
        *,
        platform: str,
        user_id: str,
        prompt: str,
        error: str,
        chat_id: str = "",
        thread_id: str = "",
        user_name: str = "",
        authority: str = "",
    ) -> int:
        """Persist a failed inbound message. Returns its row id.

        Runs ``evict_expired`` and ``_evict_overflow`` as side-effects so
        TTL and ``max_size`` invariants are kept tight without a
        background sweeper.
        """
        with self._lock, self._connect() as conn:
            try:
                conn.execute("BEGIN IMMEDIATE")
                self._evict_expired_locked(conn)
                cur = conn.execute(
                    """
                    INSERT INTO entries(ts, platform, user_id, prompt,
                                        chat_id, thread_id, user_name, error,
                                        authority)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        time.time(), platform, user_id, prompt,
                        chat_id, thread_id, user_name, error, authority or "",
                    ),
                )
                self._evict_overflow_locked(conn)
                conn.commit()
                return int(cur.lastrowid)
            except Exception:
                conn.rollback()
                raise

    # ── Replay ──────────────────────────────────────────────────────
    async def replay(
        self,
        handler: ReplayHandler,
        *,
        limit: Optional[int] = None,
    ) -> tuple[int, int]:
        """Re-deliver entries via ``handler``.

        ``handler(entry)`` must return ``True`` on success (entry is
        deleted) or ``False`` to keep the entry for later. Exceptions
        from the handler are caught and treated as ``False`` (entry is
        kept and ``attempts`` incremented).

        Returns ``(succeeded, failed)`` counts.
        """
        # Fetch entries oldest-first for correct replay order
        entries = self._list_oldest_first(limit=limit if limit is not None else self.max_size)
        succeeded = failed = 0
        for entry in entries:
            try:
                ok = await handler(entry)
            except Exception as e:  # pragma: no cover — defensive
                logger.warning("DLQ replay handler raised: %s", e)
                ok = False
            if ok:
                self._delete(entry.id)
                succeeded += 1
            else:
                self._increment_attempts(entry.id)
                failed += 1
        return succeeded, failed


@dataclass(frozen=True)
class OutboundDLQEntry:
    """A single failed outbound message awaiting replay."""

    id: int
    ts: float
    platform: str
    channel_id: str
    reply_text: str
    thread_id: str
    reply_to: str
    error: str
    attempts: int


class OutboundDLQ(_DeadLetterStore[OutboundDLQEntry]):
    """SQLite-backed store for outbound bot messages that are not delivered yet.

    When a bot fails to send a response after exhausting retries (due to
    platform errors, rate limits, etc.), this queue preserves the message
    for later replay. This ensures expensive LLM work is never wasted.
    With ``begin_outbound()`` a message is also stored while it is being sent,
    so it outlives a killed process.

    Args:
        path: SQLite file path. Created if missing; parent dirs created.
        max_size: Maximum entries kept; oldest evicted when exceeded.
        ttl_seconds: Entries older than this are evicted when the next one
            is stored, or by ``evict_expired()``.

    Example::

        from praisonai_bot.bots import OutboundDLQ

        dlq = OutboundDLQ(path="~/.praisonai/outbound_dlq.sqlite")

        # In bot adapter, after retries exhausted:
        await dlq.enqueue_outbound(
            platform="telegram",
            channel_id=chat_id,
            reply_text=response,
            error="HTTP 503: Service Unavailable"
        )

        # Later, an admin replays:
        async def replay_handler(entry):
            try:
                await bot.send_message(entry.channel_id, entry.reply_text)
                return True
            except Exception:
                return False
        await dlq.replay(replay_handler)
    """

    _table = "outbound_entries"
    _columns = (
        "id, ts, platform, channel_id, reply_text, thread_id, reply_to, error, attempts"
    )
    _entry = OutboundDLQEntry

    # Nested-park guard (Issue #3862). While a boot-time drainer redelivers
    # a parked reply through the adapter's normal ``send_message``, a
    # re-failure re-enters ``enqueue_outbound`` via the resilience wrapper
    # and would create a *duplicate* row for the very reply ``replay`` is
    # already keeping + re-attempting. State lives in ``_ACTIVE_REDELIVERY``
    # (task-scoped ContextVar) so concurrent ``redeliver()`` calls on the same
    # ``OutboundDLQ`` instance are isolated per asyncio task.
    @property
    def _redelivering(self) -> Optional[tuple[str, str, str, str]]:
        """In-flight redelivery signature for the current task, or ``None``."""
        active = _ACTIVE_REDELIVERY.get()
        if active is not None and active.dlq is self:
            return active.sig
        return None

    def __init__(self, path: Union[str, Path], *, account: str = "", **limits: int) -> None:
        # Bots of one platform share the default file; each resends its own replies.
        self.account = account
        # An own thread: the default pool can be full of agent turns that wait
        # for a send. Only one, so replies are sent in the order they came.
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="outbound-store")
        super().__init__(path, **limits)

    @staticmethod
    def _park_signature(
        platform: str, channel_id: str, reply_text: str, thread_id: str, reply_to: str,
    ) -> tuple[str, str, str, str]:
        # error/ts are intentionally excluded: the same obligation re-parks with
        # a fresh error string and time on each failed redelivery attempt. So is
        # the note that the gateway puts before a redelivered reply.
        return (
            platform, channel_id, reply_text.removeprefix(RECOVERED_NOTE), f"{thread_id}\x00{reply_to}",
        )

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS outbound_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    platform TEXT NOT NULL,
                    channel_id TEXT NOT NULL,
                    reply_text TEXT NOT NULL,
                    thread_id TEXT DEFAULT '',
                    reply_to TEXT DEFAULT '',
                    error TEXT DEFAULT '',
                    attempts INTEGER DEFAULT 0,
                    owner_pid INTEGER DEFAULT 0,
                    owner_until REAL DEFAULT 0,
                    account TEXT DEFAULT ''
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_outbound_ts ON outbound_entries(ts)")
            cols = {r[1] for r in conn.execute("PRAGMA table_info(outbound_entries)")}
            for name, kind in (
                ("owner_pid", "INTEGER DEFAULT 0"), ("owner_until", "REAL DEFAULT 0"),
                ("account", "TEXT DEFAULT ''"),
            ):
                if name in cols:
                    continue
                try:  # migrate databases of earlier versions
                    conn.execute(f"ALTER TABLE outbound_entries ADD COLUMN {name} {kind}")
                except sqlite3.OperationalError as e:  # another process migrated first
                    if "duplicate column" not in str(e).lower():
                        raise

    def _list_oldest_first(self, limit: int = 100) -> List[OutboundDLQEntry]:
        """The replies of this account, and those stored without one, oldest first."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT {self._columns} FROM {self._table} WHERE account IN ('', ?) "
                "ORDER BY ts LIMIT ?",
                (self.account, int(limit)),
            ).fetchall()
        return [self._entry(*r) for r in rows]

    def _key(self, row_id: int) -> tuple[str, int]:
        return (str(self.path.resolve()), row_id)

    def _has_parked(
        self,
        platform: str,
        channel_id: str,
        reply_text: Union[str, Sequence[str]],
        thread_id: str,
        reply_to: str,
    ) -> bool:
        """Check whether this account has a durable record for the exact reply.

        When ``reply_text`` is a known restart-notice wording (or a sequence of
        candidate texts), matches any wording in ``_RESTART_NOTICE_TEXTS`` (or
        the supplied candidates) so notices parked before a wording update are
        still recognized and never sent twice.
        """
        if isinstance(reply_text, str):
            candidates: tuple[str, ...] = (
                _RESTART_NOTICE_TEXTS if reply_text in _RESTART_NOTICE_TEXTS else (reply_text,)
            )
        else:
            candidates = tuple(reply_text)
        if not candidates:
            return False
        placeholders = ",".join("?" * len(candidates))
        with self._lock, self._connect() as conn:
            return conn.execute(
                f"""SELECT 1 FROM outbound_entries
                   WHERE account IN ('', ?) AND platform = ? AND channel_id = ?
                     AND reply_text IN ({placeholders})
                     AND COALESCE(thread_id, '') = ? AND COALESCE(reply_to, '') = ?
                     AND ts > ?
                   LIMIT 1""",
                (self.account, platform, channel_id, *candidates,
                 thread_id or '', reply_to or '', time.time() - self.ttl_seconds),
            ).fetchone() is not None

    def _update_entry_payload_sync(
        self, entry_id: int, reply_text: str, reply_to: str
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE outbound_entries SET reply_text = ?, reply_to = ? WHERE id = ?",
                (reply_text, reply_to, entry_id),
            )
            conn.commit()

    def _active_redelivery_id(
        self, platform: str, channel_id: str, thread_id: str = ""
    ) -> Optional[int]:
        """Return the claimed entry id if this task is redelivering to the same target."""
        active = _ACTIVE_REDELIVERY.get()
        if (
            active is not None
            and active.dlq is self
            and (str(platform), str(channel_id), str(thread_id or ""))
            == (active.platform, active.channel_id, active.thread_id)
        ):
            return active.entry_id
        return None

    def _active_redelivery_text(self, entry_id: int) -> Optional[str]:
        """Return the latest stored text for the current task's claimed entry."""
        active = _ACTIVE_REDELIVERY.get()
        if active is not None and active.dlq is self and active.entry_id == entry_id:
            return active.reply_text
        return None

    async def _advance_active_redelivery(
        self, entry_id: int, remaining_text: str, reply_to: str = ""
    ) -> None:
        """Update the claimed redelivery row in place to the remaining unsent text."""
        await asyncio.shield(
            asyncio.get_running_loop().run_in_executor(
                self._thread,
                self._update_entry_payload_sync,
                entry_id,
                remaining_text,
                reply_to,
            )
        )
        active = _ACTIVE_REDELIVERY.get()
        if active is not None and active.dlq is self and active.entry_id == entry_id:
            active.reply_text = remaining_text
            active.sig = self._park_signature(
                active.platform,
                active.channel_id,
                remaining_text,
                active.thread_id,
                reply_to,
            )

    async def _suppress_nested_redelivery(
        self,
        platform: str,
        channel_id: str,
        reply_text: str,
        thread_id: str,
        reply_to: str,
    ) -> bool:
        """Return True if this call is a nested send/park of an active ``redeliver()`` row.

        When a chunked adapter advances to chunk ``idx > 0`` with a shorter
        ``remainder`` (and cleared ``reply_to``), update the claimed DLQ row
        in place so a failure on chunk ``idx`` keeps a single row holding only
        the unsent suffix instead of creating a duplicate row.
        """
        active = _ACTIVE_REDELIVERY.get()
        if active is None or active.dlq is not self:
            return False
        sig = self._park_signature(platform, channel_id, reply_text, thread_id, reply_to)
        if active.sig == sig:
            return True
        if (str(platform), str(channel_id), str(thread_id or "")) == (
            active.platform,
            active.channel_id,
            active.thread_id,
        ):
            await self._advance_active_redelivery(active.entry_id, reply_text, reply_to)
            return True
        return False

    async def begin_outbound(
        self,
        *,
        platform: str,
        channel_id: str,
        reply_text: str,
        thread_id: str = "",
        reply_to: str = "",
    ) -> int:
        """Store a reply before its first send. Returns its row id.

        :meth:`replay` leaves the row alone while this process sends it. End
        with :meth:`finish_outbound` or :meth:`release_outbound`; if the process
        dies first, the next start sends the reply again.

        Returns ``-1`` without a row for the nested send of a redelivery, whose
        row :meth:`redeliver` already keeps (see :meth:`enqueue_outbound`).
        """
        if await self._suppress_nested_redelivery(
            platform, channel_id, reply_text, thread_id, reply_to
        ):
            return -1
        insert = asyncio.get_running_loop().run_in_executor(self._thread, partial(
            self._enqueue_outbound_sync, platform=platform, channel_id=channel_id,
            reply_text=reply_text, error="", thread_id=thread_id, reply_to=reply_to,
            owner_pid=os.getpid(),
        ))
        try:
            return await asyncio.shield(insert)
        except asyncio.CancelledError:
            # The caller never learns the row id, so nobody else can release it.
            try:
                row_id = await asyncio.shield(insert)
                await self.release_outbound(row_id, "Cancelled before the send")
            except Exception as e:  # noqa: BLE001 — the cancellation must go on
                logger.warning("Could not release a reply cancelled before its send: %s", e)
            raise

    async def extend_outbound(self, row_id: int, seconds: float) -> None:
        """Keep the row of a reply whose next attempt comes in ``seconds``."""
        await asyncio.shield(asyncio.get_running_loop().run_in_executor(
            self._thread, self._extend_sync, row_id, seconds))

    async def finish_outbound(self, row_id: int) -> None:
        """Delete the row of a reply that was sent."""
        # Shielded: a caller cancelled now must not leave a sent reply stored.
        await asyncio.shield(asyncio.get_running_loop().run_in_executor(
            self._thread, self._finish_sync, row_id))

    async def release_outbound(self, row_id: int, error: str) -> None:
        """Keep the row of a reply that was not sent, with its error, for :meth:`replay`."""
        await asyncio.shield(asyncio.get_running_loop().run_in_executor(
            self._thread, self._release_sync, row_id, error))

    def _finish_sync(self, row_id: int) -> None:
        # If the delete fails the key stays, so this process does not resend it.
        self._delete(row_id)
        _sending.discard(self._key(row_id))

    def _extend_sync(self, row_id: int, seconds: float) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE outbound_entries SET owner_until = ? WHERE id = ?",
                (time.time() + seconds + _OWNER_TRUST_SECONDS, row_id),
            )

    def _release_sync(self, row_id: int, error: str) -> None:
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    "UPDATE outbound_entries SET owner_pid = 0, error = ? WHERE id = ?",
                    (error, row_id),
                )
        finally:
            _sending.discard(self._key(row_id))

    def _claim(self, row_id: int) -> bool:
        """Reserve a row for a resend; ``False`` if it is being sent or gone."""
        key = self._key(row_id)
        with _sending_lock:
            if key in _sending:
                return False
            _sending.add(key)
        claimed = False
        try:
            # Read again: the row may have been sent since it was listed.
            with self._lock, self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")  # one process at a time reads and takes the row
                row = conn.execute(
                    "SELECT owner_until, COALESCE(owner_pid, 0) FROM outbound_entries WHERE id = ?", (row_id,)
                ).fetchone()
                if row is not None and not self._sent_by_another_process(*row):
                    conn.execute(
                        "UPDATE outbound_entries SET owner_pid = ?, owner_until = ? WHERE id = ?",
                        (os.getpid(), time.time() + _OWNER_TRUST_SECONDS, row_id),
                    )
                    claimed = True
        finally:
            if not claimed:
                _sending.discard(key)
        return claimed

    def _increment_attempts(self, entry_id: int) -> None:
        """Count a failed resend and give the row up, so another process can take it."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE outbound_entries SET attempts = attempts + 1, owner_pid = 0 WHERE id = ?",
                (entry_id,),
            )

    @staticmethod
    def _sent_by_another_process(owner_until: float, owner_pid: int) -> bool:
        # Our own pid is a leftover here: containers reuse pids, and a row that
        # this process is sending is in ``_sending``.
        if owner_pid in (0, os.getpid()) or time.time() >= owner_until:
            return False
        from ..gateway.port_utils import is_process_running

        return is_process_running(owner_pid)

    async def enqueue_outbound(
        self,
        *,
        platform: str,
        channel_id: str,
        reply_text: str,
        error: str,
        thread_id: str = "",
        reply_to: str = "",
    ) -> int:
        """Persist a failed outbound message. Returns its row id.

        Returns ``-1`` without inserting **only** when this call is the nested
        re-park of the exact reply a boot-time drainer is currently
        redelivering (Issue #3862) — that reply's original row is already kept +
        re-attempted by :meth:`redeliver`, so a second row would duplicate it.
        Any other failed reply (a genuinely new obligation) is always persisted,
        even concurrently with a drain, preserving the durable-outbound
        contract.
        """
        if await self._suppress_nested_redelivery(
            platform, channel_id, reply_text, thread_id, reply_to
        ):
            return -1
        # Run synchronous SQLite operations in thread pool to avoid blocking
        return await asyncio.to_thread(
            self._enqueue_outbound_sync,
            platform=platform,
            channel_id=channel_id,
            reply_text=reply_text,
            error=error,
            thread_id=thread_id,
            reply_to=reply_to,
        )

    def _enqueue_outbound_sync(
        self,
        *,
        platform: str,
        channel_id: str,
        reply_text: str,
        error: str,
        thread_id: str = "",
        reply_to: str = "",
        owner_pid: int = 0,
    ) -> int:
        """Synchronous version of enqueue_outbound for thread pool execution."""
        key = None
        with self._lock, self._connect() as conn:
            try:
                conn.execute("BEGIN IMMEDIATE")
                self._evict_expired_locked(conn)
                cur = conn.execute(
                    """
                    INSERT INTO outbound_entries(ts, platform, channel_id, reply_text,
                                                 thread_id, reply_to, error, owner_pid,
                                                 owner_until, account)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        time.time(), platform, channel_id, reply_text,
                        thread_id, reply_to, error, owner_pid,
                        time.time() + _OWNER_TRUST_SECONDS if owner_pid else 0, self.account,
                    ),
                )
                self._evict_overflow_locked(conn)
                if owner_pid:  # before the commit, or a replay could take the row for a leftover
                    key = self._key(int(cur.lastrowid))
                    _sending.add(key)
                conn.commit()
                return int(cur.lastrowid)
            except Exception:
                _sending.discard(key)  # before the rollback, which frees the row id
                conn.rollback()
                raise

    async def replay(
        self,
        handler: Callable[[OutboundDLQEntry], Awaitable[bool]],
        *,
        limit: int = 100,
    ) -> int:
        """Replay up to ``limit`` entries through ``handler``.

        Calls ``handler(entry)`` for each; if it returns ``True``,
        the entry is deleted. Otherwise increments ``attempts`` for retry.
        Entries that are being sent right now are skipped.

        Returns the number of successfully replayed (deleted) entries.
        """
        entries = self._list_oldest_first(limit)
        success_count = 0

        for entry in entries:
            if not self._claim(entry.id):
                continue
            try:
                success = await handler(entry)
                if success:
                    self._delete_entry(entry.id)
                    success_count += 1
                else:
                    self._increment_attempts(entry.id)
            except Exception as e:
                logger.warning(f"Replay handler error for entry {entry.id}: {e}")
                self._increment_attempts(entry.id)
            finally:
                _sending.discard(self._key(entry.id))

        return success_count

    async def redeliver(
        self,
        send: Callable[[OutboundDLQEntry], Awaitable[Any]],
        *,
        limit: int = 100,
        prepare: Optional[Callable[[str], str]] = None,
    ) -> int:
        """Boot-time drain of parked replies through ``send`` (Issue #3862).

        This is the outbound counterpart to ``InboundJournal.replay()``: the
        reply path is already durable-by-default (permanent/exhausted failures
        are parked here), but nothing re-drove those parked replies on start,
        so a reply the user is waiting for sat until an operator manually
        called :meth:`replay`. ``redeliver`` closes that gap symmetric with the
        inbound boot sweep.

        ``send(entry)`` performs the raw channel send (typically the adapter's
        own ``send_message``); a successful redelivery deletes the entry, a
        failure keeps it and increments ``attempts`` (bounded by the same TTL /
        ``max_size`` invariants). Only the *in-flight* entry's nested re-park is
        suppressed (see :meth:`enqueue_outbound`) so a re-failed send does not
        double-park **while** a genuinely-new reply that fails concurrently is
        still persisted.

        ``prepare`` changes the text before it is sent, for example to add a
        note. Do it here and not in ``send``: a failed send parks the text that
        it tried, and only a text known here is recognised as the same reply.

        Returns the number of successfully redelivered (deleted) entries.
        """
        return await self.replay(
            lambda entry: self._redeliver_one(send, entry, prepare),
            limit=limit,
        )

    async def _redeliver_one(
        self,
        send: Callable[[OutboundDLQEntry], Awaitable[Any]],
        entry: OutboundDLQEntry,
        prepare: Optional[Callable[[str], str]] = None,
    ) -> bool:
        if prepare is not None:
            entry = replace(entry, reply_text=prepare(entry.reply_text))
        # Scope the nested-park suppression to *this* task and entry only, so a
        # re-failed redelivery keeps its single row while concurrent
        # redeliveries or unrelated failures remain isolated (Issue #3862).
        initial_sig = self._park_signature(
            entry.platform, entry.channel_id, entry.reply_text,
            entry.thread_id, entry.reply_to,
        )
        token = _ACTIVE_REDELIVERY.set(
            _ActiveRedelivery(
                dlq=self,
                entry_id=entry.id,
                platform=str(entry.platform or ""),
                channel_id=str(entry.channel_id or ""),
                thread_id=str(entry.thread_id or ""),
                sig=initial_sig,
                reply_text=entry.reply_text,
            )
        )
        try:
            await send(entry)
            return True
        except Exception as e:  # noqa: BLE001 — keep the entry for a later boot
            logger.warning(
                "Outbound crash-recovery: redelivery of parked %s reply failed "
                "(kept for retry): %s",
                entry.platform or "bot",
                e,
            )
            return False
        finally:
            _ACTIVE_REDELIVERY.reset(token)

    _delete_entry = _DeadLetterStore._delete


__all__ = ["InboundDLQ", "DLQEntry", "ReplayHandler", "OutboundDLQ", "OutboundDLQEntry"]
