"""
Outbound Message Queue for PraisonAI bot adapters.

Provides durable outbound message delivery with persistence, deduplication,
and retry mechanisms to ensure channel replies are never lost during crashes,
network failures, or restarts.

Design constraints (per PraisonAI principles):
  - Wrapper-only — heavy implementation stays out of core SDK
  - Lazy: sqlite3 is stdlib so no extra dependency
  - Optional: Adapters work exactly as before unless outbox is provided
  - Bounded: TTL + max_size prevent unbounded disk growth
  - Thread-safe: per-instance threading.Lock guards SQLite writes
  - Atomic: claim/complete mechanism ensures at-least-once delivery
  - Effectively-once (opt-in): a crash after a message is handed to the channel
    API but before its terminal status is recorded leaves the entry in the
    ``sending`` state. On restart such entries are moved to ``recovered`` rather
    than blindly re-sent. If a ``reconciler`` is supplied to ``drain`` (only
    adapters that declare ``PlatformCapabilities.reconciles_unknown_send`` can),
    it is asked whether the prior attempt actually landed; if so the entry is
    marked ``sent`` without re-dispatch. Without a reconciler, ``recovered``
    entries fall back to at-least-once re-send. Such an unreconciled re-send may
    be a duplicate, so ``drain`` accepts an optional ``recovery_annotator`` that
    labels that copy (e.g. a short "possible duplicate after restart" prefix)
    instead of re-sending it silently.

Storage schema::

    outbound_queue(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts REAL,
        idempotency_key TEXT UNIQUE,
        target TEXT,
        payload TEXT,
        metadata TEXT,
        status TEXT,  -- 'pending', 'sending', 'recovered', 'uncertain', 'sent', 'failed', 'permanent_failure'
        attempts INTEGER DEFAULT 0,
        last_attempt REAL,
        error TEXT,
        sent_at REAL,
        uncertain INTEGER NOT NULL DEFAULT 0
    )

Public API:
  - OutboundQueue(path, *, max_size=50_000, ttl_seconds=7*86400, max_attempts=5,
                  ordering="best_effort")
  - enqueue(idempotency_key, target, payload, metadata, *, lane_key=None) -> str
  - mark_sent(key)
  - mark_failed(key, error, permanent=False)
  - mark_uncertain(key, error)
  - drain(sender, *, reconciler=None) -> (succeeded, failed)
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Tuple, Union

from ._resilience import (
    UNCERTAIN_ERROR_PREFIX,
    BackoffPolicy,
    UncertainDeliveryError,
    compute_backoff,
    is_permanent_target_failure,
    is_recoverable_error,
    server_retry_after,
)

from praisonaiagents.gateway import AttemptAndAgeDeadLetterPolicy

logger = logging.getLogger(__name__)

# 7 days default — long enough for debugging, short enough not to blow up disk
_DEFAULT_TTL_SECONDS = 7 * 86400
_DEFAULT_MAX_SIZE = 50_000
_DEFAULT_MAX_ATTEMPTS = 5
_SEND_CLAIM_SECONDS = 300
# Issue #3519: a recoverable/transient failure must be BOTH attempt-exhausted
# AND at least this old before it is dead-lettered, so a brief channel outage
# no longer permanently drops deliverable messages. 6h ≫ any realistic channel
# incident yet well under the 7-day retention TTL.
_DEFAULT_DEAD_LETTER_MIN_AGE_SECONDS = 6 * 3600


@dataclass(frozen=True)
class OutboundEntry:
    """A queued outbound message."""
    
    id: int
    ts: float
    idempotency_key: str
    target: str
    payload: str
    metadata: str
    status: str
    attempts: int
    last_attempt: Optional[float]
    error: Optional[str]
    sent_at: Optional[float]
    # Durable possible-duplicate marker: true once a send outcome is
    # uncertain. Survives claims, failures, dead-lettering, and manual retry.
    uncertain: bool = False


class OutboundQueue:
    """SQLite-backed outbound message queue for durable bot delivery.
    
    Implements the OutboundDeliveryProtocol from praisonaiagents.
    
    Args:
        path: SQLite file path. Created if missing; parent dirs created.
        max_size: Maximum entries kept; oldest sent entries evicted when exceeded.
        ttl_seconds: Sent entries older than this are evicted.
        max_attempts: Maximum delivery attempts before marking permanent failure.
        backoff: Backoff policy for retries.
        ordering: Per-conversation delivery ordering discipline.
            ``"best_effort"`` (default, backward compatible) drains pending
            entries in global wall-clock order with no per-conversation gate, so
            a later message to a chat can overtake an earlier one that is backing
            off or retrying. ``"strict"`` enforces per-lane FIFO: only the
            earliest non-terminal entry of each lane (``lane_key``, defaulting to
            ``target``) is eligible to send, holding later same-lane entries
            until the head reaches ``sent`` or ``permanent_failure``. Different
            lanes still drain in parallel, so throughput is unaffected.
    
    Example::
    
        from praisonai_bot.bots import OutboundQueue, TelegramAdapter
        
        outbox = OutboundQueue(path="~/.praisonai/state/outbox.sqlite")
        adapter = TelegramAdapter(token="...")
        
        # In message handler:
        key = await outbox.enqueue("msg-123", f"telegram:{chat_id}", {"text": response})
        try:
            await adapter.send_message(chat_id, response)
            await outbox.mark_sent(key)
        except Exception as e:
            permanent = not is_recoverable_error(e, "telegram")
            await outbox.mark_failed(key, str(e), permanent)
        
        # On startup:
        async def deliver(target: str, payload: Dict[str, Any]) -> bool:
            try:
                chat_id = target.split(":")[1]
                await adapter.send_message(chat_id, payload["text"])
                return True
            except Exception as e:
                if not is_recoverable_error(e, "telegram"):
                    raise  # Will mark as permanent failure
                return False
        
        await outbox.drain(deliver)
    """
    
    def __init__(
        self,
        path: Union[str, Path],
        *,
        max_size: int = _DEFAULT_MAX_SIZE,
        ttl_seconds: int = _DEFAULT_TTL_SECONDS,
        max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
        backoff: Optional[BackoffPolicy] = None,
        ordering: Literal["strict", "best_effort"] = "best_effort",
        dead_letter_min_age: float = _DEFAULT_DEAD_LETTER_MIN_AGE_SECONDS,
        dead_letter_policy: Optional[Any] = None,
        read_only: bool = False,
    ) -> None:
        # Operator CLI opens (``list``/``stats``/``retry``/``purge``) must NEVER
        # run crash recovery on a live database: flipping in-flight ``sending`` rows to
        # ``recovered`` while the owning gateway is mid-send lets a later drain
        # re-claim and duplicate a message. ``read_only=True`` opens the store
        # for reads without the ``sending``→``recovered`` migration; targeted
        # ops (``retry``/``purge_entry``) still work but leave in-flight rows
        # untouched.
        self.read_only = bool(read_only)
        self.path = Path(path).expanduser()
        self.max_size = int(max_size)
        self.ttl_seconds = int(ttl_seconds)
        self.max_attempts = int(max_attempts)
        self.backoff = backoff or BackoffPolicy()
        # Issue #3519: dead-letter only when BOTH attempt-exhausted AND old
        # enough, so a transient channel outage no longer drops deliverable
        # traffic. An explicit policy wins; otherwise build the core default.
        self.dead_letter_min_age = max(0.0, float(dead_letter_min_age))
        if dead_letter_policy is not None:
            self._dead_letter_policy = dead_letter_policy
        else:
            self._dead_letter_policy = AttemptAndAgeDeadLetterPolicy(
                max_attempts=self.max_attempts,
                min_age_seconds=self.dead_letter_min_age,
            )
        if ordering not in ("strict", "best_effort"):
            raise ValueError(
                f"ordering must be 'strict' or 'best_effort', got {ordering!r}"
            )
        self.ordering = ordering
        self._lock = threading.Lock()
        self._active_claims: Dict[str, float] = {}  # key -> claim_time
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
    
    # ── Schema ──────────────────────────────────────────────────────
    def _connect(self) -> sqlite3.Connection:
        """Create a connection with proper context manager support."""
        conn = sqlite3.connect(str(self.path))
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            return conn
        except Exception:
            conn.close()
            raise
    
    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS outbound_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    idempotency_key TEXT UNIQUE NOT NULL,
                    target TEXT NOT NULL,
                    payload TEXT NOT NULL DEFAULT '{}',
                    metadata TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER DEFAULT 0,
                    last_attempt REAL,
                    error TEXT,
                    sent_at REAL,
                    lane_key TEXT,
                    uncertain INTEGER NOT NULL DEFAULT 0
                )
            """)
            # Migrate pre-lane databases: add the per-conversation ordering
            # column if an older schema is opened. Existing rows get lane_key
            # backfilled to their target so strict ordering has a lane to gate.
            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(outbound_queue)").fetchall()
            }
            if "lane_key" not in cols:
                conn.execute("ALTER TABLE outbound_queue ADD COLUMN lane_key TEXT")
            conn.execute(
                "UPDATE outbound_queue SET lane_key = target WHERE lane_key IS NULL"
            )
            # Durable uncertainty marker, independent of status/error so later
            # state transitions cannot drop the possible-duplicate warning.
            if "uncertain" not in cols:
                conn.execute(
                    "ALTER TABLE outbound_queue ADD COLUMN uncertain INTEGER NOT NULL DEFAULT 0"
                )
                conn.execute(
                    "UPDATE outbound_queue SET uncertain = 1 "
                    "WHERE status = 'uncertain' OR error LIKE 'Delivery uncertain:%'"
                )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_status ON outbound_queue(status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ts ON outbound_queue(ts)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sent_at ON outbound_queue(sent_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_lane_key ON outbound_queue(lane_key)")
            
            # Move in-flight 'sending' claims from a previous crash into the
            # 'recovered' state. These were handed to (or about to be handed to)
            # the channel API before the process died, so they MUST be
            # reconciled before re-dispatch to avoid duplicate delivery. Drain
            # treats 'recovered' like a retryable entry but offers it to a
            # reconciler first.
            #
            # NEVER run this under read_only inspection: the gateway may be live
            # and a 'sending' row genuinely in flight. Flipping it to 'recovered'
            # here would let the running drain re-claim and duplicate it, so
            # operator ``list``/``stats`` open the store without touching claims.
            if not self.read_only:
                conn.execute("""
                    UPDATE outbound_queue
                    SET status = 'recovered'
                    WHERE status = 'sending'
                """)
            conn.commit()
    
    # ── Core API ────────────────────────────────────────────────────
    async def enqueue(
        self,
        idempotency_key: str,
        target: str,
        payload: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
        *,
        lane_key: Optional[str] = None,
    ) -> str:
        """Persist an outbound message for delivery.
        
        Args:
            idempotency_key: Unique key to prevent duplicate sends
            target: Target channel identifier (e.g., "telegram:12345")
            payload: Message payload to deliver
            metadata: Optional metadata for tracking/routing
            lane_key: Per-conversation ordering lane. Defaults to ``target`` so
                messages to the same chat share a lane and, under
                ``ordering="strict"``, are delivered in FIFO order. Pass an
                explicit value to group differently (e.g. a thread id).
            
        Returns:
            Unique entry key for tracking this message
        """
        if metadata is None:
            metadata = {}
        
        key, _ = await asyncio.to_thread(
            self._sync_enqueue, idempotency_key, target, payload, metadata, lane_key,
        )
        return key

    async def _enqueue_for_send(
        self,
        idempotency_key: str,
        target: str,
        payload: Dict[str, Any],
        metadata: Optional[Dict[str, Any]],
    ) -> Tuple[str, str]:
        """Persist and atomically claim a new row for immediate delivery."""
        return await asyncio.to_thread(
            self._sync_enqueue, idempotency_key, target, payload, metadata or {}, None, True,
        )

    def _sync_enqueue(
        self, idempotency_key: str, target: str, payload: Dict[str, Any],
        metadata: Optional[Dict[str, Any]], lane_key: Optional[str] = None,
        claim: bool = False, failed: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Enqueue in SQLite and return the tracking key and delivery decision.

        ``failed`` is the error of a send that was tried before: the row starts
        as failed, so its wait counts from the moment it exists.
        """
        lane = lane_key if lane_key is not None else target
        with self._lock, closing(self._connect()) as conn:
            try:
                conn.execute("BEGIN IMMEDIATE")
                self._evict_expired_locked(conn)
                now = time.time()
                cur = conn.execute("""
                    INSERT INTO outbound_queue(ts, idempotency_key, target, payload,
                                               metadata, status, lane_key, last_attempt,
                                               attempts, error)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    now, idempotency_key, target, json.dumps(payload), json.dumps(metadata),
                    "sending" if claim else "failed" if failed else "pending", lane,
                    now if claim or failed else None, int(bool(failed)), failed,
                ))

                entry_id = cur.lastrowid
                self._evict_overflow_locked(conn)
                conn.commit()
                return f"{target}:{idempotency_key}:{entry_id}", "claimed" if claim else "pending"

            except sqlite3.IntegrityError:
                conn.rollback()
                row = conn.execute("""
                    SELECT id, target, status FROM outbound_queue WHERE idempotency_key = ?
                """, (idempotency_key,)).fetchone()
                if row:
                    entry_id, existing_target, state = row
                    if existing_target != target:
                        if claim:
                            logger.warning("An outbound idempotency key is already used by another destination")
                        decision = "conflict"
                    else:
                        decision = "sent" if state == "sent" else "pending"
                    return f"{target}:{idempotency_key}:{entry_id}", decision
                raise
            except Exception:
                conn.rollback()
                raise
    
    async def mark_sent(self, key: str) -> bool:
        """Mark a message as successfully sent."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._sync_mark_sent, key)
    
    def _sync_mark_sent(self, key: str) -> bool:
        """Synchronous version of mark_sent for thread pool execution."""
        entry_id = self._extract_id_from_key(key)
        
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("""
                UPDATE outbound_queue 
                SET status = 'sent', sent_at = ?
                WHERE id = ? AND status IN ('pending', 'sending', 'recovered', 'uncertain', 'failed')
            """, (time.time(), entry_id))
            conn.commit()
            
            # Release active claim
            self._active_claims.pop(key, None)
            
            return cur.rowcount > 0
    
    async def mark_uncertain(self, key: str, error: str) -> bool:
        """Record a send whose outcome is uncertain (may already be delivered).

        The row stays retryable on a later drain, but it is reconciled before
        replay and any permitted resend is labelled as a possible duplicate.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._sync_mark_uncertain, key, error)

    def _sync_mark_uncertain(self, key: str, error: str) -> bool:
        """Synchronous version of mark_uncertain for thread pool execution."""
        entry_id = self._extract_id_from_key(key)
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("""
                UPDATE outbound_queue
                SET status = 'uncertain', error = ?, last_attempt = ?,
                    attempts = attempts + 1, uncertain = 1
                WHERE id = ? AND status IN ('pending', 'sending', 'recovered', 'uncertain', 'failed')
            """, (error, time.time(), entry_id))
            conn.commit()
            self._active_claims.pop(key, None)
            return cur.rowcount > 0

    async def mark_failed(
        self,
        key: str,
        error: str,
        permanent: bool = False,
        *,
        keep_recovered: bool = False,
        keep_uncertain: bool = False,
    ) -> bool:
        """Mark a message as failed.

        Args:
            key: Tracking key for the entry.
            error: Error text to persist for retry/backoff decisions.
            permanent: Mark a permanent failure that is never retried.
            keep_recovered: When True, a transient (non-permanent) failure of a
                crash-``recovered`` entry preserves its ``recovered`` status
                instead of demoting it to ``failed``. This keeps the
                "possible duplicate after restart" semantics sticky across
                retries, so a ``recovery_annotator`` still labels the copy on
                the next drain. Ignored for permanent failures.
            keep_uncertain: When True, a transient (non-permanent) failure of a
                delivery-``uncertain`` entry preserves its ``uncertain`` status
                so the possible-duplicate safeguard survives the retry.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self._sync_mark_failed, key, error, permanent, keep_recovered, keep_uncertain
        )
    
    def _sync_mark_failed(
        self,
        key: str,
        error: str,
        permanent: bool,
        keep_recovered: bool = False,
        keep_uncertain: bool = False,
    ) -> bool:
        """Synchronous version of mark_failed for thread pool execution."""
        entry_id = self._extract_id_from_key(key)
        status = 'permanent_failure' if permanent else 'failed'
        
        with self._lock, closing(self._connect()) as conn:
            # Never overwrite a terminal state. A concurrent direct send may have
            # already recorded 'sent' for this row; clobbering it with 'failed'
            # here would re-queue an entry that already reached the channel and
            # produce a duplicate. Only in-flight states may transition to failed.
            #
            # Keep a crash-recovered entry in the 'recovered' state on a
            # transient failure (keep_recovered) so its "possible duplicate"
            # semantics survive the retry: otherwise the row would flip to
            # 'failed', the recovered-only annotator would be skipped on the
            # next drain, and a later successful retry would deliver an
            # unlabelled duplicate.
            if keep_uncertain and not permanent:
                cur = conn.execute("""
                    UPDATE outbound_queue
                    SET status = 'uncertain', error = ?, last_attempt = ?,
                        attempts = attempts + 1, uncertain = 1
                    WHERE id = ? AND status IN ('sending', 'uncertain')
                """, (error, time.time(), entry_id))
            elif keep_recovered and not permanent:
                cur = conn.execute("""
                    UPDATE outbound_queue
                    SET status = 'recovered', error = ?, last_attempt = ?,
                        attempts = attempts + 1
                    WHERE id = ? AND status IN ('sending', 'recovered')
                """, (error, time.time(), entry_id))
            else:
                cur = conn.execute("""
                    UPDATE outbound_queue
                    SET status = ?, error = ?, last_attempt = ?, attempts = attempts + 1
                    WHERE id = ? AND status IN ('pending', 'sending', 'recovered', 'uncertain', 'failed')
                """, (status, error, time.time(), entry_id))
            conn.commit()
            
            # Release active claim
            self._active_claims.pop(key, None)
            
            return cur.rowcount > 0
    
    async def drain(
        self,
        sender: Callable[..., Awaitable[bool]],
        limit: Optional[int] = None,
        *,
        reconciler: Optional[Callable[[OutboundEntry], Awaitable[bool]]] = None,
        recovery_annotator: Optional[
            Callable[[OutboundEntry, Dict[str, Any]], Dict[str, Any]]
        ] = None,
        _checkpoint: bool = False,  # Pass a claim-scoped save callback to the sender.
        _accept: Optional[Callable[[OutboundEntry], bool]] = None,  # Leave other rows alone.
    ) -> Tuple[int, int]:
        """Process pending messages.
        
        Args:
            sender: Async function that attempts delivery
            limit: Optional max messages to process
            reconciler: Optional async function that, given a ``recovered`` entry
                (one that was in-flight when the process last crashed), returns
                True if the prior send actually landed. When it returns True the
                entry is marked sent WITHOUT re-dispatch, giving effectively-once
                delivery. Only entries recovered from a crash are reconciled;
                fresh ``pending``/``failed`` entries are sent normally. If no
                reconciler is supplied, recovered entries are re-sent
                (at-least-once).
            recovery_annotator: Optional sync function applied ONLY on the
                unreconciled ``recovered`` branch — i.e. a mid-send-crash entry
                whose delivery outcome is unknown and which is about to be
                re-dispatched at-least-once. Given ``(entry, payload)`` it
                returns a (possibly new) payload to send, so the copy the
                recipient receives can be visibly labelled a possible duplicate
                produced by a gateway restart. Never applied to fresh
                ``pending``/``failed`` entries or to entries confirmed by the
                reconciler.
            
        Returns:
            Tuple of (succeeded, failed) counts
        """
        # Get pending messages, oldest first
        entries = self._get_pending_entries(limit)
        succeeded = failed = 0
        
        for entry in entries:
            if _accept is not None and not _accept(entry):
                continue
            # Dead-letter decision (Issue #3519): a recoverable/transient
            # failure is only terminal once it is BOTH attempt-exhausted AND
            # genuinely old, so a brief channel outage keeps retrying under
            # capped backoff instead of permanently dropping the message. A
            # known-permanent error still short-circuits. Below both thresholds
            # the entry falls through to the normal backoff/retry path.
            if entry.attempts >= self.max_attempts:
                if self._should_dead_letter(entry):
                    self._mark_permanent_failure(
                        entry.id, "Max attempts exceeded"
                    )
                    logger.error(
                        "Gave up on queued message to %s after %d attempts: %s",
                        entry.target, entry.attempts, entry.error,
                    )
                    failed += 1
                    continue
            
            # Calculate backoff delay. Honour a server-mandated wait
            # (Telegram retry_after / HTTP Retry-After) recorded in the prior
            # error over the generic backoff estimate, so we don't retry early
            # and re-trip the platform's throttle.
            if entry.last_attempt:
                delay = compute_backoff(self.backoff, entry.attempts + 1)
                if entry.error:
                    mandated = server_retry_after(Exception(entry.error))
                    if mandated is not None:
                        delay = max(delay, mandated)
                time_since_last = time.time() - entry.last_attempt
                if time_since_last < delay:
                    # Not ready for retry yet
                    continue
            
            # Claim the snapshot so a concurrent send cannot leave us with stale progress.
            key = f"{entry.target}:{entry.idempotency_key}:{entry.id}"
            claimed_at = self._claim_entry(key, entry)
            if claimed_at is None:
                continue
            
            # Effectively-once: an entry recovered from a mid-send crash or
            # marked delivery-uncertain (including across later status/error
            # changes) may have already been delivered. Reconcile before
            # re-dispatch so the user does not receive a duplicate.
            if (
                entry.status in ("recovered", "uncertain") or entry.uncertain
            ) and reconciler is not None:
                try:
                    if await reconciler(entry):
                        # Only treat as delivered if the terminal write actually
                        # landed. If another worker mutated the row between claim
                        # and here, mark_sent returns False; fall through to a
                        # normal send rather than counting a non-terminal row.
                        if await self.mark_sent(key):
                            succeeded += 1
                            logger.info(
                                f"Reconciled recovered entry {key} as already "
                                f"delivered; skipped re-send"
                            )
                            continue
                except Exception as e:
                    # Reconciliation is best-effort; if it fails, fall through to
                    # an at-least-once re-send rather than dropping the message.
                    logger.warning(
                        f"Reconciliation failed for {key}: {e}; "
                        f"falling back to re-send"
                    )
            
            # Whether this entry entered the drain as a crash-recovered one.
            # Captured before any status write so a transient re-send failure can
            # keep it 'recovered' (sticky "possible duplicate" semantics) rather
            # than demoting it to 'failed' and dropping the recovery label on the
            # next retry.
            was_recovered = entry.status == "recovered"
            was_uncertain = bool(entry.uncertain) or entry.status == "uncertain"

            try:
                # Attempt delivery
                payload = json.loads(entry.payload)
                # Honest at-least-once: a recovered entry re-dispatched without
                # positive reconciliation may be a duplicate, so let the caller
                # visibly label it. Applied only on this unreconciled recovered
                # branch — never to fresh pending/failed or reconciled entries.
                if (was_recovered or was_uncertain) and recovery_annotator is not None:
                    try:
                        # Hand the annotator its own fresh copy of the payload so
                        # a partial in-place mutation followed by a raise cannot
                        # leak a half-labelled payload into the send. Only adopt
                        # the result once it completes and returns a dict;
                        # otherwise fall back to the original unlabelled payload.
                        annotated = recovery_annotator(entry, json.loads(entry.payload))
                        if not isinstance(annotated, dict):
                            raise TypeError(
                                "recovery_annotator must return a dict, got "
                                f"{type(annotated).__name__}"
                            )
                        payload = annotated
                    except Exception as e:  # pragma: no cover - defensive
                        logger.warning(
                            f"recovery_annotator failed for {key}: {e}; "
                            f"sending unlabelled"
                        )
                if _checkpoint:
                    save = partial(self._save_claim_payload, entry.id, claimed_at)
                    success = await sender(entry.target, payload, save)
                else:
                    success = await sender(entry.target, payload)
                
                if success:
                    await self.mark_sent(key)
                    succeeded += 1
                else:
                    # Transient failure, will retry. Keep a recovered or
                    # uncertain entry in its state so the duplicate label
                    # survives the retry.
                    await self.mark_failed(
                        key,
                        "Delivery returned false",
                        permanent=False,
                        keep_recovered=was_recovered,
                        keep_uncertain=was_uncertain,
                    )
                    failed += 1
                    
            except Exception as e:
                error_text = str(e)
                if isinstance(e, UncertainDeliveryError) or error_text.startswith(UNCERTAIN_ERROR_PREFIX):
                    if not error_text.startswith(UNCERTAIN_ERROR_PREFIX):
                        error_text = f"{UNCERTAIN_ERROR_PREFIX} {error_text}"
                    await self.mark_uncertain(key, error_text)
                    failed += 1
                    logger.warning(
                        "Delivery outcome uncertain for %s (may already be delivered): %s",
                        key, e,
                    )
                    continue
                mandated = server_retry_after(e)
                # A platform that says when to try again has not refused for good.
                permanent = mandated is None and not is_recoverable_error(e)
                # Persist any server-mandated wait from the *live* exception
                # (structured Telegram parameters / HTTP Retry-After headers are
                # lost once only str(e) is stored). Append it in a form the
                # text fallback in server_retry_after() recovers on the next
                # drain so the gate honours the platform's throttle.
                error_text = str(e)
                if mandated is not None and "retry_after" not in error_text.lower():
                    error_text = f"{error_text} [retry_after: {mandated:g}]"
                await self.mark_failed(
                    key,
                    error_text,
                    permanent=permanent,
                    keep_recovered=was_recovered,
                    keep_uncertain=was_uncertain,
                )
                failed += 1
                
                if permanent:
                    logger.error(f"Permanent delivery failure for {key}: {e}")
                else:
                    logger.warning(f"Transient delivery failure for {key}: {e}")
        
        return succeeded, failed
    
    # ── Internal Implementation ────────────────────────────────────
    async def _save_claim_payload(
        self, entry_id: int, claimed_at: float, payload: Dict[str, Any],
    ) -> None:
        def save(encoded: str) -> None:
            with self._lock, closing(self._connect()) as conn:
                cursor = conn.execute(
                    "UPDATE outbound_queue SET payload = ? "
                    "WHERE id = ? AND status = 'sending' AND last_attempt = ?",
                    (encoded, entry_id, claimed_at),
                )
                if cursor.rowcount != 1:
                    raise RuntimeError("Outbound claim no longer owns this message")
                conn.commit()

        await asyncio.to_thread(save, json.dumps(payload))

    def _claim_entry(self, key: str, entry: OutboundEntry) -> Optional[float]:
        """Claim an entry to prevent concurrent processing."""
        with self._lock:
            now = time.time()
            # Check if already claimed
            if key in self._active_claims:
                claim_age = now - self._active_claims[key]
                if claim_age < _SEND_CLAIM_SECONDS:
                    return None
            
            # Claim it
            self._active_claims[key] = now
            
            stale_claim_cutoff = now - _SEND_CLAIM_SECONDS
            with closing(self._connect()) as conn:
                # Claim retryable rows, plus stale 'sending' rows whose owning
                # process died without recording a terminal status. Without the
                # stale clause an abandoned in-process claim is selected by
                # _get_pending_entries forever but never re-claimed until restart.
                cur = conn.execute("""
                    UPDATE outbound_queue
                    SET status = 'sending', last_attempt = ?
                    WHERE id = ? AND status = ? AND last_attempt IS ? AND (
                        status IN ('pending', 'recovered', 'uncertain', 'failed')
                        OR (
                            status = 'sending'
                            AND (last_attempt IS NULL OR last_attempt <= ?)
                        )
                    )
                """, (now, entry.id, entry.status, entry.last_attempt, stale_claim_cutoff))
                
                if cur.rowcount == 0:
                    # Already being processed
                    self._active_claims.pop(key, None)
                    return None
                conn.commit()
                    
            return now
    
    def _classify_error(self, error: Optional[str]) -> str:
        """Classify a stored error string for the dead-letter policy.

        Returns ``"permanent_target"`` for known-permanent target failures
        (which should dead-letter immediately regardless of age) and
        ``"recoverable"`` otherwise. Credential parking is handled upstream by
        the supervisor (``ChannelState.CREDENTIAL_UNAVAILABLE``) so it never
        reaches this attempt-exhausted path; entries here are treated as
        transient unless the recorded error is a permanent target failure.
        """
        if not error:
            return "recoverable"
        try:
            if is_permanent_target_failure(Exception(error)):
                return "permanent_target"
        except Exception:  # pragma: no cover - classifier is best-effort
            pass
        return "recoverable"

    def _should_dead_letter(self, entry: OutboundEntry) -> bool:
        """Whether an attempt-exhausted entry may be dead-lettered now.

        Consults the injected dead-letter policy (Issue #3519).
        """
        decision = self._dead_letter_policy.should_dead_letter(
            attempts=entry.attempts,
            first_seen_epoch=entry.ts,
            now_epoch=time.time(),
            error_class=self._classify_error(entry.error),
        )
        return bool(decision.dead_letter)

    def _mark_permanent_failure(self, entry_id: int, error: str) -> None:
        """Mark entry as permanently failed."""
        with self._lock, closing(self._connect()) as conn:
            conn.execute("""
                UPDATE outbound_queue
                SET status = 'permanent_failure', error = ?, last_attempt = ?
                WHERE id = ?
            """, (error, time.time(), entry_id))
            conn.commit()
    
    def _get_pending_entries(self, limit: Optional[int] = None) -> List[OutboundEntry]:
        """Get pending entries for processing.

        Under ``ordering="strict"`` only the head (earliest ``id``, i.e. the
        first-enqueued still-non-terminal) entry of each lane is offered, so a
        later same-lane message can never overtake an earlier undelivered one.
        A lane's head is held until it reaches ``sent`` or ``permanent_failure``;
        different lanes are offered concurrently for cross-lane fairness. Under
        ``ordering="best_effort"`` (default) the historic global ``ts`` order is
        preserved with no per-lane gate.
        """
        with self._lock, closing(self._connect()) as conn:
            stale_claim_cutoff = time.time() - _SEND_CLAIM_SECONDS
            select_cols = """
                SELECT id, ts, idempotency_key, target, payload, metadata,
                       status, attempts, last_attempt, error, sent_at,
                       COALESCE(uncertain, 0)
            """
            if self.ordering == "strict":
                # Gate each lane to its head: join to the earliest non-terminal
                # id per lane so entry N+1 is never offered while entry N is
                # still pending/failed/recovered/sending. A NULL lane_key (only
                # possible for legacy rows before migration) collapses to its
                # target so it still forms a stable lane.
                query = select_cols + """
                    FROM outbound_queue q
                    JOIN (
                        SELECT COALESCE(lane_key, target) AS lane, MIN(id) AS head_id
                        FROM outbound_queue
                        WHERE status IN ('pending', 'recovered', 'uncertain', 'failed', 'sending')
                        GROUP BY COALESCE(lane_key, target)
                    ) h ON COALESCE(q.lane_key, q.target) = h.lane AND q.id = h.head_id
                    WHERE q.status IN ('pending', 'recovered', 'uncertain', 'failed')
                       OR (q.status = 'sending' AND (q.last_attempt IS NULL OR q.last_attempt <= ?))
                    ORDER BY q.ts ASC, q.id ASC
                """
            else:
                query = select_cols + """
                    FROM outbound_queue
                    WHERE status IN ('pending', 'recovered', 'uncertain', 'failed')
                       OR (status = 'sending' AND (last_attempt IS NULL OR last_attempt <= ?))
                    ORDER BY ts ASC
                """
            params = [stale_claim_cutoff]
            
            if limit:
                query += f" LIMIT {int(limit)}"
            
            rows = conn.execute(query, params).fetchall()
            
        return [self._entry_from_row(row) for row in rows]

    @staticmethod
    def _entry_from_row(row: Any) -> OutboundEntry:
        values = list(row)
        if len(values) > 11:
            values[11] = bool(values[11])
        return OutboundEntry(*values)
    
    def _extract_id_from_key(self, key: str) -> int:
        """Extract entry ID from tracking key."""
        try:
            return int(key.split(":")[-1])
        except (ValueError, IndexError):
            raise ValueError(f"Invalid entry key format: {key}")

    def _row_status_if_key_matches(
        self, conn: sqlite3.Connection, key: str
    ) -> Optional[str]:
        """Return the row's status only if ``key`` fully matches a stored entry.

        :meth:`enqueue` builds the key as ``f"{target}:{idempotency_key}:{id}"``.
        Targeted ops (:meth:`retry`, :meth:`purge_entry`) previously acted on the
        trailing id alone, so a stale key from another outbox — or a mistyped
        target/idempotency that kept an existing id — would silently mutate the
        WRONG message. This verifies the whole reconstructed key against the row
        before any state change. Returns ``None`` when no row matches the full
        key (unknown id, or id matches but target/idempotency differ).
        """
        entry_id = self._extract_id_from_key(key)
        row = conn.execute(
            "SELECT target, idempotency_key, status FROM outbound_queue WHERE id = ?",
            (entry_id,),
        ).fetchone()
        if row is None:
            return None
        target, idempotency, status = row
        if f"{target}:{idempotency}:{entry_id}" != key:
            return None
        return str(status)
    
    # ── Maintenance ─────────────────────────────────────────────────
    def _evict_expired_locked(self, conn: sqlite3.Connection) -> int:
        """Remove sent entries older than ttl_seconds."""
        cutoff = time.time() - self.ttl_seconds
        cur = conn.execute("""
            DELETE FROM outbound_queue 
            WHERE status = 'sent' AND sent_at <= ?
        """, (cutoff,))
        return int(cur.rowcount or 0)
    
    def _evict_overflow_locked(self, conn: sqlite3.Connection) -> int:
        """Remove oldest entries if over max_size."""
        n = conn.execute("SELECT COUNT(*) FROM outbound_queue").fetchone()[0]
        if n <= self.max_size:
            return 0
        
        excess = n - self.max_size
        
        # First try to delete old sent entries
        sent_cur = conn.execute("""
            DELETE FROM outbound_queue WHERE id IN (
                SELECT id FROM outbound_queue 
                WHERE status = 'sent'
                ORDER BY sent_at ASC 
                LIMIT ?
            )
        """, (excess,))
        deleted = int(sent_cur.rowcount or 0)
        
        # If still have excess, delete permanent failures
        remaining = excess - deleted
        if remaining > 0:
            perm_cur = conn.execute("""
                DELETE FROM outbound_queue WHERE id IN (
                    SELECT id FROM outbound_queue 
                    WHERE status = 'permanent_failure'
                    ORDER BY ts ASC 
                    LIMIT ?
                )
            """, (remaining,))
            deleted += int(perm_cur.rowcount or 0)
        
        return deleted
    
    def status_for(self, idempotency_key: str) -> Optional[str]:
        """Return the current status of the entry for ``idempotency_key``.

        Returns ``None`` when no entry exists for the key. Lets a caller that
        enqueued under a stable key tell an already-delivered duplicate (status
        ``"sent"``) apart from a genuine delivery failure after a drain — so a
        deduplicated re-fire (issue #3231) is reported as a suppressed success
        rather than a spurious failure.
        """
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT status FROM outbound_queue WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        return row[0] if row else None

    def pending_count(self) -> int:
        """Get count of pending messages awaiting delivery."""
        with self._lock, closing(self._connect()) as conn:
            return int(conn.execute(
                "SELECT COUNT(*) FROM outbound_queue WHERE status IN ('pending', 'recovered', 'uncertain', 'failed')"
            ).fetchone()[0])
    
    def dead_letter_count(self) -> int:
        """Get count of messages in the dead-letter tier (permanent failures).

        Surfaced on the gateway health surface as a saturation signal (Issue
        #4265): a non-empty dead-letter tier means outbound delivery has
        exhausted retries and is dropping work.
        """
        with self._lock, closing(self._connect()) as conn:
            return int(conn.execute(
                "SELECT COUNT(*) FROM outbound_queue WHERE status = 'permanent_failure'"
            ).fetchone()[0])

    def try_depth_snapshot(self) -> Optional[Tuple[int, int]]:
        """Best-effort ``(pending, dead_letter)`` counts that never block.

        Issue #4265: the gateway health/metrics surface runs *on the event
        loop* and must never stall it. ``pending_count``/``dead_letter_count``
        both take the writer ``_lock`` and open a SQLite connection, so a
        health probe issued while a ``drain``/``enqueue`` holds the lock would
        wedge all gateway scheduling behind disk I/O.

        This variant acquires the lock non-blockingly: if a writer holds it the
        method returns ``None`` immediately (the caller reuses its last-known
        value) instead of waiting. When the lock is free both tiers are counted
        in a single connection so the snapshot is internally consistent.
        """
        if not self._lock.acquire(blocking=False):
            return None
        try:
            with closing(self._connect()) as conn:
                pending = int(conn.execute(
                    "SELECT COUNT(*) FROM outbound_queue "
                    "WHERE status IN ('pending', 'recovered', 'uncertain', 'failed')"
                ).fetchone()[0])
                dead = int(conn.execute(
                    "SELECT COUNT(*) FROM outbound_queue "
                    "WHERE status = 'permanent_failure'"
                ).fetchone()[0])
            return pending, dead
        except Exception:  # pragma: no cover - defensive; health never raises
            return None
        finally:
            self._lock.release()

    def size(self) -> int:
        """Get total number of messages in queue."""
        with self._lock, closing(self._connect()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM outbound_queue").fetchone()[0])
    
    async def purge_old(self, max_age_seconds: int = 86400 * 7) -> int:
        """Remove old sent messages."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._sync_purge_old, max_age_seconds)
    
    def _sync_purge_old(self, max_age_seconds: int) -> int:
        """Synchronous version of purge_old for thread pool execution."""
        cutoff = time.time() - max_age_seconds
        
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("""
                DELETE FROM outbound_queue 
                WHERE sent_at IS NOT NULL AND sent_at <= ?
            """, (cutoff,))
            return int(cur.rowcount or 0)
    
    def purge(self) -> int:
        """Delete all entries. Returns count removed."""
        with self._lock, closing(self._connect()) as conn:
            n = conn.execute("SELECT COUNT(*) FROM outbound_queue").fetchone()[0]
            conn.execute("DELETE FROM outbound_queue")
            conn.commit()
            return int(n)

    # ── Operator introspection & targeted ops (parity with InboundDLQ) ──
    def list(
        self,
        *,
        status: Optional[str] = None,
        target: Optional[str] = None,
        limit: int = 100,
    ) -> List[OutboundEntry]:
        """Enumerate outbound entries for operator inspection (newest first).

        Optionally filter by ``status`` (e.g. ``"failed"``,
        ``"permanent_failure"``, ``"pending"``) and/or ``target`` (exact match,
        e.g. ``"telegram:12345"``). Purely read-only; it never mutates state.
        """
        clauses: List[str] = []
        params: List[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if target is not None:
            clauses.append("target = ?")
            params.append(target)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, ts, idempotency_key, target, payload, metadata,
                       status, attempts, last_attempt, error, sent_at,
                       COALESCE(uncertain, 0)
                FROM outbound_queue
                """
                + where
                + " ORDER BY ts DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._entry_from_row(row) for row in rows]

    def stats(self) -> Dict[str, int]:
        """Return a per-status count map (e.g. ``{"pending": 3, "failed": 1}``).

        Only statuses with at least one entry are present. Gives operators an
        at-a-glance breakdown of the outbox instead of a single bulk counter.
        """
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) FROM outbound_queue GROUP BY status"
            ).fetchall()
        return {str(status): int(count) for status, count in rows}

    async def retry(self, key: str) -> bool:
        """Requeue a single entry for the next drain.

        Resets a ``failed``/``permanent_failure`` entry back to ``pending`` and
        clears its ``attempts`` so the next :meth:`drain` re-dispatches it —
        e.g. after a channel outage recovers. Returns True if an entry was
        requeued, False if the key is unknown, already terminal (``sent``),
        in-flight (``sending``), or crash-``recovered``.

        A ``recovered`` or ``uncertain`` entry is DELIBERATELY not manually
        retriable: its delivery outcome is unknown and the next :meth:`drain`
        already handles it safely (reconcile first, else re-send with the
        "possible duplicate" annotator). Flipping it to ``pending`` here would
        strip that safeguard and risk an unlabelled duplicate. ``key`` is the
        tracking key form ``target:idempotency:id`` and is matched in full
        against the stored row.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._sync_retry, key)

    def _sync_retry(self, key: str) -> bool:
        """Synchronous version of retry for thread pool execution."""
        with self._lock, closing(self._connect()) as conn:
            if self._row_status_if_key_matches(conn, key) is None:
                return False  # unknown id or full key mismatch — never guess
            entry_id = self._extract_id_from_key(key)
            cur = conn.execute(
                """
                UPDATE outbound_queue
                SET status = 'pending', attempts = 0, error = NULL,
                    last_attempt = NULL
                WHERE id = ? AND status IN ('failed', 'permanent_failure')
                """,
                (entry_id,),
            )
            conn.commit()
            self._active_claims.pop(key, None)
            return cur.rowcount > 0

    def purge_entry(self, key: str) -> bool:
        """Delete a single entry by its full tracking key. Returns True if removed.

        Refuses to delete an in-flight ``sending`` entry: the gateway may have
        already handed it to the channel API and be awaiting the terminal
        ``mark_sent``/``mark_failed`` write. Deleting the row out from under that
        send makes ``mark_sent`` a no-op and the caller report a spurious
        failure despite delivery. The key is matched in full against the stored
        row so a stale/mistyped key cannot delete the wrong message.
        """
        with self._lock, closing(self._connect()) as conn:
            status = self._row_status_if_key_matches(conn, key)
            if status is None:
                return False  # unknown id or full key mismatch
            if status == "sending":
                return False  # in-flight — never delete under an active send
            entry_id = self._extract_id_from_key(key)
            cur = conn.execute(
                "DELETE FROM outbound_queue WHERE id = ?", (entry_id,)
            )
            conn.commit()
            self._active_claims.pop(key, None)
            return cur.rowcount > 0
    
    def __repr__(self) -> str:
        return (
            f"OutboundQueue(path={str(self.path)!r}, "
            f"size={self.size()}, pending={self.pending_count()}, "
            f"max_size={self.max_size}, ttl={self.ttl_seconds}s)"
        )


__all__ = ["OutboundQueue", "OutboundEntry"]