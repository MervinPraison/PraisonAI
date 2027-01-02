"""
Per-user session isolation for PraisonAI bots.

Bots share a single Agent instance but each user needs independent
chat history.  BotSessionManager swaps the agent's ``chat_history``
before and after every call so conversations never leak between users.

When a ``store`` (any ``SessionStoreProtocol`` implementation) is
provided, sessions are **persisted to disk** and survive restarts.
Without a store, behaviour is identical to the original in-memory mode.

Thread-safety: an ``asyncio.Lock`` per user serialises concurrent
calls from the same user; different users run in parallel.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import os
import re
import threading
import time
import weakref
from collections import deque
from contextlib import asynccontextmanager, contextmanager, nullcontext
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING
from .._lockmap import LockMap
from ._redis_turn_lock import TurnLockUnavailableError
from ._model_override import (
    MODEL_OVERRIDE_METADATA_KEY,
    ModelOverride,
    build_client,
    capture_agent_config,
    coerce_override,
    configured_agent_view,
    needs_new_client,
    override_allowed_in_shared_session,
    swap_agent_client,
    swap_agent_model,
)
from ._reset_policy import SessionResetPolicy
from ._admission import AdmissionRejected
from ._turn_outcome import answer_or_raise, may_repeat, recorded_turn

if TYPE_CHECKING:
    from praisonaiagents import Agent
    from praisonaiagents.gateway import WarmSession, MemoryPressureProtocol

logger = logging.getLogger(__name__)

# Process-wide coordination for shared Agent instances: channel managers that
# route to the same agent id must serialize turns and share one configured
# baseline, otherwise one channel could capture another channel's temporary
# per-turn client swap as its configured settings.
_SHARED_AGENT_LOCKS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_SHARED_AGENT_SNAPSHOTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_SHARED_AGENT_STATE_GUARD = threading.Lock()


# Bound warm lookup metadata independently of configured overrides and pending writes.
_MODEL_OVERRIDE_LOOKUP_LIMIT = 10_000

# Reserved metadata for the Gateway channel schema handoff to this package.
_GATEWAY_CHANNEL_SESSION_METADATA_KEY = "_praisonai_gateway_channel_session"


class _TurnNotice(str):
    """What ``chat()`` returns when the agent did not run: a notice, not an answer."""


# The reply to a message that arrives while the bot is draining for a restart.
RESTART_NOTICE = _TurnNotice("🔄 I'm restarting. Please send your message again in a minute.")

# Finished background jobs may start this many turns for one message (#8562). All
# turns that follow from the message share the list of the jobs that started one, so
# a turn that launches several jobs cannot multiply them.
_MAX_JOB_TURNS = 5
_JOB_TURNS: "contextvars.ContextVar[Any]" = contextvars.ContextVar("praisonai_bot_job_turns", default=())
# The controllers of the turn that launched the job, see ``_launcher_ended()``.
_JOB_LAUNCHED_BY: "contextvars.ContextVar[Any]" = contextvars.ContextVar("praisonai_bot_job_launched_by", default=())
# Filled for the turn of a job when a later message cuts it: that is no stop.
_JOB_CUT: contextvars.ContextVar = contextvars.ContextVar("job_cut", default=None)

# A reply leaves just after its turn ends, so a drain waits this long after the last turn.
_REPLY_GRACE_SECONDS = 1.0

# How often a run asks a shared turn lock for a /stop sent to another replica.
_REMOTE_STOP_POLL_SECONDS = 1.0
# A stalled connection must not keep the task of such a request alive.
_REMOTE_STOP_TIMEOUT_SECONDS = 5.0


class _AgentTurnLock(asyncio.Lock):
    """Serialize a shared Agent while shedding waiters when its worker drains."""

    def __init__(self) -> None:
        super().__init__()
        self.draining = asyncio.Event()
        self._queued = 0

    async def acquire(self) -> bool:
        if self.draining.is_set():
            raise AdmissionRejected()
        if not self.locked() and not self._queued:
            return await super().acquire()

        self._queued += 1
        acquire = asyncio.create_task(super().acquire())
        drain = asyncio.create_task(self.draining.wait())
        admitted = False
        try:
            await asyncio.wait((acquire, drain), return_when=asyncio.FIRST_COMPLETED)
            if drain.done() and drain.result():
                raise AdmissionRejected()
            admitted = acquire.result()
            return admitted
        finally:
            self._queued -= 1
            drain.cancel()
            # A cancelled caller can race with successful lock acquisition.
            # Hand the lock back if the caller never took ownership.
            if not acquire.done():
                acquire.cancel()
            elif not admitted and not acquire.cancelled():
                if acquire.exception() is None and acquire.result():
                    self.release()

    def release(self) -> None:
        super().release()
        self.draining.clear()

# --------------------------------------------------------------------------
# Durability degradation registry (Issue #4339)
#
# Gateway state (webhook idempotency, session history) is durable by default.
# When a durable store genuinely cannot be initialised the boundary that owns
# it records a *durability-degraded* fact here instead of only logging a
# warning, so the gateway can surface it through the surfaces operators already
# read (``gateway doctor`` / ``gateway status``) — the same treatment channel
# credential degradation already gets. This reuses the core degraded-owner
# vocabulary (``owner_kind="gateway"``) so no new protocol is introduced; the
# gateway's ``health()`` merges this process-local registry alongside its own.
# --------------------------------------------------------------------------
try:
    from praisonaiagents.gateway import DegradedCapabilityRegistry as _DegRegistry
    _DURABILITY_REGISTRY: Optional[Any] = _DegRegistry()
except Exception:  # pragma: no cover - core registry unavailable
    _DURABILITY_REGISTRY = None


def record_durability_degraded(
    component: str,
    *,
    reason: str,
    recovery: str = "praisonai gateway doctor --fix",
) -> None:
    """Record that a durable store fell back to non-durable, in-memory operation.

    ``component`` is the owned state that lost durability (e.g. ``"session"`` or
    ``"idempotency"``); ``reason`` is a redacted, operator-safe explanation.
    Best-effort and never raises into the caller's hot path — if the core
    registry is unavailable this is a no-op (behaviour then matches the old
    log-only path).
    """
    registry = _DURABILITY_REGISTRY
    if registry is None:
        return
    try:
        from praisonaiagents.gateway import DegradedOwner

        registry.mark(
            DegradedOwner(
                owner_kind="gateway",
                owner_id=f"durability:{component}",
                state="cold",
                reason=reason,
                retry_hint=recovery,
            )
        )
    except Exception:  # pragma: no cover - defensive
        pass


def clear_durability_degraded(component: str) -> None:
    """Clear a previously-recorded durability degradation for ``component``."""
    registry = _DURABILITY_REGISTRY
    if registry is None:
        return
    try:
        registry.clear("gateway", f"durability:{component}")
    except Exception:  # pragma: no cover - defensive
        pass


def durability_degraded_owners() -> List[Any]:
    """Return the current durability-degraded owners (empty when all durable)."""
    registry = _DURABILITY_REGISTRY
    if registry is None:
        return []
    try:
        return list(registry.list_degraded())
    except Exception:  # pragma: no cover - defensive
        return []


# Turn-local resolved profile namespace (Issue #4341). A ``chat()`` turn binds
# the profile it resolved into this ContextVar for the duration of that turn, so
# every ``_storage_key`` recomputation after an await point uses *this* turn's
# tenant scope — never a value another concurrent route staged in the meantime.
# ContextVars are copied per task, so overlapping routed turns each see their own
# binding. ``None`` means unscoped (fail-closed: an unscoped turn never borrows
# another tenant's namespace).
_ACTIVE_PROFILE_NS: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "praisonai_bot_active_profile_ns", default=None
)

# ``(session manager, agent, tool policy, profile)`` that a routing handler
# resolved for the message the current task handles. Each task sees its own, so
# waits between routing and ``chat()`` cannot mix two messages.
_ROUTED_TURN: "contextvars.ContextVar[Optional[tuple]]" = contextvars.ContextVar(
    "praisonai_bot_routed_turn", default=None
)

_ACTIVE_STREAM_TURN = contextvars.ContextVar("praisonai_bot_stream_turn", default=None)


def clear_routed_turn() -> None:
    """Forget the route of the previous message handled in this task."""
    _ROUTED_TURN.set(None)


# Matches one or more leading arrival-time prefixes of the form
# ``[… YYYY-MM-DD HH:MM …]`` (Issue #2834). Kept deliberately narrow — it only
# strips bracketed groups that contain a ``YYYY-MM-DD HH:MM`` date-time — so a
# user's own bracketed text (e.g. "[TODO] ...") is never eaten. Anchoring on the
# date-time (rather than an English weekday) keeps de-duplication working under
# non-English server locales (``%a`` renders ``lun.``/``Mo`` etc.) and for custom
# ``timestamp_template`` values that omit ``%a``. Used to de-duplicate the prefix
# on history replay so stamps never accumulate as ``[ts] [ts] … text``.
_TIMESTAMP_PREFIX_RE = re.compile(
    r"^(?:\[[^\]]*?\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}[^\]]*\]\s*)+"
)


def strip_leading_timestamps(content: str) -> str:
    """Remove any leading arrival-time prefixes rendered by :func:`_with_timestamp`.

    Idempotent and safe on un-stamped content. Ensures a message re-sent through
    the turn builder on history replay is stamped exactly once rather than
    accumulating ``[ts] [ts] … text``.
    """
    if not content:
        return content
    return _TIMESTAMP_PREFIX_RE.sub("", content, count=1)


def _is_later_message(message_id: str, than: str) -> bool:
    """Whether a message was sent after another one of its chat, by their ids.

    Telegram, Slack and Discord ids grow. Any others only tell a repeated message.
    """
    try:
        return Decimal(str(message_id)) > Decimal(str(than))
    except InvalidOperation:
        return message_id != than


# Stands for the answer of a turn that ``supersede_run()`` cut.
_REPLACED_TURN_NOTE = (
    "[Stopped before an answer, because the user sent another message. "
    "Tools may already have run, so check before you repeat a step.]"
)


def _run_timed_out(seconds: float, record: list) -> "BotRunTimeout":
    """The error of a run over its limit, which remembers whether a tool had started."""
    error = BotRunTimeout(f"Agent run timed out after {seconds}s")
    error._turn_used_tools = any(t["tools"] for turns in record for t in turns or ())
    return error


class BotRunTimeout(Exception):
    """Exception raised when a bot run times out."""
    pass


@asynccontextmanager
async def _null_async_context():
    """A no-op async context manager (admission gate disabled)."""
    yield


def _bind_turn_clarify(asked: List[Any]):
    """Bind the built-in ``clarify`` tool to this bot turn (Issue #5850).

    A blocking "send and await reply" would deadlock on the per-user turn lock,
    so the question is delivered with this turn's reply instead: choices become
    ``MessagePresentation.question()`` reply buttons whose tap feeds the next
    turn, and the agent is told to stop rather than guess. Returns a reset
    token, or ``None`` when the core SDK lacks the binding.
    """
    try:
        from praisonaiagents.tools.clarify import ClarifyHandler, set_clarify_handler
    except ImportError:
        return None

    def _ask(question: str, choices: Optional[List[str]] = None) -> str:
        asked.append((question, list(choices or [])))
        return (
            "Your question has been delivered to the user. Do not guess an answer: "
            "end your turn now by restating the question"
            + (" and its choices" if choices else "")
            + ". Their answer will arrive as their next message."
        )

    return set_clarify_handler(ClarifyHandler(ask_callback=_ask))


_CHECKED_MEMORY_OWNERS: set = set()


def warn_unlinked_memories(*agents: Any) -> None:
    """Say once per agent that memories saved under its own user id are out of reach.

    Call at start-up when an identity resolver is on. Only SQLite is checked.
    Without a ``user_id`` each start has a random one, so no row matches.
    """
    for agent in agents:
        try:
            import sqlite3
            from pathlib import Path
            import praisonaiagents.memory.scope  # noqa: F401 - older cores still recall them

            if isinstance(getattr(agent, "agents", None), (list, tuple)):  # a team
                warn_unlinked_memories(*agent.agents)
            memory = getattr(agent, "_memory_instance", None)
            if getattr(memory, "provider", None) != "sqlite":
                continue
            owner = getattr(memory, "owner_id", None) or memory.cfg.get("user_id")
            path = Path(memory.long_db).absolute()
            key = (getattr(agent, "name", None), owner, str(path))
            if not owner or key in _CHECKED_MEMORY_OWNERS or not path.is_file():
                continue
            _CHECKED_MEMORY_OWNERS.add(key)
            # Read-only, and only the oldest rows: those saved before linking.
            conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.2)
            try:
                found = conn.execute(
                    "SELECT 1 FROM (SELECT metadata FROM long_term_memory ORDER BY id LIMIT 10000) WHERE "
                    "CASE WHEN json_valid(metadata) THEN json_extract(metadata, '$.user_id') END = ? LIMIT 1",
                    (str(owner),),
                ).fetchone()
            finally:
                conn.close()
            if found:
                logger.warning(
                    "Agent %r: long-term memories saved under user id %r in %s are no longer recalled in "
                    "chats, because memory now follows each person. They are still in the file. To keep "
                    "using them, see https://docs.praison.ai/docs/features/gateway-linked-memory", *key,
                )
        except Exception as e:
            logger.debug("Could not check for unlinked memories: %s", e)


class BotSessionManager:
    # Backoff for retrying a schedule continuation append while a fail-closed
    # distributed turn lock is unavailable (the append still takes the lease).
    _APPEND_RETRY_INITIAL_SECONDS = 1.0
    _APPEND_RETRY_MAX_SECONDS = 30.0
    """Lightweight per-user session store for bot agents.

    Usage inside a bot message handler::

        # In-memory only (backward compatible)
        session_mgr = BotSessionManager()

        # With persistent store (recommended)
        from praisonaiagents.session import get_default_session_store
        session_mgr = BotSessionManager(
            store=get_default_session_store(),
            platform="telegram",
        )

        response = await session_mgr.chat(agent, user_id, text)

    The manager:
    1. Saves the agent's current ``chat_history``.
    2. Loads the user's history from the persistent store (or in-memory cache).
    3. Calls ``agent.chat(prompt)`` (via ``run_in_executor``).
    4. Persists the updated history back to the store.
    5. Restores the agent's original history.

    ``/new`` command → call ``session_mgr.reset(user_id)``.

    Multi-agent safety: Uses a per-Agent lock to serialise history
    swaps when the same Agent instance is shared across multiple bots
    (e.g. gateway multi-bot mode).
    """

    def __init__(
        self,
        max_history: int = 100,
        store: Optional[Any] = None,
        platform: str = "",
        dlq: Optional[Any] = None,
        identity_resolver: Optional[Any] = None,
        identity_canonicalizer: Optional[Any] = None,
        ingress_journal: Optional[Any] = None,
        run_control: Optional[Any] = None,
        run_timeout: float = 300.0,  # 5 minutes default timeout
        reset_policy: Optional[SessionResetPolicy] = None,
        channel_directory: Optional[Any] = None,
        inject_session_context: bool = True,
        compaction: Optional[Any] = None,
        delivery_router: Optional[Any] = None,
        session_scope: str = "per_user",
        attribution: str = "[{sender}] ",
        timestamps: bool = False,
        timestamp_template: str = "[%a %Y-%m-%d %H:%M %Z] ",
        admission_gate: Optional[Any] = None,
        turn_lock_map: Optional["LockMap"] = None,
        surface_completion_reason: bool = False,
        defer_journal_completion: bool = False,
    ) -> None:
        self._histories: Dict[str, List[Dict[str, Any]]] = {}
        # Issue #3232: the per-turn lock map is keyed on the *resolved* storage
        # key (unified user id when an identity resolver is configured), so
        # serialisation already holds within one adapter. When several adapters
        # resolve the same human to one unified session, BotOS injects a single
        # shared ``LockMap`` here so those adapters share one lock per resolved
        # id and turns run serially across platforms — no interleaved transcript.
        # Absent injection (single-adapter / direct use) each manager keeps its
        # own map, preserving today's behaviour exactly.
        self._locks = turn_lock_map if turn_lock_map is not None else LockMap()
        self._agent_locks: "weakref.WeakKeyDictionary[Any, asyncio.Lock]" = weakref.WeakKeyDictionary()
        self._max_history = max_history
        self._store = store
        self._platform = platform
        # Receiving channel/account name stamped by the gateway or BotOS so
        # per-turn ``SessionSource`` preserves account provenance (#7863).
        self._account: Optional[str] = None
        # Tells two bots of one platform apart in the shared inbound journal.
        self._bot_key = ""
        self._last_active: Dict[str, float] = {}
        self._mirror_tasks: set = set()  # saves started by _add_mirror_entry_sync
        self._pending_append_tasks: set = set()  # refused appends waiting for the turn lock
        self._append_generation: Dict[str, int] = {}  # bumped by reset() per key
        self._append_epoch = 0  # bumped by reset_all()
        self._pending_append_queues: Dict[str, deque] = {}
        self._pending_append_workers: Dict[str, asyncio.Task] = {}
        self._job_turn_tasks: set = set()  # turns started by finished background jobs
        self._last_reset: Dict[str, float] = {}  # Track last reset time per user
        # Issue #3804: per-session in-flight turn counter (storage_key -> depth).
        # A key is present with a positive count while a turn is executing
        # against that cache; the memory-pressure sweep skips any such key so a
        # live turn is never aborted. Empty in normal steady state.
        self._in_flight: Dict[str, int] = {}
        # Group messages observed during a turn of their session. The turn writes
        # its own copy of the transcript, so they are added when it has done that.
        self._waiting_passive: Dict[str, List[Tuple[str, Dict[str, Any], Dict[str, str]]]] = {}
        # Issue #3804: per-session durable-flush marker (storage_key present iff
        # the in-memory cache is known to match a completed store write). Cleared
        # before each store write and set only after it fully succeeds, so a
        # failed/partial persist leaves the key absent and the memory-pressure
        # sweep never evicts the only current copy (would lose data).
        self._flushed: set[str] = set()
        # Keep the durable revision and whether its view included routing metadata.
        self._rewrite_bases: Dict[str, tuple[bytes, bool]] = {}
        # N4: optional inbound DLQ — when set, failed agent.chat() calls
        # are persisted for later replay. Default ``None`` preserves
        # legacy behaviour (exception bubbles up untouched).
        self._dlq = dlq
        # W1: optional cross-platform identity resolver. When set, the
        # session key is the resolver-returned unified user id, so the
        # same human pinging from multiple platforms shares one history.
        self._identity_resolver = identity_resolver
        # Issue #4661: optional identity-canonicalization seam. An
        # ``IdentityCanonicalizerProtocol`` (``canonicalize(platform,
        # raw_user_id) -> str`` — typically the active adapter itself, since
        # ``BasePlatformAdapter`` implements it) consulted on the raw platform
        # id *before* it enters the session key / resolver lookup, so a
        # platform-side id change for the *same* human (WhatsApp JID→LID, a
        # number↔UUID alias flip) collapses to one stable session instead of
        # silently forking history/memory/run-state. ``None`` (default) is the
        # identity function — behaviour is byte-for-byte unchanged.
        self._identity_canonicalizer = identity_canonicalizer
        # Ingress journal: optional durable message processing with dedup.
        # When set, messages are journaled before agent processing for
        # crash recovery and webhook redelivery protection.
        self._ingress_journal = ingress_journal
        # Platform awareness: channel directory and injection flag
        self._channel_directory = channel_directory
        self._inject_session_context = inject_session_context
        # Issue #2372: the running gateway's DeliveryRouter. When set, each
        # agent turn registers a concrete ``BotOutboundMessenger`` into the
        # per-turn context so the built-in core ``send_message`` tool can
        # proactively reach the user mid-task. ``None`` preserves legacy
        # behaviour (the tool returns its "no gateway available" message).
        self._delivery_router = delivery_router
        self._last_journal_key = None  # Store key for delayed completion
        # Issue #5152: set of inbound journal keys deferred for delayed
        # completion. Unlike the single ``_last_journal_key`` slot, this holds
        # *every* in-flight deferred key so two concurrent turns (different
        # users run under different per-storage-key locks, so ``chat()`` is not
        # globally serialised) can never clobber one another — settling one
        # turn must never settle another turn's still-undelivered inbound.
        self._deferred_journal_keys: set[str] = set()
        # Issue #5152: when True, chat() does NOT mark the inbound journal
        # complete on clean exit; instead it stashes the journal key so the
        # adapter can call complete_last_journal_entry() *after* the reply is
        # durably delivered. This closes the window where a crash between
        # "agent finished" and "reply sent" would settle the inbound (no
        # replay) yet lose the user's reply. Default False keeps the legacy
        # settle-on-agent-completion behaviour byte-for-byte unchanged.
        self._defer_journal_completion = defer_journal_completion
        # The other messages of a debounced burst, by the entry of its last one.
        self._burst_others: Dict[str, List[Dict[str, str]]] = {}
        # Pre-claimed journal keys for queued messages adopted when their turn runs.
        self._preclaimed_journal: Dict[Tuple[str, str, str, str], str] = {}
        # Run control for in-flight message handling
        self._run_control = run_control
        # Issue #3296: opt-in surfacing of *why* a turn ended. When True, a turn
        # that stops early (max_steps / cancelled / error) appends a concise,
        # user-safe note to the reply so a truncated or empty answer is no longer
        # silent. Off by default so clean completions and existing deployments
        # are byte-for-byte unchanged.
        self._surface_completion_reason = surface_completion_reason
        # Run timeout and active run tracking for cancellation support
        self._run_timeout = run_timeout
        self._active_runs: Dict[str, Any] = {}  # user_id -> InterruptController
        self._draining = False  # set once by ``drain()``: new messages get RESTART_NOTICE
        self._queued_turns = 0  # accepted turns that wait for a free run slot
        self._sends = 0  # messages that are on their way to the platform
        self._receiving_hooks = 0
        self._last_work = float("-inf")  # when a turn or a send last ended
        # id(controller) -> (controller, raw platform sender id, chat id). One entry
        # per run: two runs of one sender can share a key in ``_active_runs``.
        self._run_origins: Dict[int, Tuple[Any, str, str]] = {}
        # The last ``cancel_runs_where()`` check: a turn that still waits is dropped too.
        self._drop_turn: Optional[Callable[[str, str], bool]] = None
        # "queue" or "interrupt": what a new message does to its sender's running turn.
        self._busy_mode = "queue"
        # In-run progress liveness (Issue #2393): wall-clock timestamp of the
        # most recent real run progress (run start, streamed token/draft edit,
        # tool event). Channel health reads this via ``last_run_progress`` so a
        # long, actively-progressing run keeps the channel BUSY instead of being
        # restarted mid-run once its wall-clock crosses ``stuck_after``. A run
        # that emits nothing for ``stuck_after`` leaves this frozen and is still
        # correctly flagged STUCK.
        self._last_run_progress: Optional[float] = None
        # Per-user model overrides set via the /model command. Applied per-turn
        # inside the agent lock in chat() and restored afterwards so a shared
        # Agent instance never leaks one user's model to another. Keyed by
        # storage_key (same as _histories). Values are ModelOverride objects
        # (model + optional provider/base_url), never bare strings, so a switch
        # can rebuild the client instead of only renaming the model.
        self._model_overrides: dict[str, ModelOverride] = {}
        # Switches for the next turn only (/model --once), same keys. chat()
        # pops them; they are never persisted.
        self._model_override_once: dict[str, ModelOverride] = {}
        # Rebuilt clients for active overrides, per (agent, storage_key), so a
        # warm shared agent builds one client per switch instead of one per
        # turn. Restored/never leaked across users by chat()'s finally block.
        self._model_override_clients: weakref.WeakKeyDictionary = (
            weakref.WeakKeyDictionary()
        )
        # Bound the keys whose durable override has been consulted so warm
        # sessions avoid reading metadata on every turn.
        self._model_override_loaded: set = set()
        # storage_keys whose durable override still needs a successful clear
        # (a failed metadata write stays retryable instead of being forgotten).
        self._model_override_pending_clear: set[str] = set()
        # Per-session reentrant locks serialize override state transitions and
        # durable writes for that key across the event loop and executor
        # threads without letting one cold key's store I/O block another key.
        self._model_override_locks = weakref.WeakValueDictionary()
        self._model_override_locks_guard = threading.Lock()
        # Background cleanups for timed-out/cancelled executor turns that still
        # hold the shared agent lock until their worker actually stops.
        self._deferred_turn_cleanups: set = set()
        # Watchers and requests for a /stop across gateway replicas.
        self._remote_stop_tasks: set = set()
        # Prompt-cache-stability contract (Issue #3352): last prompt-prefix
        # signature seen per storage_key. The prefix is the cache-relevant
        # part of every request (model + tool schemas + system-prompt fp); a
        # signature change turn-over-turn means the provider prompt cache will
        # miss. Recorded here so the gateway can meter and surface that
        # invalidation instead of it happening silently. Keyed like _histories.
        self._prefix_sig: Dict[str, str] = {}
        # Optional GatewayMetrics registry. When a gateway wires one in, the
        # ``prompt_cache_invalidations_total`` counter is incremented on each
        # prefix drift. ``None`` (default) keeps direct/standalone use unchanged.
        self._metrics: Optional[Any] = None
        # Optional ``GatewayTraceHook``, set by a gateway that traces its turns
        # (Issue #8577). ``None`` (default) means no tracing.
        self._trace: Optional[Any] = None
        # Per-route toolset scope staged by a routing handler that cannot thread
        # ``tool_policy`` through the adapter's own ``chat()`` call (Issue #2298).
        # The gateway's injected on_message handler runs synchronously right
        # before the adapter's ``_session.chat()`` in the same dispatch, so it
        # stages the resolved policy here keyed by agent identity; ``chat()``
        # consumes-and-clears it when no explicit ``tool_policy`` was passed.
        # Keyed by ``id(agent)`` so a shared session serving multiple agents
        # never crosses policies.
        self._pending_tool_policies: Dict[int, Any] = {}
        # Per-tenant profile namespace staged by a routing handler (Issue #4341).
        # When a route resolves to a ``profile``, the gateway stages its
        # namespace here (keyed by ``id(agent)``, exactly like the tool-policy
        # seam) so the very next ``chat()`` for that agent enters the tenant
        # scope for the turn. ``chat()`` consumes-and-clears it and binds the
        # value into a per-turn ContextVar, so overlapping routed turns never
        # share a namespace. Empty/``None`` means unscoped — a route with no
        # profile never borrows another tenant's memory (fail-closed).
        self._pending_profile_namespaces: Dict[int, str] = {}
        # Fallback staging for callers that stage without an agent (or read
        # ``_storage_key`` outside a ``chat()`` turn): the most-recently staged
        # namespace, consumed once by the next ``chat()`` on any agent.
        self._staged_profile_namespace: Optional[str] = None
        # Session reset policy for automatic lifecycle management
        self._reset_policy = reset_policy or SessionResetPolicy(mode="none")
        # Per-user last agent-emitted presentation. ``chat()`` keeps the return
        # type ``str`` for backward compatibility; when an agent (or hook)
        # returns a MessagePresentation/AgentReply, the portable presentation is
        # captured here so channel adapters can render interactive UI via the
        # existing per-channel renderers (text fallback otherwise). Keyed by
        # storage_key and consumed via ``pop_last_presentation``.
        self._last_presentation: Dict[str, Any] = {}
        # Track storage keys we've already fired SESSION_START for, so the
        # hook fires exactly once per session lifetime (until reset).
        self._seen_sessions: set = set()
        # Per-session hook context captured when SESSION_START fires, keyed by
        # storage_key: (HookRunner, agent_name). Lets any clear path emit
        # SESSION_END with the *correct* runner/agent — never another user's.
        self._session_hook_context: Dict[str, Any] = {}
        # Group/channel session scope (Issue #2376). ``per_user`` (default)
        # preserves today's per-sender isolation. ``per_chat`` routes a
        # group/channel chat to a single shared session keyed by
        # ``(platform, chat_id, thread_id)`` so the agent sees one coherent
        # multi-party transcript, and prefixes each turn with the sender so
        # statements can be attributed. DMs always stay per_user even when
        # ``per_chat`` is set, so private conversations never collide.
        scope = (session_scope or "per_user").strip().lower()
        if scope not in ("per_user", "per_chat"):
            logger.warning(
                "Unknown session_scope %r; falling back to 'per_user'", session_scope
            )
            scope = "per_user"
        self._session_scope = scope
        # Attribution template applied to each turn's content in per_chat mode.
        # Supports ``{sender}`` and ``{time}`` placeholders. Empty disables it.
        self._attribution = attribution if attribution is not None else "[{sender}] "
        # Temporal grounding (Issue #2834): when enabled, each inbound turn is
        # prefixed with its real arrival time so the always-on gateway agent can
        # reason about "now", conversation gaps and relative-time requests.
        # Applied to both per_user (DM) and per_chat (group) scopes; the prefix
        # is stripped-then-re-rendered so replayed history never accumulates it.
        self._timestamps = bool(timestamps)
        self._timestamp_template = (
            timestamp_template if timestamp_template else "[%a %Y-%m-%d %H:%M %Z] "
        )
        # Optional history compaction. When configured, older turns are
        # summarised (instead of hard-truncated) once history exceeds the
        # configured budget, so long-lived conversations retain context.
        # Default ``None`` preserves the legacy tail-slice truncation.
        #
        # We store only the *config* and build a fresh ``ContextCompactor``
        # per ``_save_history`` call. The core compactor carries mutable
        # per-conversation state (iterative summary, anti-thrashing streaks),
        # so a single shared instance would leak context across users and
        # race under concurrent saves on the executor thread pool.
        # Issue #2454: optional gateway-wide inbound admission gate. When set,
        # each turn must acquire a global concurrency slot (bounded by
        # ``max_concurrent_runs``) before its per-user lock, with a bounded
        # wait queue and a declared overflow policy. ``None`` preserves the
        # legacy behaviour (every inbound turn dispatches immediately, only
        # per-user serialisation applies).
        self._admission_gate = admission_gate
        self._compaction_config = compaction
        # Probe availability once so behaviour/tests can detect whether
        # compaction is active without sharing the stateful instance.
        self._compaction_enabled = self._build_compactor(compaction) is not None
        # Code-skew guard (Issue #2460): capture the wrapper code fingerprint at
        # startup so a later in-place update (git pull / pip install -U) is
        # caught before a hot operation (e.g. /model) triggers a first-use lazy
        # import against changed code. Best-effort and fail-open; capturing here
        # (rather than on first /model use) also guards the very first call and
        # pre-resolves the comparison predicate while imports are known-good.
        try:
            from ._commands import capture_boot_fingerprint

            capture_boot_fingerprint(self)
        except Exception:
            pass

    def attach_gateway_runtime(self, runtime: Any) -> None:
        """Wire the gateway reliability seams into this session manager.

        Implements the core ``SupportsGatewayRuntime`` contract so the gateway
        injects the identity resolver, delivery router, admission gate, and
        shared per-turn lock map through one typed call instead of four
        duck-typed private-attribute splices. Only seams present (non-``None``)
        on ``runtime`` are applied; a ``None`` seam leaves the existing value
        untouched.

        Args:
            runtime: A ``GatewayRuntimeSeams`` carrier (or any object exposing
                the same optional attributes).
        """
        identity_resolver = getattr(runtime, "identity_resolver", None)
        if identity_resolver is not None:
            self._identity_resolver = identity_resolver
        # Issue #4661: adopt an identity-canonicalization seam when the runtime
        # carries one (an ``IdentityCanonicalizerProtocol``, e.g. the active
        # adapter itself), so a volatile platform id is stabilised before it
        # keys a session. Absent seam leaves the identity default untouched.
        identity_canonicalizer = getattr(runtime, "identity_canonicalizer", None)
        if identity_canonicalizer is not None:
            self._identity_canonicalizer = identity_canonicalizer
        delivery_router = getattr(runtime, "delivery_router", None)
        if delivery_router is not None:
            self._delivery_router = delivery_router
        admission_gate = getattr(runtime, "admission_gate", None)
        if admission_gate is not None:
            self._admission_gate = admission_gate
        turn_lock_map = getattr(runtime, "turn_lock_map", None)
        if turn_lock_map is not None:
            self._locks = turn_lock_map

    @staticmethod
    def _build_compactor(compaction: Optional[Any]) -> Optional[Any]:
        """Lazily construct a ``ContextCompactor`` from a compaction config.

        Accepts a ``SessionCompactionConfigSchema`` (or any object/dict with
        the same fields). Returns ``None`` when compaction is disabled or the
        core compaction engine is unavailable, in which case the manager falls
        back to the legacy tail-slice truncation.
        """
        if compaction is None:
            return None

        # Normalise to attribute access from either a pydantic model or dict.
        def _get(name, default=None):
            if isinstance(compaction, dict):
                return compaction.get(name, default)
            return getattr(compaction, name, default)

        if not _get("enabled", False):
            return None

        strategy = _get("strategy", "summarize")
        max_tokens = _get("max_tokens", None)
        max_messages = _get("max_messages", 100)
        keep_recent = _get("keep_recent", 10)

        try:
            from praisonaiagents.compaction import ContextCompactor, CompactionStrategy
        except Exception as e:  # pragma: no cover — optional dependency
            logger.warning(
                "Compaction requested but praisonaiagents.compaction is unavailable: %s",
                e,
            )
            return None

        try:
            strategy_enum = CompactionStrategy(strategy)
        except ValueError:
            logger.warning(
                "Unknown compaction strategy %r; falling back to 'summarize'", strategy
            )
            strategy_enum = CompactionStrategy.SUMMARIZE

        # Message-count budgets are translated to a rough token budget so the
        # core token-based compactor triggers at the intended history length.
        # ~4 chars/token and an estimated ~80 tokens/message keeps this simple
        # and avoids touching the core engine. NOTE: this is only an estimate —
        # actual compaction depth varies with message size. The caller keeps
        # ``max_history`` as a hard upper bound so short-message bots never grow
        # in-memory history unbounded before the token threshold is reached.
        if max_tokens is None:
            max_tokens = max(1, int(max_messages) * 80)

        try:
            return ContextCompactor(
                max_tokens=int(max_tokens),
                strategy=strategy_enum,
                preserve_recent=int(keep_recent),
            )
        except Exception as e:  # pragma: no cover — defensive
            logger.warning("Failed to build ContextCompactor: %s", e)
            return None

    def _attribute(self, prompt: str, sender: str) -> str:
        """Prefix *prompt* with the sender per the attribution template.

        Used in ``per_chat`` scope so a multi-party transcript records who
        said what (Issue #2376). The template supports ``{sender}`` and
        ``{time}`` placeholders; an empty template or missing sender leaves
        the prompt unchanged. Best-effort — any formatting error falls back
        to the original prompt so a malformed template never breaks chat.

        The ``sender`` is a third-party-controlled platform display name /
        title, so it is neutralised (newlines collapsed, control chars
        stripped, length-bounded) before interpolation so a hostile name
        cannot masquerade as a fake system directive in the prompt the model
        re-reads every turn (Issue #3313). A well-behaved name is unchanged.
        """
        if not self._attribution or not sender:
            return prompt
        # ``sender`` is a raw, third-party-controlled platform display name /
        # group title. Neutralise it before interpolation so an embedded
        # newline can't masquerade as a fake heading / system directive in
        # the per-turn prompt prefix (prompt-injection defence, on by default).
        try:
            from praisonaiagents.session.context import neutralize_untrusted_text
            safe_sender = neutralize_untrusted_text(sender)
        except Exception:  # pragma: no cover — never break chat over sanitising
            # If the core helper is unavailable (older ``praisonaiagents``), the
            # fallback must still mirror its guarantees so a platform-controlled
            # name can't recreate the injected prompt structure: collapse every
            # newline-like separator, strip control chars, bound length.
            raw = str(sender)
            for _sep in ("\r\n", "\r", "\n", "\u2028", "\u2029", "\u0085"):
                raw = raw.replace(_sep, " ")
            raw = "".join(c if c >= " " or c == "\t" else " " for c in raw)
            safe_sender = " ".join(raw.split())[:240]
        try:
            prefix = self._attribution.format(
                sender=safe_sender,
                time=datetime.now().strftime("%H:%M"),
            )
        except (KeyError, IndexError, ValueError) as e:  # pragma: no cover — defensive
            logger.warning("Invalid attribution template %r: %s", self._attribution, e)
            return prompt
        return f"{prefix}{prompt}"

    def _with_timestamp(
        self, content: str, received_at: Optional[datetime] = None
    ) -> str:
        """Prefix *content* with its real arrival time (Issue #2834).

        Grounds the always-on gateway agent in "now": the model sees each turn's
        true arrival time so it can compute relative-time requests ("in 2 hours")
        and reason about conversation gaps. ``received_at`` is the platform's
        real receive time when the caller has it, else ``datetime.now()``.

        The prefix is de-duplicated (``strip_leading_timestamps`` first) so a
        replayed message is stamped exactly once instead of accumulating. Any
        formatting error falls back to the un-stamped content so a malformed
        template never breaks chat.
        """
        if not self._timestamps or not content:
            return content
        base = strip_leading_timestamps(content)
        # Default to a timezone-aware UTC "now" so ``%Z`` in the template renders
        # a real label (``UTC``) instead of an empty string (which would leave a
        # stray space before ``]``). A caller-supplied ``received_at`` is used as-is.
        stamp_at = received_at or datetime.now(timezone.utc)
        try:
            prefix = stamp_at.strftime(self._timestamp_template)
        except (ValueError, TypeError) as e:  # pragma: no cover — defensive
            logger.warning(
                "Invalid timestamp_template %r: %s", self._timestamp_template, e
            )
            # Return the de-duplicated base (not the original content) so a
            # malformed template never re-preserves a stale prefix on replay.
            return base
        return f"{prefix}{base}"

    def _scope_for(self, chat_type: str = "") -> str:
        """Resolve the effective session scope for a given chat type.

        ``per_chat`` only applies to multi-party chat types (group/channel,
        or an undisambiguated ``unknown`` group on platforms like Telegram
        supergroups). Direct messages always stay ``per_user`` so private
        conversations are never merged into a shared transcript.

        Callers that only have a ``chat_id`` (e.g. ``reset()`` from a ``/new``
        handler) should derive ``chat_type`` via :func:`detect_chat_type`
        before calling so a DM never falls through to ``per_chat`` — see
        ``_storage_key``, which does this automatically.
        """
        if self._session_scope != "per_chat":
            return "per_user"
        if chat_type and chat_type.lower() in ("direct", "dm", "private"):
            return "per_user"
        return "per_chat"

    def _canonical_user_id(self, user_id: str) -> str:
        """Stabilise a volatile raw platform id before it keys a session.

        Applies the optional identity-canonicalization seam (Issue #4661): an
        ``IdentityCanonicalizerProtocol`` (``canonicalize(platform,
        raw_user_id) -> str`` — typically the active adapter, since
        ``BasePlatformAdapter`` implements it) wired in via
        ``__init__``/``attach_gateway_runtime``. Lets a platform-side id change
        for the same human (WhatsApp JID→LID, a number↔UUID alias flip) collapse
        to one stable session key instead of silently forking. No-op (identity)
        when none is wired, and fail-open: any error falls back to the raw id so
        a buggy canonicalizer can never break session keying.
        """
        canonicalizer = self._identity_canonicalizer
        if canonicalizer is None:
            return user_id
        try:
            canonical = canonicalizer.canonicalize(self._platform, user_id)
        except Exception as e:  # pragma: no cover — defensive, never break keying
            logger.warning("identity canonicalizer failed: %s", e)
            return user_id
        return canonical if isinstance(canonical, str) and canonical else user_id

    def _storage_key(
        self,
        user_id: str,
        *,
        account: str = "",
        chat_id: str = "",
        thread_id: str = "",
        chat_type: str = "",
        _include_profile: bool = True,
    ) -> str:
        """Resolve a raw platform user id to the in-memory/store key.

        With an identity resolver this is the unified user id; without
        one, behaviour is unchanged (raw ``user_id``).

        When ``session_scope='per_chat'`` and the message arrives in a
        group/channel (``chat_id`` present, not a DM), the key is shared
        across participants — ``{platform}:acct:{account}:chat:{chat_id}:{thread_id}`` —
        so the agent sees one coherent multi-party transcript (Issue #2376).
        ``account`` namespaces the key so two gateway accounts on the same
        platform that happen to reuse a chat/thread id never collide.

        ``chat_type`` is derived from ``chat_id`` when omitted (e.g. a
        ``reset()`` call from a ``/new`` handler that only has the chat id)
        so a DM never accidentally resolves to a shared per_chat key.
        """
        effective_chat_type = chat_type
        if (
            not effective_chat_type
            and chat_id
            and self._session_scope == "per_chat"
        ):
            try:
                from .delivery import detect_chat_type
                effective_chat_type = detect_chat_type(self._platform, chat_id)
            except Exception:  # pragma: no cover — defensive
                effective_chat_type = ""
        if self._scope_for(effective_chat_type) == "per_chat" and chat_id:
            prefix = self._platform or "bot"
            account_key = account or "default"
            base = f"{prefix}:acct:{account_key}:chat:{chat_id}:{thread_id}"
        else:
            # Issue #4661: canonicalise a volatile platform id to a stable one
            # BEFORE it enters the session key or the link/pairing resolver, so
            # a platform-side id change for the same human (WhatsApp JID→LID, a
            # number↔UUID alias flip) resolves to one session rather than
            # silently forking. No-op (identity) when no normalizer is wired.
            canonical_user_id = self._canonical_user_id(user_id)
            if self._identity_resolver is not None and self._platform:
                try:
                    base = self._identity_resolver.resolve(
                        self._platform, canonical_user_id
                    )
                except Exception as e:  # pragma: no cover — defensive
                    logger.warning("identity resolver failed: %s", e)
                    base = canonical_user_id
            else:
                base = canonical_user_id
        # Per-tenant memory isolation (Issue #4341): when a route resolved to a
        # ``profile``, its namespace is bound turn-locally in ``_ACTIVE_PROFILE_NS``
        # so every storage key is prefixed with the tenant scope. Reading the
        # ContextVar (not a shared field) means a key recomputed after an await
        # point always uses *this* turn's tenant — an overlapping route for
        # another tenant can never rewrite it. This keys memory/session state per
        # profile so two routes on one process never share a transcript. A route
        # with no profile stays unprefixed and never falls into a tenant's scope.
        # Prefer the turn-local binding; fall back to the instance staging only
        # when no turn is active (e.g. a direct ``_storage_key`` read before
        # ``chat()`` runs). The ContextVar never leaks across turns because
        # ``chat()`` resets it in ``finally``; the staged field is consumed by
        # the next ``chat()`` so it cannot silently persist either.
        if not _include_profile:
            return base
        profile_ns = _ACTIVE_PROFILE_NS.get()
        if profile_ns is None:
            routed = self._routed_turn()
            profile_ns = routed[3] if routed else self._staged_profile_namespace
        return self._profile_storage_key(base, profile_ns)

    @staticmethod
    def _profile_storage_key(base: str, profile: Optional[str]) -> str:
        return f"profile:{profile}:{base}" if profile else base

    def _delivery_activity(
        self, session_id: str, chat_id: str, thread_id: str, account: str,
        profiles: set[str],
    ) -> tuple[bool, Optional[float]]:
        """Snapshot activity for a native delivery without consuming staged state."""
        base_keys = {
            self._storage_key(session_id, _include_profile=False),
            self._storage_key(session_id, chat_id=chat_id, thread_id=thread_id,
                              account=account, _include_profile=False),
        }
        keys = base_keys | {
            self._profile_storage_key(base, profile) for base in base_keys for profile in profiles
        }
        busy = any(k in self._active_runs or self._in_flight.get(k, 0) for k in keys)
        newest = max((self._last_active[k] for k in keys if k in self._last_active), default=None)
        return busy, None if newest is None else max(0.0, time.monotonic() - newest)

    def _persist_key(self, storage_key: str) -> str:
        """Derive the persistent-store key from an in-memory storage key.

        With a resolver, ``storage_key`` is already the unified user id
        and is used directly. Without a resolver, the legacy
        ``bot_{platform}_{user_id}`` prefix is preserved for back-compat.
        """
        if self._identity_resolver is not None and self._platform:
            return storage_key
        prefix = f"bot_{self._platform}" if self._platform else "bot"
        return f"{prefix}_{storage_key}"

    def _session_key(self, user_id: str, **route: str) -> str:
        """Persistent-store key for a raw platform user id (back-compat API).

        Accepts optional ``chat_id``/``thread_id``/``chat_type`` so per_chat
        scope persists to a shared key (Issue #2376); without them behaviour
        is unchanged.
        """
        return self._persist_key(self._storage_key(user_id, **route))

    # ------------------------------------------------------------------
    # Runtime model switch (/model) — Issue #7486
    # ------------------------------------------------------------------
    #
    # The override is a ModelOverride (model + optional provider/base_url).
    # chat() applies it inside the per-agent lock for that turn only, swapping
    # in a rebuilt client when the provider/endpoint changed, and restores the
    # shared agent afterwards. The non-secret parts are written through the
    # session store's existing metadata surface so a gateway restart keeps the
    # switch (except a --once switch, which stays in memory); the API key is
    # re-resolved from the agent/environment, never stored.

    def _remember_agent_config(self, agent: Agent) -> None:
        """Capture the agent's unchanged configured LLM settings."""
        try:
            snapshot = capture_agent_config(agent)
            with _SHARED_AGENT_STATE_GUARD:
                _SHARED_AGENT_SNAPSHOTS[agent] = snapshot
        except TypeError:  # pragma: no cover - unhashable/unweakrefable fake
            pass

    def _configured_agent_view(self, agent: Agent):
        """Return a view of the agent's stable configured settings."""
        try:
            with _SHARED_AGENT_STATE_GUARD:
                snapshot = _SHARED_AGENT_SNAPSHOTS.get(agent)
        except TypeError:  # pragma: no cover - unhashable/unweakrefable fake
            snapshot = None
        if snapshot is None:
            snapshot = capture_agent_config(agent)
            try:
                with _SHARED_AGENT_STATE_GUARD:
                    _SHARED_AGENT_SNAPSHOTS[agent] = snapshot
            except TypeError:
                pass
        return configured_agent_view(agent, snapshot)

    def _override_key_lock(self, storage_key: str) -> threading.RLock:
        with self._model_override_locks_guard:
            lock = self._model_override_locks.get(storage_key)
            if lock is None:
                # Holders and waiters keep a strong reference via their
                # context manager. The registry only tracks live locks.
                lock = threading.RLock()
                self._model_override_locks[storage_key] = lock
            return lock

    def _mark_model_override_loaded(self, storage_key: str) -> None:
        with self._model_override_locks_guard:
            if len(self._model_override_loaded) >= _MODEL_OVERRIDE_LOOKUP_LIMIT:
                if storage_key in self._model_override_loaded:
                    return
                self._model_override_loaded.pop()
            self._model_override_loaded.add(storage_key)

    def set_model_override(
        self,
        user_id: str,
        override: Any,
        *,
        agent: Agent | None = None,
        once: bool = False,
    ) -> tuple[ModelOverride, bool]:
        """Store a runtime model switch and persist its non-secret parts.

        With *once* the switch applies to the next turn only: it stays in
        memory and leaves a saved switch untouched.

        When *agent* is given the switch is validated (and its client built)
        up front, so an unusable provider/base_url fails at the command rather
        than on the next turn. The build uses the shared configured snapshot
        rather than a transient per-turn swap on a shared agent. Returns
        ``(override, persisted)``.
        """
        resolved = coerce_override(override)
        if resolved is None:
            raise ValueError("A model override is required")
        storage_key = self._storage_key(user_id)
        if agent is not None and hasattr(agent, "llm"):
            view = self._configured_agent_view(agent)
            if needs_new_client(view, resolved):
                kind, client = build_client(view, resolved)
                self._cache_override_client(
                    agent, storage_key, resolved, kind, client,
                    settings_key=getattr(view, "_snapshot_key", None),
                )
        if once:
            self._model_override_once[storage_key] = resolved
            return resolved, False
        with self._override_key_lock(storage_key):
            self._model_override_once.pop(storage_key, None)
            self._model_overrides[storage_key] = resolved
            self._mark_model_override_loaded(storage_key)
            persisted = self._persist_model_override(storage_key, resolved)
            if persisted:
                # Only a successful durable write supersedes an older pending
                # clear; otherwise the later retry must not erase this switch.
                self._model_override_pending_clear.discard(storage_key)
        return resolved, persisted

    def get_model_override(self, user_id: str) -> ModelOverride | None:
        """Return the effective runtime switch for *user_id*, if any.

        Falls back to the durable copy on the session record. Recent lookups
        are cached, and a saved switch survives a gateway restart.
        """
        storage_key = self._storage_key(user_id)
        # Read cached switches without waiting on another key's store I/O.
        # An in-memory manager has no durable state to load on a miss.
        cached = self._model_overrides.get(storage_key)
        if cached is not None or self._store is None:
            return cached
        if (
            storage_key not in self._model_override_pending_clear
            and storage_key in self._model_override_loaded
        ):
            return None
        with self._override_key_lock(storage_key):
            cached = self._model_overrides.get(storage_key)
            if cached is not None:
                return cached
            if storage_key in self._model_override_pending_clear:
                # A prior durable clear failed; retry it until it succeeds, and
                # do not rehydrate the stale record back into memory while
                # pending. The per-key lock keeps this write ordered with a new
                # set_model_override write for the same key.
                if self._clear_durable_model_override(storage_key):
                    self._model_override_pending_clear.discard(storage_key)
                return None
            if storage_key not in self._model_override_loaded:
                self._rehydrate_model_override(storage_key)
            return self._model_overrides.get(storage_key)

    def _has_durable_metadata(self) -> bool:
        return callable(getattr(self._store, "update_session_metadata", None))

    def _clear_durable_model_override(self, storage_key: str) -> bool:
        """Attempt a durable clear; return True when no durable write is pending."""
        if not self._has_durable_metadata():
            return True
        return self._persist_model_override(storage_key, None)

    def clear_model_override(self, user_id: str) -> bool:
        """Drop the in-memory and durable switch for *user_id* (e.g. ``/new``).

        Keeps Issue #4318 fixed: after a reset the next turn really is back on
        the agent's configured model, including after a restart (the durable
        copy is cleared too). The durable clear is attempted even when the
        cached read found nothing, so a transient read failure cannot suppress
        it; failed writes stay pending and retryable.
        """
        storage_key = self._storage_key(user_id)
        with self._override_key_lock(storage_key):
            self._model_override_once.pop(storage_key, None)
            override = self._model_overrides.pop(storage_key, None)
            if (
                override is None
                and storage_key not in self._model_override_pending_clear
            ):
                override = self.get_model_override(user_id)
                self._model_overrides.pop(storage_key, None)
            self._mark_model_override_loaded(storage_key)
            for cached_agent in list(self._model_override_clients):
                self._model_override_clients[cached_agent].pop(storage_key, None)
            had_override = override is not None
            if self._has_durable_metadata():
                if not self._clear_durable_model_override(storage_key):
                    self._model_override_pending_clear.add(storage_key)
                    logger.warning(
                        "Failed to clear persisted model override for %s; "
                        "keeping the clear pending for retry",
                        storage_key,
                    )
                    return False
            self._model_override_pending_clear.discard(storage_key)
            return had_override

    def _persist_model_override(
        self, storage_key: str, override: ModelOverride | None
    ) -> bool:
        """Write the non-secret switch onto the existing session record."""
        store = self._store
        update = getattr(store, "update_session_metadata", None)
        if not callable(update):
            # A minimal SessionStoreProtocol implementation keeps the switch
            # in memory only; behaviour matches the pre-fix wrapper there.
            return False
        payload = override.to_metadata() if override is not None else {}
        try:
            return bool(
                update(
                    self._persist_key(storage_key),
                    **{MODEL_OVERRIDE_METADATA_KEY: payload},
                )
            )
        except Exception as e:  # noqa: BLE001 - persistence is best-effort
            logger.warning("Failed to persist model override: %s", e)
            return False

    def _maybe_rehydrate_model_override(self, storage_key: str) -> ModelOverride | None:
        """Restore a persisted switch when its load state is cold."""
        with self._override_key_lock(storage_key):
            if storage_key in self._model_override_pending_clear:
                if self._clear_durable_model_override(storage_key):
                    self._model_override_pending_clear.discard(storage_key)
                return self._model_overrides.get(storage_key)
            if storage_key in self._model_override_loaded:
                return self._model_overrides.get(storage_key)
            return self._rehydrate_model_override(storage_key)

    def _looks_like_unconfirmed_empty_read(
        self, store: Any, storage_key: str, session: Any
    ) -> bool:
        """Detect a store's empty-session fallback after a transient I/O error."""
        metadata = getattr(session, "metadata", None) or {}
        messages = getattr(session, "messages", None) or []
        if metadata or messages:
            return False
        path_getter = getattr(store, "_get_session_path", None)
        if not callable(path_getter):
            return False
        try:
            return os.path.exists(path_getter(self._persist_key(storage_key)))
        except Exception:  # pragma: no cover - defensive
            return False

    def _rehydrate_model_override(self, storage_key: str) -> ModelOverride | None:
        """Restore a persisted switch for *storage_key* from the session store."""
        with self._override_key_lock(storage_key):
            if storage_key in self._model_overrides:
                return self._model_overrides[storage_key]
            store = self._store
            get_session = getattr(store, "get_session", None)
            if not callable(get_session):
                self._mark_model_override_loaded(storage_key)
                return None
            try:
                session = get_session(self._persist_key(storage_key))
            except Exception as e:  # noqa: BLE001 - a bad record must not block chat
                # Do not cache a failed read as a confirmed miss; leave the key
                # unloaded so a later attempt can retry.
                logger.debug("Could not read persisted model override: %s", e)
                return None
            if session is None:
                self._mark_model_override_loaded(storage_key)
                return None
            metadata = getattr(session, "metadata", None) or {}
            payload = metadata.get(MODEL_OVERRIDE_METADATA_KEY)
            if payload is None and self._looks_like_unconfirmed_empty_read(
                store, storage_key, session
            ):
                # DefaultSessionStore returns an empty SessionData on a
                # transient read failure; treat that as retryable, not as a
                # confirmed absence of the override.
                return None
            self._mark_model_override_loaded(storage_key)
            override = ModelOverride.from_metadata(payload)
            if override is not None:
                self._model_overrides[storage_key] = override
            return override

    def _cache_override_client(
        self,
        agent: Agent,
        storage_key: str,
        override: ModelOverride,
        kind: str,
        client: Any,
        *,
        settings_key: Any = None,
    ) -> None:
        try:
            per_agent = self._model_override_clients.get(agent)
            if per_agent is None:
                per_agent = {}
                self._model_override_clients[agent] = per_agent
            per_agent[storage_key] = (
                override.fingerprint(), settings_key, kind, client,
            )
        except TypeError:  # pragma: no cover - unhashable/unweakrefable fake
            pass

    def _apply_model_override(
        self,
        agent: Agent,
        storage_key: str,
        override: ModelOverride,
    ):
        """Apply *override* to *agent* for one turn; return the restore callable."""
        if not hasattr(agent, "llm"):
            return None
        view = self._configured_agent_view(agent)
        if not needs_new_client(view, override):
            # Model-only switch on a plain OpenAI agent: renaming the model and
            # dropping the cached dispatcher makes the next turn rebuild its
            # client against the new name (core Agent.switch_model's contract).
            return swap_agent_model(agent, override)

        settings_key = getattr(view, "_snapshot_key", None)
        cached = None
        per_agent = self._model_override_clients.get(agent)
        if per_agent is not None:
            cached = per_agent.get(storage_key)
        if (
            cached is not None
            and cached[0] == override.fingerprint()
            and cached[1] == settings_key
        ):
            kind, client = cached[2], cached[3]
        else:
            kind, client = build_client(view, override)
            self._cache_override_client(
                agent, storage_key, override, kind, client,
                settings_key=settings_key,
            )
        return swap_agent_client(agent, override, kind, client)

    def _durable_override_storage_keys(self) -> set[str]:
        """Storage keys in this manager's namespace that may hold an override."""
        store = self._store
        list_sessions = getattr(store, "list_sessions", None)
        if not callable(list_sessions):
            return set()
        try:
            sessions = list_sessions(limit=10**9)
        except Exception as e:  # noqa: BLE001 - best-effort global reset
            logger.warning("Could not list sessions for model override reset: %s", e)
            return set()
        prefix: str | None = None
        if self._identity_resolver is None:
            base_prefix = f"bot_{self._platform}" if self._platform else "bot"
            prefix = f"{base_prefix}_"
        keys: set[str] = set()
        for info in sessions or []:
            session_id = info.get("session_id") or info.get("id")
            if not isinstance(session_id, str) or not session_id:
                continue
            if prefix is not None:
                if not session_id.startswith(prefix):
                    continue
                keys.add(session_id[len(prefix):])
            elif self._identity_resolver is not None and self._platform:
                # Store keys are unified user ids (see ``_persist_key``) and
                # carry no platform marker of their own, so only accept
                # sessions the resolver maps back to this platform. Another
                # platform's sessions sharing the store keep their persisted
                # overrides.
                if self._session_in_identity_namespace(session_id):
                    keys.add(session_id)
            else:
                keys.add(session_id)
        return keys

    def _session_in_identity_namespace(self, session_id: str) -> bool:
        """Whether a unified-id store key belongs to this platform.

        A unified user id is in this namespace when the resolver links it
        back to this platform, or when it is the resolver's documented
        unlinked fallback ``f"{platform}:{user_id}"`` for this platform.
        """
        resolver = self._identity_resolver
        links_for = getattr(resolver, "links_for", None)
        if callable(links_for):
            try:
                links = links_for(session_id)
            except Exception as e:  # noqa: BLE001 - best-effort global reset
                logger.warning(
                    "Could not list identity links for %s: %s", session_id, e
                )
                links = []
            if links:
                return any(
                    getattr(link, "platform", None) == self._platform for link in links
                )
        return session_id.startswith(f"{self._platform}:")

    def _get_lock(self, user_id: str, **route: str) -> asyncio.Lock:
        """Get or create an asyncio.Lock for *user_id* (storage-keyed)."""
        key = self._storage_key(user_id, **route)
        return self._locks.get(key)

    def _get_agent_lock(self, agent: "Agent") -> _AgentTurnLock:
        """Get or create the process-wide lock for a shared *agent* instance.

        Different channel managers can route to the same ``Agent`` object; the
        lock must be shared across them so override installation, the turn and
        restoration cannot interleave and one manager cannot capture another
        manager's temporary client as its configured baseline.
        """
        try:
            with _SHARED_AGENT_STATE_GUARD:
                lock = _SHARED_AGENT_LOCKS.get(agent)
                if lock is None:
                    lock = _AgentTurnLock()
                    _SHARED_AGENT_LOCKS[agent] = lock
            return lock
        except TypeError:  # pragma: no cover - unhashable fake
            lock = self._agent_locks.get(agent)
            if lock is None:
                lock = _AgentTurnLock()
                self._agent_locks[agent] = lock
            return lock

    def _maybe_fire_session_start(self, agent: "Agent", user_id: str, **route: str) -> None:
        """Fire SESSION_START once per session lifetime (no-op without hooks)."""
        storage_key = self._storage_key(user_id, **route)
        if storage_key in self._seen_sessions:
            return
        self._seen_sessions.add(storage_key)
        try:
            from ._protocol_mixin import fire_session_start, _resolve_runner_from_agent
            runner = _resolve_runner_from_agent(agent)
            agent_name = getattr(agent, "agent_name", None) or getattr(agent, "name", "bot")
            # Remember this session's runner+agent so any clear path can fire
            # SESSION_END with the correct context (never another user's agent).
            if runner is not None:
                self._session_hook_context[storage_key] = (runner, agent_name)
            fire_session_start(
                runner,
                session_id=storage_key,
                platform=self._platform,
                agent_name=agent_name,
            )
        except Exception as e:
            logger.debug("SESSION_START emit error (non-fatal): %s", e)

    def _agent_run_stage(
        self, agent: "Agent", storage_key: str, correlation_id: Optional[str]
    ) -> Any:
        """Trace scope for the part of a turn that runs the agent (Issue #8577)."""
        if self._trace is None:
            return nullcontext()
        return self._trace.stage(
            "agent.run",
            correlation_id=correlation_id,
            session=storage_key,
            agent=getattr(agent, "agent_name", None) or getattr(agent, "name", None),
            platform=self._platform,
        )

    def _check_prefix_stability(self, agent: "Agent", storage_key: str) -> None:
        """Meter prompt-cache prefix drift for this turn (Issue #3352).

        Computes the agent's cache-relevant prefix signature (model + sorted
        tool names + system-prompt fingerprint) *after* the per-turn tool/model
        swaps are applied, and compares it to the last signature for this
        session. On a change — the one auditable point where provider prompt
        caching is knowingly sacrificed — it increments an optional metric and
        fires the advisory PROMPT_PREFIX_INVALIDATED hook. Best-effort: any
        failure is swallowed so metering never breaks a turn.
        """
        try:
            from praisonaiagents.agent.prompt_cache import prompt_prefix_signature
            sig = prompt_prefix_signature(agent)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("prompt prefix signature error (non-fatal): %s", e)
            return
        last = self._prefix_sig.get(storage_key)
        self._prefix_sig[storage_key] = sig
        if last is None or last == sig:
            return
        if self._metrics is not None:
            try:
                self._metrics.inc("prompt_cache_invalidations_total")
            except Exception:  # pragma: no cover - defensive
                pass
        try:
            from ._protocol_mixin import (
                fire_prompt_prefix_invalidated,
                _resolve_runner_from_agent,
            )
            runner = _resolve_runner_from_agent(agent)
            agent_name = getattr(agent, "agent_name", None) or getattr(agent, "name", "bot")
            fire_prompt_prefix_invalidated(
                runner,
                session_id=storage_key,
                old_sig=last,
                new_sig=sig,
                agent_name=agent_name,
                reason="tools/model",
            )
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("PROMPT_PREFIX_INVALIDATED emit error (non-fatal): %s", e)

    def _fire_session_end(self, storage_key: str, reason: str = "clear") -> None:
        """Emit SESSION_END for *storage_key* if a session was open, then forget it.

        Idempotent and best-effort: a no-op when the session was never seen or
        no hook runner was captured. Used by every session-clear path (explicit
        reset, policy auto-reset, stale reaping, reset_all) so SESSION_START can
        fire again for the next session lifetime.
        """
        if storage_key not in self._seen_sessions:
            return
        self._seen_sessions.discard(storage_key)
        runner, agent_name = self._session_hook_context.pop(storage_key, (None, "bot"))
        if runner is None:
            return
        try:
            from ._protocol_mixin import fire_session_end
            fire_session_end(
                runner,
                session_id=storage_key,
                agent_name=agent_name,
                reason=reason,
            )
        except Exception as e:
            logger.debug("SESSION_END emit error (non-fatal): %s", e)

    def _read_store_history(self, key: str, *, include_routing: bool = True) -> List[Dict[str, Any]]:
        store = self._store

        from praisonaiagents.session.encrypted_store import EncryptedSessionStore
        from praisonaiagents.session.store import DefaultSessionStore, FileLock

        # A wrapper or its backend may define a custom history view. Only
        # reconstruct the native projection when both use the stock reader.
        backend = store
        reader = getattr(store.get_chat_history, "__func__", None)
        if reader is EncryptedSessionStore.get_chat_history:
            backend = store._store
            reader = getattr(backend.get_chat_history, "__func__", None)
        if reader is not DefaultSessionStore.get_chat_history:
            return store.get_chat_history(key)

        # Pair the visible rows and any recorded decisions from one snapshot.
        if (
            getattr(backend._read_session_fresh, "__func__", None) is DefaultSessionStore._read_session_fresh
            and getattr(backend.get_session, "__func__", None) is DefaultSessionStore.get_session
            and (backend is store or type(store) is EncryptedSessionStore)
        ):
            # The ordinary disk reader can substitute a stale snapshot on an
            # I/O error. A caller about to replace or move history needs a
            # current snapshot. Use the SDK's existing locked storage read.
            path = backend._get_session_path(key)
            with FileLock(path, backend.lock_timeout):
                session = backend._load_session_from_disk(key, path)
                backend._reingest_spill(key, session)
            if backend is not store:
                if not include_routing:
                    return [store._decrypt_row(row) for row in session.get_chat_history()]
                for message in session.messages:
                    store._decrypt_message_obj(message)
        elif not include_routing:
            return store.get_chat_history(key)
        else:
            session = store.get_session(key)

        history = session.get_chat_history()
        if not include_routing:
            return history
        for row, message in zip(history, session.messages):
            metadata = message.metadata or {}
            if "room_routing" in metadata:
                row["metadata"] = {"room_routing": metadata["room_routing"]}
        return history

    @staticmethod
    def _history_revision(history: List[Dict[str, Any]]) -> bytes:
        return hashlib.sha256(json.dumps(history, sort_keys=True, default=str).encode()).digest()

    def _read_rewrite_history(self, storage_key: str) -> List[Dict[str, Any]]:
        pending = storage_key in self._histories and storage_key not in self._flushed
        base = self._rewrite_bases.get(storage_key) if pending else None
        include_routing = base[1] if base else True
        history = self._read_store_history(self._persist_key(storage_key), include_routing=include_routing)
        if history is None:
            raise OSError("Session store did not return history")
        revision = self._history_revision(history)
        if pending:
            if base is None or base[0] != revision:
                raise OSError("Stored session history changed while a local write was pending")
            return list(self._histories[storage_key])
        self._rewrite_bases[storage_key] = (revision, True)
        return list(history)

    def _load_history(
        self, user_id: str, *, preserve_room_routing: bool = False, **route: str,
    ) -> List[Dict[str, Any]]:
        """Load user history from store (if available) or in-memory cache.
        
        Checks reset policy and clears history if a reset is needed.
        """
        storage_key = self._storage_key(user_id, **route)

        # Check if session should be reset based on policy
        if self._should_reset_session(storage_key):
            logger.info("Auto-resetting session for user %s based on policy", user_id)
            self._clear_session_data(storage_key, self._persist_key(storage_key))
            # End the expiring session so the next message re-opens a fresh one
            # (otherwise lifecycle hooks would go permanently silent for this user).
            self._fire_session_end(storage_key, reason="policy")
            # Mark the reset time
            self._last_reset[storage_key] = time.monotonic()
            return []

        pending = storage_key in self._histories and storage_key not in self._flushed
        if self._store is not None:
            if preserve_room_routing or (pending and storage_key in self._rewrite_bases):
                history = self._read_rewrite_history(storage_key)
                # Restore a /model switch persisted before the last restart.
                # The override is keyed per user (not per route), exactly as
                # /model and chat() key it. Runs in the caller's executor
                # thread, never on the loop.
                self._maybe_rehydrate_model_override(self._storage_key(user_id))
                return history
            if pending:
                return list(self._histories[storage_key])
            history = self._read_store_history(self._persist_key(storage_key), include_routing=False)
            if history is not None:
                self._rewrite_bases[storage_key] = (self._history_revision(history), False)
                self._maybe_rehydrate_model_override(self._storage_key(user_id))
                return list(history)
        return list(self._histories.get(storage_key, []))

    def _save_history(
        self, user_id: str, history: List[Dict[str, Any]], **route: str
    ) -> None:
        self._save_history_for_key(self._storage_key(user_id, **route), history)

    def _replace_stored_history(self, key: str, history: List[Dict[str, Any]]) -> bool:
        from praisonaiagents.session.encrypted_store import EncryptedSessionStore

        store = self._store
        write = store.set_chat_history
        # Older SDKs delegate bulk writes directly to the inner store. Apply
        # its normal field encryption only when the writer is that raw method.
        if isinstance(store, EncryptedSessionStore) and write == getattr(store._store, "set_chat_history", None):
            encoders = (
                ("content", store._encrypt),
                ("metadata", store._encrypt_metadata),
                ("tool_calls", store._encrypt_tool_calls),
            )
            encrypted = []
            for message in history:
                row = dict(message)
                for field, encode in encoders:
                    if field in row:
                        row[field] = encode(row[field])
                encrypted.append(row)
            history = encrypted
        return write(key, history) is not False

    def _save_history_for_key(
        self, storage_key: str, history: List[Dict[str, Any]],
    ) -> None:
        """Save user history to store (if available) and in-memory cache.

        When a compactor is configured, older turns are summarised (keeping a
        recent verbatim tail) instead of being permanently discarded, so
        long-lived conversations retain context across restarts. Without a
        compactor, the legacy tail-slice truncation is applied.

        A fresh ``ContextCompactor`` is built per call (not shared on the
        instance) so per-conversation state never leaks across users and
        concurrent saves on the executor pool don't race.
        """
        # Build a per-call compactor so its mutable per-conversation state
        # (iterative summary, anti-thrashing streaks) stays isolated per user.
        compactor = (
            self._build_compactor(self._compaction_config)
            if self._compaction_enabled
            else None
        )
        # Hard cap before compaction: short messages can under-shoot the token
        # budget yet still arrive in huge batches. Trimming first avoids running
        # token counting / summarisation over thousands of turns (and prevents
        # offline CI hangs when tiktoken tries a first-use network download).
        if compactor is not None and self._max_history > 0:
            hard_cap = self._max_history * 4
            if len(history) > hard_cap:
                # Preserve system messages (e.g. an existing compaction summary)
                # so trimming the oldest turns never erases long-term memory the
                # compactor would otherwise keep. Cap only the non-system tail.
                sys_msgs = [m for m in history if m.get("role") == "system"]
                non_sys = [m for m in history if m.get("role") != "system"]
                history = sys_msgs + non_sys[-hard_cap:]
        if compactor is not None:
            try:
                if compactor.needs_compaction(history):
                    compacted, _result = compactor.compact(history)
                    history = compacted
            except Exception as e:  # pragma: no cover — defensive
                logger.warning(
                    "History compaction failed; falling back to truncation: %s", e
                )
                if self._max_history > 0 and len(history) > self._max_history:
                    history = history[-self._max_history:]
        elif self._max_history > 0 and len(history) > self._max_history:
            history = history[-self._max_history:]

        # Always update in-memory cache (keyed by storage key)
        self._histories[storage_key] = history

        if self._store is not None:
            # The in-memory copy now diverges from the store until the write
            # below fully succeeds; drop the flush marker so a concurrent
            # pressure sweep cannot evict this (now sole) current copy.
            self._flushed.discard(storage_key)
            key = self._persist_key(storage_key)
            try:
                if hasattr(self._store, "set_chat_history"):
                    if not self._replace_stored_history(key, history):
                        logger.warning("Failed to persist session to store: write returned False")
                        return
                else:
                    if self._store.clear_session(key) is False:
                        logger.warning("Failed to persist session to store: clear returned False")
                        return
                    for msg in history:
                        if self._store.add_message(
                            key,
                            msg.get("role", "user"),
                            msg.get("content", ""),
                            msg.get("metadata"),
                        ) is False:
                            logger.warning("Failed to persist session to store: write returned False")
                            return
            except Exception as e:
                logger.warning("Failed to persist session to store: %s", e)
            else:
                # Store now durably holds this exact history — safe to evict.
                self._flushed.add(storage_key)
                self._rewrite_bases.pop(storage_key, None)

    def bind_turn(
        self,
        agent: Optional["Agent"],
        tool_policy: Optional[Any] = None,
        profile: Optional[str] = None,
    ) -> None:
        """Bind a resolved route to the message that the current task handles.

        ``chat()`` calls of this session in the same task run with this agent
        (the caller's when ``None``), tool policy and profile, however long the
        adapter waits first. An explicit ``tool_policy`` argument still wins.
        ``clear_routed_turn`` ends the binding when the next message arrives.
        """
        cleaned = str(profile).strip() if profile is not None else ""
        _ROUTED_TURN.set((self, agent, tool_policy, cleaned or None))

    def _routed_turn(self) -> Optional[tuple]:
        routed = _ROUTED_TURN.get()
        return routed if routed is not None and routed[0] is self else None

    def set_pending_tool_policy(
        self, agent: "Agent", tool_policy: Optional[Any]
    ) -> None:
        """Stage a per-route toolset scope for ``agent``'s next ``chat()`` turn.

        Kept for handlers that resolve a :class:`ToolPolicy` but cannot thread
        it through the adapter's own ``_session.chat()`` call (Issue #2298);
        prefer :meth:`bind_turn`, which also holds across waits. The handler runs synchronously right before that ``chat()`` in the same
        dispatch, so the staged policy is consumed-and-cleared by the very next
        ``chat()`` for the same agent. ``None`` clears any prior staging so a
        trusted route never inherits an earlier untrusted route's scope.
        """
        if agent is None:
            return
        key = id(agent)
        if tool_policy is None:
            self._pending_tool_policies.pop(key, None)
        else:
            self._pending_tool_policies[key] = tool_policy

    def set_profile_namespace(
        self, profile: Optional[str], agent: Optional["Agent"] = None
    ) -> None:
        """Enter (or clear) a per-tenant profile scope for the next turn.

        Used by the gateway's routing handler when a route resolves to a
        ``profile`` (Issue #4341). The handler runs synchronously right before
        the adapter's own ``_session.chat()`` in the same dispatch. The resolved
        namespace is *staged* on the instance (keyed by ``id(agent)`` when an
        agent is given, so a shared session serving multiple agents never
        crosses tenants). ``chat()`` then consumes-and-clears the staged value
        and binds it turn-locally in a per-task ContextVar for the duration of
        that turn — so overlapping routed turns never share a namespace and a
        stale scope never leaks into a later turn. Every ``_storage_key`` for
        the turn is prefixed with ``profile:<name>:`` so two routes multiplexed
        on one process never share a transcript. Passing ``None``/blank clears
        the scope so a route with no profile never inherits another tenant's
        namespace (fail-closed: unscoped routes stay unscoped, never borrowed).
        """
        cleaned = str(profile).strip() if profile is not None else ""
        # Stage on the instance (not a process-wide ContextVar) so a stage never
        # leaks into an unrelated session or a later turn: ``chat()`` consumes
        # this and binds it turn-locally, resetting on exit. Keep both a
        # per-agent slot (so a shared session serving multiple agents never
        # crosses tenants) and a last-staged fallback for agentless callers and
        # direct ``_storage_key`` reads before ``chat()`` runs.
        self._staged_profile_namespace = cleaned or None
        if agent is not None:
            key = id(agent)
            if cleaned:
                self._pending_profile_namespaces[key] = cleaned
            else:
                self._pending_profile_namespaces.pop(key, None)

    @staticmethod
    def use_profile(profile: Optional[str]) -> None:
        """Act on the history of ``profile`` for the rest of the current task.

        A channel handles each message in a task of its own, so two messages
        never see each other's profile. No profile is recorded as an empty text,
        which also hides a profile that another message has staged.
        """
        _ACTIVE_PROFILE_NS.set(str(profile or "").strip())

    @staticmethod
    def _apply_tool_policy(
        agent: "Agent", tool_policy: Optional[Any]
    ) -> Optional[Any]:
        """Scope ``agent.tools`` per ``tool_policy`` for one turn (Issue #2298).

        Returns a zero-arg callable that restores the agent's original tools,
        or ``None`` when no scoping was applied (no policy, no tools, or the
        policy removed nothing). The apply/restore mirrors the scheduler's
        proven ``_apply_toolset_scope`` so attended/trusted uses of the same
        shared agent are never affected.
        """
        if tool_policy is None:
            return None
        filter_tools = getattr(tool_policy, "filter_tools", None)
        if not callable(filter_tools):
            return None
        original = getattr(agent, "tools", None)
        if not original:
            return None
        # A lone tool, such as ``tools=MCP(...)``, counts as a list of one.
        tools = list(original) if isinstance(original, (list, tuple, set, frozenset)) else [original]
        try:
            filtered = filter_tools(tools)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Tool policy could not scope agent tools: %s", e)
            return None
        # An MCP server that keeps some of its tools is replaced, not removed.
        if len(filtered) == len(tools) and all(a is b for a, b in zip(filtered, tools)):
            return None
        try:
            agent.tools = filtered
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Tool policy could not assign scoped tools: %s", e)
            return None

        removed = len(tools) - len(filtered)
        logger.info(
            "Route tool policy scoped agent tools for inbound turn: "
            "%d -> %d (%d removed)",
            len(tools),
            len(filtered),
            removed,
        )

        def _restore() -> None:
            try:
                agent.tools = original
            except Exception as e:  # pragma: no cover - defensive
                logger.warning("Tool policy could not restore agent tools: %s", e)

        return _restore

    @staticmethod
    def _note_tool_policy(agent: "Agent", tool_policy: Optional[Any]) -> Optional[Callable[[], None]]:
        """Let a job that the turn schedules keep *tool_policy*; returns the undo."""
        try:
            from praisonaiagents.agent.tool_execution import route_tool_policy
        except ImportError:  # older core: no ``tool_policy`` on jobs
            return None
        limits = callable(getattr(tool_policy, "filter_tools", None))
        return partial(route_tool_policy.reset, route_tool_policy.set((agent, tool_policy) if limits else None))

    @staticmethod
    def _freeze_authority(agent: Any, tool_policy: Optional[Any]) -> Optional[Dict[str, Any]]:
        """Serialise the turn's admitted authority (Issue #7159).

        Returns ``None`` (nothing frozen, legacy behaviour) when the policy is
        not a core ``ToolPolicy`` (e.g. a custom ``filter_tools`` object).
        """
        try:
            from praisonaiagents.gateway.protocols import ToolPolicy

            from ._ingress import _AdmittedTurn
        except ImportError:  # pragma: no cover - core predates Issue #7159
            return None
        if tool_policy is not None and not isinstance(tool_policy, ToolPolicy):
            return None
        name = getattr(agent, "name", "")
        return _AdmittedTurn(
            agent=name if isinstance(name, str) else "", tool_policy=tool_policy
        ).to_dict()

    def _readmit_tool_policy(
        self, journal_key: str, agent: Any, tool_policy: Optional[Any]
    ) -> Optional[Any]:
        """Return the tool policy for a recovered ``journal_key`` turn.

        A redelivered/recovered entry runs under the stricter of the scope it
        was admitted with and the live config (Issue #7159), so a recovered
        turn never gains tools that either one withholds; drift is logged.
        Entries without a frozen grant keep today's behaviour (the live
        ``tool_policy``).
        """
        getter = getattr(self._ingress_journal, "get_authority", None)
        if not callable(getter):
            return tool_policy
        try:
            from ._ingress import _AdmittedTurn

            grant = _AdmittedTurn.from_dict(getter(journal_key))
        except Exception as e:
            logger.warning("Could not read frozen authority for %s: %s", journal_key, e)
            return tool_policy
        if grant is None:
            return tool_policy
        name = getattr(agent, "name", "")
        if grant.tool_policy != tool_policy or (grant.agent and grant.agent != name):
            logger.warning(
                "Inbound turn %s re-admitted under the authority frozen at admission "
                "(agent=%r); the live route now resolves differently. Send it as a "
                "new message to apply the current gateway config.",
                journal_key,
                grant.agent,
            )
        return _stricter_tool_policy(grant.tool_policy, tool_policy)

    def _start_job_turn(
        self, context: contextvars.Context, loop: asyncio.AbstractEventLoop,
        bound: tuple, route: Dict[str, str], controllers: list, started: list,
        messenger: Any, prompt: str, *, job_id: str, fallback: str,
    ) -> bool:
        """Schedule a new turn for a finished background job (#8562).

        ``context``, ``loop``, ``bound`` (agent, tool policy, profile), ``route``
        and ``controllers`` are those of the turn that launched the job, and
        ``started`` is the list described at ``_MAX_JOB_TURNS``. Returns at once,
        so no worker thread waits for a model turn; ``False``: none starts, and
        the caller sends the result as text.
        """
        if self._drop_turn and self._drop_turn(str(route["user_id"]), str(route["chat_id"])):
            logger.info("Dropped background job %s: its user has no access now", job_id)
            return True  # nothing is sent either
        if (
            self._draining
            or self._launcher_ended(controllers)
            or len(started) >= _MAX_JOB_TURNS
            or asyncio.get_running_loop() is not loop  # the bot's own loop has ended
        ):
            return False
        started.append(job_id)
        task = context.run(
            loop.create_task,
            self._run_job_turn(
                bound, route, messenger, prompt, job_id, fallback, controllers, started
            ),
        )
        self._job_turn_tasks.add(task)  # the loop keeps only a weak reference
        task.add_done_callback(self._job_turn_tasks.discard)
        return True

    def _launcher_ended(self, controllers: list) -> bool:
        """Whether a job of these runs may no longer start a turn in their session."""
        return (
            self._delivery_router is None  # the gateway stopped this channel
            or any(controller.is_set() for controller in controllers)  # /stop
            or self._was_reset(controllers)
        )

    def _was_reset(self, controllers: list) -> bool:
        """Whether ``/new`` cleared the conversation since these runs started."""
        return any(self._last_reset.get(c.session_key) != c.last_reset for c in controllers)

    async def _run_job_turn(
        self, bound: tuple, route: Dict[str, str], messenger: Any,
        prompt: str, job_id: str, fallback: str, controllers: list, started: list,
    ) -> None:
        """Run the turn of a finished job and send its reply to the chat.

        ``fallback`` is sent instead when the turn gives no answer, so that the
        job's result is not lost.
        """
        from praisonaiagents.bots.silence import classify_final

        agent = bound[0]
        _JOB_TURNS.set(started)
        _JOB_LAUNCHED_BY.set(controllers)
        cut: list = []
        _JOB_CUT.set(cut)
        self.bind_turn(*bound)
        if getattr(agent, "voices", None):
            from ._room import REPLY_TARGET

            REPLY_TARGET.set(None)  # of the old turn; this reply is one message
        with self.sending():  # a drain waits for the turn and its reply
            try:
                reply = await self.chat(
                    agent, prompt=prompt, correlation_id=f"job:{job_id}", **route
                )
            except InterruptedError as e:
                # A later message or its own time limit cut it, else it was stopped.
                if not (cut or str(e).endswith("timeout")):
                    logger.info("The turn for background job %s was stopped", job_id)
                    return
                reply = fallback
            except Exception as e:
                logger.warning("The turn for background job %s failed: %s", job_id, e)
                reply = fallback
            else:
                kind = classify_final(reply)
                if kind == "silence":
                    return
                if kind == "empty" or isinstance(reply, _TurnNotice):
                    reply = fallback
            if reply:
                sent = await messenger.send("origin", reply)
                if not sent.ok:
                    logger.warning(
                        "The reply for background job %s was not sent: %s", job_id, sent.summary
                    )

    def _admission_context(self, user_id: str):
        """Return an async context manager admitting one inbound turn.

        Issue #2454: when a gateway-wide admission gate is configured, this
        acquires a global concurrency slot (bounded by ``max_concurrent_runs``)
        with a bounded wait queue, and raises ``AdmissionRejected`` when the
        gateway is at capacity. A no-op pass-through when no gate is set, so
        the legacy dispatch path is preserved exactly.
        """
        gate = self._admission_gate
        if gate is None:
            return _null_async_context()
        return gate.admit(session_id=self._storage_key(user_id))

    async def chat(
        self,
        agent: "Agent",
        user_id: str,
        prompt: str,
        chat_id: str = "",
        thread_id: str = "",
        user_name: str = "",
        message_id: str = "",
        account: str = "",
        stream_callback: Optional[Any] = None,
        tool_policy: Optional[Any] = None,
        correlation_id: str = "",
        attachments: Optional[List[str]] = None,
        received_at: Optional[datetime] = None,
        chat_type: str = "",
        replay: bool = False,
    ) -> str:
        """Run ``agent.chat(prompt)`` with *user_id*-scoped history.

        The call is wrapped in ``run_in_executor`` so the sync LLM
        round-trip never blocks the event loop.

        Uses both a per-user lock (serialise same user) and a per-agent
        lock (prevent concurrent history swaps on a shared Agent).

        Args:
            stream_callback: Optional async callback for streaming events.
                            When provided, events are bridged via agent.stream_emitter.
            tool_policy: Optional per-route toolset scope (Issue #2298). When
                            supplied, the agent's tools are filtered to the
                            policy-allowed subset for the duration of this turn
                            and restored afterwards, so an untrusted inbound
                            route never advertises dangerous tools to the model
                            while attended/trusted uses of the same shared agent
                            stay unaffected. Anything exposing ``filter_tools``
                            is accepted (e.g. ``ToolPolicy`` / ``RunPolicy``).
            attachments: Optional list of local file paths for inbound media
                            (images/documents) sent by the user (Issue #2350).
                            Forwarded to ``agent.chat(prompt, attachments=...)``
                            so the agent's existing vision capability can act on
                            them. Ephemeral per-turn (never persisted to history).
            chat_type: ``dm``, ``group`` or ``channel``, when the adapter knows
                            it. A direct chat stays per user with ``per_chat``.
                            Left out, it is read from the form of ``chat_id``.
            replay: *prompt* comes from the transcript (``/retry``), so it
                            already names its speaker.

        N4 — Inbound DLQ: if a ``dlq`` was passed to ``__init__`` and
        the turn fails, also with a model call that the provider rejects,
        the message is persisted to the dead-letter queue **before** the
        exception is raised. Not kept: a turn that was stopped, ran out of
        time or had run a tool, because a replay would repeat it.
        This makes the error visible to the caller (so the bot adapter
        can log / show the user a friendly message) while preserving
        the message for later replay.
        
        Ingress Journal: if an ``ingress_journal`` was passed to ``__init__``
        and ``message_id`` is provided, the message is journaled with deduplication
        and claim/complete semantics for crash-safe, exactly-once processing.
        """
        if self._draining:
            return RESTART_NOTICE

        from ._defaults import mark_served_to_others

        mark_served_to_others()
        # Consume any per-route toolset scope staged by a routing handler that
        # could not thread it through this call directly (Issue #2298). The
        # staged policy is always popped (so it applies exactly once and never
        # leaks into a later turn — including the dedup early-return below); an
        # explicit ``tool_policy`` argument wins, otherwise the staged one is
        # used. ``None`` here means "no policy resolved" (full toolset), so an
        # absent explicit arg safely inherits a fail-closed staged scope.
        routed = self._routed_turn()
        if routed and routed[1] is not None:
            agent = routed[1]
        # A turn that a background job started (#8562) has a route of its own. What
        # is staged now is for a message that waits for its ``chat()``: leave it.
        job_turn = bool(routed and _JOB_TURNS.get())
        run_controllers: list = []  # of this turn, for the jobs that it launches
        job_turns = _JOB_TURNS.get() if job_turn else []  # a message starts at 0
        staged_policy = None if job_turn else self._pending_tool_policies.pop(id(agent), None)
        if routed:
            staged_policy = routed[2]
        if tool_policy is None:
            tool_policy = staged_policy

        # Per-tenant profile scope (Issue #4341): bind the resolved namespace
        # turn-locally for the whole turn so every ``_storage_key`` recomputed
        # after an await point below uses *this* turn's tenant — an overlapping
        # route for another tenant cannot rewrite it. Prefer the value staged by
        # the routing handler for this agent (popped so it applies exactly once);
        # otherwise the last-staged instance fallback (for agentless callers).
        # Reset in the finally so it never leaks into an unrelated later turn
        # sharing this task (fail-closed: unscoped stays unscoped).
        staged_profile = None if job_turn else self._pending_profile_namespaces.pop(id(agent), None)
        if staged_profile is None:
            staged_profile = self._staged_profile_namespace
        if routed:
            staged_profile = routed[3]
        elif staged_profile is None:  # /retry runs a turn before anything is staged
            staged_profile = _ACTIVE_PROFILE_NS.get()
        # Consume the last-staged fallback so it applies to exactly one turn and
        # never silently persists into a later unscoped call (fail-closed).
        if not job_turn:
            self._staged_profile_namespace = None
        profile_token = _ACTIVE_PROFILE_NS.set(staged_profile or None)

        # Mint/adopt an end-to-end correlation id and bind it for this turn so
        # ingress, the agent run, and outbound delivery share one stable id in
        # structured logs. Adopts an explicit correlation_id, else the platform
        # message_id, else a fresh id. No-op import failure is non-fatal.
        cid = None
        cid_token = None
        try:
            from ._correlation import correlation_id_from, set_correlation_id
            cid = correlation_id_from(
                {"correlation_id": correlation_id, "message_id": message_id}
            )
            cid_token = set_correlation_id(cid)
            logger.debug(
                "bot turn start", extra={"correlation_id": cid, "platform": self._platform}
            )
        except Exception:  # pragma: no cover — defensive
            cid = correlation_id or message_id or None

        # Handle ingress journaling for durable message processing
        journal_key = None
        preclaimed = False
        if self._ingress_journal is not None and message_id:
            entry = self._journal_entry(user_id, chat_id, account, message_id)
            journal_key = self._preclaimed_journal.pop(tuple(entry.values()), None)
            if journal_key is not None:
                preclaimed = True
            else:
                payload = {
                    "user_id": user_id,
                    "prompt": prompt,
                    "chat_id": chat_id,
                    "thread_id": thread_id,
                    "user_name": user_name,
                    "correlation_id": cid,
                }
                # Issue #7159: freeze the authority this turn is admitted under so a
                # recovered redelivery re-applies it instead of the live config.
                _authority = self._freeze_authority(agent, tool_policy)
                if _authority is not None:
                    payload["authority"] = _authority
                journal_key = self._ingress_journal.receive(
                    **entry,
                    payload=payload,
                )
                if journal_key is None:
                    # Duplicate message - restore the correlation id before the
                    # early return so the contextvar set for this turn never leaks
                    # into an unrelated subsequent call sharing the same task.
                    if cid_token is not None:
                        try:
                            from ._correlation import reset_correlation_id
                            reset_correlation_id(cid_token)
                        except Exception as e:  # pragma: no cover — defensive
                            logger.debug("Failed to reset correlation id: %s", e)
                    # Reset the turn-local profile scope on this early return too so
                    # a deduped duplicate never leaves a tenant namespace bound for a
                    # later unrelated call sharing this task (Issue #4341).
                    try:
                        _ACTIVE_PROFILE_NS.reset(profile_token)
                    except Exception as e:  # pragma: no cover — defensive
                        logger.debug("Failed to reset profile namespace: %s", e)
                    return ""
            tool_policy = self._readmit_tool_policy(journal_key, agent, tool_policy)

        if message_id:  # a scheduled call has none, and never cancels a turn
            self.supersede_run(user_id, chat_id, message_id, prompt)

        # Resolve the routing context once so per_chat scope (Issue #2376)
        # keys the session and locks by the shared chat — not the sender —
        # for group/channel chats, while DMs and per_user stay sender-keyed.
        # ``route`` is empty in per_user mode so every keyed helper behaves
        # exactly as before (full back-compat).
        route: Dict[str, str] = {}
        if self._session_scope == "per_chat":
            try:
                from .delivery import detect_chat_type
                chat_type = chat_type or detect_chat_type(self._platform, chat_id)
            except Exception:  # pragma: no cover — defensive
                chat_type = ""
            if self._scope_for(chat_type) == "per_chat" and chat_id:
                route = {
                    "account": account,
                    "chat_id": chat_id,
                    "thread_id": thread_id,
                    "chat_type": chat_type,
                }
                # Attribute each turn to its sender so the agent can follow a
                # multi-party thread ("who said what"). Only applied in the
                # shared per_chat session; per_user content is untouched. The
                # result of a background job is nobody's message.
                if not (replay or job_turn):
                    prompt = self._attribute(prompt, user_name or user_id)

        # Temporal grounding (Issue #2834): stamp each inbound turn with its real
        # arrival time so the always-on agent has a clock. Applied to both DM
        # (per_user) and group (per_chat) turns, after any sender attribution so
        # the time sits outermost; de-duplicated on replay. No-op when disabled.
        if self._timestamps:
            prompt = self._with_timestamp(prompt, received_at)

        user_lock = self._get_lock(user_id, **route)
        agent_lock = self._get_agent_lock(agent)

        # W1: set task-local session context so any tool the agent
        # invokes can read platform / chat / user metadata without
        # relying on os.environ globals.
        ctx_token = None
        _clear_ctx = None
        try:
            from praisonaiagents.session.context import (
                set_session_context as _set_ctx,
                clear_session_context as _clear_ctx,
                Origin,
                ReachableTarget,
            )
            
            # Build enriched context if platform awareness is enabled
            origin = None
            reachable_targets = None
            
            if self._inject_session_context:
                # Detect chat type and build origin
                from .delivery import detect_chat_type
                chat_type = chat_type or detect_chat_type(self._platform, chat_id)
                origin = Origin(
                    platform=self._platform,
                    chat_type=chat_type,
                    display_name=chat_id,  # Use chat_id as display_name since chat_name is not available
                    thread_id=thread_id,
                )
                
                # Get reachable targets from channel directory
                if self._channel_directory:
                    targets_data = self._channel_directory.describe_targets()
                    reachable_targets = [
                        ReachableTarget(
                            name=t['name'],
                            platform=t['platform'],
                            channel_id=t['channel_id'],
                            kind=t['kind'],
                        )
                        for t in targets_data
                    ]
            
            _ctx_kwargs = dict(
                platform=self._platform,
                chat_id=chat_id,
                thread_id=thread_id,
                user_id=user_id,
                user_name=user_name,
                unified_user_id=self._storage_key(user_id),
                origin=origin,
                reachable_targets=reachable_targets,
            )
            _account = {"account": self._account or ""}
            _session = {"session_id": self._session_key(user_id, **route)}
            for _extra in ({**_account, **_session}, _account, {}):
                try:
                    ctx_token = _set_ctx(**_ctx_kwargs, **_extra)
                    break
                except TypeError:  # an older core SDK without that field
                    continue
        except Exception:  # pragma: no cover — defensive
            _clear_ctx = None  # type: ignore[assignment]

        # Issue #2372: register a concrete outbound messenger for this turn so
        # the built-in core ``send_message`` tool can proactively reach the
        # user. Bound to the running gateway's DeliveryRouter and this turn's
        # origin so ``send_message("origin", ...)`` replies on the channel the
        # message came from. Cleared in the finally below so it never leaks
        # into an unrelated turn. No router -> no-op (legacy behaviour).
        messenger_token = None
        _clear_messenger = None
        if self._delivery_router is not None:
            try:
                from ._outbound_media import OutboundMediaPolicy
                from ._outbound_messenger import BotOutboundMessenger
                from .delivery import SessionSource
                from praisonaiagents.session.context import (
                    register_outbound_messenger as _register_messenger,
                    clear_outbound_messenger as _clear_messenger,
                    register_gateway_loop,
                )

                # Background workers (e.g. a ``deliver``-backed subagent)
                # send after the turn ends; record the loop the router's
                # adapters live on so they schedule onto it.
                register_gateway_loop(asyncio.get_running_loop())

                origin_source = None
                if self._platform and chat_id:
                    origin_source = SessionSource(
                        platform=self._platform,
                        channel_id=chat_id,
                        user_id=user_id,
                        thread_id=thread_id,
                        message_id=message_id or None,
                        account=self._account,
                    )
                # Issue #6160: bind outbound effects to this turn's liveness.
                # The run-control InterruptController is created fresh per run
                # and set on /stop or supersede, so a stopped/superseded turn
                # (or a retained handle to this messenger) is dropped
                # fail-closed. A normally completed turn never sets it, so
                # post-turn background deliveries keep working. No controller
                # (run control off) -> unbound, today's behaviour.
                from praisonaiagents.agent.interrupt import InterruptController

                _ic = getattr(agent, "interrupt_controller", None)
                # Attachments may only come from the agent's workspace.
                _ws_root = getattr(getattr(agent, "_workspace", None), "root", None)
                messenger = BotOutboundMessenger(
                    self._delivery_router,
                    origin=origin_source,
                    media_policy=(
                        OutboundMediaPolicy(allow_roots=[str(_ws_root)])
                        if _ws_root else None
                    ),
                    liveness=(
                        (lambda: not _ic.is_set())
                        if isinstance(_ic, InterruptController)
                        else None
                    ),
                    continue_turn=partial(
                        self._start_job_turn,
                        contextvars.copy_context(),
                        asyncio.get_running_loop(),
                        (agent, tool_policy, staged_profile),
                        dict(user_id=user_id, chat_id=chat_id, thread_id=thread_id,
                             user_name=user_name, account=account, chat_type=chat_type),
                        run_controllers,
                        job_turns,
                    ) if origin_source is not None else None,
                )
                messenger_token = _register_messenger(messenger)
            except Exception as e:  # pragma: no cover — defensive
                logger.debug("Failed to register outbound messenger: %s", e)
                _clear_messenger = None  # type: ignore[assignment]

        # Issue #7862: with an identity resolver, long-term memory follows the
        # person across platforms, as the session does. A shared group session
        # (per_chat) keeps memories of its own: its transcript mixes speakers, and
        # a fact told in private must not surface in the group, nor the reverse.
        # Not read from the session context: its unified id is also set without a
        # resolver, where memory stays the agent's own.
        _memory_scope = None
        if self._identity_resolver is not None:
            try:
                from praisonaiagents.memory.scope import memory_user_scope

                _memory_scope = memory_user_scope(self._storage_key(user_id, **route))
                _memory_scope.__enter__()
            except ImportError:
                # Core 1.9.12 and older, which the dependency floor admits,
                # lack the seam: the turn runs, memory stays per agent.
                if not getattr(self, "_warned_memory_scope", False):
                    self._warned_memory_scope = True
                    logger.warning(
                        "Long-term memory is not linked across platforms: "
                        "upgrade praisonaiagents to a release after 1.9.12"
                    )

        # Initialize result variable
        result: Optional[str] = None
        claim_ctx = None
        _turn_record: list = []
        # Issue #2454: admission-gate context for this turn (released in the
        # finally below regardless of outcome). ``None`` when no gate is set.
        _admission_cm = None
        _admission_active = False
        _deferred_agent_cleanup = False
        _human_wait_scope = None
        _human_wait_prev = None
        # Issue #3804: mark this session in-flight for the duration of the turn
        # so the memory-pressure sweep never soft-evicts a cache with a live
        # turn executing against it. Set inside the user_lock below, cleared in
        # the outer finally on every exit path.
        _inflight_key: Optional[str] = None

        try:
            # Claim journal entry if we have one (pre-claimed queued items already hold a claim)
            if journal_key is not None and not preclaimed:
                claim_ctx = self._ingress_journal.aclaim(journal_key)
                await claim_ctx.__aenter__()
                
            try:
                # Issue #2454: gateway-wide admission gate in front of the
                # per-user lock. Acquires a global concurrency slot (bounded
                # by ``max_concurrent_runs``) with a bounded wait queue; sheds
                # with a busy ack when the queue is full. A no-op when no gate
                # is configured, so legacy behaviour is preserved exactly.
                _admission_cm = self._admission_context(user_id)
                try:
                    try:
                        from praisonaiagents.approval.registry import HUMAN_WAIT_SCOPE
                        _human_wait_scope = HUMAN_WAIT_SCOPE
                        _human_wait_prev = HUMAN_WAIT_SCOPE.get()
                    except Exception:  # pragma: no cover - older core
                        _human_wait_scope = None
                    self._queued_turns += 1
                    try:
                        await _admission_cm.__aenter__()
                    finally:
                        self._queued_turns -= 1
                    _admission_active = True
                except AdmissionRejected as _rej:
                    # Over capacity and the wait queue is full: shed this turn
                    # with a clean, model-readable busy ack rather than starting
                    # an (N+1)th concurrent provider call. Release the journal
                    # claim (if any) so the message can be retried later.
                    _admission_cm = None
                    if claim_ctx is not None:
                        try:
                            await claim_ctx.__aexit__(
                                type(_rej), _rej, _rej.__traceback__
                            )
                        except Exception as e:  # pragma: no cover — defensive
                            logger.debug("Failed to release claim on shed: %s", e)
                    elif preclaimed and journal_key is not None and self._ingress_journal is not None:
                        try:
                            self._ingress_journal._release_claim(journal_key)
                        except Exception as e:  # pragma: no cover — defensive
                            logger.debug("Failed to release preclaimed entry on shed: %s", e)
                    return _TurnNotice(_rej.message)
                # The gate is held for the full turn; released in the outer
                # finally below so a slot is never leaked on any exit path.
                from ._debounce import (
                    acquire_with_turn_handoff,
                    hold_lock_with_turn_handoff,
                    release_turn_handoff,
                )
                async with hold_lock_with_turn_handoff(user_lock):
                    # Issue #3804: this session now has a live turn; record it so
                    # the pressure sweep skips it (never abort in-flight work).
                    _inflight_key = self._storage_key(user_id, **route)
                    self._in_flight[_inflight_key] = self._in_flight.get(_inflight_key, 0) + 1
                    # Load history (may hit disk via run_in_executor for async safety)
                    loop = asyncio.get_running_loop()
                    # Run in the current context so the turn-local profile scope
                    # (Issue #4341) is visible to ``_storage_key`` on the executor
                    # thread — ``run_in_executor`` does not copy ContextVars, so
                    # without this the history key would drop the tenant prefix.
                    _load_ctx = contextvars.copy_context()
                    room_turn = False
                    if getattr(agent, "routing", None) in ("auto", "mentions"):
                        from ._room import GatewayRoom

                        room_turn = isinstance(agent, GatewayRoom)
                    def load() -> List[Dict[str, Any]]:
                        # The turn before this one may not have added them yet.
                        self._add_waiting_passive(_inflight_key)
                        return self._load_history(
                            user_id, preserve_room_routing=room_turn, **route,
                        )

                    user_history = await loop.run_in_executor(
                        None, _load_ctx.run, load
                    )
                    
                    # Update last active timestamp AFTER history load and reset check
                    self._last_active[self._storage_key(user_id, **route)] = time.monotonic()

                    # Fire SESSION_START once per session lifetime (no-op when
                    # no hooks registered).  BEFORE_AGENT / AFTER_AGENT are
                    # emitted by ``agent.chat()`` itself, so we deliberately do
                    # NOT re-fire them here to avoid double-dispatch.
                    self._maybe_fire_session_start(agent, user_id, **route)

                    # W1 robustness: hold ``agent_lock`` across the FULL LLM call
                    # (not only the history swap) so concurrent users on a shared
                    # Agent instance never observe each other's chat_history.
                    try:
                        await acquire_with_turn_handoff(agent_lock)
                    except AdmissionRejected as rejection:
                        if claim_ctx is not None:
                            try:
                                await claim_ctx.__aexit__(
                                    type(rejection), rejection, rejection.__traceback__
                                )
                            except Exception as exc:  # pragma: no cover — defensive
                                logger.debug("Failed to release claim on shed: %s", exc)
                        elif preclaimed and journal_key is not None and self._ingress_journal is not None:
                            try:
                                self._ingress_journal._release_claim(journal_key)
                            except Exception as exc:  # pragma: no cover — defensive
                                logger.debug("Failed to release preclaimed entry on shed: %s", exc)
                        return _TurnNotice(rejection.message)
                    try:
                        if self._drop_turn and self._drop_turn(str(user_id), str(chat_id)):
                            logger.info("Dropped a waiting message: its run was cancelled")
                            raise InterruptedError("Run cancelled")
                        if job_turn and self._launcher_ended(_JOB_LAUNCHED_BY.get()):
                            # While this turn waited: its result goes out as text.
                            raise RuntimeError("Stopped, reset or restarted in the meantime")
                        saved_history = agent.chat_history
                        storage_key = self._storage_key(user_id)
                        controller = None
                        _lent = None
                        _restore_tools = None
                        _restore_model = None
                        _forget_policy = None
                        _clarify_token = None
                        _clarify_asked: List[Any] = []
                        _worker_future = None
                        # Capture the unchanged configured settings before this
                        # turn swaps any model/client on the shared agent.
                        self._remember_agent_config(agent)
                        try:
                            # #5928: merge mirror-induced same-role runs so
                            # strict-alternation providers never see them, and
                            # fold a trailing user mirror into this turn's prompt.
                            from ._mirror import coalesce_mirror_turns, fold_trailing_user_mirror
                            agent.chat_history, turn_prompt = fold_trailing_user_mirror(
                                coalesce_mirror_turns(user_history), prompt
                            )
                            _history_before = list(agent.chat_history)

                            # Per-route toolset scope (Issue #2298): swap the
                            # agent's tools to the policy-allowed subset for this
                            # turn so untrusted inbound routes never advertise
                            # dangerous tools to the model. Restored in the
                            # finally below alongside chat_history/model, so a
                            # shared Agent instance never leaks a scoped toolset
                            # to another turn.
                            _restore_tools = self._apply_tool_policy(agent, tool_policy)
                            _forget_policy = self._note_tool_policy(agent, tool_policy)

                            # Apply a per-user model override (set via the /model
                            # command) for the duration of this turn only. The
                            # swap happens inside the per-agent lock and is
                            # restored in the finally below, so a shared Agent
                            # instance never leaks one user's model/provider to
                            # another concurrent user. A provider/endpoint switch
                            # installs a rebuilt client; a model-only switch
                            # invalidates the cached dispatcher so the next turn
                            # rebuilds against the new name (Issue #7486).
                            # A one-time switch (/model --once) is taken here, so
                            # exactly one turn uses it even if that turn fails.
                            _override = None
                            for _candidate in (
                                self._model_override_once.pop(storage_key, None),
                                self.get_model_override(user_id),
                            ):
                                if _candidate is None:
                                    continue
                                # A per_chat/group transcript is shared across
                                # participants: only let an override keep the
                                # approved connection (model-only) or a trusted
                                # operator-approved endpoint receive it.
                                if route and not override_allowed_in_shared_session(
                                    self._configured_agent_view(agent), _candidate
                                ):
                                    logger.warning(
                                        "Skipping model override for shared session %s: "
                                        "endpoint/provider change is not approved for "
                                        "this transcript",
                                        storage_key,
                                    )
                                    continue
                                _override = _candidate
                                break
                            if _override is not None:
                                _restore_model = self._apply_model_override(
                                    agent, storage_key, _override
                                )

                            # Create interrupt controller for this run and register it
                            try:
                                from praisonaiagents.agent.interrupt import InterruptController
                            except ImportError:
                                # Fallback if InterruptController is not available
                                InterruptController = None

                            controller = InterruptController() if InterruptController else None
                            if controller:
                                controller.session_key = _inflight_key
                                controller.last_reset = self._last_reset.get(_inflight_key)
                                run_controllers.append(controller)
                                self._active_runs[storage_key] = controller
                                self._run_origins[id(controller)] = (
                                    controller, str(user_id), str(chat_id)
                                )
                                if hasattr(self._locks, "take_stop"):
                                    self._start_remote_stop_task(
                                        self._watch_remote_stop(controller, user_id)
                                    )
                                controller.message_id = message_id
                                if self._busy_mode == "interrupt":
                                    # The core marks a subagent run or a compaction as
                                    # protected on the agent's own controller, not on this
                                    # turn's token. A lent one is never cancelled itself.
                                    own = getattr(agent, "interrupt_controller", controller)
                                    if own is None:
                                        own = _lent = agent.interrupt_controller = InterruptController()
                                    if hasattr(own, "is_protected"):
                                        controller.is_protected = own.is_protected
                            # The turn now owns its durable claim, session lock,
                            # and active-run registration: let any queued handler
                            # waiting on ArrivalOrders enter chat() immediately so
                            # durable ingress and busy_mode see it mid-turn.
                            release_turn_handoff()
                            # Prompt-cache-stability contract (Issue #3352): now
                            # that the per-turn tool/model swaps are applied, meter
                            # whether this turn's cached prompt prefix drifted from
                            # the last turn so silent provider-cache misses become
                            # auditable.
                            self._check_prefix_stability(agent, storage_key)
                            # In-run progress liveness (Issue #2393): mark
                            # progress at run start so a fresh long run is never
                            # STUCK on a stale inbound timestamp; streamed events
                            # refresh it below while the turn executes.
                            self.note_run_progress()

                            # Route the built-in ``clarify`` tool to the user for
                            # this turn instead of its best-guess fallback.
                            _clarify_token = _bind_turn_clarify(_clarify_asked)

                            bridged_stream_callback = None
                            # Choose streaming vs non-streaming path based on callback
                            if stream_callback:
                                # Streaming path: bridge events via stream_emitter because
                                # achat()/astart() do not accept stream_callback directly.
                                stream_turn = object()
                                emitter = getattr(agent, "stream_emitter", None)
                                if emitter is not None:
                                    def deliver_stream_event(event):
                                        # In-run progress liveness (Issue #2393):
                                        # every streamed token/draft edit/tool
                                        # event is real progress, so refresh the
                                        # heartbeat to keep the channel BUSY for
                                        # the full duration of a long stream.
                                        self.note_run_progress()
                                        try:
                                            result = stream_callback(event)
                                            if asyncio.iscoroutine(result):
                                                loop.create_task(result)
                                        except Exception as cb_exc:
                                            logger.warning("Stream callback failed: %s", cb_exc)

                                    def bridged_stream_callback(event):
                                        if _ACTIVE_STREAM_TURN.get() is not stream_turn:
                                            return
                                        loop.call_soon_threadsafe(deliver_stream_event, event)

                                    emitter.add_callback(bridged_stream_callback)

                                astart_kwargs = {"stream": True}
                                if controller:
                                    astart_kwargs["cancel_token"] = controller
                                # Thread inbound media to the agent's vision path
                                # only when astart() accepts it (Issue #2350), so
                                # agents without an attachments param keep working.
                                if attachments:
                                    import inspect as _inspect
                                    try:
                                        _astart_params = _inspect.signature(agent.astart).parameters
                                    except (ValueError, TypeError):
                                        _astart_params = {}
                                    if "attachments" in _astart_params or any(
                                        p.kind == p.VAR_KEYWORD for p in _astart_params.values()
                                    ):
                                        astart_kwargs["attachments"] = attachments

                                stream_token = _ACTIVE_STREAM_TURN.set(stream_turn)

                                async def stream_call():
                                    with recorded_turn() as turns:
                                        _turn_record.append(turns)
                                        return answer_or_raise(
                                            turns, agent, await agent.astart(turn_prompt, **astart_kwargs)
                                        )

                                try:
                                    with self._agent_run_stage(agent, storage_key, cid):
                                        response = await asyncio.wait_for(
                                            stream_call(),
                                            timeout=self._run_timeout if self._run_timeout > 0 else None,
                                        )
                                    if hasattr(response, "output"):
                                        response = response.output
                                except asyncio.TimeoutError as exc:
                                    if hasattr(exc, "_turn_used_tools"):
                                        raise  # of the turn itself, not this limit
                                    if controller:
                                        controller.request("run timeout")
                                    raise _run_timed_out(self._run_timeout, _turn_record)
                                finally:
                                    _ACTIVE_STREAM_TURN.reset(stream_token)
                                    if emitter is not None and bridged_stream_callback is not None:
                                        emitter.remove_callback(bridged_stream_callback)
                            else:
                                # Legacy non-streaming path: use agent.chat() in executor with cancel_token and timeout
                                import inspect

                                # In-run progress liveness (Issue #2393): attach a
                                # progress-only callback to the agent's event
                                # emitter so internal tool/token events during a
                                # non-streamed run still refresh the heartbeat,
                                # keeping a long, actively-progressing run BUSY.
                                # A genuinely-hung run emits nothing, leaving the
                                # timestamp frozen so STUCK is still detectable.
                                progress_emitter = getattr(agent, "stream_emitter", None)
                                progress_callback = None
                                if progress_emitter is not None and hasattr(progress_emitter, "add_callback"):
                                    def progress_callback(_event):  # noqa: ANN001
                                        self.note_run_progress()
                                    try:
                                        progress_emitter.add_callback(progress_callback)
                                    except Exception:  # noqa: BLE001 — best-effort liveness
                                        progress_callback = None

                                # Create agent.chat call with cancel_token if supported
                                # Use inspect.signature for safer parameter checking
                                _chat_params = inspect.signature(agent.chat).parameters if hasattr(agent, 'chat') else {}
                                _chat_kwargs = {}
                                if controller and 'cancel_token' in _chat_params:
                                    _chat_kwargs['cancel_token'] = controller
                                # Thread inbound media to the agent's vision path
                                # when the agent supports it (Issue #2350). Honor
                                # wrappers that forward **kwargs to a vision-capable
                                # agent, matching the streaming (astart) path.
                                if attachments and (
                                    'attachments' in _chat_params
                                    or any(
                                        p.kind == p.VAR_KEYWORD
                                        for p in _chat_params.values()
                                    )
                                ):
                                    _chat_kwargs['attachments'] = attachments

                                def chat_call():
                                    with recorded_turn() as turns:
                                        _turn_record.append(turns)
                                        return answer_or_raise(
                                            turns, agent, agent.chat(turn_prompt, **_chat_kwargs)
                                        )

                                # Run with timeout and interruption support. Keep
                                # the worker future shielded so a timeout/cancel
                                # cannot orphan it while it still holds this
                                # turn's messages; restoration waits for worker
                                # completion in the finally below.
                                try:
                                    with self._agent_run_stage(agent, storage_key, cid):
                                        # Copied inside the stage, so that a stage
                                        # opened by the worker sees its parent.
                                        _ctx = contextvars.copy_context()
                                        _worker_future = asyncio.ensure_future(
                                            loop.run_in_executor(None, _ctx.run, chat_call)
                                        )
                                        response = await asyncio.wait_for(
                                            asyncio.shield(_worker_future),
                                            timeout=self._run_timeout if self._run_timeout > 0 else None,
                                        )
                                except asyncio.TimeoutError as exc:
                                    if hasattr(exc, "_turn_used_tools"):
                                        raise  # of the turn itself, not this limit
                                    if controller:
                                        controller.request("run timeout")
                                    raise _run_timed_out(self._run_timeout, _turn_record)
                                except asyncio.CancelledError:
                                    if controller:
                                        controller.request("cancelled")
                                    raise
                                finally:
                                    if progress_emitter is not None and progress_callback is not None:
                                        try:
                                            progress_emitter.remove_callback(progress_callback)
                                        except Exception:  # noqa: BLE001 — best-effort cleanup
                                            pass
                            # Capture updated history before restoring caller's.
                            updated_history = agent.chat_history
                        except Exception as exc:
                            # N4: persist the failed inbound message before bubbling.
                            # Skip DLQ for timeout exceptions to prevent infinite retry loops,
                            # for a turn whose tools may have run, and for one that a
                            # background job started: its chat gets the result as text.
                            if (
                                self._dlq is not None and not job_turn
                                and may_repeat(exc) and not isinstance(exc, BotRunTimeout)
                            ):
                                try:
                                    from ._dlq import enqueue_inbound

                                    _frozen = self._freeze_authority(
                                        agent,
                                        tool_policy.frozen
                                        if isinstance(tool_policy, _ChainedToolFilter)
                                        else tool_policy,
                                    )
                                    await loop.run_in_executor(
                                        None,
                                        lambda: enqueue_inbound(
                                            self._dlq,
                                            authority=json.dumps(_frozen) if _frozen else "",
                                            platform=self._platform,
                                            user_id=user_id,
                                            prompt=prompt,
                                            error=f"{type(exc).__name__}: {exc}",
                                            chat_id=chat_id,
                                            thread_id=thread_id,
                                            user_name=user_name,
                                        )
                                    )
                                except Exception as dlq_exc:  # pragma: no cover — defensive
                                    logger.error(
                                        "Failed to enqueue inbound DLQ entry: %s", dlq_exc
                                    )
                            raise
                        finally:
                            # The worker already copied this context; reset the
                            # caller's clarify binding here so a later tool in
                            # this task cannot see the finished turn's handler.
                            if _clarify_token is not None:
                                from praisonaiagents.tools.clarify import reset_clarify_handler
                                reset_clarify_handler(_clarify_token)
                                _clarify_token = None
                            if _forget_policy is not None:
                                _forget_policy()
                            # A cancelled/timed-out executor worker can still be
                            # running with this turn's messages. Do not restore
                            # the shared client or release the agent lock until
                            # the worker has actually stopped, or a later user's
                            # endpoint override could receive those messages.
                            # Return the timeout/cancellation reply promptly and
                            # finish restoration in a background task that owns
                            # the lock and admission slot until the worker exits.
                            if _worker_future is not None and not _worker_future.done():
                                _deferred_agent_cleanup = True
                                agent_lock.draining.set()
                                deferred_admission = (
                                    _admission_cm if _admission_active else None
                                )
                                if deferred_admission is not None:
                                    _admission_active = False
                                    # The admission generator owns a HUMAN_WAIT_SCOPE
                                    # token bound in THIS context; its later reset
                                    # from the background task will fail, so detach
                                    # the caller's binding now. The slot itself is
                                    # still released by the background __aexit__.
                                    if _human_wait_scope is not None:
                                        try:
                                            _human_wait_scope.set(_human_wait_prev)
                                        except Exception:  # pragma: no cover
                                            pass
                                deferred_inflight_key = _inflight_key
                                _inflight_key = None
                                deferred_state = (
                                    saved_history,
                                    _restore_tools,
                                    _restore_model,
                                    controller,
                                    storage_key,
                                    deferred_admission,
                                )

                                async def _finish_deferred_turn(worker):
                                    d_admission_cm = deferred_state[5]
                                    try:
                                        if not worker.cancelled():
                                            # Consume the detached worker's exception.
                                            worker.exception()
                                        (
                                            d_saved_history,
                                            d_restore_tools,
                                            d_restore_model,
                                            d_controller,
                                            d_storage_key,
                                            _d_admission,
                                        ) = deferred_state
                                        agent.chat_history = d_saved_history
                                        if _lent is not None and agent.interrupt_controller is _lent:
                                            agent.interrupt_controller = None
                                        if d_restore_tools is not None:
                                            d_restore_tools()
                                        if d_restore_model is not None:
                                            d_restore_model()
                                        self._run_origins.pop(id(d_controller), None)
                                        if (
                                            d_controller
                                            and self._active_runs.get(d_storage_key)
                                            is d_controller
                                        ):
                                            self._active_runs.pop(d_storage_key, None)
                                    finally:
                                        try:
                                            if d_admission_cm is not None:
                                                await d_admission_cm.__aexit__(
                                                    None, None, None
                                                )
                                        except Exception:  # noqa: BLE001
                                            logger.debug(
                                                "Failed to release deferred admission slot",
                                                exc_info=True,
                                            )
                                        finally:
                                            self._finish_in_flight(deferred_inflight_key)
                                            agent_lock.release()

                                def _schedule_deferred_cleanup(worker):
                                    cleanup_task = asyncio.create_task(
                                        _finish_deferred_turn(worker)
                                    )
                                    self._deferred_turn_cleanups.add(cleanup_task)
                                    cleanup_task.add_done_callback(
                                        self._deferred_turn_cleanups.discard
                                    )

                                _worker_future.add_done_callback(_schedule_deferred_cleanup)
                            else:
                                agent.chat_history = saved_history
                                if _lent is not None and agent.interrupt_controller is _lent:
                                    agent.interrupt_controller = None
                                # Restore the agent's original toolset if a
                                # per-route policy scoped it for this turn.
                                if _restore_tools is not None:
                                    _restore_tools()
                                # Restore the agent's original model/client if we
                                # applied a per-user override for this turn.
                                if _restore_model is not None:
                                    _restore_model()
                                # cancel_runs_where() and supersede_run() take the entry
                                # of a run whose answer must not be sent.
                                _answer_dropped = bool(controller) and (
                                    self._run_origins.pop(id(controller), None) is None
                                )
                                # Clean up active run tracking only if this
                                # turn's controller is still the registered one.
                                if (
                                    controller
                                    and self._active_runs.get(storage_key)
                                    is controller
                                ):
                                    self._active_runs.pop(storage_key, None)
                                if getattr(controller, "superseded", False) and (
                                    # else ``/new`` cleared this conversation
                                    not self._was_reset([controller])
                                ):
                                    if job_turn:
                                        _JOB_CUT.get().append(True)
                                    # The next message is often about this one.
                                    try:
                                        await loop.run_in_executor(None, partial(
                                            contextvars.copy_context().run, self._save_history,
                                            user_id, _history_before + [
                                                {"role": "user", "content": turn_prompt},
                                                {"role": "assistant", "content": _REPLACED_TURN_NOTE},
                                            ], **route,
                                        ))
                                    except Exception as e:  # pragma: no cover — defensive
                                        logger.warning("Could not keep a replaced message: %s", e)
                    finally:
                        if not _deferred_agent_cleanup:
                            agent_lock.release()

                    # The model call that was in flight still returned an answer.
                    if _answer_dropped:
                        raise InterruptedError("Run cancelled")

                    # Persist outside the agent_lock — it's session-scoped and
                    # the agent is no longer touched. ``route`` keys the shared
                    # per_chat session when active (empty otherwise). Run in the
                    # current context so the turn-local profile scope (Issue
                    # #4341) reaches ``_storage_key`` on the executor thread —
                    # otherwise the save would land in the unscoped key.
                    # An adapter keeps ``/new`` behind the turns of messages, but not
                    # behind a job's turn: do not bring back what it cleared.
                    if not (job_turn and controller and self._was_reset([controller])):
                        _save_ctx = contextvars.copy_context()
                        await loop.run_in_executor(
                            None,
                            partial(
                                _save_ctx.run,
                                partial(self._save_history, user_id, updated_history, **route),
                            ),
                        )
                        if job_turn and controller and self._was_reset([controller]):
                            # ``/new`` came while the save ran.
                            key = self._storage_key(user_id, **route)  # per_chat: shared
                            self._clear_session_data(key, self._persist_key(key))

                    # Normalise an agent-emitted presentation (if any) into
                    # (text, presentation). Agents/hooks may return a plain str
                    # (unchanged), a MessagePresentation, or an AgentReply. The
                    # portable presentation is captured per-user so channel
                    # adapters can render interactive UI; the text is returned as
                    # before so the str contract and text fallback are preserved.
                    try:
                        from praisonaiagents.bots.agent_reply import (
                            extract_presentation,
                            extract_completion,
                            append_completion_note,
                        )
                        storage_key = self._storage_key(user_id)
                        text, presentation = extract_presentation(response)
                        if presentation is None and _clarify_asked and _clarify_asked[-1][1]:
                            from praisonaiagents.bots.presentation import MessagePresentation
                            presentation = MessagePresentation.question(*_clarify_asked[-1])
                        # Issue #3296: optionally surface *why* the turn ended.
                        # The completion is read from the agent-emitted result
                        # first (AgentReply/dict), falling back to the agent's
                        # own ``last_stop_reason`` so a plain-text turn that
                        # stopped early (max_steps / cancelled / error) still
                        # explains itself. Off by default → no change to clean
                        # completions or existing deployments.
                        if self._surface_completion_reason:
                            completion = extract_completion(response)
                            if completion is None:
                                completion = extract_completion(agent)
                            text = append_completion_note(
                                text, completion, enabled=True
                            )
                        # Always normalise to plain text so chat() never leaks a
                        # non-str (e.g. AgentReply) past its str contract.
                        response = text
                        if presentation is not None:
                            self._last_presentation[storage_key] = presentation
                        else:
                            # Clear any stale UI from an earlier turn so a later
                            # plain-text turn cannot reuse it via run-control.
                            self._last_presentation.pop(storage_key, None)
                    except Exception as e:  # pragma: no cover — defensive
                        logger.debug("presentation extraction skipped: %s", e)

                    # Store response to return after cleanup
                    result = response
                    
            except asyncio.CancelledError as exc:
                used_tools = any(
                    t["tools"] for turns in _turn_record for t in turns or ()
                ) or not may_repeat(exc)
                if used_tools:
                    try:
                        exc._turn_used_tools = True
                    except AttributeError:
                        pass
                if journal_key is not None:
                    if used_tools:
                        # Its tools may have run: a redelivery must not repeat them.
                        try:
                            self._complete_journal(journal_key)
                        except Exception as e:  # must not replace the cancellation
                            logger.warning("Failed to complete journal entry: %s", e)
                    else:
                        # Stopped on purpose, so the next start must not report it as lost.
                        try:
                            self._ingress_journal.disown(journal_key)
                        except Exception as e:  # must not replace the cancellation
                            logger.warning("Could not release the claim of a cancelled turn: %s", e)
                raise
            except Exception as e:
                # Handle any remaining exceptions and ensure claim is released 
                if journal_key is not None and not may_repeat(e):
                    # Its tools may have run: a redelivery must not repeat them.
                    try:
                        self._complete_journal(journal_key)
                    except Exception as error:
                        logger.warning("Failed to complete journal entry: %s", error)
                if claim_ctx is not None:
                    await claim_ctx.__aexit__(type(e), e, e.__traceback__)
                elif preclaimed and journal_key is not None and self._ingress_journal is not None and may_repeat(e):
                    try:
                        self._ingress_journal._release_claim(journal_key)
                    except Exception as error:  # pragma: no cover — defensive
                        logger.debug("Failed to release preclaimed entry on error: %s", error)
                raise
            else:
                # Clean exit - settle the inbound journal.
                if journal_key is not None and self._ingress_journal is not None:
                    if self._defer_journal_completion:
                        # Issue #5152: defer completion until the adapter has
                        # durably delivered the reply. Record the key so the
                        # adapter calls complete_last_journal_entry(journal_key)
                        # *after* send; on a crash before delivery the entry
                        # stays pending and is redeliverable rather than lost.
                        # The key is added to the per-turn set (race-safe under
                        # concurrent turns) and also mirrored into the single
                        # slot for the convenience no-arg completion path.
                        self._deferred_journal_keys.add(journal_key)
                        self._last_journal_key = journal_key
                    else:
                        # Legacy behaviour: mark complete on agent completion.
                        try:
                            self._complete_journal(journal_key)
                            self._last_journal_key = None
                        except Exception as e:
                            logger.warning("Failed to complete journal entry: %s", e)
                if claim_ctx is not None:
                    await claim_ctx.__aexit__(None, None, None)
                return result or ""
        finally:
            # Issue #3804: clear this turn's in-flight mark so the pressure
            # sweep can once again consider this cache for eviction. Guarded by
            # ``_inflight_key`` so a turn shed before the lock never underflows.
            self._finish_in_flight(_inflight_key)
            # Issue #2454: release the admission slot for this turn (frees a
            # global concurrency slot and lets a queued waiter proceed). Done
            # first so capacity is returned promptly on every exit path.
            if _admission_active and _admission_cm is not None:
                try:
                    await _admission_cm.__aexit__(None, None, None)
                except Exception as e:  # pragma: no cover — defensive
                    logger.debug("Failed to release admission slot: %s", e)
            # Always clear task-local session context, even if an exception occurred.
            if ctx_token is not None and _clear_ctx is not None:
                try:
                    _clear_ctx(ctx_token)
                except Exception as e:
                    logger.debug("Failed to clear task-local session context for ctx_token=%r: %s", ctx_token, e)
            if _memory_scope is not None:
                try:
                    _memory_scope.__exit__(None, None, None)
                except Exception as e:  # pragma: no cover — defensive
                    logger.debug("Failed to reset memory user scope: %s", e)
            # Issue #2372: clear the per-turn outbound messenger so it never
            # leaks into an unrelated subsequent call sharing the same task.
            if messenger_token is not None and _clear_messenger is not None:
                try:
                    _clear_messenger(messenger_token)
                except Exception as e:  # pragma: no cover — defensive
                    logger.debug("Failed to clear outbound messenger: %s", e)
            # Restore the previous correlation id so the contextvar never leaks
            # the id of this turn into an unrelated subsequent call.
            if cid_token is not None:
                try:
                    from ._correlation import reset_correlation_id
                    reset_correlation_id(cid_token)
                except Exception as e:  # pragma: no cover — defensive
                    logger.debug("Failed to reset correlation id: %s", e)
            # Reset the turn-local profile scope so this turn's tenant namespace
            # never leaks into an unrelated later call sharing this task, and a
            # subsequent unscoped route always fails closed (Issue #4341).
            try:
                _ACTIVE_PROFILE_NS.reset(profile_token)
            except Exception as e:  # pragma: no cover — defensive
                logger.debug("Failed to reset profile namespace: %s", e)

    async def chat_with_run_control(
        self,
        agent: "Agent",
        user_id: str,
        prompt: str,
        chat_id: str = "",
        thread_id: str = "",
        user_name: str = "",
        received_at: Optional[datetime] = None,
        message_id: Optional[str] = None,
        account: str = "default",
    ) -> Dict[str, Any]:
        """Run agent.chat() with run control for better UX during long operations.
        
        This method integrates with SessionRunControl to provide:
        - Busy acknowledgment for mid-run messages
        - Pending message slot for follow-ups
        - Interrupt support via /stop command
        - Optional steering for real-time guidance
        
        Returns:
            Dict with 'response' (str) and 'metadata' (dict) keys.
            Metadata includes run control information.
        """
        if self._run_control is None:
            # Fall back to regular chat if no run control
            response = await self.chat(
                agent, user_id, prompt, chat_id, thread_id, user_name,
                received_at=received_at,
                **({"message_id": message_id} if message_id else {}),
                **({"account": account} if account != "default" else {}),
            )
            return {"response": response, "metadata": {"run_control": False}}
        
        try:
            # Import here to avoid circular dependency
            from ._run_control import RunDecision, submit_with_metadata
        except ImportError:
            # Fall back if run control not available
            response = await self.chat(
                agent, user_id, prompt, chat_id, thread_id, user_name,
                received_at=received_at,
                **({"message_id": message_id} if message_id else {}),
                **({"account": account} if account != "default" else {}),
            )
            return {"response": response, "metadata": {"run_control": False, "error": "run_control_unavailable"}}

        if self._draining:
            return {"response": RESTART_NOTICE, "metadata": {"run_control": True, "draining": True}}

        # Journal & claim before queueing so a crash while parked in run control
        # still reports the lost message on restart.
        initial_journal_key: Optional[str] = None
        if self._ingress_journal is not None and message_id:
            initial_journal_key = self.journal_queued_message(
                user_id,
                prompt,
                chat_id=chat_id,
                thread_id=thread_id,
                account=account,
                message_id=message_id,
            )
            if initial_journal_key is None:
                return {"response": "", "metadata": {"run_control": True, "duplicate": True}}

        on_discard = (
            (lambda k=initial_journal_key: self.settle_queued_journal([k], cancelled=True, complete_cancelled=True))
            if initial_journal_key
            else None
        )
        # Submit message to run control
        try:
            decision = await submit_with_metadata(
                self._run_control,
                user_id,
                prompt,
                message_id=message_id,
                journal_key=initial_journal_key,
                chat_id=chat_id,
                thread_id=thread_id,
                account=account,
                on_discard=on_discard,
            )
        except Exception:
            if initial_journal_key:
                self.settle_queued_journal([initial_journal_key], cancelled=True, complete_cancelled=True)
            raise
        
        if decision == RunDecision.STEERED:
            if initial_journal_key:
                self.settle_queued_journal([initial_journal_key], cancelled=False)
            # Message was injected into the live run via steering; the running
            # turn folds in the new guidance without a separate response here.
            ack_msg = await self._run_control.get_busy_ack_message(user_id, decision)
            return {
                "response": ack_msg,
                "metadata": {
                    "run_control": True,
                    "decision": decision.value,
                    "steered": True,
                }
            }

        if decision in (RunDecision.QUEUED, RunDecision.MERGED):
            # Message was queued or merged, return acknowledgment
            ack_msg = await self._run_control.get_busy_ack_message(user_id, decision)
            return {
                "response": ack_msg,
                "metadata": {
                    "run_control": True,
                    "decision": decision.value,
                    "queued": True
                }
            }

        # We're running now (RUN_NOW or INTERRUPTED)
        current_prompt = prompt
        current_chat_id = chat_id
        current_thread_id = thread_id
        current_account = account
        current_message_id = message_id
        primary_journal_key: Optional[str] = initial_journal_key
        current_journal_keys: List[str] = [initial_journal_key] if initial_journal_key else []
        # Only the original turn carries the platform's true arrival time; pending
        # follow-ups picked up below are later messages, so they fall back to now().
        current_received_at = received_at
        last_response = ""
        last_decision = decision
        pending_processed: List[str] = []
        resume_pending_item = getattr(type(self._run_control), "_resume_pending_item", None)
        resume_pending = getattr(type(self._run_control), "_resume_pending", None)

        while True:
            run_generation = None
            interrupt_controller = None

            if last_decision in (RunDecision.RUN_NOW, RunDecision.INTERRUPTED):
                # Register the live agent for each fresh run so that mid-run
                # STEER messages can be injected into it. finish_run() clears the
                # handle after every turn, so re-register on each pending iteration
                # too (otherwise STEER silently falls back to QUEUE after the
                # first run).
                if hasattr(self._run_control, "register_agent"):
                    try:
                        self._run_control.register_agent(user_id, agent)
                    except Exception:  # noqa: BLE001 - registration is best-effort
                        logger.debug("Failed to register agent for steering", exc_info=True)

                interrupt_controller = self._run_control.get_interrupt_controller(user_id)

            status = self._run_control.get_run_status(user_id)
            run_generation = status.get("run_generation")

            primary_entry_key: Optional[Tuple[str, str, str, str]] = None
            extra_journal_keys: List[str] = []
            if primary_journal_key and current_message_id and self._ingress_journal is not None:
                primary_entry_key = tuple(
                    self._journal_entry(
                        user_id, current_chat_id, current_account, current_message_id
                    ).values()
                )
                self._preclaimed_journal[primary_entry_key] = primary_journal_key
                extra_journal_keys = [
                    key for key in current_journal_keys if key != primary_journal_key
                ]
            elif current_journal_keys:
                extra_journal_keys = list(current_journal_keys)

            def _unconsumed_keys() -> List[str]:
                keys = list(extra_journal_keys)
                if primary_entry_key is not None:
                    leftover = self._preclaimed_journal.pop(primary_entry_key, None)
                    if leftover is not None:
                        keys.append(leftover)
                return keys

            try:
                original_interrupt = None
                if interrupt_controller and hasattr(agent, 'interrupt_controller'):
                    original_interrupt = getattr(agent, 'interrupt_controller', None)
                    agent.interrupt_controller = interrupt_controller

                chat_kwargs: Dict[str, Any] = {"received_at": current_received_at}
                if current_message_id:
                    chat_kwargs["message_id"] = current_message_id
                if current_account != "default":
                    chat_kwargs["account"] = current_account

                last_response = await self.chat(
                    agent, user_id, current_prompt, current_chat_id, current_thread_id, user_name,
                    **chat_kwargs,
                )

            except asyncio.CancelledError:
                self.settle_queued_journal(_unconsumed_keys(), cancelled=True)
                raise
            except Exception as e:
                if interrupt_controller and interrupt_controller.is_set():
                    self.settle_queued_journal(_unconsumed_keys(), cancelled=True)
                    reason = interrupt_controller.reason or "unknown"
                    return {
                        "response": f"⚠️ Task cancelled: {reason}",
                        "metadata": {
                            "run_control": True,
                            "decision": last_decision.value,
                            "interrupted": True,
                            "reason": reason,
                            "run_generation": run_generation,
                        },
                    }
                leftover = _unconsumed_keys()
                if leftover:
                    if not may_repeat(e):
                        self.settle_queued_journal(leftover, cancelled=False)
                    elif self._ingress_journal is not None:
                        for key in leftover:
                            try:
                                self._ingress_journal._release_claim(key)
                            except Exception:  # pragma: no cover — defensive
                                logger.debug("Failed to release queued journal claim", exc_info=True)
                raise
            else:
                leftover = _unconsumed_keys()
                if leftover:
                    if isinstance(last_response, _TurnNotice) and last_response != RESTART_NOTICE:
                        if self._ingress_journal is not None:
                            for key in leftover:
                                try:
                                    self._ingress_journal._release_claim(key)
                                except Exception:  # pragma: no cover — defensive
                                    logger.debug("Failed to release queued journal claim", exc_info=True)
                    else:
                        self.settle_queued_journal(
                            leftover,
                            cancelled=(last_response == RESTART_NOTICE),
                        )

            finally:
                if interrupt_controller and hasattr(agent, 'interrupt_controller'):
                    if original_interrupt is not None:
                        agent.interrupt_controller = original_interrupt
                    else:
                        agent.interrupt_controller = None

                if run_generation is not None:
                    await self._run_control.finish_run(user_id, run_generation)

            pending_items: List[Any] = []
            if resume_pending_item is not None:
                resumed = await resume_pending_item(self._run_control, user_id)
                if resumed is not None:
                    pending, pending_items = resumed
                else:
                    pending = None
                last_decision = RunDecision.RUN_NOW
            elif resume_pending is not None:
                pending = await resume_pending(self._run_control, user_id)
                last_decision = RunDecision.RUN_NOW
            else:
                # Preserve the existing interface for injected run controllers.
                pending = self._run_control.next_pending(user_id)
                if pending:
                    last_decision = await self._run_control.submit(user_id, pending)
            if not pending or last_decision not in (RunDecision.RUN_NOW, RunDecision.INTERRUPTED):
                break

            pending_processed.append(
                pending[:100] + "..." if len(pending) > 100 else pending
            )
            current_prompt = pending
            # A pending follow-up is a distinct, later message — drop the original
            # arrival time so it is stamped with its own (now()) receive time.
            current_received_at = None
            current_message_id = None
            primary_journal_key = None
            current_journal_keys = [
                item.journal_key for item in pending_items if item.journal_key
            ]
            current_chat_id = chat_id
            current_thread_id = thread_id
            current_account = account
            # Select message_id and route atomically from a single pending item
            # so merged items never synthesize a hybrid (chat_id, thread_id, account)
            # route under per_chat sessions.
            selected_item = next(
                (
                    item
                    for item in reversed(pending_items)
                    if item.chat_id
                    or item.thread_id
                    or (item.account and item.account != "default")
                ),
                None,
            )
            if selected_item is None:
                selected_item = next(
                    (item for item in reversed(pending_items) if item.message_id),
                    None,
                )
            if selected_item is not None:
                current_message_id = selected_item.message_id
                primary_journal_key = selected_item.journal_key
                if (
                    selected_item.chat_id
                    or selected_item.thread_id
                    or (selected_item.account and selected_item.account != "default")
                ):
                    current_chat_id = selected_item.chat_id
                    current_thread_id = selected_item.thread_id
                    current_account = selected_item.account or "default"

        metadata: Dict[str, Any] = {
            "run_control": True,
            "decision": decision.value,
            "completed": True,
            "run_generation": run_generation,
        }
        if pending_processed:
            metadata["pending_processed"] = pending_processed

        # Surface any agent-emitted presentation captured during the run(s) so
        # run-control callers can render interactive UI alongside the text reply.
        presentation = self.pop_last_presentation(user_id)
        if presentation is not None:
            metadata["presentation"] = presentation

        return {"response": last_response, "metadata": metadata}

    def reap_stale(self, max_age_seconds: int) -> int:
        """Remove sessions older than *max_age_seconds*.  Returns count reaped.

        Call this periodically or lazily (e.g. on each chat() call) to
        auto-clean inactive sessions and free memory.
        """
        if max_age_seconds <= 0:
            return 0
        now = time.monotonic()
        stale = [
            uid for uid, ts in self._last_active.items()
            if (now - ts) > max_age_seconds
        ]
        for storage_key in stale:
            # End the session so lifecycle hooks fire and can re-open later.
            self._fire_session_end(storage_key, reason="stale")
            self._histories.pop(storage_key, None)
            self._rewrite_bases.pop(storage_key, None)
            # Drop the prompt-prefix baseline so a reopened session establishes
            # a fresh one instead of emitting a false invalidation (Issue #3352).
            self._prefix_sig.pop(storage_key, None)
            self._last_active.pop(storage_key, None)
            self._flushed.discard(storage_key)
            self._locks.drop(storage_key)
            if self._store is not None:
                key = self._persist_key(storage_key)
                try:
                    self._store.clear_session(key)
                except Exception as e:
                    logger.warning("Failed to reap session %s: %s", key, e)
        if stale:
            logger.debug("BotSessionManager: reaped %d stale sessions", len(stale))
        return len(stale)

    async def drain(self, timeout: float) -> int:
        """Turn new messages away and let running turns send their replies.

        For a session manager about to be discarded: it takes no turns afterwards.
        Returns how many turns still run after ``timeout`` seconds.
        """
        self._draining = True
        deadline = time.monotonic() + timeout
        while (now := time.monotonic()) < deadline:
            if self.running_turns():
                self._last_work = now
            elif (
                not self._mirror_tasks
                and not self._pending_append_tasks
                and now - self._last_work >= _REPLY_GRACE_SECONDS
            ):
                break
            await asyncio.sleep(0.1)
        # Pending appends either finish within the drain budget above or are
        # stopped here, so no worker outlives the manager.
        await self.stop_pending_appends()
        return self.running_turns()

    def running_turns(self) -> int:
        """How many accepted turns have not ended: they wait for a run slot, run or reply."""
        turns = sum(self._in_flight.values()) + self._queued_turns
        return (turns or self._sends) + self._receiving_hooks

    @contextmanager
    def receiving_hook(self):
        """Count a distinct inbound message waiting for its received hook."""
        self._receiving_hooks += 1
        try:
            yield
        finally:
            self._receiving_hooks -= 1
            self._last_work = time.monotonic()

    @contextmanager
    def sending(self):
        """Marks a send to the platform, so that a drain waits for it."""
        self._sends += 1
        try:
            yield
        finally:
            self._sends -= 1
            self._last_work = time.monotonic()

    def _finish_in_flight(self, storage_key: Optional[str]) -> None:
        if storage_key is None:
            return
        remaining = self._in_flight.get(storage_key, 0) - 1
        if remaining > 0:
            self._in_flight[storage_key] = remaining
        else:
            self._in_flight.pop(storage_key, None)
            self._add_waiting_passive(storage_key)
        self._last_work = self._last_active[storage_key] = time.monotonic()

    def warm_sessions(self) -> "List[WarmSession]":
        """Snapshot the warm per-session caches as :class:`WarmSession` facts.

        Issue #3804: carries just enough state for the pure core planner
        (:func:`praisonaiagents.gateway.plan_pressure_evictions`) to name the
        coldest *rebuildable* caches to soft-evict under memory pressure:

        * ``last_activity`` — the LRU key (coldest evicted first).
        * ``in_flight`` — a turn is executing against the cache (never evict).
        * ``flushed`` — the transcript is durably persisted and therefore
          rebuildable. Only true when a persistent ``store`` is configured *and*
          this session's last write completed (tracked per key in
          ``_flushed``). Without a store, or after a failed/partial persist,
          the in-memory copy is the only current one, so it is treated as
          unflushed and never evicted (evicting it would lose data).
        """
        from praisonaiagents.gateway import WarmSession  # lazy, core contract

        has_store = self._store is not None
        return [
            WarmSession(
                session_id=key,
                last_activity=self._last_active.get(key, 0.0),
                in_flight=self._in_flight.get(key, 0) > 0,
                flushed=has_store and key in self._flushed,
            )
            for key in list(self._histories.keys())
        ]

    def _soft_evict(self, storage_key: str) -> bool:
        """Drop only the *in-memory* history for *storage_key* (no store touch).

        The durable copy in the session store is left intact, so the next turn
        transparently reloads the transcript — soft eviction is a lossless,
        self-healing pressure valve, not a session teardown. Unlike
        ``reap_stale`` it does NOT fire ``SESSION_END`` or clear the store.
        Returns ``True`` if an in-memory cache was actually dropped.
        """
        if storage_key not in self._histories:
            return False
        self._histories.pop(storage_key, None)
        self._rewrite_bases.pop(storage_key, None)
        # Reset the prompt-prefix baseline so the reloaded session starts a
        # fresh baseline rather than firing a false invalidation (Issue #3352).
        self._prefix_sig.pop(storage_key, None)
        # The in-memory copy is gone; its flush marker no longer applies (the
        # next load re-establishes state from the store).
        self._flushed.discard(storage_key)
        return True

    def sweep_under_pressure(
        self,
        memory_pressure: "MemoryPressureProtocol",
        headroom: float = 0.9,
    ) -> int:
        """Soft-evict the coldest rebuildable caches under memory pressure.

        Issue #3804: the runtime enactor for the core planner. Reads the real
        container budget/RSS from *memory_pressure* (a
        :class:`praisonaiagents.gateway.MemoryPressureProtocol`), asks
        :func:`plan_pressure_evictions` which caches to shed, and drops their
        in-memory history LRU-first — re-sampling RSS as it goes so it stops as
        soon as RSS is back within ``headroom`` of the budget (avoiding
        over-shedding). In-flight and unflushed caches are never touched.

        A no-op (returns ``0``) when the platform cannot report a budget, so a
        host without a cgroup limit keeps today's behaviour exactly. Call it on
        the gateway's existing periodic tick, alongside ``reap_stale``.
        """
        from praisonaiagents.gateway import plan_pressure_evictions  # lazy

        try:
            budget = memory_pressure.cgroup_limit_mb()
            rss = memory_pressure.anon_rss_mb()
        except Exception as e:  # pragma: no cover — defensive
            logger.debug("Memory-pressure probe failed; skipping sweep: %s", e)
            return 0

        plan = plan_pressure_evictions(
            budget, rss, self.warm_sessions(), headroom_ratio=headroom
        )
        if not plan:
            return 0

        try:
            target = float(budget) * float(headroom)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            target = 0.0

        evicted = 0
        for storage_key in plan:
            # Re-check in-flight at enact time: a turn may have started against
            # this cache after the plan was computed. Never abort live work.
            if self._in_flight.get(storage_key, 0) > 0:
                continue
            if self._soft_evict(storage_key):
                evicted += 1
                # Re-sample and stop once back within budget so we shed the
                # minimum number of caches (planner returns all, coldest-first).
                try:
                    if memory_pressure.anon_rss_mb() <= target:
                        break
                except Exception:  # pragma: no cover — defensive
                    break
        if evicted:
            logger.info(
                "BotSessionManager: soft-evicted %d cold session cache(s) "
                "under memory pressure", evicted
            )
        return evicted

    def _effective_bot_key(self) -> str:
        """Return a stable per-bot key for isolating entries in a shared platform store."""
        if self._bot_key:
            return self._bot_key
        account = str(self._account or "").strip()
        if account and account.lower() not in ("default", (self._platform or "").strip().lower()):
            return hashlib.sha256(f"account:{account}".encode()).hexdigest()[:12]
        return ""

    def _journal_entry(
        self, user_id: str, chat_id: str, account: str, message_id: str
    ) -> Dict[str, str]:
        """What the ingress journal knows a message by."""
        legacy_account = account if account and account != "default" else (self._account or "default")
        effective_account = legacy_account
        if self._bot_key and (not account or account == "default"):
            effective_account = "default"
        bot_key = self._effective_bot_key()
        platform = self._platform or "unknown"
        if not bot_key and self._platform and effective_account.strip().lower() == platform.strip().lower():
            effective_account = "default"
        journal_account = ":".join(filter(None, (effective_account, bot_key)))
        channel_id = chat_id or user_id
        if legacy_account != effective_account and self._ingress_journal is not None:
            journal_account = self._ingress_journal._account_for_redelivery(
                platform, journal_account, ":".join(filter(None, (legacy_account, bot_key))),
                channel_id, message_id,
            )
        return {
            "platform": platform,
            "account": journal_account,
            "channel_id": channel_id,
            "message_id": message_id,
        }

    def journal_queued_message(
        self,
        user_id: str,
        prompt: str,
        *,
        chat_id: str = "",
        thread_id: str = "",
        account: str = "default",
        message_id: Optional[str] = None,
    ) -> Optional[str]:
        """Record and claim a queued message so a crash before it runs notifies its chat."""
        journal = self._ingress_journal
        if journal is None or not message_id:
            return None
        key = journal.receive(
            **self._journal_entry(user_id, chat_id, account, message_id),
            payload={
                "user_id": user_id,
                "prompt": prompt,
                "chat_id": chat_id,
                "thread_id": thread_id,
            },
        )
        if key is None:
            return None
        journal._claim_entry(key)
        return key

    def settle_queued_journal(
        self,
        journal_keys: List[str],
        *,
        cancelled: bool = False,
        complete_cancelled: bool = False,
    ) -> None:
        """Complete or disown journal entries previously claimed by :meth:`journal_queued_message`."""
        journal = self._ingress_journal
        if journal is None:
            return
        for key in journal_keys:
            try:
                if cancelled:
                    journal.disown(key)
                    if complete_cancelled:
                        self._complete_journal(key)
                else:
                    self._complete_journal(key)
            except Exception as e:
                logger.warning("Failed to settle queued journal entry: %s", e)

    def _note_burst(self, entry: Dict[str, str], others: List[Dict[str, str]]) -> None:
        """Remember which messages the turn of *entry* answers besides its own."""
        key = ":".join(entry.values())
        self._burst_others.pop(key, None)
        if others:
            self._burst_others[key] = others
            if len(self._burst_others) > 1024:
                del self._burst_others[next(iter(self._burst_others))]

    def _complete_journal(self, journal_key: str) -> None:
        """Settle a turn's entry, and those of the messages that its burst joined."""
        journal = self._ingress_journal
        journal.complete(journal_key)
        for other in self._burst_others.pop(journal_key.rpartition(":")[0], ()):
            other_key = journal.receive(**other)
            if other_key is not None:
                journal.complete(other_key)

    def complete_last_journal_entry(
        self, journal_key: Optional[str] = None
    ) -> bool:
        """Complete a deferred inbound journal entry after delivery.

        Call this *after* the reply has been durably delivered to the platform
        so the inbound entry is settled only once the user has actually been
        answered (Issue #5152).

        Args:
            journal_key: The exact deferred key to settle. **Prefer passing
                this** — under concurrent turns (different users run under
                different per-storage-key locks) the manager-wide "last" slot
                is ambiguous, so settling a specific key guarantees turn A's
                acknowledgement never settles turn B's still-undelivered
                inbound. When ``None`` (single-turn convenience), the most
                recently deferred key is used.

        Returns True if an entry was completed, False if no matching entry was
        pending.
        """
        if self._ingress_journal is None:
            return False
        key = journal_key if journal_key is not None else self._last_journal_key
        if key is None:
            return False
        try:
            self._complete_journal(key)
        except Exception as e:
            logger.warning("Failed to complete journal entry: %s", e)
            return False
        # Settle bookkeeping: drop the key from the deferred set and clear the
        # convenience slot only when it referred to this key (so a concurrent
        # turn's slot is never silently cleared out from under it).
        self._deferred_journal_keys.discard(key)
        if self._last_journal_key == key:
            self._last_journal_key = None
        return True

    def lost_messages(self) -> Dict[Tuple[str, str, str], List[Any]]:
        """Messages of this bot whose turn ended with the process, by chat.

        The key is ``(chat id, thread id, user id)``; the values are the journal
        entries, oldest first.
        """
        found: Dict[Tuple[str, str, str], List[Any]] = {}
        bot_key = self._effective_bot_key()
        for entry in self._ingress_journal.lost() if self._ingress_journal else []:
            # "name:key" for an identified bot (token or stable account/config scope);
            # an unscoped single tokenless bot only claims legacy unscoped "default" entries.
            mine = (
                entry.account.endswith(f":{bot_key}")
                if bot_key
                else entry.account == "default"
            )
            if entry.platform != self._platform or not mine:
                continue
            data = json.loads(entry.payload)
            where = (entry.channel_id, data.get("thread_id") or "", data.get("user_id") or "")
            found.setdefault(where, []).append(entry)
        return found

    def _should_reset_session(self, storage_key: str) -> bool:
        """Check if a session should be reset based on the policy.
        
        Args:
            storage_key: The storage key for the user
            
        Returns:
            True if session should be reset
        """
        if self._reset_policy.mode == "none":
            return False
        
        # Get timestamps
        now = time.monotonic()
        last_activity = self._last_active.get(storage_key, now)
        last_reset = self._last_reset.get(storage_key, 0)
        
        # If this is a new session, initialize timestamps but don't reset
        if storage_key not in self._last_reset:
            self._last_reset[storage_key] = now
            if storage_key not in self._last_active:
                self._last_active[storage_key] = now
                return False
        
        return self._reset_policy.should_reset(
            last_activity=last_activity,
            last_reset=last_reset,
            now=now,
            current_datetime=datetime.now()
        )
    
    def _clear_session_data(self, storage_key: str, persist_key: str) -> None:
        """Clear session data for a session.

        Args:
            storage_key: The in-memory storage key for the session
            persist_key: The persistent-store key for the session (already
                derived via ``_session_key``/``_persist_key`` so per_chat
                scope clears the shared key, not a re-derived per_user one).
        """
        self._histories.pop(storage_key, None)
        self._rewrite_bases.pop(storage_key, None)
        # Reset the prompt-prefix baseline with the history so the next turn on
        # this key starts a fresh baseline rather than comparing against the
        # cleared session and firing a false invalidation (Issue #3352).
        self._prefix_sig.pop(storage_key, None)
        # Don't clear last_active as we still need it for idle tracking
        # Don't drop lock here as it may still be held by caller
        
        if self._store is not None:
            try:
                self._store.clear_session(persist_key)
            except Exception as e:
                logger.warning("Failed to clear session in store: %s", e)
    
    def pop_last_presentation(self, user_id: str) -> Optional[Any]:
        """Return and clear the last agent-emitted presentation for *user_id*.

        Channel adapters call this immediately after ``chat()`` to check whether
        the agent attached interactive UI to its reply. Returns the portable
        ``MessagePresentation`` (which the adapter renders via the per-channel
        renderer) or ``None`` when the reply was plain text. Consuming clears it
        so a later text-only turn never re-renders stale buttons.
        """
        return self._last_presentation.pop(self._storage_key(user_id), None)

    def record_passive(
        self,
        user_id: str,
        content: str,
        sender: str = "",
        **route: str,
    ) -> bool:
        """Append a group message as passive context without running the agent.

        Issue #3380: under the ``observe`` group policy a message that does not
        address the bot is recorded into the session transcript as an ordinary
        ``user`` turn (optionally attributed to its sender for multi-party
        chats) so that when the bot is next mentioned it can see the preceding
        conversation. No agent run is dispatched. Appends directly under a
        per-key threading lock so it is safe to call from any sync/async
        context (including inline on the inbound handler's own loop thread);
        errors are swallowed. During a turn of the same session the entry waits
        until the turn has saved its transcript.

        Optional ``chat_id``/``thread_id``/``account``/``chat_type`` route kwargs
        are threaded through so that with ``session_scope='per_chat'`` the
        passive entry lands on the same shared group key that a subsequent
        addressed turn reads from (Issue #2376 routing); without them behaviour
        is unchanged (per_user, keyed by the sender's session).
        """
        if not content:
            return False
        text = self._attribute(content, sender) if sender else content
        entry = {
            "role": "user",
            "content": text,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "passive": True,
        }
        # A single fire-and-forget append. Unlike the outbound mirror (called
        # from other threads / cron), ``record_passive`` runs inline on the
        # inbound handler's own event-loop thread, so the cross-thread
        # ``run_coroutine_threadsafe`` bridge would dead-lock waiting on the
        # very loop that is calling it. Append directly under a per-key
        # threading lock (no asyncio lock touched) so it is safe from any
        # context and never blocks the loop.
        try:
            storage_key = self._storage_key(user_id, **route)
            if self._in_flight.get(storage_key):
                self._waiting_passive.setdefault(storage_key, []).append((user_id, entry, route))
            else:
                self._append_passive(storage_key, user_id, [entry], route)
            return True
        except Exception as e:  # pragma: no cover — defensive, never break inbound
            logger.warning("record_passive failed: %s", e)
            return False

    def _add_waiting_passive(self, storage_key: str) -> None:
        """Add the messages that were observed during a turn that has ended."""
        waiting = self._waiting_passive.pop(storage_key, None)
        if not waiting:
            return
        user_id, _, route = waiting[0]
        try:
            self._append_passive(storage_key, user_id, [entry for _, entry, _ in waiting], route)
        except Exception as e:  # pragma: no cover — defensive, never break a turn
            logger.warning("Could not record the observed messages: %s", e)

    def _append_passive(
        self, storage_key: str, user_id: str, entries: List[Dict[str, Any]], route: Dict[str, str],
    ) -> None:
        sync_locks = getattr(self, "_user_sync_locks", None)
        if sync_locks is None:
            self._user_sync_locks = sync_locks = {}
        lock = sync_locks.get(storage_key)
        if lock is None:
            import threading
            lock = sync_locks[storage_key] = threading.Lock()
        with lock:
            # This append rewrites the transcript, including any completed room turns.
            history = self._load_history(user_id, preserve_room_routing=True, **route)
            history.extend(entries)
            self._save_history(user_id, history, **route)
            self._last_active[storage_key] = time.monotonic()

    def reset(self, user_id: str, **route: str) -> bool:
        """Clear a session's history.  Returns True if it existed.

        Accepts optional ``chat_id``/``thread_id``/``chat_type`` so a ``/new``
        command issued in a group/channel clears the shared per_chat session
        (Issue #2376); without them behaviour is unchanged (per_user).
        """
        storage_key = self._storage_key(user_id, **route)
        existed = storage_key in self._histories
        
        self._clear_session_data(storage_key, self._persist_key(storage_key))
        self._last_active.pop(storage_key, None)
        self._waiting_passive.pop(storage_key, None)
        self._last_reset[storage_key] = time.monotonic()
        self._append_generation[storage_key] = self._append_generation.get(storage_key, 0) + 1
        # Clear any per-user model override (set via /model) so a "start fresh"
        # actually remedies a bad/unavailable model instead of every later turn
        # silently failing at the provider (Issue #4318). Overrides are keyed by
        # the per-user storage key (no route), exactly as /model and chat() key
        # them, so a group /new still clears the issuing user's override. The
        # durable copy is cleared too, or a restart would resurrect it.
        self.clear_model_override(user_id)

        # Fire SESSION_END lifecycle hook (no-op when no hooks registered),
        # then forget the session so a subsequent message re-opens it.
        self._fire_session_end(storage_key, reason="clear")

        return existed

    def cancel_run(
        self, user_id: str, reason: str = "user_cancel", chat_id: str = ""
    ) -> bool:
        """Cancel an active run for a user.
        
        Args:
            user_id: Raw platform user id
            reason: Reason for cancellation
            chat_id: Prefer the user's run in this chat
            
        Returns:
            bool: True if there was an active run to cancel, False otherwise
        """
        # Only the turn itself knows its route's profile, which is part of its
        # key, so the user's runs are also looked up by sender, newest first.
        runs = [
            (run, chat) for run, sender, chat in reversed(list(self._run_origins.values()))
            if sender == str(user_id)
        ]
        controller = (
            next((run for run, chat in runs if chat_id and chat == str(chat_id)), None)
            or self._active_runs.get(self._storage_key(user_id))
            or next((run for run, _ in runs), None)
        )
        if controller:
            controller.request(reason)
            return True
        return False

    def request_remote_stop(self, user_id: str, chat_id: str = "") -> bool:
        """Ask the other gateway replicas to cancel the user's run.

        Returns ``True`` when a request is on its way, which does not say that a
        run exists. ``False`` without a shared turn lock, while that lock is
        degraded, or outside an event loop.
        """
        request_stop = getattr(self._locks, "request_stop", None)
        if request_stop is None or getattr(self._locks, "_degraded", False):
            return False
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False

        async def send() -> None:
            try:
                await asyncio.wait_for(
                    request_stop(self._remote_stop_scope(user_id), str(chat_id)),
                    _REMOTE_STOP_TIMEOUT_SECONDS,
                )
            except Exception as e:
                logger.warning("Failed to send a stop request to other replicas: %r", e)

        self._start_remote_stop_task(send())
        return True

    def _remote_stop_scope(self, user_id: str) -> str:
        # Not the session key: the replica that gets /stop does not know the run's route.
        return f"{self._platform}:{self._effective_bot_key()}:{user_id}"

    def _start_remote_stop_task(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._remote_stop_tasks.add(task)
        task.add_done_callback(self._remote_stop_tasks.discard)

    async def _watch_remote_stop(self, controller: Any, user_id: str) -> None:
        """Apply a /stop that another replica received while this run is active."""
        locks, scope = self._locks, self._remote_stop_scope(user_id)
        old_dropped = False  # a request from before this run is not for it
        last_seen, polls = None, 0  # how often in a row the same request was there
        # A cancelled run may take long to end; it must not take a later run's stop.
        while id(controller) in self._run_origins and not controller.is_set():
            try:
                chat_id = await asyncio.wait_for(locks.peek_stop(scope), _REMOTE_STOP_TIMEOUT_SECONDS)
                polls = polls + 1 if chat_id == last_seen else 1
                last_seen = chat_id
                chats = [c for _, u, c in self._run_origins.values() if u == str(user_id)]
                # The run in another chat may be on another replica, so that request
                # stays for two polls. Then no replica runs it, and as with one
                # gateway the user's other run is meant.
                if chat_id is not None and (
                    not old_dropped or chat_id in ("", *chats) or polls > 2
                ):
                    chat_id = await asyncio.wait_for(locks.take_stop(scope), _REMOTE_STOP_TIMEOUT_SECONDS)
                    if old_dropped and chat_id is not None and id(controller) in self._run_origins:
                        self.cancel_run(user_id, "user_stop_command", chat_id=chat_id)
                old_dropped = True
            except Exception as e:
                logger.debug("Failed to read a stop request: %r", e)
            await asyncio.sleep(_REMOTE_STOP_POLL_SECONDS)

    def cancel_runs_where(
        self, should_cancel: Callable[[str, str], bool], reason: str = "user_cancel"
    ) -> int:
        """Cancel active runs for which ``should_cancel(sender_id, chat_id)`` holds.

        The check stays in force until the next call: a turn that waits for a
        lock, a run slot or the debounce window is asked just before it starts.
        The sender is the raw platform id, also when the run is keyed by a
        linked identity or a profile. ``chat()`` raises ``InterruptedError`` for
        such a run, also when its agent still finishes with an answer. Returns
        how many active runs were cancelled.
        """
        self._drop_turn = should_cancel
        cancelled = 0
        for key, (controller, sender_id, chat_id) in list(self._run_origins.items()):
            if should_cancel(sender_id, chat_id):
                self._run_origins.pop(key, None)
                controller.request(reason)
                cancelled += 1
        return cancelled

    def supersede_run(
        self, user_id: str, chat_id: str, message_id: str = "", text: str = ""
    ) -> bool:
        """With ``busy_mode: interrupt``, cancel the sender's run in this chat.

        For a new message, before it waits for that run. ``chat()`` raises
        ``InterruptedError`` for the cancelled run, so its answer is not sent;
        the history keeps its message, with a note in place of the answer. A
        protected run (a subagent, a compaction) goes on, and the message waits.
        So does the run of the same or a later message, and one whose approval
        request *text* may answer. Returns whether a run was cancelled.
        """
        # Without a chat or a sender, unrelated events would cancel each other.
        if self._busy_mode != "interrupt" or self._draining or not chat_id or user_id in ("", "unknown"):
            return False
        runs = [
            (key, run) for key, (run, sender, chat) in list(self._run_origins.items())
            if (sender, chat) == (str(user_id), str(chat_id))
            and not getattr(run, "is_protected", lambda: False)()
            and _is_later_message(message_id, getattr(run, "message_id", ""))
        ]
        if runs:
            from ._approval_base import classify_keyword

            answer = str(text).rsplit("]\n", 1)[-1]  # below the message it quotes
            if classify_keyword(answer) and answer.strip().lower() not in ("stop", "cancel"):
                return False
        for key, run in runs:
            self._run_origins.pop(key, None)
            run.superseded = True
            run.request("user_new_message")
        return bool(runs)

    def get_active_runs(self) -> List[str]:
        """Get list of user IDs with active runs."""
        return list(self._active_runs.keys())

    def note_run_progress(self) -> None:
        """Record in-run progress for channel-health liveness (Issue #2393).

        Called when a run makes real progress (run start, a streamed
        token/draft edit bridged through ``stream_callback``, or a tool event)
        so the health monitor can tell an actively-progressing long run from a
        genuinely-hung one. Best-effort and side-effect-free beyond the
        timestamp; never raises.
        """
        self._last_run_progress = time.time()

    def last_run_progress(self) -> Optional[float]:
        """Return the most recent in-run progress timestamp (or ``None``).

        Read by the bot adapter's health builder so the evaluator's busy branch
        can use ``max(last_activity, last_run_progress)`` — keeping a streaming
        or tool-calling run BUSY rather than mistaking its wall-clock for a
        stuck socket.
        """
        return self._last_run_progress

    def _add_mirror_entry_sync(self, user_id: str, entry: dict) -> bool:
        """Thread-safe method to add a mirror entry to user's history.
        
        This method coordinates with the asyncio locks used by chat() 
        to prevent race conditions. Called by mirror_to_session().
        
        Args:
            user_id: Raw platform user id
            entry: Mirror entry dict to append to history
            
        Returns:
            bool: True on success, or when the save has been started on the running
            event loop; False on failure
        """
        import asyncio
        
        def _sync_add_entry():
            # Get the event loop that owns the asyncio locks
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                # No event loop running - we need to use threading synchronization
                # This happens when called from sync contexts like cron jobs
                storage_key = self._storage_key(user_id)
                self._last_active[storage_key] = time.monotonic()
                
                # Create a temporary threading lock for this user to prevent concurrent
                # access to the same user's history from multiple sync threads
                import threading
                user_sync_lock = getattr(self, '_user_sync_locks', None)
                if user_sync_lock is None:
                    self._user_sync_locks = {}
                    user_sync_lock = self._user_sync_locks
                
                if storage_key not in user_sync_lock:
                    user_sync_lock[storage_key] = threading.Lock()
                
                with user_sync_lock[storage_key]:
                    history = self._load_history(user_id, preserve_room_routing=True)
                    history.append(entry)
                    self._save_history(user_id, history)
                return True
                
            # Waiting here would stop the loop, and with it the save itself. The task
            # takes the lock of the user as soon as the loop goes on, so the reply to
            # the message waits for it.
            task = loop.create_task(self._add_mirror_entry_async(user_id, entry))
            self._mirror_tasks.add(task)  # the loop keeps only a weak reference
            task.add_done_callback(self._mirror_tasks.discard)
            return True
        
        try:
            return _sync_add_entry()
        except Exception as e:
            logger.warning("_add_mirror_entry_sync failed: %s", e)
            return False
    
    async def _add_mirror_entry_async(self, user_id: str, entry: dict) -> bool:
        """Async helper for _add_mirror_entry_sync."""
        try:
            storage_key = self._storage_key(user_id) 
            self._last_active[storage_key] = time.monotonic()
            
            # Use the same per-user lock that chat() uses
            user_lock = self._get_lock(user_id)
            async with user_lock:
                # Load history (may hit disk via run_in_executor for async safety)
                loop = asyncio.get_running_loop()
                history = await loop.run_in_executor(
                    None, partial(self._load_history, user_id, preserve_room_routing=True)
                )
                history = list(history)  # Ensure it's mutable
                history.append(entry)
                
                # Save updated history
                await loop.run_in_executor(
                    None, self._save_history, user_id, history
                )
            return True
        except asyncio.CancelledError:
            logger.warning("A stop may have cut the save of a scheduled answer for %s", self._platform)
            raise
        except Exception as e:
            logger.warning("_add_mirror_entry_async failed: %s", e)
            return False

    def reset_all(self) -> int:
        """Clear all user sessions.  Returns the count cleared."""
        count = len(self._histories)

        # End every open session so lifecycle hooks fire and can re-open later.
        for storage_key in list(self._seen_sessions):
            self._fire_session_end(storage_key, reason="clear_all")

        if self._store is not None:
            for storage_key in list(self._histories.keys()):
                key = self._persist_key(storage_key)
                try:
                    self._store.clear_session(key)
                except Exception as e:
                    logger.warning("Failed to clear session %s: %s", key, e)

        self._histories.clear()
        self._rewrite_bases.clear()
        self._append_epoch += 1  # invalidate pending continuation appends from before the reset
        # Clear prompt-prefix baselines alongside history so reopened sessions
        # each establish a fresh baseline (Issue #3352).
        self._prefix_sig.clear()
        # Clear per-user model overrides too so a global reset actually starts
        # every user fresh on the agent's configured model (Issue #4318),
        # including the durable copy that would otherwise come back on restart.
        # Also retry any previously pending durable clears.
        candidates = (
            set(self._model_overrides)
            | set(self._model_override_pending_clear)
            | self._durable_override_storage_keys()
        )
        for storage_key in candidates:
            with self._override_key_lock(storage_key):
                if self._clear_durable_model_override(storage_key):
                    self._model_override_pending_clear.discard(storage_key)
                else:
                    self._model_override_pending_clear.add(storage_key)
                self._model_overrides.pop(storage_key, None)
        self._model_override_once.clear()
        self._model_override_clients.clear()
        return count

    @property
    def active_sessions(self) -> int:
        """Number of users with stored history."""
        return len(self._histories)

    def get_user_ids(self) -> List[str]:
        """List user IDs with active sessions."""
        return list(self._histories.keys())

    def export_history(self, storage_key: str) -> List[Dict[str, Any]]:
        """Return a copy of the transcript for a resolved *storage_key*.

        Used by the gateway's live-session handoff (Issue #4660) to read the
        current session's transcript so it can be seeded onto a freshly created
        thread/DM on another platform. Prefers the durable store (so a
        soft-evicted but persisted session is still exportable) and falls back
        to the in-memory cache. Keys are the resolved storage keys reported by
        :meth:`warm_sessions` / :meth:`get_user_ids` — no user-id resolution is
        applied here, so the caller controls exactly which session moves.
        """
        try:
            history = self._read_exported_history(storage_key)
        except Exception as e:  # pragma: no cover — defensive
            logger.warning("export_history store read failed: %s", e)
            history = list(self._histories.get(storage_key, []))
        # Room replay metadata is local to a room's roster. Keep it out of
        # portable transcripts, including when only the warm cache exists.
        for index, row in enumerate(history):
            metadata = row.get("metadata")
            if isinstance(metadata, dict) and "room_routing" in metadata:
                row = dict(row)
                row.pop("metadata")
                remaining = {key: value for key, value in metadata.items() if key != "room_routing"}
                if remaining:
                    row["metadata"] = remaining
                history[index] = row
        return history

    def _read_exported_history(self, storage_key: str) -> List[Dict[str, Any]]:
        if storage_key in self._histories and storage_key not in self._flushed:
            return list(self._histories[storage_key])
        if self._store is not None:
            history = self._store.get_chat_history(self._persist_key(storage_key))
            if history is not None:
                return list(history)
        return list(self._histories.get(storage_key, []))

    def _append_token(self, key: str) -> Tuple[int, int]:
        return (self._append_epoch, self._append_generation.get(key, 0))

    async def _append_delivered_exchange(
        self, key: str, prompt: str, result: str,
    ) -> None:
        token = self._append_token(key)
        if key in self._pending_append_workers:
            # Reserve order: this exchange waits behind the one already in
            # flight or queued for the same session.
            self._pending_append_queues.setdefault(key, deque()).append((prompt, result, token))
            worker = self._pending_append_workers[key]
            if worker is None:
                return  # first acquisition in flight; it starts the worker
            if not worker.done():
                return
            # The worker finished but its done callback has not run yet; the
            # new queue still needs a live worker.
            self._start_append_worker(key)
            return
        self._pending_append_workers[key] = None  # first acquisition in flight
        try:
            await self._append_delivered_exchange_locked(key, prompt, result, token)
        except TurnLockUnavailableError:
            queue = self._pending_append_queues.setdefault(key, deque())
            queue.appendleft((prompt, result, token))
            self._start_append_worker(key)
            return
        except asyncio.CancelledError:
            if self._pending_append_workers.get(key, "missing") is None:
                self._pending_append_workers.pop(key, None)
            self._pending_append_queues.pop(key, None)  # shutdown: discard queued exchanges
            raise
        except BaseException:
            if self._pending_append_workers.get(key, "missing") is None:
                self._pending_append_workers.pop(key, None)
            if self._pending_append_queues.get(key):
                self._start_append_worker(key)
            else:
                self._pending_append_queues.pop(key, None)
            raise
        if self._pending_append_workers.get(key, "missing") is None:
            self._pending_append_workers.pop(key, None)
        if self._pending_append_queues.get(key):
            self._start_append_worker(key)

    def _start_append_worker(self, key: str) -> None:
        task = asyncio.get_running_loop().create_task(self._drain_pending_appends(key))
        self._pending_append_workers[key] = task
        self._pending_append_tasks.add(task)

        def _done(finished: asyncio.Task, pending_key: str = key) -> None:
            self._pending_append_tasks.discard(finished)
            if self._pending_append_workers.get(pending_key) is finished:
                self._pending_append_workers.pop(pending_key, None)

        task.add_done_callback(_done)

    async def _append_delivered_exchange_locked(
        self, key: str, prompt: str, result: str, token: Optional[Tuple[int, int]] = None,
    ) -> bool:
        async with self._locks.get(key):
            if token is not None and token != self._append_token(key):
                return False  # session was reset while this append waited
            # Let a failed read abort the append rather than replace history.
            history = (
                self._read_rewrite_history(key) if self._store is not None
                else self._read_exported_history(key)
            )
            history.extend((
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": result},
            ))
            self._save_history_for_key(key, history)
            self._last_active[key] = time.monotonic()
            return True

    async def _drain_pending_appends(self, key: str) -> None:
        queue = self._pending_append_queues[key]
        delay = self._APPEND_RETRY_INITIAL_SECONDS
        try:
            while queue:
                prompt, result, token = queue[0]
                if token != self._append_token(key):
                    queue.popleft()  # session reset while this exchange waited
                    continue
                try:
                    await self._append_delivered_exchange_locked(key, prompt, result, token)
                except TurnLockUnavailableError:
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, self._APPEND_RETRY_MAX_SECONDS)
                    continue
                except Exception:
                    logger.warning("BotOS: scheduled delivery history update failed", exc_info=True)
                    queue.popleft()  # drop only the failed head; keep later exchanges
                    delay = self._APPEND_RETRY_INITIAL_SECONDS
                    continue
                queue.popleft()
                delay = self._APPEND_RETRY_INITIAL_SECONDS
        finally:
            self._pending_append_queues.pop(key, None)

    async def stop_pending_appends(self) -> None:
        """Cancel queued delivered-history appends at shutdown and drop them."""
        tasks = [task for task in self._pending_append_tasks if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._pending_append_queues.clear()

    def seed_history(
        self, storage_key: str, history: List[Dict[str, Any]]
    ) -> None:
        """Seed a resolved *storage_key* session with *history*.

        The counterpart to :meth:`export_history` for live-session handoff
        (Issue #4660): the destination session on the target platform is
        primed with the origin transcript so the same conversation continues
        seamlessly there. Writes both the in-memory cache and the durable
        store (when configured) under the resolved key, mirroring
        :meth:`_save_history` but keyed directly (no user-id resolution).
        """
        history = list(history)
        self._histories[storage_key] = history
        self._rewrite_bases.pop(storage_key, None)
        if self._store is not None:
            key = self._persist_key(storage_key)
            self._flushed.discard(storage_key)
            try:
                durable = self._read_store_history(key)
                if durable is not None:
                    self._rewrite_bases[storage_key] = (self._history_revision(durable), True)
            except Exception as e:
                logger.debug("Could not read a baseline before seeding session: %s", e)
            try:
                if hasattr(self._store, "set_chat_history"):
                    saved = self._store.set_chat_history(key, history) is not False
                else:
                    saved = self._store.clear_session(key) is not False
                    for msg in history:
                        if not saved:
                            break
                        saved = self._store.add_message(
                            key,
                            msg.get("role", "user"),
                            msg.get("content", ""),
                            msg.get("metadata"),
                        ) is not False
            except Exception as e:  # pragma: no cover — defensive
                logger.warning("seed_history store write failed: %s", e)
            else:
                if saved:
                    self._flushed.add(storage_key)
                    self._rewrite_bases.pop(storage_key, None)
                else:
                    logger.warning("seed_history store write returned False")
        self._last_active[storage_key] = time.monotonic()


def resolve_durable_store_dir(platform: str = ""):
    """Resolve the canonical per-platform SQLite store directory for durability.

    Returns ``~/.praisonai/state/<platform>/`` (created if missing), where the
    inbound journal, inbound DLQ and outbound queue databases for a given
    platform live so all durable components share one canonical store instead of
    three ad-hoc file paths. ``PRAISONAI_HOME`` overrides the base directory when
    set.

    The store is scoped by ``platform`` so that bots on different platforms
    (telegram, discord, slack, ...) running under the same ``PRAISONAI_HOME`` do
    not share a journal/DLQ. This prevents one platform's DLQ replay from
    consuming another platform's failed inbound events and avoids dedup-tuple
    collisions across platforms.
    """
    import re as _re
    from .._paths import praisonai_home

    store_dir = praisonai_home() / "state"
    # Scope by platform so each adapter gets an isolated journal + DLQ.
    safe_platform = _re.sub(r"[^A-Za-z0-9_.-]", "_", platform).strip("_") if platform else ""
    if safe_platform:
        store_dir = store_dir / safe_platform
    store_dir.mkdir(parents=True, exist_ok=True)
    return store_dir


def _build_durable_components(config, platform: str):
    """Default-construct the inbound journal + DLQ for durable delivery.

    Durability is on by default for gateway/bot runs. Reads an optional
    ``delivery`` config block (``durable`` flag + ``store`` override); when
    durability is enabled, builds an :class:`InboundJournal` (dedup + crash
    replay) and an :class:`InboundDLQ` (failed-inbound replay) against one
    canonical per-agent SQLite store. Returns ``(ingress_journal, dlq)``;
    either may be ``None`` if durability is disabled or construction fails
    (in which case the manager safely falls back to in-memory behaviour).
    """
    delivery = getattr(config, "delivery", None) if config is not None else None
    # Default ON: durability is the safe default unless explicitly disabled.
    durable = True if delivery is None else getattr(delivery, "durable", True)
    if not durable:
        return None, None

    try:
        from pathlib import Path
        store_override = getattr(delivery, "store", None) if delivery is not None else None
        if store_override:
            store_dir = Path(store_override).expanduser()
            # Allow either a directory or an explicit file path. When a file is
            # given, place sibling DBs next to it so all components share a dir.
            if store_dir.suffix:
                store_dir = store_dir.parent
            store_dir.mkdir(parents=True, exist_ok=True)
        else:
            store_dir = resolve_durable_store_dir(platform)

        from ._ingress import InboundJournal
        from ._dlq import InboundDLQ

        dlq = InboundDLQ(path=str(store_dir / "inbound_dlq.sqlite"))
        ingress_journal = InboundJournal(
            path=str(store_dir / "ingress.sqlite"),
            dlq=dlq,
        )
        logger.info(
            "Durable delivery enabled for %s (store=%s)",
            platform or "bot",
            store_dir,
        )
        return ingress_journal, dlq
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning(
            "Durable delivery requested but could not be initialised; "
            "falling back to in-memory delivery: %s",
            exc,
        )
        return None, None


def _derive_bot_key(config: Any, platform: str = "") -> str:
    """Derive a stable per-bot key for isolating entries in a shared platform store.

    Bots with a token hash the token (preserving existing journal/stop keys).
    Tokenless bots fall back to any stable non-default identity on ``config``.
    Returns ``""`` for an unscoped single tokenless bot so legacy single-bot stores
    remain backward compatible.
    """
    if token := str(getattr(config, "token", "") or ""):
        return hashlib.sha256(token.encode()).hexdigest()[:12]
    metadata = getattr(config, "metadata", None)
    meta = metadata if isinstance(metadata, dict) else {}
    platform_l = (platform or "").strip().lower()
    for field in ("account", "channel_name", "name", "bot_name"):
        raw = getattr(config, field, None) or meta.get(field)
        val = str(raw or "").strip()
        if val and val.lower() not in ("default", platform_l):
            tag = "account" if field in ("account", "channel_name") else field
            return hashlib.sha256(f"{tag}:{val}".encode()).hexdigest()[:12]
    for field in ("email_address", "phone_number", "creds_dir", "webhook_url"):
        raw = getattr(config, field, None) or meta.get(field)
        val = str(raw or "").strip()
        if val:
            return hashlib.sha256(f"{field}:{val}".encode()).hexdigest()[:12]
    raw_path = getattr(config, "webhook_path", None) or meta.get("webhook_path")
    path_val = str(raw_path or "").strip()
    if path_val and path_val != "/webhook":
        return hashlib.sha256(f"webhook_path:{path_val}".encode()).hexdigest()[:12]
    return ""


def build_session_manager(
    config, platform: str, *, run_control=None, relayed: bool = False, opened: bool = False,
    everyone: Optional[bool] = None,
) -> BotSessionManager:
    """Build a BotSessionManager with standard configuration from a BotConfig.
    
    This helper extracts the common session manager setup logic that's duplicated
    across all bot adapters, including:
    - Session store acquisition
    - Reset policy extraction
    - Backward-compatible max_history resolution
    - Durable inbound delivery (journal + DLQ) wired by default
    
    Args:
        config: BotConfig instance with session configuration
        platform: Platform identifier (e.g., "telegram", "slack")
        run_control: Optional run control for a custom bot (keyword-only)
        relayed: The channel's messages come through a relay (keyword-only)
        opened: The adapter's own arguments name who may write (keyword-only)
        everyone: Whether they admit everyone; ``None`` when *config* decides (keyword-only)
    
    Returns:
        Configured BotSessionManager instance
    """
    # Every adapter builds its session here, so each start route reports these once.
    from ._channel_access import (
        access_note, pairing_note, warn_if_only_listed_chats, warn_unmatched_ids,
    )

    if note := (not opened and pairing_note(config, platform, relayed)) or access_note(
            config, platform, relayed, everyone):
        logger.warning("%s: %s", platform, note)
    warn_if_only_listed_chats(config, platform)
    warn_unmatched_ids(config, platform)

    # Try to get the default session store. Sessions are durable by default;
    # a genuine store-init failure is recorded as a durability-degraded fact
    # (Issue #4339) — surfaced by ``gateway doctor`` / ``gateway status`` — not
    # just logged, so an operator is told their bot is now running non-durably.
    try:
        from praisonaiagents.session import get_default_session_store
    except ImportError:
        # Module not available, fallback to in-memory
        store = None
    else:
        try:
            store = get_default_session_store()
        except Exception as exc:
            # Raw exception (which may embed a filesystem path) stays in the log
            # only; the operator-facing reason is redacted so health() and
            # ``gateway status`` never echo backend paths (#4339).
            logger.warning(
                "Default session store unavailable; falling back to in-memory store: %s",
                exc,
            )
            record_durability_degraded(
                "session",
                reason="session store unavailable (running in-memory)",
            )
            store = None
        else:
            # Store came up (or was restored): clear any prior degraded fact so
            # a recovered gateway no longer reports non-durable sessions.
            clear_durability_degraded("session")
    
    session = getattr(config, "session", None)
    raw_session = (getattr(config, "metadata", None) or {}).get(
        _GATEWAY_CHANNEL_SESSION_METADATA_KEY
    )
    if session is None and raw_session is not None:
        from ._config_schema import SessionConfigSchema

        session = SessionConfigSchema.model_validate(raw_session)

    # Extract reset policy from config
    reset_policy = None
    if session and getattr(session, "reset", None):
        reset_policy = SessionResetPolicy.from_dict(session.reset.model_dump())

    # Extract optional history compaction config (disabled unless configured)
    compaction = None
    if session and getattr(session, "compaction", None):
        compaction = session.compaction

    # Extract group/channel session scope + attribution (Issue #2376).
    # Defaults preserve per_user isolation when unset.
    session_scope = "per_user"
    attribution = "[{sender}] "
    # Temporal grounding (Issue #2834): off by default for prompt-cache stability.
    timestamps = False
    timestamp_template = "[%a %Y-%m-%d %H:%M %Z] "
    if session:
        session_scope = getattr(session, "session_scope", None) or session_scope
        _attr = getattr(session, "attribution", None)
        if _attr is not None:
            attribution = _attr
        timestamps = bool(getattr(session, "timestamps", False))
        _tmpl = getattr(session, "timestamp_template", None)
        if _tmpl:
            timestamp_template = _tmpl
    
    # Support backward compatibility with max_history at channel level
    max_history = 100
    if getattr(config, "max_history", None) is not None:
        max_history = config.max_history
    elif session and getattr(session, "max_history", None) is not None:
        max_history = session.max_history
    
    # Durable inbound delivery (on by default for gateway/bot runs): wire a
    # deduplicating inbound journal and an inbound DLQ against one canonical
    # per-agent SQLite store so a crash mid-turn or a platform webhook
    # redelivery never silently loses or double-processes a message.
    ingress_journal, dlq = _build_durable_components(config, platform)

    manager = BotSessionManager(
        max_history=max_history,
        store=store,
        platform=platform,
        reset_policy=reset_policy,
        run_control=run_control,
        compaction=compaction,
        ingress_journal=ingress_journal,
        dlq=dlq,
        session_scope=session_scope,
        attribution=attribution,
        timestamps=timestamps,
        timestamp_template=timestamp_template,
    )
    if bot_key := _derive_bot_key(config, platform):
        manager._bot_key = bot_key
    busy_mode = getattr(config, "busy_mode", "queue")
    if busy_mode == "interrupt":
        manager._busy_mode = busy_mode
    elif busy_mode != "queue" and run_control is None:
        logger.warning(
            "%s: busy_mode %r has no effect here, a new message waits for the running turn (queue)",
            platform, busy_mode,
        )
    return manager


class _ChainedToolFilter:
    """Apply two ``filter_tools`` policies in turn, so a tool must pass both."""

    def __init__(self, frozen: Any, live: Any) -> None:
        self.frozen, self.live = frozen, live

    def filter_tools(self, tools: Optional[List[Any]]) -> List[Any]:
        return self.live.filter_tools(self.frozen.filter_tools(tools))


def _stricter_tool_policy(frozen: Optional[Any], live: Optional[Any]) -> Optional[Any]:
    """Combine two tool policies so a tool must pass both (``None`` = no limit)."""
    if frozen is None or live is None:
        return live if frozen is None else frozen
    from praisonaiagents.gateway.protocols import ToolPolicy

    if type(live) is not ToolPolicy or type(frozen) is not ToolPolicy:
        return _ChainedToolFilter(frozen, live)  # custom filter logic: apply both
    allow = (
        live.allow_tools if frozen.allow_tools is None
        else frozen.allow_tools if live.allow_tools is None
        else set(frozen.allow_tools) & set(live.allow_tools)
    )
    return ToolPolicy(
        allow_tools=allow,
        deny_tools=set(frozen.deny_tools) | set(live.deny_tools),
        deny_substrings=list(dict.fromkeys([*frozen.deny_substrings, *live.deny_substrings])),
    )
