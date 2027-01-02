"""
Memory, caching, and session persistence mixin for the Agent class.

Contains all methods for chat history management, caching, session
persistence, auto-memory, and auto-learning. Extracted from agent.py
for maintainability.
"""

import asyncio
import os
import inspect
import itertools
from praisonaiagents._logging import get_logger
import threading
import contextvars
from typing import Any, Awaitable, Callable, Optional, Dict

# Per-turn ownership of appended chat-history messages. Each chat()/achat() turn
# runs in its own thread (sync) or task (async); both get an isolated copy of
# this context var. The append helpers record every message THIS turn appends
# into its own list, so a failing turn's rollback removes only its own messages
# and never a concurrent turn's - even though all turns share one chat_history.
_active_turn_owned: "contextvars.ContextVar[Optional[list]]" = contextvars.ContextVar(
    "praisonai_active_turn_owned", default=None
)

# Active managed team/workflow step handle set by _RunHistoryTracker.step().
# Recorded alongside _active_turn_owned so every message appended by a real
# Agent.chat()/achat() turn (including "user" prompts and delegated agents) is
# attributed to the managed step under tracker._lock.
_ACTIVE_RUN_STEP: "contextvars.ContextVar[Optional[Any]]" = contextvars.ContextVar(
    "praisonai_active_run_step", default=None
)


def _record_active_run_step_messages(agent: Any, messages: Any) -> None:
    """Record messages appended to ``agent`` into the active managed run step, if any."""
    step = _ACTIVE_RUN_STEP.get()
    if step is not None:
        step.record(id(agent), messages)


def _record_active_run_step_replacement(agent: Any, old_ids: Any, new_messages: Any) -> None:
    """Attribute messages synthesized by a history replacement (e.g. compaction) to the active run step."""
    step = _ACTIVE_RUN_STEP.get()
    if step is not None:
        step.record_replacement(id(agent), old_ids, new_messages)

# Registry of the ownership lists of every currently in-flight chat()/achat()
# turn, keyed by id() of the list. A turn registers its list in
# _begin_turn_tracking and removes it in _end_turn_tracking. ephemeral() reads
# this at exit so a message a *concurrent live turn* appended is preserved even
# when that append did not flow through the ephemeral tracker (e.g. the turn
# ran on another thread that never entered this block's context). Guarded by
# _live_turns_lock because turns on different threads mutate it concurrently.
_live_turn_owners: "Dict[int, list]" = {}

# Agents currently inside an ``ephemeral()`` block in this context. Persistence
# is skipped for them so ephemeral turns never reach the DB / session store.
# Each entry is ``(agent, block)``; ``block`` is a list that holds one item while
# the block is open, so that work it started can tell later that it has ended.
_ephemeral_agents: "contextvars.ContextVar[tuple]" = contextvars.ContextVar(
    "praisonai_ephemeral_agents", default=()
)
_live_turns_lock = threading.Lock()
_auto_memory_init_lock = threading.Lock()


def _memory_write_metadata(config, metadata):
    """Fill missing identity fields for the same scope used by memory recall."""
    from ..memory.scope import get_memory_user_id

    user_id = get_memory_user_id(config)
    session_id = getattr(config, "session_id", None)
    if not user_id and not session_id:
        return metadata

    scoped = dict(metadata or {})
    if user_id:
        scoped.setdefault("user_id", user_id)
    if session_id:
        scoped.setdefault("session_id", session_id)
    return scoped


def _register_live_turn(owned: list) -> None:
    with _live_turns_lock:
        _live_turn_owners[id(owned)] = owned


def _unregister_live_turn(owned: Optional[list]) -> None:
    if owned is None:
        return
    with _live_turns_lock:
        _live_turn_owners.pop(id(owned), None)


def _live_turn_message_ids() -> set:
    """ids of every message any currently in-flight turn has appended so far."""
    with _live_turns_lock:
        owners = list(_live_turn_owners.values())
    ids = set()
    for owned in owners:
        ids.update(id(m) for m in owned)
    return ids


def _exchange_spans(history: list) -> list:
    """Split history into ``(start, end)`` units that must stay together.

    An assistant turn carrying ``tool_calls`` and the ``role="tool"`` results
    that follow it form one unit; every other message is its own unit. History
    mutators cut/delete on unit boundaries so they never leave an orphaned tool
    result or a dangling ``tool_calls`` turn, which providers reject (#6217).
    """
    spans = []
    i, n = 0, len(history)
    while i < n:
        j = i + 1
        msg = history[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            while j < n and history[j].get("role") == "tool":
                j += 1
        spans.append((i, j))
        i = j
    return spans


def _complete_exchanges(history: list) -> list:
    """Leave out tool exchanges that a store did not keep whole.

    A store that refuses a tool result, or drops the call ids, would otherwise
    hand back messages that providers reject on every later turn.
    """
    kept = []
    for start, end in _exchange_spans(history):
        first = history[start]
        if first.get("role") == "tool":
            if kept and kept[-1].get("role") == "assistant" and not (
                    kept[-1].get("content") or kept[-1].get("tool_calls")):
                kept.pop()  # its call, stored without the call fields
            continue
        calls = {call.get("id") for call in first.get("tool_calls") or ()}
        if calls <= {msg.get("tool_call_id") for msg in history[start + 1:end]}:
            kept.extend(history[start:end])
    return kept

# Shared lazy display helpers (cached, thread-safe; avoid circular imports)
from ._lazy_display import _get_console, _get_live, _get_display_functions
from .message_steering import without_events

from ..llm._helpers import _put_deferred_result

logger = get_logger(__name__)



import contextlib
from typing import Optional, Dict, Generator, TYPE_CHECKING
from collections import OrderedDict

if TYPE_CHECKING:
    pass


def _uses_built_in(store, *names) -> bool:
    """True if the store has the SDK's own version of these methods, not an override.

    ``functools.wraps`` copies ``__module__`` to an override, but not ``__globals__``.
    """
    return all(
        getattr(getattr(store, name), "__globals__", {}).get("__name__", "").startswith("praisonaiagents.session.")
        for name in names
    )


class MemoryMixin:
    """Mixin providing memory methods for the Agent class."""

    @property
    def _current_run_id(self) -> Optional[str]:
        state = self._get_db_run_state()
        return state["run_id"] if state is not None else None

    def _get_db_run_state(self) -> Optional[dict]:
        run_context = getattr(self, "_db_run_context", None)
        return run_context.get() if run_context is not None else None

    def _restore_db_run_state(self, state: Optional[dict]) -> None:
        run_context = getattr(self, "_db_run_context", None)
        if run_context is not None:
            run_context.set(state)

    def _mark_db_run_error(self) -> None:
        state = self._get_db_run_state()
        if state is not None:
            state["status"] = "error"

    @_current_run_id.setter
    def _current_run_id(self, value: Optional[str]) -> None:
        run_context = getattr(self, "_db_run_context", None)
        if run_context is None:
            if value is None:
                return
            # Each agent has its own context; concurrent tasks and threads must
            # not finalize one another's runs. Allocate only for configured DBs.
            run_context = self.__dict__.setdefault(
                "_db_run_context", contextvars.ContextVar("praisonai_db_run", default=None)
            )
        run_context.set({"run_id": value, "status": None} if value is not None else None)

    def _cache_put(self, cache_dict, key, value):
        """Thread-safe LRU cache put operation.
        
        Args:
            cache_dict: The cache dictionary (OrderedDict)
            key: Cache key 
            value: Value to cache
        """
        with self._cache_lock:
            # Move to end if already exists (LRU update)
            if key in cache_dict:
                del cache_dict[key]
            
            # Add new entry
            cache_dict[key] = value
            
            # Evict oldest if over limit
            while len(cache_dict) > self._max_cache_size:
                cache_dict.popitem(last=False)  # Remove oldest (FIFO)

    def _add_to_chat_history(self, role, content):
        """Thread-safe method to add messages to chat history.
        
        Args:
            role: Message role ("user", "assistant", "system")
            content: Message content
        """
        with self._history_lock:
            msg = {"role": role, "content": content}
            self.chat_history.append(msg)
            owned = _active_turn_owned.get()
            if owned is not None:
                owned.append(msg)
            _record_active_run_step_messages(self, (msg,))

    def _add_to_chat_history_if_not_duplicate(self, role, content, prompt=None, *, staging=False) -> Optional[dict]:
        """Thread-safe method to add messages to chat history only if not duplicate.
        
        Atomically checks for duplicate and adds message under the same lock to prevent TOCTOU races.
        
        Args:
            role: Message role ("user", "assistant", "system") 
            content: Message content
            prompt: What the model gets for this message, if that is more than the text.
                Its images are kept with the message, for the next requests.
            
        Returns:
            The message that was added, or None if it is a duplicate of the last one
        """
        with self._history_lock:
            # Check for duplicate within the same critical section
            if (self.chat_history and 
                self.chat_history[-1].get("role") == role and 
                self.chat_history[-1].get("content") == content):
                # Another turn's staged prompt can still disappear on rollback.
                if not staging or id(self.chat_history[-1]) not in _live_turn_message_ids():
                    return None
            
            # Not a duplicate, add the message
            msg = {"role": role, "content": content}
            if isinstance(prompt, list):
                from .attachments import forget_old_images, remember_images, resolve_attachment_model_name
                msg = remember_images(msg, prompt, resolve_attachment_model_name(self))
                if type(msg) is not dict:
                    # Before this turn, which may fail: finished turns decide what is too old.
                    live = _live_turn_message_ids()
                    forget_old_images([m for m in self.chat_history if id(m) not in live])
            self.chat_history.append(msg)
            owned = _active_turn_owned.get()
            if owned is not None:
                owned.append(msg)
            _record_active_run_step_messages(self, (msg,))
            return msg

    def _remove_unanswered_prompt(self, prompt):
        """Remove a stream's own user message (None: it added none)."""
        self._remove_from_chat_history((prompt,))

    def _retain_history(self, kept):
        """Under _history_lock, keep a subsequence and its saved prefix."""
        if hasattr(self, "_auto_save_last_index"):
            saved = {id(m) for m in self.chat_history[:self._auto_save_last_index]}
            self._auto_save_last_index = sum(id(m) in saved for m in kept)
        self.chat_history[:] = kept

    def _remove_from_chat_history(self, messages):
        """Remove the entries a stream added, by identity.

        Everything else stays: another turn, or a deferred tool result, may have
        added messages since, even one with the same text.
        """
        with self._history_lock:
            own = {id(message) for message in messages}
            self.chat_history[:] = [m for m in self.chat_history if id(m) not in own]

    def _truncate_chat_history(self, length):
        """Thread-safe method to truncate chat history to specified length.
        
        Args:
            length: Target length for chat history
        """
        with self._history_lock:
            # Never cut inside a tool exchange: back off to its start (#6217).
            for start, end in _exchange_spans(self.chat_history):
                if start < length < end:
                    length = start
                    break
            self._retain_history(self.chat_history[:length])

    def _begin_turn_tracking(self):
        """Start recording the messages appended by the current turn.

        Returns a token to reset the context var when the turn ends. Each turn
        runs in its own thread (sync ``chat``) or task (async ``achat``), so the
        context var copy is isolated per turn. Safe to call unconditionally; when
        a turn opts in, its rollback removes only its own messages by identity.

        The list is also registered in the process-wide live-turn registry so a
        concurrent ``ephemeral()`` block on another thread can preserve messages
        this in-flight turn appends (see ``_live_turn_message_ids``).
        """
        owned: list = []
        _register_live_turn(owned)
        return _active_turn_owned.set(owned)

    def _end_turn_tracking(self, token):
        """Stop recording and return the messages owned by the completed turn."""
        owned = _active_turn_owned.get()
        _unregister_live_turn(owned)
        try:
            _active_turn_owned.reset(token)
        except (ValueError, LookupError):
            _active_turn_owned.set(None)
        return owned

    def _clear_turn_tracking(self):
        """Drop any per-turn ownership list from a prior turn on this context.

        Used at the start of an async turn (whose control flow has no single
        wrapping ``finally``) so a stale list from a completed turn on the same
        task cannot accumulate messages from unrelated turns. Also unregisters
        that stale list from the live-turn registry so it cannot linger there.
        """
        _unregister_live_turn(_active_turn_owned.get())
        _active_turn_owned.set(None)

    def _rollback_chat_history_to(self, rollback_length):
        """Thread-safe rollback that never clobbers a concurrent turn's messages.

        A turn snapshots ``len(self.chat_history)`` before a multi-second LLM
        call, then rolls back to that length on failure.

        Ownership-safe path (default for ``chat``/``achat`` turns): when the turn
        opted into per-turn tracking via ``_begin_turn_tracking()``, remove ONLY
        the messages this turn actually appended, identified by object identity.
        A concurrent turn that interleaved its own messages after this snapshot
        keeps every one of them - the old positional ``del chat_history[n:]``
        would have erased them and corrupted the transcript.

        Positional fallback (untracked callers): remove the tail from
        ``rollback_length`` onward, and only if the history actually grew that
        far. Backward compatible for any path that does not track ownership.

        Args:
            rollback_length: History length to roll back to (this turn's snapshot).
        """
        owned = _active_turn_owned.get()
        with self._history_lock:
            if owned is not None:
                owned_ids = {id(m) for m in owned}
                self.chat_history[:] = [
                    m for m in self.chat_history if id(m) not in owned_ids
                ]
                owned.clear()
                return

            # Untracked turn (or nothing appended): safe positional rollback.
            if len(self.chat_history) > rollback_length:
                del self.chat_history[rollback_length:]

    def _cache_get(self, cache_dict, key):
        """Thread-safe LRU cache get operation.
        
        Args:
            cache_dict: The cache dictionary (OrderedDict)
            key: Cache key
        
        Returns:
            Value if found, None otherwise
        """
        with self._cache_lock:
            if key not in cache_dict:
                return None
            
            # Move to end (mark as recently used)
            value = cache_dict[key]
            del cache_dict[key]
            cache_dict[key] = value
            return value

    def clear_history(self):
        """Clear all chat history.
        
        Also resets _auto_save_last_index to prevent silent message loss
        when auto_save is enabled.
        """
        # Hold the same lock every other history mutator takes so a concurrent
        # _add_to_chat_history append can't land on the list object we discard.
        with self._history_lock:
            self.chat_history = []
            # Reset auto-save index to prevent stale index causing message loss
            self._auto_save_last_index = 0
            self._auto_save_tail = {}
            # A new conversation starts a fresh tool-loop window: identical tool
            # calls in earlier, independent conversations are not a loop.
            if getattr(self, "_loop_detector_history", None):
                self._loop_detector_history.clear()
            # Drop cached compactors so the next conversation cannot inherit
            # previous iterative summaries or in-flight precomputes.
            reset_compactors = getattr(self, "_reset_cached_compactors", None)
            if reset_compactors is not None:
                reset_compactors()

    def prune_history(self, keep_last: int = 5) -> int:
        """
        Prune chat history to keep only the last N messages.
        
        Useful for cleaning up large history after image analysis sessions
        to prevent context window saturation.
        
        Args:
            keep_last: Number of recent messages to keep
            
        Returns:
            Number of messages deleted
        """
        with self._history_lock:
            if len(self.chat_history) <= keep_last:
                return 0
            
            cut = len(self.chat_history) - keep_last
            # Never start the kept tail inside a tool exchange (#6217).
            for start, end in _exchange_spans(self.chat_history):
                if start < cut < end:
                    cut = end
                    break
            self._retain_history(self.chat_history[cut:])
            return cut

    def delete_history(self, index: int) -> bool:
        """
        Delete a specific message from chat history by index.
        
        Supports negative indexing (-1 for last message, etc.).
        
        Args:
            index: Message index (0-based, supports negative indexing)
            
        Returns:
            True if deleted, False if index out of range
        """
        with self._history_lock:
            n = len(self.chat_history)
            if not -n <= index < n:
                return False
            index %= n
            # Deleting part of a tool exchange removes the whole exchange so no
            # orphaned tool result / dangling tool_calls is left (#6217).
            for start, end in _exchange_spans(self.chat_history):
                if start <= index < end:
                    break
            self._retain_history(self.chat_history[:start] + self.chat_history[end:])
            return True

    def delete_history_matching(self, pattern: str) -> int:
        """
        Delete all messages matching a pattern.
        
        Useful for removing all image-related messages after processing.
        
        Args:
            pattern: Substring to match in message content
            
        Returns:
            Number of messages deleted
        """
        with self._history_lock:
            original_len = len(self.chat_history)
            needle = pattern.lower()
            history = self.chat_history
            kept = []
            # Match per exchange so a hit inside a tool exchange drops the whole
            # exchange; content may be None on tool-calling turns (#6217).
            for start, end in _exchange_spans(history):
                unit = history[start:end]
                if not any(
                    needle in str(m.get("content") or "").lower() for m in unit
                ):
                    kept.extend(unit)
            self._retain_history(kept)
            return original_len - len(kept)

    def get_history_size(self) -> int:
        """Get the current number of messages in chat history."""
        return len(self.chat_history)

    @contextlib.contextmanager
    def ephemeral(self) -> Generator[None, None, None]:
        """
        Context manager for ephemeral conversations.
        
        Messages within this block are NOT permanently stored in chat_history.
        History is restored to pre-block state after exiting.
        
        Example:
            with agent.ephemeral():
                response = agent.chat("[IMAGE] Analyze this")
                # After block, history is restored - image NOT persisted
        """
        # Restore by identity, not by a blind ``chat_history = saved_history``.
        # A message a concurrent chat()/achat() turn on the same shared Agent
        # commits during the block must survive; only the ephemeral additions go.
        #
        # A message is KEPT on exit when it is either:
        #   * present in the pre-block snapshot (it predates the block), or
        #   * owned by a chat()/achat() turn that is still in flight (a live
        #     concurrent turn appended it - preserving it is the fix for the
        #     history-loss race).
        # Everything else that appeared during the block is an ephemeral addition
        # and is removed. This also drops direct ``chat_history.append`` writes
        # made inside the block, which carry no turn ownership. Nested blocks
        # compose: the inner block removes its own additions first, and the outer
        # block's snapshot still holds everything that predates it.
        with self._history_lock:
            snapshot_ids = {id(m) for m in self.chat_history}
            pictures = [(m, m.images) for m in self.chat_history if getattr(m, "images", None)]

        block = [True]
        eph_token = _ephemeral_agents.set(_ephemeral_agents.get() + ((self, block),))
        try:
            yield
        finally:
            _ephemeral_agents.reset(eph_token)
            live_ids = _live_turn_message_ids()
            keep_ids = snapshot_ids | live_ids
            with self._history_lock:
                block.clear()  # a deferred result that comes later is dropped
                self.chat_history[:] = [
                    m for m in self.chat_history if id(m) in keep_ids
                ]
                for message, images in pictures:  # newer ones in the block may have replaced them
                    message.images = images

    def _is_ephemeral(self) -> bool:
        """True while this agent is inside an ``ephemeral()`` block."""
        return any(agent is self for agent, _ in _ephemeral_agents.get())

    def _deferred_result_sink(self):
        """Where this turn's deferred tool results go: the history, but not once its ``ephemeral()`` block has ended."""
        blocks = [block for agent, block in _ephemeral_agents.get() if agent is self]
        if not blocks:
            return self._append_deferred_tool_message

        def append(message, note, call=None):
            with self._history_lock:
                if not all(blocks):
                    return
                if call is None:
                    # Not through _append_deferred_tool_message: it also writes the session file.
                    _put_deferred_result(self.chat_history, message, note)
                else:  # owned by no turn, so the end of the block removes it
                    self.chat_history.extend((call, message))

        return append

    def _memory_writes_disabled(self) -> bool:
        """True for eval copies and inside ``ephemeral()``: recall works, writes do not."""
        return bool(getattr(self, "_memory_read_only", False)) or self._is_ephemeral()

    def _call_db(self, name, *args, **kwargs):
        """Call a method of the db adapter from sync code; an ``async def`` one runs to its end."""
        result = getattr(self._db, name)(*args, **kwargs)
        if inspect.iscoroutine(result):
            from ..utils.async_bridge import run_on_adapter_loop
            result = run_on_adapter_loop(result)
        return result

    def _init_db_session(self):
        """Initialize DB session if db adapter is provided (lazy, first chat only)."""
        if self._db is None or self._db_initialized:
            return

        with self._get_db_session_init_lock().sync():
            if self._db_initialized:
                return
            self._ensure_db_session_id()
            try:
                history = self._call_db(
                    "on_agent_start",
                    agent_name=self.name,
                    session_id=self._session_id,
                    user_id=self.user_id,
                    metadata={"role": self.role, "goal": self.goal}
                )
                self._restore_db_history(history)
            except Exception as e:
                logger.warning(f"Failed to initialize DB session: {e}")
            self._db_initialized = True
            self._current_run_id = None

    def _get_db_session_init_lock(self):
        from .async_safety import DualLock

        return self.__dict__.setdefault("_db_session_init_lock", DualLock())

    def _ensure_db_session_id(self) -> None:
        """Share session allocation between sync and async adapter callbacks."""
        # Generate session_id if not provided: default to per-hour ID (YYYYMMDDHH-agentname)
        # Protected by history lock to prevent race condition between concurrent chat() calls
        if self._session_id is None:
            if hasattr(self._history_lock, 'is_async_context') and self._history_lock.is_async_context():
                # Cannot use asyncio.Lock in sync context - use thread lock as fallback
                import hashlib
                import uuid
                from datetime import datetime, timezone
                with self._history_lock._lock._thread_lock:
                    if self._session_id is None:  # Double-check after acquiring lock
                        hour_str = datetime.now(timezone.utc).strftime("%Y%m%d%H")
                        agent_hash = hashlib.sha256((self.name or "agent").encode()).hexdigest()[:6]
                        # per-instance suffix so same-named agents can never collide
                        self._session_id = f"{hour_str}-{agent_hash}-{uuid.uuid4().hex[:8]}"
            else:
                # Use sync lock directly
                import hashlib
                import uuid
                from datetime import datetime, timezone
                with self._history_lock.lock():
                    if self._session_id is None:  # Double-check after acquiring lock
                        hour_str = datetime.now(timezone.utc).strftime("%Y%m%d%H")
                        agent_hash = hashlib.sha256((self.name or "agent").encode()).hexdigest()[:6]
                        # per-instance suffix so same-named agents can never collide
                        self._session_id = f"{hour_str}-{agent_hash}-{uuid.uuid4().hex[:8]}"

    def _restore_db_history(self, history) -> None:
        # Restore chat history from previous session. Rebuild the full LLM
        # message shape so a resumed tool-using session hands the model the
        # same transcript it saw before — assistant turns keep their
        # ``tool_calls`` and tool-result turns keep their ``tool_call_id``
        # (Issue #3089 parity for the DB path). Plain turns stay minimal.
        if history:
            for msg in history:
                entry = {"role": msg.role, "content": msg.content}
                tool_calls = getattr(msg, "tool_calls", None)
                if tool_calls:
                    # ``DbMessage.tool_calls`` may arrive as provider-shaped
                    # dicts (OpenAI format, the way _persist_message stores
                    # them) or as ``DbToolCall`` dataclasses from an adapter
                    # that follows the declared field type. Normalise to the
                    # provider shape so the next model request always gets a
                    # valid, serialisable tool-call list (Issue #5075).
                    entry["tool_calls"] = self._normalize_restored_tool_calls(tool_calls)
                if getattr(msg, "tool_call_id", None):
                    entry["tool_call_id"] = msg.tool_call_id
                self.chat_history.append(entry)
            logger.info(f"Resumed session {self._session_id} with {len(history)} messages")

    def _async_db_hook(self, name: str) -> Optional[Callable[..., Awaitable[Any]]]:
        """Use adapter-provided async hooks without changing sync-only adapters."""
        for method in (f"a{name}", name):
            callback = getattr(self._db, method, None)
            if inspect.iscoroutinefunction(callback):
                return callback
        return None

    async def _ainit_db_session(self) -> None:
        """Await session reads when the adapter supplies an async callback."""
        if self._db is None or self._db_initialized:
            return
        callback = self._async_db_hook("on_agent_start")
        if callback is None:
            self._init_db_session()
            return
        async with self._get_db_session_init_lock().async_lock():
            if self._db_initialized:
                return
            self._ensure_db_session_id()
            try:
                history = await callback(
                    agent_name=self.name, session_id=self._session_id,
                    user_id=self.user_id, metadata={"role": self.role, "goal": self.goal},
                )
                self._restore_db_history(history)
            except Exception as exc:
                logger.warning(f"Failed to initialize DB session: {exc}")
                return
            self._db_initialized = True

    @staticmethod
    def _normalize_restored_tool_calls(tool_calls):
        """Coerce restored tool calls to provider-shaped (OpenAI) dicts.

        Persisted tool calls can come back either already provider-shaped
        (dicts with ``id``/``type``/``function``) or as ``DbToolCall``
        dataclasses (``tool_name``/``args``/``call_id``) when an adapter follows
        the declared ``DbMessage.tool_calls`` field type. Dicts pass through
        unchanged; dataclasses are converted so the resumed transcript is always
        a valid, serialisable tool-call list (Issue #5075).
        """
        normalized = []
        for tc in tool_calls:
            if isinstance(tc, dict):
                normalized.append(tc)
                continue
            tool_name = getattr(tc, "tool_name", None)
            if tool_name is not None:
                import json as _json
                args = getattr(tc, "args", None)
                arguments = args if isinstance(args, str) else _json.dumps(args or {})
                normalized.append({
                    "id": getattr(tc, "call_id", None),
                    "type": "function",
                    "function": {"name": tool_name, "arguments": arguments},
                })
            else:
                # Unknown shape — pass through so we never lose data.
                normalized.append(tc)
        return normalized

    def _init_session_store(self):
        """
        Initialize session store for JSON-based persistence (lazy, first chat only).
        
        This is used when session_id is provided but no DB adapter.
        Enables automatic session persistence with zero configuration.
        """
        if self._session_store_initialized:
            return
        # Serialize first-turn restore: concurrent achat() calls run this in
        # separate threads and could otherwise both prepend the saved history.
        # Shares the (re-entrant) DB-session init lock; the two paths are exclusive.
        with self._get_db_session_init_lock().sync():
            self._init_session_store_locked()

    def _init_session_store_locked(self):
        if self._session_store_initialized:
            return

        # Only initialize if session_id is provided and no DB adapter
        if self._session_id is None or self._db is not None:
            self._session_store_initialized = True
            return
        
        try:
            if self._session_store is None:
                from ..session import get_default_session_store
                self._session_store = get_default_session_store()
            
            # Set agent info first: this locked read-modify-write returns False
            # when the session cannot be read, and on success caches it, so the
            # history read below cannot mistake a transient I/O error for [].
            # Optional: custom stores may not implement it (not in the protocol).
            set_info = getattr(self._session_store, "set_agent_info", None)
            info_saved = set_info(
                self._session_id,
                agent_name=self.name,
                user_id=self.user_id,
            ) if callable(set_info) else None

            # Restore chat history from previous session. Prefer the compacted
            # working history (summary + retained tail) when a compaction
            # checkpoint exists so resume is cheap and won't overflow context
            # (Issue #2741). Falls back to raw chat history for backward compat.
            # Honour history_limit at restore: with memory="history" this is the
            # only place the persisting session's past turns enter the request.
            # (kwarg only when set: custom stores may not accept max_messages).
            limit = self._history_limit if getattr(self, "_history_enabled", False) else None
            kw = {"max_messages": limit} if limit else {}
            history = self._read_session_view(self._session_id, **kw)
            if not history and info_saved is False:
                raise OSError("session could not be read")
            if history:
                # Only restore if chat_history is empty (avoid duplicates), or on
                # a retry, ahead of the turns run while the store was unreadable.
                if not self.chat_history or getattr(self, "_session_resume_pending", False):
                    key = lambda m: (m.get("role"), m.get("content"))
                    n = len(self.chat_history)
                    if n and list(map(key, history[-n:])) == list(map(key, self.chat_history)):
                        history = history[:-n]  # those turns were already stored
                    history = _complete_exchanges(history)
                    # The store returns LLM-shaped dicts (to_llm_message), so
                    # keep tool_calls / tool_call_id intact (#6217).
                    # Restored turns that already live in the auto-save session:
                    # move the cursor past them so they are not re-appended.
                    auto_save, saved = getattr(self, "auto_save", None), 0
                    if auto_save == self._session_id:
                        saved = len(history)
                    elif auto_save:  # a copy, which may lack turns made while it was off
                        turns = list(map(key, history))
                        copy = list(map(key, self._session_store.get_chat_history(auto_save) or []))

                        def matching(end):
                            """How many turns up to ``end`` are the last ones of the copy."""
                            pairs = zip(reversed(turns[:end]), reversed(copy))
                            return sum(1 for _ in itertools.takewhile(lambda pair: pair[0] == pair[1], pairs))
                        saved = max(range(len(turns), -1, -1), key=matching)
                        if matching(saved) < max(1, min(2, len(copy), saved)):
                            saved = 0
                    self.chat_history[:0] = [dict(msg) for msg in history]
                    self._auto_save_last_index = getattr(self, "_auto_save_last_index", 0) + saved
                    logger.info(f"Restored session {self._session_id} with {len(history)} messages from JSON store")
            self._session_resume_pending = False
        except OSError as e:
            # Transient storage error: keep the store and leave initialization
            # retryable so the next turn resumes once storage recovers.
            logger.warning(f"Session {self._session_id} history unavailable, retrying next turn: {e}")
            self._session_resume_pending = True
            return
        except Exception as e:
            logger.warning(f"Failed to initialize session store: {e}")
            self._session_store = None
        
        self._session_store_initialized = True

    def _prepare_db_run(self, input_content: str) -> dict:
        import uuid

        self._current_run_id = f"run-{uuid.uuid4().hex[:12]}"
        return {
            "session_id": self._session_id,
            "run_id": self._current_run_id,
            "input_content": input_content,
            "metadata": {"agent_name": self.name},
        }

    def _start_run(self, input_content: str):
        """Start a new run (turn) for persistence tracking."""
        if self._db is None:
            return
        kwargs = self._prepare_db_run(input_content)
        try:
            if hasattr(self._db, "on_run_start"):
                self._call_db("on_run_start", **kwargs)
        except Exception as exc:
            logger.warning(f"Failed to start run: {exc}")

    async def _astart_run(self, input_content: str) -> None:
        callback = self._async_db_hook("on_run_start")
        if callback is None:
            self._start_run(input_content)
            return
        kwargs = self._prepare_db_run(input_content)
        try:
            await callback(**kwargs)
        except Exception as exc:
            logger.warning(f"Failed to start run: {exc}")

    def _db_run_end_kwargs(self, output_content, status, metrics) -> Optional[dict]:
        if self._db is None or self._current_run_id is None:
            return None
        state = self._get_db_run_state()
        if status == "completed" and state is not None and state.get("status") == "error":
            status = "error"
        return {
            "session_id": self._session_id,
            "run_id": self._current_run_id,
            "output_content": output_content,
            "status": status,
            "metrics": metrics or {},
            "metadata": {"agent_name": self.name},
        }

    def _end_run(self, output_content: str, status: str = "completed", metrics: dict = None):
        """End the current run (turn)."""
        kwargs = self._db_run_end_kwargs(output_content, status, metrics)
        if kwargs is None:
            return
        try:
            if hasattr(self._db, "on_run_end"):
                self._call_db("on_run_end", **kwargs)
        except Exception as exc:
            logger.warning(f"Failed to end run: {exc}")
        finally:
            self._current_run_id = None

    async def _aend_run(self, output_content: Optional[str], status: str = "completed", metrics: Optional[dict] = None) -> None:
        callback = self._async_db_hook("on_run_end")
        if callback is None:
            self._end_run(output_content, status, metrics)
            return
        kwargs = self._db_run_end_kwargs(output_content, status, metrics)
        if kwargs is None:
            return
        import asyncio

        async def save():
            try:
                await callback(**kwargs)
            except Exception as exc:
                logger.warning(f"Failed to end run: {exc}")

        pending = asyncio.create_task(save())
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError:
            # Finish the terminal write before propagating caller cancellation.
            while not pending.done():
                try:
                    await asyncio.shield(pending)
                except asyncio.CancelledError:
                    continue
            pending.result()
            raise
        finally:
            self._current_run_id = None

    def _persist_message(
        self,
        role: str,
        content: str,
        tool_calls=None,
        tool_call_id: Optional[str] = None,
    ):
        """Persist a message to the DB or session store; True if it was written.

        Args:
            role: Message role ("user", "assistant", "system", "tool").
            content: Message text.
            tool_calls: Optional structured tool calls on an assistant turn
                (Issue #3089). Persisted faithfully to the default JSON store
                so a resumed tool-using session reconstructs the same message
                list the model saw before.
            tool_call_id: Optional id linking a ``role="tool"`` result turn to
                the assistant tool call it answers (Issue #3089).
        """
        if self._is_ephemeral():
            return False  # ephemeral() turns are never permanently stored
        # Try DB adapter first
        if self._db is not None:
            try:
                if role == "user":
                    self._call_db("on_user_message", self._session_id, content)
                elif role == "assistant":
                    # Faithful transcript: carry any tool calls the assistant
                    # requested so a resumed DB session replays them, matching
                    # the JSON store fix (Issue #3089). Adapters that predate
                    # ``on_assistant_message`` fall back to the text-only
                    # ``on_agent_message`` so behaviour is unchanged for them.
                    if tool_calls and hasattr(self._db, "on_assistant_message"):
                        self._call_db(
                            "on_assistant_message", self._session_id, content, tool_calls=tool_calls
                        )
                    else:
                        self._call_db("on_agent_message", self._session_id, content)
                elif role == "tool":
                    # Persist the tool-result turn linked to its call id so the
                    # resumed message list interleaves results in order (#3089).
                    # Adapters without ``on_tool_message`` keep the prior
                    # behaviour of dropping the raw tool turn (text-only).
                    if hasattr(self._db, "on_tool_message"):
                        self._call_db(
                            "on_tool_message", self._session_id, content, tool_call_id=tool_call_id
                        )
            except Exception as e:
                logger.warning(f"Failed to persist message to DB: {e}")
                return False
            return True
        
        # Fall back to session store (JSON-based)
        return self._store_messages([{
            "role": role, "content": content,
            "tool_calls": tool_calls, "tool_call_id": tool_call_id,
        }])

    def _persist_messages(self, messages):
        """Persist one reply's messages in order, as one write where the store allows."""
        if self._db is None and not self._is_ephemeral():
            return self._store_messages(messages)
        for message in messages:
            if not self._persist_message(
                message["role"], message.get("content") or "",
                tool_calls=message.get("tool_calls"), tool_call_id=message.get("tool_call_id"),
            ) and "_staged_at" in message:
                return False

    def _store_messages(self, messages):
        """Add messages and the run stats to the session store; True if they were written."""
        store, session_id = self._session_store, self._session_id
        if store is None or session_id is None:
            return False
        # A custom store, or a subclass with its own add_message, sees every message.
        bulk = hasattr(type(store), "_append_messages") and _uses_built_in(
            store, "add_message", "add_user_message", "add_assistant_message", "update_session_metadata")
        saved = failed = 0  # saved: up to and including the last message written
        try:
            if bulk:
                if self._save_with_usage(
                    lambda usage: store._append_messages(session_id, messages, self._session_stats(), usage)
                ):
                    saved = len(messages)
                elif messages and "_staged_at" in messages[0]:
                    return False  # Already handled as a single failed exchange.
        except Exception as e:
            logger.warning(f"Failed to persist messages in one write: {e}")
        if not saved:
            # One message that cannot be written must not cost the others.
            for position, message in enumerate(messages, 1):
                try:
                    # Older stores return None on success.
                    if self._store_message(store, message) is not False:
                        saved = position
                        continue
                except Exception as e:
                    logger.warning(f"Failed to persist message to session store: {e}")
                if "_staged_at" in message:
                    return False  # Never write a reply without its prompt.
                failed += 1
            if saved:
                self._persist_session_stats()
        # Keep auto_save index in sync when per-turn persist shares session_id. It passes
        # a message that failed before a later one was written: retried, it would land after it.
        if saved and self.auto_save and self.auto_save == session_id:
            with self._history_lock:
                self._auto_save_last_index = getattr(self, "_auto_save_last_index", 0) + saved
        return not failed

    def _store_message(self, store, message):
        """Add one message; tool calls and results stay linked for resume (Issue #3089)."""
        role, content = message["role"], message.get("content") or ""
        if role == "tool":
            return self._add_message_with_tool_fields(role, content, tool_call_id=message.get("tool_call_id"))
        elif role == "user":
            # SessionStoreProtocol asks only for add_message.
            add = getattr(store, "add_user_message", None)
            return add(self._session_id, content) if add else store.add_message(self._session_id, role, content)
        elif role == "assistant" and message.get("tool_calls"):
            return self._add_message_with_tool_fields(role, content, tool_calls=message["tool_calls"])
        elif role == "assistant":
            add = getattr(store, "add_assistant_message", None)
            return add(self._session_id, content) if add else store.add_message(self._session_id, role, content)
        elif role == "system":
            return self._add_message_with_tool_fields(role, content)

    def _async_db_message_hook(self, role, tool_calls, tool_call_id):
        if role == "user":
            return self._async_db_hook("on_user_message"), {}
        if role == "tool":
            return self._async_db_hook("on_tool_message"), {"tool_call_id": tool_call_id}
        if role == "assistant":
            if tool_calls:
                callback = self._async_db_hook("on_assistant_message")
                if callback is not None or hasattr(self._db, "on_assistant_message"):
                    return callback, {"tool_calls": tool_calls}
            return self._async_db_hook("on_agent_message"), {}
        return None, {}

    async def _apersist_message(
        self,
        role: str,
        content: str,
        tool_calls=None,
        tool_call_id: Optional[str] = None,
    ):
        """Await native async writes and offload synchronous stores to a worker."""
        if self._is_ephemeral():
            return False
        if self._db is not None:
            try:
                callback, fields = self._async_db_message_hook(role, tool_calls, tool_call_id)
                if callback is not None:
                    await callback(self._session_id, content, **fields)
                    return True
            except Exception as exc:
                logger.warning(f"Failed to persist message to DB: {exc}")
                return False
        elif self._session_store is None or self._session_id is None:
            return False

        return await asyncio.to_thread(
            self._persist_message, role, content, tool_calls, tool_call_id
        )

    def _persist_assistant_delta(self, content: str, *, force: bool = False) -> None:
        """Persist the in-progress streamed assistant turn (Issue #5407).

        Streamed output is only persisted after a turn completes, so an
        interrupt mid-generation loses the whole partial turn. This flushes the
        latest partial text to the session store via
        ``upsert_partial_assistant_message`` so the store always reflects the
        current turn. Writes are debounced (time-based) so per-token streaming
        does not hammer the disk; ``force=True`` bypasses the debounce.

        Degrades to a no-op when the store does not support partial upserts
        (the terminal :meth:`_persist_message` write then preserves existing
        per-turn behaviour).
        """
        store = getattr(self, "_session_store", None)
        session_id = getattr(self, "_session_id", None)
        if store is None or session_id is None or self._is_ephemeral():
            return
        upsert = getattr(store, "upsert_partial_assistant_message", None)
        if upsert is None:
            return
        if not force:
            import time as _time
            now = _time.monotonic()
            last = getattr(self, "_partial_persist_last", 0.0)
            # ~5 writes/sec ceiling keeps disk I/O bounded for long turns.
            if now - last < 0.2:
                return
            self._partial_persist_last = now
        try:
            upsert(session_id, content)
        except Exception as e:
            logger.debug(f"Partial assistant persist skipped: {e}")

    def _finalize_assistant_turn(self, content: str) -> None:
        """Finalize the streamed assistant turn, promoting the partial record.

        Clears the partial flag on the trailing assistant message so resume
        sees a normal completed turn. When the store has no partial-upsert
        support this falls back to :meth:`_persist_message` so the assistant
        turn is still persisted once at the end (backward compatible).
        """
        store = getattr(self, "_session_store", None)
        session_id = getattr(self, "_session_id", None)
        self._partial_persist_last = 0.0
        if self._is_ephemeral():
            return  # ephemeral() turns are never permanently stored
        if store is not None and session_id is not None:
            upsert = getattr(store, "upsert_partial_assistant_message", None)
            if upsert is not None:
                try:
                    saved = upsert(session_id, content, finalize=True)
                    # The reply ends chat_history: move the auto_save index past it, or auto-save
                    # stores it again. A refused write is left for auto-save.
                    if content and saved is not False and self.auto_save and self.auto_save == session_id:
                        with self._history_lock:
                            # Late results of deferred tools are only in chat_history so far.
                            # A clear or a rollback since then took some out again.
                            present = {id(m) for m in self.chat_history}
                            late = [m for m in getattr(self, "_late_results", ()) if id(m) in present]
                            self._late_results = []
                            self._auto_save_last_index = len(self.chat_history) - len(late)
                        if late:
                            self._store_messages(late)
                    self._persist_session_stats()
                    return
                except Exception as e:
                    logger.debug(f"Finalize assistant turn skipped: {e}")
        # Fallback: no partial support — persist once terminally.
        if content:
            self._persist_message("assistant", content)

    def _discard_partial_assistant_turn(self) -> None:
        """Drop any in-progress partial assistant record for this session.

        Used when the authoritative assistant turn is persisted through another
        path (e.g. a streamed tool-call turn) so a stale partial does not linger
        in the store (Issue #5407). No-op for stores without partial support.
        """
        store = getattr(self, "_session_store", None)
        session_id = getattr(self, "_session_id", None)
        self._partial_persist_last = 0.0
        if store is None or session_id is None or self._is_ephemeral():
            return
        discard = getattr(store, "discard_partial_assistant_message", None)
        if discard is None:
            return
        try:
            discard(session_id)
        except Exception as e:
            logger.debug(f"Discard partial assistant turn skipped: {e}")

    def _add_message_with_tool_fields(self, role, content, session_id=None, **tool_fields):
        """Add a message carrying tool fields, tolerating stores without them.

        The default JSON store and the SQLite store accept ``tool_calls`` /
        ``tool_call_id``, but custom stores implementing the older
        ``SessionStoreProtocol`` (and the built-in ``HierarchicalSessionStore``)
        only accept ``(session_id, role, content, metadata)``. Passing the new
        keywords to those would raise ``TypeError`` and drop the turn entirely
        (Issue #3089). We feature-detect once via the call signature and fall
        back to a plain-text turn so no exchange is silently lost.
        """
        add_message = self._session_store.add_message
        if session_id is None:
            session_id = self._session_id
        if tool_fields and self._store_supports_tool_fields(add_message):
            return add_message(session_id, role, content, **tool_fields)
        # Legacy store: preserve the turn as plain text so resume still sees it.
        return add_message(session_id, role, content)

    def _store_supports_tool_fields(self, add_message) -> bool:
        """Return True if ``add_message`` accepts the tool keyword fields."""
        cached = getattr(self, "_session_store_tool_fields", None)
        if cached is not None:
            return cached
        supported = True
        try:
            params = inspect.signature(add_message).parameters
            has_var_kw = any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            supported = has_var_kw or (
                "tool_calls" in params and "tool_call_id" in params
            )
        except (TypeError, ValueError):
            # Builtins / C-callables without introspectable signatures: assume
            # the conservative legacy shape.
            supported = False
        self._session_store_tool_fields = supported
        return supported

    def _persist_session_stats(self):
        """Flush agent cost/token stats into session JSON metadata."""
        store = getattr(self, "_session_store", None)
        session_id = getattr(self, "_session_id", None)
        if store is None or session_id is None:
            return
        if not hasattr(store, "update_session_metadata"):
            return
        try:
            if hasattr(store, "add_session_usage") and _uses_built_in(
                store, "add_session_usage", "update_session_metadata"
            ):
                self._save_with_usage(
                    lambda usage: store.add_session_usage(session_id, **usage, **self._session_stats())
                )
                return
            # A custom store gets the totals of this agent, as before.
            summary = getattr(self, "cost_summary", {}) or {}
            store.update_session_metadata(
                session_id, **self._session_stats(), cost=summary.get("cost", 0),
                total_tokens=summary.get("tokens_in", 0) + summary.get("tokens_out", 0),
            )
        except Exception as e:
            logger.debug(f"Session stats persist skipped: {e}")

    def _save_with_usage(self, write) -> bool:
        """Call ``write(usage)`` with the tokens and cost that no session has yet.

        They are claimed first, so two threads cannot both add them, and given
        back when ``write`` does not return True. ``write`` lowers ``usage`` to
        what it saved.
        """
        totals = self._usage_totals
        with self._cost_lock:
            tokens, cost = totals["in"] + totals["out"], totals["cost"]
            saved_tokens, saved_cost = totals.get("saved", (0, 0.0))
            totals["saved"] = (tokens, cost)
        claimed = {"total_tokens": tokens - saved_tokens, "cost": cost - saved_cost}
        usage, written = dict(claimed), False
        try:
            written = bool(write(usage))
        finally:
            kept = usage if written else dict.fromkeys(claimed, 0)
            if kept != claimed:
                with self._cost_lock:
                    tokens, cost = totals["saved"]
                    totals["saved"] = (
                        tokens - claimed["total_tokens"] + kept["total_tokens"],
                        cost - claimed["cost"] + kept["cost"],
                    )
        return written

    def _session_stats(self) -> dict:
        llm = getattr(self, "llm", None)
        return {
            "model": str(llm) if llm is not None else None,
            "source": getattr(self, "_session_source", "chat"),
            "agent_id": getattr(self, "agent_id", None) or getattr(self, "_agent_id", None),
        }

    def _bind_channel_session(self, session_id: str) -> None:
        """Bind a fresh channel clone before it opens any conversation state."""
        if self._session_store_initialized or self._db_initialized or self.chat_history:
            raise RuntimeError("Cannot bind a channel session after the agent has started")
        self._session_id = session_id
        if self._history_enabled:
            self._history_session_id = session_id
        if self.auto_save:
            self.auto_save = session_id

    def session_id(self) -> Optional[str]:
        """Get the current session ID."""
        return self._session_id

    def _load_history_context(self):
        """Load history from past sessions into context.
        
        Note: This functionality is now handled via context= param with ManagerConfig.
        This method is kept for backward compatibility but is a no-op.
        Use context=ManagerConfig(history_sessions=N) to load past sessions.
        """
        pass

    def _process_auto_memory(self, user_message: str, assistant_response: str):
        """Process auto-memory extraction after agent response.
        
        Called after each agent response when auto_memory=True in MemoryConfig.
        Uses AutoMemory to extract and store memorable content (names, preferences,
        facts) from the conversation. No-op when auto_memory is disabled.
        
        Args:
            user_message: The user's input message
            assistant_response: The agent's response
        """
        if not self._auto_memory or not self._memory_instance or self._memory_writes_disabled():
            return

        from ..session.provenance import JOB_TURN_NOTE
        if JOB_TURN_NOTE in str(user_message):
            return  # a sub-agent's text states no facts about the user

        try:
            from ..memory.auto_memory import AutoMemory
            # Lazy-create AutoMemory wrapper on first use
            with _auto_memory_init_lock:
                if not hasattr(self, '_auto_memory_instance') or self._auto_memory_instance is None:
                    self._auto_memory_instance = AutoMemory(
                        self._memory_instance,
                        enabled=True,
                        verbose=1 if getattr(self, 'verbose', False) else 0,
                    )
            self._auto_memory_instance.process_interaction(
                user_message=str(user_message),
                assistant_response=str(assistant_response),
                # Per turn: one agent can serve several people.
                metadata=self._turn_memory_metadata(),
            )
        except Exception as e:
            logger.warning("Auto-memory extraction failed for agent %s: %s", getattr(self, "name", None), e)

    def _turn_memory_metadata(self) -> dict:
        """Agent, user and session of records written after a turn, as recall filters them."""
        return _memory_write_metadata(
            getattr(self, "_memory_config", None),
            {"agent_id": getattr(self, "agent_id", getattr(self, "name", None))},
        )

    #: False for a helper agent that writes facts to a memory with its tools: its
    #: own work order and answer are not something to remember.
    _persists_turns = True

    def _persist_memory_turn(self, user_message: str, assistant_response: str):
        """Persist a raw conversation turn to the memory store.

        Called after each response when ``_memory_instance`` is set. Stores the
        turn so a later Agent sharing the same store (e.g. a second ``Agent``
        with the same ``user_id``) recalls it. Best-effort: never raises.

        The turn is written to **long-term** memory because turn-start prefetch
        (``_prefetch_memory``) queries ``search_long_term``; a short-term-only
        write was invisible to prefetch, so cross-instance recall returned empty
        (issue #5667). ``user_id`` is stamped into the record metadata so the
        prefetch scope filter — which post-filters on ``metadata.user_id`` —
        matches records written here (they otherwise carry no ``user_id`` and
        were silently dropped). A short-term copy is kept so the inline
        ``get_memory_context()`` path still sees the turn.

        Async-safe: a memory store write is blocking file/DB I/O. When this runs
        inside a live event loop (the async ``achat``/``astart`` after-agent path),
        the write is offloaded to a worker thread so it never stalls the loop
        (AGENTS.md §4.5). On the sync path (no running loop) it writes inline.
        """
        memory = getattr(self, "_memory_instance", None)
        if (memory is None or not assistant_response or not self._persists_turns
                or self._memory_writes_disabled()):
            return
        long_store = getattr(memory, "store_long_term", None) or getattr(memory, "add_long_term", None)
        short_store = getattr(memory, "store_short_term", None) or getattr(memory, "add_short_term", None)
        if long_store is None and short_store is None:
            return
        text = f"User: {user_message}\nAssistant: {assistant_response}"
        metadata = self._turn_memory_metadata()

        def _do_store():
            # Write each tier under its own guard. The two tiers are independent
            # stores; a long-term failure (e.g. a locked DB) must not skip the
            # short-term copy that powers the inline get_memory_context() path,
            # and vice versa. Sharing one try would have removed the existing
            # short-term fallback the moment durable recall was added.
            if long_store is not None:
                try:
                    long_store(text, metadata=metadata)
                except Exception as e:
                    logger.warning("Long-term memory turn persistence failed for agent %s: %s", getattr(self, "name", None), e)
            if short_store is not None:
                try:
                    short_store(text, metadata=metadata)
                except Exception as e:
                    logger.warning("Short-term memory turn persistence failed for agent %s: %s", getattr(self, "name", None), e)

        try:
            import asyncio
            asyncio.get_running_loop()
        except RuntimeError:
            # No running loop (sync chat/run/start path): write inline.
            _do_store()
            return
        # Inside a live loop: offload the blocking write so it cannot stall the
        # event loop. Fire-and-forget — persistence is best-effort.
        try:
            import asyncio
            asyncio.get_running_loop().run_in_executor(None, _do_store)
        except Exception as e:
            logger.debug(f"Memory turn persistence scheduling failed: {e}")
            _do_store()

    def _recent_learning_messages(self):
        """The user's message and the final answer, without the tool traffic and outside events between."""
        recent = []
        for message in reversed(self.chat_history):
            if message.get("role") == "tool" or message.get("tool_calls"):
                continue
            content = message.get("content")
            if message.get("role") == "user" and isinstance(content, str):
                own = without_events(self, content)
                if own != content:
                    if own in ("", "[steering]"):
                        continue
                    message = {**message, "content": own}
            recent.append(message)
            if len(recent) == 2:
                break
        return recent[::-1]

    def _ask_learning_model(self, prompt: str, *, response_format: Optional[Dict[str, Any]] = None) -> str:
        """Ask what to learn: ``LearnConfig(llm=...)`` or this agent's model, at this agent's endpoint."""
        return self._ask_helper_model(
            prompt,
            model=getattr(self._learn_config, 'llm', None) or self.llm,
            response_format=response_format,
        )

    def _process_auto_learning(self):
        """Process auto-learning extraction after agent response.
        
        Called after each agent response when LearnMode.AGENTIC is set.
        Uses LearnManager.process_conversation() to extract and store learnings
        (persona, insights, patterns) from the conversation. No-op when learning
        is disabled or mode is not AGENTIC.
        """
        if not self._learn_config or self._memory_writes_disabled():
            return
        
        # Check if mode is AGENTIC (auto-extract learnings)
        from ..memory.learn.protocols import LearnMode
        mode = getattr(self._learn_config, 'mode', None)
        
        # Handle PROPOSE mode — extract but store as pending for user approval
        if (isinstance(mode, LearnMode) and mode == LearnMode.PROPOSE) or \
           (isinstance(mode, str) and mode == 'propose'):
            learn_manager = None
            if self._memory_instance and hasattr(self._memory_instance, 'learn'):
                learn_manager = self._memory_instance.learn
            if learn_manager:
                try:
                    recent_messages = self._recent_learning_messages()
                    if recent_messages:
                        # Use same extraction as AGENTIC, but don't auto-store
                        result = learn_manager.process_conversation(
                            messages=recent_messages, llm=self._ask_learning_model, extract_only=True,
                        )
                        # Move extracted items to pending queue
                        if result:
                            for p in result.get("persona", []):
                                if p:
                                    learn_manager.add_pending(p, category="persona")
                            for i in result.get("insights", []):
                                if i:
                                    learn_manager.add_pending(i, category="insights")
                            for pt in result.get("patterns", []):
                                if pt:
                                    learn_manager.add_pending(pt, category="patterns")
                except Exception as e:
                    logger.warning("PROPOSE mode learning extraction failed for agent %s: %s", getattr(self, "name", None), e)
            return
        
        if mode is None or (isinstance(mode, LearnMode) and mode != LearnMode.AGENTIC):
            return
        if isinstance(mode, str) and mode != 'agentic':
            return
        
        # Get LearnManager from memory instance
        learn_manager = None
        if self._memory_instance and hasattr(self._memory_instance, 'learn'):
            learn_manager = self._memory_instance.learn
        
        if not learn_manager:
            return
        
        try:
            # Process recent conversation (last 2 messages: user + assistant)
            recent_messages = self._recent_learning_messages()
            if recent_messages:
                learn_manager.process_conversation(messages=recent_messages, llm=self._ask_learning_model)
        except Exception as e:
            logger.warning("Auto-learning extraction failed for agent %s: %s", getattr(self, "name", None), e)

    def _maybe_emit_nudge(
        self, user_message: str, *, tool_calls_count: Optional[int] = None,
    ) -> Optional[str]:
        """Return a system note to append to the next user turn, or None.
        
        Implements the nudge mechanism for self-improving agents.
        When nudge_interval > 0, this increments a turn counter and emits
        a nudge prompt every N turns to encourage knowledge persistence.
        """
        if not self._learn_config or self._learn_config.nudge_interval <= 0:
            return None
            
        # Initialize/increment turn counter
        self._turns_since_nudge = getattr(self, "_turns_since_nudge", 0) + 1
        
        if self._turns_since_nudge < self._learn_config.nudge_interval:
            return None
            
        # Reset counter and emit nudge
        self._turns_since_nudge = 0
        
        # Optional tool-work floor (Issue #4864): ``nudge_min_tool_iters`` is a
        # tunable override, not a hard floor. When it is <= 0 the cadence fires
        # on conversational (tool-less) turns too, so a chat-only companion bot
        # still learns; a positive value keeps the "only nudge after real tool
        # work" behaviour for task-oriented agents.
        min_iters = getattr(self._learn_config, 'nudge_min_tool_iters', 3)
        if min_iters > 0:
            if tool_calls_count is None:
                tool_calls_count = getattr(self, '_recent_tool_calls_count', 0)
            if tool_calls_count < min_iters:
                return None
            
        return (
            "\n\n[System nudge] Review the recent conversation. If you discovered a "
            "non-trivial procedure or pattern, consider using available tools to "
            "persist this knowledge for future use. Skip if nothing noteworthy."
        )

    def _auto_save_session(self):
        """Auto-save session if auto_save is enabled.
        
        G-1 FIX: Routes to SessionStore instead of Memory.save_session() to
        maintain clean separation between conversation history (SessionStore)
        and semantic memory (Memory).
        
        Issue 1 FIX: Track last saved index to avoid duplicate insertion when
        called multiple times in the same session.
        """
        if not self.auto_save or self._is_ephemeral():
            return
        
        # Serialize the whole read-modify-write of _auto_save_last_index. This
        # method now runs via asyncio.to_thread, so two concurrent async runs
        # sharing one Agent can execute it in separate worker threads. Without
        # this lock both could read the same last-saved index, then each persist
        # the same new turns, duplicating conversation history — the store's
        # file lock serializes the writes but does not protect this index.
        lock = getattr(self, '_auto_save_lock', None)
        if lock is None:
            lock = threading.Lock()
            self._auto_save_lock = lock
        with lock:
            try:
                with self._history_lock:
                    last_saved = getattr(self, "_auto_save_last_index", 0)
                    history = list(self.chat_history)
                    live = _live_turn_message_ids() if self._session_store is not None or self._db is not None else set()
                    # Deferred results that the position counts but no save has written.
                    late = {id(m) for m in getattr(self, "_late_results", ())}
                    written_late = set()

                if self._session_store is not None:
                    shared = self.auto_save == self._session_id
                    # Shared writes advance by the number of committed messages.
                    # Count in that same order so a pending prompt cannot hide
                    # an unsaved nudge after a completed turn.
                    if shared and live:
                        history = [msg for msg in history if id(msg) not in live]
                    saved_tail = getattr(self, "_auto_save_tail", {})
                    cursor = len(history)
                    for index, msg in enumerate(history):
                        if id(msg) in live:
                            cursor = min(cursor, index)
                            continue
                        if (index < last_saved and id(msg) not in late) or id(msg) in saved_tail:
                            continue
                        tool_fields = {
                            k: msg[k]
                            for k in ("tool_calls", "tool_call_id")
                            if msg.get(k) is not None
                        }
                        # Persist tool fields so resumed tool turns stay valid (#6217)
                        written = self._add_message_with_tool_fields(
                            msg.get("role", "user"),
                            msg.get("content") or "",
                            session_id=self.auto_save,
                            **tool_fields,
                        )
                        if written is False:
                            # Do not append a reply after a rejected prompt.
                            cursor = min(cursor, index)
                            break
                        if id(msg) in late:
                            written_late.add(id(msg))
                        if index >= cursor:
                            saved_tail[id(msg)] = msg
                    with self._history_lock:
                        present = {id(m) for m in self.chat_history}
                        # Rollback can shift indices. Retain references only for
                        # archived messages beyond a still-unwritten gap.
                        self._auto_save_tail = {
                            id(msg): msg for msg in history[cursor:]
                            if id(msg) in saved_tail and id(msg) in present
                        }
                        if cursor > last_saved:
                            advanced = sum(1 for m in history[last_saved:cursor] if id(m) in present)
                            self._auto_save_last_index = min(
                                getattr(self, "_auto_save_last_index", 0) + advanced,
                                len(self.chat_history),
                            )
                        elif not shared:
                            self._auto_save_last_index = min(
                                getattr(self, "_auto_save_last_index", 0),
                                cursor,
                                len(self.chat_history),
                            )
                        if written_late:
                            self._late_results = [m for m in self._late_results if id(m) not in written_late]
                elif self._memory_instance and hasattr(self._memory_instance, 'save_session'):
                    # Fallback to Memory.save_session() for backward compatibility
                    # Memory.save_session() replaces entire history, so no duplicate issue
                    if len(history) <= last_saved:
                        return
                    clean_history = [{k: v for k, v in msg.items() if k != "_from_history"} for msg in history]
                    self._memory_instance.save_session(
                        name=self.auto_save,
                        conversation_history=clean_history,
                        metadata={"agent_name": self.name, "user_id": self.user_id}
                    )
                    logger.debug(f"Auto-saved session to Memory: {self.auto_save}")
            except Exception as e:
                logger.warning("Auto-saving session %s failed for agent %s: %s", self.auto_save, getattr(self, "name", None), e)

    def _save_output_to_file(self, content: str) -> bool:
        """Save agent output to file if output_file is configured.
        
        Args:
            content: The response content to save
            
        Returns:
            True if file was saved, False otherwise
        """
        if not self._output_file:
            return False
        
        try:
            from ..utils.output_file import write_output_file

            # Shared hardened writer (root containment, O_NOFOLLOW, hardlink-safe).
            file_path = write_output_file(self._output_file, str(content))
            if file_path is None:
                print(f"⚠️ Output path outside project root: {self._output_file}")
                return False

            print(f"✅ Output saved to {file_path}")
            logger.debug(f"Output saved to file: {file_path}")
            return True

        except Exception as e:
            logger.warning(f"Failed to save output to file '{self._output_file}': {e}")
            print(f"⚠️ Failed to save output to {self._output_file}: {e}")
            return False
