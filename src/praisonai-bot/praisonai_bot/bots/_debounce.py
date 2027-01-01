"""
Inbound message debounce for PraisonAI bots.

Coalesces rapid messages from the same user and conversation into a single
agent.chat() call, preventing duplicate processing and wasted tokens.

Usage::

    debouncer = InboundDebouncer(debounce_ms=1500)
    batch = await debouncer.debounce("user123", "hello")
    # If user sends "world" within 1500ms, the final caller of the burst gets
    # one batch (batch.final == "hello\\nworld"); superseded callers get
    # ``None`` and short-circuit instead of running the agent again.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
import contextvars
import logging
from dataclasses import dataclass
from typing import Any, Dict, Hashable, List, Optional, Tuple
from .._lockmap import LockMap

logger = logging.getLogger(__name__)

# Plain-text control words exempt from inbound debouncing.
_DEBOUNCE_CONTROL_WORDS = frozenset({"stop", "cancel", "status"})


def should_debounce_inbound(
    text: str, *, has_media: bool = False, allow_debounce: bool = True
) -> bool:
    """Whether the bot may coalesce a plain-text message into a burst."""
    if not allow_debounce or has_media:
        return False
    stripped = text.strip()
    if not stripped:
        return False
    return not (
        stripped.startswith("/") or stripped.lower() in _DEBOUNCE_CONTROL_WORDS
    )


# A buffer flushes after this many debounce windows, even if messages keep arriving.
_MAX_WAIT_FACTOR = 5
# A buffer flushes as soon as it holds this many messages.
_MAX_BUFFERED = 100


@dataclass
class DebouncedBatch:
    """One dispatchable turn coalesced from a debounce burst.

    ``final`` is the separator-joined burst text to hand the agent (the same
    input the debouncer always produced). ``items`` is what each caller of the
    burst passed as ``item``, in the same order.
    """

    final: str
    items: Tuple[Any, ...] = ()


class InboundDebouncer:
    """Per-conversation message debouncer.

    Buffers rapid messages with the same key and flushes them as a
    single joined string after ``debounce_ms`` of silence.  A buffer is
    also flushed ``_MAX_WAIT_FACTOR`` x ``debounce_ms`` after its first
    message, or as soon as it holds ``_MAX_BUFFERED`` messages, so a steady
    stream still dispatches.

    Args:
        debounce_ms: Debounce window in milliseconds.  0 = disabled
            (immediate pass-through).
        separator: String used to join coalesced messages.
    """

    def __init__(
        self,
        debounce_ms: int = 0,
        separator: str = "\n",
    ) -> None:
        self._debounce_s = max(0, debounce_ms) / 1000.0
        self._max_wait_s = _MAX_WAIT_FACTOR * self._debounce_s
        self._max_buffered = _MAX_BUFFERED
        self._first_enqueued: Dict[Hashable, float] = {}
        self._separator = separator
        self._buffers: Dict[Hashable, List[str]] = {}
        self._items: Dict[Hashable, List[Any]] = {}
        self._timers: Dict[Hashable, asyncio.TimerHandle] = {}
        self._futures: Dict[Hashable, List[asyncio.Future]] = {}
        self._locks = LockMap()

    def _get_lock(self, user_id: Hashable) -> asyncio.Lock:
        return self._locks.get(user_id)

    async def debounce(
        self, user_id: Hashable, text: str, item: Any = None
    ) -> Optional[DebouncedBatch]:
        """Buffer *text* for *user_id* and return the burst's single batch.

        Use a key that includes the sender and conversation route.
        If ``debounce_ms == 0``, returns a one-message batch immediately
        (no buffering).

        Otherwise, waits for the debounce window to expire. The final
        caller of the burst receives :class:`DebouncedBatch` with the
        separator-joined text and dispatches the one agent turn;
        superseded callers (their text folded into the batch) receive
        ``None`` so their adapters short-circuit instead of re-running
        the agent with the same coalesced string.
        """
        if self._debounce_s <= 0:
            return DebouncedBatch(final=text, items=(item,))

        lock = self._get_lock(user_id)
        async with lock:
            loop = asyncio.get_running_loop()
            future: asyncio.Future = loop.create_future()

            # Add to buffer
            if user_id not in self._buffers:
                self._buffers[user_id] = []
                self._items[user_id] = []
                self._futures[user_id] = []

            self._buffers[user_id].append(text)
            self._items[user_id].append(item)
            self._futures[user_id].append(future)

            # Cancel existing timer and reschedule, bounded by max-wait
            if user_id in self._timers:
                self._timers[user_id].cancel()

            now = loop.time()
            first = self._first_enqueued.setdefault(user_id, now)
            if self._max_buffered and len(self._buffers[user_id]) >= self._max_buffered:
                self._flush(user_id)
            else:
                delay = self._debounce_s
                if self._max_wait_s > 0:
                    delay = max(0.0, min(delay, first + self._max_wait_s - now))
                self._timers[user_id] = loop.call_later(
                    delay,
                    self._flush,
                    user_id,
                )

        # Wait for flush (outside lock so other messages can enqueue)
        return await future

    def _flush(self, user_id: Hashable) -> None:
        """Flush the buffer for *user_id*, resolving all pending futures.

        Only the final pending caller is resolved with the coalesced
        batch — one agent turn per burst; superseded callers are resolved
        with ``None`` (see :meth:`debounce`).
        """
        messages = self._buffers.pop(user_id, [])
        items = self._items.pop(user_id, [])
        futures = self._futures.pop(user_id, [])
        self._timers.pop(user_id, None)
        self._first_enqueued.pop(user_id, None)

        if not messages:
            return

        batch = DebouncedBatch(
            final=self._separator.join(messages), items=tuple(items)
        )
        # The last *unfinished* caller owns the batch: a cancelled caller's
        # future is already done, and resolving by position would then hand
        # ``None`` to every survivor and drop the burst on the floor.
        unfinished = [fut for fut in futures if not fut.done()]
        if unfinished:
            for fut in unfinished[:-1]:
                fut.set_result(None)
            unfinished[-1].set_result(batch)

    @property
    def pending_count(self) -> int:
        """Number of conversations with buffered messages."""
        return len(self._buffers)

    def discard(self, user_id: str, chat_id: str) -> int:
        """Drop the text this sender has waiting in this chat.

        Keys start with the sender and the chat. The waiting callers get
        ``None``, as superseded ones do, so no turn starts. Returns how many
        messages were dropped.
        """
        dropped = 0
        for key in list(self._buffers):
            if (str(key[0]), str(key[1])) != (str(user_id), str(chat_id)):
                continue
            self._timers.pop(key).cancel()
            dropped += len(self._buffers.pop(key))
            self._items.pop(key, None)
            self._first_enqueued.pop(key, None)
            for future in self._futures.pop(key, []):
                if not future.done():
                    future.set_result(None)
        return dropped

    def cancel_all(self) -> int:
        """Cancel all pending debounce timers.  Returns count cancelled."""
        count = 0
        for user_id in list(self._timers.keys()):
            handle = self._timers.pop(user_id, None)
            if handle:
                handle.cancel()
                count += 1
            # Resolve futures with whatever is buffered
            self._flush(user_id)
        return count


async def join_burst(
    debouncer: InboundDebouncer,
    session: Any,
    key: Hashable,
    text: str,
    item: Any = None,
    *,
    user_id: str,
    message_id: str,
    chat_id: str = "",
    account: str = "default",
) -> Optional[DebouncedBatch]:
    """``debouncer.debounce()`` for a message that the platform may deliver again.

    A burst runs under the id of its last message. If that one was answered
    before, the session's journal would reject the turn and lose the new texts
    beside it, so such a message is dropped here (``None``). Each remaining
    member keeps its journal identity for settlement when the turn completes.
    """
    from ._ingress import InboundJournal

    if getattr(session, "_draining", False) is True:  # each sender is told at once, before the bot stops
        return DebouncedBatch(final=text, items=(item,))
    journal = getattr(session, "_ingress_journal", None)
    if not isinstance(journal, InboundJournal) or not message_id or debouncer._debounce_s <= 0:
        return await debouncer.debounce(key, text, *(() if item is None else (item,)))

    entry = session._journal_entry(user_id, chat_id, account, message_id)
    try:
        if journal.is_handled(**entry):
            return None
    except Exception as e:
        logger.warning("Could not look up message %s in the journal: %s", message_id, e)
    batch = await debouncer.debounce(key, text, (item, entry))
    if batch is None:
        return None
    session._note_burst(entry, [other for _, other in batch.items if other != entry])
    return DebouncedBatch(final=batch.final, items=tuple(own for own, _ in batch.items))


class ArrivalOrder:
    """Runs concurrent handlers one at a time, in the order they joined.

    A lock is first come, first served by whoever is ready, so a text would
    overtake a voice note that is still being transcribed. Join before the
    first ``await``; slow preparation may then overlap::

        with order.join() as place:
            text = await transcribe(message)
            await place.reached()
            await run_turn(text)
    """

    def __init__(self) -> None:
        self._last: Optional[asyncio.Future] = None

    def join(self) -> "_Place":
        place = _Place(self._last)
        self._last = place.left
        return place


_TURN_HANDOFF: contextvars.ContextVar[Optional[Any]] = contextvars.ContextVar(
    "_praisonai_turn_handoff", default=None
)


def release_turn_handoff() -> None:
    """Release the active :class:`_Place` once a turn holds its session lock.

    Called by :meth:`BotSessionManager.chat` after durable ingress, lock
    acquisition, and active-run registration, so later messages do not wait
    for the whole LLM call: they enter ``chat()`` immediately to journal
    themselves and trigger ``busy_mode`` handling (interrupt, steer, queue).
    """
    handoff = _TURN_HANDOFF.get()
    if handoff is not None:
        handoff()


async def acquire_with_turn_handoff(
    lock: asyncio.Lock | asyncio.Semaphore,
) -> bool:
    """Acquire *lock*, releasing any active turn handoff if acquisition waits.

    When *lock* is uncontended, ``lock.acquire()`` finishes on the current
    event-loop tick without yielding, so the scheduled callback is cancelled
    before it runs and ``ArrivalOrders`` stays held until the turn registers
    its active run. When *lock* is contended, ``lock.acquire()`` enqueues this
    waiter before yielding; the callback then runs on the next tick so the next
    queued message enters ``chat()`` immediately for durable ingress and
    ``busy_mode`` while preserving FIFO waiter order on *lock*.
    """
    handoff = _TURN_HANDOFF.get()
    if handoff is None:
        return await lock.acquire()
    handle = asyncio.get_running_loop().call_soon(handoff)
    try:
        return await lock.acquire()
    finally:
        handle.cancel()


@asynccontextmanager
async def hold_lock_with_turn_handoff(lock: Any):
    """Async context manager for *lock* that hands off ``ArrivalOrders`` if waiting."""
    if isinstance(lock, asyncio.Lock):
        await acquire_with_turn_handoff(lock)
        try:
            yield None
        finally:
            lock.release()
        return
    async with lock as entered:
        yield entered


class ArrivalOrders:
    """One :class:`ArrivalOrder` per key, forgotten once nobody waits in it."""

    def __init__(self) -> None:
        self._orders: dict = {}

    def join(self, key: object) -> "_Place":
        order = self._orders.get(key) or self._orders.setdefault(key, ArrivalOrder())
        place = order.join()

        def forget(_: object) -> None:
            if order._last is place.left and self._orders.get(key) is order:
                del self._orders[key]

        place.left.add_done_callback(forget)
        return place


class _Place:
    def __init__(self, before: Optional[asyncio.Future]) -> None:
        self._before = before
        self.left: asyncio.Future = asyncio.get_running_loop().create_future()

    async def reached(self) -> None:
        """Wait until every handler that joined earlier has left."""
        if self._before is not None:
            await asyncio.shield(self._before)

    @contextmanager
    def handoff(self):
        """Allow :func:`release_turn_handoff` to release this place mid-turn."""
        token = _TURN_HANDOFF.set(self.leave)
        try:
            yield
        finally:
            _TURN_HANDOFF.reset(token)

    def __enter__(self) -> "_Place":
        return self

    def __exit__(self, *exc: object) -> None:
        self.leave()

    def leave(self) -> None:
        """Let the next one in. Only the first call counts."""
        if self.left.done():
            return
        # One that leaves early does not let the next one past those before it.
        if self._before is None or self._before.done():
            self.left.set_result(None)
        else:
            self._before.add_done_callback(lambda _: self.left.set_result(None))
