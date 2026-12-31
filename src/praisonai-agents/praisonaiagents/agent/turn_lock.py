"""One turn at a time per agent (X-18): concurrent chat()/achat()/start(stream=True)
calls on one Agent interleaved its history; a per-agent lock now serialises turns
within sync callers and within one event loop (sync vs async can still overlap). A nested call
inside the agent's own turn sees it held through a context variable and does not
wait. A stream holds the lock from its first chunk until it ends, raises or is
closed (close() or GC), maybe on another thread: so a plain Lock, not an RLock.

A nested call that would close a cycle of waiting turns raises AgentTurnDeadlockError,
if every wait in it is certain: made in the turn's own thread or asyncio task, or in a
worker started through awaited(), with no time limit to end it when it begins. All other
calls just queue.
"""

import asyncio
import contextvars
import functools
import threading
import weakref
from contextlib import asynccontextmanager, contextmanager
from uuid import uuid4

from ..errors import PraisonAIError


class AgentTurnDeadlockError(RuntimeError, PraisonAIError):
    """A nested call would wait for a turn that is itself waiting for the caller."""


class _Turn:
    place = None  # the thread or task it runs in now; None once it has ended
    wants = None  # the lock it waits for
    lent = False  # whether a worker or task may run as it

    whole = property(lambda self: self._of or self)  # the turn that a branch belongs to

    def __init__(self, whole=None):
        self._of = whole  # not self: a cycle would leave every ended turn to the collector
        self.branches = []  # calls that the turn runs side by side; it goes on after the last

    @contextmanager
    def here(self):
        before, self.place = self.place, _place()
        try:
            yield
        finally:
            self.place = before

    @contextmanager
    def branch(self):
        """One of several calls that the turn waits for together: with a place and a wait of its own."""
        branch = _Turn(self.whole)
        self.whole.branches.append(branch)
        token = _turn.set(branch)
        try:
            with branch.here():
                yield
        finally:
            _turn.reset(token)
            self.whole.branches.remove(branch)


_turn = contextvars.ContextVar("praisonai_agent_turn", default=None)
# lock -> the _Turn running under it (a paused stream's waits for nothing). Weak, so that a task
# nobody holds can still be collected, which frees its lock.
_owners = weakref.WeakValueDictionary()
_graph_guard = threading.RLock()
_create_guard = threading.Lock()
# id(agent) -> a mark that is true while the turn holds the agent. A stream may end in another
# context than one that it ran in, so it empties its mark instead of only dropping it.
_held = contextvars.ContextVar("praisonai_agent_turn_held", default={})
# The Event of a handoff that is about to start its target's turn.
_begun = contextvars.ContextVar("praisonai_agent_turn_begun", default=None)
_turn_ids = contextvars.ContextVar("praisonai_agent_turn_ids", default={})


def _place():
    try:
        return asyncio.current_task() or threading.current_thread()
    except RuntimeError:  # no running loop
        return threading.current_thread()


def _attribute(obj, name):
    """``obj.name`` or None. Timers of other libraries may hold any kind of object."""
    try:
        return getattr(obj, name, None)
    except Exception:
        return None


def _futures(call, args=()):
    """The futures and tasks that an asyncio callback acts on."""
    held = [*args, call]
    while isinstance(call, functools.partial):
        call = call.func
        held.append(call)
    for owner in held[len(args):]:
        bound = _attribute(owner, "args")
        held += [_attribute(owner, "__self__"), *(bound if isinstance(bound, tuple) else ())]
    for cell in _attribute(call, "__closure__") or ():
        try:
            held.append(cell.cell_contents)
        except ValueError:  # not set yet
            pass
    # asyncio.timeout(), anyio's CancelScope and TaskGroup keep their task in an attribute
    held += [_attribute(o, name) for o in held for name in ("_task", "_host_task", "_parent_task")]
    return [o for o in held if asyncio.isfuture(o)]


def _has_time_limit(task, timers):
    """Whether a pending timer, or one that just ended a wait, acts on ``task`` or its waiters."""
    timed = {f for t in timers if (call := getattr(t, "_callback", None)) is not None  # None: cancelled
             for f in _futures(call, getattr(t, "_args", None) or ())}
    todo, seen = [task], set()
    while todo:
        future = todo.pop()
        if future in timed:
            return True
        if future.done():
            if type(future).__name__ != "_GatheringFuture":  # that one ended by a sibling's error
                return True
            continue
        if future not in seen:
            seen.add(future)
            for callback, *_ in getattr(future, "_callbacks", None) or ():
                todo += _futures(callback)
    return False


def _stops_a_task(handle):
    """Whether a callback that is due now is a cancel or a timeout, not progress."""
    call = getattr(handle, "_callback", None)
    while isinstance(call, functools.partial):
        call = call.func
    name = str(_attribute(call, "__name__")).lower()
    return any(word in name for word in ("cancel", "timeout", "release_waiter"))  # the last: asyncio.wait


def _blocked_turn():
    """The enclosing turn if it surely cannot go on until this call returns, else None."""
    turn, place = _turn.get(), _place()
    if turn is None or turn.place is not place:
        return None
    if not isinstance(place, threading.Thread):
        # Not certain if a cancel is on its way (asked for, due now or timed), or if
        # uvloop hides its timers.
        loop = place.get_loop()
        timers = getattr(loop, "_scheduled", None)
        if timers is None or getattr(place, "_must_cancel", False) or _has_time_limit(
                place, [*timers, *filter(_stops_a_task, list(getattr(loop, "_ready", ())))]):
            return None
    return turn


def awaited(work, *, batch=False):
    """Wrap a function for a worker thread, or a coroutine for another task, that the
    caller waits for without a time limit. ``batch``: it is one of several that run side
    by side, and the caller waits for all of them."""
    turn = _blocked_turn()
    if turn is None:
        return work
    turn.lent = True
    here = turn.branch if batch else turn.here
    if not asyncio.iscoroutine(work):
        return here()(work)

    async def run():
        with here():
            return await work

    return run()


@contextmanager
def _waiting(agent, lock):
    """Let the enclosing turn wait for ``lock`` and its turn; raise if that closes a cycle."""
    turn = _blocked_turn()
    if turn is None:
        yield None
        return
    before = turn.wants  # not None: a stream is collected, and closed, as this turn starts to wait
    # Declare, then look: no cycle is missed. The guard only keeps two calls from both
    # being refused, so it has a limit: a stream collected inside it may hold it up.
    guarded = _graph_guard.acquire(timeout=1)
    try:
        turn.wants = lock
        locks, seen = [lock], set()
        while locks:
            owner = _owners.get(locks.pop())
            if owner is not None and owner not in seen:
                seen.add(owner)
                locks += [t.wants for t in (owner, *owner.branches) if t.wants is not None]
        if turn.whole in seen:
            turn.wants = before
            raise AgentTurnDeadlockError(
                f"Agent {getattr(agent, 'name', None)!r} is busy with a turn that is waiting for "
                "this one, so this call could never finish. Continue without it."
            )
    finally:
        if guarded:
            _graph_guard.release()
    try:
        yield turn
    finally:
        turn.wants = before


@contextmanager
def reports_begin(event, agent):
    """Keep ``event`` set, except while the first turn started in here is ``agent``'s and queues for it."""
    event.set()
    token = _begun.set([(event, agent)])
    try:
        yield
    finally:
        _begun.reset(token)


def _first_turn(agent):
    """The event of ``reports_begin``, for its first turn only: later turns and other agents get None."""
    try:
        event, target = _begun.get().pop()
    except (AttributeError, IndexError):
        return None
    return event if target is agent else None


@contextmanager
def _queued(agent):
    """Around the wait for ``agent``: gives a function to call when the turn begins."""
    event = _first_turn(agent)
    if event is not None:
        event.clear()
    yield event.set if event is not None else lambda: None


@contextmanager
def _running(lock, waiter=None):
    turn = _owners[lock] = _Turn()
    token = _turn.set(turn)
    try:
        with turn.here():
            yield
    finally:
        _owners.pop(lock, None)
        _turn.reset(token)
        if waiter is not None:
            waiter.wants = None  # before the lock is free for a turn that may call the waiter


def _current_turn_id(agent):
    return _turn_ids.get().get(id(agent))


def _forget_events(agent, run_id):
    """Drop the record of outside events (see ``without_events``) of a turn that ended, and of no turn."""
    turns = getattr(agent, "_external_events", None)
    if turns:
        turns.pop(run_id, None)
        turns.pop(None, None)


@contextmanager
def _bind_turn_id(agent, run_id=None):
    active = _turn_ids.get()
    run_id = run_id or active.get(id(agent)) or uuid4().hex
    token = _turn_ids.set({**active, id(agent): run_id})
    try:
        yield
    finally:
        _turn_ids.reset(token)
        if id(agent) not in active:  # else the turn around this one goes on
            _forget_events(agent, run_id)


def _thread_lock(agent) -> threading.Lock:
    lock = agent.__dict__.get("_turn_lock")
    if lock is None:
        with _create_guard:
            lock = agent.__dict__.get("_turn_lock")
            if lock is None:
                lock = threading.Lock()
                object.__setattr__(agent, "_turn_lock", lock)
    return lock


def _loop_lock(agent, attribute="_turn_loop_locks") -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    with _create_guard:
        locks = agent.__dict__.get(attribute)
        if locks is None:
            locks = weakref.WeakKeyDictionary()
            object.__setattr__(agent, attribute, locks)
        if loop not in locks:
            locks[loop] = asyncio.Lock()
        return locks[loop]


@contextmanager
def holding_turn(agent, timeout=None):
    """Hold ``agent``'s turn around steps of which a ``chat()`` is one, such as a swap
    of its history. Yields False, holding nothing, if ``timeout`` seconds pass first."""
    held = _held.get()
    if held.get(id(agent)) or not hasattr(agent, "__dict__"):  # slotted: it can keep no lock
        yield True
        return
    lock = _thread_lock(agent)
    with _waiting(agent, lock) as waiter, _queued(agent) as begun:
        if not lock.acquire(timeout=-1 if timeout is None else timeout):
            yield False
            return
        try:
            with _running(lock, waiter), _bind_turn_id(agent):
                begun()
                token = _held.set({**held, id(agent): True})
                try:
                    yield True
                finally:
                    _held.reset(token)
        finally:
            lock.release()


@asynccontextmanager
async def holding_aturn(agent):
    """:func:`holding_turn` for steps of which an ``achat()`` is one."""
    held = _held.get()
    if held.get(id(agent)) or not hasattr(agent, "__dict__"):
        yield
        return
    lock = _loop_lock(agent)
    with _waiting(agent, lock), _queued(agent) as begun:
        async with lock:
            begun()
            token = _held.set({**held, id(agent): True})
            try:
                with _running(lock), _bind_turn_id(agent):
                    yield
            finally:
                _held.reset(token)


def serial_turn(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        held = _held.get()
        if held.get(id(self)):
            _first_turn(self)  # it runs at once
            with _bind_turn_id(self):
                return method(self, *args, **kwargs)
        lock = _thread_lock(self)
        with _waiting(self, lock) as waiter, _queued(self) as begun, lock, _running(lock, waiter), _bind_turn_id(self):
            begun()
            token = _held.set({**held, id(self): True})
            try:
                return method(self, *args, **kwargs)
            finally:
                _held.reset(token)

    return wrapper


def serial_aturn(method):
    @functools.wraps(method)
    async def wrapper(self, *args, **kwargs):
        held = _held.get()
        if held.get(id(self)):
            _first_turn(self)  # it runs at once
            with _bind_turn_id(self):
                return await method(self, *args, **kwargs)
        lock = _loop_lock(self)
        with _waiting(self, lock), _queued(self) as begun:
            async with lock:
                begun()
                token = _held.set({**held, id(self): True})
                try:
                    with _running(lock), _bind_turn_id(self):
                        return await method(self, *args, **kwargs)
                finally:
                    _held.reset(token)

    return wrapper


def serial_stream_turn(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        held = _held.get()
        if held.get(id(self)):
            return (yield from method(self, *args, **kwargs))
        run_id, turn = uuid4().hex, _Turn()  # one turn, in no place while the stream is paused
        mark = [run_id]
        lock = _thread_lock(self)

        def step(call, *values):
            """Run ``call`` as this turn. Plain code: it runs for every chunk."""
            nonlocal turn
            turn.place = _place()
            ids = _turn_ids.get()
            token, ids_token = _turn.set(turn), _turn_ids.set({**ids, id(self): run_id})
            try:
                return call(*values)
            finally:
                _turn_ids.reset(ids_token)
                _turn.reset(token)
                turn.place = None
                if turn.lent:  # a worker may be left behind, or start late: not our wait
                    turn = _owners[lock] = _Turn()

        def advance(call, *values):
            # Mark on every step: a stream may resume or close in a fresh context
            # (thread pool), where a nested chat() would wait on itself.
            held = _held.get()
            if not held.get(id(self)):
                _held.set({**held, id(self): mark})
            if _turn.get() is None:
                return step(call, *values)
            with _waiting(self, lock):  # inside another turn, which waits for this step
                return step(call, *values)

        with _waiting(self, lock):
            lock.acquire()
        gen = method(self, *args, **kwargs)
        try:
            _owners[lock] = turn
            sent = None
            while True:
                try:
                    chunk = advance(gen.send, sent)
                except StopIteration as stop:
                    return stop.value
                sent = yield chunk
        finally:
            try:
                advance(gen.close)
            finally:
                mark.clear()
                _forget_events(self, run_id)
                _owners.pop(lock, None)
                # Not reset(token): streams can end out of order, and a token
                # restore would drop or revive another agent's mark.
                _held.set({k: v for k, v in _held.get().items() if v is not mark})
                lock.release()

    return wrapper
