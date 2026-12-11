"""One turn at a time per agent (X-18): concurrent chat()/achat()/start(stream=True)
calls on one Agent interleaved its history; a per-agent lock now serialises turns
within sync callers and within one event loop (sync vs async can still overlap). A nested call
inside the agent's own turn sees it held through a context variable and does not
wait. A stream holds the lock from its first chunk until it ends, raises or is
closed (close() or GC), maybe on another thread: so a plain Lock, not an RLock.
"""

import asyncio
import contextvars
import functools
import threading
import weakref
from contextlib import nullcontext

_create_guard = threading.Lock()
_held = contextvars.ContextVar("praisonai_agent_turn_held", default=frozenset())
_async_turns = contextvars.ContextVar("praisonai_async_agent_turns", default={})


class _AsyncTurn:
    def __init__(self, lock):
        self.lock = lock
        self.loop = asyncio.get_running_loop()
        self.tasks = set()
        self.exited = False
        self.persistence_lock = None

    def permits_reentry(self):
        # A copied context can outlive the caller that acquired the lock.
        return self.loop is asyncio.get_running_loop() and (
            not self.exited or asyncio.current_task() in self.tasks
        )

    def task_done(self, task):
        self.tasks.discard(task)
        self.release_if_done()

    def release_if_done(self):
        if self.exited and not self.tasks and self.lock is not None:
            self.lock.release()
            self.lock = None


def _keep_aturn_until(agent, task):
    """Keep the owning async turn locked for detached work on the same loop."""
    turn = _async_turns.get().get(id(agent))
    if turn is not None and turn.permits_reentry():
        turn.tasks.add(task)
        task.add_done_callback(turn.task_done)


def _aturn_persistence_gate(agent):
    turn = _async_turns.get().get(id(agent))
    if turn is None:
        # The call can inherit the synchronous reentry marker.
        return nullcontext()
    if turn.persistence_lock is None:
        turn.persistence_lock = asyncio.Lock()
    return turn.persistence_lock


def _thread_lock(agent) -> threading.Lock:
    lock = agent.__dict__.get("_turn_lock")
    if lock is None:
        with _create_guard:
            lock = agent.__dict__.get("_turn_lock")
            if lock is None:
                lock = threading.Lock()
                object.__setattr__(agent, "_turn_lock", lock)
    return lock


def _loop_lock(agent) -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    with _create_guard:
        locks = agent.__dict__.get("_turn_loop_locks")
        if locks is None:
            locks = weakref.WeakKeyDictionary()
            object.__setattr__(agent, "_turn_loop_locks", locks)
        if loop not in locks:
            locks[loop] = asyncio.Lock()
        return locks[loop]


def serial_turn(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        held = _held.get()
        if id(self) in held:
            return method(self, *args, **kwargs)
        with _thread_lock(self):
            token = _held.set(held | {id(self)})
            try:
                return method(self, *args, **kwargs)
            finally:
                _held.reset(token)

    return wrapper


def serial_aturn(method):
    @functools.wraps(method)
    async def wrapper(self, *args, **kwargs):
        agent_id = id(self)
        held = _held.get()
        turns = _async_turns.get()
        current = turns.get(agent_id)
        if agent_id in held and (current is None or current.permits_reentry()):
            return await method(self, *args, **kwargs)
        lock = _loop_lock(self)
        await lock.acquire()
        turn = _AsyncTurn(lock)
        token = _held.set(held | {agent_id})
        async_token = _async_turns.set({**turns, agent_id: turn})
        try:
            return await method(self, *args, **kwargs)
        finally:
            _async_turns.reset(async_token)
            _held.reset(token)
            turn.exited = True
            turn.release_if_done()

    return wrapper


def serial_stream_turn(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        held = _held.get()
        if id(self) in held:
            return (yield from method(self, *args, **kwargs))
        lock = _thread_lock(self)
        lock.acquire()
        gen = method(self, *args, **kwargs)
        try:
            sent = None
            while True:
                # Mark on every step: a stream may resume in a fresh context
                # (thread pool), where a nested chat() would wait on itself.
                _held.set(_held.get() | {id(self)})
                try:
                    chunk = gen.send(sent)
                except StopIteration as stop:
                    return stop.value
                sent = yield chunk
        finally:
            gen.close()
            # Not reset(token): streams can end out of order, and a token
            # restore would drop or revive another agent's mark.
            _held.set(_held.get() - {id(self)})
            lock.release()

    return wrapper
