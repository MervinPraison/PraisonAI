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
from contextlib import contextmanager
from uuid import uuid4

_create_guard = threading.Lock()
_held = contextvars.ContextVar("praisonai_agent_turn_held", default=frozenset())
_turn_ids = contextvars.ContextVar("praisonai_agent_turn_ids", default={})


def _current_turn_id(agent):
    return _turn_ids.get().get(id(agent))


@contextmanager
def _bind_turn_id(agent, run_id=None):
    active = _turn_ids.get()
    run_id = run_id or active.get(id(agent)) or uuid4().hex
    token = _turn_ids.set({**active, id(agent): run_id})
    try:
        yield
    finally:
        _turn_ids.reset(token)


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


def serial_turn(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        held = _held.get()
        if id(self) in held:
            with _bind_turn_id(self):
                return method(self, *args, **kwargs)
        with _thread_lock(self), _bind_turn_id(self):
            token = _held.set(held | {id(self)})
            try:
                return method(self, *args, **kwargs)
            finally:
                _held.reset(token)

    return wrapper


def serial_aturn(method):
    @functools.wraps(method)
    async def wrapper(self, *args, **kwargs):
        held = _held.get()
        if id(self) in held:
            with _bind_turn_id(self):
                return await method(self, *args, **kwargs)
        async with _loop_lock(self):
            token = _held.set(held | {id(self)})
            try:
                with _bind_turn_id(self):
                    return await method(self, *args, **kwargs)
            finally:
                _held.reset(token)

    return wrapper


def serial_stream_turn(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        held = _held.get()
        if id(self) in held:
            return (yield from method(self, *args, **kwargs))
        run_id = uuid4().hex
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
                    with _bind_turn_id(self, run_id):
                        chunk = gen.send(sent)
                except StopIteration as stop:
                    return stop.value
                sent = yield chunk
        finally:
            with _bind_turn_id(self, run_id):
                gen.close()
            # Not reset(token): streams can end out of order, and a token
            # restore would drop or revive another agent's mark.
            _held.set(_held.get() - {id(self)})
            lock.release()

    return wrapper
