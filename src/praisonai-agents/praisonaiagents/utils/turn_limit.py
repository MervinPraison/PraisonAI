"""Keep each blocking step of a turn inside the turn's time limit and cancel token.

``check`` is a callable that raises once the turn must stop. Python cannot kill a
thread, so a synchronous step runs on a daemon thread that is left behind; an
asynchronous step is cancelled, which also closes its connection.
"""

import asyncio
import contextvars
import math
import queue
import socket
import sys
import threading
import time
from functools import partial

from praisonaiagents._logging import get_logger

logger = get_logger(__name__)

# ``time.monotonic()`` at which work started in this context must have stopped.
run_deadline = contextvars.ContextVar("praisonai_run_deadline", default=None)

# An event for the step that runs in this context; set once nobody waits for the step.
_left = contextvars.ContextVar("praisonai_step_left", default=None)

_POLL_SECONDS = 0.05
_LONGEST_WAIT = 1_000_000  # sockets and locks cannot wait much longer on every platform
_END = object()


def time_left(token=None):
    """Seconds until ``token``'s deadline, or this context's; None without a limit, or a far one."""
    deadline = run_deadline.get() if token is None else getattr(token, "deadline", None)
    if not isinstance(deadline, (int, float)):
        return None
    left = max(0.0, deadline - time.monotonic())
    return left if left <= _LONGEST_WAIT else None


def left_behind():
    """Whether the turn that this step belongs to has gone on without it."""
    left = _left.get()
    return left is not None and left.is_set()


def step_sleep(seconds):
    """``time.sleep``, but end at once when the step is left behind."""
    left = _left.get()
    (left.wait if left else time.sleep)(seconds)


def tool_limit(configured):
    """The tool timeout to use: the configured one, or the turn's time left if shorter."""
    left = time_left()
    if left is None:
        return configured
    left = math.ceil(left * 1000) / 1000 or 0.001  # 0 would mean "no timeout"; rounded down, a retry fits in
    return min(left, configured) if configured and configured > 0 else left


def request_timeout(configured, left):
    """The timeout for a request with ``left`` seconds to go: ``configured``, if that is shorter.

    ``left`` is rounded up to 1, 2, 5, 10, 20, 50...: LiteLLM opens a new HTTP client for
    each distinct timeout. The turn itself still ends on time.
    """
    scale = 10 ** max(0, math.ceil(math.log10(max(left, 1))) - 1)
    left = next(step * scale for step in (1, 2, 5, 10) if step * scale >= left)
    if hasattr(configured, "as_dict"):  # httpx.Timeout: keep the shorter time of each phase
        phases = configured.as_dict().items()
        return type(configured)(**{k: left if v is None else min(v, left) for k, v in phases})
    return min(left, configured) if isinstance(configured, (int, float)) and configured > 0 else left


def yield_bound(bind, stream):
    """Yield from ``stream``, entering ``bind()`` around each step and leaving it before the yield.

    A consumer may drive each step in another context or between steps of another stream,
    so a generator cannot keep context variables set while it is paused.
    """
    try:
        while True:
            with bind():
                try:
                    chunk = next(stream)
                except StopIteration as stop:
                    return stop.value
            yield chunk
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            with bind():
                close()


def _close(stream):
    """Close a stream or its LiteLLM transport; an async one returns its awaitable."""
    for owner in (stream, getattr(stream, "response", None), getattr(stream, "completion_stream", None)):
        close = getattr(owner, "close", None)
        if callable(close):
            try:
                return close()
            except Exception:
                logger.debug("Closing an abandoned stream failed", exc_info=True)
                return None


def _unblock_read(stream):
    """Shut the socket under a stream, so that a read blocked in another thread returns."""
    for owner in (stream, getattr(stream, "completion_stream", None)):
        response = getattr(owner, "response", None)
        if str(getattr(response, "http_version", "")).startswith("HTTP/1"):  # HTTP/2 shares its socket
            try:
                network = response.extensions["network_stream"]
                network.get_extra_info("socket").shutdown(socket.SHUT_RDWR)
            except Exception:
                logger.debug("Could not interrupt an abandoned read", exc_info=True)


def call(check, fn, /, *args, **kwargs):
    """Return ``fn(*args, **kwargs)``, but raise as soon as ``check`` does."""
    check()
    box, done, left, context = {}, threading.Event(), threading.Event(), contextvars.copy_context()
    context.run(_left.set, left)

    def work():
        try:
            box["result"] = context.run(fn, *args, **kwargs)
        except BaseException as error:  # noqa: BLE001 - raised on the caller's thread
            box["error"] = error
        done.set()
        if left.is_set():
            _close(box.get("result"))

    threading.Thread(target=work, daemon=True, name="turn-step").start()
    try:
        while not done.wait(_POLL_SECONDS):
            check()
        check()  # an answer, or an error, that came after the limit is the limit
    except BaseException:
        left.set()
        if done.is_set():
            _close(box.get("result"))
        raise
    if "error" in box:
        raise box["error"]
    return box["result"]


def sleep(check, seconds):
    """Sleep, but raise as soon as ``check`` does. Needs no thread."""
    check()
    while seconds > 0:
        time.sleep(min(seconds, _POLL_SECONDS))
        seconds -= _POLL_SECONDS
        check()


async def _aclose(stream):
    """Close an async stream. LiteLLM's ``close()`` does not reach the connection, its ``aclose()`` does."""
    try:
        aclose = getattr(stream, "aclose", None)
        closing = aclose() if callable(aclose) else _close(stream)
        if hasattr(closing, "__await__"):
            await closing
    except Exception:
        logger.debug("Closing an abandoned stream failed", exc_info=True)


async def _abandon(task):
    """Wait for a cancelled ``task``; close the stream it returned if it finished anyway."""
    await asyncio.wait({task})
    if not task.cancelled() and task.exception() is None:
        await _aclose(task.result())


_finishing = set()  # asyncio itself holds its tasks only weakly


def _finish_alone(task, late):
    """Let a request end without its turn, and hand its reply to ``late``."""
    def ended(_):
        _finishing.discard(task)
        if not task.cancelled() and task.exception() is None and task.result() is not None:
            try:
                late(task.result())
            except Exception:  # such as a budget that this reply used up: nobody is left to tell
                logger.debug("A late reply was not taken", exc_info=True)

    _finishing.add(task)
    task.add_done_callback(ended)


async def _usage_of_rest(stream, chunks, step):
    """Read an async stream to its end; return what carries its usage, a chunk or a Responses reply."""
    found = None
    try:
        while True:
            chunk = await step
            for reply in (chunk, getattr(chunk, "response", None)):
                found = reply if getattr(reply, "usage", None) else found
            step = chunks.__anext__()
    except StopAsyncIteration:
        pass
    except Exception:  # what came before it is still billed
        logger.debug("Reading an abandoned stream failed", exc_info=True)
    finally:
        await _aclose(stream)
    return found


def _read_alone(late, stream, chunks=None, step=None):
    """Like :func:`_finish_alone`, for a stream. ``step`` is a read of its ``chunks`` that has begun."""
    chunks = chunks or stream.__aiter__()
    _finish_alone(asyncio.ensure_future(_usage_of_rest(stream, chunks, step or chunks.__anext__())), late)


async def acall(check, awaitable, late=None):
    """Await ``awaitable``, but cancel it and raise as soon as ``check`` does.

    With ``late``, a request already on its way is not cancelled: ``late`` gets its reply.
    """
    left = threading.Event()  # for a thread that the task waits for: cancelling does not reach it
    bound = _left.set(left)
    try:
        task = asyncio.ensure_future(awaitable)
    finally:
        _left.reset(bound)
    sent = False
    try:
        check()
        sent = True
        while not (await asyncio.wait({task}, timeout=_POLL_SECONDS))[0]:
            check()
        check()  # an answer that came after the limit is the limit
    except BaseException:
        left.set()
        if sent and late is not None:
            _finish_alone(task, late)
            raise
        task.cancel()
        # A second cancel ends this wait, not the clean-up.
        await asyncio.wait({asyncio.ensure_future(_abandon(task))}, timeout=1)
        raise
    return task.result()


async def wait_for(coroutine, timeout):
    """``asyncio.wait_for()`` as Python 3.12 has it, also on older versions.

    They lose a cancel that comes as the work ends, and the context variables it sets.
    """
    if sys.version_info >= (3, 12):
        return await asyncio.wait_for(coroutine, timeout)
    from ..hooks.middleware import _keep_changes

    before, after = contextvars.copy_context(), []

    async def run():
        try:
            return await coroutine
        finally:
            after.append(contextvars.copy_context())

    task = asyncio.ensure_future(run())
    try:
        if not (await asyncio.wait({task}, timeout=timeout))[0]:
            task.cancel()
            await asyncio.wait({task})
            if task.cancelled():  # else it still ended with an answer or an error of its own
                raise asyncio.TimeoutError
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.wait({task})
        if after:
            _keep_changes(after[0], before)


class _Reader:
    """The daemon thread that reads one synchronous stream, a chunk each time it is asked."""

    def __init__(self, stream):
        self.stream, self.reading, self.closed, self.last = stream, False, False, False
        self._asks, self._answers = queue.SimpleQueue(), queue.SimpleQueue()
        self._thread = threading.Thread(target=self._work, daemon=True, name="turn-step")
        self._thread.start()

    def _work(self):
        chunks = None
        while not self.last and (context := self._asks.get()) is not None:
            try:
                if chunks is None:
                    chunks = context.run(iter, self.stream)
                answer = context.run(next, chunks, _END), None
            except BaseException as error:  # noqa: BLE001 - raised on the caller's thread
                answer = None, error
            self.last = answer[0] is _END or answer[1] is not None
            self.reading = False
            self._answers.put(answer)
        if self.closed:
            _close(self.stream)

    def next(self, check):
        self.reading = True
        self._asks.put(contextvars.copy_context())
        while True:
            try:
                return self._answers.get(timeout=_POLL_SECONDS)
            except queue.Empty:
                check()

    def close(self):
        """Close the stream on the thread that read it: what it holds may be bound to that thread."""
        self.closed = True
        self._asks.put(None)
        if self.reading:
            _unblock_read(self.stream)
        elif self.last or sys.is_finalizing():  # that thread has ended
            _close(self.stream)
        elif self._thread is not threading.current_thread():  # it is if garbage collection ran there
            self._thread.join(1)


async def aopen(check, awaitable, stream, late=None):
    """Await a provider request as :func:`acall` does; if it is for a ``stream``, limit that too."""
    if not stream:
        return await acall(check, awaitable, late)
    return LimitedStream(check, await acall(check, awaitable, late and partial(_read_alone, late)), late)


class LimitedStream:
    """A provider stream whose every read obeys ``check``. ``late``: see :func:`acall`; for an async one."""

    def __init__(self, check, stream, late=None):
        self._check, self._stream, self._late = check, stream, late
        self._it = self._reader = None
        self._ended = False

    def __iter__(self):
        return self

    def __next__(self):
        if self._ended:
            raise StopIteration
        try:
            self._check()
            if self._reader is None:
                self._reader = _Reader(self._stream)
            chunk, error = self._reader.next(self._check)
            self._check()  # a read that ended after the limit is the limit
            if error is not None:
                raise error
        except BaseException:
            self.close()
            raise
        if chunk is _END:
            self._ended = True
            raise StopIteration
        return chunk

    def close(self):
        """Close the stream. An asynchronous one returns its awaitable."""
        self._ended = True
        return _close(self._stream) if self._reader is None else self._reader.close()

    def __del__(self):
        if self._reader is not None and not self._ended:
            self._reader.close()

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._ended:
            raise StopAsyncIteration
        if self._it is None:
            self._it = self._stream.__aiter__()
        step = self._it.__anext__()
        if self._late is not None:
            step = asyncio.ensure_future(step)
        try:
            return await acall(self._check, step if self._late is None else asyncio.shield(step))
        except StopAsyncIteration:
            self._ended = True
            raise
        except BaseException:
            self._ended = True
            if self._late is not None:
                _read_alone(self._late, self._stream, self._it, step)
                self._stream = ()  # closing this one no longer closes the connection
                raise
            # A second cancel ends this wait, not the closing.
            await asyncio.wait({asyncio.ensure_future(_aclose(self._stream))}, timeout=1)
            raise

    def __getattr__(self, name):
        return getattr(self._stream, name)
