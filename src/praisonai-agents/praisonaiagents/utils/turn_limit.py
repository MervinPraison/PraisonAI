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
import threading
import time

from praisonaiagents._logging import get_logger

logger = get_logger(__name__)

# ``time.monotonic()`` at which work started in this context must have stopped.
run_deadline = contextvars.ContextVar("praisonai_run_deadline", default=None)

_POLL_SECONDS = 0.05
_END = object()


def time_left(token=None):
    """Seconds until ``token``'s deadline, or this context's; None without a limit."""
    deadline = run_deadline.get() if token is None else getattr(token, "deadline", None)
    return max(0.0, deadline - time.monotonic()) if isinstance(deadline, (int, float)) else None


def tool_limit(configured):
    """The tool timeout to use: the configured one, or the turn's time left if shorter."""
    left = time_left()
    if left is None:
        return configured
    left = round(left, 3) or 0.001  # 0 would mean "no timeout"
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
    box, done, context = {}, threading.Event(), contextvars.copy_context()

    def work():
        try:
            box["result"] = context.run(fn, *args, **kwargs)
        except BaseException as error:  # noqa: BLE001 - raised on the caller's thread
            box["error"] = error
        done.set()
        if "left" in box:
            _close(box.get("result"))

    threading.Thread(target=work, daemon=True, name="turn-step").start()
    try:
        while not done.wait(_POLL_SECONDS):
            check()
    except BaseException:
        box["left"] = True
        if done.is_set():
            _close(box.get("result"))
        raise
    if "error" in box:
        check()  # a request cut by the limit is the limit, not a provider error
        raise box["error"]
    return box["result"]


async def acall(check, awaitable):
    """Await ``awaitable``, but cancel it and raise as soon as ``check`` does."""
    task = asyncio.ensure_future(awaitable)
    try:
        check()
        while not (await asyncio.wait({task}, timeout=_POLL_SECONDS))[0]:
            check()
    except BaseException:
        task.cancel()
        await asyncio.wait({task}, timeout=1)
        raise
    return task.result()


class _Reader:
    """The daemon thread that reads one synchronous stream, a chunk each time it is asked."""

    def __init__(self, stream):
        self.stream, self.reading, self.closed = stream, False, False
        self._asks, self._answers = queue.SimpleQueue(), queue.SimpleQueue()
        threading.Thread(target=self._work, daemon=True, name="turn-step").start()

    def _work(self):
        chunks, last = None, False
        while not last and (context := self._asks.get()) is not None:
            try:
                if chunks is None:
                    chunks = context.run(iter, self.stream)
                answer = context.run(next, chunks, _END), None
            except BaseException as error:  # noqa: BLE001 - raised on the caller's thread
                answer = None, error
            last = answer[0] is _END or answer[1] is not None
            self.reading = False
            self._answers.put(answer)
            if self.closed:
                _close(self.stream)
                return

    def next(self, check):
        self.reading = True
        self._asks.put(contextvars.copy_context())
        while True:
            try:
                return self._answers.get(timeout=_POLL_SECONDS)
            except queue.Empty:
                check()

    def close(self):
        """Close the stream; the reader thread does it if a read is still running."""
        self.closed = True
        self._asks.put(None)
        if self.reading:
            _unblock_read(self.stream)
        else:
            _close(self.stream)


class LimitedStream:
    """A provider stream whose every read obeys ``check``."""

    def __init__(self, check, stream):
        self._check, self._stream = check, stream
        self._it = self._reader = None
        self._ended = False

    def __iter__(self):
        return self

    def __next__(self):
        if self._ended:
            raise StopIteration
        self._check()
        if self._reader is None:
            self._reader = _Reader(self._stream)
        try:
            chunk, error = self._reader.next(self._check)
        except BaseException:
            self._ended = True
            self._reader.close()
            raise
        if error is None and chunk is not _END:
            return chunk
        self._ended = True
        if error is None:
            raise StopIteration
        self._check()  # a read cut by the limit is the limit, not a provider error
        raise error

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
        try:
            return await acall(self._check, self._it.__anext__())
        except StopAsyncIteration:
            self._ended = True
            raise
        except BaseException:
            self._ended = True
            # A second cancel ends this wait, not the closing.
            await asyncio.wait({asyncio.ensure_future(self._aclose())}, timeout=1)
            raise

    async def _aclose(self):
        try:
            closing = _close(self._stream)
            if hasattr(closing, "__await__"):
                await closing
        except Exception:
            logger.debug("Closing an abandoned stream failed", exc_info=True)

    def __getattr__(self, name):
        return getattr(self._stream, name)
