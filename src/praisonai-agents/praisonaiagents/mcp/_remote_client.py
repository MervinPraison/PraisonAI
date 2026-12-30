"""Shared connection handling of the remote MCP clients (HTTP-stream, SSE, WebSocket)."""

import asyncio
from concurrent.futures import CancelledError, Future, TimeoutError as FutureTimeoutError
import sys
import threading
import time
import weakref

from ..trace.redact import redact_string
from .._logging import get_logger
from .mcp_schema_utils import get_running_loop_or_none, rebind_remote_tools
from .mcp_utils import wait_for_mcp_startup

logger = get_logger("mcp-remote")


class ReconnectingClient:
    """Replaces a lost session, so the tools an agent already holds work again.

    A subclass opens the new session in ``_reopen`` and closes one that is no
    longer wanted in ``_discard``.
    """

    _LABEL = "remote"
    _MAX_RECONNECT_ATTEMPTS = 3
    _RECONNECT_PAUSE = 60.0

    def _init_reconnect(self, url: str) -> None:
        self._reconnect_url = url
        self._closed = False
        self.generation = 0
        self._reconnect_lock = threading.Lock()
        self._consecutive_reconnect_failures = 0
        self._last_reconnect_failure = 0.0

    def _reopen(self):
        """Close the dead session, open a new one and return the server's tool list."""
        raise NotImplementedError

    def _discard(self) -> None:
        """Close a session that was opened while the client was being closed."""
        raise NotImplementedError

    def reconnect(self, generation: int) -> bool:
        """Replace a dead session and update the existing tool wrappers in place.

        *generation* is the one the failed call was made on, so callers that
        fail together reconnect once. After ``_MAX_RECONNECT_ATTEMPTS`` failures
        in a row the server is tried at most once per ``_RECONNECT_PAUSE`` seconds.
        """
        with self._reconnect_lock:
            if self._closed:
                return False
            if self.generation != generation:
                return True
            if (self._consecutive_reconnect_failures >= self._MAX_RECONNECT_ATTEMPTS
                    and time.monotonic() - self._last_reconnect_failure < self._RECONNECT_PAUSE):
                return False
            url = redact_string(self._reconnect_url)
            logger.warning("%s MCP session lost (%s); reconnecting", self._LABEL, url)
            try:
                tools_data = self._reopen()
            except Exception as exc:
                self._consecutive_reconnect_failures += 1
                self._last_reconnect_failure = time.monotonic()
                logger.error(
                    "%s MCP reconnect to %s failed: %s", self._LABEL, url,
                    redact_string(str(exc) or type(exc).__name__),
                )
                return False
            if self._closed:  # close() saw only the old session
                self._discard()
                return False
            rebind_remote_tools(self.tools, self.session, self._loop, tools_data)
            self.generation += 1
            self._consecutive_reconnect_failures = 0
            return True


class LifecycleClient(ReconnectingClient):
    """Holds the SDK's contexts open in one task, as AnyIO wants them left in the task that entered them.

    A subclass enters them in ``_async_initialize``.
    """

    def _start_lifecycle(self, *, reconnecting: bool = False):
        """Launch a lifecycle task on ``self._loop`` and wait for initialization."""
        loop = self._loop
        if not loop.is_running():
            def run_event_loop():
                asyncio.set_event_loop(loop)
                loop.run_forever()

            self.loop_thread = threading.Thread(target=run_event_loop, daemon=True)
            self.loop_thread.start()

        ready = Future()
        close_event = asyncio.Event()
        self._close_event = close_event
        lifecycle = asyncio.run_coroutine_threadsafe(
            self._run_lifecycle(ready, close_event, reconnecting=reconnecting), loop
        )
        self._lifecycle = lifecycle
        try:
            return wait_for_mcp_startup(ready, self.timeout)
        except BaseException:
            if not ready.done() or ready.cancelled():
                lifecycle.cancel()
            else:
                self._signal_lifecycle()
            raise

    def _signal_lifecycle(self):
        """Ask the active lifecycle task to end; return it, or ``None`` when there is nothing to wait for."""
        loop = getattr(self, "_loop", None)
        lifecycle = getattr(self, "_lifecycle", None)
        if lifecycle is None or lifecycle.done() or loop is None or loop.is_closed() or sys.is_finalizing():
            return None
        try:
            loop.call_soon_threadsafe(self._close_event.set)
        except RuntimeError:  # Loop closed concurrently.
            return None
        return lifecycle

    def _wait_for_lifecycle(self, lifecycle, timeout: float = 5) -> None:
        if lifecycle is None or get_running_loop_or_none() is not None or not self._loop.is_running():
            return
        try:
            lifecycle.result(timeout=timeout)
        except CancelledError:
            logger.debug("%s MCP: teardown task was cancelled", self._LABEL)
        except FutureTimeoutError:
            logger.debug("%s MCP: teardown continues after close timed out", self._LABEL)

    def _reopen(self):
        self._wait_for_lifecycle(self._signal_lifecycle(), min(5, self.timeout))
        return self._start_lifecycle(reconnecting=True)

    def _discard(self) -> None:
        self._signal_lifecycle()

    async def _run_lifecycle(self, ready, close_event, *, reconnecting: bool = False):
        """Enter and exit MCP's AnyIO contexts in the same task."""
        try:
            result = await self._async_initialize(reconnecting=reconnecting)
        except BaseException as error:
            await self._cleanup_contexts()
            if ready.set_running_or_notify_cancel():
                ready.set_exception(error)
            return

        client_ref = weakref.ref(self)
        exit_contexts = type(self)._exit_contexts
        contexts = self._session_context, self._streams_context
        del self  # The task must not keep the client alive until signalled.
        try:
            if ready.set_running_or_notify_cancel():
                ready.set_result(result)
                del ready, result  # The tools lead back to the client.
                await close_event.wait()
        finally:
            client = client_ref()
            if client is None:
                await exit_contexts(*contexts)
            else:
                await client._cleanup_contexts()

    async def _cleanup_contexts(self):
        """Exit any entered SDK contexts, tolerating partial initialization."""
        contexts = getattr(self, "_session_context", None), getattr(self, "_streams_context", None)
        self._session_context = self._streams_context = self.session = None
        await self._exit_contexts(*contexts)

    @staticmethod
    async def _exit_contexts(session_context, streams_context):
        for label, context in (("session", session_context), ("streams", streams_context)):
            if context is None:
                continue
            try:
                await context.__aexit__(None, None, None)
            except (Exception, asyncio.CancelledError):
                # A cancelled start can raise here again; the next context must still be left.
                logger.debug("MCP: %s context exit failed", label, exc_info=True)

    def _signal_close(self):
        self._closed = True
        return self._signal_lifecycle()

    async def aclose(self):
        """Async cleanup method to close all resources."""
        lifecycle = self._signal_close()
        if lifecycle is not None:
            await asyncio.shield(asyncio.wrap_future(lifecycle))

    def close(self):
        """Signal teardown and wait briefly when called from synchronous code."""
        self._wait_for_lifecycle(self._signal_close())

    def _force_cleanup(self):
        """Signal teardown without waiting from finalizers."""
        self._signal_close()
