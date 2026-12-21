"""
Async bridge module - single source of truth for running coroutines synchronously.

This module provides a safe way to run async functions from sync contexts,
handling nested event loop scenarios without creating a new event loop
on every call (which is expensive and breaks multi-agent workflows).
"""
import asyncio
import atexit
import contextlib
import contextvars
import enum
import inspect
import logging
import os
import threading
import weakref
import concurrent.futures
from concurrent.futures import CancelledError as FutureCancelledError, Future
from typing import Any, Awaitable, Iterator, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class _Unset:
    """Sentinel for an *omitted* timeout argument.

    Distinguishes "caller did not pass a timeout" (resolve the configured
    default via :func:`_default_timeout`) from an explicit ``timeout=None``
    (an intentional request for an *unbounded* wait). The scheduler bridges
    (``integration/bridges/schedules_runner.py``, ``cli/commands/schedule.py``)
    rely on the latter so a long-running claimed job is never cancelled after
    the 300s default.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debug aid only
        return "<unset>"


_UNSET = _Unset()


def _resolve_timeout(timeout: "float | None | _Unset") -> Optional[float]:
    """Map an omitted timeout to the configured default, preserving explicit None.

    - ``_UNSET`` (argument omitted) → :func:`_default_timeout` (e.g. 300s).
    - explicit ``None`` → ``None`` (unbounded wait; caller opted in).
    - a number → itself.
    """
    if isinstance(timeout, _Unset):
        return _default_timeout()
    return timeout


def _default_timeout() -> float:
    """Resolve the default run_sync timeout lazily, per call.

    Read at call time (not import time) so a malformed ``PRAISONAI_RUN_SYNC_TIMEOUT``
    cannot crash ``import praisonai`` with an unrelated ``ValueError``, and so a
    value set after import (dotenv loaded late, per-request reconfig) is honoured.
    Falls back to 300s on a malformed value.
    """
    raw = os.environ.get("PRAISONAI_RUN_SYNC_TIMEOUT", "300")
    try:
        return float(raw)
    except ValueError:
        return 300.0

class AsyncBridge:
    """Per-instance async runner. The module-level `run_sync()` keeps the
    historical shared default; embedders/services should construct their own."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        # Permanently-closed flag. Set by ``shutdown(permanent=True)`` for
        # scope-owned bridges so a leaked context (e.g. an ``asyncio.Task`` that
        # copied the ContextVar inside a ``scoped_bridge`` block) cannot silently
        # resurrect an orphaned loop+thread after the scope exits. The shared
        # default is never marked permanent so its only teardown is the atexit
        # hook at process exit.
        self._closed = False
        # Identity of the thread currently holding ``self._lock``. Set under the
        # lock by ``get()``/``submit()`` so ``_spawn_locked()`` can verify the
        # *caller* (not merely *someone*) owns the lock.
        self._lock_owner: int | None = None
        # The shared default registers its atexit teardown lazily, on first use,
        # so a bare ``import praisonai`` installs no process-wide hook.
        self._atexit_registered = False

    def _spawn_locked(self) -> asyncio.AbstractEventLoop:
        """Create the loop+thread; caller must hold ``self._lock``.

        The thread is marked ``daemon=True`` so that short-lived scripts
        (e.g. CLI commands, smoke tests) exit cleanly without waiting on
        the background loop to be shut down explicitly. Long-running
        server processes should call :meth:`shutdown` explicitly to cancel
        in-flight tasks before process exit.
        """
        # Enforce the "caller must hold the lock" contract. We compare the
        # recorded lock owner against the current thread so the check detects
        # both an unlocked lock *and* a lock held by a different thread (a bare
        # non-blocking acquire could only prove the lock was free for *anyone*).
        if self._lock_owner != threading.get_ident():
            raise AssertionError(
                "_spawn_locked() must be called while holding self._lock"
            )
        # Refuse to resurrect a permanently-closed (scope-owned) bridge. This
        # guards the case where a context copied inside ``scoped_bridge`` outlives
        # the ``with`` block and later tries to run work through the now-shut-down
        # bridge: instead of silently starting an orphaned loop+thread that no
        # scope or atexit hook owns, fail loudly.
        if self._closed:
            raise RuntimeError(
                "AsyncBridge has been shut down and cannot be reused; "
                "this usually means a context outlived its scoped_bridge() block"
            )
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(
                target=self._loop.run_forever,
                name="praisonai-async",
                daemon=True,
            )
            self._thread.start()
            # Register the process-exit teardown lazily and only for the shared
            # default. Doing it here (first real use) rather than at import keeps
            # ``import praisonai`` free of an unrequested atexit hook that would
            # compete with hosts like Django/Airflow/Streamlit for shutdown order.
            if not self._atexit_registered and self is globals().get("_BG"):
                atexit.register(self.shutdown)
                self._atexit_registered = True
        return self._loop

    def get(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            self._lock_owner = threading.get_ident()
            try:
                return self._spawn_locked()
            finally:
                self._lock_owner = None

    def submit(self, coro):
        """Atomically (re)spawn loop if needed and submit coro. Returns concurrent.futures.Future."""
        with self._lock:
            self._lock_owner = threading.get_ident()
            try:
                loop = self._spawn_locked()
                return asyncio.run_coroutine_threadsafe(coro, loop)
            finally:
                self._lock_owner = None

    def run_sync(
        self, coro: Awaitable[T], *, timeout: "float | None | _Unset" = _UNSET
    ) -> T:
        # Omitted → configured default; explicit ``None`` → unbounded wait.
        timeout = _resolve_timeout(timeout)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "run_sync() cannot be called from a running event loop"
            )
        fut = self.submit(coro)
        try:
            return fut.result(timeout=timeout)
        except (TimeoutError, concurrent.futures.TimeoutError) as exc:
            fut.cancel()
            try:
                fut.exception(timeout=1.0)
            except (
                TimeoutError,
                concurrent.futures.TimeoutError,
                asyncio.CancelledError,
                FutureCancelledError,
            ):
                pass
            if isinstance(exc, TimeoutError):
                raise
            # Python 3.10: concurrent.futures.TimeoutError is not the builtin
            # TimeoutError this function documents, so raise that instead.
            raise TimeoutError(
                f"run_sync() timed out after {timeout} seconds"
            ) from exc
        except BaseException:
            fut.cancel()
            raise

    def shutdown(self, timeout: float = 5.0, *, permanent: bool = False) -> None:
        """Tear down the loop+thread.

        Args:
            timeout: Seconds to wait for in-flight tasks to cancel and the
                background thread to join.
            permanent: When ``True`` the bridge is marked closed and may not be
                reused; a later ``run_sync``/``submit`` raises ``RuntimeError``
                rather than silently resurrecting an orphaned loop. Used by
                :func:`scoped_bridge` for the bridges it owns. The shared default
                is shut down with ``permanent=False`` so it never poisons callers.
        """
        # Snapshot loop and thread outside lock to avoid holding lock during wait
        with self._lock:
            if permanent:
                self._closed = True
            loop, thread = self._loop, self._thread
            if loop is None:
                return
            # Clear references immediately to prevent new submissions
            self._loop = None
            self._thread = None
        
        # Now do the actual shutdown without holding the lock
        async def _cancel_all() -> None:
            self_task = asyncio.current_task()
            tasks = [t for t in asyncio.all_tasks(loop) 
                     if not t.done() and t is not self_task]
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        
        try:
            asyncio.run_coroutine_threadsafe(_cancel_all(), loop).result(timeout)
        except concurrent.futures.TimeoutError:
            # A task ignored cancellation. Don't raise: shutdown() runs from
            # scoped_bridge's __exit__, so raising would mask the caller's error.
            logger.warning(
                "AsyncBridge: tasks ignored cancellation for %ss during shutdown",
                timeout,
            )
        finally:
            loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                thread.join(timeout)
            # Closing a still-running loop raises RuntimeError; leak the daemon
            # thread instead of corrupting the caller's error signal.
            if thread is not None and thread.is_alive():
                logger.warning("AsyncBridge: loop thread did not stop; leaving loop open")
            elif not loop.is_closed():
                loop.close()

# Backwards-compatible module-level shared default.
#
# The shared bridge's lifecycle is owned exclusively by the process (via the
# ``atexit`` hook registered on first use). It is intentionally NOT exposed as a
# public ``shutdown()`` on the module surface: in a multi-agent / multi-tenant
# process every ``run_sync()`` caller shares this single loop+thread, so allowing
# any one caller to tear it down would silently cancel in-flight work belonging
# to every other agent/session. Embedders that need explicit lifecycle control
# must construct and own their own :class:`AsyncBridge` instance and pass it via
# dependency injection.

# Single stable shared instance. It is created eagerly (cheap: no loop/thread is
# spawned until the first ``run_sync()`` call) so the reference never has to be
# rebound. Keeping the *same* object means callers that captured ``_BG`` always
# observe its live state, and only the process-exit hook tears it down.
_BG: AsyncBridge = AsyncBridge()


# Context-scoped override. When set (via :func:`scoped_bridge`), callers in that
# context — and any code they transitively invoke, including async tasks that
# copy the context — resolve to the scoped bridge instead of the shared default.
# This lets server/gateway/managed callers bind a per-session loop+thread
# without rewriting internal modules that import ``run_sync`` directly.
_bridge_var: contextvars.ContextVar[Optional[AsyncBridge]] = contextvars.ContextVar(
    "praisonai_async_bridge", default=None
)


def _default_bridge() -> AsyncBridge:
    """Resolve the active bridge: context-scoped override, else shared default."""
    scoped = _bridge_var.get()
    if scoped is not None:
        return scoped
    return _BG


def current_bridge() -> AsyncBridge:
    """Return the :class:`AsyncBridge` active in the current context.

    Returns the bridge bound by an enclosing :func:`scoped_bridge` block, or the
    process-wide shared default when no scope is active. Prefer this over reaching
    for the module-level ``_BG`` so embedders can override the bridge via
    dependency injection.
    """
    return _default_bridge()


@contextlib.contextmanager
def scoped_bridge(bridge: Optional[AsyncBridge] = None) -> Iterator[AsyncBridge]:
    """Bind a per-scope :class:`AsyncBridge` for the duration of the ``with`` block.

    Server callers (``praisonai serve``, gateway, managed agents) can isolate a
    session's sync→async work onto its own loop+thread so a stuck coroutine in one
    session does not park the shared default loop for every other session::

        with scoped_bridge() as bridge:
            run_sync(some_coro())   # uses ``bridge`` instead of the global default
            ...
        # bridge is shut down automatically on exit when created here.

    Args:
        bridge: An existing bridge to bind. When ``None`` a fresh bridge is created
            for the scope and shut down on exit. A caller-provided bridge is left
            untouched (the caller owns its lifecycle).
    """
    owns = bridge is None
    if bridge is None:
        bridge = AsyncBridge()
    token = _bridge_var.set(bridge)
    try:
        yield bridge
    finally:
        _bridge_var.reset(token)
        if owns:
            # ``permanent=True`` poisons the bridge so a context that copied the
            # ContextVar inside this block cannot resurrect it after we exit.
            bridge.shutdown(permanent=True)


@contextlib.asynccontextmanager
async def async_scoped_bridge(
    bridge: Optional[AsyncBridge] = None,
) -> "contextlib.AbstractAsyncContextManager[AsyncBridge]":
    """Async-safe sibling of :func:`scoped_bridge` for ``async def`` callers.

    Identical binding semantics to :func:`scoped_bridge`, but the teardown of a
    scope-owned bridge is offloaded to a worker thread with
    :func:`asyncio.to_thread` so the blocking :meth:`AsyncBridge.shutdown`
    (which waits up to ``timeout`` for in-flight tasks to cancel and then joins
    the background thread) never runs on the caller's event loop. Using the sync
    :func:`scoped_bridge` from inside an ``async def`` would park the loop thread
    for up to ~10s on scope exit (normal, error, or cancellation) — the exact
    "one stuck tenant stalls every other tenant" pathology this bridge exists to
    prevent (see AGENTS.md §4.5, async-safe).

    Args:
        bridge: An existing bridge to bind. When ``None`` a fresh bridge is
            created for the scope and shut down off-loop on exit. A caller-
            provided bridge is left untouched (the caller owns its lifecycle).
    """
    owns = bridge is None
    if bridge is None:
        bridge = AsyncBridge()
    token = _bridge_var.set(bridge)
    try:
        yield bridge
    finally:
        _bridge_var.reset(token)
        if owns:
            # Offload the blocking cancel+join teardown so it cannot pin the
            # caller's event loop. ``permanent=True`` poisons the bridge so a
            # context that copied the ContextVar inside this block cannot
            # resurrect it after we exit. ``asyncio.shield`` keeps the teardown
            # running to completion even when the surrounding scope is being
            # cancelled, so we neither leak the loop+thread nor block the loop.
            await asyncio.shield(
                asyncio.to_thread(bridge.shutdown, permanent=True)
            )


def _shutdown_default() -> None:
    """Private process-exit hook: tear down the shared default bridge.

    Registered with :mod:`atexit` lazily (on the shared default's first real use
    in :meth:`AsyncBridge._spawn_locked`), not at import, so a bare
    ``import praisonai`` installs no process-wide hook. This is the ONLY
    sanctioned way the shared default is shut down; it is deliberately absent
    from the public module surface so a single caller cannot terminate async
    work for the whole process. Embedders needing explicit lifecycle control own
    their own :class:`AsyncBridge` instance.
    """
    _BG.shutdown()


def run_sync(coro: Awaitable[T], *, timeout: "float | None | _Unset" = _UNSET) -> T:
    """
    Run a coroutine synchronously using the background loop.
    
    IMPORTANT: This function cannot be called from within a running event loop
    as it would cause deadlock. Use 'await coro' directly from async contexts.
    
    Args:
        coro: The coroutine to run
        timeout: Maximum time to wait for completion (seconds)
        
    Returns:
        The result of the coroutine
        
    Raises:
        RuntimeError: If called from within a running event loop
        TimeoutError: If timeout is exceeded
        Any exception raised by the coroutine
    """
    return _default_bridge().run_sync(coro, timeout=timeout)


def run_cli_coro(coro: Awaitable[T], *, timeout: "float | None | _Unset" = None) -> T:
    """Preferred entry point for CLI subcommands running a coroutine.

    Routes through the shared :class:`AsyncBridge` (via :func:`run_sync`) so
    per-loop connection pools survive across calls, any embedder-installed
    ``scoped_bridge()`` is honoured, and a fresh event loop is NOT spawned on
    every invocation. This replaces bare ``asyncio.run(...)`` at CLI leaves,
    which tears down the loop each call and breaks per-loop cached clients
    (e.g. ``httpx.AsyncClient``) with ``RuntimeError: Event loop is closed``.

    Timeout defaults to ``None`` (**unbounded**) to preserve the prior
    ``asyncio.run(...)`` semantics these leaves replaced: CLI commands own their
    own runtime (an interactive sandbox shell, a multi-artifact ``standardise``
    run, or a long background job must not be aborted by the 300s ``run_sync``
    default). Callers that want a deadline pass an explicit ``timeout=``.

    Sync context  -> :func:`run_sync` on the shared background loop.
    Async context -> ``RuntimeError``; the caller must ``await coro`` directly.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return run_sync(coro, timeout=timeout)
    with contextlib.suppress(Exception):
        coro.close()  # type: ignore[attr-defined]
    raise RuntimeError(
        "run_cli_coro() cannot be called from within a running event loop; "
        "await the coroutine directly instead."
    )


def run_sync_or_offload(
    coro: Awaitable[T],
    *,
    timeout: "float | None | _Unset" = _UNSET,
    thread_name: str = "praisonai-sync-offload",
) -> T:
    """Run ``coro`` to completion from *any* calling context.

    - Plain sync caller (no running loop): dispatches to the active
      :class:`AsyncBridge` via :func:`run_sync`, sharing its background loop and
      connection pools.
    - Called from inside a running loop (FastAPI handler, Jupyter, async test):
      by default this raises ``RuntimeError`` rather than blocking the loop,
      pointing callers at the awaitable siblings (:func:`arun_sync_or_offload`,
      ``adapter.arun``, ``praisonai.arun``). Set
      ``PRAISONAI_ALLOW_LOOP_BLOCKING=true`` to opt into the legacy behaviour
      that copies the caller's ContextVars onto a worker thread handing the
      coroutine to the SAME bridge (never a fresh ``asyncio.new_event_loop()``)
      and joins it — which pins the loop for up to ``timeout`` seconds.

    Callers who *know* they are on a sync-only path should use :func:`run_sync`
    (it fails loudly inside a loop). Async callers should ``await``
    :func:`arun_sync_or_offload`, which never blocks the loop.
    """
    # Omitted → configured default; explicit ``None`` → unbounded wait.
    timeout = _resolve_timeout(timeout)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return run_sync(coro, timeout=timeout)

    # Strict path (default): never block a running event loop. Joining the
    # worker thread from the loop thread pins the loop for up to ``timeout``
    # seconds — exactly the "async-safe" pathology this project forbids. Steer
    # callers to the awaitable siblings that never block the loop.
    if os.environ.get("PRAISONAI_ALLOW_LOOP_BLOCKING", "").lower() not in (
        "1",
        "true",
    ):
        # Close the coroutine we are refusing to run so it does not leak as a
        # "coroutine was never awaited" warning.
        with contextlib.suppress(Exception):
            coro.close()  # type: ignore[attr-defined]
        raise RuntimeError(
            "run_sync_or_offload() would block the running event loop for up to "
            f"{timeout}s. From an async context, await one of:\n"
            "  - praisonai.arun(...)\n"
            "  - adapter.arun(...)\n"
            "  - praisonai._async_bridge.arun_sync_or_offload(coro)\n"
            "Set PRAISONAI_ALLOW_LOOP_BLOCKING=true to opt into the legacy "
            "blocking behaviour."
        )

    result: list[T] = []
    error: list[BaseException] = []
    # Submit on the caller thread (as AsyncBridge.run_sync does) so a Future
    # always exists before the join window opens: if the worker join times out
    # we can always cancel the async work instead of leaving it running on the
    # shared bridge loop. The Task inherits the caller's ContextVars.
    try:
        fut = _default_bridge().submit(coro)
    except BaseException:
        with contextlib.suppress(Exception):
            coro.close()  # type: ignore[attr-defined]
        raise

    def _runner() -> None:
        try:
            result.append(fut.result(timeout=timeout))
        except BaseException as e:  # noqa: BLE001 - re-raised on caller thread
            fut.cancel()
            error.append(e)

    thread = threading.Thread(
        target=contextvars.copy_context().run,
        args=(_runner,),
        name=thread_name,
    )
    thread.start()
    # Bound the join so a stuck coroutine cannot pin the caller — which, when
    # the caller *is* the event-loop thread, means it cannot pin the loop past
    # ``timeout``. The worker itself already enforces ``timeout`` on the coro; the
    # small grace margin covers thread hand-off/teardown so we do not spuriously
    # time out before the worker records its own error. If the worker is still
    # alive past the grace window we cancel the in-flight future ourselves so the
    # async work stops instead of lingering on the bridge loop.
    if timeout is not None:
        thread.join(timeout + 1.0)
        if thread.is_alive():
            fut.cancel()
            raise TimeoutError(
                f"run_sync_or_offload() worker did not complete within {timeout}s"
            )
    else:
        thread.join()
    if error:
        raise error[0]
    return result[0]


async def arun_sync_or_offload(
    coro: Awaitable[T],
    *,
    timeout: "float | None | _Unset" = _UNSET,
) -> T:
    """Awaitable sibling of :func:`run_sync_or_offload` for async callers.

    Submits ``coro`` to the active :class:`AsyncBridge` and awaits the result
    without blocking the running event loop. Async callers (FastAPI/Starlette
    handlers, Jupyter cells, async tests) should ``await`` this instead of
    calling the sync helper, which would otherwise park the loop thread until
    the coroutine completes.

    The coroutine runs on the shared background bridge loop (never a fresh
    ``asyncio.new_event_loop()``), so a caller-installed :func:`scoped_bridge`
    binding still wins and per-loop connection pools are preserved.
    """
    # Omitted → configured default; explicit ``None`` → unbounded wait
    # (``asyncio.wait_for(..., timeout=None)`` waits indefinitely).
    timeout = _resolve_timeout(timeout)
    fut = _default_bridge().submit(coro)
    wrapped = asyncio.wrap_future(fut)
    try:
        return await asyncio.wait_for(wrapped, timeout=timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        fut.cancel()
        raise


class DispatchKind(str, enum.Enum):
    """How a sync caller consumes the result of a (possibly async) store op.

    Making read-vs-write intent explicit at the *call site* removes the need for
    a name-string allow-list (the old ``_READ_OPS`` frozenset) that silently
    dropped a new read-shaped method's return value under a running loop.
    """

    READ = "read"    #: caller consumes the returned value (never fire-and-forget)
    WRITE = "write"  #: caller only cares that it eventually completes


def dispatch_maybe_awaitable(
    value: Any,
    *,
    kind: DispatchKind,
    tracker: "weakref.WeakSet | None" = None,
    tracker_lock: "threading.Lock | None" = None,
    op_name: str = "op",
) -> Any:
    """Single owner of "a sync call may return a coroutine; run it correctly".

    This consolidates the submit/track/callback scaffolding that lifecycle hooks
    would otherwise hand-roll per op. Behaviour:

    - **Not awaitable**: returned as-is.
    - **No running loop**: block on the shared bridge via :func:`run_sync`.
    - **Running loop + READ**: route through :func:`run_sync_or_offload`, which
      returns the value on a sync path and fails loudly inside a loop instead of
      corrupting a read-modify-write with a silent ``None``.
    - **Running loop + WRITE**: submit to the active bridge as tracked
      fire-and-forget (uuid-keyed store writes are idempotent, so completing them
      slightly later is safe), attach a warning done-callback, and return
      ``None``.

    Args:
        value: The result of calling the store method (may be a coroutine).
        kind: :class:`DispatchKind.READ` or :class:`DispatchKind.WRITE`.
        tracker: Optional ``WeakSet`` of in-flight futures so a ``close()`` path
            can flush them; only used on the running-loop WRITE branch.
        tracker_lock: Lock guarding ``tracker``.
        op_name: Human-readable op name for log/thread naming.
    """
    if not inspect.isawaitable(value):
        return value

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return run_sync(value)

    if kind is DispatchKind.READ:
        return run_sync_or_offload(value, thread_name=f"praisonai-db-read-{op_name}")

    fut = current_bridge().submit(value)
    if tracker is not None and tracker_lock is not None:
        with tracker_lock:
            tracker.add(fut)

    def _on_done(f, name=op_name):
        try:
            f.result()
        except Exception:
            logger.warning("Deferred %s failed", name, exc_info=True)

    fut.add_done_callback(_on_done)
    return None
