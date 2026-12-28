"""
Background Runner for PraisonAI Agents.

Manages background task execution.
"""

import asyncio
import threading
from weakref import ref
from contextlib import asynccontextmanager, nullcontext
from functools import partial, wraps
from praisonaiagents._logging import get_logger
from typing import Optional, List, Dict, Any, Callable, Iterable, Union
from datetime import datetime

from .task import BackgroundTask, TaskStatus, _new_task_id
from .config import BackgroundConfig

logger = get_logger(__name__)

_TASK_ID_SPACE = 1 << 32
_CANCEL_GRACE_SECONDS = 1.0


def _safe_on_complete(
    on_complete: Optional[Callable[["BackgroundTask"], None]],
    task: "BackgroundTask",
) -> None:
    """Invoke ``on_complete`` for a terminal task, swallowing callback errors.

    Shared by every terminal branch (success, failure, timeout, cancellation)
    so the completion contract holds regardless of how the task ended.
    """
    if on_complete is None:
        return
    try:
        on_complete(task)
    except Exception as cb_error:
        logger.warning(f"on_complete callback error: {cb_error}")


def _signal_stop(task: "BackgroundTask") -> None:
    """Tell a still-running worker thread to stop at its next step boundary.

    A thread cannot be cancelled, so cancel/timeout only end the awaiting
    coroutine. SDK agents observe the stop in their existing per-turn
    cancellation checks.
    """
    stop = getattr(task, "_stop_signal", None)
    if stop is not None:
        stop.set()


def _post_to_loop(loop, callback, *args):
    try:
        loop.call_soon_threadsafe(callback, *args)
    except RuntimeError:
        if not loop.is_closed():
            raise


async def _join_tasks(tasks: List[BackgroundTask], *, cancel: bool = False) -> bool:
    """Wait for the batch, returning False if a pending task's loop stopped."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _CANCEL_GRACE_SECONDS if cancel else None
    local, remote, registered = [], [], []
    changed = asyncio.Event()
    # The owner may stop before it can detach a waiter.
    observer_ref, changed_ref = ref(loop), ref(changed)

    def notify(_):
        observer, event = observer_ref(), changed_ref()
        if observer is not None and event is not None:
            _post_to_loop(observer, event.set)

    stopped = False
    try:
        for task in tasks:
            future = task._future
            if future is None or (future.done() and task.is_completed):
                continue
            owner = future.get_loop()
            if owner is loop:
                if cancel:
                    task._cancel_execution_once()
                local.append(future)
                continue
            remote.append(task)
            if owner.is_running():
                _post_to_loop(owner, future.add_done_callback, notify)
                registered.append(future)
                if cancel:
                    _post_to_loop(owner, task._cancel_execution_once)

        # Completion wakes us immediately. A stopped loop cannot send that signal.
        waiting = remote
        while waiting:
            pending = [t for t in waiting if not t._future.done() or not t.is_completed]
            waiting = [t for t in pending if t._future.get_loop().is_running()]
            stopped = stopped or len(waiting) != len(pending)
            if stopped and not cancel:
                return False
            interval = 0.1 if deadline is None else min(0.1, deadline - loop.time())
            if not waiting or interval <= 0:
                break
            changed.clear()
            try:
                await asyncio.wait_for(changed.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass
    finally:
        for future in registered:
            if not future.done():
                _post_to_loop(future.get_loop(), future.remove_done_callback, notify)
    if local:
        # A pre-start cancellation publishes its status in a done callback.
        await asyncio.wait(local, timeout=None if deadline is None else max(0, deadline - loop.time()))
    return not stopped


class BackgroundRunner:
    """
    Manages background task execution.
    
    Provides:
    - Task submission and queuing
    - Concurrent execution management
    - Progress monitoring
    - Task cancellation
    
    Example:
        runner = BackgroundRunner()
        
        # Submit a task
        task = await runner.submit(
            func=my_agent.start,
            args=("Research AI trends",),
            name="research_task"
        )
        
        # Check status
        print(task.status)
        
        # Wait for result
        result = await task.wait()
    """
    
    def __init__(self, config: Optional[BackgroundConfig] = None):
        """
        Initialize the background runner.
        
        Args:
            config: Configuration for background execution
        """
        self.config = config or BackgroundConfig()
        self._tasks: Dict[str, BackgroundTask] = {}
        # Short IDs are scoped to this runner. Advance through the whole format
        # once so cleared IDs cannot alias later tasks without retaining tombstones.
        self._task_id_seed = int(_new_task_id(), 16)
        self._issued_task_ids = 0
        # Guards every read/write of ``_tasks``. This runner is a process-wide
        # singleton (``get_background_runner``) whose sync wrappers insert on a
        # separate background-loop thread via ``run_coroutine_threadsafe`` while
        # other surfaces read/mutate the dict on their own thread; without this
        # a concurrent insert + iterate/delete can raise
        # ``RuntimeError: dictionary changed size during iteration``.
        self._tasks_lock: threading.Lock = threading.Lock()
        # Loop-neutral cap (shared with ConcurrencyRegistry); avoids asyncio.Semaphore
        # binding to the first event loop that waits on it (#7976).
        from ..agent.concurrency import _DynamicLimiter

        self._limiter = _DynamicLimiter(self.config.max_concurrent_tasks)
        self._running = False
        self._cleanup_task: Optional[asyncio.Task] = None

    @asynccontextmanager
    async def _slot(self):
        """Hold one runner-wide execution slot (safe across loops and threads)."""
        while not self._limiter.acquire(blocking=False):
            await asyncio.sleep(0.02)
        try:
            yield
        finally:
            self._limiter.release()

    def _evict_expired(self) -> None:
        """Drop completed tasks older than ``cleanup_delay`` (caller holds lock)."""
        if not self.config.auto_cleanup:
            return
        now = datetime.now()
        expired = [
            task_id
            for task_id, task in self._tasks.items()
            if task.is_completed
            and task.completed_at is not None
            and (now - task.completed_at).total_seconds() >= self.config.cleanup_delay
        ]
        for task_id in expired:
            del self._tasks[task_id]
    
    @property
    def tasks(self) -> List[BackgroundTask]:
        """Get all tasks."""
        with self._tasks_lock:
            return list(self._tasks.values())
    
    @property
    def running_tasks(self) -> List[BackgroundTask]:
        """Get currently running tasks."""
        with self._tasks_lock:
            return [t for t in self._tasks.values() if t.is_running]
    
    @property
    def pending_tasks(self) -> List[BackgroundTask]:
        """Get pending tasks."""
        with self._tasks_lock:
            return [t for t in self._tasks.values() if t.status == TaskStatus.PENDING]
    
    async def submit(
        self,
        func: Callable,
        args: tuple = (),
        kwargs: Optional[Dict[str, Any]] = None,
        name: Optional[str] = None,
        timeout: Optional[float] = None,
        on_complete: Optional[Callable[[BackgroundTask], None]] = None,
        on_progress: Optional[Callable[[BackgroundTask], None]] = None
    ) -> BackgroundTask:
        """
        Submit a task for background execution.
        
        Args:
            func: Function to execute (can be sync or async)
            args: Positional arguments for the function
            kwargs: Keyword arguments for the function
            name: Optional task name
            timeout: Optional timeout in seconds
            on_complete: Callback when task completes
            on_progress: Callback for progress updates
            
        Returns:
            BackgroundTask object for tracking
        """
        kwargs = kwargs or {}
        
        func_name = func.__name__
        with self._tasks_lock:
            self._evict_expired()
            if self._issued_task_ids == _TASK_ID_SPACE:
                from ..errors import PraisonAIError

                raise PraisonAIError("Background task ID space exhausted")
            task_id = (self._task_id_seed + self._issued_task_ids) % _TASK_ID_SPACE
            task = BackgroundTask(
                id=f"{task_id:08x}",
                name=name or func_name,
                metadata={
                    "func_name": func_name,
                    "timeout": timeout or self.config.default_timeout,
                },
            )
            self._issued_task_ids += 1
            self._tasks[task.id] = task

        execution_started = False

        def finish_cancellation():
            _signal_stop(task)
            if not task.is_completed:
                task.cancel()
            logger.info(f"Background task cancelled: {task.name}")
            _safe_on_complete(on_complete, task)

        def finish_cancelled_before_start(future):
            if future.cancelled() and not execution_started:
                finish_cancellation()

        # Create the execution coroutine
        async def execute():
            nonlocal execution_started
            execution_started = True
            from ..agent.tool_execution import leave_turn
            leave_turn()  # it outlives the turn that submitted it
            # The semaphore acquisition is inside the ``try`` so cancellation
            # while queued (waiting for a slot) still routes through the
            # ``CancelledError`` handler and fires ``on_complete`` — matching
            # the terminal-notification contract for every other outcome.
            try:
                async with self._slot():
                    task.start()
                    logger.info(f"Background task started: {task.name} ({task.id})")

                    # Check if function is async
                    if asyncio.iscoroutinefunction(func):
                        result = await asyncio.wait_for(
                            func(*args, **kwargs),
                            timeout=timeout or self.config.default_timeout
                        )
                    else:
                        # Run sync function in thread pool
                        result = await asyncio.wait_for(
                            asyncio.to_thread(func, *args, **kwargs),
                            timeout=timeout or self.config.default_timeout
                        )

                    task.complete(result)
                    logger.info(f"Background task completed: {task.name} ({task.id})")

                    _safe_on_complete(on_complete, task)

                    return result

            except asyncio.TimeoutError:
                _signal_stop(task)
                task.fail(f"Task timed out after {timeout or self.config.default_timeout}s")
                logger.warning(f"Background task timed out: {task.name}")

                _safe_on_complete(on_complete, task)

            except asyncio.CancelledError:
                finish_cancellation()
                raise

            except Exception as e:
                task.fail(str(e))
                logger.error(f"Background task failed: {task.name} - {e}")

                _safe_on_complete(on_complete, task)
        
        # Create and store the future
        task._future = asyncio.create_task(execute())
        task._future.add_done_callback(finish_cancelled_before_start)
        
        return task
    
    async def submit_agent(
        self,
        agent: Any,
        prompt: str,
        name: Optional[str] = None,
        timeout: Optional[float] = None,
        on_complete: Optional[Callable[[BackgroundTask], None]] = None
    ) -> BackgroundTask:
        """
        Submit an agent task for background execution.
        
        Args:
            agent: Agent instance to run
            prompt: Prompt to send to the agent
            name: Optional task name
            timeout: Optional timeout in seconds
            on_complete: Callback when task completes
            
        Returns:
            BackgroundTask object for tracking
        """
        task_name = name or f"agent_{getattr(agent, 'name', 'unknown')}"
        
        # Determine the method to call
        method = next((m for m in ('start', 'chat', 'run') if hasattr(agent, m)), None)
        if method is None:
            raise ValueError("Agent must have start(), chat(), or run() method")
        func = getattr(agent, method)

        from ..agent.agent import Agent

        stop = None
        scope = nullcontext()
        if isinstance(agent, Agent):
            from ..agent.chat_mixin import _achat_or_raise, _chat_or_raise, _stop_scope

            # A failed model call returns None: raise it, so that the task fails.
            call = _achat_or_raise if asyncio.iscoroutinefunction(func) else _chat_or_raise
            func = wraps(func)(partial(call, agent, _method=method))
            stop = threading.Event()
            scope = _stop_scope(stop)

        # create_task and to_thread copy this context into the worker. The
        # runner owns the stop event, so leaving this scope does not set it.
        with scope:
            task = await self.submit(
                func=func,
                args=(prompt,),
                name=task_name,
                timeout=timeout,
                on_complete=on_complete,
            )
        task._stop_signal = stop
        return task
    
    def get_task(self, task_id: str) -> Optional[BackgroundTask]:
        """Get a task by ID."""
        with self._tasks_lock:
            return self._tasks.get(task_id)
    
    async def cancel_task(self, task_id: str) -> bool:
        """
        Cancel a task.
        
        Args:
            task_id: ID of task to cancel
            
        Returns:
            True if cancelled, False if not found or already completed
        """
        with self._tasks_lock:
            task = self._tasks.get(task_id)
        if task is None:
            return False
        
        if task.is_completed:
            return False
        
        task.cancel()
        _signal_stop(task)

        if task._future and not task._future.done():
            task._future.cancel()

        return True

    async def cancel_all(self):
        """Cancel all running and queued tasks."""
        with self._tasks_lock:
            live = [t for t in self._tasks.values() if not t.is_completed]
        for task in live:
            await self.cancel_task(task.id)
    
    async def wait_all(self, timeout: Optional[float] = None) -> List[BackgroundTask]:
        """
        Wait for all tasks to complete.

        A timeout requests cancellation, including an immediate request for
        a timeout of zero or less. Tasks get up to one second to clean up,
        so tasks that suppress cancellation can still be running on return.
        
        Args:
            timeout: Maximum time to wait
            
        Returns:
            Snapshot of the tracked tasks
        """
        tasks = self.tasks
        finished = False
        try:
            if timeout is None or timeout > 0:
                finished = await asyncio.wait_for(_join_tasks(tasks), timeout)
        except asyncio.TimeoutError:
            pass
        finally:
            if not finished:
                finished = await _join_tasks(tasks, cancel=True)
        if not finished:
            raise ValueError("Background task event loop stopped while waiting")
        return self.tasks
    
    def clear_completed(self):
        """Remove completed tasks from tracking."""
        with self._tasks_lock:
            completed_ids = [
                task_id for task_id, task in self._tasks.items()
                if task.is_completed
            ]
            for task_id in completed_ids:
                del self._tasks[task_id]
    
    def _select_tasks(self, task_ids: Iterable[str]) -> Dict[str, Optional[BackgroundTask]]:
        ids = dict.fromkeys(task_ids)
        with self._tasks_lock:
            selected = {}
            for task_id in ids:
                task = self._tasks.get(task_id)
                if task is None and not self._was_task_id_issued(task_id):
                    raise KeyError(task_id)
                selected[task_id] = task
            return selected

    def _was_task_id_issued(self, task_id: str) -> bool:
        # Call under _tasks_lock. Undo the seeded wrap to test the issued range.
        if (not isinstance(task_id, str) or len(task_id) != 8
                or any(char not in "0123456789abcdef" for char in task_id)):
            return False
        offset = (int(task_id, 16) - self._task_id_seed) % _TASK_ID_SPACE
        return offset < self._issued_task_ids

    @staticmethod
    def _batch_snapshots(
        tasks: Dict[str, Optional[BackgroundTask]], status: Optional[TaskStatus] = None
    ) -> List[Dict[str, Any]]:
        snapshots = []
        for task_id, task in tasks.items():
            if task is not None:
                snapshot = task.snapshot()
                if status is None or snapshot["status"] == status:
                    snapshots.append(snapshot)
            elif status is None:
                snapshots.append({
                    "id": task_id,
                    "name": "",
                    "status": "cleared",
                    "progress": None,
                    "result": None,
                    "error": None,
                    "created_at": None,
                    "started_at": None,
                    "completed_at": None,
                    "duration_seconds": None,
                    "metadata": {},
                })
        return snapshots

    async def wait_tasks(
        self, task_ids: Iterable[str], timeout: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Wait for selected tasks and return their status snapshots.

        Pending tasks must belong to the current event loop, otherwise this
        raises ValueError. IDs are processed in input order, with duplicates
        removed. An unknown ID raises KeyError before waiting. A previously
        issued ID that has been cleared returns a batch-only "cleared" snapshot
        without task data, while its siblings are still returned.

        After the timeout (in seconds), unfinished tasks are included with
        their current status. A timeout or cancellation of the waiter leaves
        the submitted tasks running. Failures and cancellations are reported
        in the snapshots. Results are the original Python objects, as with
        an individual task wait.
        """
        tasks = self._select_tasks(task_ids)
        futures = [
            task._future
            for task in tasks.values()
            if task is not None
            and task._future is not None
            # A pre-start cancellation publishes its status in the runner's
            # done callback, queued before asyncio.wait's own callback.
            and (not task._future.done() or not task.is_completed)
        ]
        if futures:
            loop = asyncio.get_running_loop()
            if any(future.get_loop() is not loop for future in futures):
                raise ValueError("Pending tasks must belong to the current event loop")
            await asyncio.wait(futures, timeout=timeout)
        return self._batch_snapshots(tasks)

    def list_tasks(
        self,
        status: Optional[TaskStatus] = None,
        *,
        task_ids: Optional[Iterable[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        List tasks with optional status filter.
        
        Args:
            status: Optional status to filter by
            task_ids: Optional IDs in output order. Duplicates are removed
                and an unknown ID raises KeyError. Selected batches retain
                raw results and represent cleared IDs like wait_tasks. A status
                filter skips cleared IDs. Omitting IDs keeps the original
                text representation.
            
        Returns:
            List of task dictionaries
        """
        if task_ids is not None:
            return self._batch_snapshots(self._select_tasks(task_ids), status)
        tasks = self.tasks
        if status:
            tasks = [t for t in tasks if t.status == status]
        return [t.to_dict() for t in tasks]
    
    async def start_cleanup_loop(self):
        """Start the automatic cleanup loop."""
        if self._cleanup_task is not None:
            return
        
        async def cleanup_loop():
            while True:
                await asyncio.sleep(self.config.cleanup_delay)
                if self.config.auto_cleanup:
                    self.clear_completed()
        
        self._cleanup_task = asyncio.create_task(cleanup_loop())
    
    async def stop(self):
        """Stop the runner and cancel all tasks."""
        await self.cancel_all()
        
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            self._cleanup_task = None

    # ── Sync-friendly wrappers ──────────────────────────────────────────

    def submit_sync(
        self,
        func: Callable,
        args: tuple = (),
        kwargs: Optional[Dict[str, Any]] = None,
        name: Optional[str] = None,
        timeout: Optional[float] = None,
        on_complete: Optional[Callable[[BackgroundTask], None]] = None,
    ) -> BackgroundTask:
        """Submit a task from synchronous code.

        Creates a background event loop (once) and schedules the task
        there.  Returns the ``BackgroundTask`` immediately so callers
        can poll ``task.status`` / ``task.result`` without blocking.

        Args:
            func: Function to execute (sync or async)
            args: Positional arguments for *func*
            kwargs: Keyword arguments for *func*
            name: Optional human-readable task name
            timeout: Optional timeout in seconds
            on_complete: Callback when task completes

        Returns:
            BackgroundTask for tracking
        """
        loop = _get_bg_loop()
        future = asyncio.run_coroutine_threadsafe(
            self.submit(
                func, args=args, kwargs=kwargs,
                name=name, timeout=timeout, on_complete=on_complete,
            ),
            loop,
        )
        # Block briefly to get the BackgroundTask object (not the task result).
        return future.result(timeout=5)

    def cancel_task_sync(self, task_id: str) -> bool:
        """Cancel a task from synchronous code (or an unrelated event loop).

        Schedules :meth:`cancel_task` on the shared background loop where the
        task's future lives. SDK agents observe the stop at the next
        cancellation check. Other sync workers can keep running.
        This is safe within a running event loop because it schedules the
        cancellation through ``run_coroutine_threadsafe``.

        Args:
            task_id: ID of task to cancel

        Returns:
            True if cancelled, False if not found or already completed
        """
        loop = _get_bg_loop()
        future = asyncio.run_coroutine_threadsafe(self.cancel_task(task_id), loop)
        return future.result(timeout=5)

    def submit_agent_sync(
        self,
        agent: Any,
        prompt: str,
        name: Optional[str] = None,
        timeout: Optional[float] = None,
        on_complete: Optional[Callable[[BackgroundTask], None]] = None,
    ) -> BackgroundTask:
        """Submit an agent task from synchronous code.

        Convenience wrapper around :meth:`submit_sync` that resolves
        the agent's callable automatically.

        Args:
            agent: Agent instance (must have ``start``, ``chat``, or ``run``)
            prompt: Prompt to send to the agent
            name: Optional task name
            timeout: Optional timeout in seconds
            on_complete: Callback when task completes

        Returns:
            BackgroundTask for tracking
        """
        loop = _get_bg_loop()
        future = asyncio.run_coroutine_threadsafe(
            self.submit_agent(
                agent, prompt,
                name=name, timeout=timeout, on_complete=on_complete,
            ),
            loop,
        )
        return future.result(timeout=5)

# ── Module-level background event loop (lazy, daemon) ───────────────────

import threading as _threading

_bg_loop: Optional[asyncio.AbstractEventLoop] = None
_bg_lock = _threading.Lock()

def _get_bg_loop() -> asyncio.AbstractEventLoop:
    """Return a running event loop on a background daemon thread.

    Created once on first call; reused thereafter.  The thread is a
    daemon so it won't prevent process exit, but includes graceful shutdown.
    """
    global _bg_loop
    if _bg_loop is not None and _bg_loop.is_running():
        return _bg_loop

    with _bg_lock:
        # Double-check after acquiring lock.
        if _bg_loop is not None and _bg_loop.is_running():
            return _bg_loop

        _bg_loop = asyncio.new_event_loop()

        t = _threading.Thread(target=_bg_loop.run_forever, daemon=True)
        t.start()

    return _bg_loop


def _shutdown_bg_loop():
    """Gracefully shutdown the background event loop."""
    global _bg_loop
    if _bg_loop is None or not _bg_loop.is_running():
        return

    async def _cancel_pending():
        current = asyncio.current_task()
        pending = [t for t in asyncio.all_tasks() if t is not current]
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    try:
        fut = asyncio.run_coroutine_threadsafe(_cancel_pending(), _bg_loop)
        fut.result(timeout=2)
    except Exception:
        pass
    finally:
        _bg_loop.call_soon_threadsafe(_bg_loop.stop)


# Register cleanup on process exit
import atexit
atexit.register(_shutdown_bg_loop)


# ── Shared process-wide runner ──────────────────────────────────────────

_shared_runner: Optional["BackgroundRunner"] = None
_shared_runner_lock = _threading.Lock()


def get_background_runner() -> "BackgroundRunner":
    """Return the process-wide shared :class:`BackgroundRunner`.

    Interactive surfaces (REPL/TUI) and bots submit and inspect background
    tasks through this single instance so ``/tasks`` sees the same tasks
    regardless of which surface submitted them. Created lazily on first use.
    """
    global _shared_runner
    if _shared_runner is not None:
        return _shared_runner
    with _shared_runner_lock:
        if _shared_runner is None:
            _shared_runner = BackgroundRunner()
    return _shared_runner
