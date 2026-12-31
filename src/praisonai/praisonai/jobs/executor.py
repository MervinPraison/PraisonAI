"""
Job Executor for PraisonAI Async Jobs API.

Handles background execution of agent jobs.
"""

import asyncio
import logging
import os
import threading
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import Optional, Callable, Any, Dict

from .models import Job, JobStatus
from .store import JobStore
from praisonai._errors import _WrapperError

logger = logging.getLogger(__name__)


class JobQueueFull(_WrapperError):
    """Raised when the executor is at its admission ceiling.

    The router maps this to an HTTP 503 with a ``Retry-After`` header so
    callers get honest backpressure instead of silent, unbounded memory
    growth.
    """

    def __init__(self, retry_after: float = 1.0):
        self.retry_after = retry_after
        super().__init__(
            f"Job queue is full; retry after {retry_after}s"
        )



def _without_exit(fn, *args):
    """Run a job's blocking call; a ``sys.exit`` in CLI code fails the job
    instead of reaching (and stopping) the server's event loop."""
    try:
        return fn(*args)
    except SystemExit as e:
        raise RuntimeError(f"job exited with status {e.code}") from None


def _count_steps(agent_file: str) -> Optional[int]:
    """How many steps an agents file asks for, or None if that is not clear."""
    try:
        from praisonaiagents.utils.text_file import read_text
        from ..agents_generator import _normalize_yaml_config, _yaml_safe_load

        # Normalised as for the run: named lists become mappings, and a
        # top-level ``tasks`` list moves to the agents it names.
        config = _normalize_yaml_config(_yaml_safe_load(read_text(agent_file)), strict=False)
        steps = config.get("steps")
        if isinstance(steps, list) and steps:
            return len(steps)
        roles = {**(config.get("agents") or {}), **(config.get("roles") or {})}
        # A role without tasks gets one, except in a workflow file.
        least = 0 if config.get("process") == "workflow" else 1
        return sum(len((role or {}).get("tasks") or ()) or least for role in roles.values()) or None
    except Exception as e:
        # Only the type: a YAML error quotes the file, which can hold a key.
        logger.debug(f"Could not count the steps of {agent_file}: {type(e).__name__}")
        return None


# Takes the step text of the job that the current context runs.
_report_step: ContextVar[Optional[Callable[[str], None]]] = ContextVar(
    "praisonai_job_report_step", default=None
)
_step_hooks_lock = threading.Lock()
_step_hooks_added = False


def _add_step_hooks() -> None:
    """Let every agent in this process name its steps to the job it runs in."""
    global _step_hooks_added
    from praisonaiagents.hooks import HookEvent, HookResult, get_default_registry

    def report(hook_input: Any, text: str) -> HookResult:
        reporter = _report_step.get()
        if reporter is not None:  # an agent outside of a job reports nothing
            try:
                reporter(f"{hook_input.agent_name or 'Agent'}: {text}")
            except Exception:  # a hook that raises would stop the agent
                logger.warning("Could not report a step of a job", exc_info=True)
        return HookResult.allow()

    def agent_started(hook_input: Any) -> HookResult:
        return report(hook_input, "working")

    def tool_called(hook_input: Any) -> HookResult:
        return report(hook_input, hook_input.tool_name)

    def tool_finished(hook_input: Any) -> HookResult:
        return report(hook_input, f"{hook_input.tool_name} finished")

    with _step_hooks_lock:
        if _step_hooks_added:
            return
        registry = get_default_registry()
        registry.register_function(HookEvent.BEFORE_AGENT, agent_started, priority=1000)
        registry.register_function(HookEvent.BEFORE_TOOL, tool_called, priority=1000)
        registry.register_function(HookEvent.AFTER_TOOL, tool_finished, priority=1000)
        _step_hooks_added = True


class JobExecutor:
    """
    Executes jobs in the background using asyncio.
    
    Features:
    - Concurrent job execution with configurable limits
    - Timeout handling
    - Cancellation support
    - Progress callbacks
    - Webhook notifications
    """
    
    def __init__(
        self,
        store: JobStore,
        max_concurrent: int = 10,
        default_timeout: int = 3600,
        cleanup_interval: int = 300,
        max_queued: Optional[int] = None
    ):
        self.store = store
        self.max_concurrent = max_concurrent
        self.default_timeout = default_timeout
        self.cleanup_interval = cleanup_interval
        # Admission ceiling: at most this many jobs may be admitted (queued +
        # running) at once. ``max_concurrent`` still gates how many run their
        # body concurrently; ``max_queued`` gates how many are accepted so a
        # flood is rejected with backpressure instead of growing memory.
        self.max_queued = max_queued if max_queued is not None else max_concurrent * 10
        
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._running_tasks: Dict[str, asyncio.Task] = {}
        self._cleanup_task: Optional[asyncio.Task] = None
        self._shutdown = False
        # Multiple viewers can subscribe to the same job's progress (e.g. two
        # dashboard tabs streaming the same run), so keep a list of callbacks
        # per job and fan-out to all of them.
        self._progress_callbacks: Dict[str, list] = {}
    def _get_semaphore(self) -> asyncio.Semaphore:
        """Lazily create semaphore to avoid event loop issues."""
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_concurrent)
        return self._semaphore
    
    async def start(self):
        """Start the executor and cleanup loop."""
        self._shutdown = False
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        logger.info(f"JobExecutor started (max_concurrent={self.max_concurrent})")
    
    async def stop(self):
        """Stop the executor and cancel all running jobs."""
        self._shutdown = True
        
        # Cancel cleanup task
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
        
        # Cancel all running jobs
        for job_id, task in list(self._running_tasks.items()):
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        
        self._running_tasks.clear()
        
        logger.info("JobExecutor stopped")
    
    async def _cleanup_loop(self):
        """Periodically clean up old completed jobs."""
        while not self._shutdown:
            try:
                await asyncio.sleep(self.cleanup_interval)
                await self.store.cleanup_old_jobs(max_age_seconds=86400)  # 24 hours
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Cleanup error: {e}")
    
    async def submit(self, job: Job) -> Job:
        """
        Submit a job for execution.
        
        Args:
            job: Job to execute
            
        Returns:
            The submitted job

        Raises:
            JobQueueFull: If the executor is already at its admission ceiling
                (``max_queued``). The caller (router) maps this to a 503 so a
                flood is rejected instead of growing memory unbounded.
        """
        # Fail fast if we're already over the admissions ceiling. This gates
        # admission (queued + running), while the per-run semaphore in
        # _execute_job continues to gate how many run concurrently.
        #
        # The check-and-reserve below runs synchronously (no ``await`` between
        # the length check and the task insertion), so it is atomic under
        # asyncio's cooperative scheduling: concurrent submits can't all pass
        # the check and then over-admit past the ceiling. The task is created
        # and registered first; the (awaiting) store.save happens only after the
        # slot is reserved. If the persist fails we release the reserved slot.
        if len(self._running_tasks) >= self.max_queued:
            raise JobQueueFull(retry_after=1.0)

        # Reserve the admission slot atomically by starting + registering the
        # task before the first await. Because nothing is awaited between the
        # ceiling check and this insertion, concurrent submits cannot both slip
        # past the check and over-admit. Persisting the QUEUED state is the very
        # first step of _execute_job (before the concurrency semaphore), so the
        # store still reflects QUEUED even while the run waits for a slot.
        task = asyncio.create_task(self._execute_job(job))
        self._running_tasks[job.id] = task

        # Clean up task reference when done
        task.add_done_callback(lambda t: self._running_tasks.pop(job.id, None))

        logger.info(f"Job submitted: {job.id}")
        return job
    
    async def cancel(self, job_id: str) -> bool:
        """
        Cancel a running job.
        
        Args:
            job_id: ID of job to cancel
            
        Returns:
            True if cancelled, False if not found or already complete
        """
        job = await self.store.get(job_id)
        if not job:
            return False
        
        if job.is_terminal:
            return False
        
        # Mark as cancelled
        job.cancel()
        await self.store.save(job)
        
        # Cancel the task if running
        task = self._running_tasks.get(job_id)
        if task and not task.done():
            task.cancel()
        
        logger.info(f"Job cancelled: {job_id}")
        return True
    
    def register_progress_callback(self, job_id: str, callback: Callable):
        """Register a callback for job progress updates.

        Multiple callbacks may be registered for the same ``job_id`` (e.g. two
        viewers streaming the same run); each is invoked on every update.
        """
        self._progress_callbacks.setdefault(job_id, []).append(callback)
    
    def unregister_progress_callback(self, job_id: str, callback: Optional[Callable] = None):
        """Unregister a progress callback.

        Removes the specific ``callback`` for ``job_id`` so co-registered
        viewers keep receiving updates; the slot is only freed once its last
        callback is removed. When ``callback`` is None, all callbacks for the
        job are removed (backward-compatible shutdown path).
        """
        if callback is None:
            self._progress_callbacks.pop(job_id, None)
            return
        bucket = self._progress_callbacks.get(job_id)
        if not bucket:
            return
        try:
            bucket.remove(callback)
        except ValueError:
            return
        if not bucket:
            self._progress_callbacks.pop(job_id, None)
    
    async def _execute_job(self, job: Job):
        """Execute a job."""
        # Persist the QUEUED job before waiting on the concurrency semaphore so
        # the store reflects it immediately (submit() reserved the admission slot
        # synchronously and no longer saves, keeping the ceiling check atomic).
        await self.store.save(job)
        async with self._get_semaphore():
            try:
                # Mark as running
                job.start()
                await self.store.save(job)
                await self._notify_progress(job)
                
                logger.info(f"Job started: {job.id}")
                
                # Execute with timeout
                timeout = job.timeout or self.default_timeout
                result = await asyncio.wait_for(
                    self._run_agent(job),
                    timeout=timeout
                )
                
                # Mark as succeeded
                job.succeed(result)
                await self.store.save(job)
                await self._notify_progress(job)
                
                logger.info(f"Job succeeded: {job.id}")
                
                # Send webhook if configured
                if job.webhook_url:
                    await self._send_webhook(job)
                
            except asyncio.TimeoutError:
                job.fail(f"Job timed out after {job.timeout}s")
                await self.store.save(job)
                await self._notify_progress(job)
                logger.warning(f"Job timed out: {job.id}")

                # A timed-out job has failed: send its webhook as for any failure
                if job.webhook_url:
                    await self._send_webhook(job)
                
            except asyncio.CancelledError:
                if job.status != JobStatus.CANCELLED:
                    job.cancel()
                    await self.store.save(job)
                await self._notify_progress(job)
                logger.info(f"Job cancelled: {job.id}")
                raise
                
            except Exception as e:
                job.fail(str(e))
                await self.store.save(job)
                await self._notify_progress(job)
                logger.error(f"Job failed: {job.id} - {e}")
                
                # Send webhook for failures too
                if job.webhook_url:
                    await self._send_webhook(job)
    
    async def _run_agent(self, job: Job) -> Any:
        """
        Run the agent for a job.
        
        This is the core execution logic that runs the PraisonAI agent.
        Supports both direct agent execution and recipe-based execution.
        """
        # The tools of the job see its session, or the job's own id.
        from praisonaiagents.session.context import set_session_context
        set_session_context(session_id=job.session_id or job.id)  # each job has its own task
        
        # Check if this is a recipe job
        if job.recipe_name:
            return await self._run_recipe(job)
        
        # Imports are done lazily in _run_praisonai_agents and _run_legacy_praisonai
        
        # Determine agent configuration
        agent_file = job.agent_file or "agents.yaml"
        # Resolve the default framework off the event loop: first-time registry
        # construction scans entry-point metadata and probes adapters (blocking
        # import machinery), which must not stall other jobs on a busy worker.
        import asyncio

        def _resolve_framework() -> str:
            from ..framework_adapters.registry import get_default_registry
            return get_default_registry().resolve_or_default(job.framework)

        framework = await asyncio.to_thread(_resolve_framework)
        
        # Check if we should use inline YAML
        if job.agent_yaml:
            # Write to temp file
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
                f.write(job.agent_yaml)
                agent_file = f.name
        
        # Update progress
        job.update_progress(percentage=10.0, step="Initializing agent")
        await self.store.save(job)
        await self._notify_progress(job)
        
        try:
            # Prefer the native praisonaiagents path when the framework's adapter
            # advertises workflow support (SUPPORTS_WORKFLOW) rather than
            # hardcoding ``framework == "praisonai"``. Third-party adapters that
            # opt in are routed natively; everything else uses the legacy path.
            if self._framework_supports_native(framework):
                result = await self._run_praisonai_agents(job, agent_file)
            else:
                # Use legacy PraisonAI for crewai/autogen
                result = await self._run_legacy_praisonai(job, agent_file, framework)
            
            return result
            
        finally:
            # Clean up temp file if created
            if job.agent_yaml and agent_file != "agents.yaml":
                try:
                    os.unlink(agent_file)
                except Exception:
                    pass
    
    @staticmethod
    def _framework_supports_native(framework: str) -> bool:
        """Return True if the framework's adapter advertises workflow support.

        Reads the adapter's ``SUPPORTS_WORKFLOW`` capability flag instead of
        hardcoding ``framework == "praisonai"``. Falls back to the historical
        native-only behaviour if adapter resolution fails.
        """
        try:
            from praisonai.framework_adapters.registry import get_default_registry

            adapter = get_default_registry().create(framework)
            return bool(getattr(adapter, "SUPPORTS_WORKFLOW", False))
        except Exception:
            return str(framework).lower() == "praisonai"

    @asynccontextmanager
    async def _live_progress(self, job: Job):
        """Save the progress that a run reports while the body runs.

        Yields ``report(change)``, which any thread may call: ``change`` edits
        the job on the event loop. The steps of the agents are reported too.
        """
        await asyncio.to_thread(_add_step_hooks)
        loop = asyncio.get_running_loop()
        changed = asyncio.Event()
        stopped = False

        def apply(change):
            if stopped or job.is_terminal:  # a worker thread can outlive its run
                return
            change()
            changed.set()

        def report(change):
            loop.call_soon_threadsafe(apply, change)

        async def publish():
            while True:
                await changed.wait()
                changed.clear()
                if stopped:
                    return
                try:
                    await self.store.save(job)
                    await self._notify_progress(job)
                except Exception as e:
                    logger.warning(f"Could not publish progress for {job.id}: {e}")

        publisher = asyncio.create_task(publish())
        token = _report_step.set(lambda step: report(lambda: job.update_progress(step=step)))
        try:
            yield report
        finally:
            _report_step.reset(token)
            # Let a save in progress end first, so that it cannot replace the
            # finished, failed or cancelled state that is saved next.
            stopped = True
            changed.set()
            await publisher

    async def _run_recipe(self, job: Job) -> Any:
        """Run a recipe-based job."""
        try:
            from praisonai.recipe.bridge import resolve, execute_resolved_recipe
        except ImportError:
            raise RuntimeError("Recipe execution requires praisonai.recipe module")
        
        # Update progress
        job.update_progress(percentage=10.0, step=f"Resolving recipe: {job.recipe_name}")
        await self.store.save(job)
        await self._notify_progress(job)
        
        # Resolve the recipe
        resolved = resolve(
            job.recipe_name,
            input_data=job.prompt,
            config=job.recipe_config or {},
            session_id=job.session_id,
            options={'timeout_sec': job.timeout},
        )
        
        # Update job with recipe info
        job.agent_id = f"recipe:{resolved.name}"
        job.run_id = resolved.run_id
        
        # Update progress
        job.update_progress(percentage=20.0, step=f"Executing recipe: {resolved.name}")
        await self.store.save(job)
        await self._notify_progress(job)
        
        # Execute the recipe
        async with self._live_progress(job):
            result = await asyncio.to_thread(_without_exit, execute_resolved_recipe, resolved)
        
        # Update progress
        job.update_progress(percentage=90.0, step="Finalizing")
        await self.store.save(job)
        await self._notify_progress(job)
        
        return result
    
    async def _run_praisonai_agents(self, job: Job, agent_file: str) -> Any:
        """Run using the native praisonai workflow (honours YAML / config).

        Delegates to ``praisonai.arun``, which resolves the framework, builds
        the config list off the event loop, honours ``cli_config`` and owns the
        ``AgentsGenerator`` lifecycle. This ensures the caller-supplied
        ``agent_file`` / ``agent_yaml`` (staged to ``agent_file``), ``framework``,
        ``prompt`` and per-run ``config`` are all respected instead of silently
        dropped.
        """
        from praisonai import arun
        
        # Update progress
        job.update_progress(percentage=20.0, step="Preparing agent workflow")
        await self.store.save(job)
        await self._notify_progress(job)
        
        job.agent_id = job.agent_id or f"yaml:{os.path.basename(agent_file)}"
        
        total = await asyncio.to_thread(_count_steps, agent_file)

        # Update progress
        job.update_progress(percentage=30.0, step="Running agent workflow", steps_total=total)
        await self.store.save(job)
        await self._notify_progress(job)
        
        # Run the native workflow, honouring the caller-supplied YAML / config.
        # Thread the required ``job.prompt`` through as the workflow input/topic
        # so the caller's requested input drives the run instead of being
        # dropped (the YAML's static ``input`` is only used when no prompt was
        # supplied). Per-run ``config`` still takes precedence over this default.
        cli_config: Dict[str, Any] = {}
        if job.prompt:
            cli_config["topic"] = job.prompt
        if job.config:
            cli_config.update(job.config)

        from ..framework_adapters.registry import get_default_registry

        def advance():
            done = job.steps_completed + 1
            known = total and done <= total
            job.update_progress(
                percentage=30.0 + 60.0 * min(done, total) / total if total else None,
                step=f"Completed {done} of {total} steps" if known else f"Completed {done} step(s)",
                steps_completed=done,
            )

        async with self._live_progress(job) as report:
            result = await arun(
                agent_file=agent_file,
                framework=get_default_registry().resolve_or_default(job.framework),
                cli_config=cli_config or None,
                task_callback=lambda _output: report(advance),
            )

        # Update progress
        job.update_progress(percentage=90.0, step="Finalizing")
        await self.store.save(job)
        await self._notify_progress(job)
        
        return result
    
    async def _run_legacy_praisonai(self, job: Job, agent_file: str, framework: str) -> Any:
        """Run using legacy PraisonAI (crewai/autogen)."""
        try:
            from praisonai import PraisonAI
        except ImportError:
            raise RuntimeError("praisonai not installed")
        
        # Update progress
        job.update_progress(percentage=20.0, step="Creating PraisonAI instance")
        await self.store.save(job)
        await self._notify_progress(job)
        
        # Create PraisonAI instance
        praisonai = PraisonAI(
            agent_file=agent_file,
            framework=framework
        )
        
        # Update progress
        job.update_progress(percentage=30.0, step="Running agents")
        await self.store.save(job)
        await self._notify_progress(job)
        
        # Run in executor (blocking call)
        result = await asyncio.to_thread(_without_exit, praisonai.run)
        
        # Update progress
        job.update_progress(percentage=90.0, step="Finalizing")
        await self.store.save(job)
        await self._notify_progress(job)
        
        return result
    
    async def _notify_progress(self, job: Job):
        """Notify all registered progress callbacks for the job.

        Fans out to every subscriber so concurrent viewers of the same run each
        receive updates. Iterates over a snapshot so a callback that
        (un)registers during dispatch can't mutate the list mid-iteration.
        """
        for callback in list(self._progress_callbacks.get(job.id, ())):
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(job)
                else:
                    callback(job)
            except Exception as e:
                logger.warning(f"Progress callback error for {job.id}: {e}")
    
    async def _send_webhook(self, job: Job):
        """Send webhook notification for job completion."""
        if not job.webhook_url:
            return
        
        try:
            payload = {
                "job_id": job.id,
                "status": job.status.value,
                "result": job.result if job.status == JobStatus.SUCCEEDED else None,
                "error": job.error if job.status == JobStatus.FAILED else None,
                "completed_at": job.completed_at.isoformat() if job.completed_at else None,
                "duration_seconds": job.duration_seconds
            }
            # Resolved, screened and pinned at delivery time (submit-time
            # validation can be stale: DNS rebinding); a POST never follows
            # a redirect.
            from praisonaiagents.tools.url_safety import UnsafeURLError, safe_fetch
            try:
                response = await asyncio.to_thread(
                    safe_fetch, job.webhook_url, method="POST", json=payload,
                    headers={"Content-Type": "application/json"}, timeout=30.0,
                    allow_local=False,
                )
            except UnsafeURLError as exc:
                logger.warning(f"Webhook target rejected for {job.id}: {exc}")
                return

            if response.status_code >= 400:
                logger.warning(f"Webhook failed for {job.id}: {response.status_code}")
            elif response.is_redirect:
                # Redirects are deliberately not followed (SSRF guard). Surface
                # this so an undelivered notification is not silently logged as
                # a success.
                logger.warning(
                    f"Webhook for {job.id} returned redirect "
                    f"{response.status_code}; not followed, result not delivered"
                )
            else:
                logger.info(f"Webhook sent for {job.id}")
                    
        except Exception as e:
            logger.error(f"Webhook error for {job.id}: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get executor statistics."""
        return {
            "running_jobs": len(self._running_tasks),
            "max_concurrent": self.max_concurrent,
            "default_timeout": self.default_timeout,
            "shutdown": self._shutdown
        }
