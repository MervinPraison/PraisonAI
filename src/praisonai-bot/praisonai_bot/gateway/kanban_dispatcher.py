"""
Kanban task dispatcher for gateway integration.

This module implements the background dispatcher that claims ready kanban tasks
and spawns agent runs to execute them. It integrates with the PraisonAI gateway
system and follows Hermes patterns for worker management.
"""

import asyncio
import json
import logging
import math
import os
import re
import signal
import subprocess
import threading
import time
import weakref
from typing import Dict, Any, List, Optional

from .._guarded_subprocess import _kill_process_group, run_guarded

logger = logging.getLogger(__name__)

# Ceiling for a single git invocation. Worktree add, merge and commit on a
# large repository are legitimately slow, so this is set well above the
# general default: the aim is to bound an indefinite hang, not to fail slow
# work. Override with PRAISONAI_KANBAN_GIT_TIMEOUT (seconds).
_DEFAULT_GIT_TIMEOUT = 300.0


def _git_timeout() -> float:
    """Resolve the per-git-command ceiling, ignoring an unusable override.

    ``inf`` is rejected as well as zero and negatives: it is positive and
    parses cleanly, so accepting it would silently restore the unbounded git
    call this guard exists to remove.
    """
    raw = os.environ.get("PRAISONAI_KANBAN_GIT_TIMEOUT")
    if not raw:
        return _DEFAULT_GIT_TIMEOUT
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _DEFAULT_GIT_TIMEOUT
    if not math.isfinite(value) or value <= 0:
        return _DEFAULT_GIT_TIMEOUT
    return value

# Global dispatcher state
_dispatcher_running = False
_dispatcher_task = None

_MAX_SUMMARY_CHARS = 4000
_ENVELOPE_KEYS = frozenset({"result", "status", "error", "message"})
_ANSI_RE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])"
)
_UPDATE_NOTICE_RE = re.compile(r"^A newer PraisonAI is available:")
_PY_WARNING_RE = re.compile(r"^.+?:\d+:\s+\w*Warning:")
_LOG_LINE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\s*-\s*"
    r"(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)\s*-\s*"
)
_BOX_BORDER_RE = re.compile(r"^\s*[╭╰┌└├┬┴┼─━═╮╯┐┘┤│┃]+\s*$")
_BOX_TITLE_BORDER_RE = re.compile(r"^\s*[╭╰┌└├][─━═]+.*[─━═]+[╮╯┐┘┤]\s*$")
_BOX_SIDE_RE = re.compile(r"^\s*[│┃](.*?)[│┃]\s*$")
_EXIT_CODE_PREFIX_RE = re.compile(r"^exit code (\d+):\s*(.*)$", re.DOTALL)


def _unlink_quiet(path: Optional[str]) -> None:
    """Remove a temporary log file, ignoring missing/OS cleanup errors."""
    if not path:
        return
    try:
        os.unlink(path)
    except OSError as exc:
        logger.debug("Failed to remove temp log %s: %s", path, exc)


def _strip_terminal_control(text: str) -> str:
    """Strip ANSI escape sequences and collapse carriage-return overwrites."""
    cleaned = _ANSI_RE.sub("", text.replace("\r\n", "\n"))
    if "\r" in cleaned:
        cleaned = "\n".join(line.rsplit("\r", 1)[-1] for line in cleaned.split("\n"))
    return cleaned


def _parse_json_envelope(text: str) -> Optional[Dict[str, Any]]:
    """Parse the ``{result, status}`` envelope emitted by ``praisonai-code run --output json``."""
    stripped = text.strip()
    if not stripped:
        return None
    candidates: List[str] = []
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)
    for line in reversed(stripped.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            candidates.append(line)
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if (
            isinstance(obj, dict)
            and "result" in obj
            and "status" in obj
            and set(obj).issubset(_ENVELOPE_KEYS)
        ):
            return obj
    return None


def _strip_cli_chrome(text: str) -> str:
    """Remove CLI banners, warnings, log lines, and Rich box borders."""
    lines: List[str] = []
    skip_warning_source = False
    for raw_line in text.splitlines():
        if skip_warning_source:
            skip_warning_source = False
            if raw_line.startswith("  ") and raw_line.strip():
                continue
        if _UPDATE_NOTICE_RE.match(raw_line):
            continue
        if _PY_WARNING_RE.match(raw_line):
            skip_warning_source = True
            continue
        if _LOG_LINE_RE.match(raw_line):
            continue
        if _BOX_BORDER_RE.match(raw_line) or _BOX_TITLE_BORDER_RE.match(raw_line):
            continue
        side_match = _BOX_SIDE_RE.match(raw_line)
        if side_match:
            lines.append(side_match.group(1).strip())
            continue
        lines.append(raw_line)
    return "\n".join(lines).strip()


def _extract_worker_answer(raw: str) -> str:
    """Extract only the clean answer from worker stdout."""
    if not raw:
        return ""
    envelope = _parse_json_envelope(raw)
    if envelope is not None:
        result = envelope.get("result")
        if isinstance(result, str):
            return _strip_terminal_control(result).strip()
        return ""
    return _strip_cli_chrome(_strip_terminal_control(raw))


def _extract_error_reason(raw: str) -> str:
    """Extract a concise failure reason without tracebacks, banners, or raw JSON."""
    if not raw:
        return ""
    cleaned = _strip_terminal_control(raw)
    if "Traceback (most recent call last):" in cleaned:
        tail = cleaned.rsplit("Traceback (most recent call last):", 1)[-1]
        for line in reversed(tail.splitlines()):
            stripped = line.strip()
            if stripped and not line.startswith((" ", "\t")):
                return stripped
    envelope = _parse_json_envelope(cleaned)
    if envelope is not None:
        for field in ("result", "error", "message"):
            val = envelope.get(field)
            if isinstance(val, str) and val.strip():
                return _strip_terminal_control(val).strip()
        return ""
    return _strip_cli_chrome(cleaned)


def clean_outcome_detail(detail: str, status: str) -> str:
    """Clean a stored kanban outcome detail before delivering it to a chat."""
    if not detail:
        return ""
    if status == "done":
        return _extract_worker_answer(detail)
    match = _EXIT_CODE_PREFIX_RE.match(detail.strip())
    if match:
        code, payload = match.group(1), match.group(2)
        reason = _extract_error_reason(payload)
        return reason or f"Task failed (exit code {code})"
    if "Traceback (most recent call last):" in detail or _parse_json_envelope(detail) is not None:
        return _extract_error_reason(detail)
    return _strip_cli_chrome(_strip_terminal_control(detail))


class KanbanDispatcher:
    """Kanban task dispatcher that claims ready tasks and spawns workers."""
    
    def __init__(
        self,
        max_concurrent: int = 3,
        poll_interval: float = 5.0,
        claim_ttl_seconds: Optional[int] = None,
        stale_timeout_seconds: Optional[int] = None,
    ):
        """
        Initialize kanban dispatcher.
        
        Args:
            max_concurrent: Maximum concurrent task executions
            poll_interval: Seconds between task polling
            claim_ttl_seconds: Claim lease duration; reclaimable after expiry.
                Defaults to PRAISONAI_KANBAN_CLAIM_TTL (900s).
            stale_timeout_seconds: Heartbeat staleness threshold for reclaim.
                Defaults to PRAISONAI_KANBAN_STALE_TIMEOUT (1800s).
        """
        self.max_concurrent = max_concurrent
        self.poll_interval = poll_interval
        self.claim_ttl_seconds = (
            claim_ttl_seconds
            if claim_ttl_seconds is not None
            else _env_int('PRAISONAI_KANBAN_CLAIM_TTL', 900)
        )
        self.stale_timeout_seconds = (
            stale_timeout_seconds
            if stale_timeout_seconds is not None
            else _env_int('PRAISONAI_KANBAN_STALE_TIMEOUT', 1800)
        )
        self.running_tasks: Dict[str, subprocess.Popen] = {}
        self._task_runs: Dict[str, int] = {}  # task_id -> open run_id
        self._pending_run_closes: Dict[int, Dict[str, Any]] = {}
        self.worker_id = f"gateway_{os.getpid()}"

    # Serialises blocking git/SQLite work handed to worker threads, so two
    # integrations never run git concurrently in the same base checkout.
    _blocking_lock = threading.Lock()

    async def _run_blocking(self, fn, *args):
        """Run a blocking (git / SQLite) helper off the event loop."""
        def _locked():
            with self._blocking_lock:
                return fn(*args)
        return await asyncio.to_thread(_locked)

    def _close_run_safe(self, store, run_id, outcome, *, summary=None, metadata=None, error=None) -> bool:
        """Close a run, swallowing errors so dispatch stays resilient.

        Returns True when the run was closed, False on a transient store error
        so the caller can keep tracking the open run id and retry the close
        on a later cycle instead of leaving stale active-run state behind.
        """
        try:
            store.close_run(run_id, outcome, summary=summary, metadata=metadata, error=error)
            self._pending_run_closes.pop(run_id, None)
            return True
        except Exception as e:
            self._pending_run_closes[run_id] = {
                'outcome': outcome, 'summary': summary,
                'metadata': metadata, 'error': error,
            }
            logger.warning(f"Failed to close run {run_id} ({outcome}): {e}")
            return False

    def _record_failure_safe(self, store, task_id, *, error=None, run_id=None):
        """Record a failure / circuit-breaker check, swallowing errors.

        Returns a tri-state:
            True  -> task was auto-blocked (circuit broken)
            False -> below the retry limit; safe to release for retry
            None  -> failure accounting did NOT persist; do not blindly retry
        """
        try:
            return store.record_failure(task_id, error=error, run_id=run_id)
        except Exception as e:
            logger.warning(f"Failed to record failure for task {task_id}: {e}")
            return None
        
    def _retry_pending_run_closes(self, store):
        """Retry closing runs whose close failed transiently on a prior cycle.

        Replay the original outcome and fields, even after process/log cleanup
        or a later attempt replaces the task's active run. A failed database
        write must not turn a completed worker into a failed run.
        """
        for run_id, fields in list(self._pending_run_closes.items()):
            if self._close_run_safe(store, run_id, **fields):
                for task_id, tracked_run in list(self._task_runs.items()):
                    if tracked_run == run_id:
                        self._task_runs.pop(task_id)

    def _get_kanban_store(self):
        """Get kanban store instance."""
        try:
            from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore
            return SQLiteKanbanStore()
        except ImportError:
            logger.error("Kanban store not available")
            return None
    
    def _kanban_event_id(self, event_name: str) -> str:
        """Resolve a HookEvent name to its canonical event id.

        Maps an enum member name (e.g. ``"KANBAN_TASK_MOVED"``) to its
        canonical value (e.g. ``"kanban_task_moved"``) so hook subscribers
        listening on the real event id receive it. Falls back to the
        provided name if the hooks package is unavailable.

        Args:
            event_name: HookEvent member name.

        Returns:
            Canonical event id string, or ``event_name`` on failure.
        """
        try:
            from praisonaiagents.hooks.types import HookEvent
            return HookEvent[event_name].value
        except Exception:
            return event_name

    def _fire_hook_event(self, event_type: str, task_data: Dict[str, Any]):
        """Fire a kanban hook event (when the hooks package is available).

        Reserved for transitions the *store* cannot announce for itself.
        Everything that goes through ``create_task``/``claim_task``/
        ``move_task``/``record_failure`` is emitted by the store, which is the
        chokepoint every writer shares; firing it here as well would deliver
        each transition twice to the same subscriber.
        """
        try:
            # Try to import and fire hook events from praisonaiagents
            from praisonaiagents.hooks import fire_hook
            fire_hook(event_type, task_data)
        except (ImportError, AttributeError):
            # Hook system not available, just log
            logger.debug(f"Hook event {event_type}: {task_data.get('task_id', 'unknown')}")
    
    async def dispatch_once(self) -> int:
        """
        Single dispatch cycle: claim ready tasks and spawn workers.
        
        Returns:
            Number of tasks spawned in this cycle
        """
        store = self._get_kanban_store()
        if not store:
            return 0
        
        # Clean up completed processes first. Integration runs several git
        # commands, so keep it off the event loop.
        await self._run_blocking(self._cleanup_completed_tasks, store)

        # Prove liveness for our own children before the reclaim sweep runs,
        # so a healthy long-running worker is never mistaken for a stale one.
        self._heartbeat_children(store)

        # Reclaim stale/crashed claims before dispatching new work so that
        # tasks stranded by dead workers return to 'ready' and get re-dispatched.
        self._reclaim_stale_claims(store)
        
        # Promote dependency-driven tasks before claiming so a completed
        # parent advances its children to 'ready' on the next tick.
        self._promote_ready(store)
        
        if _new_work_is_paused():
            logger.info("Kanban tasks are waiting: the operator has paused new work")
            return 0

        # Check how many slots we have available
        available_slots = self.max_concurrent - len(self.running_tasks)
        if available_slots <= 0:
            logger.debug(f"No available slots (running: {len(self.running_tasks)})")
            return 0
        
        # Get ready tasks
        ready_tasks = store.list_tasks({'status': 'ready'})
        if not ready_tasks:
            logger.debug("No ready tasks found")
            return 0
        
        spawned = 0
        for task in ready_tasks[:available_slots]:
            live = self.running_tasks.get(task.id)
            if live is not None and live.poll() is None:
                # Never overwrite the handle of a still-running worker.
                logger.error(
                    "Task %s is 'ready' but its worker (pid %s) is still running; "
                    "skipping re-dispatch", task.id, live.pid,
                )
                continue
            try:
                # Try to claim the task atomically with a lease + owner PID.
                claimed = self._claim_task(store, task)
                if not claimed:
                    logger.debug(f"Failed to claim task {task.id} (already claimed)")
                    continue
                
                # Open a run (attempt) for this claim so failures/retries
                # have a durable, structured record. If we cannot create the
                # run row, do not spawn: release the claim and skip so the
                # attempt is never left without durable history.
                try:
                    run_id = store.start_run(task.id, profile=self.worker_id)
                except Exception as run_err:
                    logger.warning(f"Failed to start run for task {task.id}: {run_err}")
                    try:
                        store.release_claim(task.id, self.worker_id)
                    except Exception as release_err:
                        logger.error(
                            "Failed to release claim after run-start failure for %s: %s",
                            task.id, release_err, exc_info=True,
                        )
                    continue

                # Spawn worker process. If the dispatcher is stopped while the
                # worktree is being prepared, no worker exists yet: close the
                # run and hand the claim back before propagating.
                try:
                    success = await self._spawn_worker(task, store)
                except asyncio.CancelledError:
                    self._close_run_safe(
                        store, run_id, 'failed',
                        error='Dispatcher stopped before worker spawn',
                    )
                    try:
                        store.release_claim(task.id, self.worker_id)
                    except Exception as release_err:
                        logger.error(
                            "Failed to release claim for %s on cancel: %s",
                            task.id, release_err,
                        )
                    raise
                if not success:
                    # Failed to spawn: close run as failed, count it, and only
                    # release the claim for retry when the failure was recorded
                    # AND the task was not circuit-broken.
                    self._close_run_safe(
                        store, run_id, 'failed',
                        error='Failed to spawn worker process'
                    )
                    circuit_broken = self._record_failure_safe(
                        store, task.id, error='Failed to spawn worker process', run_id=run_id
                    )
                    if circuit_broken is False:
                        store.release_claim(task.id, self.worker_id, run_id=run_id)
                    continue

                # Worker is now running. From here on we MUST NOT release the
                # claim on error: doing so would return the task to 'ready' and
                # let another dispatcher spawn a duplicate while this worker is
                # still executing. Post-spawn bookkeeping is therefore isolated.
                spawned += 1
                self._task_runs[task.id] = run_id
                try:
                    # Record the spawned worker's PID against the claim so the
                    # reclaim loop can detect a crashed/killed worker.
                    self._record_worker_pid(store, task.id)

                    # KANBAN_TASK_CLAIMED is emitted by store.claim_task()
                    # above, which is the transition that actually won the CAS.
                except Exception as post_spawn_err:
                    # Never release the claim for an already-running worker.
                    logger.error(
                        "Post-spawn bookkeeping failed for task %s (worker still "
                        "running); leaving claim intact: %s",
                        task.id, post_spawn_err,
                        exc_info=True,
                    )
            except Exception as e:
                logger.error(f"Error processing task {task.id}: {e}")
                # Only release the claim if we never spawned a worker for it.
                # If a worker is already running, releasing would risk a
                # duplicate run; the reclaim loop will recover it if it dies.
                if task.id in self.running_tasks:
                    logger.warning(
                        "Task %s has a running worker; not releasing claim despite error",
                        task.id,
                    )
                    continue
                # Release claim on error (no worker spawned)
                try:
                    store.release_claim(task.id, self.worker_id)
                except Exception as release_err:
                    logger.error(
                        "Failed to release claim for task %s (worker %s); task may be stuck "
                        "in 'claimed' state until manually released: %s",
                        task.id, self.worker_id, release_err,
                        exc_info=True,
                    )
        
        if spawned > 0:
            logger.info(f"Spawned {spawned} kanban task workers")
        
        return spawned
    
    def _promote_ready(self, store: Any) -> List[str]:
        """Promote dependency-driven tasks to 'ready' and fire move events.

        Runs once per dispatch tick before claiming. Delegates the promotion
        algorithm to the store's ``recompute_ready`` (when available) so that
        children whose parents are all terminal become claimable.

        Args:
            store: Kanban store instance.

        Returns:
            List of task IDs promoted to 'ready' this tick.
        """
        recompute = getattr(store, "recompute_ready", None)
        if not callable(recompute):
            return []

        try:
            promoted = recompute() or []
        except Exception as e:
            logger.error(f"Error recomputing ready tasks: {e}")
            return []

        for task_id in promoted:
            try:
                task = store.get_task(task_id)
            except Exception:
                task = None
            task_dict = task.to_dict() if task and hasattr(task, 'to_dict') else None
            if task_dict is None:
                # Promotion already committed; if we can't read the task back,
                # skip emitting an event with an empty payload so consumers
                # never receive a moved event for a task they can't resolve.
                logger.debug(
                    "Promoted task %s could not be read back; skipping move event",
                    task_id,
                )
                continue
            self._fire_hook_event(self._kanban_event_id('KANBAN_TASK_MOVED'), {
                'task_id': task_id,
                'to_status': 'ready',
                'task': task_dict,
            })

        if promoted:
            logger.info(f"Promoted {len(promoted)} kanban task(s) to ready")

        return promoted

    def _claim_task(self, store: Any, task: Any) -> bool:
        """Claim a task with a lease, falling back for older stores."""
        try:
            return store.claim_task(
                task.id, self.worker_id,
                ttl_seconds=self.claim_ttl_seconds,
                worker_pid=os.getpid(),
            )
        except TypeError:
            # Backward compatibility with stores lacking the lease signature.
            return store.claim_task(task.id, self.worker_id)

    def _record_worker_pid(self, store: Any, task_id: str):
        """Associate the spawned worker's PID with the claim for liveness checks."""
        process = self.running_tasks.get(task_id)
        if process is None or not hasattr(store, 'heartbeat'):
            return
        try:
            self._set_worker_pid(store, task_id, process.pid)
        except Exception as e:
            logger.debug(f"Could not record worker PID for task {task_id}: {e}")

    def _set_worker_pid(self, store: Any, task_id: str, pid: int):
        """Best-effort direct update of worker_pid on the claim row."""
        get_conn = getattr(store, '_get_connection', None)
        if get_conn is None:
            return
        from datetime import datetime, timezone
        with get_conn() as conn:
            conn.execute(
                "UPDATE tasks SET worker_pid = ?, last_heartbeat_at = ? "
                "WHERE id = ? AND claim_lock = ?",
                (pid, datetime.now(timezone.utc).isoformat(), task_id, self.worker_id),
            )

    def _heartbeat_children(self, store: Any):
        """Renew lease + heartbeat for every child worker that is still alive.

        The spawned worker cannot heartbeat for itself, so the supervisor that
        holds its ``Popen`` handle does it. If the claim is gone (an operator
        released or moved the card), the child is terminated rather than left
        running unowned.
        """
        beat = getattr(store, 'heartbeat', None)
        if beat is None:
            return
        for task_id, process in list(self.running_tasks.items()):
            if process.poll() is not None:
                continue
            try:
                owned = beat(task_id, self.worker_id, ttl_seconds=self.claim_ttl_seconds)
            except Exception as e:
                logger.debug(f"Heartbeat for task {task_id} failed: {e}")
                continue
            if not owned:
                logger.warning(
                    f"Lost claim on task {task_id} while worker {process.pid} "
                    f"was running; terminating it"
                )
                self._terminate_unowned(store, task_id, process)

    def _terminate_unowned(self, store: Any, task_id: str, process: subprocess.Popen):
        """Stop a child whose claim is no longer ours and forget its tracking."""
        try:
            process.terminate()
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
        except OSError as e:
            logger.error(f"Failed to terminate worker for task {task_id}: {e}")
        self.running_tasks.pop(task_id, None)
        entry = getattr(self, '_worktrees', {}).get(task_id)
        if entry:
            # Lossless teardown: keep tracking (and say why) if work remains.
            preserved = self._remove_worktree(*entry)
            if preserved is None:
                self._worktrees.pop(task_id, None)
            else:
                try:
                    store.add_comment(
                        task_id, self.worker_id,
                        f"worktree_preserved at {entry[0]}: {preserved}",
                    )
                except Exception:
                    pass
        _unlink_quiet(getattr(self, '_temp_logs', {}).pop(task_id, None))
        _unlink_quiet(getattr(self, '_temp_err_logs', {}).pop(task_id, None))
        run_id = self._task_runs.get(task_id)
        if run_id is None or self._close_run_safe(
            store, run_id, 'failed',
            error='Claim lost while worker was running; worker terminated',
        ):
            self._task_runs.pop(task_id, None)

    def _reclaim_stale_claims(self, store: Any):
        """Sweep running tasks and reclaim those stranded by dead/stale workers."""
        try:
            reclaimed = store.reclaim_stale_claims_with_runs(
                stale_timeout_seconds=self.stale_timeout_seconds
            )
        except Exception as e:
            logger.error(f"Error during stale-claim reclamation: {e}")
            return

        for task_id, run_id in reclaimed.items():
            logger.warning(f"Reclaimed stale kanban task {task_id} back to 'ready'")
            # The store closed the abandoned run as 'crashed' atomically with
            # the reclaim; count the attempt so the circuit breaker sees it.
            self._record_failure_safe(
                store, task_id, error='Worker died or went stale; claim reclaimed', run_id=run_id
            )
            # The running -> ready transition is announced as
            # KANBAN_TASK_MOVED (reclaimed=True) by the store itself;
            # 'KANBAN_TASK_RECLAIMED' was never a HookEvent member and so
            # reached no subscriber.

    _SAFE_TASK_ID = re.compile(r"^[A-Za-z0-9._-]+$")

    def _safe_task_id(self, task_id: str) -> Optional[str]:
        """Validate a task id for safe use as a path component and git ref.

        A store accepts caller-supplied ids, so before an id is used as both a
        filesystem path segment and a ``kanban/<id>`` branch suffix it must be
        constrained to a conservative charset. Reject traversal (``..``, ``/``,
        leading ``.``) and any character git refs disallow so isolation setup
        cannot escape the worktree root or fail open.
        """
        if not task_id or not self._SAFE_TASK_ID.match(task_id):
            return None
        if task_id in ('.', '..') or task_id.startswith('.'):
            return None
        return task_id

    def _repo_dir(self) -> str:
        """The base repository all git worktree/merge operations run inside.

        Anchoring to an explicit directory (env override, else the process
        cwd resolved once) keeps branch discovery, worktree creation, merge and
        commit consistent even if the process working directory later changes.
        """
        return os.environ.get("PRAISONAI_KANBAN_REPO_DIR") or os.getcwd()

    def _run_git(self, *args: str, cwd: Optional[str] = None) -> subprocess.CompletedProcess:
        """Run a git command, defaulting to the base repository directory.

        A thin subprocess wrapper so worktree isolation stays self-contained in
        the wrapper without pulling in a Tier-2 package dependency.

        Bounded via :func:`run_guarded`: the dispatcher calls this from inside
        the gateway's event loop, so a git command blocked on a credential
        prompt or an ``index.lock`` would otherwise stall every WebSocket
        client indefinitely. On timeout the result carries returncode 124 and
        a diagnosis in stderr, which the existing ``returncode == 0`` checks
        already treat as failure.

        The ceiling is deliberately generous — worktree creation and merges on
        a large repository are legitimately slow, and the goal is to bound a
        hang, not to fail slow-but-healthy work.
        """
        return run_guarded(
            ["git", *args],
            cwd=cwd or self._repo_dir(),
            timeout=_git_timeout(),
        )

    def _worktree_root(self) -> str:
        """Base directory that holds one worktree per isolated task."""
        from .._paths import resolve_home_path

        return str(resolve_home_path("kanban", "worktrees"))

    def _base_branch(self) -> str:
        """The branch task worktrees branch from and integrate back into."""
        result = self._run_git("rev-parse", "--abbrev-ref", "HEAD")
        branch = result.stdout.strip() if result.returncode == 0 else ""
        return branch or os.environ.get("PRAISONAI_KANBAN_BASE_BRANCH", "main")

    def _prepare_worktree(self, task: Any, store: Any) -> Optional[str]:
        """Create a dedicated git worktree + branch for an isolated task.

        Returns the worktree path on success, or ``None`` when isolation could
        not be set up (caller then blocks the task rather than silently sharing
        the workspace).
        """
        safe_id = self._safe_task_id(task.id)
        if safe_id is None:
            logger.warning(
                "Refusing to create worktree for task %s: unsafe id for path/ref",
                task.id,
            )
            return None
        root = os.path.realpath(self._worktree_root())
        path = os.path.realpath(os.path.join(root, safe_id))
        # Defence in depth: the resolved path must stay under the root.
        if os.path.commonpath([root, path]) != root:
            logger.warning(
                "Refusing to create worktree for task %s: path escapes root", task.id,
            )
            return None
        branch = f"kanban/{safe_id}"
        try:
            os.makedirs(root, exist_ok=True)
            base = self._base_branch()
            result = self._run_git("worktree", "add", path, "-b", branch, base)
            if result.returncode != 0:
                logger.warning(
                    "Failed to create worktree for task %s: %s",
                    task.id, result.stderr.strip(),
                )
                return None
            # Persist branch/worktree on the task row for auditability.
            try:
                store.update_task(task.id, {"branch": branch, "worktree_path": path})
            except Exception as persist_err:
                logger.debug(
                    "Could not persist worktree metadata for task %s: %s",
                    task.id, persist_err,
                )
            return path
        except Exception as e:
            logger.warning(f"Error preparing worktree for task {task.id}: {e}")
            return None

    def _worktree_outstanding_work(self, path: str, branch: str) -> Optional[str]:
        """Detect work a worktree still holds that removal would destroy.

        Lossless-only guard (Refinement 2): a dispatcher must never be the thing
        that silently destroys work a worker produced but failed to integrate.
        Returns a human-readable reason when the worktree is **dirty** (has
        uncommitted changes) or its branch has commits **not yet in base**
        (ahead-count > 0); returns ``None`` when the worktree is safe to remove.
        Any error inspecting the tree is treated as "outstanding" so we err
        toward preservation, never toward destruction.
        """
        try:
            status = self._run_git("status", "--porcelain", cwd=path)
            if status.returncode != 0:
                return f"could not read worktree status: {status.stderr.strip()}"
            if status.stdout.strip():
                return "worktree has uncommitted changes"
            base = self._base_branch()
            ahead = self._run_git(
                "rev-list", "--count", f"{base}..{branch}", cwd=path
            )
            if ahead.returncode != 0:
                return f"could not compute ahead-count: {ahead.stderr.strip()}"
            count = ahead.stdout.strip()
            if count and count != "0":
                return f"branch has {count} commit(s) not in {base}"
            return None
        except Exception as e:
            return f"error inspecting worktree: {e}"

    def _remove_worktree(self, path: str, branch: Optional[str] = None,
                         *, force: bool = False) -> Optional[str]:
        """Tear down a task worktree, losslessly by default.

        Unless ``force`` is set, refuse to remove a worktree that still holds
        outstanding work (dirty tree or unmerged commits): keep it and return
        the preservation reason so the caller can record it. Removal with
        outstanding work is an explicit force operation only. Returns ``None``
        only when the worktree was actually removed; otherwise returns a reason
        string (preservation guard, failed ``git worktree remove``, or
        exception) so the caller keeps tracking it instead of orphaning it.
        """
        if not force and branch is not None:
            reason = self._worktree_outstanding_work(path, branch)
            if reason is not None:
                logger.warning(
                    "Preserving worktree %s (not removing): %s", path, reason,
                )
                return reason
        try:
            result = self._run_git("worktree", "remove", "--force", path)
            if result.returncode != 0:
                # Removal failed: the worktree is still on disk. Surface the
                # reason so the caller does not drop tracking and leave an
                # orphaned worktree/branch behind.
                detail = result.stderr.strip() or f"exit code {result.returncode}"
                logger.warning(f"worktree remove failed for {path}: {detail}")
                return f"worktree removal failed: {detail}"
        except Exception as e:
            logger.warning(f"Error removing worktree {path}: {e}")
            return f"worktree removal error: {e}"
        return None

    def _discard_worktree(self, path: str, branch: str) -> None:
        """Remove a worktree and branch that no worker ever used."""
        if self._remove_worktree(path, force=True) is None:
            self._run_git("branch", "-D", branch)

    def _commit_worktree_changes(self, path: str, branch: str) -> None:
        """Commit any uncommitted edits the worker left in its worktree.

        A worker may finish successfully without committing (it just edits
        files). Without this, the branch would equal base, the merge would be a
        no-op, and tearing the worktree down would silently discard the work.
        Committing first makes the edits part of ``branch`` so integration can
        merge them. No-op when the tree is clean.
        """
        status = self._run_git("status", "--porcelain", cwd=path)
        if status.returncode != 0 or not status.stdout.strip():
            return
        self._run_git("add", "-A", cwd=path)
        self._run_git(
            "-c", "user.email=kanban@praisonai.local",
            "-c", "user.name=PraisonAI Kanban",
            "commit", "--no-edit", "-m", f"kanban worker output for {branch}",
            cwd=path,
        )

    def _try_integrate(self, branch: str) -> tuple:
        """Merge ``branch`` into the base branch; detect conflicts.

        Returns ``(ok, conflicted_files)``. On conflict the merge is aborted so
        the base branch is left untouched rather than silently overwritten. A
        merge that leaves the index in an unfinished state, or a failed commit,
        also returns ``ok=False`` so the caller never marks such a task done.
        """
        result = self._run_git("merge", "--no-ff", "--no-commit", branch)
        if result.returncode != 0:
            diff = self._run_git("diff", "--name-only", "--diff-filter=U")
            files = [f for f in diff.stdout.splitlines() if f.strip()]
            self._run_git("merge", "--abort")
            # A non-conflict merge failure (dirty tree, lock, missing branch)
            # leaves no unmerged files; surface it as a non-clean integration
            # with the git error so the task is blocked rather than lost.
            if not files:
                files = [f"merge failed: {result.stderr.strip()}"]
            return False, files
        commit = self._run_git("commit", "--no-edit", "-m", f"integrate {branch}")
        if commit.returncode != 0:
            # The merge staged cleanly but the commit was rejected (hook,
            # missing identity, signing, disk). Do not report success and do
            # not leave the base checkout mid-merge: abort back to a clean base.
            self._run_git("merge", "--abort")
            return False, [f"integration commit failed: {commit.stderr.strip()}"]
        return True, []

    def _integrate_worktree(self, task_id: str, store: Any, run_id: Any = None) -> bool:
        """Integrate a completed task's worktree branch back into base.

        Returns True when the task must NOT be marked 'done' (a merge conflict
        or an integration failure routed it to 'blocked'). Returns False only
        when there is no worktree or the branch merged cleanly (caller proceeds
        with the normal completion path). On a clean merge the worktree is torn
        down; on any failure it is left in place for inspection.
        """
        entry = getattr(self, '_worktrees', {}).get(task_id)
        if not entry:
            return False
        path, branch = entry
        try:
            # Capture uncommitted worker edits before integrating, otherwise a
            # clean-but-empty merge would tear the worktree down and lose them.
            self._commit_worktree_changes(path, branch)
            ok, files = self._try_integrate(branch)
        except Exception as e:
            # An unexpected integration error (e.g. git missing) must block the
            # task, never fall through to 'done' with an unmerged branch.
            logger.error(f"Error integrating worktree for task {task_id}: {e}")
            ok, files = False, [f"integration error: {e}"]

        if not ok:
            # Conflict / failure: route to blocked with detail, leave the
            # worktree in place for inspection instead of overwriting base or
            # discarding work.
            try:
                store.move_task(task_id, 'blocked')
            except Exception as move_err:
                logger.error(f"Failed to block conflicted task {task_id}: {move_err}")
            try:
                store.add_comment(
                    task_id, self.worker_id,
                    f"merge conflict integrating {branch} into base; "
                    f"conflicted files: {files}"
                )
            except Exception:
                pass
            if run_id is not None:
                self._close_run_safe(
                    store, run_id, 'blocked',
                    error=f"merge conflict in: {files}",
                )
            # KANBAN_TASK_BLOCKED is emitted by the move_task('blocked')
            # above; the conflicted files are recorded on the task comment.
            logger.warning(f"Task {task_id} blocked: merge conflict in {files}")
            return True

        # Clean merge: tear down the worktree losslessly. A non-None result
        # means the worktree still exists on disk -- either the guard preserved
        # outstanding work (dirty/unmerged) or the removal itself failed. In
        # both cases keep the tracking entry and record the reason rather than
        # dropping it and orphaning the worktree.
        preserved = self._remove_worktree(path, branch)
        if preserved is not None:
            try:
                store.add_comment(
                    task_id, self.worker_id,
                    f"worktree_preserved at {path}: {preserved}",
                )
            except Exception:
                pass
        else:
            self._worktrees.pop(task_id, None)
        return False

    async def _spawn_worker(self, task: Any, store: Any) -> bool:
        """
        Spawn a worker process for the task.
        
        Args:
            task: Task object to execute
            store: Kanban store instance
            
        Returns:
            True if worker was spawned successfully
        """
        try:
            # Prepare environment variables
            env = os.environ.copy()
            env.update({
                'PRAISONAI_KANBAN_TASK': task.id,
                'PRAISONAI_KANBAN_BOARD': task.board,
                'PRAISONAI_KANBAN_WORKER': self.worker_id,
            })
            # The operator's `allow` rules answer on their command line, not for a card
            # that someone wrote to a bot for (see `apply_user_permissions`).
            env.pop('PRAISONAI_KANBAN_SERVED', None)
            made_for_others = getattr(store, 'made_for_others', None)
            if os.environ.get('PRAISONAI_KANBAN_ALLOW_RULES', '').strip().lower() not in ('1', 'true', 'yes', 'on') and (
                    made_for_others is None or made_for_others(task.id)):
                env['PRAISONAI_KANBAN_SERVED'] = '1'

            # Opt-in per-task worktree isolation. Default keeps today's shared
            # cwd so nothing regresses.
            worktree_path = None
            if getattr(task, 'workspace_kind', 'default') == 'worktree':
                prep = asyncio.ensure_future(
                    self._run_blocking(self._prepare_worktree, task, store)
                )
                try:
                    worktree_path = await asyncio.shield(prep)
                except asyncio.CancelledError:
                    # The thread keeps running after cancellation. Let it
                    # finish, then drop the fresh (unused) worktree and branch
                    # so a retry can recreate them with `worktree add -b`.
                    path = await asyncio.shield(prep)
                    if path:
                        await self._run_blocking(
                            self._discard_worktree, path,
                            f"kanban/{self._safe_task_id(task.id)}",
                        )
                    raise
                if worktree_path:
                    if not hasattr(self, '_worktrees'):
                        self._worktrees = {}
                    # Track under the same (validated) id used to build the
                    # branch/path so integration resolves the right entry.
                    self._worktrees[task.id] = (
                        worktree_path, f"kanban/{self._safe_task_id(task.id)}"
                    )

            # Build command to execute task
            # This could be configurable, but for now use a simple approach
            cmd = self._build_execution_command(task)
            
            logger.info(f"Spawning worker for task {task.id}: {' '.join(cmd)}")
            
            # Start process with separate stdout and stderr logs so warnings,
            # upgrade banners, and runtime logs never pollute the card answer.
            import tempfile
            temp_log_path = None
            temp_err_path = None
            try:
                with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.log') as temp_log:
                    temp_log_path = temp_log.name
                with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.err') as temp_err:
                    temp_err_path = temp_err.name

                with open(temp_log_path, 'w') as log_handle, open(temp_err_path, 'w') as err_handle:
                    process = subprocess.Popen(
                        cmd,
                        env=env,
                        # `run` adds piped input to its prompt, and an approval
                        # question would read it: not from the gateway's stdin.
                        stdin=subprocess.DEVNULL,
                        stdout=log_handle,
                        stderr=err_handle,
                        text=True,
                        cwd=worktree_path,
                        # Own process group so shutdown can stop the worker's
                        # descendants too (POSIX; ignored on Windows).
                        start_new_session=(os.name != 'nt'),
                    )
                # parent FDs closed here; child still has its duped copies
            except Exception:
                _unlink_quiet(temp_log_path)
                _unlink_quiet(temp_err_path)
                raise

            # Store log paths for later cleanup
            if not hasattr(self, '_temp_logs'):
                self._temp_logs = {}
            if not hasattr(self, '_temp_err_logs'):
                self._temp_err_logs = {}
            self._temp_logs[task.id] = temp_log_path
            self._temp_err_logs[task.id] = temp_err_path
            
            # Track the running task
            self.running_tasks[task.id] = process
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to spawn worker for task {task.id}: {e}")
            return False
    
    def _build_execution_command(self, task: Any) -> List[str]:
        """
        Build the command to execute a kanban task.
        
        This is a simplified implementation. In a full system, this would:
        1. Parse task.body for specific execution instructions
        2. Route to different executors based on task metadata
        3. Support various agent configurations
        
        Args:
            task: Task to build command for
            
        Returns:
            Command as list of strings
        """
        # Default: use praisonai-code run --output json so stdout carries only
        # the structured answer envelope without banners or Rich chrome.
        import shutil
        import sys

        runner = shutil.which("praisonai-code") or sys.executable
        prompt = f'Task: {task.title}\n\nDetails: {task.body}'
        if runner == sys.executable:
            return [
                runner,
                "-m",
                "praisonai_code",
                "run",
                "--output",
                "json",
                prompt,
            ]
        return [
            runner,
            "run",
            "--output",
            "json",
            prompt,
        ]
    
    def _cleanup_completed_tasks(self, store: Any):
        """
        Clean up completed task processes and update their status.
        
        Args:
            store: Kanban store instance
        """
        # Retry any run closes that did not persist on a previous cycle. Those
        # run ids are retained in _task_runs but their task is no longer in
        # running_tasks, so the per-process loop below would never revisit them
        # and the open run / stale current_run_id would linger until shutdown.
        self._retry_pending_run_closes(store)

        completed = []
        
        for task_id, process in self.running_tasks.items():
            poll_result = process.poll()
            
            if poll_result is not None:
                # Process completed
                completed.append(task_id)
                run_id = self._task_runs.get(task_id)

                try:
                    # Get return code
                    return_code = process.returncode
                    
                    # Read stdout and stderr from their separate temp log files
                    stdout_data = ""
                    if hasattr(self, '_temp_logs') and task_id in self._temp_logs:
                        try:
                            with open(self._temp_logs[task_id], 'r') as f:
                                stdout_data = f.read()
                        except Exception as e:
                            logger.warning(f"Failed to read log for task {task_id}: {e}")
                            stdout_data = f"<log read error: {e}>"
                    else:
                        stdout_data = "<no log available>"

                    stderr_data = ""
                    if hasattr(self, '_temp_err_logs') and task_id in self._temp_err_logs:
                        try:
                            with open(self._temp_err_logs[task_id], 'r') as f:
                                stderr_data = f.read()
                        except Exception as e:
                            logger.debug(f"Failed to read stderr log for task {task_id}: {e}")
                    
                    # Update task based on exit code
                    if return_code == 0:
                        # Integrate an isolated worktree branch before marking
                        # done. On merge conflict, route to 'blocked' with the
                        # conflict detail instead of silently overwriting.
                        if self._integrate_worktree(task_id, store, run_id):
                            self._task_runs.pop(task_id, None)
                            continue
                        answer = _extract_worker_answer(stdout_data)
                        # Success - mark as done FIRST so the terminal transition
                        # is the durable commit. If move_task fails the task stays
                        # claimed (not released for retry), avoiding a duplicate
                        # run of an already-successful worker.
                        # move_task to a terminal status clears the claim_lock
                        # so the finished task is no longer shown as owned.
                        store.move_task(task_id, 'done')
                        # Now record the completed run. Forget the run id only
                        # when the close persists; otherwise retry on next cycle.
                        if run_id is not None:
                            if self._close_run_safe(
                                store, run_id, 'completed',
                                summary=answer[:_MAX_SUMMARY_CHARS],
                                metadata={'return_code': return_code},
                            ):
                                self._task_runs.pop(task_id, None)
                        else:
                            self._task_runs.pop(task_id, None)
                        comment_body = (
                            f"Task completed successfully\n\nOutput:\n{answer[:500]}"
                            if answer
                            else "Task completed successfully"
                        )
                        store.add_comment(task_id, self.worker_id, comment_body)
                        
                        # KANBAN_TASK_DONE is emitted by the move_task('done')
                        # above. ('KANBAN_TASK_COMPLETED' was never a HookEvent
                        # member, so this site reached no subscriber.)

                        logger.info(f"Task {task_id} completed successfully")
                    else:
                        # Failed - close run as failed, count it, circuit-break.
                        # Forget the run id only once the close persists so a
                        # transient store error is retried on a later cycle.
                        envelope = _parse_json_envelope(stdout_data)
                        if envelope is not None:
                            reason = (
                                _extract_error_reason(stdout_data)
                                or _extract_error_reason(stderr_data)
                                or str(envelope.get('status') or 'failed')
                            )
                            failure_snippet = reason[:500]
                        elif stdout_data.strip():
                            cleaned = _extract_error_reason(stdout_data)
                            if cleaned:
                                failure_snippet = (
                                    stdout_data if cleaned == stdout_data.strip() else cleaned
                                )[:500]
                            else:
                                failure_snippet = _extract_error_reason(stderr_data)[:500]
                        elif stderr_data.strip():
                            failure_snippet = _extract_error_reason(stderr_data)[:500]
                        else:
                            failure_snippet = ""
                        error_text = (
                            f"exit code {return_code}: {failure_snippet}"
                            if failure_snippet
                            else f"exit code {return_code}"
                        )
                        if run_id is not None:
                            if self._close_run_safe(
                                store, run_id, 'failed',
                                metadata={'return_code': return_code},
                                error=error_text,
                            ):
                                self._task_runs.pop(task_id, None)
                        else:
                            self._task_runs.pop(task_id, None)
                        circuit_broken = self._record_failure_safe(
                            store, task_id, error=error_text, run_id=run_id
                        )
                        if circuit_broken is True:
                            # Task already auto-blocked by record_failure
                            store.add_comment(
                                task_id,
                                self.worker_id,
                                f"Auto-blocked after repeated failures (exit code "
                                f"{return_code})\n\nLast output:\n{failure_snippet}"
                            )
                        elif circuit_broken is False:
                            try:
                                released = store.release_claim(task_id, self.worker_id, run_id=run_id)
                            except Exception as release_err:
                                logger.warning(
                                    f"Failed to release claim for retry of {task_id}: {release_err}"
                                )
                            else:
                                if released:
                                    store.add_comment(
                                        task_id,
                                        self.worker_id,
                                        f"Task attempt failed with exit code {return_code} "
                                        f"(will retry)\n\nOutput:\n{failure_snippet}"
                                    )
                        else:
                            # Failure accounting did not persist: do NOT blindly
                            # release for retry, which could bypass the circuit
                            # breaker indefinitely. Leave the claim in place.
                            store.add_comment(
                                task_id,
                                self.worker_id,
                                f"Task attempt failed with exit code {return_code}, "
                                f"but failure accounting did not persist; not "
                                f"auto-releasing for retry.\n\nOutput:\n{failure_snippet}"
                            )
                        
                        # KANBAN_TASK_FAILED is emitted by store.record_failure()
                        # above (with the attempt counter and circuit-breaker
                        # state); the exit code travels in its ``error``.

                        logger.warning(
                            f"Task {task_id} failed with code {return_code} "
                            f"(circuit_broken={circuit_broken})"
                        )
                
                except Exception as e:
                    logger.error(f"Error processing completed task {task_id}: {e}")
                    if (
                        run_id is not None
                        and self._task_runs.get(task_id) == run_id
                        and run_id not in self._pending_run_closes
                    ):
                        if self._close_run_safe(
                            store, run_id, 'failed',
                            error=f"Cleanup failed before closing run: {e}",
                        ):
                            self._task_runs.pop(task_id, None)
                    # Release only the claim associated with this attempt.
                    try:
                        store.release_claim(task_id, self.worker_id, run_id=run_id)
                    except Exception as release_err:
                        logger.error(
                            "Failed to release claim during cleanup for task %s: %s",
                            task_id, release_err,
                            exc_info=True,
                        )
        
        # Remove completed tasks from tracking and clean up temp logs
        for task_id in completed:
            del self.running_tasks[task_id]

            # Clean up temporary stdout and stderr log files
            if hasattr(self, '_temp_logs') and task_id in self._temp_logs:
                _unlink_quiet(self._temp_logs.pop(task_id, None))
            if hasattr(self, '_temp_err_logs') and task_id in self._temp_err_logs:
                _unlink_quiet(self._temp_err_logs.pop(task_id, None))
    
    async def run_forever(self):
        """
        Run the dispatcher loop forever.
        """
        logger.info(f"Starting kanban dispatcher (max_concurrent={self.max_concurrent})")
        
        while True:
            try:
                await self.dispatch_once()
                await asyncio.sleep(self.poll_interval)
                
            except asyncio.CancelledError:
                logger.info("Kanban dispatcher cancelled")
                break
            except Exception as e:
                logger.error(f"Dispatcher error: {e}")
                await asyncio.sleep(self.poll_interval)
        
        # Cleanup on exit
        await self._shutdown()
    
    async def _shutdown(self, timeout: float = 30.0):
        """Clean shutdown - wait for running tasks, then terminate remaining workers."""
        if self.running_tasks:
            logger.info(f"Waiting for {len(self.running_tasks)} running tasks to complete...")
            
            # Give tasks up to ``timeout`` seconds to complete gracefully
            grace = max(0.0, float(timeout))
            start_time = time.time()
            
            while self.running_tasks and (time.time() - start_time) < grace:
                store = self._get_kanban_store()
                if store:
                    await self._run_blocking(self._cleanup_completed_tasks, store)
                if not self.running_tasks:
                    break
                remaining = grace - (time.time() - start_time)
                if remaining <= 0:
                    break
                await asyncio.sleep(min(1.0, remaining))
            
            if self.running_tasks:
                # Force terminate remaining tasks: signal every worker group
                # first, then wait for them together off the event loop.
                store = self._get_kanban_store()
                for task_id, process in self.running_tasks.items():
                    logger.warning(f"Force terminating task {task_id}")
                    _terminate_worker(process)
                await asyncio.gather(*(
                    asyncio.to_thread(_wait_quiet, process, 5)
                    for process in self.running_tasks.values()
                ))
                for task_id, process in self.running_tasks.items():
                    if process.poll() is None:
                        logger.warning(f"Task {task_id} did not terminate in 5s; sending SIGKILL")
                    # Even if the worker exited, a descendant may have ignored
                    # SIGTERM, so always finish off the whole group.
                    _kill_worker_group(process)

                for task_id in list(self.running_tasks):
                    # Close any open run for the interrupted attempt so we do not
                    # leave dangling task_runs rows / stale current_run_id pointers.
                    run_id = self._task_runs.pop(task_id, None)
                    if store is not None and run_id is not None:
                        self._close_run_safe(
                            store, run_id, 'failed',
                            error='Dispatcher shutdown terminated worker before completion',
                        )
                    if hasattr(self, '_temp_logs'):
                        _unlink_quiet(self._temp_logs.pop(task_id, None))
                    if hasattr(self, '_temp_err_logs'):
                        _unlink_quiet(self._temp_err_logs.pop(task_id, None))

                self.running_tasks.clear()
                self._task_runs.clear()

        if hasattr(self, '_temp_logs'):
            for path in list(self._temp_logs.values()):
                _unlink_quiet(path)
            self._temp_logs.clear()
        if hasattr(self, '_temp_err_logs'):
            for path in list(self._temp_err_logs.values()):
                _unlink_quiet(path)
            self._temp_err_logs.clear()
        
        logger.info("Kanban dispatcher shutdown complete")


def _terminate_worker(process: subprocess.Popen) -> None:
    """Ask a worker and its descendants to exit (SIGTERM to its group)."""
    try:
        if os.name != 'nt':
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except OSError:
        try:
            process.terminate()
        except OSError as err:
            logger.error(f"Failed to terminate worker {process.pid}: {err}")


def _kill_worker_group(process: subprocess.Popen) -> None:
    """SIGKILL a worker's group, even after the worker itself was reaped.

    The worker leads its own session, so its group id equals its pid and the
    group stays addressable while any descendant is alive.
    """
    if os.name == 'nt':
        if process.poll() is None:
            _kill_process_group(process)
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except OSError:
        pass  # group already empty
    if process.poll() is None:
        try:
            process.kill()
        except OSError:
            pass


def _wait_quiet(process: subprocess.Popen, timeout: float) -> None:
    """Wait for a process, ignoring a timeout (the caller escalates)."""
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass


# Global dispatcher management functions

# The pause of each gateway in this process, for as long as that gateway holds it.
_emergency_stops: "weakref.WeakSet[Any]" = weakref.WeakSet()


def add_emergency_stop(estop: Any) -> None:
    """Hold kanban tasks too while this gateway's pause is on."""
    _emergency_stops.add(estop)


def remove_emergency_stop(estop: Any) -> None:
    """Forget the pause of a gateway that no longer uses it."""
    _emergency_stops.discard(estop)


def _new_work_is_paused() -> bool:
    """Whether the operator holds new tasks.

    A dispatcher in another process than the gateway reads the same pause file
    from ``PRAISONAI_KANBAN_PAUSE_FILE``.
    """
    if any(estop.is_engaged() for estop in list(_emergency_stops)):
        return True
    path = os.environ.get('PRAISONAI_KANBAN_PAUSE_FILE', '').strip()
    if not path:
        return False
    from praisonaiagents.gateway.protocols import FileEmergencyStop

    return FileEmergencyStop(path).is_engaged()

async def start_kanban_dispatcher(max_concurrent: int = 3, poll_interval: float = 5.0):
    """
    Start the global kanban dispatcher.
    
    Args:
        max_concurrent: Maximum concurrent task executions
        poll_interval: Seconds between polling cycles
    """
    global _dispatcher_running, _dispatcher_task
    
    if _dispatcher_running:
        logger.warning("Kanban dispatcher already running")
        return
    
    # Opt-in: a card created by a chat runs a coding agent on the server, so
    # dispatch only starts when the operator explicitly sets PRAISONAI_KANBAN_DISPATCH=1.
    if not _is_dispatcher_enabled():
        logger.info("Kanban dispatcher disabled (set PRAISONAI_KANBAN_DISPATCH=1 to enable)")
        return
    
    dispatcher = KanbanDispatcher(max_concurrent, poll_interval)
    
    _dispatcher_task = asyncio.create_task(dispatcher.run_forever())
    _dispatcher_running = True
    
    logger.info("Kanban dispatcher started")


async def stop_kanban_dispatcher():
    """Stop the global kanban dispatcher."""
    global _dispatcher_running, _dispatcher_task
    
    if not _dispatcher_running or _dispatcher_task is None:
        return
    
    _dispatcher_task.cancel()
    
    try:
        await _dispatcher_task
    except asyncio.CancelledError:
        pass
    
    _dispatcher_running = False
    _dispatcher_task = None
    
    logger.info("Kanban dispatcher stopped")


def is_dispatcher_running() -> bool:
    """Check if the kanban dispatcher is running."""
    return _dispatcher_running


def _is_dispatcher_enabled() -> bool:
    """Check if kanban dispatcher is explicitly enabled via PRAISONAI_KANBAN_DISPATCH."""
    return os.environ.get('PRAISONAI_KANBAN_DISPATCH', '').strip().lower() in (
        '1', 'true', 'yes', 'on'
    )


def _env_int(name: str, default: int) -> int:
    """Read a positive integer from the environment, falling back to default."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
        return value if value > 0 else default
    except (ValueError, TypeError):
        return default


# Manual dispatch function for CLI/testing

async def dispatch_once(max_spawn: int = 3) -> int:
    """
    Manually trigger a single dispatch cycle.
    
    Args:
        max_spawn: Maximum tasks to spawn in this cycle
        
    Returns:
        Number of tasks spawned
    """
    dispatcher = KanbanDispatcher(max_spawn)
    return await dispatcher.dispatch_once()
