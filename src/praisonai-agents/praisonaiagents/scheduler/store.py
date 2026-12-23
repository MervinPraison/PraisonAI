"""
File-based schedule store for PraisonAI Agents.

Persists scheduled jobs to ``~/.praisonai/schedules/jobs.json``.
Thread-safe, no external dependencies.
"""

import contextlib
import copy
from dataclasses import fields
import json
from praisonaiagents._logging import get_logger
import os
import threading
import time
from typing import Dict, Iterator, List, Optional

from .models import ScheduleJob, RunRecord
from .due import is_due as _is_due, is_misfire as _is_misfire, lease_state as _lease_state, past_until as _past_until
from .hook_emit import emit_schedule_add, emit_schedule_remove
from ..utils.atomic_io import atomic_write_json

logger = get_logger(__name__)

from ..paths import get_schedules_dir as _get_schedules_dir
_DEFAULT_DIR = str(_get_schedules_dir())
_JOBS_FILE = "jobs.json"
_HISTORY_FILE = "history.json"
_LOCK_FILE = "jobs.lock"
_MAX_HISTORY = 200

class _ScheduleStoreQueries:
    """Queries and claim completion shared by ``FileScheduleStore``
    and ``ConfigYamlScheduleStore``: both keep ``_jobs``/``_history`` behind
    ``_lock`` and expose ``_file_lock``/``_reload_locked``/``_save``."""

    def get(self, job_id: str) -> Optional[ScheduleJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def get_by_name(
        self,
        name: str,
        principal: Optional[str] = None,
    ) -> Optional[ScheduleJob]:
        """Return a job by name, optionally scoped to ``principal``.

        When ``principal`` is given, a job owned by a *different* identity is
        treated as not found (returns ``None``) so one gateway user cannot
        read another's automation by guessing its name. ``None`` (the default)
        preserves the pre-scoping global lookup.
        """
        with self._lock:
            for job in self._jobs.values():
                if job.name == name:
                    if principal is not None and job.principal != principal:
                        continue
                    return job
            return None

    def list(
        self,
        agent_id: Optional[str] = None,
        principal: Optional[str] = None,
    ) -> List[ScheduleJob]:
        """List jobs, optionally filtered by owning agent and/or principal.

        ``principal`` isolates a gateway end-user's automations from
        another's. ``None`` (the default) returns everything, preserving
        the pre-scoping global behaviour.
        """
        with self._lock:
            jobs = list(self._jobs.values())
        if agent_id is not None:
            jobs = [j for j in jobs if j.agent_id == agent_id]
        if principal is not None:
            jobs = [j for j in jobs if j.principal == principal]
        return jobs

    def _preserve_claim(self, job: ScheduleJob) -> None:
        """Merge an edit with the active reservation after reloading under lock."""
        existing = self._jobs.get(job.id)
        if existing is not None and existing._lease_owner is not None:
            # An editor may have read the job before this fire. Only a
            # deliberate cadence change may reset the schedule clock.
            job.created_at = existing.created_at
            changed = job.schedule != existing.schedule
            if job.schedule.kind == existing.schedule.kind == "every":
                changed = job.schedule.every_seconds != existing.schedule.every_seconds
            reset = changed and job.last_run_at is None
            if not reset:
                job.last_run_at = existing.last_run_at
            job.run_count = existing.run_count
            job._retiring = 0 if reset else existing._retiring
            if reset and existing._retiring and job.should_retire():
                # The replacement takes the reserved final slot. Keeping
                # its count would retire the new schedule on the next poll.
                job.run_count -= 1
            job._lease_until = existing._lease_until
            job._lease_owner = existing._lease_owner

    def _retry_pending_outcomes(self) -> set[str]:
        """Keep failed writes pending without stopping unrelated jobs."""
        with self._lock:
            retries = list(self._pending_outcomes)
        blocked = set()
        for job_id, owner in retries:
            try:
                self.complete(job_id, owner)
            except OSError as exc:
                # Do not offer this occurrence again, even after lease expiry.
                blocked.add(job_id)
                logger.error("Completion still pending for job %r: %s", job_id, exc)
        return blocked

    @staticmethod
    def _snapshot_claim(job: ScheduleJob) -> None:
        job._claimed_count = job.run_count
        job._claimed_config = {
            field.name: copy.deepcopy(getattr(job, field.name))
            for field in fields(job)
            if field.name not in {"id", "created_at", "last_run_at", "run_count"}
        }

    def finish_claim(self, job: ScheduleJob, claimed_at: float, *, failed: bool) -> None:
        """Apply the outcome only to the current occurrence under the file lock."""
        try:
            self._persist_completion(job.id, completed=job, claimed_at=claimed_at, failed=failed)
        except OSError:
            # Lease cleanup must persist this outcome before releasing the
            # claim. A different worker's claim must never inherit it.
            if job._lease_owner is not None:
                with self._lock:
                    self._pending_outcomes[job.id, job._lease_owner] = (
                        copy.deepcopy(job), claimed_at, failed
                    )
            raise

    def complete(self, job_id: str, owner_id: str) -> None:
        with self._lock:
            pending = self._pending_outcomes.get((job_id, owner_id))
        if pending is not None:
            job, claimed_at, failed = pending
            self._persist_completion(job_id, completed=job, claimed_at=claimed_at, failed=failed)
            with self._lock:
                if self._pending_outcomes.get((job_id, owner_id)) is pending:
                    del self._pending_outcomes[job_id, owner_id]
        self._release(job_id, owner_id)

    def _persist_completion(
        self, job_id: str, *, completed: Optional[ScheduleJob] = None,
        claimed_at: Optional[float] = None, failed: bool = False,
    ) -> bool:
        """Return whether the job was removed (unconditionally for explicit remove)."""
        with self._lock, self._file_lock():
            self._reload_locked()
            current = self._jobs.get(job_id)
            if current is None:
                return False
            if completed is not None:
                # The persisted fire and retry number distinguish a later claim
                # or retry even when the lease has already been released.
                if (
                    current.created_at != completed.created_at
                    or current.last_run_at != claimed_at
                    or current.run_count != completed._claimed_count
                    or current._retiring != completed._retiring
                ):
                    return False
                if current._lease_owner is not None and (
                    current._lease_owner != completed._lease_owner
                    or current._lease_until != completed._lease_until
                ):
                    return False
                # Merge callback changes only where the operator has not
                # changed the same field since the claim was taken.
                for name, before in completed._claimed_config.items():
                    after = getattr(completed, name)
                    if after != before and getattr(current, name) == before:
                        setattr(current, name, after)
                spent = current.should_retire(completed.last_run_at, self._default_timezone)
                if not spent or failed:
                    # Merge run state only, preserving edits made during execution.
                    current._retiring = 0
                    current.last_run_at = completed.last_run_at
                    if spent:
                        current.enabled = False
                        current.run_count -= 1
                        current.last_run_at = None
                    if not self._save():
                        self._reload_locked()
                        raise OSError(f"Could not save completion for {job_id}")
                    return False
            removed = self._jobs.pop(job_id)
            self._retire_state(job_id, completed)
            if not self._save():
                self._reload_locked()
                if completed is not None:
                    raise OSError(f"Could not retire {job_id}")
                return False
        emit_schedule_remove(removed)
        return True

    def _release(self, job_id: str, owner_id: str) -> None:
        """Release the lease for ``job_id`` if held by ``owner_id`` (idempotent)."""
        with self._lock, self._file_lock():
            self._reload_locked()
            self._held_leases.pop(job_id, None)
            job = self._jobs.get(job_id)
            if job is None:
                return
            if getattr(job, "_lease_owner", None) != owner_id:
                return
            job._lease_until = 0.0
            job._lease_owner = None
            self._save()

    def get_history(
        self,
        job_id: Optional[str] = None,
        limit: int = 200,
    ) -> List[RunRecord]:
        """Get execution history records, newest first."""
        with self._lock:
            records = list(self._history)
        if job_id is not None:
            records = [r for r in records if r.job_id == job_id]
        return records[:limit]


class FileScheduleStore(_ScheduleStoreQueries):
    """CRUD store backed by a single JSON file.

    Thread-safe for multi-agent scenarios.
    """

    def __init__(self, store_dir: Optional[str] = None, max_history: int = _MAX_HISTORY):
        self._dir = store_dir or _DEFAULT_DIR
        self._path = os.path.join(self._dir, _JOBS_FILE)
        self._history_path = os.path.join(self._dir, _HISTORY_FILE)
        self._lock_path = os.path.join(self._dir, _LOCK_FILE)
        self._max_history = max_history
        self._lock = threading.RLock()
        self._jobs: Dict[str, ScheduleJob] = {}
        self._history: List[RunRecord] = []
        # Run records whose history write failed; merged into the next save.
        self._unsaved: List[RunRecord] = []
        # In-memory record of leases we currently hold, so ``complete`` can
        # release them. Cross-process leases live in the persisted job
        # (``lease_until`` / ``lease_owner``) which is the source of truth.
        self._held_leases: Dict[str, str] = {}
        self._pending_outcomes: Dict[tuple[str, str], tuple[ScheduleJob, float, bool]] = {}
        self._default_timezone = None
        self._load()
        self._load_history()

    # ── public API ───────────────────────────────────────────────────

    def _retire_state(self, job_id: str, completed: Optional[ScheduleJob]) -> None:
        """The JSON store has no per-job scratchpad."""

    def add(self, job: ScheduleJob) -> None:
        """Add a job. Raises ``ValueError`` if id already exists."""
        with self._lock, self._file_lock():
            # Reload under the cross-process lock so we don't overwrite lease
            # / last_run_at written by a concurrent ``claim_due`` in another
            # process before applying our change.
            self._reload_locked()
            if job.id in self._jobs:
                raise ValueError(f"Job '{job.id}' already exists")
            self._jobs[job.id] = job
            self._save_or_rollback(job.id)
        # Emit SCHEDULE_ADD outside the store locks: a hook must never be able
        # to deadlock the cross-process file lock by calling back in.
        emit_schedule_add(job)

    def update(self, job: ScheduleJob) -> None:
        with self._lock, self._file_lock():
            # Reload latest on-disk state, then preserve any active lease held
            # for this job (written by a concurrent ``claim_due``) so a plain
            # ``update`` from a stale in-memory copy cannot silently drop it.
            self._reload_locked()
            self._preserve_claim(job)
            self._jobs[job.id] = job
            self._save_or_rollback(job.id)

    def remove(self, job_id: str) -> bool:
        removed = None
        with self._lock, self._file_lock():
            self._reload_locked()
            if job_id in self._jobs:
                removed = self._jobs.pop(job_id)
                self._save_or_rollback(job_id)
        if removed is None:
            return False
        emit_schedule_remove(removed)
        return True

    def remove_by_name(self, name: str, principal: Optional[str] = None) -> bool:
        """Remove a job by name, optionally scoped to ``principal``.

        When ``principal`` is given, a job owned by a *different* identity is
        skipped (not removed) so one gateway user cannot delete another's
        automation by guessing its name. ``None`` (the default) preserves the
        pre-scoping global removal.
        """
        removed = None
        with self._lock, self._file_lock():
            self._reload_locked()
            for jid, job in list(self._jobs.items()):
                if job.name == name:
                    if principal is not None and job.principal != principal:
                        continue
                    removed = self._jobs.pop(jid)
                    self._save_or_rollback(jid)
                    break
        if removed is None:
            return False
        emit_schedule_remove(removed)
        return True

    # ── atomic claim / lease ──────────────────────────────────────────

    def claim_due(
        self,
        now: float,
        owner_id: str,
        lease_seconds: float = 300.0,
    ) -> List[ScheduleJob]:
        """Atomically claim due jobs; return only those won by ``owner_id``.

        Under a cross-process OS advisory file lock we re-read the on-disk
        state (so we see claims made by other processes), then for each enabled
        job that is due and not already leased by someone else we:

        * advance ``last_run_at`` to ``now`` (pre-advancing the schedule so a
          later poll no longer sees it as due),
        * take a lease (``lease_until = now + lease_seconds``, ``lease_owner``),
          persisting both in the same atomic write,
        * mark spent jobs (one-shot, ``max_runs`` met) as retiring instead of
          deleting them; the lease keeps competitors out and ``mark_run``
          removes them once the run completes.

        A lease that expires without ``complete`` is an abandoned (crashed)
        run and is recorded as ``abandoned`` history. A retiring job is then
        re-offered once (at-least-once across crashes) and retired if that
        attempt is abandoned too; a recurring job is at-most-once per slot and
        next runs at its following slot. Losers of the race simply do not see
        the job in their returned list.
        """
        blocked = self._retry_pending_outcomes()
        claimed: List[ScheduleJob] = []
        # Spent jobs retired by this claim. Emitted after the lock below.
        auto_removed: List[ScheduleJob] = []
        # (job_id, job_name, status) for occurrences suppressed by the misfire
        # policy (``missed``) or runs whose lease expired (``abandoned``).
        # Logged after the lock so a lost run is observable, not silent.
        missed: List[tuple] = []

        def take(job: ScheduleJob) -> None:
            job._lease_until = now + lease_seconds
            job._lease_owner = owner_id
            # ``run_count`` is counted at claim; flag it so ``mark_run`` does
            # not double-count the same fire.
            job._run_counted = True
            self._snapshot_claim(job)
            self._held_leases[job.id] = owner_id
            claimed.append(job)

        with self._lock, self._file_lock():
            # Re-read from disk so we observe cross-process claims/leases.
            self._reload_locked()
            changed = False
            for job in list(self._jobs.values()):
                if not job.enabled or job.id in blocked:
                    continue
                state = _lease_state(job, now, owner_id)
                if state == "busy" or (
                    # Our own spent-job run outlived its lease but is still in
                    # flight: re-offering it would fire it twice.
                    state == "abandoned"
                    and getattr(job, "_retiring", 0)
                    and self._held_leases.get(job.id) == owner_id
                ):
                    continue
                if state == "abandoned":
                    missed.append((job.id, job.name, "abandoned"))
                    job._lease_until = 0.0
                    job._lease_owner = None
                    changed = True
                    if getattr(job, "_retiring", 0) == 1 and not _past_until(job, now):
                        # First attempt of a spent job crashed: retry once
                        # (unless its ``until`` deadline has passed meanwhile).
                        job._retiring = 2
                        take(job)
                        continue
                if getattr(job, "_retiring", 0):
                    # Run finished (or its retry was abandoned too): retire.
                    auto_removed.append(self._jobs.pop(job.id))
                    changed = True
                    continue
                if not _is_due(job, now):
                    # A job past its ``until`` end instant is not due, but must
                    # still be retired (not left lingering in listings) and
                    # never fired. It is removed here without being claimed so
                    # there is no final stale send.
                    if job.should_retire(now):
                        auto_removed.append(self._jobs.pop(job.id))
                        changed = True
                    continue
                # Misfire policy: the job is due, but the occurrence it is
                # firing for may have landed while the process was down. Decide
                # whether to run it now or record it as ``missed`` (observable)
                # rather than firing a stale run or dropping it silently.
                if _is_misfire(job, now):
                    # Advance the schedule past the missed slot (so the next
                    # poll does not see it as due again) and record the miss,
                    # without claiming or firing.
                    job.last_run_at = now
                    missed.append((job.id, job.name, "missed"))
                    changed = True
                    continue
                # Win the claim: pre-advance + lease atomically.
                job.last_run_at = now
                job.run_count += 1
                if job.should_retire(now):
                    # Spent: keep it (leased) so a crash cannot lose it.
                    job._retiring = 1
                take(job)
                changed = True
            if changed:
                if not self._save():
                    # The lease/last_run_at advance was NOT persisted (full
                    # disk, permissions, failed replace). Returning these jobs
                    # would let the runner execute them while the next poll —
                    # reloading the unchanged file — sees them as due again and
                    # fires a duplicate. Drop the claim so it is retried cleanly.
                    for job in claimed:
                        self._held_leases.pop(job.id, None)
                    # The deletion was never persisted — do not announce it.
                    return []
        for job in auto_removed:
            emit_schedule_remove(job)
        # Record suppressed occurrences so a missed run is visible in history
        # rather than silently dropped. Logged outside the file lock (log_run
        # takes it itself; flock is not re-entrant across file handles).
        for job_id, job_name, status in missed:
            self.log_run(
                job_id=job_id,
                status=status,
                job_name=job_name,
            )
        return claimed

    # ── execution history ─────────────────────────────────────────────

    def log_run(
        self,
        job_id: str,
        status: str,
        result: Optional[str] = None,
        error: Optional[str] = None,
        duration: float = 0.0,
        delivered: bool = False,
        job_name: str = "",
    ) -> None:
        """Log an execution run for a job."""
        record = RunRecord(
            job_id=job_id,
            job_name=job_name,
            status=status,
            result=result[:2000] if result and len(result) > 2000 else result,
            error=error,
            duration=duration,
            delivered=delivered,
            timestamp=time.time(),
        )
        with self._lock, self._file_lock():
            # Reload under the cross-process lock so concurrent writers (e.g.
            # the scheduler daemon and a CLI process) don't drop each other's
            # records (last-writer-wins). Records whose earlier save failed are
            # carried forward so they are retried, not discarded.
            pending = ([record] + self._unsaved)[:self._max_history]
            on_disk = self._read_history()
            if on_disk is None:
                # Unreadable history: never overwrite saved records with a
                # partial view. Keep the new record in memory for a retry.
                self._history = ([record] + self._history)[:self._max_history]
                self._unsaved = pending
                return
            # Retried records may be older than ones other processes wrote
            # since; sort so history stays newest-first before trimming.
            merged = sorted(
                pending + on_disk, key=lambda r: r.timestamp, reverse=True
            )
            self._history = merged[:self._max_history]
            self._unsaved = [] if self._save_history() else pending

    # ── cross-process lock ────────────────────────────────────────────

    @contextlib.contextmanager
    def _file_lock(self) -> Iterator[None]:
        """Hold an OS advisory lock on a sidecar file for the block's duration.

        Uses ``fcntl`` on POSIX and ``msvcrt`` on Windows. If neither is
        available (or locking fails) we degrade to the in-process
        ``threading`` lock already held by callers — correctness within a
        single process is preserved, only cross-process atomicity is lost.
        """
        os.makedirs(self._dir, exist_ok=True)
        fh = None
        locked = False
        try:
            fh = open(self._lock_path, "a+")
            try:
                import fcntl  # type: ignore[import-not-found]
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                locked = True
            except ImportError:
                try:
                    import msvcrt  # type: ignore[import-not-found]
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                    locked = True
                except Exception as e:  # pragma: no cover - platform dependent
                    logger.debug("No OS file lock available (%s); using thread lock only", e)
            except Exception as e:  # pragma: no cover - defensive
                logger.debug("Failed to acquire file lock (%s); using thread lock only", e)
            yield
        finally:
            if fh is not None:
                try:
                    if locked:
                        try:
                            import fcntl  # type: ignore[import-not-found]
                            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                        except ImportError:
                            try:
                                import msvcrt  # type: ignore[import-not-found]
                                fh.seek(0)
                                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                            except Exception:
                                logger.debug(
                                    "Could not release Windows file lock %s; closing it instead",
                                    self._lock_path, exc_info=True,
                                )
                except Exception:
                    logger.debug(
                        "Could not release file lock %s; closing it instead",
                        self._lock_path, exc_info=True,
                    )
                fh.close()

    def _reload_locked(self) -> None:
        """Re-read jobs from disk (caller must hold both thread + file lock).

        Ensures a claim decision is based on the latest cross-process state so
        a job already claimed/leased by another process is observed.
        """
        self._jobs = {}
        self._load()

    # ── persistence ──────────────────────────────────────────────────

    def _load(self) -> None:
        if not os.path.exists(self._path):
            return
        try:
            with open(self._path, "r") as f:
                data = json.load(f)
            for d in data:
                job = ScheduleJob.from_dict(d)
                self._jobs[job.id] = job
        except Exception as e:
            logger.warning("Failed to load schedule store from %s: %s", self._path, e)

    def _save_or_rollback(self, job_id: str) -> None:
        """Persist jobs or restore on-disk state and raise (file lock held).

        Keeps memory consistent with disk so a failed write never reports
        success (or fires lifecycle hooks) for a change that will vanish on
        restart.
        """
        if not self._save():
            self._reload_locked()
            raise OSError(f"Failed to persist schedule job '{job_id}'")

    def _save(self) -> bool:
        """Persist jobs to disk.

        Returns ``True`` if the write succeeded, ``False`` otherwise so
        callers (e.g. ``claim_due``) can avoid acting on unpersisted state.
        """
        try:
            os.makedirs(self._dir, exist_ok=True)
            data = [j.to_dict() for j in self._jobs.values()]
            atomic_write_json(self._path, data, indent=2)
            return True
        except Exception as e:
            logger.warning("Failed to save schedule store to %s: %s", self._path, e)
            return False

    def _load_history(self) -> None:
        """Load execution history from history.json."""
        self._history = self._read_history() or []

    def _read_history(self) -> Optional[List[RunRecord]]:
        """Read history.json; ``[]`` if absent, ``None`` if unreadable."""
        if not os.path.exists(self._history_path):
            return []
        try:
            with open(self._history_path, "r") as f:
                data = json.load(f)
            return [RunRecord.from_dict(d) for d in data]
        except Exception as e:
            logger.warning("Failed to load history from %s: %s", self._history_path, e)
            return None

    def _save_history(self) -> bool:
        """Save execution history to history.json; ``True`` on success."""
        try:
            os.makedirs(self._dir, exist_ok=True)
            data = [r.to_dict() for r in self._history]
            atomic_write_json(self._history_path, data, indent=2)
            return True
        except Exception as e:
            logger.warning("Failed to save history to %s: %s", self._history_path, e)
            return False
