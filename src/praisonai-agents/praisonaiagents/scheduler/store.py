"""
File-based schedule store for PraisonAI Agents.

Persists scheduled jobs to ``~/.praisonai/schedules/jobs.json``.
Thread-safe, no external dependencies.
"""

import contextlib
from copy import copy
import json
from praisonaiagents._logging import get_logger
import os
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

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

class _BaseScheduleStore:
    """Shared CRUD, atomic claim/lease, file locking, and history logic for
    ``FileScheduleStore`` and ``ConfigYamlScheduleStore``: subclasses own only
    their on-disk format (``_reload_locked``/``_load``/``_save`` and
    ``_read_history``/``_save_history``)."""

    _logger = logger

    def _init_store_state(
        self,
        path: str,
        history_path: str,
        lock_path: str,
        max_history: int,
    ) -> None:
        self._path = path
        self._history_path = history_path
        self._lock_path = lock_path
        self._max_history = max_history
        self._lock = threading.RLock()
        self._jobs: Dict[str, ScheduleJob] = {}
        self._load_error: Optional[str] = None  # last one logged by claim_due
        self._history: List[RunRecord] = []
        # Run records whose history write failed; merged into the next save.
        self._unsaved: List[RunRecord] = []
        # In-memory record of leases we currently hold, so ``complete`` can
        # release them. Cross-process leases live in the persisted job
        # (``lease_until`` / ``lease_owner``) which is the source of truth.
        self._held_leases: Dict[str, tuple[str, float]] = {}
        self._default_timezone: Optional[str] = None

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

    def complete(self, job_id: str, owner_id: str) -> None:
        """Release the lease for ``job_id`` if held by ``owner_id`` (idempotent)."""
        self._release_lease(job_id, owner_id)

    def _complete_claim(self, job: ScheduleJob, owner_id: str) -> None:
        self._release_lease(job.id, owner_id, getattr(job, "_lease_until", 0.0))

    def _release_lease(
        self, job_id: str, owner_id: str, lease_until: Optional[float] = None
    ) -> None:
        with self._lock, self._file_lock():
            try:
                self._reload_locked()
            except OSError as e:
                self._logger.warning("Lease of schedule job '%s' not released: %s", job_id, e)
                return
            held = self._held_leases.get(job_id)
            if held is not None and held[0] == owner_id and (
                lease_until is None or held[1] == lease_until
            ):
                self._held_leases.pop(job_id, None)
            job = self._jobs.get(job_id)
            if job is None or job._lease_owner != owner_id or (
                lease_until is not None and job._lease_until != lease_until
            ):
                return
            job._lease_until = 0.0
            job._lease_owner = None
            self._save()

    def _claim_snapshot(self, job: ScheduleJob, owner: str, expires: float) -> ScheduleJob:
        job._lease_owner = owner
        job._lease_until = expires
        self._held_leases[job.id] = (owner, expires)
        snapshot = copy(job)
        snapshot.schedule = copy(job.schedule)
        snapshot._run_counted = True
        snapshot._claimed_at = job.last_run_at
        snapshot._claimed_hold = job.hold_until
        return snapshot

    def _preserve_claim_state(self, job: ScheduleJob) -> None:
        current = self._jobs.get(job.id)
        if current is None or (current._lease_owner, current._lease_until) == (
            getattr(job, "_lease_owner", None), getattr(job, "_lease_until", 0.0)
        ):
            return

        # An operator may have loaded this job before a different runner
        # claimed or completed it. Keep the new reservation and its accounting.
        job._lease_owner = current._lease_owner
        job._lease_until = current._lease_until
        job._retiring = current._retiring
        job.run_count = current.run_count
        if job.schedule == current.schedule:
            job.last_run_at = current.last_run_at
            job.hold_until = current.hold_until

    def record_run_state(self, job: ScheduleJob) -> bool:
        """Persist the outcome of a run without overwriting a newer claim or edit."""
        return self._record_run_state(job, retire=False)

    def _retire_run(self, job: ScheduleJob) -> None:
        self._record_run_state(job, retire=True)

    def _record_run_state(self, job: ScheduleJob, *, retire: bool) -> bool:
        removed = None
        with self._lock, self._file_lock():
            self._reload_locked()
            current = self._jobs.get(job.id)
            if current is None or (
                current._lease_owner != getattr(job, "_lease_owner", None)
                or current._lease_until != getattr(job, "_lease_until", 0.0)
            ):
                return False

            same_timing = (
                current.schedule == job.schedule
                and current.last_run_at == getattr(job, "_claimed_at", current.last_run_at)
            )
            same_lifecycle = same_timing and (
                current.max_runs, current.until, current.delete_after_run
            ) == (job.max_runs, job.until, job.delete_after_run)
            if retire and same_lifecycle and current.enabled:
                removed = self._pop_job_locked(job.id)
            else:
                if same_timing and current.hold_until == getattr(job, "_claimed_hold", current.hold_until):
                    current.hold_until = job.hold_until
                if same_lifecycle:
                    current.last_run_at = job.last_run_at
                    current.run_count = job.run_count
                    current._retiring = getattr(job, "_retiring", 0)
                    if not job.enabled:
                        current.enabled = False
                elif current._retiring:
                    # The old reservation must not retire a replacement schedule.
                    current._retiring = 0
                    if not same_timing and current.delete_after_run and current.last_run_at is None:
                        current.run_count = max(0, current.run_count - 1)
            self._save_or_rollback(job.id)
        if removed is not None:
            emit_schedule_remove(removed)
        return True

    def _pop_job_locked(self, job_id: str) -> ScheduleJob:
        return self._jobs.pop(job_id)

    def _save_or_rollback(self, job_id: str) -> None:
        if not self._save():
            self._reload_locked()
            raise OSError(f"Failed to persist schedule job '{job_id}'")

    def _load_history(self) -> None:
        self._history = self._read_history() or []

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

    # ── public API ───────────────────────────────────────────────────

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
            self._preserve_claim_state(job)
            self._jobs[job.id] = job
            self._save_or_rollback(job.id)

    def remove(self, job_id: str) -> bool:
        removed = None
        with self._lock, self._file_lock():
            self._reload_locked()
            if job_id in self._jobs:
                removed = self._pop_job_locked(job_id)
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
                    removed = self._pop_job_locked(jid)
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
        claimed: List[ScheduleJob] = []
        # Spent jobs retired by this claim. Emitted after the lock below.
        auto_removed: List[ScheduleJob] = []
        # (job_id, job_name, status) for occurrences suppressed by the misfire
        # policy (``missed``) or runs whose lease expired (``abandoned``).
        # Logged after the lock so a lost run is observable, not silent.
        missed: List[tuple] = []

        def take(job: ScheduleJob) -> None:
            claimed.append(self._claim_snapshot(job, owner_id, now + lease_seconds))

        with self._lock, self._file_lock():
            # Re-read from disk so we observe cross-process claims/leases.
            try:
                self._reload_locked()
            except OSError as e:
                # This runs on every tick: claim nothing, and log it once.
                if self._load_error != str(e):
                    self._load_error = str(e)
                    self._logger.error("No schedule runs until this is repaired: %s", e)
                return []
            self._load_error = None
            changed = False
            for job in list(self._jobs.values()):
                if not job.enabled:
                    continue
                state = _lease_state(job, now, owner_id)
                if state == "busy" or (
                    # Our own spent-job run outlived its lease but is still in
                    # flight: re-offering it would fire it twice.
                    state == "abandoned"
                    and getattr(job, "_retiring", 0)
                    and self._held_leases.get(job.id) == (owner_id, job._lease_until)
                ):
                    continue
                if state == "abandoned":
                    missed.append((job.id, job.name, "abandoned"))
                    job._lease_until = 0.0
                    job._lease_owner = None
                    changed = True
                    if getattr(job, "_retiring", 0) == 1 and not _past_until(
                        job, now, self._default_timezone
                    ):
                        # First attempt of a spent job crashed: retry once
                        # (unless its ``until`` deadline has passed meanwhile).
                        job._retiring = 2
                        take(job)
                        continue
                if getattr(job, "_retiring", 0):
                    # Run finished (or its retry was abandoned too): retire.
                    auto_removed.append(self._pop_job_locked(job.id))
                    changed = True
                    continue
                if not _is_due(job, now, self._default_timezone):
                    # A job past its ``until`` end instant is not due, but must
                    # still be retired (not left lingering in listings) and
                    # never fired. It is removed here without being claimed so
                    # there is no final stale send.
                    if job.should_retire(now):
                        auto_removed.append(self._pop_job_locked(job.id))
                        changed = True
                    continue
                # Misfire policy: the job is due, but the occurrence it is
                # firing for may have landed while the process was down. Decide
                # whether to run it now or record it as ``missed`` (observable)
                # rather than firing a stale run or dropping it silently.
                if _is_misfire(job, now, self._default_timezone):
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

    # ── cross-process lock ────────────────────────────────────────────

    @contextlib.contextmanager
    def _file_lock(self) -> Iterator[None]:
        """Hold an OS advisory lock on a sidecar file for the block's duration.

        Uses ``fcntl`` on POSIX and ``msvcrt`` on Windows. If neither is
        available (or locking fails) we degrade to the in-process
        ``threading`` lock already held by callers — correctness within a
        single process is preserved, only cross-process atomicity is lost.
        """
        lock_dir = os.path.dirname(self._lock_path)
        if lock_dir:
            os.makedirs(lock_dir, exist_ok=True)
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
                    self._logger.debug("No OS file lock available (%s); using thread lock only", e)
            except Exception as e:  # pragma: no cover - defensive
                self._logger.debug("Failed to acquire file lock (%s); using thread lock only", e)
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
                                self._logger.debug(
                                    "Could not release Windows file lock %s; closing it instead",
                                    self._lock_path, exc_info=True,
                                )
                except Exception:
                    self._logger.debug(
                        "Could not release file lock %s; closing it instead",
                        self._lock_path, exc_info=True,
                    )
                fh.close()


_ScheduleStoreQueries = _BaseScheduleStore


class FileScheduleStore(_BaseScheduleStore):
    """CRUD store backed by a single JSON file.

    Thread-safe for multi-agent scenarios.
    """

    def __init__(self, store_dir: Optional[str] = None, max_history: int = _MAX_HISTORY):
        self._dir = store_dir or _DEFAULT_DIR
        self._init_store_state(
            path=os.path.join(self._dir, _JOBS_FILE),
            history_path=os.path.join(self._dir, _HISTORY_FILE),
            lock_path=os.path.join(self._dir, _LOCK_FILE),
            max_history=max_history,
        )
        # Saved entries that are not valid jobs; written back unchanged.
        self._unread_entries: List[Any] = []
        self._load()
        self._load_history()

    def _reload_locked(self) -> None:
        """Re-read jobs from disk (caller must hold both thread + file lock).

        Ensures a claim decision is based on the latest cross-process state so
        a job already claimed/leased by another process is observed. Raises
        ``OSError`` and keeps the jobs in memory if the file cannot be read, so
        that no caller writes a file without the saved jobs.
        """
        self._jobs, self._unread_entries = self._read_jobs()

    # ── persistence ──────────────────────────────────────────────────

    def _load(self) -> None:
        try:
            self._jobs, self._unread_entries = self._read_jobs()
        except OSError as e:
            logger.warning("Failed to load schedule store from %s: %s", self._path, e)

    def _read_jobs(self) -> Tuple[Dict[str, ScheduleJob], List[Any]]:
        """Read jobs.json: the jobs, and the entries that are not valid jobs."""
        if not os.path.exists(self._path):
            return {}, []
        try:
            with open(self._path, "r") as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("it does not hold a list of jobs")
        except (OSError, ValueError) as e:
            raise OSError(
                f"Cannot read the saved schedules in {self._path}: {e}. The file was left "
                "as it is. Repair it, or move it away to start without schedules."
            ) from e
        jobs: Dict[str, ScheduleJob] = {}
        unread: List[Any] = []
        for position, entry in enumerate(data, 1):
            try:
                job = ScheduleJob.from_dict(entry)
                jobs[job.id] = job
            except Exception as e:
                if entry not in self._unread_entries:  # log each one once
                    logger.warning(
                        "Entry %d in %s is not a valid schedule and is kept as it is: %s",
                        position, self._path, e)
                unread.append(entry)
        return jobs, unread

    def _save(self) -> bool:
        """Persist jobs to disk.

        Returns ``True`` if the write succeeded, ``False`` otherwise so
        callers (e.g. ``claim_due``) can avoid acting on unpersisted state.
        """
        try:
            os.makedirs(self._dir, exist_ok=True)
            data = [j.to_dict() for j in self._jobs.values()] + self._unread_entries
            atomic_write_json(self._path, data, indent=2)
            return True
        except Exception as e:
            logger.warning("Failed to save schedule store to %s: %s", self._path, e)
            return False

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
