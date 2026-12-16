"""
Config YAML-based schedule store for PraisonAI Agents.

Persists scheduled jobs to ``~/.praisonai/config.yaml`` under
the ``schedules`` top-level key.  Thread-safe, preserves all
other config.yaml content.
"""

import contextlib
import copy
from dataclasses import fields
from praisonaiagents._logging import get_logger
import os
import threading
import time
from typing import Dict, Iterator, List, Optional

from .models import ScheduleJob, RunRecord
from .due import is_due as _is_due, is_misfire as _is_misfire, lease_state as _lease_state, past_until as _past_until, resolve_schedule_timezone
from .hook_emit import emit_schedule_add, emit_schedule_remove
from .store import _ScheduleStoreQueries

logger = get_logger(__name__)

_HISTORY_FILE = "run_history.yaml"
_LOCK_FILE = "config.schedules.lock"
_MAX_HISTORY = 200
# Hard cap on a single job's persisted per-run scratchpad. A watermark /
# cursor / last-seen hash is tiny; this only exists so a runaway ``set_state``
# cannot grow config.yaml unbounded. Oversized writes are rejected (prior
# state kept) rather than silently truncated.
_MAX_STATE_BYTES = 16 * 1024

class ConfigYamlScheduleStore(_ScheduleStoreQueries):
    """CRUD store backed by ``config.yaml``.

    Schedules are stored as a dict under the ``schedules`` key,
    alongside existing keys like ``agents``, ``server``, etc.

    Thread-safe for multi-agent scenarios.
    """

    def __init__(self, config_path: Optional[str] = None, max_history: int = _MAX_HISTORY):
        if config_path is None:
            from ..paths import get_data_dir
            config_path = str(get_data_dir() / "config.yaml")
        self._path = config_path
        self._history_path = os.path.join(os.path.dirname(config_path), _HISTORY_FILE)
        self._lock_path = os.path.join(os.path.dirname(config_path), _LOCK_FILE)
        self._max_history = max_history
        self._lock = threading.RLock()
        self._jobs: Dict[str, ScheduleJob] = {}
        # Per-job durable scratchpad (cursors / watermarks / last-seen hash),
        # persisted under the ``job_state`` key alongside ``schedules``.
        self._job_state: Dict[str, Dict] = {}
        self._history: List[RunRecord] = []
        # In-memory record of leases we currently hold, so ``complete`` can
        # release them. Cross-process leases live in the persisted job
        # (``lease_until`` / ``lease_owner``) which is the source of truth.
        self._held_leases: Dict[str, str] = {}
        self._pending_outcomes: Dict[tuple[str, str], tuple[ScheduleJob, float, bool]] = {}
        self._default_timezone: Optional[str] = None
        self._load()
        self._load_history()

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
            self._save()
        # Emit SCHEDULE_ADD outside the store locks: a hook must never be able
        # to deadlock the cross-process file lock by calling back in.
        emit_schedule_add(job)

    def update(self, job: ScheduleJob) -> None:
        with self._lock, self._file_lock():
            # Reload latest on-disk state, then preserve any active lease held
            # for this job (written by a concurrent ``claim_due``) so a plain
            # ``update`` from a stale in-memory copy cannot silently drop it.
            self._reload_locked()
            existing = self._jobs.get(job.id)
            if existing is not None and existing._lease_owner is not None:
                # An editor may have read the job before this fire. Only a
                # deliberate cadence change may reset the schedule clock.
                reset = job.schedule != existing.schedule and job.last_run_at is None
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
            self._jobs[job.id] = job
            self._save()

    def remove(self, job_id: str) -> bool:
        return self._persist_completion(job_id)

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
            pending = self._pending_outcomes.pop((job_id, owner_id), None)
        if pending is not None:
            job, claimed_at, failed = pending
            try:
                self._persist_completion(job_id, completed=job, claimed_at=claimed_at, failed=failed)
            except OSError:
                # Leave the durable lease for normal crash recovery on expiry.
                with self._lock:
                    self._held_leases.pop(job_id, None)
                raise
        super().complete(job_id, owner_id)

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
                    or current.run_count != completed.run_count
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
            self._job_state.pop(job_id, None)
            if not self._save():
                self._reload_locked()
                if completed is not None:
                    raise OSError(f"Could not retire {job_id}")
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
                    self._job_state.pop(jid, None)
                    self._save()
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
            job._lease_until = now + lease_seconds
            job._lease_owner = owner_id
            # ``run_count`` is counted at claim; flag it so ``mark_run`` does
            # not double-count the same fire.
            job._run_counted = True
            job._claimed_config = {
                field.name: copy.deepcopy(getattr(job, field.name))
                for field in fields(job)
                if field.name not in {"id", "created_at", "last_run_at", "run_count"}
            }
            self._held_leases[job.id] = owner_id
            claimed.append(job)

        with self._lock, self._file_lock():
            # Re-read from disk so we observe cross-process claims/leases.
            self._reload_locked()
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
                    and self._held_leases.get(job.id) == owner_id
                ):
                    continue
                if state == "abandoned":
                    missed.append((job.id, job.name, "abandoned"))
                    job._lease_until = 0.0
                    job._lease_owner = None
                    changed = True
                    if getattr(job, "_retiring", 0) == 1 and not _past_until(job, now, self._default_timezone):
                        # First attempt of a spent job crashed: retry once
                        # (unless its ``until`` deadline has passed meanwhile).
                        job._retiring = 2
                        take(job)
                        continue
                if getattr(job, "_retiring", 0):
                    # Run finished (or its retry was abandoned too): retire.
                    auto_removed.append(self._jobs.pop(job.id))
                    self._job_state.pop(job.id, None)
                    changed = True
                    continue
                if not _is_due(job, now, self._default_timezone):
                    # A job past its ``until`` end instant is not due, but must
                    # still be retired (not left lingering in listings) and
                    # never fired. It is removed here without being claimed so
                    # there is no final stale send.
                    if job.should_retire(now, self._default_timezone):
                        auto_removed.append(self._jobs.pop(job.id))
                        self._job_state.pop(job.id, None)
                        changed = True
                    continue
                # Misfire policy: an occurrence that landed while the process
                # was down and is now older than ``misfire_grace_seconds`` is
                # recorded as ``missed`` (observable) rather than fired stale or
                # dropped silently. Advance past the slot so it is not seen due
                # again on the next poll.
                if _is_misfire(job, now, self._default_timezone):
                    job.last_run_at = now
                    missed.append((job.id, job.name, "missed"))
                    changed = True
                    continue
                # Win the claim: pre-advance + lease atomically.
                job.last_run_at = now
                job.run_count += 1
                if job.should_retire(now, self._default_timezone):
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
        # rather than silently dropped (log_run takes only the thread lock).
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
        self._job_state = {}
        self._load()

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
        with self._lock:
            self._history.insert(0, record)
            # Prune to max_history
            if len(self._history) > self._max_history:
                self._history = self._history[:self._max_history]
            self._save_history()

    # ── per-job state (JobStateStoreProtocol) ─────────────────────────

    def get_state(self, job_id: str) -> Dict:
        """Return the persisted scratchpad for ``job_id`` (``{}`` if none).

        A deep copy is returned so a caller mutating the result — including a
        nested list or dict — cannot silently alter the in-memory store without
        going through :meth:`set_state` (which enforces the size cap).
        """
        with self._lock:
            state = self._job_state.get(job_id)
            return copy.deepcopy(state) if isinstance(state, dict) else {}

    def set_state(self, job_id: str, state: Dict) -> None:
        """Persist ``state`` for ``job_id`` under the ``job_state`` key.

        Size-capped: a serialised state larger than ``_MAX_STATE_BYTES`` is
        rejected (prior state kept) so a runaway write cannot grow config.yaml
        unbounded. An empty/falsy ``state`` clears the entry.
        """
        if not state:
            self.clear_state(job_id)
            return
        if not isinstance(state, dict):
            logger.warning(
                "Ignoring non-dict state for job '%s' (%s)", job_id, type(state).__name__,
            )
            return
        try:
            import yaml
            size = len(yaml.safe_dump(state).encode("utf-8"))
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Could not size state for job '%s': %s", job_id, e)
            return
        if size > _MAX_STATE_BYTES:
            logger.warning(
                "Rejecting oversized state for job '%s' (%d > %d bytes); keeping prior",
                job_id, size, _MAX_STATE_BYTES,
            )
            return
        with self._lock, self._file_lock():
            self._reload_locked()
            self._job_state[job_id] = copy.deepcopy(state)
            self._save()

    def clear_state(self, job_id: str) -> None:
        """Drop any persisted scratchpad for ``job_id`` (no-op if absent)."""
        with self._lock, self._file_lock():
            self._reload_locked()
            if job_id in self._job_state:
                del self._job_state[job_id]
                self._save()

    # ── persistence ──────────────────────────────────────────────────

    def _load(self) -> None:
        """Load schedule jobs from config.yaml's ``schedules`` section."""
        if not os.path.exists(self._path):
            return
        try:
            import yaml
            with open(self._path, "r") as f:
                data = yaml.safe_load(f) or {}
            self._default_timezone = None
            scheduler_config = data.get("scheduler", {})
            if isinstance(scheduler_config, dict):
                configured_timezone = (
                    scheduler_config.get("timezone") or scheduler_config.get("tz")
                )
                if configured_timezone:
                    resolve_schedule_timezone(configured_timezone)
                    self._default_timezone = configured_timezone
            schedules = data.get("schedules", {})
            if isinstance(schedules, dict):
                for job_id, job_data in schedules.items():
                    if isinstance(job_data, dict) and job_data.get("name"):
                        job_data.setdefault("id", job_id)
                        job = ScheduleJob.from_dict(job_data)
                        self._jobs[job.id] = job
            job_state = data.get("job_state", {})
            if isinstance(job_state, dict):
                for job_id, state in job_state.items():
                    if isinstance(state, dict):
                        self._job_state[str(job_id)] = state
        except ValueError:
            raise
        except Exception as e:
            logger.warning("Failed to load schedules from %s: %s", self._path, e)

    def _save(self) -> bool:
        """Write schedule jobs into config.yaml's ``schedules`` key.

        Preserves all other top-level keys (agents, server, etc.).

        Returns ``True`` if the write succeeded, ``False`` otherwise so
        callers (e.g. ``claim_due``) can avoid acting on unpersisted state.
        """
        try:
            import yaml

            # Read existing config
            data: dict = {}
            if os.path.exists(self._path):
                with open(self._path, "r") as f:
                    data = yaml.safe_load(f) or {}

            # Update only the schedules section
            schedules = {}
            for job in self._jobs.values():
                schedules[job.id] = job.to_dict()
            data["schedules"] = schedules

            # Persist per-job scratchpad alongside; drop the key entirely when
            # empty so config.yaml stays clean for the stateless common case.
            if self._job_state:
                data["job_state"] = {
                    jid: state for jid, state in self._job_state.items()
                }
            else:
                data.pop("job_state", None)

            # Atomic write
            os.makedirs(os.path.dirname(self._path), exist_ok=True)
            tmp = self._path + ".tmp"
            with open(tmp, "w") as f:
                yaml.dump(data, f, default_flow_style=False, sort_keys=False)
            os.replace(tmp, self._path)
            return True
        except Exception as e:
            logger.warning("Failed to save schedules to %s: %s", self._path, e)
            return False

    def _load_history(self) -> None:
        """Load execution history from run_history.yaml."""
        if not os.path.exists(self._history_path):
            return
        try:
            import yaml
            with open(self._history_path, "r") as f:
                data = yaml.safe_load(f) or []
            if isinstance(data, list):
                for d in data:
                    if isinstance(d, dict):
                        record = RunRecord.from_dict(d)
                        self._history.append(record)
        except Exception as e:
            logger.warning("Failed to load history from %s: %s", self._history_path, e)

    def _save_history(self) -> None:
        """Save execution history to run_history.yaml."""
        try:
            import yaml
            os.makedirs(os.path.dirname(self._history_path), exist_ok=True)
            data = [r.to_dict() for r in self._history]
            tmp = self._history_path + ".tmp"
            with open(tmp, "w") as f:
                yaml.dump(data, f, default_flow_style=False, sort_keys=False)
            os.replace(tmp, self._history_path)
        except Exception as e:
            logger.warning("Failed to save history to %s: %s", self._history_path, e)

    # ── migration ────────────────────────────────────────────────────

    def migrate_from_json(self, json_path: Optional[str] = None) -> int:
        """Import jobs from a legacy ``jobs.json`` file.

        Args:
            json_path: Path to ``jobs.json``. Defaults to
                       ``~/.praisonai/schedules/jobs.json``.

        Returns:
            Number of jobs migrated.
        """
        import json

        if json_path is None:
            from ..paths import get_schedules_dir
            json_path = str(get_schedules_dir() / "jobs.json")

        if not os.path.exists(json_path):
            return 0

        try:
            with open(json_path, "r") as f:
                items = json.load(f)
            if not isinstance(items, list):
                return 0
            count = 0
            with self._lock:
                for d in items:
                    job = ScheduleJob.from_dict(d)
                    if job.id not in self._jobs:
                        self._jobs[job.id] = job
                        count += 1
                if count:
                    self._save()
                    logger.info(
                        "Migrated %d schedule(s) from %s into config.yaml",
                        count, json_path,
                    )
            return count
        except Exception as e:
            logger.warning("Failed to migrate from %s: %s", json_path, e)
            return 0
