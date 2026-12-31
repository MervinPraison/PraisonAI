"""
Config YAML-based schedule store for PraisonAI Agents.

Persists scheduled jobs to ``~/.praisonai/config.yaml`` under
the ``schedules`` top-level key.  Thread-safe, preserves all
other config.yaml content.
"""

import copy
from praisonaiagents._logging import get_logger
import os
from typing import Any, Dict, List, Optional, Tuple

from .models import ScheduleJob, RunRecord
from .due import resolve_schedule_timezone
from .store import _BaseScheduleStore

logger = get_logger(__name__)

_HISTORY_FILE = "run_history.yaml"
_LOCK_FILE = "config.schedules.lock"
_MAX_HISTORY = 200
# Hard cap on a single job's persisted per-run scratchpad. A watermark /
# cursor / last-seen hash is tiny; this only exists so a runaway ``set_state``
# cannot grow config.yaml unbounded. Oversized writes are rejected (prior
# state kept) rather than silently truncated.
_MAX_STATE_BYTES = 16 * 1024


class ConfigYamlScheduleStore(_BaseScheduleStore):
    """CRUD store backed by ``config.yaml``.

    Schedules are stored as a dict under the ``schedules`` key,
    alongside existing keys like ``agents``, ``server``, etc.

    Thread-safe for multi-agent scenarios.
    """

    _logger = logger

    def __init__(self, config_path: Optional[str] = None, max_history: int = _MAX_HISTORY):
        if config_path is None:
            from ..paths import get_data_dir
            config_path = str(get_data_dir() / "config.yaml")
        base_dir = os.path.dirname(config_path)
        self._init_store_state(
            path=config_path,
            history_path=os.path.join(base_dir, _HISTORY_FILE),
            lock_path=os.path.join(base_dir, _LOCK_FILE),
            max_history=max_history,
        )
        # Per-job durable scratchpad (cursors / watermarks / last-seen hash),
        # persisted under the ``job_state`` key alongside ``schedules``.
        self._job_state: Dict[str, Dict] = {}
        # Entries of ``schedules`` that are not valid jobs; written back unchanged.
        self._unread_schedules: Dict[Any, Any] = {}
        # Ids taken over from ``jobs.json``, so a removed job stays removed.
        self._migrated: List[str] = []
        self._load()
        self._load_history()

    def _pop_job_locked(self, job_id: str) -> ScheduleJob:
        self._job_state.pop(job_id, None)
        return super()._pop_job_locked(job_id)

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
            self._save_or_rollback(job_id)

    def clear_state(self, job_id: str) -> None:
        """Drop any persisted scratchpad for ``job_id`` (no-op if absent)."""
        with self._lock, self._file_lock():
            self._reload_locked()
            if job_id in self._job_state:
                del self._job_state[job_id]
                self._save_or_rollback(job_id)

    # ── persistence ──────────────────────────────────────────────────

    def _reload_locked(self) -> None:
        """Re-read jobs from disk (caller must hold both thread + file lock).

        Ensures a claim decision is based on the latest cross-process state so
        a job already claimed/leased by another process is observed. Raises
        ``OSError`` and keeps the jobs in memory if the file cannot be read, so
        that no caller writes a file without the saved jobs.
        """
        (
            self._jobs,
            self._unread_schedules,
            self._migrated,
            self._job_state,
            self._default_timezone,
        ) = self._read_config()

    def _load(self) -> None:
        """Load schedule jobs from config.yaml's ``schedules`` section."""
        try:
            self._reload_locked()
        except OSError as e:
            logger.warning("Failed to load schedules from %s: %s", self._path, e)

    def _read_config(
        self,
    ) -> Tuple[
        Dict[str, ScheduleJob],
        Dict[Any, Any],
        List[str],
        Dict[str, Dict],
        Optional[str],
    ]:
        """Read config.yaml without mutating in-memory state on read error."""
        if not os.path.exists(self._path):
            return {}, {}, [], {}, None
        import yaml
        try:
            with open(self._path, "r") as f:
                data = yaml.safe_load(f)
            if data is None:
                data = {}
            if not isinstance(data, dict):
                raise ValueError("it does not hold a mapping")
        except (OSError, ValueError, yaml.YAMLError) as e:
            raise OSError(
                f"Cannot read the saved schedules in {self._path}: {e}. The file was left "
                "as it is. Repair it, or move it away to start without schedules."
            ) from e
        default_timezone: Optional[str] = None
        scheduler_config = data.get("scheduler", {})
        if isinstance(scheduler_config, dict):
            configured_timezone = (
                scheduler_config.get("timezone") or scheduler_config.get("tz")
            )
            if configured_timezone:
                resolve_schedule_timezone(configured_timezone)
                default_timezone = configured_timezone
        jobs: Dict[str, ScheduleJob] = {}
        unread: Dict[Any, Any] = {}
        schedules = data.get("schedules") or {}
        if isinstance(schedules, dict):
            known = self._unread_schedules
            for job_id, job_data in schedules.items():
                try:
                    if not job_data["name"]:
                        raise ValueError("it has no name")
                    job = ScheduleJob.from_dict({"id": job_id, **job_data})
                    jobs[job.id] = job
                except Exception as e:
                    # Log each one once, not at every reload.
                    if job_id not in known or known[job_id] != job_data:
                        logger.warning(
                            "Schedule '%s' in %s is not valid and is kept as it is: %r",
                            job_id, self._path, e)
                    unread[job_id] = job_data
        migrated_raw = data.get("migrated_schedules")
        migrated = list(migrated_raw) if isinstance(migrated_raw, list) else []
        job_state: Dict[str, Dict] = {}
        raw_state = data.get("job_state", {})
        if isinstance(raw_state, dict):
            for job_id, state in raw_state.items():
                if isinstance(state, dict):
                    job_state[str(job_id)] = state
        return jobs, unread, migrated, job_state, default_timezone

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
            schedules = dict(self._unread_schedules)
            for job in self._jobs.values():
                schedules[job.id] = job.to_dict()
            data["schedules"] = schedules
            if self._migrated:
                data["migrated_schedules"] = self._migrated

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

    def _read_history(self) -> Optional[List[RunRecord]]:
        """Read run_history.yaml; ``[]`` if absent, ``None`` if unreadable."""
        if not os.path.exists(self._history_path):
            return []
        try:
            import yaml
            with open(self._history_path, "r") as f:
                data = yaml.safe_load(f) or []
            if not isinstance(data, list):
                raise ValueError("it does not hold a list")
            return [RunRecord.from_dict(d) for d in data if isinstance(d, dict)]
        except Exception as e:
            logger.warning("Failed to load history from %s: %s", self._history_path, e)
            return None

    def _save_history(self) -> bool:
        """Save execution history to run_history.yaml; ``True`` on success."""
        try:
            import yaml
            os.makedirs(os.path.dirname(self._history_path), exist_ok=True)
            data = [r.to_dict() for r in self._history]
            tmp = self._history_path + ".tmp"
            with open(tmp, "w") as f:
                yaml.dump(data, f, default_flow_style=False, sort_keys=False)
            os.replace(tmp, self._history_path)
            return True
        except Exception as e:
            logger.warning("Failed to save history to %s: %s", self._history_path, e)
            return False

    # ── migration ────────────────────────────────────────────────────

    def migrate_from_json(self, json_path: Optional[str] = None) -> int:
        """Import jobs from a legacy ``jobs.json`` file, each job once.

        The imported ids are saved in ``config.yaml`` under
        ``migrated_schedules``: a job that was removed since does not return.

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
            jobs = [ScheduleJob.from_dict(d) for d in items]
            with self._lock, self._file_lock():
                self._reload_locked()
                new = [job for job in jobs if job.id not in self._migrated]
                if not new:
                    return 0
                count = 0
                for job in new:
                    self._migrated.append(job.id)
                    if job.id not in self._jobs and job.id not in self._unread_schedules:
                        self._jobs[job.id] = job
                        count += 1
                if not self._save():
                    self._reload_locked()
                    return 0
            if count:
                logger.info(
                    "Migrated %d schedule(s) from %s into config.yaml",
                    count, json_path,
                )
            return count
        except Exception as e:
            logger.warning("Failed to migrate from %s: %s", json_path, e)
            return 0
