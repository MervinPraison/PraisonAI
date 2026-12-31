"""Declarative gateway schedules (Issue #4913).

Bridges a ``schedules:`` block in gateway.yaml into the existing core
``ScheduleRunner`` store, so a recurring agent→channel delivery is a few lines
of YAML with no Python — reaching CLI+YAML+Python parity with every other
gateway capability.

The heavy machinery (models, runner/store, executor, delivery loop) already
lives in ``praisonaiagents.scheduler`` and ``praisonai_bot``; this module only
coerces each YAML entry into a core ``ScheduleJob`` + ``DeliveryTarget`` and
upserts it (idempotent on a stable id derived from the YAML key).
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Optional

from praisonaiagents._logging import get_logger

logger = get_logger(__name__)


# Prefix marking a schedule as config-originated (declared in ``gateway.yaml``)
# rather than created in-chat via the agent-callable tool. Reconciliation only
# ever prunes jobs carrying this prefix, so chat-created jobs (random ids) are
# never touched.
_CONFIG_JOB_PREFIX = "cfg-"


def _stable_job_id(job_key: str) -> str:
    """Derive a stable, idempotent job id from a YAML schedule key.

    Deterministic so re-loading the same config upserts the same job rather
    than accumulating duplicates on every boot / hot-reload.
    """
    digest = hashlib.sha1(f"gateway-schedule:{job_key}".encode("utf-8")).hexdigest()
    return f"{_CONFIG_JOB_PREFIX}{digest[:12]}"


def _schedule_expr(spec: Dict[str, Any]) -> str:
    """Build a ``parse_schedule`` expression from a YAML schedule spec.

    Accepts exactly one of ``cron`` / ``every`` / ``at`` (validated upstream by
    ``ScheduleConfigSchema``). ``every`` accepts a bare interval like ``24h`` /
    ``30m`` / ``10s`` (mapped to the ``*/24h`` interval grammar) or a raw
    number of seconds.
    """
    if spec.get("cron"):
        return f"cron:{spec['cron']}"
    if spec.get("at"):
        return f"at:{spec['at']}"
    every = str(spec.get("every", "")).strip()
    # A raw integer is a number of seconds. Map it to the "*/Ns" grammar so the
    # parser rejects 0 instead of reading a bare "0" as midnight.
    if every.isdigit():
        return f"*/{every}s"
    # Bare intervals like "24h" become the "*/24h" interval grammar.
    if every and not every.startswith("*/"):
        return f"*/{every}"
    return every


def schedule_job_from_config(job_key: str, spec: Dict[str, Any]):
    """Coerce one ``schedules:`` entry into a core ``ScheduleJob``.

    Args:
        job_key: The YAML map key (e.g. ``"morning-brief"``) — used as the job
            name and to derive a stable, idempotent id.
        spec: The validated schedule spec dict.

    Returns:
        A ``praisonaiagents.scheduler.ScheduleJob`` ready to upsert.
    """
    from praisonaiagents.scheduler.models import DeliveryTarget, ScheduleJob
    from praisonaiagents.scheduler.parser import parse_schedule

    sched = parse_schedule(_schedule_expr(spec), tz=spec.get("tz") or None)

    def _target(key: str) -> Optional[DeliveryTarget]:
        deliver = spec.get(key)
        if isinstance(deliver, dict) and deliver.get("channel"):
            thread_id = deliver.get("thread_id")
            if isinstance(thread_id, int) and not isinstance(thread_id, bool):
                # YAML reads ``thread_id: 42`` as an int; DeliveryTarget takes a str.
                thread_id = str(thread_id)
            return DeliveryTarget(
                channel=deliver["channel"],
                channel_id=str(deliver.get("channel_id", "") or ""),
                thread_id=thread_id,
                session_id=deliver.get("session_id"),
                continuable=deliver.get("continuable", True),
            )
        return None

    delivery = _target("deliver")
    failure_delivery = _target("failure_deliver")
    # Leave the default constructor compatible with older core releases.
    job_options = {}
    if any(key in spec for key in ("idle_only", "idle_threshold_seconds", "session_target", "session_id")):
        from ..bots._config_schema import ScheduleConfigSchema

        # Validate after the existing loader's interval and channel-ID coercions.
        normalized = {
            **spec,
            "agent": spec.get("agent") or "",
            "prompt": spec.get("prompt") or "",
            "deliver": delivery.to_dict() if delivery else None,
            "failure_deliver": failure_delivery.to_dict() if failure_delivery else None,
        }
        if spec.get("every") is not None:
            normalized["every"] = str(spec["every"])
        validated = ScheduleConfigSchema(**normalized)
        if validated.idle_only:
            if not hasattr(ScheduleJob, "idle_only"):
                raise ValueError("idle_only requires a newer praisonaiagents package")
            job_options = {
                "idle_only": True,
                "idle_threshold_seconds": validated.idle_threshold_seconds,
            }
        if validated.session_id:
            if not hasattr(ScheduleJob, "session_id"):
                raise ValueError("session_id requires a newer praisonaiagents package")
            job_options["session_id"] = validated.session_id

    return ScheduleJob(
        id=_stable_job_id(job_key),
        name=job_key,
        schedule=sched,
        message=spec.get("prompt", ""),
        agent_id=spec.get("agent") or None,
        session_target=spec.get("session_target", "isolated"),
        delivery=delivery,
        failure_delivery=failure_delivery,
        pre_run=spec.get("pre_run"),
        enabled=spec.get("enabled", True),
        **job_options,
    )


def _prune_removed_config_jobs(store, wanted_ids: set) -> int:
    """Remove config-originated jobs no longer declared in ``gateway.yaml``.

    Config-as-code: a schedule deleted or renamed in the YAML must stop firing
    on the next boot / hot-reload. Only jobs carrying ``_CONFIG_JOB_PREFIX`` are
    ever considered, so chat-created jobs (random ids) are never touched.
    """
    if not (hasattr(store, "list") and hasattr(store, "remove")):
        return 0
    pruned = 0
    try:
        existing_jobs = store.list()
    except Exception as e:  # pragma: no cover - defensive
        logger.warning("Could not enumerate schedules for reconciliation: %s", e)
        return 0
    for job in existing_jobs:
        jid = getattr(job, "id", "")
        if jid.startswith(_CONFIG_JOB_PREFIX) and jid not in wanted_ids:
            try:
                if store.remove(jid):
                    pruned += 1
                    logger.info("Removed declarative schedule %r no longer in config", jid)
            except Exception as e:  # pragma: no cover - defensive
                logger.warning("Failed to prune schedule %r: %s", jid, e)
    return pruned


def load_schedules_into_store(config: Dict[str, Any], store) -> int:
    """Load a config's ``schedules:`` block into a schedule store (idempotent).

    Upserts each declared schedule onto its stable id and prunes config-owned
    jobs no longer present, so the store fully reconciles to the YAML on every
    boot / hot-reload — additions, edits and removals all take effect — without
    duplicating and without disturbing jobs created in-chat via the
    agent-callable tool (those carry their own random ids). Existing execution
    state (``last_run_at`` / ``next_run_at``) is carried over on upsert so an
    interval or one-shot job is not re-fired after a restart or edit.
    Best-effort: a single malformed entry is logged and skipped rather than
    aborting the whole gateway.

    Args:
        config: The loaded gateway config dict.
        store: A schedule store exposing ``get``/``add``/``update`` (and,
            optionally, ``list``/``remove`` for deletion reconciliation).

    Returns:
        The number of schedules successfully loaded.
    """
    schedules = (config or {}).get("schedules") or {}
    if not isinstance(schedules, dict):
        _prune_removed_config_jobs(store, set())
        return 0

    loaded = 0
    wanted_ids: set = set()
    for job_key, spec in schedules.items():
        if not isinstance(spec, dict):
            logger.warning("Skipping malformed schedule %r (not a mapping)", job_key)
            continue
        try:
            job = schedule_job_from_config(job_key, spec)
        except Exception as e:
            logger.warning("Skipping invalid schedule %r: %s", job_key, e)
            continue
        # A valid declaration is still present when its storage write fails.
        # Do not mistake a transient upsert failure for a config deletion.
        wanted_ids.add(job.id)
        try:
            existing = store.get(job.id) if hasattr(store, "get") else None
            if existing is not None:
                # Carry forward run-state so re-loading an unchanged (or edited)
                # config does not reset the schedule and re-fire an interval /
                # one-shot job after a restart. The store's ``update`` only
                # preserves the concurrency lease, not ``last_run_at``.
                prev_last_run = getattr(existing, "last_run_at", None)
                if prev_last_run is not None and job.last_run_at is None:
                    job.last_run_at = prev_last_run
                store.update(job)
            else:
                store.add(job)
            loaded += 1
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Failed to load schedule %r into store: %s", job_key, e)

    _prune_removed_config_jobs(store, wanted_ids)

    if loaded:
        logger.info("Loaded %d declarative gateway schedule(s) from config", loaded)
    return loaded
