"""
Shared due-check logic for scheduled jobs.

Extracted so both the stateless :class:`~praisonaiagents.scheduler.runner.ScheduleRunner`
and any store implementing atomic ``claim_due`` (e.g.
:class:`~praisonaiagents.scheduler.store.FileScheduleStore`) share one
definition of "is this job due now?" rather than duplicating it.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import inspect
import os
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from praisonaiagents._logging import get_logger

logger = get_logger(__name__)


def resolve_schedule_timezone(tz: str | None = None) -> ZoneInfo:
    """Resolve an explicit or instance-default IANA timezone.

    ``PRAISONAI_SCHEDULE_TIMEZONE`` supplies the process-wide default; UTC is
    retained when neither the schedule nor the instance selects a timezone.
    """
    name = tz or os.environ.get("PRAISONAI_SCHEDULE_TIMEZONE") or "UTC"
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, TypeError) as exc:
        raise ValueError(f"Unknown IANA timezone: {name!r}") from exc


def localize_wall_clock(target: datetime, tz: str | None = None) -> datetime:
    """Attach the zone a naive wall-clock timestamp was written in.

    A naive ``at`` string is what a person typed from their own clock, so it
    means *that wall-clock time in the schedule's zone*, resolved in order:
    the schedule's explicit ``tz``, then ``PRAISONAI_SCHEDULE_TIMEZONE``, then
    the system's local zone. It is never UTC by default -- stamping UTC is
    exactly the defect that made one-shot jobs fire an hour off outside UTC.

    An already-aware ``target`` is returned unchanged: an explicit offset in
    the string always wins over any default.

    The local-zone branch uses :meth:`datetime.astimezone` on the naive value
    so the offset is the one in force *on that date* (DST-correct), not the
    offset in force right now.

    Raises ``ValueError`` when the named zone is not a known IANA zone.
    """
    if target.tzinfo is not None:
        return target
    name = tz or os.environ.get("PRAISONAI_SCHEDULE_TIMEZONE")
    if name:
        return target.replace(tzinfo=resolve_schedule_timezone(name))
    return target.astimezone()


def next_fire_time(
    cron_expr: str,
    base: float,
    tz: str | None = None,
) -> float:
    """Return the next cron fire time (epoch) strictly after ``base``.

    Pure helper owning the "compute next fire from a base" step so wrapper
    tickers can share core's cron timing rather than re-implementing it.
    Requires the optional ``croniter`` engine; callers guard its import and
    the ``(ValueError, KeyError, TypeError)`` raised by malformed expressions.
    """
    from croniter import croniter  # type: ignore[import-untyped]

    base_datetime = datetime.fromtimestamp(base, resolve_schedule_timezone(tz))
    return croniter(cron_expr, base_datetime).get_next(datetime).timestamp()


def scheduled_instant(
    job: Any,
    now: float,
    default_timezone: str | None = None,
) -> float | None:
    """Return the epoch of the occurrence this due job is firing *for*.

    When a recurring job becomes due at ``now`` it is firing for a specific
    scheduled slot that may lie in the past (the process was down when the
    slot arrived). This returns that slot's canonical instant so a misfire
    policy can decide whether recovery is still within an acceptable grace
    window. ``None`` is returned when there is no meaningful past slot (a
    never-run interval job, or a kind/expression that cannot be evaluated).

    - ``every``: the *first* slot that came due after ``last_run_at``
      (``last_run_at + every_seconds``). Its age measures how long the job has
      been overdue — the meaningful lateness for a coalesced recovery.
    - ``cron``: the last cron fire at or before ``now`` (the slot being
      recovered for a daily/weekly schedule).
    - ``at``: the target instant itself.
    """
    sched = job.schedule
    if sched.kind == "every":
        if sched.every_seconds is None or job.last_run_at is None:
            return None
        if now - job.last_run_at < sched.every_seconds:
            return None
        return job.last_run_at + sched.every_seconds
    if sched.kind == "at":
        if sched.at is None:
            return None
        try:
            return localize_wall_clock(
                datetime.fromisoformat(sched.at),
                sched.tz or default_timezone,
            ).timestamp()
        except (ValueError, TypeError):
            return None
    if sched.kind == "cron":
        if sched.cron_expr is None:
            return None
        try:
            from croniter import croniter  # type: ignore[import-untyped]
        except ImportError:
            return None
        try:
            zone = resolve_schedule_timezone(sched.tz or default_timezone)
            base_utc = datetime.fromtimestamp(now, timezone.utc)
            if not base_utc.microsecond:
                # get_prev is strict. Accept the shifted lookup only if it
                # finds this tick, since the shift can alter DST fold handling.
                after_tick = (base_utc + timedelta(microseconds=1)).astimezone(zone)
                tick = croniter(sched.cron_expr, after_tick).get_prev(datetime).timestamp()
                if tick == now:
                    return tick
            return croniter(sched.cron_expr, base_utc.astimezone(zone)).get_prev(datetime).timestamp()
        except (ValueError, KeyError, TypeError):
            return None
    return None


def is_misfire(
    job: Any,
    now: float,
    default_timezone: str | None = None,
) -> bool:
    """Whether a *due* job's occurrence should be suppressed as a misfire.

    Shared by every atomic-claim store so the misfire decision is defined once.
    Returns ``True`` when the occurrence the job is firing for is older than
    ``misfire_grace_seconds`` — a stale run whose slot passed while the process
    was down. Such an occurrence is recorded as ``missed`` (observable) instead
    of firing a late, no-longer-useful run. An occurrence still within the
    grace window (or a first run) coalesces into a single normal fire on
    recovery, the pre-existing behaviour.

    With no grace set this is always ``False`` — existing jobs keep firing
    exactly as before. A first run (``last_run_at is None``) is never a misfire
    for any kind: there is no missed *recurrence* to suppress, only the initial
    fire, which must always run (matching ``is_due``'s never-run branches).
    """
    grace = getattr(job, "misfire_grace_seconds", None)
    if grace is None:
        return False
    # A first run is the initial fire, not a recovered recurrence — always let
    # it run. ``every`` already encodes this (``scheduled_instant`` returns
    # ``None`` with no ``last_run_at``); make it explicit for ``cron``/``at``
    # too so a never-run job past a stale slot is not marked missed unfired.
    if getattr(job, "last_run_at", None) is None:
        return False
    # Tolerate a mis-typed grace (e.g. a hand-edited quoted YAML value that
    # slipped past coercion): a bad policy value must never raise and abort the
    # whole claim pass — treat it as "no misfire" so other due jobs still fire.
    try:
        grace_val = float(grace)
    except (TypeError, ValueError):
        return False
    instant = scheduled_instant(job, now, default_timezone)
    if instant is None:
        return False
    age = now - instant
    if age <= 0:
        return False
    return age > grace_val


# Upper bound on a single quota hold (24h) so a bogus/huge provider Retry-After
# cannot park a recurring job indefinitely.
_MAX_HOLD_SECONDS = 86_400.0


def quota_hold_from_failure(
    error: Any,
    now: float,
    slack_seconds: float = 60.0,
) -> float | None:
    """Return an epoch to park a job past a provider's rate-limit window.

    Pure decision helper for the "provider-quota-aware hold": given a run's
    failure it decides whether the job should stop re-firing until the
    provider's own reset window elapses. Returns ``now + Retry-After + slack``
    when the failure is a rate-limit / quota signal carrying a usable reset
    hint, else ``None`` (no hold — a non-quota failure keeps today's behaviour).

    Reuses the core error classifier so a 429/quota error is recognised by
    exception type, HTTP status code, or message, and the reset window is read
    from the provider's ``Retry-After`` header / ``retry_after`` attribute /
    message text — no new parsing surface. The small ``slack_seconds`` avoids
    re-firing the instant the window reopens (clock skew / provider rounding).

    Args:
        error: The failure — an ``Exception`` (preferred, so the classifier can
            read the response headers) or an error string.
        now: Epoch the failure was observed at.
        slack_seconds: Extra seconds added past the provider's reset window.

    Returns:
        The epoch before which the job should be parked, or ``None`` when the
        failure is not a quota signal or carries no usable reset window.
    """
    from praisonaiagents.llm.error_classifier import (
        ErrorCategory,
        classify_error,
        extract_retry_after,
    )

    exc = error if isinstance(error, Exception) else Exception(str(error or ""))
    if classify_error(exc) != ErrorCategory.RATE_LIMIT:
        return None
    # Honour the provider's full reset window (unlike in-tick backoff, which caps
    # at 5 minutes) so a long quota window parks the job instead of re-firing —
    # but bound it to 24h so a bogus/huge value can't park a job indefinitely.
    retry_after = extract_retry_after(exc, cap_seconds=_MAX_HOLD_SECONDS)
    if not retry_after or retry_after <= 0:
        return None
    return now + float(retry_after) + max(float(slack_seconds), 0.0)


def past_until(job: Any, now: float, default_timezone: str | None = None) -> bool:
    """Return ``True`` when ``now`` is at or past the job's ``until`` end instant."""
    until = getattr(job, "until", None)
    if until is None:
        return False
    try:
        until_ts = localize_wall_clock(
            datetime.fromisoformat(until),
            job.schedule.tz or default_timezone,
        ).timestamp()
    except (ValueError, TypeError):
        # Fail safe: a stop bound that cannot be parsed must NOT let the
        # job run past it forever. Treat it as elapsed; the claim path then
        # retires it via ``ScheduleJob.should_retire`` (which returns True
        # for an unparseable ``until``) rather than firing it.
        logger.warning("Invalid 'until' timestamp for job %s: %s", job.id, until)
        return True
    return now >= until_ts


DEFAULT_IDLE_THRESHOLD_SECONDS = 60.0


def _activity_probe_call(
    method: Any,
    session_id: str,
    channel: str | None,
    *,
    chat_id: str | None = None,
    thread_id: str | None = None,
) -> Any:
    """Call a session-activity probe with the optional routing context it accepts.

    A delivery usually names its channel, and a gateway can hold several
    channel bots at once, so the same raw session key on an unrelated channel
    must not be read as activity for this target. A per-chat group session
    additionally needs the chat/thread route to resolve the same storage key
    that inbound turns write. Probes that only accept ``session_id`` (the
    original shape of ``SessionActivityProtocol``) are still called unchanged:
    narrowing the probe is an optional capability.

    Keyword arguments are only passed when the corresponding parameter can
    actually receive a keyword (``POSITIONAL_OR_KEYWORD`` or ``KEYWORD_ONLY``,
    or a ``**kwargs`` catch-all). A positional-only parameter named
    ``channel`` must not be turned into a keyword call.
    """
    try:
        params = list(inspect.signature(method).parameters.values())
    except (TypeError, ValueError):
        params = []
    has_var_kw = any(p.kind is p.VAR_KEYWORD for p in params)
    by_name = {
        p.name: p
        for p in params
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }

    def _accepts_keyword(name: str) -> bool:
        param = by_name.get(name)
        if param is None:
            return has_var_kw
        return param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)

    kwargs: dict[str, str] = {}
    if channel and _accepts_keyword("channel"):
        kwargs["channel"] = channel
    if chat_id and _accepts_keyword("chat_id"):
        kwargs["chat_id"] = chat_id
    if thread_id and _accepts_keyword("thread_id"):
        kwargs["thread_id"] = thread_id
    if kwargs:
        return method(session_id, **kwargs)
    return method(session_id)


def is_session_idle(job: Any, probe: Any) -> bool:
    """Return ``False`` when an ``idle_only`` job's target session is active.

    A session is active when a turn is in flight or the last activity was
    less than ``idle_threshold_seconds`` ago (default 60s). Jobs without
    ``idle_only``, jobs without a ``delivery.session_id``, and callers without
    a probe always return ``True``: busy cannot be proven, so the job runs.
    """
    if not getattr(job, "idle_only", False) or probe is None:
        return True
    delivery = getattr(job, "delivery", None)
    session_id = getattr(delivery, "session_id", None) if delivery else None
    if not session_id:
        return True
    channel = getattr(delivery, "channel", None)
    chat_id = getattr(delivery, "channel_id", None)
    thread_id = getattr(delivery, "thread_id", None)
    if _activity_probe_call(
        probe.is_session_busy, session_id, channel,
        chat_id=chat_id, thread_id=thread_id,
    ):
        return False
    gap = _activity_probe_call(
        probe.seconds_since_activity, session_id, channel,
        chat_id=chat_id, thread_id=thread_id,
    )
    threshold = getattr(job, "idle_threshold_seconds", None)
    if threshold is None:
        threshold = DEFAULT_IDLE_THRESHOLD_SECONDS
    return gap is None or gap >= threshold


def is_due(
    job: Any,
    now: float,
    default_timezone: str | None = None,
) -> bool:
    """Return ``True`` if ``job`` is due to run at epoch ``now``.

    Supports the three schedule kinds: ``every`` (interval), ``at`` (one-shot
    ISO timestamp) and ``cron`` (5-field expression, requires optional
    ``croniter``). Disabled jobs are the caller's concern and are not filtered
    here.

    A bounded recurring job carries an optional stop condition — a ``max_runs``
    budget and/or an ``until`` end instant. Once either is met the job is no
    longer due, so it never fires or delivers again before the claim path
    retires it (see :meth:`ScheduleJob.should_retire`).
    """
    sched = job.schedule

    # Bounded-run stop conditions short-circuit before any kind check so a
    # spent job is neither due nor delivered (no final stale send).
    max_runs = getattr(job, "max_runs", None)
    run_count = getattr(job, "run_count", 0)
    if max_runs is not None and run_count >= max_runs:
        return False
    # Provider-quota hold short-circuits before the kind check: while a job is
    # parked past a provider's known-closed window (a 429/quota ``Retry-After``
    # captured on a prior failure) it is not due, so it stops re-firing and
    # re-failing every tick against a benched provider. Any intervening fires
    # coalesce — the job becomes due again at the first legal instant once the
    # hold elapses. The executor clears ``hold_until`` on the first run that
    # reaches the model (proof the window reopened).
    hold_until = getattr(job, "hold_until", None)
    if hold_until is not None and now < hold_until:
        return False

    if past_until(job, now, default_timezone):
        return False

    if sched.kind == "every":
        if sched.every_seconds is None:
            return False
        if job.last_run_at is None:
            return True  # Never run → due immediately
        return (now - job.last_run_at) >= sched.every_seconds

    if sched.kind == "at":
        if sched.at is None:
            return False
        if job.last_run_at is not None:
            return False  # Already ran
        try:
            # ``parse_schedule`` stamps every ``at`` it produces with its zone,
            # so a string reaching here is normally aware and evaluated as-is.
            # A naive string (a job stored before zones were stamped, or a
            # hand-written config.yaml entry) is a legacy wall-clock value:
            # ``localize_wall_clock`` reads it in the schedule tz, else the
            # instance default, else PRAISONAI_SCHEDULE_TIMEZONE, else the
            # runner's local zone -- never UTC by default.
            target = localize_wall_clock(
                datetime.fromisoformat(sched.at),
                sched.tz or default_timezone,
            )
            # Evaluate against the caller-supplied ``now`` (not wall-clock) so
            # one-shot jobs are deterministic and consistent with every/cron.
            return now >= target.timestamp()
        except (ValueError, TypeError):
            logger.warning("Invalid 'at' timestamp for job %s: %s", job.id, sched.at)
            return False

    if sched.kind == "cron":
        if sched.cron_expr is None:
            return False
        try:
            from croniter import croniter  # type: ignore[import-untyped]
        except ImportError:
            logger.warning(
                "croniter not installed — cron schedules are unavailable. "
                "Install with: pip install croniter"
            )
            return False
        base_time = job.last_run_at or job.created_at
        try:
            next_run = next_fire_time(
                sched.cron_expr,
                base_time,
                sched.tz or default_timezone,
            )
        except (ValueError, KeyError, TypeError) as e:
            # A malformed cron expression must not abort the whole tick loop
            # (which iterates all jobs) — treat this job as not-due instead.
            logger.warning(
                "Invalid cron expression for job %s (%r): %s",
                job.id, sched.cron_expr, e,
            )
            return False
        return now >= next_run

    return False


def lease_state(job: Any, now: float, owner_id: str) -> str | None:
    """Classify a job's claim lease for an atomic ``claim_due``.

    Returns:
        ``"busy"`` when another owner holds an unexpired lease, or this owner
        still holds one on a spent (retiring) job whose run is in flight;
        ``"abandoned"`` when a lease expired without ``complete`` — the run
        crashed or the process died mid-run; ``"done"`` when a spent job's
        run finished (lease released) but it was not removed yet; ``None``
        when the job is free to be evaluated for due-ness.
    """
    lease_until = getattr(job, "_lease_until", 0.0) or 0.0
    lease_owner = getattr(job, "_lease_owner", None)
    retiring = getattr(job, "_retiring", 0)
    if lease_owner is not None and lease_until > now:
        if lease_owner != owner_id or retiring:
            return "busy"
        return None
    if lease_owner is not None:
        return "abandoned"
    return "done" if retiring else None
