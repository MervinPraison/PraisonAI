"""
Schedule expression parser for PraisonAI Agents.

Parses human-friendly schedule strings into ``Schedule`` objects.
No external dependencies for interval parsing; ``croniter`` is optional
and only imported when a cron expression is used.

Supported formats:
    "hourly"                  → every 3600s
    "daily"                   → every 86400s
    "*/30m"                   → every 1800s
    "*/6h"                    → every 21600s
    "*/10s"                   → every 10s
    "every 5 minutes"         → every 300s ("every hour", "every 2 days", …)
    "3600"                    → every 3600s (raw seconds)
    "cron:0 7 * * *"          → cron expression
    "at:2026-03-01T09:00:00"  → one-shot ISO timestamp (naive = wall clock in
                                the schedule tz / PRAISONAI_SCHEDULE_TIMEZONE /
                                the local zone; stored with that zone attached)
    "in 20 minutes"           → one-shot ~20min from now
    "at 9am"                  → one-shot next 09:00
    "every day at 9am"        → daily at 09:00 (cron)
    "weekdays at 9am"         → Mon-Fri at 09:00 (cron)
    "every monday 9am"        → day-of-week at clock time (cron)
"""

import os
import re
from datetime import datetime, timedelta, timezone

from .models import Schedule

_KEYWORD_MAP = {
    "hourly": 3600,
    "daily": 86400,
    "weekly": 604800,
}

_INTERVAL_RE = re.compile(
    r"^\*?/?\*?(\d+)\s*(s|sec|second|seconds|m|min|minute|minutes|h|hr|hour|hours)$",
    re.IGNORECASE,
)

_UNIT_MULTIPLIER = {
    "s": 1, "sec": 1, "second": 1, "seconds": 1,
    "m": 60, "min": 60, "minute": 60, "minutes": 60,
    "h": 3600, "hr": 3600, "hour": 3600, "hours": 3600,
}

# Natural-language interval: "every 5 minutes", "every hour", "every 2 days".
_EVERY_UNITS = {
    **_UNIT_MULTIPLIER,
    "secs": 1, "mins": 60, "hrs": 3600,
    "day": 86400, "days": 86400, "week": 604800, "weeks": 604800,
}
_EVERY_INTERVAL_RE = re.compile(
    # (?a:...) keeps the unit match ASCII: "\u017fecs" must not fold onto "secs".
    r"^every\s+(?:(\d+)\s*)?((?a:"
    + "|".join(sorted(_EVERY_UNITS, key=len, reverse=True))
    + r"))$",
    re.IGNORECASE,
)
# Relative one-shot: "in 20 minutes", "in 5 mins", "in 2 days" -- same units
# as the "every ..." form.
_RELATIVE_RE = re.compile(
    r"^in\s+(\d+)\s*((?a:"
    + "|".join(sorted(_EVERY_UNITS, key=len, reverse=True))
    + r"))$",
    re.IGNORECASE,
)


def _interval(value: int, unit: str, tz: str | None) -> Schedule:
    """Build an interval Schedule; a zero interval would fire on every tick."""
    seconds = value * _EVERY_UNITS[unit.lower()]
    if seconds < 1:
        raise ValueError("Schedule interval must be at least 1 second")
    return Schedule(kind="every", every_seconds=seconds, tz=tz)

# Day-of-week names → cron day field (0 or 7 = Sunday). Aliases map to ranges.
_NL_DOW = {
    "sunday": "0", "sun": "0",
    "monday": "1", "mon": "1",
    "tuesday": "2", "tue": "2", "tues": "2",
    "wednesday": "3", "wed": "3",
    "thursday": "4", "thu": "4", "thur": "4", "thurs": "4",
    "friday": "5", "fri": "5",
    "saturday": "6", "sat": "6",
    "weekday": "1-5", "weekdays": "1-5",
    "weekend": "0,6", "weekends": "0,6",
}

# Clock time, e.g. "9am", "9:30pm", "17:00", "9 am".
_CLOCK_RE = re.compile(
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<ampm>am|pm)?",
    re.IGNORECASE,
)


def _parse_clock(text: str):
    """Parse a clock-time fragment into ``(hour, minute)`` or ``None``."""
    m = _CLOCK_RE.fullmatch(text.strip())
    if not m:
        return None
    hour = int(m.group("hour"))
    minute = int(m.group("minute") or 0)
    ampm = (m.group("ampm") or "").lower()
    if ampm:
        if hour < 1 or hour > 12:
            return None
        if ampm == "pm" and hour != 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
    if hour > 23 or minute > 59:
        return None
    return hour, minute


def _natural_to_cron(expr: str):
    """Convert a natural-language schedule to a 5-field cron string.

    Returns the cron string for recurring day-of-week / daily clock times,
    or ``None`` when the expression is not a recurring NL form (callers then
    fall through to the one-shot / interval / cron paths).
    """
    lower = expr.lower().strip()
    lower = re.sub(r"^(?:every|each)\s+", "", lower)
    lower = re.sub(r"(?:^|\s)(?:at|on)\s+", " ", lower)
    lower = re.sub(r"\s+", " ", lower).strip()
    if not lower:
        return None

    # Drop filler words that carry no scheduling meaning once "every"/"at"/"on"
    # have been stripped ("every day at 9am" -> daily; "each morning" unsupported).
    _FILLER = {"day", "daily", "the", "of", "a"}
    tokens = [t for t in lower.split(" ") if t and t not in _FILLER]
    dow_parts = []
    clock = None
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        # A comma-joined list of day names, e.g. "mon,wed,fri".
        if "," in tok and all(d in _NL_DOW for d in tok.split(",") if d):
            for d in tok.split(","):
                if d:
                    dow_parts.append(_NL_DOW[d])
            i += 1
            continue
        if tok in _NL_DOW:
            dow_parts.append(_NL_DOW[tok])
            i += 1
            continue
        # Otherwise attempt a clock time, possibly split across two tokens
        # ("9 am", "9:30 pm").
        joined = tok
        if i + 1 < len(tokens) and tokens[i + 1] in ("am", "pm"):
            joined = tok + tokens[i + 1]
            i += 1
        parsed = _parse_clock(joined)
        if parsed is None:
            return None
        if clock is not None:
            return None
        clock = parsed
        i += 1

    if clock is None:
        return None
    hour, minute = clock
    dow = ",".join(dow_parts) if dow_parts else "*"
    return f"{minute} {hour} * * {dow}"


def _clock_to_next_at(hour: int, minute: int, tz: str | None) -> str:
    """Return the next ISO timestamp for the given clock time (one-shot).

    The clock time is a wall-clock reading in the schedule's zone -- the
    explicit ``tz``, else ``PRAISONAI_SCHEDULE_TIMEZONE``, else the system's
    local zone -- so ``at 9am`` typed in London fires at 09:00 London time,
    not 09:00 UTC. The result is always timezone-aware, so ``is_due()`` never
    has to guess which zone the person meant.
    """
    from .due import localize_wall_clock, resolve_schedule_timezone

    name = tz or os.environ.get("PRAISONAI_SCHEDULE_TIMEZONE")
    now = datetime.now(resolve_schedule_timezone(name)) if name else datetime.now()
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    # Re-localise a naive (local-zone) target so its offset is the one in
    # force on the target date, not the one in force right now (DST edges).
    return localize_wall_clock(target, tz).isoformat()


def _cron_schedule(cron_expr: str, tz: str | None) -> Schedule:
    """Build a cron Schedule, refusing if nothing can evaluate it.

    ``is_due()`` returns False for a cron job when ``croniter`` is missing --
    a log line, no error, a job that never runs. A schedule the runtime
    cannot evaluate must be rejected here, where the user can still see the
    answer, not accepted and ignored. Every natural-language recurring form
    ("every day at 9am") arrives through this path.
    """
    try:
        from croniter import croniter  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ValueError(
            f"Schedule {cron_expr!r} needs the cron engine, which is not "
            "installed. Install with: pip install croniter"
        ) from exc
    if not croniter.is_valid(cron_expr):
        raise ValueError(f"Invalid cron expression: {cron_expr!r}")
    return Schedule(kind="cron", cron_expr=cron_expr, tz=tz)


def parse_schedule(expr: str, tz: str | None = None) -> Schedule:
    """Parse a schedule expression string into a ``Schedule`` object.

    Raises ``ValueError`` for unrecognised expressions.
    """
    if not expr or not expr.strip():
        raise ValueError("Schedule expression cannot be empty")

    expr = expr.strip()
    if tz:
        from .due import resolve_schedule_timezone
        resolve_schedule_timezone(tz)

    # Keyword shortcuts
    lower = expr.lower()
    if lower in _KEYWORD_MAP:
        return Schedule(kind="every", every_seconds=_KEYWORD_MAP[lower], tz=tz)

    # Cron prefix
    if lower.startswith("cron:"):
        cron_expr = expr[5:].strip()
        if not cron_expr:
            raise ValueError("Empty cron expression after 'cron:' prefix")
        return _cron_schedule(cron_expr, tz)

    # At prefix (ISO timestamp). A naive timestamp is the user's wall clock:
    # stamp it with the schedule tz / PRAISONAI_SCHEDULE_TIMEZONE / local zone
    # now, so the stored value names an unambiguous instant and is_due() never
    # has to guess. An explicit offset in the string is kept as written.
    if lower.startswith("at:"):
        at_str = expr[3:].strip()
        if not at_str:
            raise ValueError("Empty timestamp after 'at:' prefix")
        # Python 3.10's fromisoformat() does not accept the UTC designator.
        utc_designator = at_str.endswith("Z")
        iso_value = at_str[:-1] + "+00:00" if utc_designator else at_str
        try:
            parsed = datetime.fromisoformat(iso_value)
            if utc_designator and parsed.tzinfo is None:
                raise ValueError("UTC designator requires a time")
        except ValueError as exc:
            raise ValueError(f"Invalid ISO timestamp after 'at:' prefix: {at_str!r}") from exc
        from .due import localize_wall_clock
        return Schedule(kind="at", at=localize_wall_clock(parsed, tz).isoformat(), tz=tz)

    # Interval pattern: */30m, */6h, */10s
    m = _INTERVAL_RE.match(expr) or _EVERY_INTERVAL_RE.match(expr)
    if m:
        return _interval(int(m.group(1) or 1), m.group(2), tz)

    # Relative pattern: "in 20 minutes"
    m = _RELATIVE_RE.match(expr)
    if m:
        value = int(m.group(1))
        unit = m.group(2).lower()
        delta_seconds = value * _EVERY_UNITS[unit]
        target = datetime.now(timezone.utc) + timedelta(seconds=delta_seconds)
        return Schedule(kind="at", at=target.isoformat(), tz=tz)

    # Raw numeric seconds
    try:
        seconds = int(expr)
        if seconds > 0:
            return Schedule(kind="every", every_seconds=seconds, tz=tz)
    except ValueError:
        pass

    # Natural-language clock-time / day-of-week expressions:
    #   "at 9am"            → one-shot next 09:00
    #   "every day at 9am"  → daily at 09:00 (cron)
    #   "weekdays at 9am"   → Mon-Fri at 09:00 (cron)
    #   "every monday 9am"  → day-of-week at clock time (cron)
    # A bare clock time with no day / "every" is treated as a one-shot; any
    # recurring form ("every ...", "daily ...", a day-of-week) maps to cron.
    cron_expr = _natural_to_cron(expr)
    if cron_expr is not None:
        has_dow = cron_expr.rsplit(" ", 1)[-1] != "*"
        recurring = has_dow or bool(re.match(r"(?i)^\s*(every|daily|each)\b", expr))
        if recurring:
            return _cron_schedule(cron_expr, tz)
        minute, hour = cron_expr.split(" ")[:2]
        at = _clock_to_next_at(int(hour), int(minute), tz)
        return Schedule(kind="at", at=at, tz=tz)

    raise ValueError(
        f"Unrecognised schedule expression: {expr!r}. "
        "Use 'hourly', 'daily', '*/30m', 'every 5 minutes', 'cron:EXPR', 'at:ISO', 'in N minutes', "
        "'at 9am', 'every day at 9am', 'weekdays at 9am', or 'every monday 9am'."
    )
