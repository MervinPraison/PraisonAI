"""``in N <unit>`` accepts the same units as ``every N <unit>``.

``every 5 mins`` and ``every 2 days`` were accepted, but ``in 5 mins`` and
``in 2 days`` were rejected as unrecognised expressions.
"""

from datetime import datetime, timedelta, timezone

import pytest
from praisonaiagents.scheduler.parser import parse_schedule


@pytest.mark.parametrize(
    "expr,seconds",
    [
        ("in 20 minutes", 1200),
        ("in 5 mins", 300),
        ("in 30 secs", 30),
        ("in 2 hrs", 7200),
        ("in 1 day", 86400),
        ("in 2 days", 172800),
        ("in 1 week", 604800),
        ("in 3 Weeks", 3 * 604800),
    ],
)
def test_relative_one_shot_units(expr, seconds):
    before = datetime.now(timezone.utc)
    s = parse_schedule(expr)
    after = datetime.now(timezone.utc)

    assert s.kind == "at"
    at = datetime.fromisoformat(s.at)
    assert before + timedelta(seconds=seconds) <= at <= after + timedelta(seconds=seconds)


def test_relative_unknown_unit_still_rejected():
    with pytest.raises(ValueError):
        parse_schedule("in 5 fortnights")
