"""``each ...`` clock-time schedules parse like ``every ...``.

``parse_schedule`` treats a leading ``each`` as recurring, but the
natural-language converter only stripped ``every``, so ``each day at 9am``
was rejected as an unrecognised expression.
"""

import pytest
from praisonaiagents.scheduler.parser import parse_schedule

pytest.importorskip("croniter")


@pytest.mark.parametrize(
    "expr,cron",
    [
        ("each day at 9am", "0 9 * * *"),
        ("Each day at 9:30pm", "30 21 * * *"),
        ("each monday 9am", "0 9 * * 1"),
        ("each weekday at 8am", "0 8 * * 1-5"),
    ],
)
def test_each_is_recurring_like_every(expr, cron):
    every = parse_schedule("every " + expr.split(" ", 1)[1])
    s = parse_schedule(expr)
    assert s.kind == "cron"
    assert s.cron_expr == cron == every.cron_expr
