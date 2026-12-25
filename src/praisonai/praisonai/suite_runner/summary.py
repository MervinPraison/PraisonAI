"""
Console summary shared by the suite commands (batch, docs, examples).

Every status a run can end in gets its own row, so the rows add up to the
Total line.
"""

from __future__ import annotations

from typing import Dict, List

# (status key, icon, label) in display order.
_ROWS = (
    ("passed", "✅", "Passed"),
    ("failed", "❌", "Failed"),
    ("skipped", "⏭️", "Skipped"),
    ("timeout", "⏱️", "Timeout"),
    ("not_run", "📝", "Not Run"),
    ("xfail", "⚠️", "XFail"),
)
STATUS_ICONS = {key: icon for key, icon, _ in _ROWS}


def summary_lines(totals: Dict[str, int], ci: bool = False) -> List[str]:
    """Return the per-status rows and the Total line for ``RunReport.totals``.

    Args:
        totals: Status counts from a current or older run report. Missing
            status counts are zero and a missing total is derived from them.
        ci: Plain-text rows without icons, for CI logs.
    """
    status_counts = {key: totals.get(key, 0) for key, _, _ in _ROWS}
    total = totals.get("total", sum(status_counts.values()))
    if ci:
        lines = [f"  {f'{label.upper()}:':<9}{status_counts[key]}" for key, _, label in _ROWS]
        lines.append("  -----------------")
        lines.append(f"  {'TOTAL:':<9}{total}")
    else:
        lines = [f"  {icon} {f'{label}:':<9}{status_counts[key]}" for key, icon, label in _ROWS]
        lines.append("  ─────────────────")
        lines.append(f"  {'Total:':<11}{total}")
    return lines
