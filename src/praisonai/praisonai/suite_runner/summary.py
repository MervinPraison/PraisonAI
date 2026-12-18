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


def summary_lines(totals: Dict[str, int], ci: bool = False) -> List[str]:
    """Return the per-status rows and the Total line for ``RunReport.totals``.

    Args:
        totals: ``RunReport.totals``; its ``total`` entry is the item count.
        ci: Plain-text rows without icons, for CI logs.
    """
    if ci:
        lines = [f"  {f'{label.upper()}:':<9}{totals[key]}" for key, _, label in _ROWS]
        lines.append("  -----------------")
        lines.append(f"  {'TOTAL:':<9}{totals['total']}")
    else:
        lines = [f"  {icon} {f'{label}:':<9}{totals[key]}" for key, icon, label in _ROWS]
        lines.append("  ─────────────────")
        lines.append(f"  {'Total:':<11}{totals['total']}")
    return lines
