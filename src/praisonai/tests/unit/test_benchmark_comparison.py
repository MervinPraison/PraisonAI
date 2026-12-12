"""Verify how benchmark reports count independent worker rounds."""

import importlib.util
from pathlib import Path
from statistics import median


def _target(round_medians, direct_sdk_ms):
    return {
        "metrics": {
            "m10_execution_overhead_ms": {
                "value": median(round_medians) - direct_sdk_ms,
                "direct_sdk_task_ms": direct_sdk_ms,
            }
        },
        "workloads": {
            "single": [
                {"status": "ok", "task_ms": {"median": value, "samples": [value] * 30}}
                for value in round_medians
            ]
        },
    }


def test_comparison_counts_worker_rounds_instead_of_repeated_tasks():
    path = Path(__file__).resolve().parents[2] / "benchmarks" / "suite" / "report.py"
    spec = importlib.util.spec_from_file_location("benchmark_report", path)
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    results = {
        "frameworks": {
            "baseline": _target([2.0, 4.0], 1.0),
            "candidate": _target([25.0, 27.0], 1.0),
        }
    }

    comparison, flagged = report.compare(
        results, results, threshold=10.0, base_id="baseline", cand_id="candidate"
    )

    assert "inconclusive (2 vs 2 samples)" in comparison
    assert not flagged
