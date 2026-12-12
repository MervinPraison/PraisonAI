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


def test_five_separated_worker_rounds_are_a_regression():
    path = Path(__file__).resolve().parents[2] / "benchmarks" / "suite" / "report.py"
    spec = importlib.util.spec_from_file_location("benchmark_report", path)
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    results = {
        "frameworks": {
            "baseline": _target([2.0, 2.1, 2.2, 2.3, 2.4], 1.0),
            "candidate": _target([25.0, 25.1, 25.2, 25.3, 25.4], 1.0),
        }
    }

    comparison, flagged = report.compare(
        results, results, threshold=10.0, base_id="baseline", cand_id="candidate"
    )

    assert flagged
    assert "REGRESSED" in comparison


def test_exact_mann_whitney_matches_known_values():
    path = Path(__file__).resolve().parents[2] / "benchmarks" / "suite" / "report.py"
    spec = importlib.util.spec_from_file_location("benchmark_report", path)
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    assert abs(report.mann_whitney_p([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]) - 2 / 252) < 1e-12
    assert report.mann_whitney_p([1, 3, 5, 7, 9], [2, 4, 6, 8, 10]) > 0.5
