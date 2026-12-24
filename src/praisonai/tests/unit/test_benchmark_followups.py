"""Offline checks for benchmark suite robustness: timeouts, failed rounds and tool-task rows."""

import importlib.util
import subprocess
import sys
from pathlib import Path

SUITE = Path(__file__).resolve().parents[2] / "benchmarks" / "suite"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"benchmark_{name}", SUITE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(SUITE))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(SUITE))
    return mod


def test_worker_timeout_is_an_error_result_not_an_abort(tmp_path):
    bench = _load("bench")
    out = tmp_path / "w.json"
    res = bench.run_worker([sys.executable, "-c", "import time; time.sleep(5)"], env=None, timeout=1,
                           cwd=tmp_path, out=out)
    assert res["status"] == "error"
    assert "timed out" in res["error"]


def test_worker_never_reads_a_stale_output_file(tmp_path):
    bench = _load("bench")
    out = tmp_path / "w.json"
    out.write_text('{"status": "ok", "stale": true}')
    res = bench.run_worker([sys.executable, "-c", "raise SystemExit(3)"], env=None, timeout=30, cwd=tmp_path, out=out)
    assert res["status"] == "error"
    assert "exited 3" in res["error"]


def _fw(failed_rounds=0, ok_rounds=5, tool_tokens=400, tool_calls=2.0):
    rounds = [{"status": "ok", "peak_rss_kernel_mib": 50.0, "peak_rss_sampled_mib": 50.0}] * ok_rounds
    rounds += [{"status": "error"}] * failed_rounds
    return {
        "metrics": {
            "x_token_overhead_tool_tokens": {"value": tool_tokens},
            "x_api_calls_per_tool_task": {"value": tool_calls},
        },
        "workloads": {"single": rounds},
    }


def test_tool_task_tokens_and_calls_are_compared():
    report = _load("report")
    res = {"frameworks": {"a": _fw(), "b": _fw(tool_tokens=500, tool_calls=3.0)}}
    text, flagged = report.compare(res, res, threshold=10.0, base_id="a", cand_id="b")
    assert flagged
    assert "Framework token overhead, tool task" in text
    assert "API calls per successful tool task" in text


def test_more_failed_rounds_is_flagged_even_when_baseline_had_some():
    report = _load("report")
    issues = report.health(_fw(failed_rounds=1, ok_rounds=4), _fw(failed_rounds=3, ok_rounds=2))
    assert any("more failed rounds" in what for _, what, _, _ in issues)
    assert not report.health(_fw(failed_rounds=1, ok_rounds=4), _fw(failed_rounds=1, ok_rounds=4))


def test_peak_samples_keep_round_alignment_across_failed_rounds():
    report = _load("report")
    fw = {"metrics": {}, "workloads": {
        "single": [{"status": "error"}, {"status": "ok", "peak_rss_kernel_mib": 10.0}],
        "tool": [{"status": "ok", "peak_rss_kernel_mib": 30.0}, {"status": "ok", "peak_rss_kernel_mib": 20.0}],
    }}
    xs, _ = report._samples(fw, "m12_peak_memory_mib")
    assert xs == [30.0, 20.0]  # round 2 is max(10, 20), not max(10, 30)


def test_node_worker_exits_non_zero_on_error(tmp_path):
    import shutil
    import pytest
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    adapter = tmp_path / "ad.cjs"
    adapter.write_text("module.exports = { doImport() { throw new Error('boom'); } };")
    r = subprocess.run([node, str(SUITE / "node" / "worker.cjs"), "--adapter", str(adapter), "--workload", "cold",
                        "--base-url", "http://127.0.0.1:9/v1", "--out", str(tmp_path / "o.json")],
                       capture_output=True, timeout=60)
    assert r.returncode == 1


def test_truncated_worker_output_is_an_error_result(tmp_path):
    bench = _load("bench")
    out = tmp_path / "w.json"
    code = f"open({str(out)!r}, 'w').write('{{\"status\": \"o'); raise SystemExit(1)"
    res = bench.run_worker([sys.executable, "-c", code], env=None, timeout=30, cwd=tmp_path, out=out)
    assert res["status"] == "error"
    assert "unreadable output" in res["error"]
    assert not out.exists()


def test_tool_rows_fall_back_to_older_results_files():
    report = _load("report")
    old = {"metrics": {"m15_token_overhead_tokens": {"value": 114, "detail": {"tool": {"overhead_tokens": 400}}},
                       "m16_api_calls_per_task": {"value": 1.0, "observed": {"tool": 2.0}}}, "workloads": {}}
    new = _fw(tool_tokens=500, tool_calls=2.0)
    new["metrics"].update({"m15_token_overhead_tokens": {"value": 114}, "m16_api_calls_per_task": {"value": 1.0}})
    text, flagged = report.compare({"meta": {}, "frameworks": {"a": old}}, {"meta": {}, "frameworks": {"a": new}},
                                   threshold=10.0)
    assert flagged
    assert "| Framework token overhead, tool task | 400 | 500 |" in text


def test_estimated_tool_tokens_are_marked():
    report = _load("report")
    fw = {"metrics": {"x_token_overhead_tool_tokens": {"value": 500, "method": "estimate: characters / 4"}}}
    assert report._cell(fw, "x_token_overhead_tool_tokens", "tokens/task").endswith("(est.)")
    fw["metrics"]["x_token_overhead_tool_tokens"]["method"] = "tiktoken o200k_base"
    assert not report._cell(fw, "x_token_overhead_tool_tokens", "tokens/task").endswith("(est.)")
