"""Offline coverage for the benchmark CLI's scratch directory ownership."""

import importlib.util
from pathlib import Path
import sys

import pytest


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("abort", [False, True])
def test_benchmark_owns_only_its_scratch_child(tmp_path, monkeypatch, keep, abort):
    suite = Path(__file__).resolve().parents[2] / "benchmarks" / "suite" / "bench.py"
    spec = importlib.util.spec_from_file_location("benchmark_cli", suite)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)

    root = tmp_path / "work"
    root.mkdir()
    marker = root / "existing.txt"
    marker.write_text("keep")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    command = ["bench.py", "run", "--profile", "quick", "--work", "work", "--out", "work/results"]
    if keep:
        command.append("--keep")
    monkeypatch.setattr(sys, "argv", command)
    captured_work = []

    def check_work(work):
        assert work.is_absolute()
        assert work.parent == root
        assert work.is_dir()
        (work / "run.txt").write_text("owned by this run")
        captured_work.append(work)

    def run_benchmarks(args, work):
        check_work(work)
        if abort:
            raise RuntimeError("benchmark failed")
        result = Path(args.out) / "results.json"
        result.parent.mkdir()
        result.write_text("{}")
        return result

    def unexpected_toolchain(*args, **kwargs):
        pytest.fail("The scratch directory check must not provision benchmark tools")

    monkeypatch.setattr(benchmark, "Toolchain", unexpected_toolchain)
    monkeypatch.setattr(benchmark, "_run_benchmarks", run_benchmarks, raising=False)
    if abort:
        with pytest.raises(RuntimeError, match="benchmark failed"):
            benchmark.main()
    else:
        assert benchmark.main() == 0
        assert (root / "results" / "results.json").read_text() == "{}"

    assert marker.read_text() == "keep"
    assert len(captured_work) == 1
    assert captured_work[0].exists() is keep
