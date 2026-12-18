"""Offline checks for the PRAISONAI_NATIVE benchmark target (C): env isolation and engagement."""

import importlib.util
import json
import sys
from pathlib import Path

SUITE = Path(__file__).resolve().parents[2] / "benchmarks" / "suite"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"benchmark_native_{name}", SUITE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(SUITE))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(SUITE))
    return mod


def test_native_flag_from_the_shell_never_reaches_a_target(monkeypatch):
    bench = _load("bench")
    monkeypatch.setenv("PRAISONAI_NATIVE", "1")
    assert "PRAISONAI_NATIVE" not in bench.env_with()
    assert bench.env_with({"PRAISONAI_NATIVE": "1"})["PRAISONAI_NATIVE"] == "1"  # a target's own env wins


def test_c_is_opt_in_and_carries_the_flag():
    spec = json.loads((SUITE / "frameworks.json").read_text())
    c = next(f for f in spec["frameworks"] if f["id"] == "praisonaiagents-C")
    assert c["env"] == {"PRAISONAI_NATIVE": "1"} and c.get("opt_in") is True
    bench = _load("bench")
    assert "praisonaiagents-C" in bench.PROFILES["native"]["frameworks"]
    assert bench.PROFILES["native"]["aa"] == "praisonaiagents-B"


def test_python_target_passes_its_env_to_workers(tmp_path):
    bench = _load("bench")
    spec = {"id": "x", "label": "x", "install": [], "adapter": "ad_praisonai.py", "env": {"PRAISONAI_NATIVE": "1"}}
    t = bench.PythonTarget(spec, tc=None, work=tmp_path, cfg={}, live=None)
    assert t.env == {"PRAISONAI_NATIVE": "1"}


def test_a_run_that_skipped_the_native_path_is_flagged():
    report = _load("report")
    ok = {"status": "ok"}
    b = {"metrics": {}, "workloads": {"single": [ok]}}
    c = {"metrics": {}, "workloads": {"single": [dict(ok, native_active=True), dict(ok, native_active=False)]}}
    rows = report.health(b, c)
    assert any("Native fast path not used" in r[1] and r[3] == "1 run(s)" for r in rows)
    c_ok = {"metrics": {}, "workloads": {"single": [dict(ok, native_active=True)]}}
    assert not any("Native" in r[1] for r in report.health(b, c_ok))


def test_adapter_reports_engagement_only_when_asked(monkeypatch):
    ad = _load("adapters/ad_praisonai")
    monkeypatch.delenv("PRAISONAI_NATIVE", raising=False)
    assert ad.info() == {}
    monkeypatch.setenv("PRAISONAI_NATIVE", "1")
    assert ad.info() == {"native_active": "openai" not in sys.modules}
