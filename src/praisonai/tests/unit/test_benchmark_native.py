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


def _target(bench, tmp_path, env=None):
    spec = {"id": "x", "label": "x", "install": [], "adapter": "ad_praisonai.py", "env": env or {}}
    t = bench.PythonTarget(spec, tc=None, work=tmp_path, cfg={"pyperf": "--fast"}, live=None)
    t.cwd = tmp_path
    t.mock = type("Mock", (), {"port": 1, "base_url": "http://127.0.0.1:1/v1"})()
    return t


def test_python_target_passes_its_env_to_every_subprocess(tmp_path, monkeypatch):
    bench = _load("bench")
    seen = []
    monkeypatch.setattr(bench, "run_worker", lambda cmd, env, **kw: seen.append(("worker", env)) or {})
    monkeypatch.setattr(bench, "run", lambda cmd, env=None, **kw: seen.append(("run", env)) or (_ for _ in ()).throw(OSError("stop")))
    t = _target(bench, tmp_path, {"PRAISONAI_NATIVE": "1"})
    t.worker("single", {})
    t.pyperf_command("python", "import", ["-c", "pass"])  # run() raises after recording: the error is kept
    assert [w for w, _ in seen] == ["worker", "run"]
    assert all(env["PRAISONAI_NATIVE"] == "1" for _, env in seen)
    plain = _target(bench, tmp_path / "b")
    seen.clear()
    plain.worker("single", {})
    assert "PRAISONAI_NATIVE" not in seen[0][1]


def test_node_target_keeps_its_env_method_and_pyperf_works(tmp_path, monkeypatch):
    """The per-target mapping must not shadow NodeTarget.env(), which its pyperf and workers use."""
    bench = _load("bench")
    seen = []
    monkeypatch.setattr(bench, "run", lambda cmd, env=None, **kw: seen.append(env) or (_ for _ in ()).throw(OSError("stop")))
    node = bench.NodeTarget({"id": "n", "label": "n", "adapter": "a.cjs"}, tmp_path, {"pyperf": "--fast"}, tmp_path)
    assert callable(node.env) and node.target_env == {}
    node.pyperf_command("node", "import", ["-e", "0"])
    assert len(seen) == 1 and isinstance(seen[0], dict)  # reached run(): no TypeError building the env
    assert not any("TypeError" in str(e) for e in node.result["errors"])


def test_a_run_that_skipped_the_native_path_is_flagged():
    report = _load("report")
    ok = {"status": "ok"}
    b = {"metrics": {}, "workloads": {"single": [ok]}}
    c = {"metrics": {}, "workloads": {"single": [dict(ok, native_active=True), dict(ok, native_active=False)]}}
    rows = report.health(b, c)
    assert any("Native fast path not used" in r[1] and r[3] == "1 run(s)" for r in rows)
    c_ok = {"metrics": {}, "workloads": {"single": [dict(ok, native_active=True)]}}
    assert not any("Native" in r[1] for r in report.health(b, c_ok))
    rows = report.health(c, c_ok)  # C as the baseline is checked too
    assert any("Native fast path not used" in r[1] and r[2] == "1 run(s)" and r[3] == "n/a" for r in rows)


def test_adapter_reports_engagement_only_when_asked(monkeypatch):
    ad = _load("adapters/ad_praisonai")
    monkeypatch.delenv("PRAISONAI_NATIVE", raising=False)
    assert ad.info() == {}
    monkeypatch.setenv("PRAISONAI_NATIVE", "1")
    monkeypatch.setitem(sys.modules, "openai", object())
    assert ad.info() == {"native_active": False}
    monkeypatch.delitem(sys.modules, "openai")
    assert ad.info() == {"native_active": True}


def test_a_failing_probe_does_not_fail_the_run():
    src = (SUITE / "worker.py").read_text()
    status = src.index('result["status"] = "ok"')
    assert status < src.index("ad.info()") and "info_error" in src
