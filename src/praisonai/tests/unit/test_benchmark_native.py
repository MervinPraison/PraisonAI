"""Offline checks for the PRAISONAI_NATIVE benchmark target (C): env isolation and engagement."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

SUITE = Path(__file__).resolve().parents[2] / "benchmarks" / "suite"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"benchmark_native_{name.replace('/', '_')}",
                                                  SUITE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    before = set(sys.modules)
    sys.path.insert(0, str(SUITE))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(SUITE))
        for extra in set(sys.modules) - before:  # suite modules imported by bare name stay private
            if (getattr(sys.modules[extra], "__file__", None) or "").startswith(str(SUITE)):
                del sys.modules[extra]
    return mod


def test_native_flag_from_the_shell_never_reaches_a_target(monkeypatch):
    bench = _load("bench")
    monkeypatch.setenv("PRAISONAI_NATIVE", "1")
    assert "PRAISONAI_NATIVE" not in bench.env_with()
    assert bench.env_with({"PRAISONAI_NATIVE": "1"})["PRAISONAI_NATIVE"] == "1"  # a target's own env wins


def test_c_is_opt_in_and_turns_the_fast_path_off():
    spec = json.loads((SUITE / "frameworks.json").read_text())
    c = next(f for f in spec["frameworks"] if f["id"] == "praisonaiagents-C")
    assert c["env"] == {"PRAISONAI_NATIVE": "0"} and c.get("opt_in") is True
    bench = _load("bench")
    assert "praisonaiagents-C" in bench.PROFILES["native"]["frameworks"]
    assert bench.PROFILES["native"]["aa"] == "praisonaiagents-C"  # compare reads the baseline's repeat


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


def test_adapter_reports_engagement_unless_turned_off(monkeypatch):
    ad = _load("adapters/ad_praisonai")
    monkeypatch.setenv("PRAISONAI_NATIVE", "0")
    assert ad.info() == {}
    monkeypatch.delenv("PRAISONAI_NATIVE")
    monkeypatch.setitem(sys.modules, "openai", object())
    assert ad.info() == {"native_active": False}
    monkeypatch.delitem(sys.modules, "openai")
    assert ad.info() == {"native_active": True}


def test_a_failing_probe_does_not_fail_the_run(tmp_path):
    adapter = tmp_path / "ad_fake.py"
    adapter.write_text("BASE_URL = None\ndef do_import():\n    pass\n"
                       "def info():\n    raise RuntimeError('probe broke')\n")
    out = tmp_path / "out.json"
    subprocess.run([sys.executable, str(SUITE / "worker.py"), "--adapter", str(adapter), "--workload", "import",
                    "--base-url", "http://127.0.0.1:9/v1", "--out", str(out)], check=True, timeout=120,
                   cwd=tmp_path)
    result = json.loads(out.read_text())
    assert result["status"] == "ok" and "probe broke" in result["info_error"]


def test_a_target_that_asked_for_the_flag_must_confirm_it():
    """If the flag never reaches the worker (no native_active), or the probe fails, C is flagged."""
    report = _load("report")
    ok = {"status": "ok"}
    b = {"metrics": {}, "workloads": {"single": [ok]}}
    c = {"metrics": {}, "target_env": {"PRAISONAI_NATIVE": "1"},
         "workloads": {"single": [dict(ok), dict(ok, info_error="x"), dict(ok, native_active=True)]}}
    rows = [r for r in report.health(b, c) if "Native fast path" in r[1]]
    assert rows and rows[0][2] == "n/a" and rows[0][3] == "2 run(s)"


def test_a_target_with_the_flag_off_is_not_asked_to_confirm():
    report = _load("report")
    ok = {"status": "ok"}
    b = {"metrics": {}, "workloads": {"single": [ok]}}
    c = {"metrics": {}, "target_env": {"PRAISONAI_NATIVE": "0"}, "workloads": {"single": [dict(ok)]}}
    assert not any("Native fast path" in r[1] for r in report.health(b, c))


def _workflow():
    text = (SUITE.parents[3] / ".github/workflows/benchmark-suite.yml").read_text(encoding="utf-8")
    return yaml.load(text, yaml.BaseLoader)  # BaseLoader: the key ``on`` stays a text


def test_the_workflow_offers_every_profile():
    options = _workflow()["on"]["workflow_dispatch"]["inputs"]["profile"]["options"]
    assert sorted(options) == sorted(_load("bench").PROFILES)


def test_the_workflow_writes_reports_as_utf_8():
    assert _workflow()["jobs"]["benchmark"]["env"]["PYTHONUTF8"] == "1"


@pytest.mark.skipif(os.name == "nt", reason="needs bash")
@pytest.mark.parametrize("measured, pairs", [
    (["praisonaiagents-A", "praisonaiagents-B"], [("praisonaiagents-A", "praisonaiagents-B")]),
    (["praisonaiagents-B", "praisonaiagents-C", "openai-direct"], [("praisonaiagents-C", "praisonaiagents-B")]),
    (["praisonaiagents-B", "praisonaiagents-C", "praisonai-B", "praisonai-C"],
     [("praisonaiagents-C", "praisonaiagents-B"), ("praisonai-C", "praisonai-B")]),
    (["openai-direct"], []),
])
def test_the_workflow_compares_each_measured_pair(tmp_path, measured, pairs):
    step = next(step for step in _workflow()["jobs"]["benchmark"]["steps"]
                if step.get("name") == "Compare the pairs that were measured")
    (tmp_path / "bench-results").mkdir()
    (tmp_path / "bench-results/results.json").write_text(json.dumps({"frameworks": dict.fromkeys(measured, {})}))
    fake = tmp_path / "src/praisonai/benchmarks/suite/bench.py"
    fake.parent.mkdir(parents=True)
    fake.write_text("import sys\na = sys.argv\nopen(a[a.index('--out') + 1], 'w').write(' '.join(a[1:]) + '\\n')\n")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/python").symlink_to(sys.executable)
    env = {**os.environ, "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
           "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}"}
    subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], cwd=tmp_path, env=env, check=True)
    summary = tmp_path / "summary.md"
    text = summary.read_text() if summary.exists() else ""
    assert [line for line in text.splitlines() if line.startswith("## ")] == [f"## {a} to {b}" for a, b in pairs]
    for before, after in pairs:
        assert f"--baseline-id {before} --candidate-id {after}" in text
