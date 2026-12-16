"""Offline checks for an unavailable npm benchmark target."""

import importlib.util
from pathlib import Path
import subprocess

import pytest


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("registry unavailable"), subprocess.TimeoutExpired(["npm", "install"], 1)],
)
def test_npm_install_failure_is_recorded_for_that_target(tmp_path, monkeypatch, failure):
    path = Path(__file__).resolve().parents[2] / "benchmarks" / "suite" / "extras.py"
    spec = importlib.util.spec_from_file_location("benchmark_extras", path)
    extras = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extras)
    monkeypatch.setattr(extras.shutil, "which", lambda name: name)

    def npm(command, **kwargs):
        if command[1] == "install":
            raise failure

    monkeypatch.setattr(extras, "_run", npm)
    result, modules = extras.npm_footprint(
        {"id": "npm", "label": "NPM target", "package": "praisonai"},
        tmp_path, {}, None, lambda _: None, tmp_path,
    )

    assert modules is None
    assert result["id"] == "npm"
    assert result["errors"] == [{"where": "npm install", "error": str(failure)}]
