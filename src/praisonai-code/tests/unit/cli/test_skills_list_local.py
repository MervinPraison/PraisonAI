"""The standalone skills list entry point only needs the local skill stack."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from praisonai_code.cli.configuration.paths import PROJECT_DATA_DIRNAME


@pytest.mark.parametrize("flags", [[], ["--verbose"]])
def test_skills_list_without_legacy_or_science_imports(tmp_path, flags):
    skill = tmp_path / PROJECT_DATA_DIRNAME / "skills" / "probe-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: probe-skill\ndescription: a probe skill\n---\nBody.\n",
        encoding="utf-8",
    )
    script = """
import runpy
import sys

class RejectOptionalImports:
    def find_spec(self, fullname, path=None, target=None):
        if (
            fullname in {"praisonai", "praisonai_code.cli.legacy.praison_ai"}
            or fullname.split(".")[0] in {"nltk", "numpy", "scipy"}
        ):
            raise AssertionError(f"skills list attempted to import {fullname}")

sys.meta_path.insert(0, RejectOptionalImports())
runpy.run_module("praisonai_code", run_name="__main__", alter_sys=True)
"""
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT")
        if key in os.environ
    }
    env.update(
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        PRAISONAI_HOME=str(tmp_path / "home"),
        PYTHONPATH=os.pathsep.join(str(Path(p).resolve()) for p in sys.path if p),
    )
    result = subprocess.run(
        [sys.executable, "-c", script, "skills", "list", *flags],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "probe-skill: a probe skill" in result.stdout
