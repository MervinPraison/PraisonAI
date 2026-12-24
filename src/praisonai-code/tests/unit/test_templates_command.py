"""``praisonai templates list`` reaches the wrapper's template handler."""

import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("package", ["praisonai_code", "praisonai"])
def test_templates_list_shows_project_template(tmp_path, package):
    """Run in a child process: the legacy parser ignores argv under pytest."""
    pytest.importorskip("praisonai")
    template = tmp_path / ".praison" / "templates" / "demo-template"
    template.mkdir(parents=True)
    (template / "TEMPLATE.yaml").write_text(
        "name: demo-template\nversion: 1.2.0\ndescription: A demo\n", encoding="utf-8"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    env["HOME"] = env["PRAISONAI_HOME"] = str(tmp_path / "home")
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)

    result = subprocess.run(
        [sys.executable, "-m", package, "templates", "list"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "demo-template" in result.stdout
