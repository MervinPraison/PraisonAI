"""Legacy commands reach handlers that live in the wrapper package."""

import ast
import os
import subprocess
import sys
from pathlib import Path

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


def test_relative_feature_imports_exist():
    """Handlers that stayed in the wrapper must be imported through the bridge."""
    import praisonai_code.cli as cli

    root = Path(cli.__file__).parent
    missing = []
    for path in (root / "legacy" / "praison_ai.py", root / "schedule_cli.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level and (node.module or "").startswith("features."):
                target = root.joinpath(*node.module.split("."))
                if not (target.is_dir() or target.with_suffix(".py").is_file()):
                    missing.append(f"{path.name}:{node.lineno} {node.module}")

    assert missing == []


def test_schedule_entry_point_imports():
    pytest.importorskip("praisonai")
    from praisonai_code.cli import schedule_cli

    with pytest.raises(SystemExit) as exit_info:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sys, "argv", ["schedule", "--help"])
            schedule_cli.main()
    assert exit_info.value.code == 0
