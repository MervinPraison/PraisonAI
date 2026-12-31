"""The import gate of the small packages passes today and reports a planted import."""

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
GATE = "scripts/check_c10_c14_imports.sh"
PACKAGES = ("train", "browser", "mcp", "sandbox", "deploy")
HOT_PATHS = (
    *(f"src/praisonai-code/praisonai_code/cli/{name}.py"
      for name in ("main", "app", "commands/run", "commands/chat", "commands/code")),
    *(f"src/praisonai-agents/praisonaiagents/sandbox/{name}.py"
      for name in ("manager", "protocols", "config")),
)


def _gate(root, package):
    return subprocess.run(["bash", str(root / GATE), package], capture_output=True, text=True, timeout=60)


@pytest.fixture
def tree(tmp_path):
    """The gate with an empty copy of every file it reads."""
    packages = [f"src/praisonai-{name}/praisonai_{name}/{file}.py"
                for name in PACKAGES for file in ("__init__", "_wrapper_bridge", "module")]
    for file in (*packages, *HOT_PATHS):
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).touch()
    (tmp_path / "scripts").mkdir()
    shutil.copy(REPO_ROOT / GATE, tmp_path / GATE)
    return tmp_path


@pytest.mark.parametrize("package", PACKAGES)
def test_gate_passes(package):
    result = _gate(REPO_ROOT, package)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("package", PACKAGES)
@pytest.mark.parametrize("line", [
    "from praisonai import x", "    from praisonai.foo import x", "import praisonai.foo",
    "    import praisonai  # noqa: F401", "import praisonai as p",
    "from praisonai_code.cli import x", "import praisonai_code",
])
def test_gate_reports_a_forbidden_import(tree, package, line):
    module = tree / f"src/praisonai-{package}/praisonai_{package}/module.py"
    module.write_text(line + "\n")
    result = _gate(tree, package)
    assert result.returncode == 1
    assert f"module.py:1:{line}" in result.stdout


@pytest.mark.parametrize("package", PACKAGES)
def test_gate_allows_the_bridge_lazy_code_and_core_imports(tree, package):
    folder = tree / f"src/praisonai-{package}/praisonai_{package}"
    (folder / "_wrapper_bridge.py").write_text("    import praisonai\n")
    (folder / "module.py").write_text(
        f"import praisonaiagents\nfrom praisonai_{package} import x\n    from praisonai_code import y\n")
    result = _gate(tree, package)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("package", PACKAGES)
@pytest.mark.parametrize("path", HOT_PATHS)
def test_gate_reports_an_import_in_a_hot_path(tree, package, path):
    (tree / path).write_text(f"from praisonai_{package}.foo import x\n")
    result = _gate(tree, package)
    assert result.returncode == 1
    assert path in result.stdout


def test_gate_fails_when_a_file_it_checks_is_gone(tree):
    (tree / HOT_PATHS[0]).unlink()
    assert _gate(tree, "train").returncode == 1
