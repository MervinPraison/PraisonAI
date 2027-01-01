"""Unit tests for `_release_lib.py` CLI subcommands and `pypi-release.yml` wiring."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
RELEASE_LIB = REPO_ROOT / "src/praisonai/scripts/_release_lib.py"
WORKFLOW_PATH = REPO_ROOT / ".github/workflows/pypi-release.yml"
SMALL_KEYS = ("code", "bot", "train", "browser", "mcp", "sandbox", "deploy")
ALL_KEYS = ("agents", *SMALL_KEYS, "wrapper")


@pytest.fixture
def release_lib():
    spec = importlib.util.spec_from_file_location("_release_lib_cli_test", RELEASE_LIB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fake_repo(root: Path, *, core: str = "1.9.9", minimum: str = "1.9.0", wrapper: str = "4.0.0") -> Path:
    files = {
        "src/praisonai-agents/pyproject.toml": f'[project]\nname = "praisonaiagents"\nversion = "{core}"\n',
        "src/praisonai/praisonai/version.py": f'__version__ = "{wrapper}"\n',
    }
    for key in SMALL_KEYS:
        pkg = f"src/praisonai-{key}"
        files[f"{pkg}/pyproject.toml"] = (
            f'[project]\nname = "praisonai-{key}"\nversion = "0.2.3"\n'
            f'dependencies = ["praisonaiagents>={minimum}"]\n'
        )
        ver_rel = "__init__.py" if key == "code" else "_version.py"
        files[f"{pkg}/praisonai_{key}/{ver_rel}"] = '__version__ = "0.2.3"\n'
        files[f"{pkg}/README.md"] = f"Requires `praisonaiagents>={minimum}`.\n"
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


def _parse_github_output(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Workflow YAML validation & wiring
# ---------------------------------------------------------------------------


def test_pypi_release_workflow_parses_and_uses_shared_release_lib():
    workflow = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    steps = {step["name"]: step for step in workflow["jobs"]["release"]["steps"]}

    # No inline python heredocs remain in the workflow.
    for name, step in steps.items():
        run_script = step.get("run", "")
        assert "<<'PY'" not in run_script, f"Inline python heredoc still present in {name!r}"

    expected_calls = {
        "Compute release versions": "python3 src/praisonai/scripts/_release_lib.py compute-versions",
        "Detect existing PyPI versions": "python3 src/praisonai/scripts/_release_lib.py detect-published",
        "Publish praisonaiagents": 'python3 "$GITHUB_WORKSPACE/src/praisonai/scripts/_release_lib.py" bump-agents "$NEW_VERSION"',
        "Raise the praisonaiagents minimum of the small packages": "python3 src/praisonai/scripts/_release_lib.py raise-core-min",
        "Publish praisonai-code": 'python3 "$GITHUB_WORKSPACE/src/praisonai/scripts/_release_lib.py" bump-small-package code "$NEW_VERSION"',
        "Publish praisonai-bot": 'python3 "$GITHUB_WORKSPACE/src/praisonai/scripts/_release_lib.py" bump-small-package bot "$NEW_VERSION"',
        "Publish praisonai-train": 'python3 "$GITHUB_WORKSPACE/src/praisonai/scripts/_release_lib.py" bump-small-package train "$NEW_VERSION"',
        "Publish praisonai-browser": 'python3 "$GITHUB_WORKSPACE/src/praisonai/scripts/_release_lib.py" bump-small-package browser "$NEW_VERSION"',
        "Publish praisonai-mcp": 'python3 "$GITHUB_WORKSPACE/src/praisonai/scripts/_release_lib.py" bump-small-package mcp "$NEW_VERSION"',
        "Publish praisonai-sandbox": 'python3 "$GITHUB_WORKSPACE/src/praisonai/scripts/_release_lib.py" bump-small-package sandbox "$NEW_VERSION"',
        "Publish praisonai-deploy": 'python3 "$GITHUB_WORKSPACE/src/praisonai/scripts/_release_lib.py" bump-small-package deploy "$NEW_VERSION"',
    }
    for step_name, expected in expected_calls.items():
        run_script = steps[step_name]["run"]
        assert expected in run_script, f"{step_name!r} missing expected call {expected!r}"
        # Every refactored step passes dynamic values through env:, never raw ${{ }} in run:.
        assert "${{" not in run_script, f"{step_name!r} has unquoted expression in run:"


# ---------------------------------------------------------------------------
# compute-versions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bump", "expected_agents", "expected_code", "expected_wrapper"),
    [
        ("patch", "1.9.10", "0.2.4", "4.0.1"),
        ("minor", "1.10.0", "0.3.0", "4.1.0"),
        ("major", "2.0.0", "1.0.0", "5.0.0"),
    ],
)
def test_compute_versions_cli_bumps_and_writes_github_output(
    tmp_path, bump, expected_agents, expected_code, expected_wrapper
):
    repo = _make_fake_repo(tmp_path / "repo")
    gh_out = tmp_path / "github_output.txt"
    env = {"PATH": os.environ.get("PATH", ""), "BUMP": bump, "GITHUB_OUTPUT": str(gh_out)}

    proc = subprocess.run(
        [sys.executable, str(RELEASE_LIB), "compute-versions", "--root", str(repo)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    outputs = _parse_github_output(gh_out)
    assert len(outputs) == 18
    assert outputs["agents_version"] == expected_agents
    assert outputs["code_version"] == expected_code
    assert outputs["wrapper_version"] == expected_wrapper
    assert outputs["current_agents"] == "1.9.9"
    assert outputs["current_code"] == "0.2.3"
    assert outputs["current_wrapper"] == "4.0.0"
    assert f"Agents:  1.9.9 -> {expected_agents}" in proc.stdout
    assert f"MCP:     0.2.3 -> {expected_code}" in proc.stdout
    assert f"Wrapper: 4.0.0 -> {expected_wrapper}" in proc.stdout


def test_compute_versions_respects_skips_and_overrides(tmp_path):
    repo = _make_fake_repo(tmp_path / "repo")
    gh_out = tmp_path / "github_output.txt"
    env = {
        "PATH": os.environ.get("PATH", ""),
        "BUMP": "patch",
        "GITHUB_OUTPUT": str(gh_out),
        "SKIP_AGENTS": "true",
        "SKIP_TRAIN": "true",
        "SKIP_BOT": "true",
        "BOT_OVERRIDE": " 0.9.0 ",  # override beats skip
        "WRAPPER_OVERRIDE": "4.5.0",
    }

    subprocess.run(
        [sys.executable, str(RELEASE_LIB), "compute-versions", "--root", str(repo)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    outputs = _parse_github_output(gh_out)
    assert outputs["agents_version"] == "1.9.9"
    assert outputs["train_version"] == "0.2.3"
    assert outputs["bot_version"] == "0.9.0"
    assert outputs["code_version"] == "0.2.4"
    assert outputs["wrapper_version"] == "4.5.0"


def test_compute_versions_wrapper_always_bumps_without_override(tmp_path):
    repo = _make_fake_repo(tmp_path / "repo")
    gh_out = tmp_path / "github_output.txt"
    env = {
        "PATH": os.environ.get("PATH", ""),
        "BUMP": "patch",
        "GITHUB_OUTPUT": str(gh_out),
        "SKIP_WRAPPER": "true",
    }

    subprocess.run(
        [sys.executable, str(RELEASE_LIB), "compute-versions", "--root", str(repo)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    outputs = _parse_github_output(gh_out)
    assert outputs["wrapper_version"] == "4.0.1"


def test_compute_versions_rejects_invalid_override_and_current_version(tmp_path):
    repo = _make_fake_repo(tmp_path / "repo")
    env = {
        "PATH": os.environ.get("PATH", ""),
        "BUMP": "patch",
        "MCP_OVERRIDE": "v1.2.3",
    }
    proc = subprocess.run(
        [sys.executable, str(RELEASE_LIB), "compute-versions", "--root", str(repo)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "Invalid mcp_version override" in proc.stderr

    # Invalid current version in pyproject.toml
    (repo / "src/praisonai-bot/pyproject.toml").write_text('version = "0.2.3a1"\n', encoding="utf-8")
    proc2 = subprocess.run(
        [sys.executable, str(RELEASE_LIB), "compute-versions", "--root", str(repo)],
        env={"PATH": os.environ.get("PATH", ""), "BUMP": "patch"},
        capture_output=True,
        text=True,
    )
    assert proc2.returncode == 1
    assert "Invalid current bot version" in proc2.stderr


# ---------------------------------------------------------------------------
# detect-published
# ---------------------------------------------------------------------------


def test_detect_published_checks_only_non_skipped_and_writes_outputs(
    release_lib, tmp_path, monkeypatch, capsys
):
    gh_out = tmp_path / "github_output.txt"
    for key in ALL_KEYS:
        monkeypatch.setenv(f"{key.upper()}_VERSION", "1.0.0")
        monkeypatch.setenv(f"INPUT_SKIP_{key.upper()}", "true" if key == "train" else "false")
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))

    queried: list[tuple[str, str]] = []

    def fake_has_version(package: str, version: str) -> bool:
        queried.append((package, version))
        return package in {"praisonaiagents", "praisonai-code"}

    monkeypatch.setattr(release_lib, "pypi_has_version", fake_has_version)

    rc = release_lib.main(["detect-published", "--retry-delay", "0"])
    assert rc == 0
    assert ("praisonai-train", "1.0.0") not in queried
    assert len(queried) == 8

    outputs = _parse_github_output(gh_out)
    assert outputs["skip_agents"] == "true"
    assert outputs["skip_code"] == "true"
    assert outputs["skip_train"] == "true"
    assert outputs["skip_bot"] == "false"
    assert outputs["skip_wrapper"] == "false"
    assert "All target versions already on PyPI" not in capsys.readouterr().out


def test_detect_published_all_already_on_pypi_prints_notice(
    release_lib, tmp_path, monkeypatch, capsys
):
    gh_out = tmp_path / "github_output.txt"
    for key in ALL_KEYS:
        monkeypatch.setenv(f"{key.upper()}_VERSION", "1.0.0")
        monkeypatch.setenv(f"INPUT_SKIP_{key.upper()}", "false")
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    monkeypatch.setattr(release_lib, "pypi_has_version", lambda _pkg, _ver: True)

    rc = release_lib.main(["detect-published", "--retry-delay", "0"])
    assert rc == 0
    assert "All target versions already on PyPI — nothing to publish." in capsys.readouterr().out
    assert all(v == "true" for v in _parse_github_output(gh_out).values())


def test_detect_published_retries_transient_error_then_succeeds(release_lib, tmp_path, monkeypatch):
    gh_out = tmp_path / "github_output.txt"
    for key in ALL_KEYS:
        monkeypatch.setenv(f"{key.upper()}_VERSION", "1.0.0")
        monkeypatch.setenv(f"INPUT_SKIP_{key.upper()}", "false" if key == "agents" else "true")
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))

    attempts = {"count": 0}

    def flaky(_pkg: str, _ver: str) -> bool:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise urllib.error.HTTPError("https://pypi.org", 503, "Service Unavailable", {}, None)
        return False

    monkeypatch.setattr(release_lib, "pypi_has_version", flaky)

    rc = release_lib.main(["detect-published", "--retries", "3", "--retry-delay", "0"])
    assert rc == 0
    assert attempts["count"] == 2
    assert _parse_github_output(gh_out)["skip_agents"] == "false"


def test_detect_published_exits_2_on_persistent_pypi_error_without_partial_output(
    release_lib, tmp_path, monkeypatch, capsys
):
    gh_out = tmp_path / "github_output.txt"
    for key in ALL_KEYS:
        monkeypatch.setenv(f"{key.upper()}_VERSION", "1.0.0")
        monkeypatch.setenv(f"INPUT_SKIP_{key.upper()}", "false" if key == "agents" else "true")
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))

    def always_503(_pkg: str, _ver: str) -> bool:
        raise urllib.error.HTTPError("https://pypi.org", 503, "Service Unavailable", {}, None)

    monkeypatch.setattr(release_lib, "pypi_has_version", always_503)

    rc = release_lib.main(["detect-published", "--retries", "3", "--retry-delay", "0"])
    assert rc == 2
    captured = capsys.readouterr()
    assert "Cannot determine PyPI state for praisonaiagents==1.0.0" in captured.err
    assert not gh_out.exists()


# ---------------------------------------------------------------------------
# bump-agents, raise-core-min, bump-small-package
# ---------------------------------------------------------------------------


def test_bump_agents_cli_updates_and_is_idempotent(tmp_path):
    repo = _make_fake_repo(tmp_path / "repo")
    for _ in range(2):
        subprocess.run(
            [sys.executable, str(RELEASE_LIB), "bump-agents", "1.9.10", "--root", str(repo)],
            check=True,
        )
    assert 'version = "1.9.10"' in (repo / "src/praisonai-agents/pyproject.toml").read_text(encoding="utf-8")

    bad = subprocess.run(
        [sys.executable, str(RELEASE_LIB), "bump-agents", "not-semver", "--root", str(repo)],
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 1


@pytest.mark.parametrize("key", SMALL_KEYS)
def test_bump_small_package_cli_updates_pyproject_and_version_file(tmp_path, key):
    repo = _make_fake_repo(tmp_path / "repo")
    for _ in range(2):
        subprocess.run(
            [sys.executable, str(RELEASE_LIB), "bump-small-package", key, "0.2.4", "--root", str(repo)],
            check=True,
        )
    pkg_dir = repo / f"src/praisonai-{key}"
    ver_rel = "__init__.py" if key == "code" else "_version.py"
    assert 'version = "0.2.4"' in (pkg_dir / "pyproject.toml").read_text(encoding="utf-8")
    assert '__version__ = "0.2.4"' in (pkg_dir / f"praisonai_{key}/{ver_rel}").read_text(encoding="utf-8")


def test_raise_core_min_cli_errors_on_bad_inputs(tmp_path):
    repo = _make_fake_repo(tmp_path / "repo")
    bad_json = subprocess.run(
        [sys.executable, str(RELEASE_LIB), "raise-core-min", "--root", str(repo)],
        env={"PATH": os.environ.get("PATH", ""), "AGENTS_VERSION": "1.10.0", "FLAGS": "{not-json"},
        capture_output=True,
        text=True,
    )
    assert bad_json.returncode == 1
    assert "Invalid FLAGS JSON" in bad_json.stderr

    bad_ver = subprocess.run(
        [sys.executable, str(RELEASE_LIB), "raise-core-min", "--root", str(repo)],
        env={"PATH": os.environ.get("PATH", ""), "AGENTS_VERSION": "bad", "FLAGS": "{}"},
        capture_output=True,
        text=True,
    )
    assert bad_ver.returncode == 1
