"""publish_all.py: what a release changes, commits and says, with a local git remote and no PyPI."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
SMALL = ("code", "bot", "train", "browser", "mcp", "sandbox", "deploy")


def _git(folder, *args):
    return subprocess.run(["git", *args], cwd=folder, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "src/praisonai/scripts"))
    for name in ("_release_lib", "bump_and_release", "publish_all"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import _release_lib as lib
    import publish_all
    yield lib, publish_all
    for name in ("_release_lib", "bump_and_release", "publish_all"):
        sys.modules.pop(name, None)


def _packages(root, core="1.9.9", minimum="1.9.0"):
    """The release files of the core and the small packages, all in version 0.0.1 but the core."""
    files = {
        "src/praisonai-agents/pyproject.toml": f'version = "{core}"\n',
        "src/praisonai-agents/uv.lock": "old\n",
        "src/praisonai/praisonai/version.py": '__version__ = "4.0.0"\n',
    }
    for key in SMALL:
        package = f"src/praisonai-{key}"
        files[f"{package}/pyproject.toml"] = (
            f'version = "0.0.1"\ndependencies = ["praisonaiagents>={minimum}"]\n')
        version_file = "__init__.py" if key == "code" else "_version.py"
        files[f"{package}/praisonai_{key}/{version_file}"] = '__version__ = "0.0.1"\n'
        files[f"{package}/README.md"] = f"Requires `praisonaiagents>={minimum}`. With rooms\n"
        files[f"{package}/uv.lock"] = "old\n"
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


@pytest.fixture
def release(scripts, tmp_path, monkeypatch, capsys):
    """``run(*args)`` runs publish_all.py in a clone; ``run.published`` is the fake PyPI."""
    lib, publish_all = scripts
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("UV_PUBLISH_TOKEN", "test")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.com")
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", "origin.git")
    _git(tmp_path, "clone", "-q", "origin.git", "work")
    root = tmp_path / "work"
    _git(root, "checkout", "-q", "-B", "main")
    _packages(root)
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "start")
    _git(root, "push", "-q", "-u", "origin", "main")
    published = set()

    def publish_package(folder):
        key = "agents" if folder.name == "praisonai-agents" else folder.name.removeprefix("praisonai-")
        (folder / "uv.lock").write_text("new\n")
        published.add((lib.PYPI_NAMES[key], lib.read_pyproject_version(folder / "pyproject.toml")))

    monkeypatch.setattr(lib, "project_root", lambda: root)
    monkeypatch.setattr(lib, "publish_package", publish_package)
    monkeypatch.setattr(lib, "pypi_has_version", lambda package, version: (package, version) in published)
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(publish_all, "_wait", lambda *_args: None)
    monkeypatch.setattr(publish_all.bump, "check_git_status", lambda: bool(_git(root, "status", "--porcelain")))

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["scripts/publish_all.py", *args])
        try:
            publish_all.main()
            code = 0
        except SystemExit as end:
            code = end.code
        return code, capsys.readouterr().out

    run.root, run.origin, run.published = root, tmp_path / "origin.git", published
    return run


def test_every_small_package_asks_for_the_new_core_and_all_files_are_pushed(release):
    code, out = release("--all", "--skip-wrapper")
    assert code == 0, out
    assert ("praisonaiagents", "1.9.10") in release.published
    assert _git(release.root, "status", "--porcelain") == ""  # nothing is left behind, no lock file either
    for key in SMALL:
        folder = f"main:src/praisonai-{key}"
        assert "praisonaiagents>=1.9.10" in _git(release.origin, "show", f"{folder}/pyproject.toml")
        assert "praisonaiagents>=1.9.10" in _git(release.origin, "show", f"{folder}/README.md")
        assert _git(release.origin, "show", f"{folder}/uv.lock") == "new\n"


def test_a_package_added_to_the_library_needs_no_edit_in_the_script(release, scripts, monkeypatch):
    lib, _ = scripts
    names = dict(lib.PYPI_NAMES)
    wrapper = names.pop("wrapper")
    monkeypatch.setattr(lib, "PYPI_NAMES", {**names, "extra": "praisonai-extra", "wrapper": wrapper})
    monkeypatch.setattr(lib, "PACKAGE_KEYS", tuple(lib.PYPI_NAMES))
    monkeypatch.setitem(lib.VERSION_FILES, "extra", "praisonai_extra/_version.py")
    package = release.root / "src/praisonai-extra"
    (package / "praisonai_extra").mkdir(parents=True)
    (package / "pyproject.toml").write_text('version = "0.0.1"\ndependencies = ["praisonaiagents>=1.9.0"]\n')
    (package / "praisonai_extra/_version.py").write_text('__version__ = "0.0.1"\n')
    (package / "README.md").write_text("Extra\n")
    _git(release.root, "add", ".")
    _git(release.root, "commit", "-q", "-m", "add extra")
    _git(release.root, "push", "-q", "origin", "main")

    code, out = release("--all", "--skip-wrapper", "--extra-version", "0.5.0")
    assert code == 0, out
    assert ("praisonai-extra", "0.5.0") in release.published
    assert "0.5.0" in _git(release.origin, "show", "main:src/praisonai-extra/praisonai_extra/_version.py")


def test_a_package_that_is_not_released_keeps_its_minimum(release):
    code, out = release("--all", "--skip-wrapper", "--skip-train")
    assert code == 0, out
    assert "praisonaiagents>=1.9.0" in (release.root / "src/praisonai-train/pyproject.toml").read_text()


def test_a_push_that_fails_stops_the_release_and_the_named_command_finishes_it(release):
    hook = release.origin / "hooks/pre-receive"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    code, out = release("--all", "--skip-wrapper")
    assert code == 1
    assert "complete" not in out
    assert release.published == {("praisonaiagents", "1.9.10")}  # stopped at the first package
    command = re.search(r"continue with:\n  python scripts/publish_all.py (.*)", out)[1].split()

    hook.unlink()
    code, out = release(*command)  # pushes the commit that was left behind
    assert code == 0, out
    assert _git(release.root, "rev-parse", "HEAD") == _git(release.origin, "rev-parse", "main")
    assert {version for name, version in release.published if name == "praisonaiagents"} == {"1.9.10"}
    assert len(release.published) == 8


def test_a_commit_that_is_not_of_this_release_is_not_pushed(release, scripts):
    lib, _ = scripts
    (release.root / "notes.txt").write_text("mine\n")
    _git(release.root, "add", "notes.txt")
    _git(release.root, "commit", "-q", "-m", "my own notes")
    before = _git(release.origin, "rev-parse", "main")
    assert lib.git_commit_files("Bump praisonaiagents to 1.9.9", [lib.CORE_PYPROJECT], release.root) is False
    assert _git(release.origin, "rev-parse", "main") == before


def test_the_continue_command_names_the_skipped_packages(release):
    hook = release.origin / "hooks/pre-receive"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    code, out = release("--all", "--skip-wrapper", "--skip-train")
    assert code == 1
    command = re.search(r"continue with:\n  python scripts/publish_all.py (.*)", out)[1].split()
    assert "--skip-train" in command and "--train-version" not in command
    assert "commit any release file that is left changed and push main" in out
    assert "restore it only if its version never reached PyPI" in out


def test_the_continue_command_names_the_packages_that_detection_skipped(release):
    _git(release.root, "tag", "base")
    (release.root / "src/praisonai-code/praisonai_code/new.py").write_text("x = 1\n")
    _git(release.root, "add", ".")
    _git(release.root, "commit", "-q", "-m", "change code")
    _git(release.root, "push", "-q", "origin", "main")
    hook = release.origin / "hooks/pre-receive"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    code, out = release("--since", "base", "--skip-wrapper")
    assert code == 1, out
    command = re.search(r"continue with:\n  python scripts/publish_all.py (.*)", out)[1].split()
    assert "--skip-train" in command and "--train-version" not in command


def test_a_wait_that_times_out_leaves_a_clean_tree_and_the_named_command_finishes(release, scripts, monkeypatch):
    _, publish_all = scripts

    def timeout(package, version, _max_wait):
        raise RuntimeError(f"Timeout waiting for {package}=={version} on PyPI")

    monkeypatch.setattr(publish_all, "_wait", timeout)
    code, out = release("--all", "--skip-wrapper")
    assert code == 1
    assert _git(release.root, "status", "--porcelain") == ""
    command = re.search(r"continue with:\n  python scripts/publish_all.py (.*)", out)[1].split()

    monkeypatch.setattr(publish_all, "_wait", lambda *_args: None)
    code, out = release(*command)
    assert code == 0, out
    assert len(release.published) == 8


def test_a_push_is_repeated_when_main_has_moved(release, scripts, tmp_path, monkeypatch):
    lib, _ = scripts
    _git(tmp_path, "clone", "-q", "origin.git", "other")
    real_run, moved = lib.run, []

    def run(cmd, **kwargs):
        if cmd[:2] == ["git", "push"] and not moved:  # a workflow commits between our pull and our push
            moved.append(1)
            (tmp_path / "other/api.md").write_text("generated\n")
            _git(tmp_path / "other", "add", ".")
            _git(tmp_path / "other", "commit", "-q", "-m", "docs: api.md")
            _git(tmp_path / "other", "push", "-q", "origin", "main")
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(lib, "run", run)
    code, out = release("--all", "--skip-wrapper")
    assert code == 0, out
    assert "docs: api.md" in _git(release.origin, "log", "--format=%s", "main")
    assert _git(release.root, "rev-parse", "HEAD") == _git(release.origin, "rev-parse", "main")


def test_the_minimum_is_never_lowered_and_must_exist(scripts, tmp_path):
    lib, _ = scripts
    _packages(tmp_path, core="1.10.0", minimum="1.10.0")
    lib.raise_core_minimum("1.9.12", SMALL, tmp_path)
    assert "praisonaiagents>=1.10.0" in (tmp_path / "src/praisonai-bot/pyproject.toml").read_text()
    assert 'version = "1.10.0"' in (tmp_path / "src/praisonai-agents/pyproject.toml").read_text()
    (tmp_path / "src/praisonai-bot/pyproject.toml").write_text('dependencies = ["praisonaiagents"]\n')
    with pytest.raises(ValueError, match="No praisonaiagents minimum"):
        lib.raise_core_minimum("1.11.0", ("bot",), tmp_path)


def test_the_release_workflow_raises_the_minimum_in_the_same_way(scripts, tmp_path):
    lib, _ = scripts
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/pypi-release.yml").read_text())
    step = next(step for job in workflow["jobs"].values() for step in job["steps"]
                if step.get("name") == "Raise the praisonaiagents minimum of the small packages")
    assert "_release_lib.py raise-core-min" in step["run"]
    trees = []
    for name in ("workflow", "script"):
        trees.append(tmp_path / name)
        _packages(trees[-1])
    env = {**os.environ, "AGENTS_VERSION": "1.10.0",
           "FLAGS": json.dumps({"skip_agents": "true", "skip_train": "true"})}
    release_lib = REPO_ROOT / "src/praisonai/scripts/_release_lib.py"
    subprocess.run(
        [sys.executable, str(release_lib), "raise-core-min", "--root", str(trees[0])],
        env=env,
        check=True,
    )
    lib.raise_core_minimum("1.10.0", [key for key in SMALL if key != "train"], trees[1])
    contents = [{str(path.relative_to(tree)): path.read_text() for path in tree.rglob("*") if path.is_file()}
                for tree in trees]
    assert contents[0] == contents[1]
    assert "1.10.0" in contents[0]["src/praisonai-agents/pyproject.toml"]
