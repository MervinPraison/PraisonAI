"""Shared helpers for monorepo PyPI release scripts."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable, Optional

SEMVER = re.compile(r"^\d+\.\d+\.\d+$")

PYPI_NAMES = {
    "agents": "praisonaiagents",
    "code": "praisonai-code",
    "bot": "praisonai-bot",
    "train": "praisonai-train",
    "browser": "praisonai-browser",
    "mcp": "praisonai-mcp",
    "sandbox": "praisonai-sandbox",
    "deploy": "praisonai-deploy",
    "wrapper": "praisonai",
}

PACKAGE_KEYS = ("agents", "code", "bot", "train", "browser", "mcp", "sandbox", "deploy", "wrapper")

# The packages between the core and the wrapper, in publish order, and where each
# one keeps its ``__version__``.
VERSION_FILES = {
    "code": "praisonai_code/__init__.py",
    "bot": "praisonai_bot/_version.py",
    "train": "praisonai_train/_version.py",
    "browser": "praisonai_browser/_version.py",
    "mcp": "praisonai_mcp/_version.py",
    "sandbox": "praisonai_sandbox/_version.py",
    "deploy": "praisonai_deploy/_version.py",
}

CORE_PYPROJECT = "src/praisonai-agents/pyproject.toml"

# Path prefixes used to detect which packages changed in git (longest match wins).
PACKAGE_PATH_PREFIXES: dict[str, tuple[str, ...]] = {
    "agents": ("src/praisonai-agents/",),
    "code": ("src/praisonai-code/",),
    "bot": ("src/praisonai-bot/",),
    "train": ("src/praisonai-train/",),
    "browser": ("src/praisonai-browser/",),
    "mcp": ("src/praisonai-mcp/",),
    "sandbox": ("src/praisonai-sandbox/",),
    "deploy": ("src/praisonai-deploy/",),
    "wrapper": ("src/praisonai/", "docker/"),
}


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent.parent


def agents_dir() -> Path:
    return project_root() / "src/praisonai-agents"


def code_dir() -> Path:
    return project_root() / "src/praisonai-code"


def bot_dir() -> Path:
    return project_root() / "src/praisonai-bot"


def train_dir() -> Path:
    return project_root() / "src/praisonai-train"


def browser_dir() -> Path:
    return project_root() / "src/praisonai-browser"


def mcp_dir() -> Path:
    return project_root() / "src/praisonai-mcp"


def sandbox_dir() -> Path:
    return project_root() / "src/praisonai-sandbox"


def deploy_dir() -> Path:
    return project_root() / "src/praisonai-deploy"


def wrapper_dir() -> Path:
    return project_root() / "src/praisonai"


def run(cmd: list[str], cwd: Optional[Path] = None, check: bool = True) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=__import__("sys").stderr)
    if check and result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(cmd)}")
    return result


def bump_semver(version: str, bump: str) -> str:
    if not SEMVER.match(version):
        raise ValueError(f"Invalid semver: {version!r}")
    major, minor, patch = (int(x) for x in version.split("."))
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(f"Unknown bump type: {bump!r}")


def read_pyproject_version(path: Path) -> str:
    content = path.read_text()
    match = re.search(r'^version\s*=\s*"([^"]+)"', content, re.MULTILINE)
    if not match:
        raise ValueError(f"No version in {path}")
    return match.group(1)


def write_pyproject_version(path: Path, current: str, new: str) -> None:
    if current == new:  # bumped by an earlier run that stopped half-way
        return
    content = path.read_text()
    updated = content.replace(f'version = "{current}"', f'version = "{new}"', 1)
    if updated == content:
        raise ValueError(f"Could not bump version in {path} ({current!r} -> {new!r})")
    path.write_text(updated)


def read_wrapper_version() -> str:
    version_py = wrapper_dir() / "praisonai/version.py"
    match = re.search(r'__version__ = "([^"]+)"', version_py.read_text())
    if not match:
        raise ValueError("Could not read wrapper version")
    return match.group(1)


def read_current_versions() -> dict[str, str]:
    return {
        "agents": read_pyproject_version(agents_dir() / "pyproject.toml"),
        "code": read_pyproject_version(code_dir() / "pyproject.toml"),
        "bot": read_pyproject_version(bot_dir() / "pyproject.toml"),
        "train": read_pyproject_version(train_dir() / "pyproject.toml"),
        "browser": read_pyproject_version(browser_dir() / "pyproject.toml"),
        "mcp": read_pyproject_version(mcp_dir() / "pyproject.toml"),
        "sandbox": read_pyproject_version(sandbox_dir() / "pyproject.toml"),
        "deploy": read_pyproject_version(deploy_dir() / "pyproject.toml"),
        "wrapper": read_wrapper_version(),
    }


def resolve_since_ref(root: Optional[Path] = None) -> str:
    """Git ref to diff against for change detection (last release tag, else main)."""
    root = root or project_root()
    for cmd in (
        ["git", "describe", "--tags", "--match", "v*", "--abbrev=0"],
        ["git", "rev-parse", "origin/main"],
        ["git", "rev-parse", "HEAD~1"],
    ):
        result = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    return "HEAD~1"


def _package_for_path(path: str) -> Optional[str]:
    matches = [
        (pkg, prefix)
        for pkg, prefixes in PACKAGE_PATH_PREFIXES.items()
        for prefix in prefixes
        if path.startswith(prefix)
    ]
    if not matches:
        return None
    # Prefer the longest prefix (e.g. praisonai-mcp over praisonai wrapper).
    matches.sort(key=lambda item: len(item[1]), reverse=True)
    return matches[0][0]


def detect_changed_packages(since_ref: str, root: Optional[Path] = None) -> set[str]:
    """Return package keys with file changes between since_ref and HEAD."""
    root = root or project_root()
    result = subprocess.run(
        ["git", "diff", "--name-only", f"{since_ref}..HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git diff failed ({since_ref}..HEAD): {result.stderr.strip() or result.stdout}"
        )
    changed: set[str] = set()
    for line in result.stdout.splitlines():
        path = line.strip()
        if not path:
            continue
        pkg = _package_for_path(path)
        if pkg:
            changed.add(pkg)
    return changed


def pypi_has_version(package: str, version: str) -> bool:
    url = f"https://pypi.org/pypi/{package}/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            json.loads(resp.read().decode())
        return True
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise


def get_pypi_latest(package: str) -> Optional[str]:
    try:
        with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/json", timeout=15) as resp:
            data = json.loads(resp.read().decode())
        return data["info"]["version"]
    except Exception:
        return None


def bump_agents_files(new_version: str) -> None:
    path = agents_dir() / "pyproject.toml"
    current = read_pyproject_version(path)
    write_pyproject_version(path, current, new_version)


def bump_small_package_files(key: str, new_version: str, root: Optional[Path] = None) -> None:
    """Write ``new_version`` into the pyproject and the ``__version__`` of a small package."""
    package = (root or project_root()) / f"src/praisonai-{key}"
    pyproject = package / "pyproject.toml"
    write_pyproject_version(pyproject, read_pyproject_version(pyproject), new_version)
    version_py = package / VERSION_FILES[key]
    text, count = re.subn(r'__version__ = "[^"]+"', f'__version__ = "{new_version}"', version_py.read_text(), count=1)
    if not count:
        raise ValueError(f"No __version__ in {version_py}")
    version_py.write_text(text)


def small_package_release_files(key: str) -> list[str]:
    """Every file that a release of a small package can change, relative to the repository."""
    package = f"src/praisonai-{key}"
    return [
        f"{package}/pyproject.toml",
        f"{package}/{VERSION_FILES[key]}",
        f"{package}/README.md",
        f"{package}/uv.lock",
        CORE_PYPROJECT,
    ]


def raise_core_minimum(minimum: str, keys: Iterable[str], root: Optional[Path] = None) -> None:
    """Let the small packages ``keys`` ask for at least core version ``minimum``; never lower it.

    They use what this core release adds, so an upgrade of one of them must not
    keep an older core. The wrapper gets the same minimum from bump_and_release.py.
    """
    def parts(version: str) -> tuple[int, ...]:
        return tuple(int(part) for part in re.findall(r"[0-9]+", version))

    root = root or project_root()
    # After an earlier run published the core, its version can be missing in this
    # checkout, and ``uv lock`` takes the core from here.
    core = root / CORE_PYPROJECT
    current = read_pyproject_version(core)
    if parts(current) < parts(minimum):
        write_pyproject_version(core, current, minimum)
    for key in keys:
        pyproject = root / f"src/praisonai-{key}/pyproject.toml"
        content = pyproject.read_text()
        found = re.search(r'"praisonaiagents>=([0-9.]+)"', content)
        if not found:
            raise ValueError(f"No praisonaiagents minimum in {pyproject}")
        if parts(found[1]) >= parts(minimum):
            continue
        pyproject.write_text(content.replace(found[0], f'"praisonaiagents>={minimum}"', 1))
        # A README that states the minimum is also the package's page on PyPI.
        readme = pyproject.with_name("README.md")
        readme.write_text(
            readme.read_text().replace(f"`praisonaiagents>={found[1]}`", f"`praisonaiagents>={minimum}`")
        )


def resolve_pypi_token() -> str | None:
    """Return PyPI token from env (UV_PUBLISH_TOKEN, PYPI_TOKEN, or PYPI_API_TOKEN)."""
    return (
        os.environ.get("UV_PUBLISH_TOKEN")
        or os.environ.get("PYPI_TOKEN")
        or os.environ.get("PYPI_API_TOKEN")
    )


def ensure_uv_publish_token() -> None:
    """Map PYPI_TOKEN / PYPI_API_TOKEN into UV_PUBLISH_TOKEN for uv publish."""
    if os.environ.get("UV_PUBLISH_TOKEN"):
        return
    token = os.environ.get("PYPI_TOKEN") or os.environ.get("PYPI_API_TOKEN")
    if token:
        os.environ["UV_PUBLISH_TOKEN"] = token


def publish_package(package_dir: Path) -> None:
    token = resolve_pypi_token()
    if not token:
        raise RuntimeError("Missing PyPI credentials. Set UV_PUBLISH_TOKEN or PYPI_TOKEN.")
    ensure_uv_publish_token()
    dist = package_dir / "dist"
    if dist.exists():
        import shutil
        shutil.rmtree(dist)
    # Regenerate the lockfile so it matches the current pyproject. `--frozen` fails
    # when a package has no committed lockfile or when dependencies changed; a plain
    # `uv lock` creates/updates it, keeping publish resilient to dependency edits.
    run(["uv", "lock"], cwd=package_dir)
    run(["uv", "build"], cwd=package_dir)
    run(["uv", "publish", "--trusted-publishing", "never"], cwd=package_dir)


def git_commit_files(message: str, rel_paths: list[str], root: Optional[Path] = None) -> bool:
    root = root or project_root()
    existing = [p for p in rel_paths if (root / p).exists()]
    if not existing:
        return False
    run(["git", "add"] + existing, cwd=root)
    result = subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=root,
        capture_output=True,
    )
    if result.returncode == 0:
        # An earlier run can have made this commit and then failed to push it.
        unpushed = subprocess.run(
            ["git", "log", "--format=%s", "origin/main..HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        if message not in unpushed:
            print(f"  ⏭️  Nothing to commit for: {message}")
            return False
    else:
        run(["git", "commit", "-m", message], cwd=root)
    # Workflows commit generated files to main on their own, so it may move at any time.
    for attempt in range(1, 6):
        if run(["git", "pull", "--rebase", "--autostash", "origin", "main"], cwd=root, check=False).returncode:
            run(["git", "rebase", "--abort"], cwd=root, check=False)
        elif run(["git", "push", "origin", "main"], cwd=root, check=False).returncode == 0:
            return True
        if attempt < 5:
            time.sleep(attempt * 2)
    raise RuntimeError(f"Could not push {message!r} to main. The commit is in this checkout; push it by hand.")
