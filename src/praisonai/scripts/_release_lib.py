"""Shared helpers for monorepo PyPI release scripts."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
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

PACKAGE_LABELS = {
    "agents": "Agents",
    "code": "Code",
    "bot": "Bot",
    "train": "Train",
    "browser": "Browser",
    "mcp": "MCP",
    "sandbox": "Sandbox",
    "deploy": "Deploy",
    "wrapper": "Wrapper",
}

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


def read_wrapper_version(root: Optional[Path] = None) -> str:
    base = (root / "src/praisonai") if root is not None else wrapper_dir()
    version_py = base / "praisonai/version.py"
    match = re.search(r'__version__ = "([^"]+)"', version_py.read_text())
    if not match:
        raise ValueError("Could not read wrapper version")
    return match.group(1)


def read_current_versions(root: Optional[Path] = None) -> dict[str, str]:
    if root is None:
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
    return {
        "agents": read_pyproject_version(root / "src/praisonai-agents/pyproject.toml"),
        "code": read_pyproject_version(root / "src/praisonai-code/pyproject.toml"),
        "bot": read_pyproject_version(root / "src/praisonai-bot/pyproject.toml"),
        "train": read_pyproject_version(root / "src/praisonai-train/pyproject.toml"),
        "browser": read_pyproject_version(root / "src/praisonai-browser/pyproject.toml"),
        "mcp": read_pyproject_version(root / "src/praisonai-mcp/pyproject.toml"),
        "sandbox": read_pyproject_version(root / "src/praisonai-sandbox/pyproject.toml"),
        "deploy": read_pyproject_version(root / "src/praisonai-deploy/pyproject.toml"),
        "wrapper": read_wrapper_version(root=root),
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


def bump_agents_files(new_version: str, root: Optional[Path] = None) -> None:
    base = (root / "src/praisonai-agents") if root is not None else agents_dir()
    path = base / "pyproject.toml"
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


def compute_release_versions(
    bump: str,
    overrides: Optional[dict[str, str]] = None,
    skips: Optional[dict[str, bool]] = None,
    root: Optional[Path] = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Validate overrides and current versions, then compute target release versions.

    Returns ``(current, planned)`` dicts keyed by ``PACKAGE_KEYS``.
    Raises ``ValueError`` on invalid ``bump``, override, or current version.
    """
    overrides = overrides or {}
    skips = skips or {}

    if bump not in ("patch", "minor", "major"):
        raise ValueError(f"Unknown bump type: {bump!r}")

    clean_overrides: dict[str, str] = {}
    for key in PACKAGE_KEYS:
        val = (overrides.get(key) or "").strip()
        if val and not SEMVER.match(val):
            raise ValueError(f"Invalid {key}_version override: {val!r} (expected X.Y.Z)")
        clean_overrides[key] = val

    current = read_current_versions(root=root)
    for key in PACKAGE_KEYS:
        if not SEMVER.match(current[key]):
            raise ValueError(f"Invalid current {key} version: {current[key]}")

    planned: dict[str, str] = {}
    for key in PACKAGE_KEYS:
        if clean_overrides[key]:
            planned[key] = clean_overrides[key]
        elif key != "wrapper" and skips.get(key, False):
            planned[key] = current[key]
        else:
            planned[key] = bump_semver(current[key], bump)

    return current, planned


def pypi_has_version_with_retry(
    package: str,
    version: str,
    *,
    retries: int = 3,
    retry_delay: float = 5.0,
) -> bool:
    """Return True if published, False if definitively 404.

    Retries transient HTTP/network errors up to ``retries`` times and raises
    ``RuntimeError`` if PyPI state cannot be determined (refusing to guess).
    """
    last_detail = "unknown error"
    for attempt in range(1, retries + 1):
        try:
            return pypi_has_version(package, version)
        except urllib.error.HTTPError as exc:
            last_detail = f"HTTP {exc.code}"
        except Exception as exc:
            last_detail = str(exc) or type(exc).__name__
        print(f"PyPI check {package}=={version} failed ({last_detail}) (attempt {attempt}/{retries})")
        if attempt < retries and retry_delay > 0:
            time.sleep(retry_delay)
    raise RuntimeError(f"Cannot determine PyPI state for {package}=={version}; refusing to guess.")


def detect_published_packages(
    versions: dict[str, str],
    input_skips: dict[str, bool],
    *,
    retries: int = 3,
    retry_delay: float = 5.0,
) -> dict[str, bool]:
    """Return effective skip map after checking PyPI for each non-skipped package."""
    effective: dict[str, bool] = {}
    for key in PACKAGE_KEYS:
        if input_skips.get(key, False):
            effective[key] = True
            continue
        version = (versions.get(key) or "").strip()
        if not version:
            raise ValueError(f"Missing target version for {key}")
        effective[key] = pypi_has_version_with_retry(
            PYPI_NAMES[key], version, retries=retries, retry_delay=retry_delay
        )
    return effective


def _write_github_output(entries: list[tuple[str, str]], output_path: Optional[str] = None) -> None:
    target = output_path if output_path is not None else os.environ.get("GITHUB_OUTPUT", "")
    if not target:
        return
    with open(target, "a", encoding="utf-8") as fh:
        for k, v in entries:
            fh.write(f"{k}={v}\n")


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "false").strip().lower() == "true"


def _cmd_compute_versions(args: argparse.Namespace) -> int:
    bump = (args.bump if args.bump is not None else os.environ.get("BUMP", "")).strip()
    if not bump:
        print("Missing bump type (set BUMP env var or pass --bump)", file=sys.stderr)
        return 1

    overrides = {key: os.environ.get(f"{key.upper()}_OVERRIDE", "") for key in PACKAGE_KEYS}
    skips = {key: _env_flag(f"SKIP_{key.upper()}") for key in PACKAGE_KEYS if key != "wrapper"}
    root = Path(args.root) if args.root else None

    try:
        current, planned = compute_release_versions(bump, overrides=overrides, skips=skips, root=root)
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    entries = [(f"{key}_version", planned[key]) for key in PACKAGE_KEYS] + [
        (f"current_{key}", current[key]) for key in PACKAGE_KEYS
    ]
    _write_github_output(entries, output_path=args.github_output)

    for key in PACKAGE_KEYS:
        label = f"{PACKAGE_LABELS[key]}:".ljust(8)
        print(f"{label} {current[key]} -> {planned[key]}")
    return 0


def _cmd_detect_published(args: argparse.Namespace) -> int:
    versions = {key: os.environ.get(f"{key.upper()}_VERSION", "").strip() for key in PACKAGE_KEYS}
    input_skips = {key: _env_flag(f"INPUT_SKIP_{key.upper()}") for key in PACKAGE_KEYS}

    try:
        effective = detect_published_packages(
            versions,
            input_skips,
            retries=args.retries,
            retry_delay=args.retry_delay,
        )
    except RuntimeError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    entries = [(f"skip_{key}", "true" if effective[key] else "false") for key in PACKAGE_KEYS]
    _write_github_output(entries, output_path=args.github_output)

    if all(effective.values()):
        print("All target versions already on PyPI — nothing to publish.")
    return 0


def _cmd_bump_agents(args: argparse.Namespace) -> int:
    new_version = args.new_version.strip()
    if not SEMVER.match(new_version):
        print(f"Invalid version: {new_version!r} (expected X.Y.Z)", file=sys.stderr)
        return 1
    root = Path(args.root) if args.root else None
    try:
        bump_agents_files(new_version, root=root)
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _cmd_raise_core_min(args: argparse.Namespace) -> int:
    minimum = (args.minimum if args.minimum is not None else os.environ.get("AGENTS_VERSION", "")).strip()
    if not minimum or not SEMVER.match(minimum):
        print(f"Invalid minimum version: {minimum!r} (expected X.Y.Z)", file=sys.stderr)
        return 1

    if args.packages is not None:
        keys = list(args.packages)
    else:
        raw_flags = args.flags_json if args.flags_json is not None else os.environ.get("FLAGS", "{}")
        try:
            flags = json.loads(raw_flags or "{}")
        except json.JSONDecodeError as exc:
            print(f"Invalid FLAGS JSON: {exc}", file=sys.stderr)
            return 1
        if not isinstance(flags, dict):
            print("FLAGS JSON must be an object", file=sys.stderr)
            return 1
        keys = [
            key
            for key in VERSION_FILES
            if str(flags.get(f"skip_{key}", "")).strip().lower() != "true"
        ]

    root = Path(args.root) if args.root else None
    try:
        raise_core_minimum(minimum, keys, root=root)
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _cmd_bump_small_package(args: argparse.Namespace) -> int:
    new_version = args.new_version.strip()
    if not SEMVER.match(new_version):
        print(f"Invalid version: {new_version!r} (expected X.Y.Z)", file=sys.stderr)
        return 1
    root = Path(args.root) if args.root else None
    try:
        bump_small_package_files(args.package, new_version, root=root)
    except (ValueError, KeyError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Shared CLI helpers for PraisonAI PyPI releases.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_compute = subparsers.add_parser(
        "compute-versions",
        help="Compute target release versions from current files, env overrides, and skip flags.",
    )
    p_compute.add_argument("--bump", default=None, help="Bump type: patch, minor, or major (default: $BUMP)")
    p_compute.add_argument("--root", default=None, help="Repository root override (default: detected project root)")
    p_compute.add_argument("--github-output", default=None, help="Path to write GITHUB_OUTPUT entries")
    p_compute.set_defaults(func=_cmd_compute_versions)

    p_detect = subparsers.add_parser(
        "detect-published",
        help="Check PyPI for existing target versions and emit updated skip_* outputs.",
    )
    p_detect.add_argument("--retries", type=int, default=3, help="Attempts per package on transient errors")
    p_detect.add_argument("--retry-delay", type=float, default=5.0, help="Seconds to sleep between retries")
    p_detect.add_argument("--github-output", default=None, help="Path to write GITHUB_OUTPUT entries")
    p_detect.set_defaults(func=_cmd_detect_published)

    p_agents = subparsers.add_parser(
        "bump-agents",
        help="Bump src/praisonai-agents/pyproject.toml to NEW_VERSION.",
    )
    p_agents.add_argument("new_version", help="Target semver (X.Y.Z)")
    p_agents.add_argument("--root", default=None, help="Repository root override")
    p_agents.set_defaults(func=_cmd_bump_agents)

    p_raise = subparsers.add_parser(
        "raise-core-min",
        help="Raise praisonaiagents>= minimum in non-skipped small packages (pyproject.toml and README.md).",
    )
    p_raise.add_argument("--minimum", default=None, help="Minimum core version (default: $AGENTS_VERSION)")
    p_raise.add_argument("--flags-json", default=None, help="JSON map of skip_* flags (default: $FLAGS)")
    p_raise.add_argument(
        "--packages",
        nargs="*",
        choices=tuple(VERSION_FILES.keys()),
        default=None,
        help="Explicit small package keys to update (overrides --flags-json)",
    )
    p_raise.add_argument("--root", default=None, help="Repository root override")
    p_raise.set_defaults(func=_cmd_raise_core_min)

    p_small = subparsers.add_parser(
        "bump-small-package",
        help="Bump pyproject.toml and version file for a small package.",
    )
    p_small.add_argument("package", choices=tuple(VERSION_FILES.keys()), help="Small package key")
    p_small.add_argument("new_version", help="Target semver (X.Y.Z)")
    p_small.add_argument("--root", default=None, help="Repository root override")
    p_small.set_defaults(func=_cmd_bump_small_package)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
