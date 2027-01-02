#!/usr/bin/env python3
"""
One-command monorepo PyPI release (patch by default).

Tier-2 packages are standalone: by default only changed packages are published,
plus the wrapper when a dependency pin needs updating (agents always flows to
wrapper when agents changes).

Publish order when selected:
  praisonaiagents → praisonai-code → praisonai-bot → praisonai-train
  → praisonai-browser → praisonai-mcp → praisonai-sandbox → praisonai-deploy → praisonai (wrapper)

Usage (from repo root or src/praisonai):
  python scripts/publish_all.py                  # changed packages only (default)
  python scripts/publish_all.py --all            # bump + publish all nine
  python scripts/publish_all.py --dry-run        # preview versions only
  python scripts/publish_all.py --since v4.6.149 # diff since tag/ref
  python scripts/publish_all.py --skip-wrapper   # publish changed deps only

Requires: uv, git, UV_PUBLISH_TOKEN (or PYPI_TOKEN), clean working tree (or --force).
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

# Allow running as scripts/publish_all.py from src/praisonai
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import _release_lib as lib  # noqa: E402
import bump_and_release as bump  # noqa: E402


def _wait(package: str, version: str, max_wait: int, interval: int = 30) -> None:
    if not bump.wait_for_pypi_version(package, version, max_wait=max_wait, interval=interval):
        raise RuntimeError(f"Timeout waiting for {package}=={version} on PyPI")


def _plan_versions(
    bump_type: str,
    overrides: dict[str, str | None],
    skip: dict[str, bool],
    current: dict[str, str],
) -> dict[str, str]:
    planned: dict[str, str] = {}
    for key in lib.PACKAGE_KEYS:
        if overrides.get(key):
            planned[key] = overrides[key]  # type: ignore[assignment]
        elif skip[key]:
            planned[key] = current[key]
        else:
            planned[key] = lib.bump_semver(current[key], bump_type)
    return planned


def _apply_changed_only(
    skip: dict[str, bool],
    changed: set[str],
    overrides: dict[str, str | None],
    skip_wrapper_flag: bool,
) -> None:
    """Auto-skip unchanged tier packages; always refresh wrapper when deps ship."""
    changed.update(key for key in lib.PACKAGE_KEYS if overrides.get(key))
    dependencies = ("agents", *lib.VERSION_FILES)
    for key in dependencies:
        if key not in changed:
            skip[key] = True

    dep_publish = any(not skip[k] for k in dependencies)
    if dep_publish and not skip_wrapper_flag:
        skip["wrapper"] = False
    elif "wrapper" not in changed:
        skip["wrapper"] = True


def _print_plan(
    planned: dict[str, str],
    skip: dict[str, bool],
    current: dict[str, str],
    *,
    changed_only: bool,
    since_ref: str | None,
    changed: set[str] | None,
) -> None:
    print("\n📋 Release plan\n")
    if changed_only and since_ref:
        print(f"  Mode: changed-only (git diff {since_ref}..HEAD)")
        if changed:
            names = ", ".join(lib.PYPI_NAMES[k] for k in lib.PACKAGE_KEYS if k in changed)
            print(f"  Changed: {names or '(none)'}")
        print()
    for key, pypi_name in lib.PYPI_NAMES.items():
        if skip.get(key):
            reason = "unchanged" if changed_only and changed and key not in changed else "skip"
            print(f"  SKIP  {pypi_name} ({reason})")
            continue
        on_pypi = lib.pypi_has_version(pypi_name, planned[key])
        tag = " (already on PyPI)" if on_pypi else ""
        bump_tag = "" if planned[key] != current[key] else " (pin only)"
        print(f"  {pypi_name}: {current[key]} → {planned[key]}{tag}{bump_tag}")
    print()


def _wrapper_bump_kwargs(
    planned: dict[str, str],
    current: dict[str, str],
    skip: dict[str, bool],
) -> dict:
    """Pin-only for unchanged tier packages; full pin for published ones."""
    kwargs: dict = {"agents_version": planned["agents"]}
    for key in lib.VERSION_FILES:
        kwargs[f"{key}_version"] = current[key] if skip[key] else planned[key]
        kwargs[f"{key}_pin_only"] = skip[key]
    return kwargs


def _validate_kwargs(planned: dict[str, str], skip: dict[str, bool]) -> dict:
    return {f"{key}_version": None if skip[key] else planned[key] for key in ("agents", *lib.VERSION_FILES)}


def _publish(
    planned: dict[str, str],
    current: dict[str, str],
    skip: dict[str, bool],
    args: argparse.Namespace,
) -> None:
    """Publish the selected packages in dependency order; raise RuntimeError at the first failure."""
    root = lib.project_root()

    # --- 1. praisonaiagents (core), then the small packages that depend on it ---
    for key in ("agents", *lib.VERSION_FILES):
        if skip[key]:
            continue
        pkg, ver = lib.PYPI_NAMES[key], planned[key]
        already = lib.pypi_has_version(pkg, ver)
        if already:
            print(f"⏭️  {pkg}=={ver} already on PyPI")
        else:
            print(f"\n📦 Publishing {pkg} {ver}")
            if key == "agents":
                lib.bump_agents_files(ver)
            else:
                lib.raise_core_minimum(planned["agents"], (key,))
                lib.bump_small_package_files(key, ver)
            lib.publish_package(lib.package_dir(key))
        if not args.no_git:  # also after an earlier run that published but did not commit
            files = (lib.small_package_release_files(key) if key != "agents"
                     else [lib.CORE_PYPROJECT, "src/praisonai-agents/uv.lock"])
            lib.git_commit_files(f"Bump {pkg} to {ver}", files, root)
        if not already:  # after the commit: a wait that times out must not leave the files behind
            _wait(pkg, ver, args.max_wait)

    # --- 2. praisonai wrapper ---
    if skip["wrapper"]:
        return
    pkg, ver = lib.PYPI_NAMES["wrapper"], planned["wrapper"]
    if lib.pypi_has_version(pkg, ver):
        print(f"⏭️  {pkg}=={ver} already on PyPI")
        return
    print(f"\n📦 Publishing {pkg} (wrapper) {ver}")
    for key in ("agents", *lib.VERSION_FILES):
        if not skip[key]:
            _wait(lib.PYPI_NAMES[key], planned[key], args.max_wait)
    bump.bump_version(ver, **_wrapper_bump_kwargs(planned, current, skip))
    if not bump.validate_dependencies(max_retries=3, use_frozen=True, **_validate_kwargs(planned, skip)):
        raise RuntimeError("The wrapper's dependencies could not be resolved")
    if not args.no_git:
        bump.release(ver, use_frozen_lock=True, no_add_all=True)
    lib.publish_package(lib.package_dir("wrapper"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publish PraisonAI monorepo packages to PyPI in dependency order",
    )
    parser.add_argument(
        "--bump",
        choices=("patch", "minor", "major"),
        default="patch",
        help="Semver bump for packages selected to publish (default: patch)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Publish all nine packages (default: only changed packages since --since)",
    )
    parser.add_argument(
        "--since",
        default=None,
        metavar="REF",
        help="Git ref for change detection (default: latest v* tag, else origin/main)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show plan only; no publish")
    parser.add_argument("--force", "-f", action="store_true", help="Allow dirty git tree")
    parser.add_argument("--no-git", action="store_true", help="Publish only; skip git commit/push/tag")
    parser.add_argument("--max-wait", type=int, default=600, help="PyPI propagation wait (seconds)")
    for key in lib.PACKAGE_KEYS:
        parser.add_argument(f"--skip-{key}", action="store_true")
    for key in lib.PACKAGE_KEYS:
        parser.add_argument(f"--{key}-version", default=None)
    args = parser.parse_args()

    root = lib.project_root()
    current = lib.read_current_versions()
    changed_only = not args.all
    since_ref = args.since or (lib.resolve_since_ref(root) if changed_only else None)
    changed: set[str] | None = None

    options = vars(args)
    skip = {key: options[f"skip_{key}"] for key in lib.PACKAGE_KEYS}
    overrides = {key: options[f"{key}_version"] for key in lib.PACKAGE_KEYS}

    if changed_only:
        changed = lib.detect_changed_packages(since_ref, root)
        _apply_changed_only(skip, changed, overrides, args.skip_wrapper)
        if not any(not skip[k] for k in lib.PACKAGE_KEYS):
            print(f"❌ No package changes detected since {since_ref}. Use --all to publish everything.")
            sys.exit(1)

    planned = _plan_versions(args.bump, overrides, skip, current)
    _print_plan(planned, skip, current, changed_only=changed_only, since_ref=since_ref, changed=changed)

    if args.dry_run:
        print("Dry run — no changes made.")
        return

    token = lib.resolve_pypi_token()
    if not token:
        print("❌ Set UV_PUBLISH_TOKEN or PYPI_TOKEN before publishing.")
        sys.exit(1)
    lib.ensure_uv_publish_token()

    if bump.check_git_status() and not args.force:
        print("❌ Working directory has uncommitted changes. Commit/stash or use --force.")
        sys.exit(1)

    try:
        _publish(planned, current, skip, args)
    except RuntimeError as error:
        print(f"\n❌ {error}")
        # Name the versions, or the next run would bump the finished packages again.
        # Name the skipped packages too: detection could pick more of them on the next run.
        plan = [arg for k in lib.PACKAGE_KEYS
                for arg in ([f"--skip-{k}"] if skip[k] else [f"--{k}-version", planned[k]])]
        # By hand: the rerun only pushes a commit that carries its own message.
        print("When that is repaired, commit any release file that is left changed and push main "
              "(restore it only if its version never reached PyPI), then continue with:\n  "
              f"{shlex.join(['python', *sys.argv, *plan])}")
        sys.exit(1)

    print("\n✅ Monorepo publish complete.")
    for key in lib.PACKAGE_KEYS:
        label = lib.PYPI_NAMES[key].ljust(17)
        status = "published" if not skip[key] else "skipped"
        print(f"   {label} {planned[key]} ({status})")


if __name__ == "__main__":
    main()
