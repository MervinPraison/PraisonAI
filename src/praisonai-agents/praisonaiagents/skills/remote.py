"""Declarative remote skill sources with a versioned local cache.

A remote skill source is fetched at discovery time, cached under
``~/.praisonai/cache/remote-skills/<source-id>/`` in a versioned directory, and
published when the remote changes. Sync is opt-in, offline-safe
(falls back to the last-good cache). Discovery only imports this module when
explicit remote sources or previously synced repositories are present.

Remote content is untrusted: callers re-run the existing skill validator on the
returned directories before injecting anything into a prompt.
"""

import hashlib
import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator, List, Optional

logger = logging.getLogger(__name__)

CACHE_SUBDIR = "remote-skills"
_CURRENT_LINK = "current"
_PREVIOUS_LINK = "current.previous"
_SNAPSHOT_STAGE_PREFIX = ".snapshot-"
_CACHE_VERSION = re.compile(r"[0-9a-f]{16}")
# Deadline for git calls so a stalled remote falls back to the cached copy.
_GIT_TIMEOUT = 120


def get_remote_cache_root() -> Path:
    """Return the root cache directory for remote skill sources."""
    from ..paths import get_cache_dir

    return get_cache_dir() / CACHE_SUBDIR


def _source_id(source: str) -> str:
    """Stable, filesystem-safe id for a source URL/spec."""
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    return digest


def _has_skill(directory: Path) -> bool:
    """True if ``directory`` or any child looks like a skill dir."""
    from .parser import find_skill_md

    if find_skill_md(directory) is not None:
        return True
    try:
        for child in directory.iterdir():
            if child.is_dir() and find_skill_md(child) is not None:
                return True
    except OSError:
        return False
    return False


def _catalog_skill_dirs(repository: Path) -> Iterator[Path]:
    """Yield skills under a remote repository's top-level ``skills/`` directory."""
    from .parser import find_skill_md

    # Validate each entry against one checkout and return the original
    # path so long-lived managers keep using the current cache alias.
    try:
        root = repository.resolve()
        catalog = (root / "skills").resolve()
        if not catalog.is_relative_to(root) or find_skill_md(catalog) is not None:
            return
        children = sorted(catalog.iterdir())
    except (OSError, RuntimeError):
        return
    for child in children:
        try:
            skill = child.resolve()
            if not skill.is_relative_to(root) or not skill.is_dir():
                continue
            manifest = find_skill_md(skill)
            if manifest is not None:
                resolved_manifest = manifest.resolve()
                if resolved_manifest.is_relative_to(root) and resolved_manifest.is_file():
                    yield repository / "skills" / child.name
        except (OSError, RuntimeError):
            continue


def _validate_catalog_links(checkout: Path) -> None:
    """Ensure a newly published catalog cannot repoint a cached skill outside it."""
    root = checkout.resolve()
    pending = [root / "skills"]
    visited = set()
    while pending:
        path = pending.pop()
        if path.is_symlink():
            target = path.resolve()
            if path.readlink().is_absolute() or not target.is_relative_to(root):
                raise ValueError(f"Invalid remote skill catalog link: {path.relative_to(root)}")
            path = target
        if path not in visited and path.is_dir():
            visited.add(path)
            pending.extend(path.iterdir())


class GitRemoteSkillSource:
    """Default remote skill source backed by a shallow git clone.

    The source URL is a git-cloneable HTTP(S) URL. On ``fetch`` the repo is
    shallow-cloned into a temporary directory, its resolved commit becomes the
    cache version, and the tree is atomically swapped into a versioned cache
    dir. When the remote is unreachable the last-good cache is returned so
    discovery keeps working offline.

    ``ref`` optionally pins a branch/tag/commit for reproducible syncs.
    """

    def __init__(self, url: str, ref: Optional[str] = None):
        self.url = url
        self.ref = ref

    def _cache_base(self, cache_dir: Path) -> Path:
        return cache_dir / _source_id(f"{self.url}@{self.ref or ''}")

    def _last_good(self, cache_dir: Path) -> List[Path]:
        base = self._cache_base(cache_dir)
        for name in (_CURRENT_LINK, _PREVIOUS_LINK):
            candidate = base / name
            if _has_skill(candidate) or next(_catalog_skill_dirs(candidate), None) is not None:
                return [candidate]

        # Published snapshots can still be used if both entries are unusable.
        for _, snapshot in sorted(self._snapshots(base), reverse=True):
            if _has_skill(snapshot) or next(_catalog_skill_dirs(snapshot), None) is not None:
                logger.debug("Using remote skill cache snapshot %s", snapshot)
                return [snapshot]
        return []

    def fetch(self, cache_dir: Path) -> List[Path]:
        base = self._cache_base(cache_dir)
        base.mkdir(parents=True, exist_ok=True)

        tmp_clone: Optional[str] = None
        try:
            from ..session.store import FileLock

            # Lock refresh before cloning so an earlier checkout cannot replace
            # a newer one. A busy source falls back to its cache on lock timeout.
            with FileLock(str(base / "refresh")):
                tmp_clone = tempfile.mkdtemp(prefix="praison-skill-clone-")
                clone_path = Path(tmp_clone) / "repo"
                cmd = ["git", "clone", "--depth=1"]
                if self.ref:
                    cmd += ["--branch", self.ref]
                cmd += ["--", self.url, str(clone_path)]
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=_GIT_TIMEOUT,
                    env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
                )
                if proc.returncode != 0:
                    cached = self._last_good(cache_dir)
                    logger.warning(
                        "Remote skill sync failed for %s: %s; %s.",
                        self.url, proc.stderr.strip(),
                        "using cached copy" if cached else "no usable cache",
                    )
                    return cached

                version = self._resolve_version(clone_path)
                versioned = base / version
                current = base / _CURRENT_LINK
                # No other publisher can be using these staging directories.
                for staging in base.glob(f"{_SNAPSHOT_STAGE_PREFIX}*"):
                    shutil.rmtree(staging, ignore_errors=True)
                if not versioned.exists():
                    shutil.rmtree(clone_path / ".git", ignore_errors=True)
                    self._publish_snapshot(clone_path, versioned)
                else:
                    _validate_catalog_links(versioned)
                self._point_current(current, versioned)
                self._prune_old(base, keep=versioned.name)
            return [current]
        except Exception as exc:  # noqa: BLE001 - offline-safe fallback
            cached = self._last_good(cache_dir)
            logger.warning(
                "Remote skill sync error for %s: %s; %s.",
                self.url, exc, "using cached copy" if cached else "no usable cache",
            )
            return cached
        finally:
            if tmp_clone:
                shutil.rmtree(tmp_clone, ignore_errors=True)

    def _resolve_version(self, clone_path: Path) -> str:
        proc = subprocess.run(
            ["git", "-C", str(clone_path), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=_GIT_TIMEOUT,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()[:16]
        return _source_id(str(clone_path))

    def _publish_snapshot(self, src: Path, versioned: Path) -> None:
        with tempfile.TemporaryDirectory(
            prefix=_SNAPSHOT_STAGE_PREFIX, dir=versioned.parent, ignore_cleanup_errors=True,
        ) as directory:
            staging = Path(directory) / versioned.name
            shutil.move(str(src), str(staging))
            _validate_catalog_links(staging)
            os.replace(staging, versioned)

    def _point_current(self, current: Path, versioned: Path) -> None:
        backup = current.with_name(_PREVIOUS_LINK)
        if not os.path.lexists(current) and os.path.lexists(backup):
            os.replace(backup, current)

        try:
            matches = current.resolve(strict=True) == versioned.resolve(strict=True)
        except (OSError, RuntimeError):
            matches = False
        if matches:
            method = "symlink" if current.is_symlink() else "junction"
            logger.debug("Remote skill cache repoint skipped for %s (method=%s)", current, method)
            self._discard_backup(backup)
            return

        with tempfile.TemporaryDirectory(
            prefix=".current-", dir=current.parent, ignore_cleanup_errors=True,
        ) as directory:
            staged = Path(directory) / current.name
            try:
                # The link resolves from current.parent once it is published.
                staged.symlink_to(versioned.name, target_is_directory=True)
                method = "symlink"
            except (OSError, NotImplementedError):
                shutil.copytree(versioned, staged, symlinks=True)
                method = "copy"

            try:
                os.replace(staged, current)
            except OSError:
                if not os.path.lexists(current):
                    raise
                # Keep the backup outside the staging directory so it survives
                # a failed restore. Rename the entry without following links.
                self._discard_backup(backup)
                os.replace(current, backup)
                try:
                    os.replace(staged, current)
                except BaseException:
                    os.replace(backup, current)
                    raise

        self._discard_backup(backup)
        logger.debug(
            "Repointed remote skill cache %s -> %s (method=%s)", current, versioned.name, method,
        )

    @staticmethod
    def _discard_backup(backup: Path) -> None:
        try:
            if not backup.is_symlink() and backup.is_dir():
                shutil.rmtree(backup)
            else:
                backup.unlink(missing_ok=True)
        except OSError:
            logger.debug("Could not remove remote skill cache backup %s", backup, exc_info=True)

    @staticmethod
    def _snapshots(base: Path) -> Iterator[tuple[int, Path]]:
        """Yield the modification time and path of each published snapshot."""
        for child in base.iterdir():
            if not _CACHE_VERSION.fullmatch(child.name):
                continue
            try:
                info = child.lstat()
            except OSError:
                continue
            if stat.S_ISDIR(info.st_mode) and not getattr(info, "st_reparse_tag", 0):
                yield info.st_mtime_ns, child

    def _prune_old(self, base: Path, keep: str) -> None:
        try:
            for _, child in self._snapshots(base):
                if child.name != keep:
                    shutil.rmtree(child, ignore_errors=True)
        except OSError:
            pass


def _coerce_source(source) -> Optional[object]:
    """Turn a config entry into a RemoteSkillSourceProtocol implementation.

    Accepts an object that already has a ``fetch`` method, a plain URL string,
    or a ``{"url": ..., "ref": ...}`` mapping.
    """
    if hasattr(source, "fetch"):
        return source
    if isinstance(source, str):
        return GitRemoteSkillSource(source)
    if isinstance(source, dict) and source.get("url"):
        return GitRemoteSkillSource(source["url"], source.get("ref"))
    logger.warning("Ignoring unrecognised remote skill source: %r", source)
    return None


def fetch_remote_skill_dirs(sources, cache_dir: Optional[Path] = None) -> List[Path]:
    """Fetch all remote skill sources and return validated cache directories.

    Args:
        sources: Iterable of URL strings, ``{"url","ref"}`` dicts, or objects
            implementing ``fetch(cache_dir)``.
        cache_dir: Override cache root (defaults to the shared remote cache).

    Returns:
        Existing checkout and nested catalog directories holding fetched skills.
        Failures are logged and skipped, never raised.
    """
    root = cache_dir or get_remote_cache_root()
    root.mkdir(parents=True, exist_ok=True)

    dirs: List[Path] = []
    for entry in sources or []:
        impl = _coerce_source(entry)
        if impl is None:
            continue
        try:
            for d in impl.fetch(root):
                p = Path(d)
                if _has_skill(p) and p not in dirs:
                    dirs.append(p)
                dirs.extend(skill for skill in _catalog_skill_dirs(p) if skill not in dirs)
        except Exception as exc:  # noqa: BLE001 - never break discovery
            logger.warning("Remote skill source failed: %s", exc)
    return dirs
