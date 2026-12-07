"""Declarative remote skill sources with a versioned local cache.

A remote skill source is fetched at discovery time, cached under
``~/.praisonai/cache/remote-skills/<source-id>/`` in a versioned directory, and
atomically swapped in when the remote changes. Sync is opt-in, offline-safe
(falls back to the last-good cache), and adds zero import-time cost — the module
is only imported when a caller passes ``sources=`` to ``discover_skills``.

Remote content is untrusted: callers re-run the existing skill validator on the
returned directories before injecting anything into a prompt.

Published revisions remain available to running sessions that hold their
paths. Old revisions can be removed from the cache while PraisonAI is stopped.
"""

import hashlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

from .discovery import skill_source_dirs, validated_skill_source

logger = logging.getLogger(__name__)

CACHE_SUBDIR = "remote-skills"
_CURRENT_LINK = "current"
_CURRENT_VERSION = "current-version"
_ACTIVE_SOURCE = "active-source"
_DEFAULT_SOURCE = "default-source"
_CACHE_ID = re.compile(r"[0-9a-f]{16}")
_FULL_SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", re.IGNORECASE)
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


def cached_skill_dir(base: Path) -> Optional[Path]:
    """Read the active cache directory, including caches made by older versions."""
    try:
        revision = (base / _CURRENT_VERSION).read_text(encoding="ascii").strip()
    except FileNotFoundError:
        legacy = base / _CURRENT_LINK
        return legacy if legacy.is_dir() else None
    except (OSError, UnicodeError):
        return None
    if not _FULL_SHA.fullmatch(revision):
        return None
    versioned = base / revision
    return versioned if versioned.is_dir() else None


def _cached_source_id(pointer: Path) -> Optional[str]:
    try:
        source = pointer.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None
    return source if _CACHE_ID.fullmatch(source) else None


def default_remote_skill_dirs(root: Path, excluded_ids: Optional[set[str]] = None) -> List[Path]:
    """Find the active revision for each URL, then the remaining legacy caches."""
    active = []
    legacy = []
    for base in sorted(root.iterdir()):
        if not base.is_dir() or (excluded_ids and base.name in excluded_ids):
            continue
        default = _cached_source_id(base / _DEFAULT_SOURCE)
        if excluded_ids and default in excluded_ids:
            continue
        selected = _cached_source_id(base / _ACTIVE_SOURCE)
        if selected:
            current = cached_skill_dir(root / selected)
            if current is not None:
                active.append(current)
                continue
        if default and _cached_source_id(root / default / _ACTIVE_SOURCE):
            continue
        current = cached_skill_dir(base)
        if current is not None:
            legacy.append(current)
    return active + legacy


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

    def fetch(self, cache_dir: Path) -> List[Path]:
        try:
            return self.refresh(cache_dir)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            logger.warning("Remote skill sync failed, using cached copy: %s", exc)
            current = cached_skill_dir(self._cache_base(cache_dir))
            return [current] if current is not None else []

    def refresh(self, cache_dir: Path) -> List[Path]:
        """Fetch and validate a fresh revision, raising on failure."""
        from ..session.store import FileLock

        base = self._cache_base(cache_dir)
        default = cache_dir / _source_id(f"{self.url}@")
        base.mkdir(parents=True, exist_ok=True)
        with FileLock(str(default / _ACTIVE_SOURCE)), tempfile.TemporaryDirectory(
            dir=base, prefix=".stage-"
        ) as temp:
            staging = Path(temp)
            clone_path = staging / "repo"
            self.checkout(clone_path)
            validated_skill_source(clone_path)
            revision = _git("-C", str(clone_path), "rev-parse", "HEAD")
            if not _FULL_SHA.fullmatch(revision):
                raise ValueError("Git did not return an exact commit")
            if self.ref and _FULL_SHA.fullmatch(self.ref) and revision != self.ref.lower():
                raise ValueError("Git did not check out the requested commit")
            versioned = base / revision
            if not versioned.is_dir():
                shutil.rmtree(clone_path / ".git")
                clone_path.rename(versioned)
            pointer = staging / "version"
            if base != default:
                pointer.write_text(default.name, encoding="ascii")
                pointer.replace(base / _DEFAULT_SOURCE)
            pointer.write_text(revision, encoding="ascii")
            pointer.replace(base / _CURRENT_VERSION)
            if _cached_source_id(default / _ACTIVE_SOURCE) != base.name:
                pointer.write_text(base.name, encoding="ascii")
                pointer.replace(default / _ACTIVE_SOURCE)
        return [versioned]

    def checkout(self, target: Path) -> None:
        """Clone a named ref or fetch a full commit SHA into target."""
        if self.ref and _FULL_SHA.fullmatch(self.ref):
            if len(self.ref) == 64:
                _git("init", "--quiet", "--object-format=sha256", str(target))
            else:
                _git("init", "--quiet", str(target))
            _git("-C", str(target), "fetch", "--depth=1", "--", self.url, self.ref)
            _git("-C", str(target), "checkout", "--quiet", "--detach", "FETCH_HEAD")
            return
        args = ["clone", "--depth=1"]
        if self.ref:
            args.extend(["--branch", self.ref])
        _git(*args, "--", self.url, str(target))


def _git(*args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True, text=True, timeout=_GIT_TIMEOUT,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Git skill checkout timed out") from exc
    if result.returncode:
        # Git error output may include credentials from the configured remote URL.
        raise ValueError("Git skill checkout failed. Check the source and requested ref.")
    return result.stdout.strip()


def _coerce_source(source) -> Optional[object]:
    """Turn a config entry into a RemoteSkillSourceProtocol implementation.

    Accepts an object that already has a ``fetch`` method, a plain URL string,
    or a ``{"url": ..., "ref": ...}`` mapping.
    """
    if hasattr(source, "fetch"):
        return source
    if isinstance(source, str) and source.strip():
        return GitRemoteSkillSource(source)
    if isinstance(source, dict):
        url, ref = source.get("url"), source.get("ref")
        if isinstance(url, str) and url.strip() and (ref is None or isinstance(ref, str)):
            return GitRemoteSkillSource(url, ref)
    logger.warning("Ignoring remote skill source without a valid URL or ref")
    return None


def remote_default_ids(sources) -> set[str]:
    """Identify default cache groups overridden by explicitly selected sources."""
    urls = []
    for source in sources:
        if isinstance(source, GitRemoteSkillSource):
            urls.append(source.url)
        elif isinstance(source, str):
            urls.append(source)
        elif isinstance(source, dict) and isinstance(source.get("url"), str):
            urls.append(source["url"])
    return {_source_id(f"{url}@") for url in urls}


def fetch_remote_skill_dirs(
    sources, cache_dir: Optional[Path] = None, *, strict: bool = False
) -> List[Path]:
    """Fetch all remote skill sources and return validated cache directories.

    Args:
        sources: Iterable of URL strings, ``{"url","ref"}`` dicts, or objects
            implementing ``fetch(cache_dir)``.
        cache_dir: Override cache root (defaults to the shared remote cache).
        strict: Require a fresh Git checkout and raise for an unusable source.

    Returns:
        Existing local directories holding fetched skills. Directories with no
        valid skill are dropped. By default failures are logged and skipped.
    """
    root = cache_dir or get_remote_cache_root()
    root.mkdir(parents=True, exist_ok=True)

    dirs: List[Path] = []
    for entry in sources or []:
        impl = _coerce_source(entry)
        if impl is None:
            if strict:
                raise ValueError("Invalid remote skill source")
            continue
        try:
            fetched = impl.refresh(root) if strict and isinstance(impl, GitRemoteSkillSource) else impl.fetch(root)
            usable = []
            for d in fetched:
                p = Path(d)
                if not (p.exists() and p.is_dir()):
                    continue
                if skill_source_dirs(p):
                    usable.append(p)
            if strict and not usable:
                raise ValueError("No usable skills found in remote source")
            dirs.extend(path for path in usable if path not in dirs)
        except Exception as exc:  # noqa: BLE001 - never break local discovery
            if strict:
                raise
            logger.warning("Remote skill source failed: %s", exc)
    return dirs
