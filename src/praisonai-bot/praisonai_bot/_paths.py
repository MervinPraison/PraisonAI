"""Shared ``PRAISONAI_HOME`` resolution and one-time legacy state migration.

All gateway and bot mutable state (locks, queues, pairing, home channels,
delivery stores, identity, kanban, logs) resolves through this module so a
single ``PRAISONAI_HOME`` setting isolates every piece of state consistently.

When ``PRAISONAI_HOME`` is explicitly set to a custom directory distinct from
``~/.praisonai``, user-data files that do not yet exist in ``PRAISONAI_HOME``
are copied once (non-destructively, never overwriting existing files and never
deleting the originals) from ``~/.praisonai``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import sqlite3
import stat
import tempfile
import threading
from pathlib import Path
from typing import List, Set

from praisonaiagents.paths import DEFAULT_DIR_NAME, ENV_VAR
from praisonaiagents.tools.path_safety import resolve_inside

logger = logging.getLogger(__name__)

_MIGRATION_LOCK = threading.Lock()
_MARKER_REL = ("state", ".legacy_migrated.json")
_SQLITE_SUFFIXES = frozenset({".sqlite", ".db"})

# Canonical gateway/bot user-data files eligible for one-time legacy copy.
# Ephemeral runtime artefacts (PID locks, logs, forensics, lifecycle sentinels)
# are intentionally excluded.
LEGACY_USER_DATA_FILES = (
    ("state", "home_channels.json"),
    ("state", "channel_directory.json"),
    ("state", "channel_aliases.json"),
    ("state", "dead_targets.json"),
    ("state", "gateway_outbox.sqlite"),
    ("state", "delivery_control.sqlite"),
    ("state", "push_delivery.sqlite"),
    ("state", "hook_idempotency.sqlite"),
    ("gateway", "pairing.json"),
    ("gateway", ".gateway_secret"),
    ("identity.json",),
    ("kanban.db",),
    ("kanban_config.json",),
)


def legacy_praisonai_home() -> Path:
    """Return the legacy default PraisonAI home directory (``~/.praisonai``)."""
    return Path.home() / DEFAULT_DIR_NAME


def praisonai_home() -> Path:
    """Return the active PraisonAI home directory.

    Honours ``PRAISONAI_HOME`` live (expanding ``~``), falling back to
    ``~/.praisonai`` whenever ``PRAISONAI_HOME`` is unset or blank.
    """
    raw = os.environ.get(ENV_VAR, "").strip()
    if raw:
        return Path(raw).expanduser()
    return legacy_praisonai_home()


def is_custom_praisonai_home() -> bool:
    """Return ``True`` when ``PRAISONAI_HOME`` points away from ``~/.praisonai``."""
    raw = os.environ.get(ENV_VAR, "").strip()
    if not raw:
        return False
    target = Path(raw).expanduser()
    legacy = legacy_praisonai_home()
    return os.path.realpath(target) != os.path.realpath(legacy)


def praisonai_state_dir() -> Path:
    """Return ``<PRAISONAI_HOME>/state``."""
    return praisonai_home() / "state"


def praisonai_gateway_dir() -> Path:
    """Return ``<PRAISONAI_HOME>/gateway``."""
    return praisonai_home() / "gateway"


def _validate_relative_parts(parts: tuple[str, ...]) -> str:
    """Validate relative path segments and return their joined relative path."""
    for part in parts:
        if not part or os.path.isabs(part):
            raise ValueError(f"Expected relative path segment, got {part!r}")
    return os.path.join(*parts)


def _marker_path(target_root: Path) -> Path:
    return target_root.joinpath(*_MARKER_REL)


def _load_migrated_set(target_root: Path) -> Set[str]:
    marker = _marker_path(target_root)
    if not marker.is_file():
        return set()
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("migrated"), list):
            return {str(item) for item in data["migrated"]}
    except (OSError, ValueError) as exc:
        logger.debug("Ignoring unreadable legacy migration marker %s: %s", marker, exc)
    return set()


def _save_migrated_set(target_root: Path, migrated: Set[str]) -> None:
    marker = _marker_path(target_root)
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"migrated": sorted(migrated)}, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=str(marker.parent), prefix=".legacy_migrated.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, marker)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
    except OSError as exc:
        logger.debug("Could not persist legacy migration marker %s: %s", marker, exc)


def _copy_sqlite_consistent(src: Path, dst_tmp: Path) -> bool:
    """Copy a SQLite database via ``backup()`` so WAL frames are preserved.

    Returns ``True`` when the SQLite backup succeeded, ``False`` if the source
    is not a readable SQLite database (caller falls back to raw file copy).
    """
    src_conn = None
    dst_conn = None
    try:
        if src.stat().st_size == 0:
            return False
        src_conn = sqlite3.connect(f"{src.as_uri()}?mode=ro", uri=True)
        dst_conn = sqlite3.connect(str(dst_tmp))
        src_conn.backup(dst_conn)
        return True
    except (sqlite3.Error, OSError, ValueError) as exc:
        logger.debug("SQLite backup fallback to raw copy for %s: %s", src, exc)
        return False
    finally:
        if dst_conn is not None:
            with contextlib.suppress(sqlite3.Error):
                dst_conn.close()
        if src_conn is not None:
            with contextlib.suppress(sqlite3.Error):
                src_conn.close()


def _copy_file_no_clobber(src: Path, dst: Path) -> bool:
    """Atomically copy ``src`` to ``dst`` without ever overwriting ``dst``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_mode = stat.S_IMODE(src.stat().st_mode)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dst.parent), prefix=f".{dst.name}.", suffix=".migrate.tmp"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        if os.name == "posix":
            os.chmod(tmp_path, src_mode & 0o600 if (src_mode & 0o077) == 0 else src_mode)
        copied_sqlite = (
            dst.suffix.lower() in _SQLITE_SUFFIXES
            and _copy_sqlite_consistent(src, tmp_path)
        )
        if not copied_sqlite:
            shutil.copyfile(src, tmp_path)
        if os.name == "posix":
            os.chmod(tmp_path, src_mode)
        try:
            os.link(tmp_path, dst)
            return True
        except FileExistsError:
            return False
        except OSError:
            # Filesystems without hard links: fall back to O_EXCL create.
            try:
                out_fd = os.open(
                    dst, os.O_CREAT | os.O_EXCL | os.O_WRONLY, src_mode
                )
            except FileExistsError:
                return False
            with os.fdopen(out_fd, "wb") as out_fh, open(tmp_path, "rb") as in_fh:
                shutil.copyfileobj(in_fh, out_fh)
            if os.name == "posix":
                os.chmod(dst, src_mode)
            return True
    finally:
        with contextlib.suppress(OSError):
            tmp_path.unlink()


def migrate_legacy_file(*parts: str) -> bool:
    """Perform a safe, non-destructive one-time copy of one legacy state file.

    Copies ``~/.praisonai/<parts>`` to ``<PRAISONAI_HOME>/<parts>`` only when:
    - ``PRAISONAI_HOME`` is explicitly set to a directory distinct from ``~/.praisonai``
    - Both source and destination resolve safely inside their respective roots
      (checked with :func:`praisonaiagents.tools.path_safety.resolve_inside`,
      refusing leaf symlinks)
    - The destination file does not already exist (never overwrites)
    - The legacy source file exists and is a regular file
    - This relative path has not already been migrated for this ``PRAISONAI_HOME``

    The original file under ``~/.praisonai`` is never modified or deleted.
    Returns ``True`` if a file was copied, ``False`` otherwise.
    """
    if not parts or not is_custom_praisonai_home():
        return False

    rel = _validate_relative_parts(parts)
    legacy_root = legacy_praisonai_home()
    target_root = praisonai_home()
    legacy_candidate = legacy_root.joinpath(*parts)
    target_candidate = target_root.joinpath(*parts)

    # Reject leaf symlinks before resolving, and enforce root containment on
    # both sides via resolve_inside. Treat transient filesystem errors as
    # non-fatal so callers can still resolve paths and apply their own recovery.
    try:
        if legacy_candidate.is_symlink() or target_candidate.is_symlink():
            return False
        src_resolved = Path(resolve_inside(str(legacy_root), rel))
        dst_resolved = Path(resolve_inside(str(target_root), rel))
        if src_resolved == dst_resolved:
            return False
        # Fast path before locking.
        if target_candidate.exists() or not src_resolved.is_file():
            return False
    except (ValueError, OSError) as exc:
        logger.debug("Skipping legacy state migration for %s: %s", rel, exc)
        return False

    rel_key = "/".join(parts)
    with _MIGRATION_LOCK:
        try:
            if target_candidate.exists() or not src_resolved.is_file():
                return False
        except OSError as exc:
            logger.debug("Skipping legacy state migration for %s: %s", rel, exc)
            return False
        migrated = _load_migrated_set(target_root)
        if rel_key in migrated:
            return False
        try:
            copied = _copy_file_no_clobber(src_resolved, target_candidate)
        except OSError as exc:
            logger.warning(
                "Could not copy legacy gateway state %s -> %s: %s",
                src_resolved,
                target_candidate,
                exc,
            )
            return False
        if not copied:
            return False
        migrated.add(rel_key)
        _save_migrated_set(target_root, migrated)
        logger.info(
            "Copied legacy gateway state %s -> %s (one-time migration; original preserved)",
            src_resolved,
            target_candidate,
        )
        return True


def resolve_home_path(*parts: str, migrate_legacy: bool = False) -> Path:
    """Resolve a path inside ``praisonai_home()``, optionally migrating legacy data.

    Validates that ``parts`` stays within ``praisonai_home()`` via
    :func:`praisonaiagents.tools.path_safety.resolve_inside`.
    """
    root = praisonai_home()
    if not parts:
        return root
    rel = _validate_relative_parts(parts)
    # Enforce containment while preserving the caller's non-canonicalized root
    # spelling (e.g. /var vs /private/var on macOS).
    resolve_inside(str(root), rel)
    if migrate_legacy:
        migrate_legacy_file(*parts)
    return root.joinpath(*parts)


def migrate_legacy_gateway_state() -> List[str]:
    """Run one-time migration across all canonical gateway user-data files.

    Returns the list of relative POSIX paths that were copied.
    """
    copied: List[str] = []
    if not is_custom_praisonai_home():
        return copied
    for parts in LEGACY_USER_DATA_FILES:
        if migrate_legacy_file(*parts):
            copied.append("/".join(parts))
    return copied


__all__ = [
    "LEGACY_USER_DATA_FILES",
    "is_custom_praisonai_home",
    "legacy_praisonai_home",
    "migrate_legacy_file",
    "migrate_legacy_gateway_state",
    "praisonai_gateway_dir",
    "praisonai_home",
    "praisonai_state_dir",
    "resolve_home_path",
]
