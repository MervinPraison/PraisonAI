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
import re
import shutil
import sqlite3
import stat
import tempfile
import threading
from pathlib import Path, PureWindowsPath
from typing import Iterator, List, Set

try:
    from praisonaiagents.paths import DEFAULT_DIR_NAME, ENV_VAR
    from praisonaiagents.tools.path_safety import resolve_inside
except ImportError:
    DEFAULT_DIR_NAME = ".praisonai"
    ENV_VAR = "PRAISONAI_HOME"

    def resolve_inside(
        base: Path | str,
        target: Path | str,
        *,
        reject_leaf_symlink: bool = False,
    ) -> Path:
        base_path = Path(base).resolve()
        candidate = Path(target)
        if not candidate.is_absolute():
            candidate = base_path / candidate
        if reject_leaf_symlink and candidate.is_symlink():
            raise ValueError(f"Symlink refused: {candidate}")
        resolved = candidate.resolve()
        try:
            resolved.relative_to(base_path)
        except ValueError as exc:
            raise ValueError(f"Path {target} escapes root {base}") from exc
        return resolved

logger = logging.getLogger(__name__)

_MIGRATION_LOCK = threading.Lock()
_MARKER_REL = ("state", ".legacy_migrated.json")
_SQLITE_SUFFIXES = frozenset({".sqlite", ".db"})
_LIVE_LOCK_GUARDED_FILES = frozenset({"state/gateway_outbox.sqlite"})


class LegacyMigrationError(RuntimeError):
    """Raised when one-time migration of a legacy state file fails."""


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
    (".env",),
    ("whatsapp", "praisonai_whatsapp.db"),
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
    """Lexically validate relative path segments without dereferencing symlinks.

    Rejects empty segments, NUL bytes, absolute/home-anchored paths, Windows
    drive prefixes, and ``..`` traversal components while allowing legitimate
    user-created symlinks under ``~/.praisonai`` or ``PRAISONAI_HOME``.
    """
    for part in parts:
        if not part or "\x00" in part:
            raise ValueError(f"Expected non-empty relative path segment, got {part!r}")
        if (
            os.path.isabs(part)
            or Path(part).is_absolute()
            or part.startswith(("/", "\\", "~"))
            or PureWindowsPath(part).drive
        ):
            raise ValueError(f"Expected relative path segment, got {part!r}")
        if any(segment == ".." for segment in re.split(r"[/\\]", part)):
            raise ValueError(f"Path traversal component '..' is not allowed: {part!r}")
    rel = os.path.join(*parts)
    norm = os.path.normpath(rel)
    if os.path.isabs(norm) or norm == ".." or norm.startswith(f"..{os.sep}"):
        raise ValueError(f"Path traversal is not allowed: {rel!r}")
    return rel


def _marker_path(target_root: Path) -> Path:
    return target_root.joinpath(*_MARKER_REL)


@contextlib.contextmanager
def _migration_file_lock(target_root: Path) -> Iterator[None]:
    """Serialize legacy migration across both threads and processes."""
    try:
        from praisonaiagents.session.store import FileLock
    except ImportError:
        with _MIGRATION_LOCK:
            yield
        return

    marker = _marker_path(target_root)
    marker.parent.mkdir(parents=True, exist_ok=True)
    with _MIGRATION_LOCK:
        try:
            with FileLock(str(marker), timeout=10):
                yield
        except OSError as exc:
            logger.error(
                "Failed to acquire cross-process migration lock for %s: %s",
                marker,
                exc,
            )
            raise LegacyMigrationError(
                f"Could not acquire migration lock for {marker}: {exc}"
            ) from exc


def _load_migrated_set(target_root: Path) -> Set[str]:
    marker = _marker_path(target_root)
    if not marker.is_file():
        return set()
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("migrated"), list):
            return {str(item) for item in data["migrated"]}
    except (OSError, ValueError) as exc:
        logger.warning("Ignoring unreadable legacy migration marker %s: %s", marker, exc)
    return set()


def _save_migrated_set(target_root: Path, migrated: Set[str]) -> None:
    marker = _marker_path(target_root)
    payload = {"migrated": sorted(migrated)}
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        try:
            from praisonaiagents.utils.atomic_io import atomic_write_json
        except ImportError:
            tmp_fd, tmp_name = tempfile.mkstemp(dir=str(marker.parent), prefix=".legacy_migrated.")
            try:
                with os.fdopen(tmp_fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=2)
                os.replace(tmp_name, marker)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)
                raise
        else:
            atomic_write_json(str(marker), payload, indent=2)
    except OSError as exc:
        logger.error("Could not persist legacy migration marker %s: %s", marker, exc)
        raise LegacyMigrationError(
            f"Could not persist legacy migration marker {marker}: {exc}"
        ) from exc


def _copy_sqlite_consistent(src: Path, dst_tmp: Path) -> bool:
    """Copy a SQLite database via ``backup()`` so WAL frames are preserved.

    Raises :class:`LegacyMigrationError` if the SQLite backup fails; callers
    must never fall back to raw file copying (which drops uncommitted WAL rows).
    """
    src_conn = None
    dst_conn = None
    try:
        src_conn = sqlite3.connect(f"{src.as_uri()}?mode=ro", uri=True)
        dst_conn = sqlite3.connect(str(dst_tmp))
        src_conn.backup(dst_conn)
        return True
    except (sqlite3.Error, OSError, ValueError) as exc:
        logger.error("Consistent SQLite backup failed for %s: %s", src, exc)
        raise LegacyMigrationError(
            f"Consistent SQLite backup failed for {src}: {exc}"
        ) from exc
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
        if dst.suffix.lower() in _SQLITE_SUFFIXES:
            if not _copy_sqlite_consistent(src, tmp_path):
                raise LegacyMigrationError(
                    f"Consistent SQLite backup returned False for {src}"
                )
        else:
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
            try:
                with os.fdopen(out_fd, "wb") as out_fh:
                    out_fd = -1
                    with open(tmp_path, "rb") as in_fh:
                        shutil.copyfileobj(in_fh, out_fh)
                    out_fh.flush()
                    os.fsync(out_fh.fileno())
                if os.name == "posix":
                    os.chmod(dst, src_mode)
            except BaseException:
                if out_fd >= 0:
                    with contextlib.suppress(OSError):
                        os.close(out_fd)
                with contextlib.suppress(OSError):
                    dst.unlink()
                raise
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
    - For ``state/gateway_outbox.sqlite``, no live gateway holds the state lock
      in ``~/.praisonai`` (preventing double-delivery of pending rows)

    The original file under ``~/.praisonai`` is never modified or deleted.
    Returns ``True`` if a file was copied, ``False`` if skipped. Raises
    :class:`LegacyMigrationError` if copying an eligible legacy file or
    persisting the migration marker fails, so callers do not silently create an
    empty store at ``dst`` that permanently blocks future migration.
    """
    if not parts or not is_custom_praisonai_home():
        return False

    legacy_root = legacy_praisonai_home()
    target_root = praisonai_home()

    # Reject lexical traversal, leaf symlinks, and root escape on both sides via
    # resolve_inside. Treat transient pre-check stat errors as non-fatal so
    # callers can still resolve paths when target storage is briefly unavailable.
    try:
        rel = _validate_relative_parts(parts)
        legacy_candidate = legacy_root.joinpath(*parts)
        target_candidate = target_root.joinpath(*parts)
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
        logger.warning("Skipping legacy state migration for %s: %s", "/".join(parts), exc)
        return False

    rel_key = "/".join(parts)
    with _migration_file_lock(target_root):
        try:
            if target_candidate.exists() or not src_resolved.is_file():
                return False
        except OSError as exc:
            logger.warning("Skipping legacy state migration for %s: %s", rel_key, exc)
            return False
        migrated = _load_migrated_set(target_root)
        if rel_key in migrated:
            return False
        if rel_key in _LIVE_LOCK_GUARDED_FILES:
            from .gateway.port_utils import has_live_state_lock

            if has_live_state_lock(legacy_root):
                logger.warning(
                    "Skipping legacy migration of %s because a live gateway "
                    "still holds the state lock at %s (stop the legacy gateway "
                    "first to avoid double-delivering pending outbox rows)",
                    rel_key,
                    legacy_root,
                )
                return False
        try:
            copied = _copy_file_no_clobber(src_resolved, target_candidate)
        except LegacyMigrationError:
            raise
        except (sqlite3.Error, OSError) as exc:
            logger.error(
                "Failed to copy legacy gateway state %s -> %s: %s",
                src_resolved,
                target_candidate,
                exc,
            )
            raise LegacyMigrationError(
                f"Failed to copy legacy gateway state {src_resolved} -> {target_candidate}: {exc}"
            ) from exc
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

    Validates ``parts`` lexically against absolute paths and ``..`` traversal
    without rejecting legitimate user symlinks inside ``~/.praisonai`` or
    ``PRAISONAI_HOME``. When ``migrate_legacy=True``, legacy copy enforces full
    :func:`praisonaiagents.tools.path_safety.resolve_inside` containment and
    refuses leaf symlinks.
    """
    root = praisonai_home()
    if not parts:
        return root
    _validate_relative_parts(parts)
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
    "LegacyMigrationError",
    "is_custom_praisonai_home",
    "legacy_praisonai_home",
    "migrate_legacy_file",
    "migrate_legacy_gateway_state",
    "praisonai_gateway_dir",
    "praisonai_home",
    "praisonai_state_dir",
    "resolve_home_path",
]
