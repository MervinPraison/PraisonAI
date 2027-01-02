"""
Atomic JSON persistence helper.

Consolidates the temp-file-plus-``os.replace`` pattern already used across the
SDK (scheduler stores, session store, skills manager, gateway protocols) into a
single shared writer. Serialisation happens on the temp file *before* the target
is touched, so a crash, OOM kill, or a non-serialisable value can never truncate
the previous good file: the old bytes stay intact and ``os.replace`` swaps in the
new content atomically on both POSIX and Windows.
"""

import errno
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from collections import defaultdict
from typing import Any, Callable, Optional

__all__ = [
    "atomic_write_json",
    "atomic_write_text",
    "quarantine_corrupt_file",
    "safe_join",
    "set_replacement_mode",
    "update_json",
]

# Max UTF-8 bytes for the final basename; leaves room under the common
# 255-byte limit for ``atomic_write_text``'s ``<basename>.XXXXXXXX.tmp`` file.
_MAX_NAME_BYTES = 200
_HASHED = re.compile(r"(.*)%~([0-9a-f]{16})", re.DOTALL)
_ESCAPE = re.compile(r'[%/\\:*?"<>|\x00-\x1f\x7f]')


def _escape(name: str) -> str:
    stem = _ESCAPE.sub(lambda m: "%%%02X" % ord(m.group()), name)
    return "%2E" + stem[1:] if stem.startswith(".") else stem


def safe_join(base: str, name: str, suffix: str = "") -> str:
    """Join a caller-supplied ``name`` under ``base`` without escaping it.

    Only ``%``, path separators, control and Windows-reserved characters (and
    a leading ``.``) are percent-encoded, so ordinary names - including spaces
    and non-ASCII - keep their pre-#6238 filename, ``..`` and separators can
    never leave ``base``, and ``urllib.parse.unquote`` recovers the name.
    Names whose filename would exceed ``_MAX_NAME_BYTES`` are truncated and
    tagged ``%~<sha256[:16]>``; that listed (unquoted) form maps back to the
    same file, while no ordinary name can produce a raw ``%~`` (Issue #6238).
    """
    name = str(name)
    hashed = _HASHED.fullmatch(name)
    if hashed:
        stem = _escape(hashed.group(1)) + "%~" + hashed.group(2)
    else:
        stem = _escape(name)
    budget = _MAX_NAME_BYTES - len(suffix.encode("utf-8"))
    if len(stem.encode("utf-8", "surrogatepass")) > budget:
        tag = "%~" + hashlib.sha256(name.encode("utf-8", "surrogatepass")).hexdigest()[:16]
        kept, used = [], len(tag)
        for tok in re.findall(r"%[0-9A-F]{2}|.", _escape(name), re.DOTALL):
            used += len(tok.encode("utf-8", "surrogatepass"))
            if used > budget:
                break
            kept.append(tok)
        stem = "".join(kept) + tag
    return os.path.join(base, stem + suffix)


# Per-path in-process mutexes so threads in one process serialise before they
# even reach the cross-process ``FileLock``. Keyed by absolute path.
_path_mutexes: "defaultdict[str, threading.RLock]" = defaultdict(threading.RLock)


def _new_file_mode(directory: str) -> int:
    """Return the mode open() would give a new file in ``directory``.

    Create an empty probe file there and look at its mode, so a default ACL
    on the directory is honoured as well as the umask. Never calls
    os.umask(): reading it means setting it, which is process-wide and races
    with other threads.
    """
    import secrets
    probe = os.path.join(directory, f".mode-probe-{secrets.token_hex(8)}")
    fd = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        return os.fstat(fd).st_mode & 0o777
    finally:
        os.close(fd)
        os.unlink(probe)


def _match_existing_file(fd: int, path: str) -> Optional[int]:
    """Give the staging file ``fd`` the group and access ACL of ``path``.

    Returns the permission bits to apply, or None if there is no regular
    file at ``path`` (missing or a symlink), in which case it is
    treated as a new file. If the file exists but can't be read, the
    staging file is kept 0600 rather than guessing. Mode, group and ACL are
    all read from one descriptor so they describe the same file. The staging
    file was created with our group and the directory's default ACL, so
    copying only the mode could hand the old file's group bits to another
    group, or widen the ACL mask over named entries the old file never had.
    """
    import stat
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        src = os.open(path, flags)
    except OSError as e:
        if e.errno in (errno.ENOENT, errno.ELOOP):
            return None
        return 0o600
    try:
        st = os.fstat(src)
        if not stat.S_ISREG(st.st_mode):
            return None
        mode = st.st_mode & 0o777
        keep_group = True
        if hasattr(os, "fchown") and os.fstat(fd).st_gid != st.st_gid:
            try:
                os.fchown(fd, -1, st.st_gid)
            except OSError:
                # Can't keep the group, so don't give its bits to ours.
                mode &= ~0o070
                keep_group = False
        if hasattr(os, "getxattr"):
            name = "system.posix_acl_access"
            skip = (errno.ENODATA, errno.ENOTSUP, errno.EOPNOTSUPP)
            acl = None
            # Without the old group, the old ACL's mask would open the group
            # class to our group, so only the inherited ACL is dropped then.
            if keep_group:
                try:
                    acl = os.getxattr(src, name)
                except OSError as e:
                    if e.errno not in skip:
                        raise
            try:
                if acl is None:
                    os.removexattr(fd, name)
                else:
                    os.setxattr(fd, name, acl)
            except OSError as e:
                if e.errno not in skip:
                    raise
        return mode
    finally:
        os.close(src)


def set_replacement_mode(f: Any, path: str) -> Optional[int]:
    """Give the ``mkstemp`` file ``f``, fully written, the mode it needs as ``path``.

    ``mkstemp`` makes files 0600, and ``os.replace`` would carry that over. A
    replaced file keeps its permission bits (without setuid/setgid/sticky), its
    group and its ACL; a new one gets what ``open()`` would give. The mode is
    set through the descriptor, so a swapped temp path can't redirect it.
    Returns the mode when the platform has no ``fchmod``; the caller then sets
    it on the closed temp file.
    """
    f.flush()  # a failing last write raises while the file is still 0600
    mode = _match_existing_file(f.fileno(), path)
    if mode is None:
        mode = _new_file_mode(os.path.dirname(os.path.abspath(path)))
    if hasattr(os, "fchmod"):
        os.fchmod(f.fileno(), mode)
        return None
    return mode


def atomic_write_text(
    path: str, text: str, encoding: str = "utf-8", *, keep_mode: bool = False
) -> None:
    """Atomically write ``text`` to ``path`` (temp file + ``os.replace``).

    For already-serialised payloads (markdown, pre-dumped JSON strings) where
    the caller holds a string rather than a JSON-serialisable object. The old
    file is untouched until the fully-written temp file is swapped in.

    ``keep_mode`` is for a file the user edits, and behaves as ``open(path, "w")``
    does: a symlink is written through, a read-only file refuses, and the file
    keeps its mode (a new one gets the usual mode) instead of becoming 0600.
    """
    if keep_mode:
        path = os.path.realpath(path)
        try:
            os.close(os.open(path, os.O_WRONLY))  # raises if not writable
        except FileNotFoundError:
            pass
    directory = os.path.dirname(os.path.abspath(path)) or "."
    # A short prefix, so that a long file name still has room for its temp file.
    prefix = ".aw-" if keep_mode else os.path.basename(path) + "."
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=prefix, suffix=".tmp")
    try:
        mode = None
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
            if keep_mode:
                mode = set_replacement_mode(f, path)
        if mode is not None:  # no fchmod on this platform
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(path: str, data: Any, **dump_kwargs: Any) -> None:
    """Atomically serialise ``data`` as JSON to ``path``.

    Writes to a temp file in the target's directory, fsyncs it, then
    ``os.replace``\\ s it into place. If serialisation or the write fails the
    temp file is removed and the original ``path`` is left untouched.

    Args:
        path: Destination file path.
        data: JSON-serialisable object.
        **dump_kwargs: Passed through to :func:`json.dump` (e.g. ``indent=2``).
    """
    directory = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(
        dir=directory, prefix=os.path.basename(path) + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, **dump_kwargs)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def quarantine_corrupt_file(path: str) -> str:
    """Move a corrupt file aside to a unique ``.corrupt`` sidecar.

    Each quarantine uses a distinct ``<path>.<pid>.<ns>.corrupt`` name so a
    file that goes corrupt more than once never overwrites an earlier recovery
    copy. The move uses :func:`os.replace` (atomic rename) and the chosen
    destination is reported back. Raises ``OSError`` on failure so the caller
    can stop instead of overwriting potentially recoverable bytes.
    """
    dest = "{path}.{pid}.{ns}.corrupt".format(
        path=path, pid=os.getpid(), ns=time.time_ns()
    )
    os.replace(path, dest)
    return dest


def update_json(
    path: str,
    mutate: Callable[[Any], Any],
    default: Callable[[], Any] = dict,
    *,
    validate: Optional[Callable[[Any], None]] = None,
    **dump_kwargs: Any,
) -> Any:
    """Locked read-modify-write for a JSON file.

    Holds a per-path in-process mutex *and* the cross-process
    :class:`~praisonaiagents.session.store.FileLock` for the whole
    read-modify-write, so concurrent threads and processes no longer lose each
    other's updates (last-writer-wins). The write goes through
    :func:`atomic_write_json`, so a crash mid-write never truncates the previous
    good file.

    A corrupt JSON file is *not* treated as empty: it is moved aside to a
    unique ``<path>.<pid>.<ns>.corrupt`` sidecar and the update proceeds from
    ``default()`` so a single torn file can never silently wipe real data
    without leaving evidence. If the quarantine move itself fails, the error
    propagates instead of overwriting the original file.

    Args:
        path: JSON file path.
        mutate: Callable invoked with the loaded data; mutate it in place.
        default: Factory for the initial value when the file is missing/corrupt.
        validate: Optional document check. A ValueError quarantines the file
            under the same lock before updating the default value.
        **dump_kwargs: Passed through to :func:`json.dump` (e.g. ``indent=2``).

    Returns:
        Whatever ``mutate`` returns (useful for surfacing the new item/length).
    """
    # Imported lazily to avoid a package-level import cycle (session -> utils).
    from ..session.store import FileLock

    abspath = os.path.abspath(path)
    with _path_mutexes[abspath], FileLock(path, timeout=10):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if validate is not None:
                validate(data)
        except FileNotFoundError:
            data = default()
        except (json.JSONDecodeError, ValueError):
            # Quarantine under a unique name; if the move itself fails we must
            # NOT fall through to the atomic write, which would replace the
            # original and destroy its potentially recoverable bytes.
            quarantine_corrupt_file(path)
            data = default()
        result = mutate(data)
        atomic_write_json(path, data, **dump_kwargs)
        return result
