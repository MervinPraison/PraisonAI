"""Shared text helpers (kept in one place — DRY)."""
from __future__ import annotations

import errno
import os
import re
import tempfile
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress

ALPHA = re.compile(r"[^\W\d_]", re.UNICODE)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s or "").strip().lower())


def ngrams(s: str, n: int = 4) -> set:
    s = norm(s)
    return {s[i : i + n] for i in range(max(len(s) - n + 1, 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(len(a | b), 1)


def script_ratio(s: str, lo: int, hi: int) -> float:
    alpha = ALPHA.findall(s or "")
    if not alpha:
        return 1.0
    return sum(1 for c in alpha if lo <= ord(c) <= hi) / len(alpha)


def fields(row: dict) -> tuple[str, str, str]:
    """(instruction, input, output) from {instruction,input,output} or {messages}.

    For a chat transcript, take the last assistant turn and the user turn that
    *precedes* it, so we never pair a trailing unanswered user turn with an
    earlier assistant reply that answered a different question.
    """
    if "messages" in row:
        msgs = row["messages"]
        asst_idx = next((i for i in range(len(msgs) - 1, -1, -1)
                         if msgs[i].get("role") == "assistant"), None)
        if asst_idx is None:
            return "", "", ""
        asst = msgs[asst_idx].get("content", "")
        user = next((msgs[i].get("content", "") for i in range(asst_idx - 1, -1, -1)
                     if msgs[i].get("role") == "user"), "")
        return user, "", asst
    return row.get("instruction", ""), row.get("input", ""), row.get("output", "")


def _new_output_mode(tmp_name: str) -> int:
    """Read the mode ordinary file creation gives an empty sibling file."""
    probe = f"{tmp_name}.mode"
    handle = open(probe, "xb")
    try:
        with handle:
            return os.fstat(handle.fileno()).st_mode & 0o777
    finally:
        os.unlink(probe)


def apply_replacement_mode(tmp_name: str, out_path: str, *, probe_default_mode: bool = False) -> None:
    """Give an atomically-replaced temp file the permissions a normal write would.

    ``tempfile.mkstemp`` always creates its file 0600, and ``os.replace`` makes
    that the destination's final mode — silently stripping group/other read
    access that a plain ``open(path, "w")`` would have granted (via umask), which
    can lock downstream validation/training jobs out of a shared corpus. Restore
    the expected mode before the replace: reuse the destination's existing mode
    when overwriting, otherwise fall back to 0644 masked by the process umask —
    exactly what ``open`` would have produced for a fresh file. With
    ``probe_default_mode``, read the mode from an empty sibling file.
    """
    try:
        old = os.stat(out_path)
        mode = old.st_mode & 0o777
        if hasattr(os, "chown") and os.stat(tmp_name).st_gid != old.st_gid:
            with suppress(OSError):  # a shared group keeps its access
                os.chown(tmp_name, -1, old.st_gid)
    except OSError:
        if probe_default_mode:
            mode = _new_output_mode(tmp_name)
        else:
            umask = os.umask(0)
            os.umask(umask)
            mode = 0o666 & ~umask
    try:
        os.chmod(tmp_name, mode)
    except OSError:
        pass


def resolve_replace_target(out_path: str) -> str:
    """Follow a symlink destination so the atomic replace updates its target.

    ``os.replace(tmp, out_path)`` replaces the symlink *itself*, leaving its
    target holding the stale corpus — downstream jobs reading through the link
    would then see the old data after a successful command. Resolve the link to
    its real path (only the final component; parent dirs are left to the OS) so
    the swap lands on the file consumers actually read. Non-symlinks and broken
    links are returned unchanged.
    """
    try:
        if os.path.islink(out_path):
            target = os.readlink(out_path)
            if not os.path.isabs(target):
                target = os.path.join(os.path.dirname(out_path), target)
            return os.path.realpath(target)
    except OSError:
        pass
    return out_path


def write_text_atomic(path: str | os.PathLike, text: str) -> None:
    """Write ``text`` to a temp file beside ``path``, then swap it in.

    A crash or a full disk leaves an existing file as it was. A device or pipe
    such as ``/dev/null`` cannot be swapped, so it is written directly.
    """
    with stage_text_replacement(path, text) as publish:
        publish()


@contextmanager
def stage_text_replacement(
    path: str | os.PathLike, text: str
) -> Iterator[Callable[[], None]]:
    """Prepare a replacement, or defer a direct write for an existing device or pipe."""
    path = os.fspath(path)
    if os.path.exists(path) and not os.path.isfile(path):
        if os.path.isdir(path):
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)

        def publish_direct() -> None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)

        yield publish_direct
        return
    target = resolve_replace_target(path)
    folder = os.path.dirname(target) or "."
    os.makedirs(folder, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        apply_replacement_mode(tmp_name, target, probe_default_mode=True)
        yield lambda: os.replace(tmp_name, target)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(tmp_name)
