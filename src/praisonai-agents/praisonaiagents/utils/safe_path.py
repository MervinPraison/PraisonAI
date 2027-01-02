"""
Resolve a caller-supplied name to a file directly inside a base directory.

Used wherever a store builds ``base / f"{name}{suffix}"`` from a session,
checkpoint, rule, doc or config name, so the name cannot climb out of the
store via ``..`` or path separators.

An id that may be any text, such as a user's, gets a name from
``name_of_id`` or ``folder_of_id`` instead. The TypeScript package makes the
same names (``src/utils/safe-path.ts``).
"""

import hashlib
import os
import re
from pathlib import Path

__all__ = ["safe_child", "digest_name", "name_of_id", "folder_of_id"]

# What every file system takes as it is, and keeps apart. Windows reserves some names.
_PLAIN_NAME = re.compile(r"(?!(?:con|prn|aux|nul|com[0-9]|lpt[0-9])$)[a-z0-9_-]{1,64}")


def safe_child(base: Path, name: str, suffix: str = "") -> Path:
    """Return ``base / f"{name}{suffix}"``, refusing names that escape ``base``."""
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in (".", "..")
        or any(sep in name for sep in ("/", "\\", "\0"))
    ):
        raise ValueError(f"invalid name: {name!r}")
    path = Path(base) / f"{name}{suffix}"
    if path.resolve().parent != Path(base).resolve():
        raise ValueError(f"name escapes {base}: {name!r}")
    return path


def digest_name(id_: str) -> str:
    """A readable file name for an id that may be any text; the digest at its end keeps each id apart."""
    units = id_.encode("utf-16-le", "surrogatepass")  # the characters of TypeScript
    start = units[:80].decode("utf-16-le", "replace").lower()
    return f"{re.sub('[^a-z0-9_-]+', '_', start)}~{hashlib.sha256(units).hexdigest()[:32]}"


def name_of_id(id_: str) -> str:
    """The file name of an id: a short lower-case id as it is, any other as ``digest_name``."""
    return id_ if _PLAIN_NAME.fullmatch(id_) else digest_name(id_)


def folder_of_id(base: Path, id_: str) -> Path:
    """The folder of ``id_`` in ``base``, for a store that used to take the id itself as the folder.

    A folder that is there under exactly this id is used on, and ``team/alice``
    is a nested one. Any other id that is not a plain name gets ``digest_name``.
    """
    parts = id_.split("/")
    named = Path(base) / digest_name(id_)
    plain = len(id_) <= 200 and all(_PLAIN_NAME.fullmatch(part) for part in parts)
    # Not a name on this system, or the folder of another id.
    if any(part in ("", ".", "..") or "\0" in part or os.path.basename(part) != part
           or re.search(r"~[0-9a-f]{32}\Z", part) for part in parts):
        return named
    if os.path.exists(named):  # in use, also when another program has made the other one since
        return named
    folder = str(base)
    for part in parts:
        path = os.path.join(folder, part)
        if not os.path.isdir(path):
            return Path(base, *parts) if plain else named
        # `ann` also finds the folder `Ann` on macOS and Windows; only the list has the real name.
        exact = _PLAIN_NAME.fullmatch(part) and not os.path.exists(os.path.join(folder, part.upper()))
        if not exact and part not in os.listdir(folder):
            return named
        folder = path
    return Path(folder)
