"""Cross-platform identity resolution for agents.

W1 — Optional, opt-in mapping from ``(platform, platform_user_id)``
to a single ``unified_user_id`` so the same human is recognised across
Telegram, Discord, Slack, etc.

By default (no links registered) ``resolve()`` returns the
platform-prefixed string unchanged — no surprises, no privacy leak.

Linking is performed explicitly, typically after a DM-based pairing
flow has cryptographically verified ownership of both accounts.

Usage::

    from praisonaiagents.session.identity import InMemoryIdentityResolver

    resolver = InMemoryIdentityResolver()
    resolver.link("telegram", "12345", "alice")
    resolver.link("discord", "snowflake-1", "alice")
    assert resolver.resolve("telegram", "12345") == "alice"
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Protocol, runtime_checkable

from ..errors import PraisonAIError

logger = logging.getLogger(__name__)


class UnsupportedIdentityFormatError(ValueError, PraisonAIError):
    """Raised when an identity file uses an unrecognised format version."""


@dataclass(frozen=True)
class IdentityLink:
    """Immutable mapping from a platform-scoped user ID to a unified ID."""

    platform: str
    platform_user_id: str
    unified_user_id: str


@runtime_checkable
class IdentityResolverProtocol(Protocol):
    """Maps platform-scoped user IDs to a unified identity.

    Implementations MUST be thread-safe. Implementations SHOULD return
    ``f"{platform}:{platform_user_id}"`` for unlinked users so callers
    never need to special-case the unlinked path.
    """

    def resolve(self, platform: str, platform_user_id: str) -> str:
        """Return ``unified_user_id`` for the given platform user.

        If no link is registered, return ``f"{platform}:{platform_user_id}"``.
        """
        ...

    def link(
        self, platform: str, platform_user_id: str, unified_user_id: str
    ) -> None:
        """Register a mapping. Overwrites any existing mapping for the same
        ``(platform, platform_user_id)`` pair.
        """
        ...

    def unlink(self, platform: str, platform_user_id: str) -> None:
        """Remove a mapping. No-op when no link exists."""
        ...

    def links_for(self, unified_user_id: str) -> List[IdentityLink]:
        """Return all links pointing to the given unified ID."""
        ...


class InMemoryIdentityResolver:
    """Thread-safe in-memory ``IdentityResolverProtocol`` implementation.

    Suitable for tests and single-process deployments. Production
    deployments with multiple processes should use a persistent
    implementation backed by SQLite, Redis, or a database.
    """

    def __init__(self) -> None:
        self._links: dict[tuple[str, str], str] = {}
        self._lock = threading.RLock()

    def resolve(self, platform: str, platform_user_id: str) -> str:
        with self._lock:
            return self._links.get(
                (platform, platform_user_id),
                f"{platform}:{platform_user_id}",
            )

    def link(
        self, platform: str, platform_user_id: str, unified_user_id: str
    ) -> None:
        with self._lock:
            self._links[(platform, platform_user_id)] = unified_user_id

    def unlink(self, platform: str, platform_user_id: str) -> None:
        with self._lock:
            self._links.pop((platform, platform_user_id), None)

    def links_for(self, unified_user_id: str) -> List[IdentityLink]:
        with self._lock:
            return [
                IdentityLink(p, u, unified_user_id)
                for (p, u), uid in self._links.items()
                if uid == unified_user_id
            ]


def _default_identity_path() -> Path:
    """``$PRAISONAI_IDENTITY_PATH``, else ``identity.json`` in the PraisonAI home.

    Resolved per resolver, not at import, so ``PRAISONAI_HOME`` and an
    environment set after import are honoured. Same file as the bot's
    ``StoreBackedIdentityResolver``: ``$PRAISONAI_HOME`` or ``~/.praisonai``.
    """
    env_path = os.environ.get("PRAISONAI_IDENTITY_PATH", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    # expanduser, not Path.home(): it never raises when no home is known.
    legacy = Path(os.path.expanduser("~/.praisonai/identity.json"))
    home = os.environ.get("PRAISONAI_HOME", "").strip()
    if not home:
        return legacy
    target = Path(home).expanduser() / "identity.json"
    if not target.exists() and legacy.is_file():
        # Earlier versions ignored PRAISONAI_HOME; carry their links over
        # once instead of starting empty. The old file is left in place.
        try:
            _copy_no_clobber(legacy, target)
        except OSError as e:
            logger.warning(
                "FileIdentityResolver: could not copy %s to %s, using the old "
                "file: %s",
                legacy,
                target,
                e,
            )
            return legacy
    return target


def _copy_no_clobber(src: Path, dst: Path) -> None:
    """Copy *src* to *dst* whole, never replacing a file already at *dst*."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(dst.parent), prefix=".identity-", suffix=".tmp")
    os.close(fd)
    try:
        shutil.copy2(src, tmp)
        try:
            os.link(tmp, dst)
        except FileExistsError:
            pass  # another process created it first; keep that one
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


class FileIdentityResolver(InMemoryIdentityResolver):
    """JSON-file-backed ``IdentityResolverProtocol`` implementation.

    Loads links from disk on construction; persists on every mutation
    via atomic temp-file + ``os.replace``. Thread-safe.

    Default path: ``$PRAISONAI_IDENTITY_PATH``, else ``identity.json`` in
    ``$PRAISONAI_HOME`` or ``~/.praisonai``.

    Storage format (version 2)::

        {
          "version": 2,
          "links": {
            "[\\"telegram\\",\\"12345\\"]": "alice",
            "[\\"discord\\",\\"snowflake-1\\"]": "alice"
          }
        }

    Keys are the JSON encoding of ``[platform, platform_user_id]`` so
    either field may contain any characters (including ``::``) without
    ambiguity or collisions. The file-level ``version`` decides how
    keys decode: a legacy key can itself be a valid two-string JSON
    array, so key shape alone cannot distinguish the formats. Files
    written by older versions have no ``version`` and keys of the form
    ``"{platform}::{platform_user_id}"``; they still load as legacy
    and are rewritten as version 2 on the next mutation. Only an
    absent ``version`` means legacy: a file whose ``version`` is
    present but unrecognised (including ``null``) is neither decoded
    nor overwritten, and mutations on it raise
    ``UnsupportedIdentityFormatError`` rather
    than reporting success for a change that cannot persist.
    """

    _FORMAT_VERSION = 2

    def __init__(self, path: Optional[Path | str] = None) -> None:
        super().__init__()
        self._path: Path = Path(path) if path else _default_identity_path()
        self._unsupported_version = False
        self._unsupported_version_value: object = None
        # Last state known to be on disk, restored if a mutation is
        # rejected so in-memory links never diverge from the file.
        self._persisted_links: dict[tuple[str, str], str] = {}
        # Serialises concurrent disk writes so that two simultaneous
        # link()/unlink() calls cannot interleave their os.replace() and
        # lose the second writer's data.
        self._flush_lock = threading.Lock()
        self._load()

    @staticmethod
    def _encode_key(platform: str, platform_user_id: str) -> str:
        # JSON list, not a separator join: a platform or user ID that
        # itself contains "::" would otherwise decode to the wrong
        # pair, and ("a::b", "c") would collide with ("a", "b::c").
        return json.dumps(
            [platform, platform_user_id], ensure_ascii=False, separators=(",", ":")
        )

    @staticmethod
    def _decode_key(encoded: str, *, versioned: bool) -> Optional[tuple[str, str]]:
        if not versioned:
            # Legacy format "{platform}::{platform_user_id}", split on the
            # first separator exactly as the old resolver decoded it. A
            # legacy key may also parse as a JSON array; it must not be
            # reinterpreted as the versioned encoding.
            platform, _, user = encoded.partition("::")
            return platform, user
        try:
            parsed = json.loads(encoded)
        except json.JSONDecodeError:
            return None
        if (
            isinstance(parsed, list)
            and len(parsed) == 2
            and all(isinstance(part, str) for part in parsed)
        ):
            return parsed[0], parsed[1]
        return None

    def _load(self) -> None:
        try:
            if not self._path.exists():
                return
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
            # Only an absent version field means legacy; a present one
            # (null included) must be exactly the supported version.
            versioned = "version" in data
            version = data.get("version")
            if versioned and not (
                type(version) is int and version == self._FORMAT_VERSION
            ):
                # Written by a format this build does not understand:
                # do not guess at its keys, and do not overwrite it.
                self._unsupported_version = True
                self._unsupported_version_value = version
                logger.warning(
                    "FileIdentityResolver: unsupported format version %r in %s",
                    version,
                    self._path,
                )
                return
            links = data.get("links", {})
            if not isinstance(links, dict):
                return
            decoded = {}
            for key, value in links.items():
                if not isinstance(value, str):
                    continue
                pair = self._decode_key(key, versioned=versioned)
                if pair is not None:
                    decoded[pair] = value
            with self._lock:
                self._links = decoded
                self._persisted_links = dict(decoded)
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("FileIdentityResolver: failed to load %s: %s", self._path, e)

    def _raise_if_unsupported(self) -> None:
        if self._unsupported_version:
            # Roll back any in-memory change made before this guard ran
            # (e.g. a subclass materialising links then flushing) so a
            # rejected mutation leaves no active-but-unpersisted link.
            with self._lock:
                self._links = dict(self._persisted_links)
            raise UnsupportedIdentityFormatError(
                f"unsupported identity file format version "
                f"{self._unsupported_version_value!r} in {self._path}; "
                f"refusing to modify it"
            )

    def _flush(self) -> None:
        self._raise_if_unsupported()
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            # Hold _flush_lock for the entire write (snapshot + disk I/O) so
            # that concurrent calls always write the latest in-memory state and
            # the last os.replace() wins rather than an older snapshot.
            with self._flush_lock:
                with self._lock:
                    payload = {
                        "version": self._FORMAT_VERSION,
                        "links": {
                            self._encode_key(p, u): uid
                            for (p, u), uid in self._links.items()
                        }
                    }
                    # Keep the _lock held across the entire write operation to prevent
                    # TOCTOU race where a concurrent link() could modify _links between
                    # payload snapshot and os.replace() completion.
                    fd, tmp = tempfile.mkstemp(
                        dir=str(self._path.parent), prefix=".identity-", suffix=".tmp"
                    )
                    try:
                        with os.fdopen(fd, "w", encoding="utf-8") as f:
                            json.dump(payload, f, indent=2, ensure_ascii=False)
                            f.flush()
                            os.fsync(f.fileno())
                        os.replace(tmp, self._path)
                        self._persisted_links = dict(self._links)
                        try:
                            os.chmod(self._path, 0o600)
                        except OSError:
                            pass
                    except BaseException:
                        try:
                            os.unlink(tmp)
                        except OSError:
                            pass
                        raise
        except OSError as e:
            logger.warning("FileIdentityResolver: failed to flush %s: %s", self._path, e)

    def link(
        self, platform: str, platform_user_id: str, unified_user_id: str
    ) -> None:
        # Reject before touching memory so a failed mutation leaves
        # no in-memory change that a fresh resolver would lose.
        self._raise_if_unsupported()
        super().link(platform, platform_user_id, unified_user_id)
        self._flush()

    def unlink(self, platform: str, platform_user_id: str) -> None:
        self._raise_if_unsupported()
        super().unlink(platform, platform_user_id)
        self._flush()


__all__ = [
    "UnsupportedIdentityFormatError",
    "IdentityLink",
    "IdentityResolverProtocol",
    "InMemoryIdentityResolver",
    "FileIdentityResolver",
]
