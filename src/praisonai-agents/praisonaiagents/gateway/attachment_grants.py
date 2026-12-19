"""In-memory download grants over any attachment store (Issue #7363).

Implements :class:`~praisonaiagents.gateway.protocols.AttachmentDownloadGrantProtocol`
by wrapping an :class:`~praisonaiagents.gateway.protocols.AttachmentStoreProtocol`.
Stdlib only; durable stores may reuse it or implement the protocol directly.
"""

from __future__ import annotations

import hmac
import secrets
import threading
import time
from typing import Any, BinaryIO, Callable, Dict

from ..errors import PraisonAIError
from .protocols import AttachmentStoreProtocol, DownloadGrant


class AttachmentGrantError(PermissionError, PraisonAIError):
    """A download grant is unknown, expired, revoked or bound to another reader."""


class _Entry:
    __slots__ = ("grant", "revoked", "readers")

    def __init__(self, grant: DownloadGrant) -> None:
        self.grant = grant
        self.revoked = False
        self.readers = 0


class _GrantedStream:
    """Proxy stream that releases its reader slot exactly once on close."""

    def __init__(self, stream: BinaryIO, release: Callable[[], None]) -> None:
        self._stream = stream
        self._release = release

    def close(self) -> None:
        release, self._release = self._release, None
        try:
            self._stream.close()
        finally:
            if release is not None:
                release()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def __enter__(self) -> "_GrantedStream":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class AttachmentDownloadGrants:
    """Capability-scoped, expiring, revocable download grants for a store."""

    def __init__(
        self,
        store: AttachmentStoreProtocol,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._store = store
        self._clock = clock
        self._lock = threading.Lock()
        self._grants: Dict[str, _Entry] = {}

    def _live(self, entry: _Entry, now: float) -> bool:
        return not entry.revoked and now < entry.grant.expires_at

    def _prune(self, now: float) -> None:
        # Caller holds the lock. Dead grants stay only while readers drain.
        for ticket in [t for t, e in self._grants.items() if not self._live(e, now) and e.readers == 0]:
            del self._grants[ticket]

    def mint_grant(self, ref_id: str, reader_key: str, ttl: float = 300.0) -> DownloadGrant:
        if not ref_id or not reader_key:
            raise ValueError("ref_id and reader_key are required to mint a download grant")
        if not ttl > 0:
            raise ValueError("ttl must be a positive number of seconds")
        with self._lock:
            now = self._clock()
            self._prune(now)
            grant = DownloadGrant(secrets.token_urlsafe(32), ref_id, reader_key, now + ttl)
            self._grants[grant.ticket] = _Entry(grant)
        return grant

    def open_with_grant(self, ticket: str, reader_key: str) -> BinaryIO:
        with self._lock:
            entry = self._grants.get(ticket) if isinstance(ticket, str) else None
            if (
                entry is None
                or not isinstance(reader_key, str)
                or not hmac.compare_digest(entry.grant.reader_key.encode(), reader_key.encode())
                or not self._live(entry, self._clock())
            ):
                raise AttachmentGrantError("Invalid or expired download grant")
            entry.readers += 1
        try:
            stream = self._store.open(entry.grant.ref_id)
        except BaseException:
            self._release(ticket, entry)
            raise
        return _GrantedStream(stream, lambda: self._release(ticket, entry))  # type: ignore[return-value]

    def _release(self, ticket: str, entry: _Entry) -> None:
        with self._lock:
            entry.readers -= 1
            if entry.readers == 0 and not self._live(entry, self._clock()):
                self._grants.pop(ticket, None)

    def revoke_for_connection(self, reader_key: str) -> None:
        with self._lock:
            for entry in self._grants.values():
                if entry.grant.reader_key == reader_key:
                    entry.revoked = True
            self._prune(self._clock())
