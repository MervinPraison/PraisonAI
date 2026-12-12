"""Download grants for the gateway attachment store (Issue #7363)."""

import io

import pytest

from praisonaiagents.gateway import (
    AttachmentDownloadGrantProtocol,
    AttachmentDownloadGrants,
    AttachmentGrantError,
    AttachmentRef,
    AttachmentStoreProtocol,
    DownloadGrant,
)
from praisonaiagents.errors import PraisonAIError


class _MemStore:
    def __init__(self):
        self._data = {}

    def reserve(self, filename, mime, size):
        ref_id = f"ref-{len(self._data)}"
        self._data[ref_id] = bytearray(size)
        return ref_id

    def put_chunk(self, ref_id, offset, data):
        self._data[ref_id][offset:offset + len(data)] = data

    def close(self, ref_id):
        return AttachmentRef(filename="f", mime="text/plain", size=len(self._data[ref_id]), ref_id=ref_id)

    def open(self, ref_id):
        return io.BytesIO(bytes(self._data[ref_id]))


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def setup():
    store = _MemStore()
    ref_id = store.reserve("a.txt", "text/plain", 5)
    store.put_chunk(ref_id, 0, b"hello")
    clock = _Clock()
    return store, ref_id, clock, AttachmentDownloadGrants(store, clock=clock)


def test_protocol_conformance(setup):
    store, _, _, grants = setup
    assert isinstance(store, AttachmentStoreProtocol)
    assert isinstance(grants, AttachmentDownloadGrantProtocol)
    assert issubclass(AttachmentGrantError, PraisonAIError)
    assert issubclass(AttachmentGrantError, PermissionError)


def test_grant_is_opaque_and_reader_bound(setup):
    _, ref_id, _, grants = setup
    grant = grants.mint_grant(ref_id, reader_key="conn-a", ttl=60)
    assert isinstance(grant, DownloadGrant)
    assert ref_id not in grant.ticket and len(grant.ticket) >= 32
    with grants.open_with_grant(grant.ticket, "conn-a") as stream:
        assert stream.read() == b"hello"
    with pytest.raises(AttachmentGrantError):
        grants.open_with_grant(grant.ticket, "conn-b")
    with pytest.raises(AttachmentGrantError):
        grants.open_with_grant(ref_id, "conn-a")  # ref_id alone is not a ticket
    assert grants.mint_grant(ref_id, "conn-a").ticket != grant.ticket


def test_expiry_closes_admission_but_not_inflight_read(setup):
    _, ref_id, clock, grants = setup
    grant = grants.mint_grant(ref_id, "conn-a", ttl=10)
    stream = grants.open_with_grant(grant.ticket, "conn-a")
    clock.now += 11
    with pytest.raises(AttachmentGrantError):
        grants.open_with_grant(grant.ticket, "conn-a")
    assert stream.read() == b"hello"  # admitted transfer keeps streaming
    assert grant.ticket in grants._grants  # held while a reader is in flight
    stream.close()
    stream.close()  # idempotent release
    assert grant.ticket not in grants._grants


def test_revoke_for_connection_drains_readers(setup):
    _, ref_id, _, grants = setup
    mine = grants.mint_grant(ref_id, "conn-a")
    other = grants.mint_grant(ref_id, "conn-b")
    stream = grants.open_with_grant(mine.ticket, "conn-a")
    grants.revoke_for_connection("conn-a")
    with pytest.raises(AttachmentGrantError):
        grants.open_with_grant(mine.ticket, "conn-a")
    assert stream.read() == b"hello"
    stream.close()
    assert mine.ticket not in grants._grants
    with grants.open_with_grant(other.ticket, "conn-b") as s:
        assert s.read() == b"hello"


def test_failed_store_open_releases_reader(setup):
    store, _, _, grants = setup
    grant = grants.mint_grant("missing", "conn-a")
    with pytest.raises(KeyError):
        grants.open_with_grant(grant.ticket, "conn-a")
    assert grants._grants[grant.ticket].readers == 0


@pytest.mark.parametrize("ref_id,reader,ttl", [("", "c", 1), ("r", "", 1), ("r", "c", 0), ("r", "c", -5)])
def test_mint_rejects_bad_input(setup, ref_id, reader, ttl):
    with pytest.raises(ValueError):
        setup[3].mint_grant(ref_id, reader, ttl=ttl)


def test_plain_open_still_available(setup):
    store, ref_id, _, _ = setup
    assert store.open(ref_id).read() == b"hello"
