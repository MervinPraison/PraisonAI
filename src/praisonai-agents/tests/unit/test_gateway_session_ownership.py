"""Unit tests for the conversation-ownership lease contract (Issue #7125).

Covers ``SessionOwnershipProtocol``, ``OwnershipLease``, ``OwnershipLostError``
and the in-process ``LocalSessionOwnership`` default: election, sticky owner
lookup, renewal, drain hand-off, fenced takeover after expiry, and
identity-checked release. A fake clock keeps every test deterministic.
"""

import asyncio

import pytest

from praisonaiagents.errors import PraisonAIError
from praisonaiagents.gateway import (
    LocalSessionOwnership,
    OwnershipLease,
    OwnershipLostError,
    SessionOwnershipProtocol,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _run(coro):
    return asyncio.run(coro)


def test_protocol_conformance_and_error_base():
    assert isinstance(LocalSessionOwnership(), SessionOwnershipProtocol)
    assert issubclass(OwnershipLostError, PraisonAIError)
    assert issubclass(OwnershipLostError, RuntimeError)


def test_claim_elects_owner_when_free():
    clock = FakeClock()
    own = LocalSessionOwnership(clock=clock)

    async def run():
        assert await own.owner_of("s") is None
        lease = await own.claim("s", owner_id="r1", ttl=60)
        assert lease == OwnershipLease("s", "r1", 1, 1060.0)
        assert await own.owner_of("s") == lease

    _run(run())


def test_claim_by_other_returns_current_owner_for_sticky_routing():
    own = LocalSessionOwnership(clock=FakeClock())

    async def run():
        first = await own.claim("s", owner_id="r1", ttl=60)
        seen = await own.claim("s", owner_id="r2", ttl=60)
        assert seen == first
        assert seen.owner_id == "r1"

    _run(run())


def test_reclaim_by_owner_keeps_fence_and_refreshes_expiry():
    clock = FakeClock()
    own = LocalSessionOwnership(clock=clock)

    async def run():
        first = await own.claim("s", owner_id="r1", ttl=60)
        clock.now += 30
        again = await own.claim("s", owner_id="r1", ttl=60)
        assert again.fence == first.fence
        assert again.expires_at == clock.now + 60

    _run(run())


def test_renew_extends_current_lease():
    clock = FakeClock()
    own = LocalSessionOwnership(clock=clock)

    async def run():
        lease = await own.claim("s", owner_id="r1", ttl=60)
        clock.now += 50
        renewed = await own.renew(lease)
        assert renewed.fence == lease.fence
        assert renewed.expires_at == clock.now + 60
        # The old value-equal token for the same fence is still accepted.
        await own.renew(lease)

    _run(run())


def test_fenced_takeover_after_owner_dies():
    clock = FakeClock()
    own = LocalSessionOwnership(clock=clock)

    async def run():
        dead = await own.claim("s", owner_id="r1", ttl=10)
        clock.now += 11  # r1 stopped renewing
        assert await own.owner_of("s") is None
        new = await own.claim("s", owner_id="r2", ttl=10)
        assert new.owner_id == "r2"
        assert new.fence > dead.fence
        # The superseded owner's late renew (and writes) are rejected.
        with pytest.raises(OwnershipLostError):
            await own.renew(dead)
        with pytest.raises(OwnershipLostError):
            await own.handoff(dead, to_owner="r3")

    _run(run())


def test_expired_lease_cannot_renew_even_without_a_new_claimant():
    clock = FakeClock()
    own = LocalSessionOwnership(clock=clock)

    async def run():
        lease = await own.claim("s", owner_id="r1", ttl=10)
        clock.now += 10
        with pytest.raises(OwnershipLostError):
            await own.renew(lease)
        # Re-claiming after expiry issues a higher fence.
        again = await own.claim("s", owner_id="r1", ttl=10)
        assert again.fence == lease.fence + 1

    _run(run())


def test_handoff_transfers_to_successor_with_higher_fence():
    clock = FakeClock()
    own = LocalSessionOwnership(clock=clock)

    async def run():
        lease = await own.claim("s", owner_id="r1", ttl=60)
        succ = await own.handoff(lease, to_owner="r2")
        assert succ.owner_id == "r2"
        assert succ.fence == lease.fence + 1
        assert succ.expires_at == clock.now + 60
        assert await own.owner_of("s") == succ
        with pytest.raises(OwnershipLostError):
            await own.renew(lease)
        # The draining owner's release must not drop the successor's lease.
        await own.release(lease)
        assert await own.owner_of("s") == succ

    _run(run())


def test_release_is_identity_checked_and_idempotent():
    own = LocalSessionOwnership(clock=FakeClock())

    async def run():
        lease = await own.claim("s", owner_id="r1", ttl=60)
        await own.release(OwnershipLease("s", "r2", lease.fence, lease.expires_at))
        assert await own.owner_of("s") == lease
        await own.release(lease)
        await own.release(lease)
        assert await own.owner_of("s") is None
        # Fences never go backwards after release.
        again = await own.claim("s", owner_id="r2", ttl=60)
        assert again.fence == lease.fence + 1

    _run(run())


def test_sessions_are_independent():
    own = LocalSessionOwnership(clock=FakeClock())

    async def run():
        a = await own.claim("a", owner_id="r1", ttl=60)
        b = await own.claim("b", owner_id="r2", ttl=60)
        assert (a.owner_id, a.fence) == ("r1", 1)
        assert (b.owner_id, b.fence) == ("r2", 1)

    _run(run())


@pytest.mark.parametrize("ttl", [0, -1, float("nan"), float("inf"), "60"])
def test_claim_rejects_invalid_ttl(ttl):
    own = LocalSessionOwnership(clock=FakeClock())
    with pytest.raises(ValueError):
        _run(own.claim("s", owner_id="r1", ttl=ttl))
