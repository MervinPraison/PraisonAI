"""Concurrent identical gated calls share one pending approval (issue #6910)."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

from praisonaiagents.approval.protocols import ApprovalDecision
from praisonaiagents.approval.registry import ApprovalRegistry


class _GatedBackend:
    """Blocks until released, counting how many prompts were raised."""

    def __init__(self, approved=True):
        self.approved = approved
        self.calls = 0
        self.lock = threading.Lock()
        self.entered = threading.Event()
        self.release = threading.Event()

    def request_approval_sync(self, request):
        with self.lock:
            self.calls += 1
        self.entered.set()
        assert self.release.wait(5)
        return ApprovalDecision(approved=self.approved, reason="human")

    async def request_approval(self, request):
        with self.lock:
            self.calls += 1
        self.entered.set()
        while not self.release.is_set():
            await asyncio.sleep(0.01)
        return ApprovalDecision(approved=self.approved, reason="human")


class _CountingRegistry(ApprovalRegistry):
    """Releases the backend once ``expected_followers`` have joined."""

    def __init__(self, backend, expected_followers):
        super().__init__()
        self.set_backend(backend)
        self._backend = backend
        self._expected = expected_followers
        self._followers = 0
        self._count_lock = threading.Lock()

    def _join_inflight(self, key):
        is_leader, pending = super()._join_inflight(key)
        if not is_leader:
            with self._count_lock:
                self._followers += 1
                if self._followers >= self._expected:
                    self._backend.release.set()
        return is_leader, pending


def _sync_burst(reg, args_list, **kwargs):
    with ThreadPoolExecutor(max_workers=len(args_list)) as pool:
        futs = [
            pool.submit(reg.approve_sync, "a", "execute_command", args, scope_id="s1", **kwargs)
            for args in args_list
        ]
        return [f.result(timeout=10) for f in futs]


def test_sync_identical_concurrent_calls_raise_one_prompt():
    backend = _GatedBackend(approved=True)
    reg = _CountingRegistry(backend, expected_followers=3)
    results = _sync_burst(reg, [{"command": "ls"}] * 4)
    assert backend.calls == 1
    assert all(d.approved for d in results)
    assert reg._inflight == {}


def test_sync_denial_is_shared_by_followers():
    backend = _GatedBackend(approved=False)
    reg = _CountingRegistry(backend, expected_followers=2)
    results = _sync_burst(reg, [{"command": "rm -rf x"}] * 3)
    assert backend.calls == 1
    assert not any(d.approved for d in results)


def test_sync_distinct_arguments_are_not_coalesced():
    backend = _GatedBackend(approved=True)
    backend.release.set()
    reg = _CountingRegistry(backend, expected_followers=99)
    results = _sync_burst(reg, [{"command": "ls"}, {"command": "pwd"}])
    assert backend.calls == 2
    assert reg._followers == 0
    assert all(d.approved for d in results)


def test_async_identical_concurrent_calls_raise_one_prompt():
    backend = _GatedBackend(approved=True)
    reg = _CountingRegistry(backend, expected_followers=2)

    async def main():
        return await asyncio.gather(*[
            reg.approve_async("a", "execute_command", {"command": "ls"}, scope_id="s1")
            for _ in range(3)
        ])

    results = asyncio.run(main())
    assert backend.calls == 1
    assert all(d.approved for d in results)
    assert reg._inflight == {}


def test_async_follower_denied_when_leader_cancelled():
    backend = _GatedBackend(approved=True)
    reg = ApprovalRegistry()
    reg.set_backend(backend)

    async def main():
        leader = asyncio.create_task(
            reg.approve_async("a", "execute_command", {"command": "ls"}, scope_id="s1")
        )
        while not backend.entered.is_set():
            await asyncio.sleep(0.01)
        follower = asyncio.create_task(
            reg.approve_async("a", "execute_command", {"command": "ls"}, scope_id="s1")
        )
        await asyncio.sleep(0)  # let the follower join the in-flight request
        leader.cancel()
        return await follower

    decision = asyncio.run(main())
    assert decision.approved is False
    assert backend.calls == 1
    assert reg._inflight == {}


def test_follower_liveness_is_checked_independently():
    backend = _GatedBackend(approved=True)
    reg = _CountingRegistry(backend, expected_followers=1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(reg.approve_sync, "a", "execute_command", {"command": "ls"}, scope_id="s1")
        assert backend.entered.wait(5)
        follower = pool.submit(
            reg.approve_sync, "a", "execute_command", {"command": "ls"},
            scope_id="s1", liveness=lambda: False,
        )
        assert leader.result(timeout=10).approved is True
        assert follower.result(timeout=10).approved is False
    assert backend.calls == 1
