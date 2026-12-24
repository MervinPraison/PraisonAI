"""Tests for durable gateway approvals (persistence + rehydration).

Verifies that:
  - pending approvals persisted to an ``ApprovalStoreProtocol`` store survive a
    simulated restart and are rehydrated on boot;
  - ``allow_always`` grants persisted to a durable allowlist survive a restart;
  - the default in-memory path is unchanged when no store is configured.
"""

import asyncio

import pytest

from praisonai_bot.bots import ApprovalStore
from praisonai_bot.gateway.exec_approval import (
    ExecApprovalManager,
    PermissionAllowlist,
    Resolution,
    ScopedAllowlistStore,
)


@pytest.mark.parametrize("setting", [None, "1"], ids=["unset", "opted-in"])
def test_revoked_grant_stays_revoked_after_restart(tmp_path, monkeypatch, setting):
    """Restarting, or changing where approvals are saved, never restores a grant."""
    from praisonai_bot.gateway import exec_approval as ea

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    if setting is None:
        monkeypatch.delenv("PRAISONAI_GATEWAY_DURABLE_APPROVALS", raising=False)
    else:
        monkeypatch.setenv("PRAISONAI_GATEWAY_DURABLE_APPROVALS", setting)

    def start():
        monkeypatch.setattr(ea, "_default_manager", None)
        return ea.get_default_exec_approval_manager().allowlist

    grant = {"agent_id": "agent-1", "tool_name": "deploy"}
    # A grant left over from the other setting's file.
    ScopedAllowlistStore(path=tmp_path / "state" / (
        "approval_allowlist.json" if setting is None else "gateway/approvals.sqlite"
    )).add(**grant)

    start().add_scoped(**grant)
    assert start().allows(**grant)
    assert start().revoke_scoped(**grant)
    assert not start().allows(**grant)


def test_pending_approvals_are_saved_only_when_opted_in(tmp_path, monkeypatch):
    """Tool arguments reach the disk only after an explicit opt-in."""
    from praisonai_bot.gateway import exec_approval as ea

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("PRAISONAI_GATEWAY_DURABLE_APPROVALS", raising=False)
    monkeypatch.setattr(ea, "_default_manager", None)
    assert ea.get_default_exec_approval_manager()._store is None

    monkeypatch.setenv("PRAISONAI_GATEWAY_DURABLE_APPROVALS", "1")
    monkeypatch.setattr(ea, "_default_manager", None)
    assert ea.get_default_exec_approval_manager()._store is not None


def test_allowlist_in_memory_default(tmp_path):
    """With durable=False the allowlist is in-memory only (no file created)."""
    al = PermissionAllowlist(durable=False)
    al.add("shell_exec")
    assert "shell_exec" in al
    assert not list(tmp_path.iterdir())


def test_allowlist_persists_and_reloads(tmp_path):
    """allow_always grants survive a restart via the durable allowlist file."""
    path = tmp_path / "allow.sqlite"
    al = PermissionAllowlist(path=path)
    al.add("shell_exec")
    assert path.exists()

    # Simulate restart: new instance reloads from disk.
    al2 = PermissionAllowlist(path=path)
    assert "shell_exec" in al2
    assert al2.list() == ["shell_exec"]

    assert al2.remove("shell_exec") is True
    al3 = PermissionAllowlist(path=path)
    assert "shell_exec" not in al3


def test_register_persists_to_store(tmp_path):
    """register() writes the pending approval to the durable store."""
    store = ApprovalStore(path=tmp_path / "approvals.sqlite")
    mgr = ExecApprovalManager(
        ttl=300, store=store, allowlist_path=tmp_path / "allow.sqlite"
    )

    async def go():
        rid, _future = await mgr.register(
            tool_name="shell_exec",
            arguments={"cmd": "ls"},
            agent_name="agent-1",
        )
        return rid

    rid = asyncio.run(go())
    assert store.pending_count() == 1
    row = store.get(rid)
    assert row is not None
    assert row["status"] == "pending"


def test_rehydrate_reloads_pending_after_restart(tmp_path):
    """A fresh manager rehydrates pending approvals from the store."""
    store = ApprovalStore(path=tmp_path / "approvals.sqlite")

    async def register_only():
        mgr = ExecApprovalManager(
            ttl=300, store=store, allowlist_path=tmp_path / "allow.sqlite"
        )
        rid, _ = await mgr.register(
            tool_name="deploy",
            arguments={"env": "prod"},
            agent_name="deployer",
        )
        return rid

    rid = asyncio.run(register_only())

    # Simulate restart: brand-new manager, same store.
    async def restart_and_rehydrate():
        mgr2 = ExecApprovalManager(
            ttl=300, store=store, allowlist_path=tmp_path / "allow.sqlite"
        )
        count = await mgr2.rehydrate()
        return count, mgr2

    count, mgr2 = asyncio.run(restart_and_rehydrate())
    assert count == 1
    pending = mgr2.list_pending()
    assert len(pending) == 1
    assert pending[0]["request_id"] == rid
    assert pending[0]["tool_name"] == "deploy"


def test_resolve_records_audit_and_removes_pending(tmp_path):
    """resolve() clears the pending row and records the decision durably."""
    store = ApprovalStore(path=tmp_path / "approvals.sqlite")
    mgr = ExecApprovalManager(
        ttl=300, store=store, allowlist_path=tmp_path / "allow.sqlite"
    )

    async def go():
        rid, future = await mgr.register(
            tool_name="shell_exec",
            arguments={"cmd": "rm -rf /tmp/x"},
        )
        mgr.resolve(rid, Resolution(approved=True, reason="ok"))
        # Wait for the scheduled durable-resolve task to complete instead of a
        # fixed sleep (poll the store's pending count with a bounded timeout).
        for _ in range(100):
            if store.pending_count() == 0:
                break
            await asyncio.sleep(0.01)
        return rid, await future

    rid, resolution = asyncio.run(go())
    assert resolution.approved is True
    assert store.pending_count() == 0
    row = store.get(rid)
    assert row is not None
    assert row["status"] == "approved"


def test_no_store_is_in_memory_only():
    """Without a store the manager behaves exactly as before."""
    mgr = ExecApprovalManager(ttl=300, durable=False)

    async def go():
        rid, future = await mgr.register(tool_name="t", arguments={})
        assert mgr.list_pending()[0]["request_id"] == rid
        mgr.resolve(rid, Resolution(approved=False))
        return await future

    res = asyncio.run(go())
    assert res.approved is False
    assert asyncio.run(mgr.rehydrate()) == 0


def test_rehydrate_preserves_original_expiry(tmp_path):
    """Rehydrated entries keep the original deadline, not a fresh TTL."""
    store = ApprovalStore(path=tmp_path / "approvals.sqlite")

    async def register_only():
        mgr = ExecApprovalManager(
            ttl=300, store=store, allowlist_path=tmp_path / "allow.sqlite"
        )
        rid, _ = await mgr.register(tool_name="deploy", arguments={})
        return rid

    rid = asyncio.run(register_only())
    original_expires = store.get(rid)["expires_at"]

    async def restart_and_rehydrate():
        mgr2 = ExecApprovalManager(
            ttl=300, store=store, allowlist_path=tmp_path / "allow.sqlite"
        )
        await mgr2.rehydrate()
        return mgr2.get_pending(rid)

    req = asyncio.run(restart_and_rehydrate())
    assert req is not None
    # created_at derived from stored expiry keeps the in-memory TTL aligned.
    assert abs((req.created_at + 300) - original_expires) < 1.0


def test_prune_marks_store_row_expired(tmp_path):
    """An in-memory prune marks the durable row 'expired' for the audit trail."""
    store = ApprovalStore(path=tmp_path / "approvals.sqlite")
    # ttl=0 so the entry is immediately expired on the next prune, regardless
    # of wall-clock timing (robust under any test event loop).
    mgr = ExecApprovalManager(
        ttl=0, store=store, allowlist_path=tmp_path / "allow.sqlite"
    )

    async def go():
        rid, _ = await mgr.register(tool_name="deploy", arguments={})
        # Trigger a prune via a query; expiry write is scheduled on the loop.
        assert mgr.list_pending() == []  # entry pruned
        # Await the scheduled durable-expiry task(s) so the assertion is
        # deterministic rather than timing-dependent.
        assert mgr._bg_tasks, "prune should schedule a durable expiry task"
        await asyncio.gather(*list(mgr._bg_tasks), return_exceptions=True)
        return store.get(rid)

    row = asyncio.run(go())
    assert row is not None
    assert row["status"] == "expired"


def test_resolver_identity_recorded_in_audit_trail(tmp_path):
    """resolve() records the resolving principal on the durable audit row."""
    store = ApprovalStore(path=tmp_path / "approvals.sqlite")
    mgr = ExecApprovalManager(
        ttl=300, store=store, allowlist_path=tmp_path / "allow.sqlite"
    )

    async def go():
        rid, future = await mgr.register(tool_name="shell_exec", arguments={})
        mgr.resolve(rid, Resolution(approved=True, resolver="operator:alice"))
        for _ in range(100):
            if store.pending_count() == 0:
                break
            await asyncio.sleep(0.01)
        return rid, await future

    rid, _ = asyncio.run(go())
    row = store.get(rid)
    assert row is not None
    assert row["approver"] == "operator:alice"


def test_resolver_identity_defaults_to_gateway(tmp_path):
    """No resolver keeps today's anonymous ``gateway`` attribution."""
    store = ApprovalStore(path=tmp_path / "approvals.sqlite")
    mgr = ExecApprovalManager(
        ttl=300, store=store, allowlist_path=tmp_path / "allow.sqlite"
    )

    async def go():
        rid, future = await mgr.register(tool_name="shell_exec", arguments={})
        mgr.resolve(rid, Resolution(approved=True))
        for _ in range(100):
            if store.pending_count() == 0:
                break
            await asyncio.sleep(0.01)
        return rid, await future

    rid, _ = asyncio.run(go())
    assert store.get(rid)["approver"] == "gateway"


def test_authorized_reviewer_binding_rejects_other_operator(tmp_path):
    """A bound request cannot be resolved by an unauthorised operator."""
    mgr = ExecApprovalManager(ttl=300, durable=False)

    async def go():
        rid, future = await mgr.register(
            tool_name="deploy",
            arguments={},
            authorized_reviewers=["operator:alice"],
        )
        # Wrong operator is rejected and the request stays pending.
        assert mgr.resolve(rid, Resolution(approved=True, resolver="operator:bob")) is False
        assert mgr.get_pending(rid) is not None
        # Authorised operator resolves (first-answer-wins preserved).
        assert mgr.resolve(rid, Resolution(approved=True, resolver="operator:alice")) is True
        return await future

    res = asyncio.run(go())
    assert res.approved is True


def test_system_resolution_bypasses_custody(tmp_path):
    """Timeout/cancel terminal decisions settle even a custody-bound request."""
    mgr = ExecApprovalManager(ttl=300, durable=False)

    async def go():
        rid, future = await mgr.register(
            tool_name="deploy",
            arguments={},
            authorized_reviewers=["operator:alice"],
        )
        assert mgr.resolve(
            rid,
            Resolution(approved=False, reason="timeout", resolver="gateway:timeout"),
            system=True,
        ) is True
        assert mgr.get_pending(rid) is None
        return await future

    res = asyncio.run(go())
    assert res.approved is False
    assert res.reason == "timeout"


def test_unbound_request_resolvable_by_anyone(tmp_path):
    """Without a reviewer binding any resolver may resolve (legacy behaviour)."""
    mgr = ExecApprovalManager(ttl=300, durable=False)

    async def go():
        rid, future = await mgr.register(tool_name="deploy", arguments={})
        assert mgr.resolve(rid, Resolution(approved=True, resolver="operator:bob")) is True
        return await future

    assert asyncio.run(go()).approved is True


def test_list_pending_scoped_to_authorized_reviewers():
    """A custody-bound request is only listed for its reviewers (no leak)."""
    mgr = ExecApprovalManager(ttl=300, durable=False)

    async def go():
        bound, _ = await mgr.register(
            tool_name="deploy",
            arguments={"secret": "x"},
            authorized_reviewers=["operator:alice"],
        )
        open_, _ = await mgr.register(tool_name="read_file", arguments={})
        return bound, open_

    bound, open_ = asyncio.run(go())
    ids = lambda who: {p["request_id"] for p in mgr.list_pending(visible_to=who)}
    assert ids("operator:alice") == {bound, open_}
    assert ids("operator:bob") == {open_}
    # Unscoped listing keeps legacy behaviour.
    assert {p["request_id"] for p in mgr.list_pending()} == {bound, open_}


def test_authorized_reviewers_survive_restart(tmp_path):
    """Per-request custody binding is durable across a rehydrate."""
    store = ApprovalStore(path=tmp_path / "approvals.sqlite")
    allow_path = tmp_path / "allow.sqlite"

    async def register_only():
        mgr = ExecApprovalManager(ttl=300, store=store, allowlist_path=allow_path)
        rid, _ = await mgr.register(
            tool_name="deploy",
            arguments={},
            authorized_reviewers=["operator:alice"],
        )
        return rid

    rid = asyncio.run(register_only())

    async def restart_and_check():
        mgr2 = ExecApprovalManager(ttl=300, store=store, allowlist_path=allow_path)
        await mgr2.rehydrate()
        req = mgr2.get_pending(rid)
        # Wrong operator still rejected after restart.
        assert mgr2.resolve(rid, Resolution(approved=True, resolver="operator:bob")) is False
        assert mgr2.resolve(rid, Resolution(approved=True, resolver="operator:alice")) is True
        return req

    req = asyncio.run(restart_and_check())
    assert req is not None
    assert req.authorized_reviewers == frozenset({"operator:alice"})


def test_allow_always_grant_persists_across_manager_restart(tmp_path):
    """allow_always via resolve() persists and short-circuits after restart."""
    store = ApprovalStore(path=tmp_path / "approvals.sqlite")
    allow_path = tmp_path / "allow.sqlite"

    async def grant():
        mgr = ExecApprovalManager(
            ttl=300, store=store, allowlist_path=allow_path
        )
        rid, future = await mgr.register(tool_name="safe_tool", arguments={})
        # scope_to_agent=False grants globally (any agent), matching the
        # legacy "allow-always for this tool everywhere" behaviour.
        mgr.resolve(
            rid,
            Resolution(approved=True, allow_always=True, scope_to_agent=False),
        )
        await future

    asyncio.run(grant())
    assert allow_path.exists()

    async def restart_fast_path():
        mgr2 = ExecApprovalManager(
            ttl=300, store=store, allowlist_path=allow_path
        )
        rid, future = await mgr2.register(tool_name="safe_tool", arguments={})
        return rid, await future

    rid, res = asyncio.run(restart_fast_path())
    assert rid == "auto"
    assert res.approved is True


def test_gateway_backend_forwards_authorized_reviewers(tmp_path):
    """The production backend must bind per-request reviewer custody.

    Regression guard: ``GatewayApprovalBackend`` previously dropped
    ``ApprovalRequest.authorized_reviewers`` on the way to ``register()``,
    leaving every request unbound. This verifies the custody set reaches the
    manager so an unauthorised operator is rejected end-to-end.
    """
    from praisonaiagents.approval.protocols import ApprovalRequest
    from praisonai_bot.gateway.gateway_approval import GatewayApprovalBackend

    mgr = ExecApprovalManager(ttl=300, allowlist_path=tmp_path / "allow.sqlite")
    backend = GatewayApprovalBackend(manager=mgr, timeout=5)

    async def go():
        request = ApprovalRequest(
            tool_name="deploy",
            arguments={"target": "prod"},
            risk_level="high",
            agent_name="deployer",
            authorized_reviewers=["operator:alice"],
        )
        task = asyncio.create_task(backend.request_approval(request))
        # Let the backend register the pending request.
        await asyncio.sleep(0)
        pending = mgr.list_pending()
        assert len(pending) == 1
        rid = pending[0]["request_id"]

        # The bound pending request carries the custody set.
        req = mgr.get_pending(rid)
        assert req is not None
        assert req.authorized_reviewers == frozenset({"operator:alice"})

        # An unauthorised operator cannot resolve it.
        assert mgr.resolve(
            rid, Resolution(approved=True, resolver="operator:bob")
        ) is False
        # The authorised operator can, completing the awaited request.
        assert mgr.resolve(
            rid, Resolution(approved=True, resolver="operator:alice")
        ) is True
        decision = await task
        assert decision.approved is True

    asyncio.run(go())


def test_timeout_settles_durable_row(tmp_path):
    """A timed-out approval is durably terminal instead of left pending."""
    from praisonaiagents.approval.protocols import ApprovalRequest
    from praisonai_bot.gateway.gateway_approval import GatewayApprovalBackend

    store = ApprovalStore(path=tmp_path / "approvals.sqlite")
    mgr = ExecApprovalManager(
        ttl=300, store=store, allowlist_path=tmp_path / "allow.sqlite"
    )
    backend = GatewayApprovalBackend(manager=mgr, timeout=0.2)

    async def go():
        task = asyncio.create_task(
            backend.request_approval(
                ApprovalRequest(tool_name="rm", arguments={}, risk_level="high")
            )
        )
        pending = []
        for _ in range(100):
            pending = mgr.list_pending()
            if pending:
                break
            await asyncio.sleep(0.01)
        rid = pending[0]["request_id"]
        decision = await task
        for _ in range(100):
            if store.pending_count() == 0:
                break
            await asyncio.sleep(0.01)
        return rid, decision

    rid, decision = asyncio.run(go())
    assert decision.approved is False
    assert decision.approver == "gateway:timeout"
    assert store.pending_count() == 0
    assert store.get(rid)["status"] == "denied"


def test_cancellation_settles_durable_row(tmp_path):
    """A cancelled approval is durably terminal instead of left pending."""
    from praisonaiagents.approval.protocols import ApprovalRequest
    from praisonai_bot.gateway.gateway_approval import GatewayApprovalBackend

    store = ApprovalStore(path=tmp_path / "approvals.sqlite")
    mgr = ExecApprovalManager(
        ttl=300, store=store, allowlist_path=tmp_path / "allow.sqlite"
    )
    backend = GatewayApprovalBackend(manager=mgr, timeout=5)

    async def go():
        task = asyncio.create_task(
            backend.request_approval(
                ApprovalRequest(tool_name="rm", arguments={}, risk_level="high")
            )
        )
        pending = []
        for _ in range(100):
            pending = mgr.list_pending()
            if pending:
                break
            await asyncio.sleep(0.01)
        rid = pending[0]["request_id"]
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        for _ in range(100):
            if store.pending_count() == 0:
                break
            await asyncio.sleep(0.01)
        return rid

    rid = asyncio.run(go())
    assert store.pending_count() == 0
    assert store.get(rid)["status"] == "denied"


@pytest.mark.parametrize("bridge_timeout", [None, 0.2], ids=["own-timeout", "cancelled"])
def test_unanswered_approval_is_settled_before_the_loop_closes(tmp_path, bridge_timeout):
    """A sync agent asks on a loop that closes at once; the denial is still saved."""
    from praisonaiagents.approval.protocols import ApprovalRequest
    from praisonaiagents.approval.utils import run_coroutine_safely
    from praisonai_bot.gateway.gateway_approval import GatewayApprovalBackend

    class SlowStore(ApprovalStore):
        async def resolve(self, *args, **kwargs):
            await asyncio.sleep(0.05)
            return await super().resolve(*args, **kwargs)

    store = SlowStore(path=tmp_path / "approvals.sqlite")
    mgr = ExecApprovalManager(
        ttl=300, store=store, allowlist_path=tmp_path / "allow.sqlite"
    )
    backend = GatewayApprovalBackend(manager=mgr, timeout=5 if bridge_timeout else 0.05)
    ask = backend.request_approval(
        ApprovalRequest(tool_name="rm", arguments={}, risk_level="high")
    )
    if bridge_timeout:
        with pytest.raises((TimeoutError, asyncio.TimeoutError)):
            run_coroutine_safely(ask, timeout=bridge_timeout)
    else:
        assert run_coroutine_safely(ask).approved is False
    assert store.size() == 1
    assert store.pending_count() == 0


def test_cancellation_while_saving_settles_durable_row(tmp_path):
    """A turn cancelled before its approval is saved leaves nothing pending."""
    from praisonaiagents.approval.protocols import ApprovalRequest
    from praisonai_bot.gateway.gateway_approval import GatewayApprovalBackend

    saving = asyncio.Event()

    class SlowStore(ApprovalStore):
        async def persist(self, *args, **kwargs):
            saving.set()
            await asyncio.sleep(0.05)
            await super().persist(*args, **kwargs)

    store = SlowStore(path=tmp_path / "approvals.sqlite")
    mgr = ExecApprovalManager(
        ttl=300, store=store, allowlist_path=tmp_path / "allow.sqlite"
    )
    backend = GatewayApprovalBackend(manager=mgr, timeout=5)

    async def go():
        task = asyncio.create_task(
            backend.request_approval(
                ApprovalRequest(tool_name="rm", arguments={}, risk_level="high")
            )
        )
        await saving.wait()
        rid = mgr.list_pending()[0]["request_id"]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        for _ in range(100):
            if (store.get(rid) or {}).get("status") == "denied":
                break
            await asyncio.sleep(0.01)
        return rid

    rid = asyncio.run(go())
    assert mgr.list_pending() == []
    assert store.get(rid)["status"] == "denied"


def test_allowlist_hot_path_enforces_grant_ttl(tmp_path, monkeypatch):
    """An allow-always grant expires in memory without a process restart."""
    import time as _time

    from praisonai_bot.gateway.exec_approval import ScopedAllowlistStore

    store = ScopedAllowlistStore(path=tmp_path / "allow.sqlite", ttl_seconds=60)
    al = PermissionAllowlist(store=store)
    al.add_scoped(agent_id="a1", tool_name="shell_exec", arg_signature="sig")
    assert al.allows(agent_id="a1", tool_name="shell_exec", arg_signature="sig")

    now = _time.time()
    monkeypatch.setattr(_time, "time", lambda: now + 61)
    assert not al.allows(agent_id="a1", tool_name="shell_exec", arg_signature="sig")
    assert al.list_scoped() == []


def test_allowlist_in_memory_grant_ttl(monkeypatch):
    """Non-durable grants honour the default 90-day cap too."""
    import time as _time

    al = PermissionAllowlist(durable=False)
    al.add("shell_exec")
    assert "shell_exec" in al
    now = _time.time()
    monkeypatch.setattr(_time, "time", lambda: now + 91 * 86400)
    assert "shell_exec" not in al
    assert al.list() == []


def test_allowlist_rehydrate_keeps_original_grant_age(tmp_path, monkeypatch):
    """Rehydrated grants keep their persisted created_at, not restart time."""
    import time as _time

    from praisonai_bot.gateway.exec_approval import ScopedAllowlistStore

    path = tmp_path / "allow.sqlite"
    PermissionAllowlist(store=ScopedAllowlistStore(path=path, ttl_seconds=60)).add(
        "shell_exec"
    )
    now = _time.time()
    monkeypatch.setattr(_time, "time", lambda: now + 30)
    al = PermissionAllowlist(store=ScopedAllowlistStore(path=path, ttl_seconds=60))
    assert "shell_exec" in al
    monkeypatch.setattr(_time, "time", lambda: now + 61)
    assert "shell_exec" not in al
