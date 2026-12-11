"""Gateway approvals routed to the lineage audience, custody re-checked at decision."""

import asyncio

from praisonaiagents.approval.audience import LineageAudienceAdapter
from praisonaiagents.approval.protocols import ApprovalRequest

from praisonai_bot.gateway.exec_approval import ExecApprovalManager, Resolution
from praisonai_bot.gateway.gateway_approval import GatewayApprovalBackend


def _setup(owners):
    adapter = LineageAudienceAdapter(
        parent_of=lambda sid: "root" if sid == "sub" else None,
        owners_of=lambda sid: owners.get(sid, []),
    )
    mgr = ExecApprovalManager(ttl=300, durable=False)
    return mgr, GatewayApprovalBackend(manager=mgr, timeout=5, audience=adapter)


def _request(session_id="sub", **kw):
    return ApprovalRequest(
        tool_name="deploy", arguments={}, risk_level="high",
        agent_name="worker", session_id=session_id, **kw,
    )


def test_sub_agent_request_bound_to_originating_owner():
    owners = {"root": ["operator:alice"]}
    mgr, backend = _setup(owners)

    async def go():
        task = asyncio.create_task(backend.request_approval(_request()))
        await asyncio.sleep(0)
        rid = mgr.list_pending()[0]["request_id"]
        assert mgr.get_pending(rid).authorized_reviewers == frozenset({"operator:alice"})
        assert mgr.resolve(rid, Resolution(approved=True, resolver="operator:bob")) is False
        assert mgr.resolve(rid, Resolution(approved=True, resolver="operator:alice")) is True
        return await task

    assert asyncio.run(go()).approved is True


def test_custody_change_rejects_former_owner_at_decision():
    owners = {"root": ["operator:alice", "operator:carol"]}
    mgr, backend = _setup(owners)

    async def go():
        task = asyncio.create_task(backend.request_approval(_request()))
        await asyncio.sleep(0)
        rid = mgr.list_pending()[0]["request_id"]
        owners["root"] = ["operator:carol"]  # alice loses custody while pending
        assert mgr.resolve(rid, Resolution(approved=True, resolver="operator:alice")) is False
        assert mgr.get_pending(rid) is not None
        assert mgr.resolve(rid, Resolution(approved=False, resolver="operator:carol")) is True
        return await task

    assert asyncio.run(go()).approved is False


def test_empty_audience_fails_closed():
    mgr, backend = _setup({})
    decision = asyncio.run(backend.request_approval(_request()))
    assert decision.approved is False
    assert mgr.list_pending() == []


def test_explicit_reviewers_and_unbound_requests_unchanged():
    mgr, backend = _setup({"root": ["operator:alice"]})

    async def go():
        explicit = asyncio.create_task(
            backend.request_approval(_request(authorized_reviewers=["operator:dave"]))
        )
        no_session = asyncio.create_task(backend.request_approval(_request(session_id=None)))
        await asyncio.sleep(0)
        by_reviewers = {
            p["request_id"]: mgr.get_pending(p["request_id"]).authorized_reviewers
            for p in mgr.list_pending()
        }
        for rid, reviewers in by_reviewers.items():
            resolver = "operator:dave" if reviewers else "anyone"
            assert mgr.resolve(rid, Resolution(approved=True, resolver=resolver)) is True
        assert sorted(map(bool, by_reviewers.values())) == [False, True]
        return await explicit, await no_session

    a, b = asyncio.run(go())
    assert a.approved and b.approved


def test_custody_check_error_fails_closed():
    mgr = ExecApprovalManager(ttl=300, durable=False)

    def broken(resolver):
        raise RuntimeError("identity service down")

    async def go():
        rid, _ = await mgr.register(tool_name="deploy", arguments={}, custody_check=broken)
        assert mgr.resolve(rid, Resolution(approved=True, resolver="operator:alice")) is False
        assert mgr.get_pending(rid) is not None

    asyncio.run(go())
