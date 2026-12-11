"""Concurrent requests keep one gateway prompt and one grant per approval."""

import asyncio

import pytest
from praisonaiagents import Agent
from praisonaiagents.approval.protocols import ApprovalConfig, ApprovalRequest

from praisonai_bot.gateway.exec_approval import ExecApprovalManager, Resolution
from praisonai_bot.gateway.gateway_approval import GatewayApprovalBackend


@pytest.fixture(autouse=True)
def isolated_approval_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)


class SignallingManager(ExecApprovalManager):
    def __init__(self):
        super().__init__(durable=False)
        self.registered = asyncio.Event()

    async def register(self, **kwargs):
        result = await super().register(**kwargs)
        self.registered.set()
        return result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "approved,allow_always,values,prompts,deliveries_expected",
    [
        (False, False, ("sample", "sample"), 1, 0),
        (True, False, ("sample", "sample"), 1, 1),
        (True, True, ("sample", "sample"), 1, 2),
        (True, False, ("sample", "other"), 2, 2),
    ],
)
async def test_gateway_approval_coalesces_only_pending_calls_in_one_turn(
    approved, allow_always, values, prompts, deliveries_expected, monkeypatch,
):
    manager = SignallingManager()
    backend = GatewayApprovalBackend(manager=manager, timeout=2)
    deliveries = []
    results = []

    def remember(value: str) -> str:
        """Append a synthetic value to the current unit test."""
        deliveries.append(value)
        return value

    agent = Agent(
        name="approval-test",
        instructions="Test concurrent calls locally.",
        tools=[remember],
        approval=ApprovalConfig(backend=backend, all_tools=True),
    )

    async def chat(*args, **kwargs):
        results.extend(await asyncio.gather(*(
            agent.execute_tool_async("remember", {"value": value}) for value in values
        )))
        return "Done"

    monkeypatch.setattr(agent, "_achat_impl", chat)
    turn = asyncio.create_task(agent.achat("Run the synthetic calls."))
    try:
        await asyncio.wait_for(manager.registered.wait(), timeout=2)
        pending = manager.list_pending()
        assert len(pending) == prompts
        for entry in pending:
            assert manager.resolve(entry["request_id"], Resolution(
                approved=approved, allow_always=allow_always, reason="Test decision",
            ))
        assert await asyncio.wait_for(turn, timeout=2) == "Done"
    finally:
        if not turn.done():
            turn.cancel()
            await asyncio.gather(turn, return_exceptions=True)

    assert sorted(deliveries) == sorted(values[:deliveries_expected])
    errors = [result for result in results if isinstance(result, dict)]
    assert len(errors) == 2 - deliveries_expected
    assert all(error["approval_denied"] for error in errors)
    if not approved:
        assert all("Test decision" in error["error"] for error in errors)
    assert not manager.list_pending()


@pytest.mark.asyncio
@pytest.mark.parametrize("older_core", [False, True])
async def test_unbound_gateway_requests_keep_separate_prompts(older_core, monkeypatch):
    if older_core:
        from praisonaiagents.agent import tool_execution

        monkeypatch.delattr(tool_execution, "_active_turn_cancel")
    manager = SignallingManager()
    backend = GatewayApprovalBackend(manager=manager, timeout=2)
    requests = [ApprovalRequest("remember", {"value": "sample"}, "low") for _ in range(2)]
    tasks = [asyncio.create_task(backend.request_approval(request)) for request in requests]
    try:
        await asyncio.wait_for(manager.registered.wait(), timeout=2)
        pending = manager.list_pending()
        assert len(pending) == 2
        for entry in pending:
            assert manager.resolve(entry["request_id"], Resolution(approved=True))
        assert all(decision.approved for decision in await asyncio.gather(*tasks))
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_leader", [False, True])
async def test_duplicate_cancellation_preserves_the_other_call(cancel_leader, monkeypatch):
    manager = SignallingManager()
    backend = GatewayApprovalBackend(manager=manager, timeout=2)
    agent = Agent(
        instructions="Test local gateway cancellation.",
        approval=ApprovalConfig(backend=backend, all_tools=True),
    )

    async def chat(*args, **kwargs):
        def request():
            return ApprovalRequest("remember", {"value": "sample"}, "low")

        leader = asyncio.create_task(backend.request_approval(request()))
        try:
            await asyncio.wait_for(manager.registered.wait(), timeout=2)
            follower = asyncio.create_task(backend.request_approval(request()))
            try:
                await asyncio.sleep(0)  # Let the follower reach the pending decision.
                assert len(manager.list_pending()) == 1
                cancelled = leader if cancel_leader else follower
                cancelled.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await cancelled

                if cancel_leader:
                    decision = await asyncio.wait_for(follower, timeout=2)
                    assert decision.approved is False
                else:
                    pending = manager.list_pending()
                    assert len(pending) == 1
                    assert manager.resolve(pending[0]["request_id"], Resolution(approved=True))
                    assert (await asyncio.wait_for(leader, timeout=2)).approved is True
            finally:
                follower.cancel()
                await asyncio.gather(follower, return_exceptions=True)
        finally:
            leader.cancel()
            await asyncio.gather(leader, return_exceptions=True)
        return "Done"

    monkeypatch.setattr(agent, "_achat_impl", chat)
    assert await agent.achat("Run the synthetic approvals.") == "Done"
    assert not manager.list_pending()


@pytest.mark.asyncio
async def test_failed_registration_denies_pending_duplicate(monkeypatch):
    manager = SignallingManager()
    backend = GatewayApprovalBackend(manager=manager, timeout=2)
    agent = Agent(
        instructions="Test local gateway registration errors.",
        approval=ApprovalConfig(backend=backend, all_tools=True),
    )
    fail_registration = asyncio.Event()

    async def register(**kwargs):
        manager.registered.set()
        await fail_registration.wait()
        raise RuntimeError("Test registration failure")

    async def chat(*args, **kwargs):
        leader = asyncio.create_task(
            backend.request_approval(ApprovalRequest("remember", {}, "low")),
        )
        await asyncio.wait_for(manager.registered.wait(), timeout=2)
        follower = asyncio.create_task(
            backend.request_approval(ApprovalRequest("remember", {}, "low")),
        )
        try:
            await asyncio.sleep(0)  # Let the follower wait before failing registration.
            fail_registration.set()
            with pytest.raises(RuntimeError, match="Test registration failure"):
                await leader
            assert (await asyncio.wait_for(follower, timeout=2)).approved is False
        finally:
            for task in (leader, follower):
                task.cancel()
            await asyncio.gather(leader, follower, return_exceptions=True)
        return "Done"

    monkeypatch.setattr(manager, "register", register)
    monkeypatch.setattr(agent, "_achat_impl", chat)
    assert await agent.achat("Run the synthetic approvals.") == "Done"
    assert not manager.list_pending()
