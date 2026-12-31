"""After-tool callbacks get metadata from the tool call that just completed."""

import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult


@pytest.mark.asyncio
async def test_async_after_tool_observes_error_and_duration(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    observed = []

    async def lookup(fail: bool = False):
        """Return a scripted lookup outcome."""
        await asyncio.sleep(0.005)
        return {"error": "record missing"} if fail else {"value": 4}

    def record(event):
        observed.append((event.tool_error, event.execution_time_ms))
        return HookResult.allow()

    hooks = HookRegistry()
    hooks.register_function(HookEvent.AFTER_TOOL, record)
    agent = Agent(name="lookup", instructions="Look up records", hooks=hooks, tools=[lookup])
    assert await agent.execute_tool_async("lookup", {"fail": True}) == {"error": "record missing"}
    assert await agent.execute_tool_async("lookup", {"fail": False}) == {"value": 4}

    assert [error for error, _ in observed] == ["record missing", None]
    assert all(elapsed >= 1 for _, elapsed in observed)


@pytest.mark.asyncio
async def test_async_after_tool_sees_hook_registered_during_dispatch(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    hooks = HookRegistry()
    observed = []

    def record(event):
        observed.append(event.tool_output)
        return HookResult.allow()

    async def register_callback():
        """Register a result callback while the tool is running."""
        hooks.register_function(HookEvent.AFTER_TOOL, record)
        return "registered"

    agent = Agent(
        instructions="Register the callback",
        hooks=hooks,
        tools=[register_callback],
    )
    assert await agent.execute_tool_async("register_callback", {}) == "registered"
    assert observed == ["registered"]


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_after_tool_reports_a_failed_tool(monkeypatch, tmp_path, use_async):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    observed = []

    def charge(card: str):
        """Charge a card."""
        if card == "expired":
            raise RuntimeError("card declined")
        return {"error": "unknown card"} if card == "none" else {"paid": True}

    def record(event):
        observed.append(event.tool_error)
        return HookResult.allow()

    hooks = HookRegistry()
    hooks.register_function(HookEvent.AFTER_TOOL, record)
    agent = Agent(name="till", instructions="Charge cards", hooks=hooks, tools=[charge])
    for card in ("expired", "none", "valid"):
        if use_async:
            asyncio.run(agent.execute_tool_async("charge", {"card": card}))
        else:
            agent.execute_tool("charge", {"card": card})

    raised, returned, succeeded = observed
    assert "card declined" in raised
    assert (returned, succeeded) == ("unknown card", None)
