"""Class tools use the same entry point and arguments in sync and async runs."""

import pytest

from praisonaiagents import Agent


class InventoryLookup:
    def run(self, quantity: int):
        return quantity * 2


class CrewLookup:
    name = "crew_lookup"

    def run(self, **kwargs):
        pytest.fail("CrewAI tools dispatch to _run")

    def _run(self, quantity: int):
        return quantity * 2


class AsyncLookup:
    async def run(self, quantity: int):
        return quantity * 2


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool, name", [(InventoryLookup, "InventoryLookup"), (CrewLookup, "crew_lookup")])
async def test_class_tools_dispatch_to_the_same_method(tool, name):
    agent = Agent(name="lookup", instructions="Check stock", tools=[tool], output="silent")
    arguments = {"quantity": "3", "unused": "ignore"}
    assert agent.execute_tool(name, arguments) == 6
    assert await agent.execute_tool_async(name, arguments) == 6


@pytest.mark.asyncio
async def test_async_dispatch_awaits_the_class_tool_method():
    agent = Agent(name="lookup", instructions="Check stock", tools=[AsyncLookup], output="silent")
    assert await agent.execute_tool_async("AsyncLookup", {"quantity": "3"}) == 6


@pytest.mark.asyncio
async def test_achat_sends_the_class_tool_result_to_the_model():
    from praisonaiagents.model_harness import ScriptedModel

    model = ScriptedModel([ScriptedModel.tool_call("crew_lookup", {"quantity": "3"}), "done"])
    agent = Agent(
        name="lookup", instructions="Check stock", tools=[CrewLookup], llm=model, output="silent"
    )
    await agent.achat("Check three items")
    results = [m["content"] for m in model.requests[1].messages if m["role"] == "tool"]
    assert results == ["6"]
