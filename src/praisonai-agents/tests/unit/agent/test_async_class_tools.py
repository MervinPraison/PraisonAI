"""Class tools use the same entry point and arguments in sync and async runs."""

from uuid import UUID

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
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("provided", [False, True])
async def test_class_tools_receive_typed_retry_keys(mode, provided):
    keys = []

    class Lookup:
        def run(self, idempotency_key: UUID | None = None):
            keys.append(idempotency_key)
            return "found"

    agent = Agent(instructions="Check stock", tools=[Lookup], output="silent")
    caller_key = UUID("2975124d-0190-4178-a68f-86ae68ced753")
    arguments = {"idempotency_key": str(caller_key)} if provided else {}
    if mode == "sync":
        result = agent.execute_tool("Lookup", arguments)
    else:
        result = await agent.execute_tool_async("Lookup", arguments)

    assert result == "found"
    key, = keys
    assert isinstance(key, UUID)
    if provided:
        assert key == caller_key


@pytest.mark.asyncio
async def test_async_dispatch_awaits_the_class_tool_method():
    agent = Agent(name="lookup", instructions="Check stock", tools=[AsyncLookup], output="silent")
    assert await agent.execute_tool_async("AsyncLookup", {"quantity": "3"}) == 6


@pytest.mark.asyncio
async def test_class_tool_forwards_extra_keywords_to_run():
    class FlexibleLookup:
        def run(self, **kwargs):
            return kwargs["sku"]

    agent = Agent(name="lookup", instructions="Check stock", tools=[FlexibleLookup], output="silent")
    arguments = {"sku": "item-3"}
    assert await agent.execute_tool_async("FlexibleLookup", arguments) == "item-3"
    assert agent.execute_tool("FlexibleLookup", arguments) == "item-3"


@pytest.mark.asyncio
async def test_async_class_tool_receives_durable_key_through_kwargs():
    from praisonaiagents.agent.durable import DurableRunContext
    from praisonaiagents.runtime import RunJournal

    class RecordQuantity:
        async def _run(self, quantity: int, **kwargs):
            return {"quantity": quantity, "key": kwargs.get("idempotency_key")}

    agent = Agent(name="inventory", instructions="Record stock", tools=[RecordQuantity], output="silent")
    journal = RunJournal(":memory:")
    try:
        journal.open_run("inventory-1", task="Record stock")
        run = DurableRunContext(journal, "inventory-1", replaying=False)
        result = await run.wrap_async(agent.execute_tool_async)(
            "RecordQuantity", {"quantity": "3", "idempotency_key": "caller-key"}, tool_call_id="call-1"
        )
        assert result == {"quantity": 3, "key": "inventory-1:0:RecordQuantity"}
    finally:
        journal.close()


def test_sync_class_tool_applies_durable_key_after_normalizing_arguments():
    from praisonaiagents.agent.durable import DurableRunContext
    from praisonaiagents.runtime import RunJournal

    class RecordQuantity:
        def run(self, idempotency_key=None, **kwargs):
            return {"sku": kwargs.get("sku"), "key": idempotency_key}

    agent = Agent(name="inventory", instructions="Record stock", tools=[RecordQuantity], output="silent")
    journal = RunJournal(":memory:")
    try:
        journal.open_run("inventory-1", task="Record stock")
        run = DurableRunContext(journal, "inventory-1", replaying=False)
        result = run.wrap_sync(agent.execute_tool)(
            "RecordQuantity",
            {"sku": "item-3", "idempotency_key": "caller-key", "idempotency_key=": "alias"},
            tool_call_id="call-1",
        )
        assert result == {"sku": "item-3", "key": "inventory-1:0:RecordQuantity"}
    finally:
        journal.close()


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
