"""Facts stored via ``agent.store_memory()`` reach the model on every backend (#6040).

The full ``Memory`` class (sqlite/chroma/mem0) returns no system-prompt context
without a query, so recall depends on turn-start prefetch, which now defaults to
"auto" (on for those backends, off for FileMemory).
"""

import asyncio

import pytest

from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.model_harness import ScriptedModel

FACT = "The project codename is BLUEHERON."
QUESTION = "What is the project codename?"


@pytest.fixture(autouse=True)
def _isolated_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home" / ".praisonai"))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)  # the SQLite backend writes under the cwd


def _sent_to_model(model: ScriptedModel, needle: str) -> bool:
    request = model.requests[0]
    if needle in (request.system_prompt or ""):
        return True
    return any(needle in str(m.get("content")) for m in request.messages)


def _ask(memory, *, use_async: bool, fact: str = FACT) -> ScriptedModel:
    model = ScriptedModel(["(answer)"])
    agent = Agent(
        name="recall",
        instructions="You are a helpful assistant.",
        llm=model,
        memory=memory,
        output="silent",
    )
    agent.store_memory(fact, memory_type="long_term")
    if use_async:
        asyncio.run(agent.achat(QUESTION))
    else:
        agent.chat(QUESTION)
    return model


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "memory",
    [
        {"user_id": "u1"},
        "sqlite",
        MemoryConfig(backend="sqlite", user_id="u1"),
        MemoryConfig(backend="sqlite", user_id="u1", prefetch=True),
    ],
    ids=["file", "sqlite", "sqlite+user_id", "sqlite+user_id+prefetch"],
)
def test_stored_fact_reaches_model(memory, use_async):
    model = _ask(memory, use_async=use_async)
    assert _sent_to_model(model, "BLUEHERON")


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_prefetch_false_still_disables_recall(use_async):
    model = _ask(
        MemoryConfig(backend="sqlite", user_id="u1", prefetch=False),
        use_async=use_async,
    )
    assert not _sent_to_model(model, "BLUEHERON")


def test_other_user_records_are_not_recalled():
    # u2 writes a fact; u1 asks the same question against the same database
    # and must not see it, so only the user_id filter keeps them apart.
    shared = {"short_db": "shared_short.db", "long_db": "shared_long.db"}
    _ask(MemoryConfig(backend="sqlite", user_id="u2", config=shared), use_async=False)
    model = _ask(
        MemoryConfig(backend="sqlite", user_id="u1", config=shared),
        use_async=False,
        fact="The project codename is SECRETOWL.",
    )
    assert _sent_to_model(model, "SECRETOWL")
    assert not _sent_to_model(model, "BLUEHERON")


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_live_memory_instance_recalls_its_own_users_facts(use_async):
    from praisonaiagents.memory.memory import Memory

    shared = {"provider": "sqlite", "short_db": "shared_short.db", "long_db": "shared_long.db"}
    Memory({**shared, "user_id": "u2"}).store_long_term("The project codename is SECRETOWL.")
    store = Memory({**shared, "user_id": "u1"})
    model = _ask(store, use_async=use_async)  # a config with this user id did this already
    assert _sent_to_model(model, "BLUEHERON")
    assert not _sent_to_model(model, "SECRETOWL")


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_live_memory_instance_without_a_user_is_not_recalled(use_async):
    from praisonaiagents.memory.memory import Memory

    store = Memory({"provider": "sqlite", "short_db": "shared_short.db", "long_db": "shared_long.db"})
    assert not _sent_to_model(_ask(store, use_async=use_async), "BLUEHERON")


def test_store_long_term_stamps_configured_user_id():
    from praisonaiagents.memory.memory import Memory

    memory = Memory({"provider": "sqlite", "user_id": "u1"})
    assert memory._stamp_user_id(None) == {"user_id": "u1"}
    # An explicit metadata user_id wins and the caller's dict is not mutated.
    meta = {"user_id": "other"}
    assert memory._stamp_user_id(meta) == {"user_id": "other"}
    assert meta == {"user_id": "other"}
    assert Memory({"provider": "sqlite"})._stamp_user_id({"k": 1}) == {"k": 1}


def _session_agent(session_id, model):
    return Agent(
        name="recall", instructions="Answer questions about the project.", llm=model,
        memory=MemoryConfig(backend="sqlite", user_id="u1", session_id=session_id),
        output="silent",
    )


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("tier", ["short_term", "long_term"])
def test_manual_memory_is_searchable_in_its_session(tier, use_async):
    writer = _session_agent("alpha", ScriptedModel([]))
    metadata = {"topic": "project"}
    if use_async:
        asyncio.run(writer.astore_memory(FACT, memory_type=tier, metadata=metadata))
    else:
        writer.store_memory(FACT, memory_type=tier, metadata=metadata)

    reader = _session_agent("alpha", ScriptedModel([]))
    records = asyncio.run(reader.asearch_memory("codename", memory_type=tier))
    assert len(records) == 1
    assert records[0]["metadata"]["topic"] == "project"
    assert metadata == {"topic": "project"}
    other = _session_agent("beta", ScriptedModel([]))
    assert asyncio.run(other.asearch_memory("codename", memory_type=tier)) == []


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_scoped_manual_memory_reaches_the_next_agent_turn(use_async):
    writer = _session_agent("alpha", ScriptedModel([]))
    model = ScriptedModel(["(answer)"])
    reader = _session_agent("alpha", model)
    if use_async:
        asyncio.run(writer.astore_memory(FACT, memory_type="long_term"))
        asyncio.run(reader.achat(QUESTION))
    else:
        writer.store_memory(FACT, memory_type="long_term")
        reader.chat(QUESTION)
    assert _sent_to_model(model, "BLUEHERON")


@pytest.mark.asyncio
async def test_native_async_store_preserves_explicit_scope():
    from unittest.mock import create_autospec
    from praisonaiagents.memory.protocols import AsyncMemoryProtocol

    agent = _session_agent("alpha", ScriptedModel([]))
    backend = create_autospec(AsyncMemoryProtocol, instance=True)
    agent._memory_instance = backend
    metadata = {"session_id": "beta", "topic": "project"}
    await agent.astore_memory(FACT, memory_type="long_term", metadata=metadata)
    backend.astore_long_term.assert_awaited_once_with(
        FACT, {"user_id": "u1", "session_id": "beta", "topic": "project"}
    )
    assert metadata == {"session_id": "beta", "topic": "project"}
