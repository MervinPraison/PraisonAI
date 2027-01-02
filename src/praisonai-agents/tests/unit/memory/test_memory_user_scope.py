"""Issue #7862: a turn-bound memory user scope overrides MemoryConfig.user_id."""

import uuid
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.agent.chat_mixin import ChatMixin
from praisonaiagents.agent.memory_mixin import _memory_write_metadata
from praisonaiagents.memory.scope import get_memory_user_id, memory_user_scope
from praisonaiagents.model_harness import ScriptedModel
from praisonaiagents.tools.injected import AgentState
from praisonaiagents.tools.memory import search_memory, store_memory


def _config():
    return SimpleNamespace(user_id="agent-scope", session_id=None)


def test_unbound_uses_config_user_id():
    assert get_memory_user_id(_config()) == "agent-scope"
    assert _memory_write_metadata(_config(), None) == {"user_id": "agent-scope"}


def test_bound_scope_applies_to_writes_and_reads_then_resets():
    holder = SimpleNamespace(_memory_config=_config())
    with memory_user_scope("alice-global"):
        assert _memory_write_metadata(_config(), {"a": 1}) == {
            "a": 1,
            "user_id": "alice-global",
        }
        assert ChatMixin._memory_prefetch_scope(holder) == {"user_id": "alice-global"}
    assert ChatMixin._memory_prefetch_scope(holder) == {"user_id": "agent-scope"}


def test_empty_scope_is_noop():
    with memory_user_scope(None):
        assert get_memory_user_id(_config()) == "agent-scope"
    with memory_user_scope("u"):
        assert get_memory_user_id(None) == "u"


@pytest.fixture
def store(tmp_path):
    from praisonaiagents.memory.memory import Memory

    return Memory({
        "provider": "sqlite",
        "user_id": "agent-scope",
        "short_db": str(tmp_path / "short.db"),
        "long_db": str(tmp_path / "long.db"),
    })


def _texts(hits):
    return [h["text"] for h in hits]


@pytest.mark.parametrize("memory_type", ["long_term", "short_term"])
def test_store_memory_tool_saves_for_the_turn_user(store, memory_type):
    state = AgentState(agent_id="a", run_id="r", session_id="s", memory=store)
    with memory_user_scope("alice-global"):
        store_memory("Alice drinks oolong", memory_type, state=state)
    search = getattr(store, f"search_{memory_type}")
    assert _texts(search("oolong", user_id="alice-global")) == ["Alice drinks oolong"]
    assert search("oolong", user_id="agent-scope") == []


def test_search_memory_tool_returns_only_the_turn_users_facts(store):
    state = AgentState(agent_id="a", run_id="r", session_id="s", memory=store)
    for user in ("alice-global", "bob-global"):
        with memory_user_scope(user):
            store_memory(f"{user} favourite tea", state=state)
    store_memory("agent-scope favourite tea", state=state)
    with memory_user_scope("bob-global"):
        found = search_memory("favourite tea", state=state)
    assert "bob-global" in found and "alice-global" not in found
    # Outside a bound turn the tool searches for the user of the store.
    found = search_memory("favourite tea", state=state)
    assert "agent-scope" in found and "alice-global" not in found and "bob-global" not in found


@pytest.mark.parametrize("memory_type", ["long_term", "short_term"])
def test_search_memory_tool_finds_what_the_agents_own_user_may_see(tmp_path, memory_type, monkeypatch):
    """Agents on the same files: each finds its user's facts; agents without a user find each other's."""
    from praisonaiagents.memory.memory import Memory
    from praisonaiagents.memory.scope import new_agent_user_id

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))

    def state(user_id):
        files = {"short_db": str(tmp_path / "short.db"), "long_db": str(tmp_path / "long.db")}
        memory = Memory({"provider": "sqlite", **files, **({"user_id": user_id} if user_id else {})})
        return AgentState(agent_id="a", run_id="r", session_id="s", memory=memory)

    for name, user_id in (("ALICE", "alice"), ("BOB", "bob"), ("AGENT", new_agent_user_id())):
        store_memory(f"codename {name}", memory_type, state=state(user_id))
    others = [(repr(user_id), user_id) for user_id in (uuid.uuid4(), b"alice", ("alice",))]
    found = {name: {word for word in ("ALICE", "BOB", "AGENT") if word in search_memory("codename", state=state(user_id))}
             for name, user_id in (("bob", "bob"), ("agent", new_agent_user_id()), ("nobody", None), *others)}
    assert found == {"bob": {"BOB"}, "agent": {"AGENT"}, "nobody": {"ALICE", "BOB", "AGENT"}, **{name: set() for name, _ in others}}


def test_search_memory_tool_asks_mem0_only_for_what_it_knows(store):
    """The tool's last search goes to the store's generic ``search``, here on Mem0."""
    class Client:
        def search(self, query, limit, rerank=False, **ids):  # mem0 asks for an id
            assert "metadata_filter" not in ids  # Mem0 does not know it
            return [{"memory": "ALICE", "metadata": {"user_id": "alice"}}, {"memory": "AGENT", "metadata": {}}]

    from praisonaiagents.memory.scope import new_agent_user_id

    store.cfg["user_id"] = new_agent_user_id()  # an agent that names no user
    store.search_short_term = store.search_long_term = lambda *args, **kwargs: []
    store.use_mem0, store.mem0_client = True, Client()
    found = search_memory("tea", state=AgentState(agent_id="a", run_id="r", session_id="s", memory=store))
    assert found == "Found 1 memories:\n- AGENT"


def test_memory_tools_work_with_file_memory_in_a_bound_turn(tmp_path):
    """File memory (the default) has no user filter, but the tools must still run."""
    from praisonaiagents.memory.file_memory import FileMemory

    memory = FileMemory(user_id="agent-scope", base_path=str(tmp_path))
    memory.add_entity("Oolong", "tea")
    state = AgentState(agent_id="a", run_id="r", session_id="s", memory=memory)
    with memory_user_scope("alice-global"):
        assert "No memories found" in search_memory("green", state=state)
        # Only the generic search reaches entities.
        assert "Oolong" in search_memory("Oolong", state=state)
        assert "Stored" in store_memory("Alice drinks green tea", state=state)
        assert "Alice drinks green tea" in search_memory("green", state=state)


def test_memory_tools_pass_nothing_extra_when_unbound():
    calls = []

    class Backend:
        def store_long_term(self, text):
            calls.append(text)

        def search_long_term(self, query, limit):
            return ["hit"]

    state = AgentState(agent_id="a", run_id="r", session_id="s", memory=Backend())
    assert "Stored" in store_memory("fact", state=state)
    assert "hit" in search_memory("fact", state=state)
    assert calls == ["fact"]


def test_store_context_follows_the_turn_user(store):
    with memory_user_scope("alice-global"):
        store.store_long_term("Alice drinks oolong")
        store.store_entity("Oolong", "tea", "a drink", "none")
        assert "Alice drinks oolong" in store.get_context("oolong")
        assert store.search_entity("Oolong")
    assert store.get_context("oolong") == ""
    assert store.search_entity("Oolong") == []


def test_turn_user_wins_over_a_session_user(store):
    """An agent of a named Session writes and recalls for the person of the turn."""
    store.owner_id = "session-user"
    with memory_user_scope("alice-global"):
        store.store_long_term("Alice drinks oolong")
        assert "Alice drinks oolong" in store.get_context("oolong")
    assert store.get_context("oolong") == ""
    store.store_long_term("The session drinks oolong too")
    assert "The session drinks oolong too" in store.get_context("oolong")


def test_auto_memory_tags_each_turn_with_its_own_user(store):
    agent = Agent(
        name="shared", instructions="Help.", llm=ScriptedModel(["ok"] * 3), output="silent",
        memory=MemoryConfig(backend="sqlite", user_id="agent-scope", auto_memory=True),
    )
    agent._memory_instance = store
    # The same words from two people are two facts, not a duplicate.
    for user in ("alice-global", "bob-global", "bob-global"):
        with memory_user_scope(user):
            agent._process_auto_memory("I prefer oolong tea.", "Noted.")
    counts = {
        user: len(store.search_long_term("oolong", user_id=user))
        for user in ("alice-global", "bob-global")
    }
    assert counts == {"alice-global": 1, "bob-global": 1}


def test_auto_memory_retry_keeps_the_original_user():
    from praisonaiagents.memory import auto_memory

    saved, fail = [], [True]

    class Backend:
        def store_long_term(self, text, metadata=None):
            if fail[0]:
                raise OSError("disk full")
            saved.append(metadata["user_id"])

    auto = auto_memory.AutoMemory(Backend())
    with pytest.raises(OSError):
        auto.process_interaction("I prefer oolong tea.", metadata={"user_id": "alice-global"})
    fail[0] = False
    with patch.object(auto_memory, "_MAX_PENDING_INTERACTIONS", 1):
        auto.process_interaction("I prefer green tea.", metadata={"user_id": "bob-global"})
    assert saved == ["alice-global", "bob-global"]
    assert not auto._pending_memories


def test_sync_memory_flush_saves_for_the_turn_user(store):
    from praisonaiagents.compaction.memory_flush import run_pre_compaction_flush_sync

    model = ScriptedModel([
        ScriptedModel.tool_call("store_memory", {"content": "Alice drinks oolong"}), "done",
    ])
    parent = SimpleNamespace(name="parent", llm=model, _memory_instance=store)
    messages = [{"role": "user", "content": f"I drink oolong {i}"} for i in range(6)]
    with memory_user_scope("alice-global"):
        result = run_pre_compaction_flush_sync(parent, messages)
    assert result.completed, result
    assert "Alice drinks oolong" in _texts(store.search_long_term("oolong", user_id="alice-global"))


def test_background_subagent_keeps_the_turn_user():
    from praisonaiagents.tools.subagent_tool import create_subagent_tool

    seen = []

    class Child:
        def __init__(self, **kwargs):
            pass

        def chat(self, prompt):
            seen.append(get_memory_user_id(_config()))
            return "ok"

    tool = create_subagent_tool(agent_factory=lambda **kwargs: Child(**kwargs))
    for user in ("alice-global", None):
        with memory_user_scope(user):
            job = tool["function"](task="research", background=True)
        assert tool["result_tool"]["function"](job["job_id"], wait=True)["success"]
    # The second job reuses the worker thread and must not inherit the first user.
    assert seen == ["alice-global", "agent-scope"]
