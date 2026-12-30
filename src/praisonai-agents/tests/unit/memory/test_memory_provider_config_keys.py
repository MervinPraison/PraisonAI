"""The settings in MemoryConfig(config=...) reach mem0, MongoDB and Dakera."""
import sys
import types
from unittest.mock import MagicMock

import pytest

from praisonaiagents import Agent, MemoryConfig


@pytest.fixture
def servers(monkeypatch, tmp_path):
    """Fake client packages that record how they were opened."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    for name in ("MEM0_API_KEY", "DAKERA_URL", "DAKERA_API_URL", "DAKERA_API_KEY", "DAKERA_AGENT_ID"):
        monkeypatch.delenv(name, raising=False)
    found = types.SimpleNamespace(
        mem0=types.ModuleType("mem0"), pymongo=types.ModuleType("pymongo"), dakera=types.ModuleType("dakera"))
    found.mem0.MemoryClient = MagicMock()
    found.mem0.Memory = MagicMock()
    found.pymongo.MongoClient = MagicMock()
    found.pymongo.ASCENDING, found.pymongo.DESCENDING, found.pymongo.TEXT = 1, -1, "text"
    found.dakera.DakeraClient = MagicMock()
    for name, module in vars(found).items():
        monkeypatch.setitem(sys.modules, name, module)
    return found


def open_memory(backend, config):
    agent = Agent(name="t", instructions="x", memory=MemoryConfig(backend=backend, config=config))
    assert agent._memory_instance.provider == backend
    return agent._memory_instance


SHAPES = pytest.mark.parametrize("wrap", [lambda c: c, lambda c: {"config": c}], ids=["flat", "nested"])


@SHAPES
def test_mongodb_uses_the_given_server(servers, wrap):
    open_memory("mongodb", wrap({"connection_string": "mongodb://db.example:27017/", "database": "team"}))
    client = servers.pymongo.MongoClient
    assert client.call_args.args[0] == "mongodb://db.example:27017/"
    client.return_value.__getitem__.assert_any_call("team")


@SHAPES
def test_mem0_uses_the_given_key(servers, wrap):
    open_memory("mem0", wrap({"api_key": "key-of-the-user"}))
    servers.mem0.MemoryClient.assert_called_once_with(api_key="key-of-the-user")


@SHAPES
def test_mem0_uses_the_given_graph(servers, wrap):
    graph = {"provider": "neo4j", "config": {"url": "bolt://localhost:7687"}}
    open_memory("mem0", wrap({"graph_store": graph}))
    servers.mem0.Memory.from_config.assert_called_once_with(config_dict={"graph_store": graph})


@SHAPES
def test_dakera_uses_the_given_server(servers, wrap):
    open_memory("dakera", wrap({"url": "http://dakera.example:3000", "api_key": "k"}))
    assert "http://dakera.example:3000" in str(servers.dakera.DakeraClient.call_args)


def test_a_nested_config_wins_over_the_keys_next_to_it(servers):
    open_memory("mem0", {"api_key": "beside", "config": {"api_key": "nested"}})
    servers.mem0.MemoryClient.assert_called_once_with(api_key="nested")


def test_config_must_be_a_mapping():
    with pytest.raises(TypeError, match="MemoryConfig.config must be a dict"):
        MemoryConfig(backend="dakera", config=[["url", "http://dakera.example:3000"]])


def test_without_settings_the_variables_are_used(servers, monkeypatch):
    monkeypatch.setenv("MEM0_API_KEY", "key-from-env")
    open_memory("mem0", {})
    servers.mem0.MemoryClient.assert_called_once_with(api_key="key-from-env")


@pytest.mark.parametrize("method", ["search_short_term", "search_long_term"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["legacy-list", "results-envelope"])
def test_mem0_recall_accepts_list_and_results_envelope(servers, method, wrapped):
    graph = {"provider": "neo4j", "config": {"url": "bolt://localhost:7687"}}
    memory = open_memory("mem0", {"graph_store": graph})
    row = {"id": "test", "memory": "tea", "metadata": {"quality": 0.9}, "score": 0.8}
    local_client = servers.mem0.Memory.from_config.return_value
    local_client.search.return_value = {"results": [row], "relations": []} if wrapped else [row]

    found = getattr(memory, method)("tea", min_quality=0.5, relevance_cutoff=0.5)
    assert [(r["id"], r["text"]) for r in found] == [("test", "tea")]


@pytest.mark.parametrize("tier", ["short", "long"])
def test_mongodb_vector_failure_keeps_text_search(servers, monkeypatch, tier):
    class OperationFailure(Exception):
        pass

    errors = types.ModuleType("pymongo.errors")
    errors.OperationFailure = OperationFailure
    monkeypatch.setitem(sys.modules, "pymongo.errors", errors)
    agent = Agent(
        name="t", instructions="x",
        memory=MemoryConfig(backend="mongodb", config={"use_vector_search": True}),
    )
    memory = agent._memory_instance
    assert memory.provider == "mongodb" and memory.use_vector_search
    collection = getattr(memory, f"mongo_{tier}_term")
    collection.aggregate.side_effect = OperationFailure("Vector index is unavailable")
    collection.find.return_value.limit.return_value = [
        {"_id": "coffee", "content": "coffee", "metadata": {"quality": 0.8}},
    ]
    monkeypatch.setattr(memory, "_get_embedding", lambda _: [0.25, 0.75])
    monkeypatch.setattr(memory.memory_adapter, "_get_embedding", lambda _: [0.25, 0.75])

    found = getattr(memory, f"search_{tier}_term")("coffee", min_quality=0.7)

    assert [row["id"] for row in found] == ["coffee"]
    collection.aggregate.assert_called_once()
    collection.find.assert_called_once_with({"$text": {"$search": "coffee"}, "metadata.quality": {"$gte": 0.7}})


@pytest.mark.parametrize("config", [False, 0, "", []])
def test_empty_config_values_must_be_mappings(config):
    with pytest.raises(TypeError, match="MemoryConfig.config must be a dict"):
        MemoryConfig(backend="dakera", config=config)


def test_mongodb_vector_query_runs_without_importing_optional_driver(monkeypatch):
    from praisonaiagents.memory.memory import _mongo_vector_documents

    monkeypatch.setitem(sys.modules, "pymongo.errors", None)
    collection = MagicMock()
    collection.aggregate.return_value = [{"_id": "first"}]
    assert _mongo_vector_documents(collection, [{"$match": {}}]) == [{"_id": "first"}]


@pytest.mark.parametrize("quality, expected", [(0.0, ["plain", "rated"]), (0.5, ["rated"])])
def test_mem0_envelope_can_return_null_metadata(servers, quality, expected):
    local = open_memory("mem0", {"graph_store": {"provider": "neo4j", "config": {}}})
    servers.mem0.Memory.from_config.return_value.search.return_value = {
        "results": [
            {"id": "plain", "memory": "tea", "score": 0.8, "metadata": None},
            {"id": "rated", "memory": "tea", "score": 0.8, "metadata": {"quality": 0.8}},
        ],
    }
    assert [row["id"] for row in local.search_long_term("tea", min_quality=quality)] == expected


@pytest.mark.parametrize("tier", ["short", "long"])
@pytest.mark.parametrize("api", ["legacy", "filters"])
def test_mem0_local_recall_passes_explicit_user_scope(servers, tier, api):
    local = open_memory("mem0", {"graph_store": {"provider": "neo4j", "config": {}}})
    client = servers.mem0.Memory.from_config.return_value
    row = {"id": "scoped", "memory": "tea", "score": 0.8, "metadata": {"user_id": "fixture-user"}}

    def legacy_search(query, *, limit, rerank, user_id):
        assert user_id == "fixture-user"
        return [row]

    def filtered_search(query, *, top_k, rerank, filters):
        assert filters == {"user_id": "fixture-user"}
        return {"results": [row]}

    client.search = legacy_search if api == "legacy" else filtered_search
    assert [r["id"] for r in getattr(local, f"search_{tier}_term")("tea", user_id="fixture-user")] == ["scoped"]
