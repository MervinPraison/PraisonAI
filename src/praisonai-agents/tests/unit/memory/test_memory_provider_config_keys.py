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
