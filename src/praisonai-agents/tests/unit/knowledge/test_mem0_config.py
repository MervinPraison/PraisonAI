"""mem0 gets a configuration it accepts, and documents are stored word for word."""

import os
import sys
import types

import pytest

from praisonaiagents.knowledge import Knowledge
from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter


@pytest.fixture
def mem0(monkeypatch):
    """A stand-in for mem0 that keeps the configuration and the add() options it gets."""

    class Memory:
        config = None
        added = []

        @classmethod
        def from_config(cls, config_dict):
            cls.config = config_dict
            return cls()

        def add(self, messages, **options):
            self.added.append((messages, options))
            return {"results": [{"id": "m1", "event": "ADD"}]}

    Memory.added = []
    module = types.ModuleType("mem0")
    module.Memory = Memory
    monkeypatch.setitem(sys.modules, "mem0", module)
    return Memory


def built(mem0, config):
    Knowledge(config=config).memory.memory  # the adapter opens mem0 on first use
    return mem0.config


def test_provider_mem0_becomes_a_store_that_mem0_knows(mem0, tmp_path):
    config = built(mem0, {"vector_store": {"provider": "mem0", "config": {
        "path": str(tmp_path), "collection_name": "docs"}}})
    assert config["vector_store"] == {
        "provider": "chroma", "config": {"collection_name": "docs", "path": os.path.join(str(tmp_path), "mem0")}}
    assert "reranker" not in config and "chunker" not in config


def test_default_folder_is_not_the_one_of_the_chroma_backend(mem0):
    mine = built(mem0, {"vector_store": {"provider": "mem0"}})["vector_store"]["config"]["path"]
    chroma = Knowledge(config={"vector_store": {"provider": "chroma"}}).config["vector_store"]["config"]["path"]
    assert mine != chroma


def test_store_named_inside_the_config_is_used_as_it_is(mem0):
    inner = {"provider": "qdrant", "config": {"collection_name": "mine", "host": "localhost", "port": 6333}}
    config = built(mem0, {"vector_store": {"provider": "mem0", "config": {
        "vector_store": inner, "llm": {"provider": "ollama", "config": {"model": "llama3.1"}}}}})
    assert config["vector_store"] == inner
    assert config["llm"] == {"provider": "ollama", "config": {"model": "llama3.1"}}


def test_reranker_keeps_only_what_mem0_knows(mem0):
    config = built(mem0, {
        "vector_store": {"provider": "mem0"},
        "embedder": {"provider": "openai", "config": {"model": "text-embedding-3-large"}},
        "reranker": {"enabled": True, "default_rerank": True, "provider": "cohere",
                     "config": {"model": "rerank-v3.5"}}})
    assert config["reranker"] == {"provider": "cohere", "config": {"model": "rerank-v3.5"}}
    assert config["embedder"]["config"]["model"] == "text-embedding-3-large"


def test_a_configuration_for_mem0_itself_is_not_changed(mem0):
    own = {"vector_store": {"provider": "qdrant", "config": {"path": "q", "host": None}}, "version": "v1.1"}
    Mem0Adapter(config=own).memory
    assert mem0.config == own


def test_a_document_is_stored_word_for_word(mem0):
    knowledge = Knowledge(config={"vector_store": {"provider": "mem0"}})
    knowledge.store("Refunds take 14 days.", user_id="alice")
    messages, options = mem0.added[0]
    assert messages == [{"role": "user", "content": "Refunds take 14 days."}]
    assert options["infer"] is False


def test_a_conversation_is_still_read_by_mem0(mem0):
    Mem0Adapter(config={}).add([{"role": "user", "content": "I like tea"}], user_id="alice")
    assert "infer" not in mem0.added[0][1]
