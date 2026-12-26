"""The two RAG schema providers: what each one accepts, refuses and maps."""

import os

import pytest

from praisonai_code.cli.fallback_schema import BasicRAGSchema, BasicRAGSchemaProvider
from praisonai_code.cli.unified_schema import RAGSchemaProvider


@pytest.mark.parametrize("config, basic_ok, full_ok", [
    ({}, True, True),
    ({"top_k": 100, "min_score": 1, "port": 1000, "hybrid": True}, True, True),
    ({"top_k": 101}, False, False),
    ({"min_score": -0.1}, False, False),
    ({"port": 999}, False, False),
    ({"vector_store_provider": "faiss"}, False, False),
    ({"nope": 1}, False, False),
    ({"top_k": "5"}, False, True),
    ({"hybrid": "yes"}, False, True),
    ({"max_context_tokens": 1}, True, False),
])
def test_each_provider_accepts_and_refuses(config, basic_ok, full_ok):
    assert BasicRAGSchemaProvider().validate(config).is_valid is basic_ok
    assert RAGSchemaProvider().validate(config).is_valid is full_ok


def test_basic_provider_keeps_its_own_texts_and_defaults():
    provider = BasicRAGSchemaProvider()
    assert provider.schema_class is BasicRAGSchema
    assert provider.validate({"top_k": 0}).errors == ["top_k must be an integer between 1 and 100"]
    assert {m.cli_flag: m.default for m in provider.get_cli_mapping()}["top-k"] == 5
    assert provider.get_schema_info()["name"] == "BasicRAGSchema"
    assert provider.normalize_config({"port": 1, "vector_store": "x"})["vector_store_provider"] == "chroma"
    assert provider.cli_flag_map["max-context"] == "max_context_tokens"


def test_basic_provider_uses_a_replaced_flag_map():
    provider = BasicRAGSchemaProvider()
    provider.cli_flag_map = {"k": "top_k"}
    assert provider.cli_to_python({"k": 3, "top_k": 4}) == {"top_k": 3}


def test_full_provider_leaves_cli_defaults_unset():
    mappings = {m.field_name: m for m in RAGSchemaProvider().get_cli_mapping()}
    assert all(m.default is None for m in mappings.values())
    assert mappings["model"].type_hint is str
    assert mappings["include_citations"].cli_flag == "citations"


def test_environment_values_are_converted(monkeypatch):
    for name in [n for n in os.environ if n.startswith("PRAISONAI_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("PRAISONAI_HYBRID", "on")
    monkeypatch.setenv("PRAISONAI_TOP_K", "many")
    monkeypatch.setenv("PRAISONAI_MIN_SCORE", "0.5")
    expected = {"hybrid": True, "top_k": "many", "min_score": 0.5}
    assert BasicRAGSchemaProvider().load_env_config() == expected
    assert RAGSchemaProvider().load_env_config() == expected
