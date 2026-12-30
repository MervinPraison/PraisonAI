"""delete() of the LlamaIndex adapter removes the documents that insert() stored."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from praisonai.persistence.knowledge.base import KnowledgeDocument
from praisonai.persistence.knowledge.llamaindex_adapter import LlamaIndexKnowledgeStore


class SimpleStore:
    """Behaves like llama_index.core.vector_stores.SimpleVectorStore."""

    def __init__(self):
        self.nodes = {}

    def add(self, nodes):
        self.nodes.update({node.id_: getattr(node, "ref_doc_id", None) for node in nodes})

    def delete(self, ref_doc_id, **kwargs):
        self.nodes = {i: ref for i, ref in self.nodes.items() if (ref or "None") != ref_doc_id}

    def delete_nodes(self, node_ids=None, filters=None):
        self.nodes = {i: ref for i, ref in self.nodes.items() if i not in node_ids}


@pytest.fixture
def filled(monkeypatch):
    schema = ModuleType("llama_index.core.schema")
    schema.TextNode = lambda **fields: SimpleNamespace(**fields)
    for name in ("llama_index", "llama_index.core"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "llama_index.core.schema", schema)

    def fill(vector_store):
        store = LlamaIndexKnowledgeStore(vector_store=vector_store)
        store.insert("docs", [KnowledgeDocument(id=i, content="x", embedding=[1.0]) for i in "abc"])
        return store

    return fill


@pytest.mark.parametrize("ids, left", [(["a"], ["b", "c"]), (["a", "b"], ["c"]), ([], ["a", "b", "c"])])
def test_listed_documents_are_deleted(filled, ids, left):
    vector_store = SimpleStore()
    store = filled(vector_store)
    assert store.delete("docs", ids=ids) == len(ids)
    assert list(vector_store.nodes) == left


@pytest.mark.parametrize("has_method", [True, False])
def test_a_store_that_cannot_delete_by_id_says_so(filled, has_method):
    class NoNodes(SimpleStore):
        def delete_nodes(self, node_ids=None, filters=None):
            raise NotImplementedError("delete_nodes not implemented")

    class Old:
        def add(self, nodes):
            pass

    store = filled(NoNodes() if has_method else Old())
    with pytest.raises(NotImplementedError, match="cannot delete documents by ID"):
        store.delete("docs", ids=["a"])


def test_an_error_of_the_store_still_gives_zero(filled):
    class Broken(SimpleStore):
        def delete_nodes(self, node_ids=None, filters=None):
            raise RuntimeError("connection lost")

    assert filled(Broken()).delete("docs", ids=["a"]) == 0
