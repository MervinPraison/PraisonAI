import pytest

from praisonaiagents.errors import PraisonAIError
from praisonaiagents.knowledge.vector_store import InMemoryVectorStore


@pytest.fixture(autouse=True)
def isolate_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(
    ("field", "values"),
    [
        ("embeddings", [[1.0]]),
        ("embeddings", [[1.0], [2.0], [3.0]]),
        ("metadatas", [{"topic": "first"}]),
        ("ids", ["existing"]),
    ],
)
def test_add_rejects_mismatched_batches_without_changing_store(field, values):
    store = InMemoryVectorStore()
    store.add(["original"], [[1.0]], ids=["existing"])
    batch = {
        "texts": ["replacement", "new"],
        "embeddings": [[2.0], [3.0]],
        "metadatas": [{}, {}],
        "ids": ["existing", "new"],
    }
    batch[field] = values

    with pytest.raises(ValueError, match=field) as raised:
        store.add(**batch)
    assert isinstance(raised.value, PraisonAIError)

    assert store.count() == 1
    assert store.get(["existing"])[0].text == "original"


@pytest.mark.parametrize("defaults", [{}, {"metadatas": [], "ids": []}])
def test_add_generates_ids_and_metadata_with_defaults(defaults):
    store = InMemoryVectorStore()

    ids = store.add(["first", "second"], [[1.0], [2.0]], **defaults)

    assert len(set(ids)) == 2
    assert [record.metadata for record in store.get(ids)] == [{}, {}]
