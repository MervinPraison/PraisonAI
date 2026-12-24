"""Re-adding a document to KeywordIndex replaces it instead of counting it twice."""

from praisonaiagents.knowledge.index import KeywordIndex

TEXTS = ["python python guide", "java guide", "rust guide"]
IDS = ["a", "b", "c"]


def _state(index):
    return index._documents, index._term_doc_freq, index._total_docs, index._avg_doc_len


def _fresh(texts, ids):
    index = KeywordIndex()
    index.add_documents(texts, ids=ids)
    return index


def test_readding_documents_keeps_the_match_on_top():
    index = _fresh(TEXTS, IDS)
    expected = index.query("python")
    for _ in range(4):
        index.add_documents(TEXTS, ids=IDS)

    results = index.query("python")
    assert results[0]["id"] == "a" and results[0]["score"] > 0
    assert results == expected


def test_readding_with_new_text_forgets_the_old_text():
    index = _fresh(TEXTS, IDS)
    index.add_documents(["golang handbook for beginners"], ids=["a"])

    assert _state(index) == _state(_fresh(["golang handbook for beginners", *TEXTS[1:]], IDS))
    assert "python" not in index._term_doc_freq


def test_duplicate_ids_in_one_call_keep_only_the_last():
    index = _fresh(["old python text", "java guide", "new rust text"], ["a", "b", "a"])

    assert _state(index) == _state(_fresh(["new rust text", "java guide"], ["a", "b"]))


def test_average_length_does_not_depend_on_batching():
    # Punctuation and one-letter words are not indexed, so they must not count
    texts = ["a - b - python guide", "java, a guide"]
    batched = KeywordIndex()
    for text, doc_id in zip(texts, "ab"):
        batched.add_documents([text], ids=[doc_id])

    assert _state(batched) == _state(_fresh(texts, ["a", "b"]))


def test_ids_returned_by_a_duplicate_add_can_be_deleted():
    index = KeywordIndex()
    ids = index.add_documents(["old text", "java guide", "new text"], ids=["a", "b", "a"])

    assert index.delete(ids=ids) == 2
    assert _state(index) == ({}, {}, 0, 0)
